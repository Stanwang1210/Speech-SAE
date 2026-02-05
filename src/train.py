# Copyright https://github.com/openai/sparse_autoencoder.git
# sparse_autoencoder/sparse_autoencoder/train.py
# bare bones training script using sparse kernels and sharding/data parallel.
# the main purpose of this code is to provide a reference implementation to compare
# against when implementing our training methodology into other codebases, and to
# demonstrate how sharding/DP can be implemented for autoencoders. some limitations:
# - many basic features (e.g checkpointing, data loading, validation) are not implemented,
# - the codebase is not designed to be extensible or easily hackable.
# - this code is not guaranteed to run efficiently out of the box / in
#   combination with other changes, so you should profile it and make changes as needed.
#
# example launch command:
#    torchrun --nproc-per-node 8 train.py


import os
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator
import argparse
from pathlib import Path
import yaml
from tqdm import tqdm, trange
import time
import json

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import triton
import triton.language as tl
import matplotlib.pyplot as plt
from contextlib import contextmanager

from data_utils.dataset import SAEDataset
from utils.logger import setup_logger, CurveLogger

from SoundCodec import codec

from sparse_autoencoder.kernels import mse, normalized_mse

from src.sae_model import (
    FastAutoencoder,
    unit_norm_decoder_,
    unit_norm_decoder_grad_adjustment_,
)

SPLITS = ["train", "validation", "test"]


def sharded_grad_norm(autoencoder, exclude=None):
    if exclude is None:
        exclude = []
    total_sq_norm = torch.zeros((), device="cuda", dtype=torch.float32)
    exclude = set(exclude)

    for param in autoencoder.parameters():
        if param in exclude:
            continue
        if param.grad is not None:
            sq_norm = ((param.grad).float() ** 2).sum()
            if param is autoencoder.pre_bias:
                total_sq_norm += sq_norm  # pre_bias is the same across all shards

    return total_sq_norm.sqrt()


def compute_sae_loss(
    sae_model, batch, recons, info, auxk_coef, logger=None, log_label="train"
):
    """Return total loss = reconstruction MSE + auxk MSE (with logging)."""
    recons_loss = mse(recons, batch)

    auxk_recons = sae_model.decode_sparse(info["auxk_inds"], info["auxk_vals"])
    auxk_loss = auxk_coef * normalized_mse(
        auxk_recons,
        batch - recons.detach() + sae_model.pre_bias.detach(),
    ).nan_to_num(0)

    if logger is not None:
        logger.logkv(f"{log_label}_recons_loss", recons_loss.item())
        logger.logkv(f"{log_label}_auxk_loss", auxk_loss.item())
        logger.logkv(f"{log_label}_total_loss", (recons_loss + auxk_loss).item())

    return recons_loss, auxk_loss


def training_loop_(
    sae_model,
    train_acts_iter,
    loss_fn,
    lr,
    auxk_coef,
    eps=6.25e-10,
    clip_grad=None,
    logger=None,
    steps_per_epoch=None,
):
    sae_model.train()
    if logger is None:
        logger = CurveLogger(expdir="expdir_dummy")

    autocast_ctx_manager = torch.cuda.amp.autocast()

    opt = torch.optim.Adam(sae_model.parameters(), lr=lr, eps=eps, fused=True)
    pbar = tqdm(enumerate(train_acts_iter), total=steps_per_epoch)

    for i, flat_acts_train_batch in pbar:

        flat_acts_train_batch = flat_acts_train_batch.cuda()
        with autocast_ctx_manager:
            recons, info = sae_model(flat_acts_train_batch)
            recons_loss, auxk_loss = loss_fn(
                sae_model,
                flat_acts_train_batch,
                recons,
                info,
                auxk_coef,
                logger=logger,
                log_label="train",
            )
            loss = recons_loss + auxk_loss

        pbar.set_description(f"Loss = {loss.item():.4f}")

        loss.backward()
        unit_norm_decoder_(sae_model)
        unit_norm_decoder_grad_adjustment_(sae_model)

        # gradient clipping
        if clip_grad is not None:
            grad_norm = sharded_grad_norm(sae_model)
            logger.logkv("train_grad_norm", grad_norm)
            grads = [x.grad for x in sae_model.parameters() if x.grad is not None]
            torch._foreach_mul_(
                grads, clip_grad / torch.clamp(grad_norm, min=clip_grad)
            )
        # take step with optimizer
        opt.step()
        opt.zero_grad()


@torch.no_grad()
def validation_loop_(
    sae_model,
    valid_acts_iter,
    loss_fn,
    auxk_coef,
    logger=None,
):

    sae_model.eval()
    if logger is None:
        logger = CurveLogger(expdir="expdir_dummy")

    pbar = tqdm(enumerate(valid_acts_iter))
    losses, length = [], 0
    for i, flat_acts_valid_batch in pbar:

        flat_acts_valid_batch = flat_acts_valid_batch.cuda()

        recons, info = sae_model(flat_acts_valid_batch)
        recons_loss, auxk_loss = loss_fn(
            sae_model,
            flat_acts_valid_batch,
            recons,
            info,
            auxk_coef,
            logger=None,
        )
        losses.append(recons_loss.item() * flat_acts_valid_batch.shape[0])
        length += flat_acts_valid_batch.shape[0]

    valid_loss = sum(losses) / length
    logger.logkv("valid_recons_loss", valid_loss)
    return valid_loss


@contextmanager
def temporary_weight_swap(model: torch.nn.Module, new_weights: list[torch.Tensor]):
    for _p, new_p in zip(model.parameters(), new_weights, strict=True):
        assert _p.shape == new_p.shape
        _p.data, new_p.data = new_p.data, _p.data

    yield

    for _p, new_p in zip(model.parameters(), new_weights, strict=True):
        assert _p.shape == new_p.shape
        _p.data, new_p.data = new_p.data, _p.data


def main(args):

    config = yaml.safe_load(open(args.train_config, "r"))
    do_test_only = args.do_test_only
    data_dir = args.data_dir
    exp_dir = args.exp_dir
    codec_name = args.codec_name
    n_latent = int(args.n_latent)
    k = int(args.k)

    exp_dir = Path(exp_dir) / f"{codec_name}_nlatent{args.n_latent}_k{args.k}"

    logger = setup_logger(log_dir=exp_dir, log_file="train.log")

    logger.info(f"Train config file: {args.train_config}")
    logger.info("Args:------------------------------------")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")
    logger.info("Config:------------------------------------")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    codec_model = codec.load_codec(codec_name)
    d_model = codec_model.model.quantizer.dimension
    batch_size = int(config.get("batch_size", 32))
    auxk = int(config.get("auxk", 256))
    epoch = int(config.get("epoch", 10))
    lr = float(config.get("lr", 1e-4))
    eps = float(config.get("eps", 6.25e-10))
    clip_grad = config.get("clip_grad", None)
    auxk_coef = float(config.get("auxk_coef", 1 / 32))
    dead_toks_threshold = int(config.get("dead_toks_threshold", 10000000))
    load_codec_first = config.get("load_codec_first", True)
    save_interval = int(config.get("save_interval", 10))

    checkpoint_dir_path = exp_dir / "checkpoints"
    os.makedirs(checkpoint_dir_path, exist_ok=True)
    checkpoint_path = checkpoint_dir_path / "best_model.pt"
    model_config_path = checkpoint_dir_path / "model_config.json"
    json.dump(
        {
            "n_latent": n_latent,
            "d_model": d_model,
            "k": k,
            "auxk": auxk,
            "dead_steps_threshold": dead_toks_threshold // batch_size,
        },
        open(model_config_path, "w"),
    )

    datasets = {
        split: SAEDataset(
            data_dir=Path(data_dir) / split,
            codec_name=codec_name,
            num_workers=16,
            logger=logger,
            load_codec_first=load_codec_first,
        )
        for split in SPLITS
    }

    data_loaders = {
        split: DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=True,
            num_workers=32,
            pin_memory=True,
            collate_fn=datasets[split].collate_fn,
        )
        for split in SPLITS
    }

    sae_model = FastAutoencoder(
        n_latent=n_latent,
        d_model=d_model,
        k=k,
        auxk=auxk,
        dead_steps_threshold=dead_toks_threshold // batch_size,
    ).cuda()

    curve_logger = CurveLogger(expdir=exp_dir / "curves")
    best_valid_loss, best_model = float("inf"), None
    if not do_test_only:
        logger.info(f"Starting training !!")
        for epoch in trange(epoch):
            training_loop_(
                sae_model,
                data_loaders["train"],
                compute_sae_loss,
                auxk_coef=auxk_coef,
                lr=lr,
                eps=eps,
                clip_grad=clip_grad,
                steps_per_epoch=len(data_loaders["train"].dataset) // batch_size,
                logger=curve_logger,
            )

            valid_loss = validation_loop_(
                sae_model,
                data_loaders["validation"],
                compute_sae_loss,
                auxk_coef=auxk_coef,
                logger=curve_logger,
            )
            logger.info(f"Validation loss: {valid_loss:.4f}")

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_model = sae_model.state_dict()
                logger.info(f"New best valid loss(Epoch {epoch}) {best_valid_loss:.4f}")
            else:
                logger.info(
                    f"No improvement over best valid loss {best_valid_loss:.4f}"
                )
            curve_logger.draw()

            if (epoch + 1) % save_interval == 0:
                torch.save(best_model, checkpoint_path)
                logger.info(
                    f"New best model saved with valid loss {best_valid_loss:.4f}"
                )
        logger.info(f"Training finished !!")

    logger.info(f"Start testing phase !!")
    testing(checkpoint_path, data_loaders["test"], model_config_path, logger)


@torch.no_grad()
def testing(best_model_path, test_loader, model_config_path, logger):
    model_config = json.load(open(model_config_path, "r"))
    sae_model = FastAutoencoder(
        n_latent=model_config["n_latent"],
        d_model=model_config["d_model"],
        k=model_config["k"],
        auxk=model_config["auxk"],
        dead_steps_threshold=model_config["dead_steps_threshold"],
    ).cuda()
    state_dict = torch.load(best_model_path, map_location="cpu")
    sae_model.load_state_dict(state_dict)
    sae_model.eval()
    logger.info(f"Start testing with model {best_model_path}")

    pbar = tqdm(enumerate(test_loader))
    losses, length = [], 0
    for i, flat_acts_test_batch in pbar:

        flat_acts_test_batch = flat_acts_test_batch.cuda()

        recons, info = sae_model(flat_acts_test_batch)
        recons_loss, auxk_loss = compute_sae_loss(
            sae_model,
            flat_acts_test_batch,
            recons,
            info,
            auxk_coef=1 / 32,
            logger=None,
        )
        losses.append(recons_loss.item() * flat_acts_test_batch.shape[0])
        length += flat_acts_test_batch.shape[0]

    test_loss = sum(losses) / length
    logger.info(f"Test reconstruction loss: {test_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test BaseDataset")
    parser.add_argument(
        "--train_config",
        type=Path,
        default="configs/train_sae_librispeech.yaml",
        help="Config file for input audio files",
    )
    parser.add_argument(
        "--do_test_only",
        default=False,
        help="Whether to run testing after training",
        action="store_true",
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--codec_name", type=str, required=True)
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--n_latent", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    args = parser.parse_args()

    main(args)
