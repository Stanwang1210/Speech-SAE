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
import shlex
import sys
from dataclasses import dataclass
from functools import partial
from typing import Callable, Iterable, Iterator
import argparse
from pathlib import Path
import yaml
from tqdm import tqdm, trange
import time
import json

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import triton
import triton.language as tl
import matplotlib.pyplot as plt
from contextlib import contextmanager

from SoundCodec import codec
from sparse_autoencoder.kernels import mse, normalized_mse

from data_utils.dataset import SAEDataset, SAEPackDataset, TemporalSAEDataset, TemporalSAEShardDataset
from data_utils.load_feature import load_feature_from_unit_fn
from utils.logger import setup_logger, CurveLogger
from utils.codec_dimension import CodecDimension
from data_utils.custom_codec import load_custom_codec
from src.sae_model import (
    FastAutoencoder,
    unit_norm_decoder_,
    unit_norm_decoder_grad_adjustment_,
)


d_model_table = CodecDimension()


def collate_packed_batch(batch, codec_name, discrete_input=False, return_ids=False):
    """Concatenate variable-length packed features or units without padding."""
    if return_ids:
        values, ids = zip(*batch)
    else:
        values = batch

    time_dim = 0 if not discrete_input or codec_name.startswith("dac") else -1
    lengths = [value.shape[time_dim] for value in values]
    flat_batch = torch.cat(values, dim=time_dim)
    
    

    # Unit decoders expect a batch dimension. All items are concatenated into
    # one sequence so decoding still requires only one codec forward pass.
    if discrete_input:
        flat_batch = flat_batch.unsqueeze(0)

    if not return_ids:
        return flat_batch

    flat_ids = [item_id for item_id, length in zip(ids, lengths) for _ in range(length)]
    return flat_batch, flat_ids


def prepare_acts_batch(batch, codec_model=None, feature_from_unit_fn=None):
    batch = batch.cuda(non_blocking=True)
    if feature_from_unit_fn is None:
        return batch.contiguous()

    features = feature_from_unit_fn(codec_model, batch)
    if features.dim() != 3 or features.shape[0] != 1:
        raise ValueError(
            "Expected decoded discrete units to have shape [1, T, D], "
            f"but got {tuple(features.shape)}"
        )
    return features.squeeze(0).contiguous()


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
    opt,
    auxk_coef,
    clip_grad=None,
    logger=None,
    codec_model=None,
    feature_from_unit_fn=None,
):
    sae_model.train()
    if logger is None:
        logger = CurveLogger(expdir="expdir_dummy")


    for i, flat_acts_train_batch in tqdm(enumerate(train_acts_iter), total=len(train_acts_iter)):
        flat_acts_train_batch = prepare_acts_batch(
            flat_acts_train_batch, codec_model, feature_from_unit_fn
        )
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

        loss.backward()
        unit_norm_decoder_(sae_model)
        unit_norm_decoder_grad_adjustment_(sae_model)

        opt.step()
        opt.zero_grad()


@torch.no_grad()
def validation_loop_(
    sae_model,
    valid_acts_iter,
    loss_fn,
    auxk_coef,
    logger=None,
    codec_model=None,
    feature_from_unit_fn=None,
):

    sae_model.eval()
    if logger is None:
        logger = CurveLogger(expdir="expdir_dummy")

    losses, length = [], 0
    for i, flat_acts_valid_batch in enumerate(valid_acts_iter):

        flat_acts_valid_batch = prepare_acts_batch(
            flat_acts_valid_batch, codec_model, feature_from_unit_fn
        )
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
    feature_dir = args.feature_dir
    exp_dir = args.exp_dir
    codec_name = args.codec_name
    discrete_input = args.discrete_input
    n_latent = int(args.n_latent)
    k = int(args.k)

    exp_dir = Path(exp_dir) / f"{codec_name}_nlatent{args.n_latent}_k{args.k}"
    if do_test_only:
        logger = setup_logger(log_dir=exp_dir, log_file="test.log")
    else:
        logger = setup_logger(log_dir=exp_dir, log_file="train.log")

    launch_cmd = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    logger.info(f"Launch command: {launch_cmd}")
    logger.info(f"Train config file: {args.train_config}")
    logger.info("Args:------------------------------------")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")
    logger.info("Config:------------------------------------")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
       
    d_model = d_model_table.get_d_model(codec_name) 
        
    batch_size = int(config.get("batch_size", 32))
    auxk = int(config.get("auxk", 256))
    epoch = int(config.get("epoch", 10))
    lr = float(config.get("lr", 1e-4))
    eps = float(config.get("eps", 6.25e-10))
    clip_grad = config.get("clip_grad", None)
    auxk_coef = float(config.get("auxk_coef", 1 / 32))
    dead_toks_threshold = int(config.get("dead_toks_threshold", 10000000))
    save_interval = int(config.get("save_interval", 10))

    logger.info("Resolved training hyperparameters:----------------")
    logger.info(f"  batch_size: {batch_size}")
    logger.info(f"  auxk: {auxk}")
    logger.info(f"  epoch: {epoch}")
    logger.info(f"  lr: {lr}")
    logger.info(f"  eps: {eps}")
    logger.info(f"  clip_grad: {clip_grad}")
    logger.info(f"  auxk_coef: {auxk_coef}")
    logger.info(f"  dead_toks_threshold: {dead_toks_threshold}")
    logger.info(f"  save_interval: {save_interval}")

    codec_model = None
    feature_from_unit = None
    if discrete_input:
        feature_from_unit = load_feature_from_unit_fn(codec_name)
        if codec_name in codec.list_codec():
            codec_model = codec.load_codec(codec_name)
        else:
            codec_model = load_custom_codec(codec_name)
        codec_model.model.eval()
        logger.info("Discrete input enabled; codec units will be decoded on the fly.")

    checkpoint_dir_path = exp_dir / "checkpoints"
    activation_dir_path = exp_dir / "activations"
    os.makedirs(checkpoint_dir_path, exist_ok=True)
    os.makedirs(activation_dir_path, exist_ok=True)
    checkpoint_path = checkpoint_dir_path / "best_model.pt"
    training_checkpoint_path = checkpoint_dir_path / "training_checkpoint.pt"
    model_config_path = checkpoint_dir_path / "model_config.json"
    if do_test_only:
        SPLITS = ["test"]
    else:
        SPLITS = ["train", "validation", "test"]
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

    dataset_class = SAEPackDataset
    datasets = {
        split: dataset_class(
            data_dir=Path(data_dir) / split,
            feature_dir=feature_dir,
            codec_name=codec_name,
            logger=logger,
            return_ids=split in ["test"],
        )
        for split in SPLITS
    }
    data_loaders = {
        split: DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=False,
            num_workers=8,
            prefetch_factor=2,
            pin_memory=True,
            persistent_workers=True,
            collate_fn=partial(
                collate_packed_batch,
                codec_name=codec_name,
                discrete_input=discrete_input,
                return_ids=split in ["logistic_train", "test"],
            ),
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
    
    if not do_test_only:
        opt = torch.optim.Adam(sae_model.parameters(), lr=lr, eps=eps, fused=True)
        curve_logger = CurveLogger(expdir=exp_dir / "curves")
        best_valid_loss, best_model, best_epoch = float("inf"), None, 0
        start_epoch = 0

        if Path(training_checkpoint_path).exists() :
            resume_state = torch.load(training_checkpoint_path, map_location="cpu")
            sae_model.load_state_dict(resume_state["model_state_dict"])
            opt.load_state_dict(resume_state["optimizer_state_dict"])
            start_epoch = resume_state["epoch"] + 1
            best_valid_loss = resume_state["best_valid_loss"]
            best_epoch = resume_state["best_epoch"]
            best_model = resume_state["best_model_state_dict"]
            logger.info(
                f"Resumed training from {training_checkpoint_path} at epoch {start_epoch}"
            )
            curve_logger.load()
            

        logger.info(f"Starting training !!")
        pbar = trange(start_epoch, epoch, initial=start_epoch, total=epoch)
        for current_epoch in pbar:
            training_loop_(
                sae_model,
                data_loaders["train"],
                compute_sae_loss,
                opt=opt,
                auxk_coef=auxk_coef,
                clip_grad=clip_grad,
                logger=curve_logger,
                codec_model=codec_model,
                feature_from_unit_fn=feature_from_unit,
            )

            valid_loss = validation_loop_(
                sae_model,
                data_loaders["validation"],
                compute_sae_loss,
                auxk_coef=auxk_coef,
                logger=curve_logger,
                codec_model=codec_model,
                feature_from_unit_fn=feature_from_unit,
            )
            pbar.set_description(f"Valid Loss = {valid_loss:.4f}")
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_epoch = current_epoch
                best_model = {
                    k: v.detach().cpu().clone()
                    for k, v in sae_model.state_dict().items()
                }
            curve_logger.draw()

            if (current_epoch + 1) % save_interval == 0 or current_epoch + 1 == epoch:
                torch.save(best_model, checkpoint_path)
                torch.save(
                    {
                        "epoch": current_epoch,
                        "model_state_dict": sae_model.state_dict(),
                        "optimizer_state_dict": opt.state_dict(),
                        "best_valid_loss": best_valid_loss,
                        "best_epoch": best_epoch,
                        "best_model_state_dict": best_model,
                    },
                    training_checkpoint_path,
                )
                logger.info(
                    f"Checkpoint saved with valid loss {best_valid_loss:.4f}; "
                    f"best epoch is {best_epoch}"
                )
                curve_logger.save()
        logger.info(f"Training finished !!")

    logger.info(f"Start testing phase !!")
    
    for split in ['test']:
        
        testing(
            activation_dir_path / split,
            checkpoint_path,
            data_loaders[split],
            model_config_path,
            logger,
            codec_model=codec_model,
            feature_from_unit_fn=feature_from_unit,
        )

    logger.info(f"Testing finished !!")

@torch.no_grad()
def testing(
    activation_dir_path,
    best_model_path,
    test_loader,
    model_config_path,
    logger,
    codec_model=None,
    feature_from_unit_fn=None,
):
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
    activation_dir_path.mkdir(exist_ok=True)
    all_inds, all_vals, all_ids = [], [], []
    for i, (flat_acts_test_batch, ids) in enumerate(test_loader):
        flat_acts_test_batch = prepare_acts_batch(
            flat_acts_test_batch, codec_model, feature_from_unit_fn
        )
        inds, vals = sae_model.inference(flat_acts_test_batch)
        all_ids.append(ids)
        all_vals.append(vals.cpu().numpy()) 
        all_inds.append(inds.cpu().numpy())
        
    np.save(activation_dir_path / "inds.npy", np.concatenate(all_inds, axis=0))
    np.save(activation_dir_path / "vals.npy", np.concatenate(all_vals, axis=0))
    np.save(activation_dir_path / "ids.npy", np.concatenate(all_ids, axis=0))
    logger.info(f"Saved test activations to {activation_dir_path}") 
    #     recons_loss, auxk_loss = compute_sae_loss(
    #         sae_model,
    #         flat_acts_test_batch,
    #         recons,
    #         info,
    #         auxk_coef=1 / 32,
    #         logger=None,
    #     )
    #     losses.append(recons_loss.item() * flat_acts_test_batch.shape[0])
    #     length += flat_acts_test_batch.shape[0]

    # test_loss = sum(losses) / length
    # logger.info(f"Test reconstruction loss: {test_loss:.4f}")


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
    parser.add_argument("--feature_dir", type=str, default='codec')
    parser.add_argument(
        "--discrete_input",
        action="store_true",
        help="Decode packed discrete codec units to continuous features on the fly.",
    )
    parser.add_argument("--codec_name", type=str, required=True)
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--n_latent", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument(
        "--resume_from_checkpoint",
        type=Path,
        default=None,
        help=(
            "Resume from a training_checkpoint.pt file, or initialize from a "
            "weights-only best_model.pt file."
        ),
    )
    args = parser.parse_args()

    main(args)
