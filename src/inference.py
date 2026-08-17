import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import os

import torch
from tqdm import tqdm
from SoundCodec import codec
from SoundCodec.base_codec.general import save_audio, resample_audio

from data_utils.custom_codec import load_custom_codec
from data_utils.dataset import SAEPackDataset
from data_utils.load_feature import load_feature_from_unit_fn
from src.identify_feature import ATTRIBUTE_CRITERIA, load_labels
from src.sae_model import FastAutoencoder
from utils.logger import setup_logger


AUDIO_WRITER_COUNT = 12
AUDIO_SAVE_QUEUE_SIZE = AUDIO_WRITER_COUNT * 4


def load_codec(codec_name):
    if codec_name in codec.list_codec():
        codec_model = codec.load_codec(codec_name)
    else:
        codec_model = load_custom_codec(codec_name)
    codec_model.model.eval()
    return codec_model


def load_sae(sae_dir, device):
    checkpoint_dir = Path(sae_dir) / "checkpoints"
    with open(checkpoint_dir / "model_config.json", "r") as config_file:
        model_config = json.load(config_file)

    sae_model = FastAutoencoder(
        n_latent=model_config["n_latent"],
        d_model=model_config["d_model"],
        k=model_config["k"],
        auxk=model_config["auxk"],
        dead_steps_threshold=model_config["dead_steps_threshold"],
    ).to(device)
    state_dict = torch.load(checkpoint_dir / "best_model.pt", map_location="cpu")
    sae_model.load_state_dict(state_dict)
    sae_model.eval()
    return sae_model


@torch.no_grad()
def reconstruct_with_sae(
    sae_model, features, disabled_features=None, activated_features=None, alpha=1.0
):
    flat_features = features.reshape(-1, features.shape[-1]).contiguous()
    inds, vals = sae_model.inference(flat_features)
    vals = torch.relu(vals)

    if disabled_features:
        disabled = torch.tensor(disabled_features, device=inds.device)
        vals = vals.masked_fill(torch.isin(inds, disabled), -alpha)

    if activated_features:
        activated = torch.tensor(activated_features, device=inds.device)
        vals = vals.masked_fill(torch.isin(inds, activated), alpha)

    reconstructed = sae_model.decode_sparse(inds, vals)
    return reconstructed.reshape_as(features)


def load_attribute_features(path, n_latent, attribute):
    with open(path, "r") as feature_file:
        result = json.load(feature_file)

    if int(result["n_latent"]) != n_latent:
        raise ValueError(
            f"Feature file uses {result['n_latent']} latents, but the SAE uses "
            f"{n_latent}"
        )

    criterion = ATTRIBUTE_CRITERIA[attribute]
    if criterion is None:
        raise ValueError(f"Source and target criteria for {attribute} are not defined")
    source, target = criterion
    if result.get("attribute") != attribute:
        raise ValueError(
            f"Feature file uses {result.get('attribute')} attribute, but "
            f"{attribute} was requested"
        )
    if (result.get("source"), result.get("target")) != (source, target):
        raise ValueError(
            "Feature file source/target labels do not match the selected attribute"
        )

    return {
        source: [
            item["feature_id"]
            for item in result["comparisons"][f"{source}_to_{target}"]
        ],
        target: [
            item["feature_id"]
            for item in result["comparisons"][f"{target}_to_{source}"]
        ],
    }


def decode_features(codec_name, codec_model, features):
    if codec_name == "mimi":
        model = codec_model.model
        hidden_states = model.upsample(features.transpose(1, 2))
        hidden_states = model.decoder_transformer(
            hidden_states.transpose(1, 2), return_dict=False
        )[0].transpose(1, 2)
        decoded = model.decoder(hidden_states)
    else:
        decoded = codec_model.model.decoder(features.transpose(1, 2))

    return decoded.squeeze(0)


def get_sample_rate(codec_model):
    sample_rate = getattr(codec_model, "sampling_rate", None)
    if sample_rate is None:
        sample_rate = getattr(codec_model.model, "sample_rate", None)
    if sample_rate is None and hasattr(codec_model.model, "config"):
        sample_rate = getattr(codec_model.model.config, "sampling_rate", None)
    if sample_rate is None:
        raise ValueError("Could not determine the codec sample rate.")
    return sample_rate


def submit_audio_save(executor, pending, waveform, path, sample_rate):
    waveform = waveform.detach().cpu()
    if sample_rate != 16000:
        if waveform.ndim == 2 and waveform.shape[0] == 1:
            waveform = waveform.squeeze(0)
        waveform = resample_audio(waveform, sample_rate, 16000)
        sample_rate = 16000
    pending.add(executor.submit(save_audio, waveform, path, sample_rate))
    if len(pending) < AUDIO_SAVE_QUEUE_SIZE:
        return

    done, remaining = wait(pending, return_when=FIRST_COMPLETED)
    for future in done:
        future.result()
    pending.clear()
    pending.update(remaining)


@torch.no_grad()
def save_reconstructions(
    batch,
    codec_name,
    codec_model,
    sae_model,
    sample_rate,
    reconstruction_dirs,
    reconstruction_files,
    original_wav,
    original_text,
    audio_executor,
    audio_save_futures,
):
    """Batch SAE reconstruction without padding, then decode each item."""
    if any(features.ndim != 3 or features.shape[0] != 1 for _, _, features in batch):
        raise ValueError("Expected each codec feature tensor to have shape [1, T, D]")

    lengths = [features.shape[1] for _, _, features in batch]
    flat_features = torch.cat(
        [features.squeeze(0) for _, _, features in batch], dim=0
    ).contiguous()
    sae_features = reconstruct_with_sae(sae_model, flat_features)

    for (item_id, _, codec_features), item_sae_features in zip(
        batch, sae_features.split(lengths, dim=0)
    ):
        codec_path = reconstruction_dirs["codec"] / f"{item_id}.wav"
        codec_waveform = decode_features(codec_name, codec_model, codec_features)
        submit_audio_save(
            audio_executor,
            audio_save_futures,
            codec_waveform,
            codec_path,
            sample_rate,
        )
        reconstruction_files["codec"].write(
            f"{item_id} {os.path.abspath(codec_path)}\n"
        )

        sae_path = reconstruction_dirs["sae"] / f"{item_id}.wav"
        sae_waveform = decode_features(
            codec_name, codec_model, item_sae_features.unsqueeze(0)
        )
        submit_audio_save(
            audio_executor,
            audio_save_futures,
            sae_waveform,
            sae_path,
            sample_rate,
        )
        reconstruction_files["sae"].write(f"{item_id} {os.path.abspath(sae_path)}\n")

        original_path = reconstruction_dirs["original"] / f"{item_id}.wav"
        if not os.path.exists(original_path):
            os.symlink(original_wav[item_id], original_path)
        reconstruction_files["original"].write(f"{item_id} {original_wav[item_id]}\n")
        reconstruction_files["text"].write(f"{item_id} {original_text[item_id]}\n")


@torch.no_grad()
def save_steered_batch(
    batch,
    source,
    target,
    codec_name,
    codec_model,
    sae_model,
    attribute_features,
    alpha_list,
    sample_rate,
    intervention_dirs,
    intervention_wav_scps,
    audio_executor,
    audio_save_futures,
):
    """Steer valid feature frames in batches without introducing padding."""
    for label in (source, target):
        label_batch = [item for item in batch if item[1] == label]
        if not label_batch:
            continue

        if any(
            features.ndim != 3 or features.shape[0] != 1
            for _, _, features in label_batch
        ):
            raise ValueError(
                "Expected each codec feature tensor to have shape [1, T, D]"
            )
        lengths = [features.shape[1] for _, _, features in label_batch]
        flat_features = torch.cat(
            [features.squeeze(0) for _, _, features in label_batch], dim=0
        ).contiguous()
        inds, vals = sae_model.inference(flat_features)
        base_vals = torch.relu(vals)
        opposite_label = target if label == source else source
        disabled = torch.tensor(
            attribute_features[label], device=inds.device, dtype=inds.dtype
        )
        activated = torch.tensor(
            attribute_features[opposite_label], device=inds.device, dtype=inds.dtype
        )
        alpha_tensor = torch.tensor(
            alpha_list, device=base_vals.device, dtype=base_vals.dtype
        )[:, None, None]
        disabled_mask = torch.isin(inds, disabled)[None]
        activated_mask = torch.isin(inds, activated)[None]
        steered_vals = torch.where(disabled_mask, -alpha_tensor, base_vals[None])
        steered_vals = torch.where(activated_mask, alpha_tensor, steered_vals)

        num_alphas = len(alpha_list)
        all_inds = (
            inds[None]
            .expand(num_alphas, -1, -1)
            .reshape(-1, inds.shape[-1])
            .contiguous()
        )
        modified_features = sae_model.decode_sparse(
            all_inds,
            steered_vals.reshape(-1, inds.shape[-1]).contiguous(),
        ).reshape(num_alphas, flat_features.shape[0], flat_features.shape[1])

        for alpha, alpha_features in zip(alpha_list, modified_features):
            split_features = alpha_features.split(lengths, dim=0)
            for (item_id, _, _), item_features in zip(label_batch, split_features):
                modified_path = (
                    intervention_dirs[label] / f"alpha_{alpha}" / f"{item_id}.wav"
                )
                modified_waveform = decode_features(
                    codec_name, codec_model, item_features.unsqueeze(0)
                )
                submit_audio_save(
                    audio_executor,
                    audio_save_futures,
                    modified_waveform,
                    modified_path,
                    sample_rate,
                )
                intervention_wav_scps[alpha][label].write(
                    f"{item_id} {os.path.abspath(modified_path)}\n"
                )


@torch.no_grad()
def main(args):
    source, target = ATTRIBUTE_CRITERIA[args.attribute]

    save_dir = Path(args.sae_dir) / args.output_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    intervention_dirs = {}
    if args.run_steer:
        intervention_dirs = {
            source: save_dir / f"{source}_to_{target}",
            target: save_dir / f"{target}_to_{source}",
        }
        for directory in intervention_dirs.values():
            for alpha in args.alpha_list:
                (directory / f"alpha_{alpha}").mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir=save_dir, log_file="inference.log")
    logger.info(
        "Arguments:\n%s", json.dumps(vars(args), indent=2, sort_keys=True, default=str)
    )
    dataset = SAEPackDataset(
        data_dir=Path(args.data_dir) / args.split,
        feature_dir=args.feature_dir,
        codec_name=args.codec_name,
        logger=logger,
        return_ids=True,
    )
    codec_model = load_codec(args.codec_name)
    device = next(codec_model.model.parameters()).device

    feature_from_unit = load_feature_from_unit_fn(args.codec_name)
    sae_model = load_sae(args.sae_dir, device)
    attribute_features = None
    attribute_labels = {}
    if args.run_steer:
        attribute_feature_path = (
            args.attribute_features
            or Path(args.sae_dir) / f"{args.attribute}_features.json"
        )
        attribute_features = load_attribute_features(
            attribute_feature_path, sae_model.n_latent, args.attribute
        )
        label_path = (
            args.label_file or Path(args.data_dir) / args.split / f"attr_{args.attribute}"
        )
        attribute_labels = load_labels(label_path, args.attribute)

    sample_rate = get_sample_rate(codec_model)

    num_items = len(dataset)
    if args.max_samples is not None:
        num_items = min(num_items, args.max_samples)

    intervention_wav_scps = {}
    if args.run_steer:
        intervention_wav_scps = {
            alpha: {
                label: open(directory / f"alpha_{alpha}/wav.scp", "w")
                for label, directory in intervention_dirs.items()
            }
            for alpha in args.alpha_list
        }
    audio_executor = ThreadPoolExecutor(max_workers=AUDIO_WRITER_COUNT)
    audio_save_futures = set()

    if args.reconstruct:
        reconstruction_dirs = {
            name: save_dir / name for name in ("sae", "codec", "original")
        }
        for directory in reconstruction_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        reconstruction_files = {
            "sae": open(reconstruction_dirs["sae"] / "wav.scp", "w"),
            "codec": open(reconstruction_dirs["codec"] / "wav.scp", "w"),
            "original": open(reconstruction_dirs["original"] / "wav.scp", "w"),
            "text": open(reconstruction_dirs["original"] / "text", "w"),
        }

        original_wav, original_text = {}, {}
        with open(Path(args.data_dir) / args.split / "wav", "r") as wav_file:
            for line in wav_file:
                item_id, wav_path = line.strip().split()
                original_wav[item_id] = wav_path

        with open(Path(args.data_dir) / args.split / "attr_text", "r") as text_file:
            for line in text_file:
                try:
                    item_id, text = line.strip().split(maxsplit=1)
                except ValueError:
                    item_id, text = line.strip(), ""
                original_text[item_id] = text

    batch_size = args.num_workers
    logger.info(
        "Running inference for %d items with %s (batch size: %d).",
        num_items,
        args.codec_name,
        batch_size,
    )
    batch = []
    count = 0
    for index in tqdm(range(num_items)):
        # if count % 10 != 0:
        #     count += 1
        #     continue
        count += 1
        
        inputs, item_id = dataset[index]
        inputs = inputs.to(device)

        label = source
        if args.run_steer:
            label = attribute_labels.get(item_id)
            if label not in (source, target):
                continue

        codec_features = feature_from_unit(codec_model, inputs.unsqueeze(0))
        batch.append((item_id, label, codec_features))
        if len(batch) == batch_size:
            if args.reconstruct:
                save_reconstructions(
                    batch,
                    args.codec_name,
                    codec_model,
                    sae_model,
                    sample_rate,
                    reconstruction_dirs,
                    reconstruction_files,
                    original_wav,
                    original_text,
                    audio_executor,
                    audio_save_futures,
                )
            if args.run_steer:
                save_steered_batch(
                    batch,
                    source,
                    target,
                    args.codec_name,
                    codec_model,
                    sae_model,
                    attribute_features,
                    args.alpha_list,
                    sample_rate,
                    intervention_dirs,
                    intervention_wav_scps,
                    audio_executor,
                    audio_save_futures,
                )
            batch.clear()

    if batch:
        if args.reconstruct:
            save_reconstructions(
                batch,
                args.codec_name,
                codec_model,
                sae_model,
                sample_rate,
                reconstruction_dirs,
                reconstruction_files,
                original_wav,
                original_text,
                audio_executor,
                audio_save_futures,
            )
        if args.run_steer:
            save_steered_batch(
                batch,
                source,
                target,
                args.codec_name,
                codec_model,
                sae_model,
                attribute_features,
                args.alpha_list,
                sample_rate,
                intervention_dirs,
                intervention_wav_scps,
                audio_executor,
                audio_save_futures,
            )

    audio_executor.shutdown(wait=True)
    for future in audio_save_futures:
        future.result()

    if args.reconstruct:
        logger.info("Saved sae-reconstructed audio to %s", reconstruction_dirs["sae"])
        logger.info("Saved codec-decoded audio to %s", reconstruction_dirs["codec"])
        for output_file in reconstruction_files.values():
            output_file.close()
    if args.run_steer:
        logger.info(
            "Disabled %s features, activated %s features and saved results to %s",
            source,
            target,
            intervention_dirs[source],
        )
        logger.info(
            "Disabled %s features, activated %s features, and saved results to %s",
            target,
            source,
            intervention_dirs[target],
        )
        for alpha in args.alpha_list:
            for wav_scp in intervention_wav_scps[alpha].values():
                wav_scp.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Decode test codec representations with or without an SAE."
    )
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--feature_dir", type=str, default="codec")
    parser.add_argument("--codec_name", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, default="reconstruct_audio")
    parser.add_argument(
        "--sae_dir",
        type=Path,
        required=True,
        help="SAE experiment directory containing checkpoints/.",
    )
    parser.add_argument(
        "--attribute",
        choices=tuple(ATTRIBUTE_CRITERIA),
        default="gender",
        help="Attribute to steer (default: gender).",
    )
    parser.add_argument(
        "--attribute-features",
        dest="attribute_features",
        type=Path,
        default=None,
        help="Feature JSON (default: <sae_dir>/<attribute>_features.json).",
    )
    parser.add_argument(
        "--label-file",
        dest="label_file",
        type=Path,
        default=None,
        help="Label file (default: <data_dir>/<split>/attr_<attribute>).",
    )
    parser.add_argument(
        "--reconstruct",
        action="store_true",
        help="Write original, codec, and SAE reconstructions.",
    )
    parser.add_argument(
        "--run-steer",
        dest="run_steer",
        action="store_true",
        help="Generate attribute-steered audio.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optionally limit the number of test items.",
    )
    parser.add_argument(
        "--num_workers",
        "--batch_size",
        dest="num_workers",
        type=int,
        default=12,
        help="Steering batch size (option name retained for compatibility).",
    )
    parser.add_argument(
        "--alpha_list",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 5.0, 10.0],
        help="List of alpha values for steering",
    )
    args = parser.parse_args()
    if args.num_workers <= 0:
        parser.error("--num_workers must be positive")
    if not args.reconstruct and not args.run_steer:
        parser.error("select at least one action: --reconstruct or --run-steer")
    if ATTRIBUTE_CRITERIA[args.attribute] is None:
        parser.error(f"source and target criteria for {args.attribute} are not defined")
    main(args)
