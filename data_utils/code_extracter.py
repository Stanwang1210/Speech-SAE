import argparse
import ctypes
import math
import os
import shlex
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml
from SoundCodec import codec
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils.custom_codec import load_custom_codec
from data_utils.dataset import BaseDataset, DACDataset, LibriSpeechDataset
from utils.logger import setup_logger


DATASET_TYPE = {
    "librispeech": LibriSpeechDataset,
    "default": BaseDataset,
    "dac": DACDataset,
}
SPLITS = ["train", "validation", "test"]
_shutdown_requested = False


def _request_shutdown(signum, _frame):
    """Turn termination signals into an exception so cleanup blocks run."""
    global _shutdown_requested
    _shutdown_requested = True
    raise KeyboardInterrupt(f"Received signal {signum}")


def _enable_parent_death_signal():
    """Ask Linux to terminate this process if its launcher disappears.

    Shell traps cannot run after SIGKILL. PR_SET_PDEATHSIG closes that gap by
    having the kernel send SIGTERM when this process's parent dies.
    """
    if not sys.platform.startswith("linux"):
        return

    pr_set_pdeathsig = 1
    parent_pid = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))

    # The parent may have died between getppid() and prctl().
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGTERM)


def _configure_worker_shutdown(_worker_id):
    """Give each DataLoader worker the same parent-death behavior."""
    _enable_parent_death_signal()



def trim_padding(codec_name, codes, original_num_samples, padded_num_samples):
    time_dim = 0 if codec_name.startswith("dac") else -1
    num_frames = math.ceil(
        original_num_samples / padded_num_samples * codes.shape[time_dim]
    )
    return codes[:num_frames] if time_dim == 0 else codes[..., :num_frames]


@torch.no_grad()
def main(args):
    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGHUP, _request_shutdown)
    _enable_parent_death_signal()

    with open(args.data_config, "r") as config_file:
        config = yaml.safe_load(config_file)

    split_index = args.split_index
    multiprocess = args.multiprocess
    data_dir = config.get("data_dir", "data")
    output_dir = config.get("output_dir", "data")
    feature_dir = args.feature_dir or config.get("feature_dir", "code")
    codec_lists = config.get("codec_lists", [])
    dataset_type = config.get("dataset_type", "default")
    batch_size = config.get("batch_size", 1)

    logger = setup_logger(log_dir=output_dir, log_file="extract_code.log")
    launch_cmd = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    logger.info(f"Launch command: {launch_cmd}")
    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")
    logger.info(f"Discrete code output namespace: {feature_dir}")

    dataset_class = DATASET_TYPE.get(dataset_type)
    if dataset_class is None:
        raise ValueError(
            f"Unknown dataset_type {dataset_type!r}. "
            f"Expected one of {sorted(DATASET_TYPE)}."
        )

    datasets = {
        split: dataset_class(
            data_dir=Path(data_dir) / split,
            split=split,
            split_index=split_index,
        )
        for split in SPLITS
    }
    data_loaders = {
        split: DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=False,
            collate_fn=datasets[split].collate_fn,
            worker_init_fn=_configure_worker_shutdown,
        )
        for split in SPLITS
    }

    executor = ThreadPoolExecutor(max_workers=16)
    futures = []

    try:
        for codec_name in codec_lists:
            logger.info(f"Extracting discrete codes for codec: {codec_name}")
            if codec_name not in codec.list_codec():
                logger.warning(
                    f"Loading codec {codec_name} from the custom implementation."
                )
                model = load_custom_codec(codec_name)
            else:
                model = codec.load_codec(codec_name)

            for split, data_loader in data_loaders.items():
                save_dir = Path(output_dir) / split / feature_dir / codec_name
                save_dir.mkdir(parents=True, exist_ok=True)

                if codec_name.startswith("dac") and multiprocess:
                    logger.info(
                        "Multiprocessing enabled for DAC codec %s on split %s "
                        "with split index %s.",
                        codec_name,
                        split,
                        split_index,
                    )
                    code_manifest_path = Path(output_dir) / split / (
                        f"split/{feature_dir}_{codec_name}_{split_index}"
                    )
                else:
                    code_manifest_path = (
                        Path(output_dir) / split / f"{feature_dir}_{codec_name}"
                    )

                code_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info(f"Code manifest save path: {code_manifest_path}")

                data_loader.dataset.set_sample_rate(model.model.sample_rate)
                logger.info(
                    f"{split.capitalize()} dataset size: {len(data_loader.dataset)}"
                )
                logger.info(
                    "Set sample rate to %s for %s dataset.",
                    data_loader.dataset.target_sample_rate,
                    split,
                )

                with open(code_manifest_path, "w") as code_manifest:
                    for ids, data_list, original_audio_shapes in tqdm(data_loader):
                        extracted = model.batch_extract_unit(data_list)
                        if len(extracted.units) != len(ids):
                            raise RuntimeError(
                                f"Codec returned {len(extracted.units)} units for "
                                f"a batch containing {len(ids)} items."
                            )

                        padded_num_samples = max(original_audio_shapes)
                        for item_id, original_num_samples, codes in zip(
                            ids, original_audio_shapes, extracted.units
                        ):
                            codes = trim_padding(
                                codec_name, codes, original_num_samples, padded_num_samples
                            ).cpu()

                            code_path = save_dir / f"{item_id}.pt"
                            code_manifest.write(f"{item_id} {code_path}\n")
                            futures.append(
                                executor.submit(torch.save, codes, code_path)
                            )

        for future in futures:
            future.result()
    finally:
        executor.shutdown(
            wait=not _shutdown_requested,
            cancel_futures=_shutdown_requested,
        )

    logger.info("Finished discrete code extraction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract and save discrete neural audio codec codes."
    )
    parser.add_argument(
        "--data_config",
        type=Path,
        default="configs/extract_voxprofile.yaml",
        help="Config file for input audio files.",
    )
    parser.add_argument(
        "--feature_dir",
        type=str,
        default=None,
        help="Output namespace, overriding config feature_dir (default: code).",
    )
    parser.add_argument(
        "--split_index",
        type=int,
        default=0,
        help="Split index for multiprocessing DAC extraction.",
    )
    parser.add_argument(
        "--multiprocess",
        action="store_true",
        help="Use split manifests for multiprocessing DAC extraction.",
    )
    main(parser.parse_args())
