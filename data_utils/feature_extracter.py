import os
import sys
import shlex
from typing import List
from pathlib import Path
import argparse
from tqdm import tqdm
import numpy as np
from concurrent.futures import ThreadPoolExecutor

import yaml
import torch
import torchaudio
from torch.utils.data import DataLoader

from SoundCodec import codec
from SoundCodec.base_codec.general import save_audio

from data_utils.dataset import BaseDataset, LibriSpeechDataset, DACDataset
from data_utils.custom_codec import load_custom_codec
from data_utils.load_feature import load_feature_from_unit_fn
from utils.logger import setup_logger

DATASET_TYPE = {
    "librispeech": LibriSpeechDataset,
    "default": BaseDataset,
    "dac": DACDataset,
}
SPLITS = ["train", "validation", "test"]  # This should be aligned in data processor


@torch.no_grad()
def main(args):

    config = yaml.safe_load(open(args.data_config, "r"))
    splt_index = args.split_index
    multiprocess = args.multiprocess
    data_dir = config.get("data_dir", "data")
    output_dir = config.get("output_dir", "data")
    feature_dir = config.get("feature_dir", "codec")
    codec_lists = config.get("codec_lists", [])
    dataset_type = config.get("dataset_type", "default")
    batch_size = config.get("batch_size", 1)

    logger = setup_logger(log_dir=output_dir, log_file="extract_feature.log")
    launch_cmd = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    logger.info(f"Launch command: {launch_cmd}")
    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    DATASET_CLASS = DATASET_TYPE.get(dataset_type, BaseDataset)

    datasets = {
        split: DATASET_CLASS(
            data_dir=Path(data_dir) / split,
            split=split,
            split_index=splt_index,
        )
        for split in SPLITS
    }

    data_loaders = {
        split: DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=False,
            num_workers=8,
            pin_memory=False,
            collate_fn=datasets[split].collate_fn,
        )
        for split in SPLITS
    }

    executor = ThreadPoolExecutor(max_workers=32)
    futures = []

    for codec_name in codec_lists:
        logger.info(f"Extracted features for codec: {codec_name}")
        load_custom = codec_name not in codec.list_codec()
        
        if load_custom:
            logger.warning(f"Load Codec {codec_name} from custom implementation.")
            model = load_custom_codec(codec_name)
        else:
            model = codec.load_codec(codec_name)

        for split, data_loader in data_loaders.items():
            save_dir = Path(output_dir) / split / feature_dir / codec_name
            os.makedirs(save_dir, exist_ok=True)
            if codec_name.startswith("dac") and multiprocess:
                logger.info(f"Multiprocessing enabled for DAC codec {codec_name} on split {split}, with split index {splt_index}.")
                f_codec_path = os.path.join(output_dir, split, f"split/{feature_dir}_{codec_name}_{splt_index}")
            else:
                f_codec_path = os.path.join(output_dir, split, f"{feature_dir}_{codec_name}")
                
            f_codec = open(f_codec_path, "w")
            logger.info('Feature file save path: {}'.format(f_codec_path))
                
            data_loader.dataset.set_sample_rate(model.model.sample_rate)

            logger.info(
                f"{split.capitalize()} Dataset size: {len(data_loader.dataset)}"
            )
            logger.info(
                f"Set sample rate to {data_loader.dataset.target_sample_rate} for {split} dataset."
            )
            logger.info(f"Extracting features for {split} dataset with codec {codec_name}...")
            for ids, data_list, original_audio_shapes in tqdm(data_loader):
                batch_extracted = model.batch_extract_unit(data_list)
                original_shapes = [o / max(original_audio_shapes) for o in original_audio_shapes]
                units = batch_extracted.units

                features = load_feature_from_unit_fn(codec_name)(
                    model, torch.stack(units)
                )
                original_shapes = [np.ceil(o * features.shape[1]) for o in original_shapes]
                for id, original_shape, feature in zip(ids, original_shapes, features):
                    f_codec.write(f"{id} {str(save_dir / f'{id}.pt')}\n")
                    futures.append(
                        executor.submit(
                            torch.save,
                            feature[:int(original_shape), :].cpu(),
                            save_dir / f"{id}.pt",
                        )
                    )

            f_codec.close()

    for future in futures:
        future.result()
    executor.shutdown(wait=True)
    logger.info("Finished feature extraction.")


@torch.no_grad()
def test_load_feature(args):

    config = yaml.safe_load(open(args.data_config, "r"))
    split_index = args.split_index
    data_dir = config.get("data_dir", "data")
    codec_lists = config.get("codec_lists", [])

    example_save_dir = Path("synthesize_examples")
    logger = setup_logger(log_dir=example_save_dir, log_file="test_load_feature.log")
    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    codec_name = codec_lists[0]  # Just test the first codec
    logger.info(f"Testing load_feature for codec: {codec_name}")

    example_idx = 0
    with open(Path(data_dir) / "wav", "r") as f:
        lines = f.readlines()
        wav_key, wav_path = lines[example_idx].strip().split()

    with open(Path(data_dir) / f"codec_{codec_name}", "r") as f:
        lines = f.readlines()
        codec_key, codec_path = lines[example_idx].strip().split()

    assert wav_key == codec_key, "Mismatch between wav and codec keys"
    logger.info(f"Using example key: {codec_key}")
    logger.info(f"Using example wav: {wav_path} and codec: {codec_path}")

    model = codec.load_codec(codec_name)
    unit = torch.load(codec_path, map_location=model.device)
    feature = load_feature_from_unit_fn(codec_name)(model, unit)

    # Test audio reconstruction from feature
    test_example = model.model.decoder(feature.transpose(1, 2)).cpu().numpy()
    logger.info(
        "Reconstructed audio from loaded feature: Shape {}".format(test_example.shape)
    )

    waveform, sample_rate = torchaudio.load(wav_path)
    data_item = {"audio": {"array": waveform.numpy()[-1], "sampling_rate": sample_rate}}
    logger.info("Loaded original audio: Shape {}".format(waveform.numpy().shape))
    # Reconstruct audio
    reconstructed_example = model.synth(data_item, local_save=False)["audio"]["array"]
    logger.info(
        "Directly reconstructed audio from original feature: Shape {}".format(
            reconstructed_example.shape
        )
    )

    os.makedirs(example_save_dir, exist_ok=True)
    save_audio(
        test_example,
        example_save_dir / f"test_{codec_name}.wav",
        sample_rate,
    )
    logger.info(f"Saved test example to {example_save_dir / f'test_{codec_name}.wav'}")

    save_audio(
        reconstructed_example,
        example_save_dir / f"reconstructed_{codec_name}.wav",
        sample_rate,
    )
    logger.info(
        f"Saved reconstructed example to {example_save_dir / f'reconstructed_{codec_name}.wav'}"
    )

    os.system(f'cp {wav_path} {example_save_dir / "original.wav"}')
    logger.info(f"Saved original waveform to {example_save_dir / 'original.wav'}")

    logger.info(
        f"Feature reconstructed and direct reconstructed examples are saved in {example_save_dir}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Test BaseDataset")
    parser.add_argument(
        "--data_config",
        type=Path,
        default="configs/extract_voxprofile.yaml",
        help="Config file for input audio files",
    )
    parser.add_argument("--split_index", type=int, default=0, help="For multiprocessing of DAC")
    parser.add_argument("--multiprocess", action="store_true", default=False, help="Whether to multiprocess feature extraction for DAC")
    args = parser.parse_args()

    main(args)

    # test_load_feature(args)
