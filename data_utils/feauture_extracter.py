import os
from typing import List
from pathlib import Path
import argparse
from tqdm import tqdm

import yaml
import torch
import torchaudio
from torch.utils.data import DataLoader

from SoundCodec import codec
from SoundCodec.base_codec.general import save_audio

from data_utils.dataset import BaseDataset
from data_utils.load_feature import load_feature_from_unit
from utils.logger import setup_logger


def main(args):

    config = yaml.safe_load(open(args.data_config, "r"))
    data_dir = config.get("data_dir", "data")
    output_dir = config.get("output_dir", "data")
    feature_dir = config.get("feature_dir", "codec")
    attributes = config.get("attributes", [])
    codec_lists = config.get("codec_lists", [])
    batch_size = config.get("batch_size", 1)

    logger = setup_logger(log_dir=data_dir, log_file="extract_feature.log")

    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    dataset = BaseDataset(
        data_dir=data_dir,
        attributes=attributes,
    )

    logger.info(f"Dataset size: {len(dataset)}")

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
        collate_fn=dataset.collate_fn,
    )

    for codec_name in codec_lists:
        logger.info(f"Extracted features for codec: {codec_name}")
        f_codec = open(os.path.join(output_dir, f"codec_{codec_name}"), "w")

        model = codec.load_codec(codec_name)
        save_dir = Path(output_dir) / feature_dir / codec_name
        os.makedirs(save_dir, exist_ok=True)

        for ids, data_list, attr in tqdm(data_loader):

            batch_extracted = model.batch_extract_unit(data_list).to_dict()

            for id, stuff_for_synth in zip(ids, batch_extracted["stuff_for_synth"]):
                f_codec.write(f"{id} {str(save_dir / f'{id}.pt')}\n")
                stuff_for_synth[0][0][0] = stuff_for_synth[0][0][0].detach().cpu()
                torch.save(stuff_for_synth, save_dir / f"{id}.pt")

        f_codec.close()
    logger.info("Finished feature extraction.")


def synthesize_example(args):

    # test whether extracted codec can reconstruct audio
    config = yaml.safe_load(open(args.data_config, "r"))
    data_dir = config.get("data_dir", "data")
    example_save_dir = Path("synthesize_examples")
    codec_lists = config.get("codec_lists", [])

    logger = setup_logger(log_dir=example_save_dir, log_file="synthesize_example.log")

    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    codec_name = codec_lists[0]  # Just test the first codec
    logger.info(f"Synthesizing example for codec: {codec_name}")
    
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
    stuff_for_synth = torch.load(codec_path, map_location=model.device)
    stuff_for_synth[0][0].append(None)
    test_example = model.decode_unit(stuff_for_synth)

    waveform, sample_rate = torchaudio.load(wav_path)
    data_item = {"audio": {"array": waveform.numpy()[-1], "sampling_rate": sample_rate}}
    # Reconstruct audio
    reconstructed = model.synth(data_item, local_save=False)["audio"]["array"]

    os.makedirs(example_save_dir, exist_ok=True)
    save_audio(
        test_example,
        example_save_dir / f"test_{codec_name}.wav",
        sample_rate,
    )
    logger.info(f"Synthesized example is saved in {example_save_dir / f'test_{codec_name}.wav'}")
    
    save_audio(
        reconstructed,
        example_save_dir / f"reconstructed_{codec_name}.wav",
        sample_rate,
    )
    logger.info(f"Reconstructed example is saved in {example_save_dir / f'reconstructed_{codec_name}.wav'}")
    
    os.system(f'cp {wav_path} {example_save_dir / "original.wav"}')
    logger.info(f"Original waveform is saved in {example_save_dir / 'original.wav'}")
    logger.info(f"Synthesized and reconstructed examples are saved in {example_save_dir}")


@torch.no_grad()
def test_load_feature(args):

    config = yaml.safe_load(open(args.data_config, "r"))
    data_dir = config.get("data_dir", "data")
    codec_lists = config.get("codec_lists", [])

    example_save_dir = Path("load_feature_examples")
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
    unit, original_shape = torch.load(codec_path, map_location=model.device)
    feature = load_feature_from_unit(codec_name, model, unit[0][0])

    # Test audio reconstruction from feature
    out = model.model.decoder(feature.transpose(1, 2))
    test_example = out[:, :, :original_shape].cpu().numpy()

    waveform, sample_rate = torchaudio.load(wav_path)
    data_item = {"audio": {"array": waveform.numpy()[-1], "sampling_rate": sample_rate}}
    # Reconstruct audio
    reconstructed_example = model.synth(data_item, local_save=False)["audio"]["array"]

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
    logger.info(f"Saved reconstructed example to {example_save_dir / f'reconstructed_{codec_name}.wav'}")
    
    os.system(f'cp {wav_path} {example_save_dir / "original.wav"}')
    logger.info(f"Saved original waveform to {example_save_dir / 'original.wav'}")
    
    logger.info(f"Feature reconstructed and direct reconstructed examples are saved in {example_save_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Test BaseDataset")
    parser.add_argument(
        "--data_config",
        type=Path,
        default="configs/extract_accent.yaml",
        help="Config file for input audio files",
    )
    args = parser.parse_args()

    # main(args)
    synthesize_example(args)
    test_load_feature(args)
