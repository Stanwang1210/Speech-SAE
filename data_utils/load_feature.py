import torch
import argparse
from pathlib import Path
import yaml
from tqdm import tqdm

from torch.utils.data import DataLoader
from SoundCodec import codec

from data_utils.dataset import AccentSAEDataset

from utils.logger import setup_logger


def load_feature_from_unit_fn(codec_name):
    if codec_name.startswith("encodec"):
        return encodec_load_feature_from_unit
    else:
        raise NotImplementedError(
            f"load_feature_from_unit not implemented for codec: {codec_name}"
        )


@torch.no_grad()
def encodec_load_feature_from_unit(codec_model, units):
    """Load features from extracted unit using the codec model."""

    fr, bw = codec_model.model.frame_rate, codec_model.model.bandwidth
    n_q = codec_model.model.quantizer.get_num_quantizers_for_bandwidth(fr, bw)
    units = units.transpose(0, 1)  # [B, n_q, T]
    assert (
        units.shape[0] == n_q
    ), f"Expected units.shape[0]: {n_q}, but got {units.shape[0]}"
    feature = codec_model.model.quantizer.decode(units).transpose(1, 2)
    return feature  # [B, T, D]


def main(args):
    config = yaml.safe_load(open(args.data_config, "r"))
    data_dir = config.get("data_dir", "data")
    log_dir = config.get("log_dir", "load_feature")

    log_dir = Path(log_dir)
    attributes = config.get("attributes", [])
    codec_name = config.get("codec_name", "encodec_24k_6bps")
    batch_size = config.get("batch_size", 32)

    logger = setup_logger(log_dir=log_dir, log_file="load_feature.log")

    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    codec_model = codec.load_codec(codec_name)

    dataset = AccentSAEDataset(
        data_dir=data_dir,
        attributes=attributes,
        codec_name=codec_name,
        codec_model=codec_model,
        load_feature_from_unit_fn=load_feature_from_unit_fn(codec_name),
    )

    logger.info(f"Dataset size: {len(dataset)}")

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=dataset.collate_fn,
    )
    ids, batch_emb, attrs = next(iter(data_loader))

    logger.info(f"IDs: {ids}")
    logger.info(f"Batch Embeddings Shape: {batch_emb.shape}")
    logger.info(f"Attributes: {attrs}")
    logger.info("Finished testing Load Feature.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Test BaseDataset")
    parser.add_argument(
        "--data_config",
        type=Path,
        default="configs/extract_accent.yaml",
        help="Config file for input audio files",
    )
    args = parser.parse_args()

    main(args)
