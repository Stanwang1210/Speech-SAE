import os
import argparse
from pathlib import Path

import yaml
from data_utils.data_processor import *
from utils.logger import setup_logger

PROCESSOR = {
    "accent": AccentDataProcessor,
    "librispeech": LibriSpeechDataProcessor,
    "voxprofile": VoxProfileAccentDataProcessor,
    # Additional datasets can be added here
}


def preprocess(args):

    config = yaml.safe_load(open(args.data_config, "r"))
    logger = setup_logger(log_dir=config.get("output_dir", "logs"))
    logger.info(f"Data config file: {args.data_config}")
    logger.info(f"Loaded config: {config}")

    Processor = PROCESSOR.get(
        config.get("processor_type", "accent"), AccentDataProcessor
    )
    processor = Processor(**config)
    processor.load_data()

    logger.info("Process raw data successfully!")
    logger.info(f"Processed data is saved in {processor.output_dir}")
    logger.info(f"Processed attributes: {processor.attributes}")
    logger.info("Finished preprocessing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess audio data")
    parser.add_argument(
        "--data_config",
        type=Path,
        default="configs/data_config_accent.yaml",
        help="Config file for input audio files",
    )

    args = parser.parse_args()
    preprocess(args)
