import os
from typing import List
from pathlib import Path
import argparse
from tqdm import tqdm

import yaml
import torch
from torch.utils.data import DataLoader
from SoundCodec import codec

from data_utils.dataset import BaseDataset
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
            
            for id, unit in zip(ids, batch_extracted['units']):
                f_codec.write(f"{id} {str(save_dir / f'{id}.pt')}\n")
                torch.save(unit.detach().cpu(), save_dir / f"{id}.pt")
                
        f_codec.close()
    logger.info("Finished feature extraction.")
            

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
