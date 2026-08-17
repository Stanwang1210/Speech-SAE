import os
from pathlib import Path
import torch
import sys
from tqdm import tqdm

codec_name = sys.argv[1]
data_dir = sys.argv[2]
feature_dir = sys.argv[3]
SPLITS = ["train", "validation", "test"]
# SPLITS = ["logistic_train", "test"]
for split in SPLITS:
    
    save_data = {
        "ids": [],
        "data_list": [],
        "meta": {'codec_name': codec_name, "data_dir": data_dir, "split": f"{split}"}
    }
    codec_path_file = f"{data_dir}/{split}/{feature_dir}_{codec_name}"
    
    with open(codec_path_file, "r") as f_codec:
        lines = f_codec.readlines()
        for line in tqdm(lines):
            index, codec_path = line.strip().split(maxsplit=1)
            save_data["ids"].append(index)
            embedding = torch.load(codec_path, map_location="cpu")
            if embedding.dim() == 1:
                embedding = embedding.unsqueeze(0)
            save_data["data_list"].append(embedding)
            
    os.makedirs(f"{data_dir}/{split}/{feature_dir}/{codec_name}", exist_ok=True)
    save_path = f"{data_dir}/{split}/{feature_dir}/{codec_name}/packed_data.pt"
    torch.save(save_data, save_path)
    