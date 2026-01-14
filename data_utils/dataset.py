import os
from typing import List
from pathlib import Path

from torch.utils.data import Dataset
import torchaudio

class BaseDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        attributes: List[str] = None,
        **kwargs,
    ):
        self.data_dir = data_dir
        self.attributes = attributes  # List of attribute names to load

        self.index = []
        self.wav_paths = {}
        self.attr_values = (
            {attr: {} for attr in self.attributes} if self.attributes else {}
        )

        with open(os.path.join(self.data_dir, "index"), "r") as f_index:
            index_lines = f_index.readlines()
            self.index = sorted([line.strip().split()[0] for line in index_lines])

        with open(os.path.join(self.data_dir, "wav"), "r") as f_wav:
            wav_lines = f_wav.readlines()

            for line in wav_lines:
                index, wav_path = line.strip().split()
                self.wav_paths[index] = wav_path

        for attr in self.attributes:
            with open(os.path.join(self.data_dir, f"attr_{attr}"), "r") as f_attr:
                attr_lines = f_attr.readlines()
                for line in attr_lines:
                    index, attr_value = line.strip().split()
                    self.attr_values[attr][index] = attr_value

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        index = self.index[idx]
        wav_path = self.wav_paths[index]
        attrs = (
            {attr: self.attr_values[attr][index] for attr in self.attributes}
            if self.attributes
            else {}
        )

        return {
            "index": index,
            "wav_path": wav_path,
            "attributes": attrs,
        }
        
    def collate_fn(self, batch):
        # batch: list of dicts from __getitem__
        data_list = []
        ids = []
        attrs = {attr: [] for attr in self.attributes} if self.attributes else {}

        for item in batch:
            ids.append(item["index"])
            for attr in self.attributes:
                attrs[attr].append(item["attributes"][attr])
            arr, sr = torchaudio.load(item["wav_path"])  # (1, N)
            data_list.append({'audio': {'array': arr.numpy()[-1], 'sampling_rate': sr}})

        return ids, data_list, attrs