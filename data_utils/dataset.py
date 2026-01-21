import os
from typing import List
from pathlib import Path

from torch.utils.data import Dataset
import torchaudio
import numpy as np
import torch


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
            data_list.append({"audio": {"array": arr.numpy()[-1], "sampling_rate": sr}})

        return ids, data_list, attrs


class AccentSAEDataset(BaseDataset):
    def __init__(
        self,
        data_dir: str,
        codec_model,
        load_feature_from_unit_fn,
        attributes: List[str] = None,
        codec_name: str = "encodec_24k_6bps",
        **kwargs,
    ):
        super().__init__(data_dir, attributes, **kwargs)
        self.codec_name = codec_name
        self.codec_model = codec_model
        self.load_feature_from_unit_fn = load_feature_from_unit_fn
        with open(os.path.join(self.data_dir, f"codec_{codec_name}"), "r") as f_codec:
            codec_lines = f_codec.readlines()
            self.codec_paths = {}
            for line in codec_lines:
                index, codec_path = line.strip().split()
                self.codec_paths[index] = codec_path

    def __getitem__(self, idx):
        index = self.index[idx]
        codec_path = self.codec_paths[index]
        attrs = (
            {attr: self.attr_values[attr][index] for attr in self.attributes}
            if self.attributes
            else {}
        )

        return {
            "index": index,
            "codec_path": codec_path,
            "attributes": attrs,
        }

    def collate_fn(self, batch):
        ids = []
        attrs = {attr: [] for attr in self.attributes} if self.attributes else {}

        embs = []

        for item in batch:
            ids.append(item["index"])
            for attr in self.attributes:
                attrs[attr].append(item["attributes"][attr])
            code = torch.load(item["codec_path"])  # (1, CODEBOOK_SIZE, T)
            emb = self.load_feature_from_unit_fn(
                self.codec_model, code.to(self.codec_model.device)
            )

            # TODO: average pooling over time for now
            # Add some other pooling methods later
            embs.append(torch.mean(emb, dim=1))  # (1, D) average over time

        # Concat into batch tensor: (B, D)
        batch_emb = torch.cat(embs, dim=0)

        return ids, batch_emb, attrs
