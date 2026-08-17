import os
import random
import tarfile
from typing import List
from pathlib import Path
import io
from urllib.parse import unquote
import soundfile as sf
import multiprocessing as mp
from tqdm import tqdm

from torch.utils.data import Dataset, IterableDataset, get_worker_info
import torchaudio
import numpy as np
import torch

from audiotools import AudioSignal

class BaseDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        max_len_in_second=30,
        **kwargs,
    ):
        self.data_dir = data_dir
        self.max_len_in_second = max_len_in_second
        self.index = []
        self.wav_paths = {}

        with open(os.path.join(self.data_dir, "index"), "r") as f_index:
            index_lines = f_index.readlines()
            self.index = sorted([line.strip().split()[0] for line in index_lines])

        with open(os.path.join(self.data_dir, "wav"), "r") as f_wav:
            wav_lines = f_wav.readlines()

            for line in wav_lines:
                index, wav_path = line.strip().split()
                self.wav_paths[index] = wav_path

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        index = self.index[idx]
        wav_path = self.wav_paths[index]

        return {
            "index": index,
            "wav_path": wav_path,
        }

    def set_sample_rate(self, sample_rate: int):
        self.target_sample_rate = sample_rate

    def collate_fn(self, batch):
        data_list = []
        ids = []
        original_shapes = []

        for item in batch:
            ids.append(item["index"])
            wav_t, sr = torchaudio.load(item["wav_path"])
            if sr != self.target_sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.target_sample_rate)
                wav_t = resampler(wav_t)
                sr = self.target_sample_rate

            wav_t = wav_t[-1, : self.max_len_in_second * sr]
            audio = wav_t.numpy()
            data_list.append(
                {
                    "audio": {
                        "array": audio,
                        "sampling_rate": sr,
                    }
                }
            )
            original_shapes.append(min(audio.shape[-1], self.max_len_in_second * self.target_sample_rate)   )

        return ids, data_list, original_shapes

class DACDataset(BaseDataset):
    
    def __init__(
        self,
        data_dir: str,
        split_index: int = 0,
        **kwargs,
    ):
        super().__init__(data_dir, **kwargs)
        self.split_index = split_index
        self.index = []
        self.wav_paths = {}
        with open(os.path.join(self.data_dir, f"split/index_{self.split_index}"), "r") as f_index:
            index_lines = f_index.readlines()
            self.index = sorted([line.strip().split()[0] for line in index_lines])

        with open(os.path.join(self.data_dir, f"split/wav_{self.split_index}"), "r") as f_wav:
            wav_lines = f_wav.readlines()

            for line in wav_lines:
                index, wav_path = line.strip().split()
                self.wav_paths[index] = wav_path


class LibriSpeechDataset(BaseDataset):

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        target_sample_rate: int = 24000,
        max_len_in_second: int = 30,
        **kwargs,
    ):

        from datasets import load_dataset, interleave_datasets, Audio

        self.data_dir = data_dir
        self.split = split
        self.target_sample_rate = target_sample_rate
        self.max_len_in_second = max_len_in_second
        datasets = []
        if split == "train":
            self.splits = ["train.clean.100", "train.clean.360", "train.other.500"]
        elif split == "validation":
            self.splits = ["validation.clean", "validation.other"]
        elif split == "test":
            self.splits = ["test.clean", "test.other"]

        else:
            self.splits = [split]

        for s in self.splits:
            ds = load_dataset(
                "openslr/librispeech_asr",
                "all",
                cache_dir=self.data_dir,
                split=s,
                streaming=False,
            )
            ds = ds.remove_columns(["file", "chapter_id", "text"])
            ds = ds.cast_column("audio", Audio(decode=False))
            datasets.append(ds)

        self.dataset = interleave_datasets(
            datasets,
            stopping_strategy="all_exhausted",
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        return self.dataset[idx]

    def set_sample_rate(self, sample_rate: int):
        self.target_sample_rate = sample_rate

    def collate_fn(self, batch):
        ids, data_list, original_shapes = [], [], []
        for item in batch:
            wav, sr = sf.read(io.BytesIO(item["audio"]["bytes"]))
            wav_t = torch.from_numpy(wav.astype("float32"))
            if wav_t.dim() == 2:
                wav_t = wav_t[:, -1]

            if sr != self.target_sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.target_sample_rate)
                wav_t = resampler(wav_t.unsqueeze(0)).squeeze(0)
                sr = self.target_sample_rate

            wav_t = wav_t[: self.max_len_in_second * sr]
            audio = wav_t.numpy()
            data_list.append({"audio": {"array": audio, "sampling_rate": sr}})
            ids.append(item["id"])
            original_shapes.append(audio.shape[-1])
        return ids, data_list, original_shapes


class SAEDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        codec_name: str = "encodec_24k_6bps",
        logger=None,
        **kwargs,
    ):
        self.codec_name = codec_name
        self.logger = logger
        self.data_dir = data_dir
        codec_file = os.path.join(self.data_dir, f"codec_{codec_name}")
        self.logger.info(f"Loading codec embedding from {codec_file }")

        with open(codec_file, "r") as f_codec:
            codec_lines = f_codec.readlines()
            self.codec_paths, self.index = {}, []
            
            for line in codec_lines:
                index, codec_path = line.strip().split()
                self.codec_paths[index] = codec_path
                self.index.append(index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        index = self.index[idx]
        codec_path = self.codec_paths[index]

        return {
            "index": index,
            "codec_path": codec_path,
        }

    def collate_fn(self, batch):
        embs = []
        for item in batch:
            emb = torch.load(item["codec_path"])  # (1, CODEBOOK_SIZE, T)
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            embs.append(emb)  # (1, D) average over time

        # Concat into batch tensor: (B, D)
        batch_emb = torch.cat(embs, dim=0)

        return batch_emb
    
    def collate_fn_with_ids(self, batch):
        embs, ids = [], []
        for item in batch:
            emb = torch.load(item["codec_path"])  # (1, CODEBOOK_SIZE, T)
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            embs.append(emb)  # (1, D) average over time
            ids.append(item["index"])

        # Concat into batch tensor: (B, D)
        batch_emb = torch.cat(embs, dim=0)

        return batch_emb, ids
    
class SAEPackDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        feature_dir: str,
        codec_name: str = "encodec_24k_6bps",
        logger=None,
        return_ids=False,
        **kwargs,
    ):
        self.codec_name = codec_name
        self.logger = logger
        self.data_dir = data_dir
        self.feature_dir = feature_dir
        self.return_ids = return_ids
        codec_file = self.get_codec_file()
        self.logger.info(f"Loading codec embedding from {codec_file }")
        self.logger.info(f"return_ids: {self.return_ids}")
        data = torch.load(codec_file, map_location="cpu")
        self.index = data["ids"]
        self.codecs = data["data_list"]
        
        metadata = data["meta"]
        self.logger.info(f"Loaded metadata: {metadata}")
        

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        if self.return_ids:
            return self.codecs[idx], self.index[idx] 
        else:
            return self.codecs[idx]

    def get_codec_file(self):
        return os.path.join(
            self.data_dir, f"{self.feature_dir}/{self.codec_name}/packed_data.pt"
        )


class TemporalSAEDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        codec_name: str = "encodec_24k_6bps",
        logger=None,
        return_ids=False,
        **kwargs,
    ):
        codec_file = os.path.join(data_dir, f"codec_temporal_{codec_name}")
        logger.info(f"Loading temporal codec embedding from {codec_file}")
        self.codec_paths, self.index = {}, []
        with open(codec_file, "r") as f_codec:
            
            for line in f_codec:
                index, codec_path = line.strip().split(maxsplit=1)
                self.codec_paths[index] = codec_path
                self.index.append(index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        index = self.index[idx]
        codec_path = self.codec_paths[index]
        return index, codec_path

    def collate_fn(self, batch):
        _, paths = zip(*batch)
        embs = [torch.load(path, map_location="cpu") for path in paths]
        return torch.cat(embs, dim=0)

    def collate_fn_with_ids(self, batch):
        ids, paths = zip(*batch)
        embs = [torch.load(path, map_location="cpu") for path in paths]
        ids = [index for index, emb in zip(ids, embs) for _ in range(len(emb))]
        return torch.cat(embs, dim=0), ids


class TemporalSAEShardDataset(IterableDataset):
    def __init__(
        self,
        data_dir: str,
        codec_name: str = "encodec_24k_6bps",
        logger=None,
        shuffle=True,
        shuffle_size=2048,
        **kwargs,
    ):
        shard_dir = Path(data_dir) / "codec_temporal_shards" / codec_name
        self.shards = sorted(shard_dir.glob("shard-*.tar"))
        self.length = int((shard_dir / "count").read_text())
        self.shuffle = shuffle
        self.shuffle_size = shuffle_size
        logger.info(f"Loading temporal codec shards from {shard_dir}")

    def __len__(self):
        return self.length

    def __iter__(self):
        worker = get_worker_info()
        worker_id, num_workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
        shards = self.shards[worker_id::num_workers]
        buffer = []

        if self.shuffle:
            random.shuffle(shards)

        for shard in shards:
            with tarfile.open(shard) as archive:
                for member in archive:
                    data = archive.extractfile(member).read()
                    emb = torch.load(io.BytesIO(data), map_location="cpu")
                    buffer.append((unquote(Path(member.name).stem), emb))

                    if self.shuffle and len(buffer) >= self.shuffle_size:
                        yield buffer.pop(random.randrange(len(buffer)))

        if self.shuffle:
            random.shuffle(buffer)
        yield from buffer

    def collate_fn(self, batch):
        _, embs = zip(*batch)
        return torch.cat(embs, dim=0)

    def collate_fn_with_ids(self, batch):
        ids, embs = zip(*batch)
        ids = [index for index, emb in zip(ids, embs) for _ in range(len(emb))]
        return torch.cat(embs, dim=0), ids

# class AccentRegressionDataset(SAEDataset):
    
#     def __init__(
#         self,
#         data_dir: str,
#         codec_name: str = "encodec_24k_6bps",
#         logger=None,
#         **kwargs,
#     ):
#         super().__init__(data_dir, codec_name, logger, **kwargs)
#         accent_file = os.path.join(self.data_dir, f"attr_accent")
#         self.logger.info(f"Loading accent labels from {accent_file}")
#         self.eng_accent = set(['English', 'Scottish', 'Welsh', 'Northern Irish'])
#         with open(accent_file, "r") as f_accent:
#             accent_lines = f_accent.readlines()
#             self.accents = {}
#             for line in accent_lines:
#                 index, accent = line.strip().split(maxsplit=1)
#                 if accent == "North America":
#                     self.accents[index] = 0
#                 elif accent in self.eng_accent:
#                     self.accents[index] = 1
#                 else:
#                     raise ValueError(f"Unknown accent: {accent}")
    
#     def collate_fn(self, batch):
#         ids, embs, accent = [], [], []
#         for item in batch:
#             emb = torch.load(item["codec_path"])  # (1, CODEBOOK_SIZE, T)
#             if emb.dim() == 1:
#                 emb = emb.unsqueeze(0)
#             embs.append(emb)  # (1, D) average over time
#             accent.append(self.accents[item["index"]])
#             ids.append(item["index"])

#         # Concat into batch tensor: (B, D)
#         batch_emb = torch.cat(embs, dim=0)

#         return batch_emb, torch.tensor(accent, dtype=torch.float32), ids

def download_commonaccent():
    from datasets import load_dataset

    ds = load_dataset(
        "DTU54DL/common-accent",
        cache_dir="/data/shihheng/datasets/common_accent",
        num_proc=32,
    )
    train_accent = ds["train"].unique("accent")
    test_accent = ds["test"].unique("accent")

    train_accent_filtered = ds["train"].filter(lambda x: "eng" in x["accent"].lower())
    test_accent_filtered = ds["test"].filter(lambda x: "eng" in x["accent"].lower())
    print("Train accents:", train_accent_filtered.unique("accent"))
    print("Test accents:", test_accent_filtered.unique("accent"))


def download_librispeech():

    from datasets import load_dataset

    load_dataset(
        "openslr/librispeech_asr",
        "all",
        cache_dir="/data/shihheng/datasets/librispeech",
        num_proc=32,
    )


if __name__ == "__main__":
    # download_librispeech()
    download_commonaccent()
