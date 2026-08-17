import os
from typing import List
from pathlib import Path
import glob
import json
from tqdm import tqdm


class BaseDataProcessor:
    def __init__(
        self,
        data_dir: str,
        output_dir="data",
        attributes: List[str] = None,
        audio_suffixs: List[str] = [".wav"],
        **kwargs,
    ):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.attributes = attributes  # List of attribute names to
        self.audio_suffixs = audio_suffixs
        os.makedirs(self.output_dir, exist_ok=True)


class LibriSpeechDataProcessor(BaseDataProcessor):
    def __init__(
        self,
        data_dir,
        output_dir="data",
        attributes=None,
        audio_suffixs=[".flac"],
        **kwargs,
    ):
        super().__init__(data_dir, output_dir, attributes, audio_suffixs, **kwargs)

    def load_data(self):

        from datasets import load_dataset, Audio

        ds = load_dataset(
            "openslr/librispeech_asr", "clean", cache_dir=self.data_dir, streaming=True
        )
        ds = ds.cast_column("audio", Audio(decode=False))
        a = next(iter(ds["test"]))
        print(a)


class AccentDataProcessor(BaseDataProcessor):

    def __init__(
        self,
        data_dir,
        output_dir="data",
        attributes=None,
        audio_suffixs=[".wav"],
        splits=["train", "validation", "test"],
        **kwargs,
    ):
        super().__init__(data_dir, output_dir, attributes, audio_suffixs, **kwargs)
        self.splits = splits

    def load_data(self):

        for split in self.splits:

            data_dir = Path(self.data_dir) / split
            output_dir = Path(self.output_dir) / split
            os.makedirs(output_dir, exist_ok=True)
            spks = sorted(os.listdir(data_dir))

            f_wav = open(output_dir / "wav", "w")
            f_index = open(output_dir / "index", "w")
            f_attr = {}
            for attr in self.attributes:
                f_attr[attr] = open(output_dir / f"attr_{attr}", "w")

            for spk in spks:
                spk_dir = data_dir / spk
                wav_files, index = [], []

                for suffix in self.audio_suffixs:
                    wav_files.extend(glob.glob(str(spk_dir / "wav" / f"*{suffix}")))

                wav_files = sorted(wav_files)
                indexs = [f"{spk}_{Path(wav_file).stem}" for wav_file in wav_files]

                for index, wav_file in zip(indexs, wav_files):
                    f_wav.write(f"{index} {os.path.abspath(wav_file)}\n")
                    f_index.write(f"{index} {index}\n")
                    for attr in self.attributes:
                        if attr == "spk":
                            attr_value = spk
                        elif attr == "gender":
                            attr_value = spk[1]
                        elif attr == "accent":
                            attr_value = spk.split("_")[2]
                        else:
                            continue
                        f_attr[attr].write(f"{index} {attr_value}\n")

            f_wav.close()
            f_index.close()
            for attr in self.attributes:
                f_attr[attr].close()


class VoxProfileAccentDataProcessor:
    def __init__(
        self,
        data_dir="SAE_DATA/arts-eval",
        output_dir="data",
        attributes=None,
        select_accents=None,
        **kwargs,
    ):

        self.data_dir = data_dir
        self.output_dir = output_dir
        self.attributes = attributes  # List of attribute names to
        self.select_accents = set(select_accents)
        self.split_mapping = {"train": "train", "dev": "validation", "test": "test"}
        os.makedirs(self.output_dir, exist_ok=True)

        with open(Path(self.data_dir) / "arts_eval.json", "r") as f:
            self.metadata = json.load(f)

    def load_data(self):

        for split, data in self.metadata.items():

            output_dir = Path(self.output_dir) / self.split_mapping[split]
            os.makedirs(output_dir, exist_ok=True)
            wav_files, index, attrs = [], [], {attr: [] for attr in self.attributes}
            for d in tqdm(data):
                if self.select_accents is not None and d[6] not in self.select_accents:
                    continue
                wav_files.append(Path(self.data_dir) / d[0] / d[1])
                index.append(d[1].split(".")[0])

                for attr in self.attributes:
                    if attr == "spk":
                        attr_value = d[2]
                        if attr_value == "":
                            attr_value = "unknown"
                    elif attr == "text":
                        attr_value = d[3]
                    elif attr == "age":
                        attr_value = d[4]
                    elif attr == "gender":
                        attr_value = d[5]
                    elif attr == "accent":
                        attr_value = d[6]

                    else:
                        continue
                    attrs[attr].append(attr_value)

            f_wav = open(output_dir / "wav", "w")
            f_index = open(output_dir / "index", "w")
            f_attr = {}
            for attr in self.attributes:
                f_attr[attr] = open(output_dir / f"attr_{attr}", "w")

            for wav_file, idx in zip(wav_files, index):
                f_wav.write(f"{idx} {os.path.abspath(wav_file)}\n")
                f_index.write(f"{idx} {idx}\n")

            for attr in self.attributes:
                for idx, attr_value in zip(index, attrs[attr]):
                    f_attr[attr].write(f"{idx} {attr_value}\n")
