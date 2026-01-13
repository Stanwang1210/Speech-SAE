import os
from typing import List
from pathlib import Path
import glob


class BaseDataProcessor:
    def __init__(
        self,
        data_dir: str,
        load_data_dir='data',
        attributes: List[str] = None,
        audio_suffixs: List[str] = [".wav"],
        **kwargs,
    ):
        self.data_dir = data_dir
        self.load_data_dir = load_data_dir
        self.attributes = attributes  # List of attribute names to
        self.audio_suffixs = audio_suffixs
        os.makedirs(self.load_data_dir, exist_ok=True)


class AccentDataProcessor(BaseDataProcessor):

    def __init__(
        self,
        data_dir,
        load_data_dir='data',
        attributes=None,
        audio_suffixs=[".wav"],
        **kwargs,
    ):
        super().__init__(data_dir, load_data_dir, attributes, audio_suffixs, **kwargs)

    def load_data(self):

        spks = os.listdir(self.data_dir)

        for spk in spks:
            spk_dir = Path(self.data_dir) / spk
            wav_files = []
            
            for suffix in self.audio_suffixs:
                wav_files.extend(glob.glob(str(spk_dir / "wav" / f"*{suffix}")))

            f_wav = open(os.path.join(self.load_data_dir, 'wav'), 'w') 
            f_index = open(os.path.join(self.load_data_dir, 'index'), 'w')
            f_attr = {}
            for attr in self.attributes:
                f_attr[attr] = open(os.path.join(self.load_data_dir, f'attr_{attr}'), 'w')
                
            for wav_file in wav_files:
                index = f"{spk}_{Path(wav_file).stem}"
                f_wav.write(f"{index} {os.path.abspath(wav_file)}\n")
                f_index.write(f"{index} {index}\n")

                # Load attributes if any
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