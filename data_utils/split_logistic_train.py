import sys
import os
from pathlib import Path
import glob
codec_name = sys.argv[1]
data_root_dir = sys.argv[2]
feature_dir = sys.argv[3]

dev_dir = f'{data_root_dir}/validation'

codec_file = os.path.join(dev_dir, f"{feature_dir}_{codec_name}")
attr_files = glob.glob(os.path.join(dev_dir, f"{feature_dir}_attr_*"))
index_file = os.path.join(dev_dir, f"{feature_dir}_index")
with open(codec_file, "r") as f_codec:
    codec_lines = f_codec.readlines()
    codec_paths, indexs = {}, []
    
    for line in codec_lines:
        try:
            index, codec_path = line.strip().split(' ', maxsplit=1)
        except:
            print(f"Error parsing line: {line}")
            continue
        codec_paths[index] = codec_path
        indexs.append(index)
        
attrs = {}

for attr_file in attr_files:
    attr_name = Path(attr_file).stem
    with open(attr_file, "r") as f_attr:
        attr_lines = f_attr.readlines()
        attr_dict = {}
        for line in attr_lines: 
            try:
                index, attr_value = line.strip().split(maxsplit=1)
            except:
                index, attr_value = line.strip(), ""
            attr_dict[index] = attr_value
        attrs[attr_name] = attr_dict

        
logistic_train_dir = Path(dev_dir).parent / "logistic_train"
sae_dev_dir = Path(dev_dir).parent / "sae_validation"
logistic_train_dir.mkdir(exist_ok=True)
sae_dev_dir.mkdir(exist_ok=True)

f_ct = open(logistic_train_dir / f"{feature_dir}_{codec_name}", "w")
f_cd = open(sae_dev_dir / f"{feature_dir}_{codec_name}", "w")

index_exist = (logistic_train_dir / f"index").exists()

if not index_exist:
    f_it = open(logistic_train_dir / "index", "w")
    f_id = open(sae_dev_dir / "index", "w")
    f_attrs_t = [open(logistic_train_dir / f"{Path(attr_file).stem}", "w") for attr_file in attr_files]
    f_attrs_d = [open(sae_dev_dir / f"{Path(attr_file).stem}", "w") for attr_file in attr_files]

for i, idx in enumerate(indexs):
    codec_path = codec_paths[idx]
    if i % 2 == 0:
        f_ct.write(f"{idx} {codec_path}\n")
        
        if not index_exist:
            f_it.write(f"{idx} {idx}\n")
            for f_attr, attr_file in zip(f_attrs_t, attr_files):
                f_attr.write(f"{idx} {attrs[Path(attr_file).stem][idx]}\n")
    else:
        f_cd.write(f"{idx} {codec_path}\n")
        if not index_exist:
            f_id.write(f"{idx} {idx}\n")
            for f_attr, attr_file in zip(f_attrs_d, attr_files):
                f_attr.write(f"{idx} {attrs[Path(attr_file).stem][idx]}\n")