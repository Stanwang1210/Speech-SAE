import os
import sys
split_num = int(sys.argv[1])  # Get the split number from command line arguments
data_root_dir = sys.argv[2]  # Get the data root directory from command line arguments
feature_dir = sys.argv[3]  # Get the feature directory from command line arguments
for split in ["train", "validation", "test"]:
    codec_paths = {}
    data_dir = f'{data_root_dir}/{split}'
    output_dir = f'{data_root_dir}/{split}/split'
    
    for i in range(split_num):
        split_codec_path = os.path.join(output_dir, f"{feature_dir}_dac_24k_{i}")
        with open(split_codec_path, 'r') as f:
        
            lines = f.readlines()
            
            for line in lines:
                index, codec_path = line.strip().split(maxsplit=1)
                codec_paths[index] = codec_path
    with open(os.path.join(data_dir, f"{feature_dir}_speech_tokenizer_16k"), 'r') as f:
        index_lines = f.readlines()
        indexs = [line.strip().split(maxsplit=1)[0] for line in index_lines]
    with open(os.path.join(data_dir, f"{feature_dir}_dac_24k"), 'w') as out_f:
        for index in indexs:
            out_f.write(f"{index} {codec_paths[index]}\n")