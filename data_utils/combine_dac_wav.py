import os

split_num = 16
for split in ["train", "validation", "test"]:
    codec_paths = {}
    data_dir = f'data/voxprofile_other/{split}'
    output_dir = f'data/voxprofile_other/{split}/split'
    
    for i in range(split_num):
        split_codec_path = os.path.join(output_dir, f"codec_dac_24k_{i}")
        with open(split_codec_path, 'r') as f:
        
            lines = f.readlines()
            
            for line in lines:
                index, codec_path = line.strip().split(maxsplit=1)
                codec_paths[index] = codec_path
    
    with open(os.path.join(data_dir, "codec_mimi"), 'r') as f:
        index_lines = f.readlines()
        indexs = [line.strip().split(maxsplit=1)[0] for line in index_lines]
    with open(os.path.join(data_dir, f"codec_dac_24k"), 'w') as out_f:
        for index in indexs:
            out_f.write(f"{index} {codec_paths[index]}\n")