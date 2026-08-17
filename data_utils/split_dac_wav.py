import os
import sys
split_num = int(sys.argv[1])
data_root_dir = sys.argv[2]


def split_file_to_last(src_path: str, out_prefix: str, split_num: int):
    with open(src_path, "r") as f:
        lines = f.readlines()

    total = len(lines)
    base, rem = divmod(total, split_num)  # rem 會加到最後一份

    start = 0
    for i in range(split_num):
        size = base + (rem if i == split_num - 1 else 0)
        end = start + size

        with open(f"{out_prefix}_{i}", "w") as out_f:
            out_f.writelines(lines[start:end])

        start = end

    print(f"{src_path}: total={total}, base={base}, remainder_to_last={rem}")


for split in ["train", "validation", "test"]:
    data_dir = f"{data_root_dir}/{split}"
    output_dir = f"{data_dir}/split"
    os.makedirs(output_dir, exist_ok=True)

    split_file_to_last(
        src_path=f"{data_dir}/wav",
        out_prefix=f"{output_dir}/wav",
        split_num=split_num,
    )

    split_file_to_last(
        src_path=f"{data_dir}/index",
        out_prefix=f"{output_dir}/index",
        split_num=split_num,
    )