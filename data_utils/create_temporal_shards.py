import argparse
import random
import tarfile
from pathlib import Path
from urllib.parse import quote
from tqdm import tqdm

NUM_SHARDS = 16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with args.index.open() as index_file:
        items = [line.strip().split(maxsplit=1) for line in index_file]

    random.Random(args.seed).shuffle(items)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for shard_id in range(NUM_SHARDS):
        shard_path = args.output_dir / f"shard-{shard_id:05d}.tar"
        with tarfile.open(shard_path, "w") as archive:
            for index, feature_path in tqdm(items[shard_id::NUM_SHARDS], desc=f"Shard {shard_id}"):
                archive.add(
                    feature_path,
                    arcname=f"{quote(index, safe='')}.pt",
                    recursive=False,
                )

    (args.output_dir / "count").write_text(str(len(items)))


if __name__ == "__main__":
    main()
