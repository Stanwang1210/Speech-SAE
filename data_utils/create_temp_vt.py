import os
import random
from pathlib import Path
from collections import defaultdict
import shutil


def speaker_id_from_filename(path: Path) -> str:
    # spk = parent folder name under train/
    # e.g. /train/af_aoede_us_phonemes/wav/xxx.wav -> af_aoede_us_phonemes
    return path.parent.parent.name


def main():
    root = Path("/data2/shihheng/Speech-SAE/SAE_DATA")
    train_dir = root / "train"
    valid_dir = root / "validation"
    test_dir = root / "test"
    audio_suffix = ".wav"

    random.seed(42)

    wavs = list(train_dir.rglob(f"*{audio_suffix}"))
    by_spk = defaultdict(list)
    for p in wavs:
        by_spk[speaker_id_from_filename(p)].append(p)

    valid_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for spk, files in by_spk.items():
        if len(files) == 0:
            continue

        random.shuffle(files)
        n = len(files)

        # 盡量各取 100，若不足則各取一半
        n_valid = min(100, n // 2)
        n_test = min(100, n - n_valid)

        valid_files = files[:n_valid]
        test_files = files[n_valid : n_valid + n_test]

        for src in valid_files:
            rel = src.relative_to(train_dir)
            dst = valid_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)

        for src in test_files:
            rel = src.relative_to(train_dir)
            dst = test_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)

    print("Done.")


if __name__ == "__main__":
    main()
