import argparse
import csv
import os
import subprocess
import sys
from multiprocessing import Pool, current_process
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

VOX_PROFILE_MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "vox-profile-release"
    / "src"
    / "model"
    / "age_sex"
)
sys.path.insert(0, str(VOX_PROFILE_MODEL_DIR))
from wavlm_demographics import WavLMWrapper


def load_model():
    model = WavLMWrapper.from_pretrained("tiantiaf/wavlm-large-age-sex").cuda()
    return model.eval()


_MODEL = None


def visible_gpu_ids():
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices:
        return [gpu_id.strip() for gpu_id in cuda_visible_devices.split(",")]

    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [gpu_id.strip() for gpu_id in result.stdout.splitlines() if gpu_id.strip()]


def initialize_worker(gpu_ids):
    worker_index = current_process()._identity[0] - 1
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[worker_index % len(gpu_ids)]



def load_audio(path, max_duration=15.0):
    signal, sampling_rate = sf.read(path, dtype="float32")
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    max_samples = int(max_duration * sampling_rate)
    return signal[:max_samples], sampling_rate


def normalized_gender_scores(logits_gender):
    """Return P(female | not child) and P(male | not child).

    The model output order is [female, male, child].
    """
    logits = np.asarray(logits_gender).reshape(-1)
    if logits.size != 3:
        raise ValueError(
            f"Expected three gender logits [female, male, child], got {logits.shape}"
        )

    logits = logits[:2]
    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()
    return probabilities


def read_wav_scp(path):
    entries = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as wav_file:
        for line_number, line in enumerate(wav_file, start=1):
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Malformed entry at {path}:{line_number}")

            item_id, wav_path = parts
            if item_id in seen_ids:
                raise ValueError(f"Duplicate utterance ID in {path}: {item_id}")
            seen_ids.add(item_id)
            entries.append((item_id, wav_path))
    return entries


def classify_audio(wav_path):
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()

    signal, sampling_rate = load_audio(wav_path)
    signal = torch.from_numpy(signal).unsqueeze(0)
    if sampling_rate != 16000:
        signal = torchaudio.functional.resample(signal, sampling_rate, 16000)
    with torch.inference_mode():
        _, gender_logits = _MODEL(signal.cuda())
    return torch.softmax(gender_logits, dim=1).cpu().numpy().reshape(-1)


def classify_audio_paths(wav_paths, num_workers):
    if num_workers == 1:
        return [classify_audio(path) for path in tqdm(wav_paths)]

    gpu_ids = visible_gpu_ids()
    if not gpu_ids:
        raise RuntimeError("No visible GPUs found")

    with Pool(
        processes=min(num_workers, len(gpu_ids)),
        initializer=initialize_worker,
        initargs=(gpu_ids,),
    ) as pool:
        return list(
            tqdm(
                pool.imap(classify_audio, wav_paths, chunksize=8),
                total=len(wav_paths),
            )
        )


def classify_paired_wav_scps(
    original_wav_scp,
    codec_wav_scp,
    sae_wav_scp,
    female_to_male_wav_scp,
    male_to_female_wav_scp,
    output_dir,
    num_workers,
):
    original_entries = read_wav_scp(original_wav_scp)
    codec = dict(read_wav_scp(codec_wav_scp))
    sae = dict(read_wav_scp(sae_wav_scp))
    female_to_male = dict(read_wav_scp(female_to_male_wav_scp))
    male_to_female = dict(read_wav_scp(male_to_female_wav_scp))

    overlap = set(female_to_male) & set(male_to_female)
    if overlap:
        raise ValueError(
            f"Intervention SCPs contain overlapping IDs, including {next(iter(overlap))}"
        )

    interventions = {
        **{item_id: ("female", path) for item_id, path in female_to_male.items()},
        **{item_id: ("male", path) for item_id, path in male_to_female.items()},
    }
    original_ids = {item_id for item_id, _ in original_entries}
    for name, paths in (("Codec", codec), ("SAE", sae)):
        if set(paths) != original_ids:
            missing_ids = original_ids - set(paths)
            extra_ids = set(paths) - original_ids
            raise ValueError(
                f"{name}/original ID mismatch: {len(missing_ids)} missing, "
                f"{len(extra_ids)} extra"
            )

    extra_ids = set(interventions) - original_ids
    if extra_ids:
        raise ValueError(
            f"Intervention ID missing from original SCP: {next(iter(extra_ids))}"
        )

    paired_entries = []
    wav_paths = []
    for item_id, original_path in original_entries:
        intervention = interventions.get(item_id)
        if intervention is None:
            continue

        source_gender, intervention_path = intervention
        paired_entries.append(
            (
                item_id,
                source_gender,
                (original_path, codec[item_id], sae[item_id], intervention_path),
            )
        )

    paired_entries = paired_entries[::10]
    wav_paths = [path for _, _, paths in paired_entries for path in paths]

    score_iterator = iter(classify_audio_paths(wav_paths, num_workers))
    output_dir.mkdir(parents=True, exist_ok=True)
    gender_scp = output_dir / "gender.scp"
    mean_csv = output_dir / "mean_gender_logits.csv"
    totals = {gender: np.zeros(4, dtype=np.float64) for gender in ("female", "male")}
    counts = {gender: 0 for gender in ("female", "male")}

    with gender_scp.open("w", encoding="utf-8") as output_file:
        for item_id, source_gender, _ in paired_entries:
            female_scores = np.array(
                [
                    next(score_iterator)[0],
                    next(score_iterator)[0],
                    next(score_iterator)[0],
                    next(score_iterator)[0],
                ],
                dtype=np.float64,
            )
            totals[source_gender] += female_scores
            counts[source_gender] += 1
            output_file.write(
                f"{item_id} {source_gender} "
                + " ".join(f"{score:.8f}" for score in female_scores)
                + "\n"
            )

    with mean_csv.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "source_gender",
                "target_gender",
                "count",
                "original_female_mean",
                "codec_female_mean",
                "sae_female_mean",
                "intervention_female_mean",
            ]
        )
        for source_gender, target_gender in (("female", "male"), ("male", "female")):
            if counts[source_gender] == 0:
                raise ValueError(f"No {source_gender} intervention utterances found")
            means = totals[source_gender] / counts[source_gender]
            writer.writerow(
                [source_gender, target_gender, counts[source_gender]]
                + [f"{value:.8f}" for value in means]
            )

    skipped = len(original_entries) - sum(counts.values())
    print(f"Saved {sum(counts.values())} paired scores to {gender_scp}")
    print(f"Skipped {skipped} original utterances without an intervention")
    print(f"Saved mean scores to {mean_csv}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare original, codec, SAE, and gender-intervention wav.scp files."
        )
    )
    parser.add_argument("--original-wav-scp", type=Path, required=True)
    parser.add_argument("--codec-wav-scp", type=Path, required=True)
    parser.add_argument("--sae-wav-scp", type=Path, required=True)
    parser.add_argument("--female-to-male-wav-scp", type=Path, required=True)
    parser.add_argument("--male-to-female-wav-scp", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    if args.num_workers <= 0:
        parser.error("--num-workers must be positive")

    classify_paired_wav_scps(
        args.original_wav_scp,
        args.codec_wav_scp,
        args.sae_wav_scp,
        args.female_to_male_wav_scp,
        args.male_to_female_wav_scp,
        args.output_dir,
        args.num_workers,
    )


if __name__ == "__main__":
    main()
