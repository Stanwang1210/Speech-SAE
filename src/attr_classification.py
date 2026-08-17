"""Evaluate gender, age, or accent interventions from paired ``wav.scp`` files.

The input/output pipeline is common to every attribute. Only the two model
adapters differ: gender/age use the ONNX demographic model and accent uses
WhisperAccent.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


SAMPLE_RATE = 16_000
MAX_AUDIO_SAMPLES = 15 * SAMPLE_RATE
SAMPLE_STRIDE = 10

GENDER_AGE_MODEL_PATH = Path("gender_age_model_checkpoints/model_24/model.onnx")
GENDER_AGE_BATCH_MODEL_PATH = GENDER_AGE_MODEL_PATH.with_name("model.batch.onnx")

ACCENT_MODEL_ID = "tiantiaf/whisper-large-v3-broad-accent"
ACCENT_MODEL_CLASSES = ("British Isles", "North America", "Other")


def normalized_gender_scores(logits: np.ndarray) -> np.ndarray:
    """Return ``[P(female | not child), P(male | not child)]``."""
    logits = np.asarray(logits).reshape(-1)
    if logits.size != 3:
        raise ValueError(
            f"Expected three gender logits [female, male, child], got {logits.shape}"
        )
    binary_logits = logits[:2]
    probabilities = np.exp(binary_logits - np.max(binary_logits))
    return probabilities / probabilities.sum()


def age_in_years(logits: np.ndarray) -> float:
    logits = np.asarray(logits).reshape(-1)
    if logits.size != 1:
        raise ValueError(f"Expected one age value, got {logits.shape}")
    return float(logits[0] * 100.0)


def normalized_accent_scores(logits: np.ndarray) -> np.ndarray:
    
    """Return binary probabilities in ``[US, UK]`` order."""
    logits = np.asarray(logits).reshape(-1)
    if logits.size != len(ACCENT_MODEL_CLASSES):
        raise ValueError(
            "Expected three accent logits "
            f"{list(ACCENT_MODEL_CLASSES)}, got {logits.shape}"
        )
    # The model order is [British Isles, North America, Other]; exclude Other.
    binary_logits = logits[[1, 0]]
    probabilities = np.exp(binary_logits - np.max(binary_logits))
    return probabilities / probabilities.sum()


Score = float | np.ndarray


@dataclass(frozen=True)
class MeasureConfig:
    model_name: str
    groups: tuple[str, str]
    score_transform: Callable[[np.ndarray], Score]
    primary_index: int | None
    model_output: str | None = None


MEASURE_CONFIGS = {
    "gender": MeasureConfig(
        model_name="gender_age",
        groups=("female", "male"),
        score_transform=normalized_gender_scores,
        primary_index=0,
        model_output="logits_gender",
    ),
    "age": MeasureConfig(
        model_name="gender_age",
        groups=("young", "senior"),
        score_transform=age_in_years,
        primary_index=None,
        model_output="logits_age",
    ),
    "accent": MeasureConfig(
        model_name="accent",
        groups=("US", "UK"),
        score_transform=normalized_accent_scores,
        primary_index=0,
    ),
}


def load_audio(path: str | Path) -> np.ndarray:
    """Load a mono, 16 kHz signal limited to the first 15 seconds."""
    signal, sampling_rate = sf.read(path, dtype="float32")
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if sampling_rate != SAMPLE_RATE:
        gcd = np.gcd(sampling_rate, SAMPLE_RATE)
        signal = resample_poly(signal, SAMPLE_RATE // gcd, sampling_rate // gcd)
    return np.asarray(signal[:MAX_AUDIO_SAMPLES], dtype=np.float32)


def prepare_gender_age_batch_model() -> None:
    """Create the dynamic-batch ONNX checkpoint when it is missing."""
    if GENDER_AGE_BATCH_MODEL_PATH.exists():
        return
    if not GENDER_AGE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing gender/age model: {GENDER_AGE_MODEL_PATH}")

    import onnx

    model = onnx.load(GENDER_AGE_MODEL_PATH, load_external_data=False)
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.shape.dim[0].dim_param = "batch_size"
    onnx.save(model, GENDER_AGE_BATCH_MODEL_PATH)


class GenderAgeModel:
    """Run batched gender or age inference with ONNX Runtime."""

    def __init__(self) -> None:
        prepare_gender_age_batch_model()
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(GENDER_AGE_BATCH_MODEL_PATH),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    def predict(self, wav_paths: list[str], config: MeasureConfig) -> np.ndarray:
        if config.model_output is None:
            raise ValueError("The gender/age model requires an ONNX output name")

        signals = [load_audio(path) for path in wav_paths]
        max_length = max(signal.size for signal in signals)
        batch = np.zeros((len(signals), max_length), dtype=np.float32)
        for index, signal in enumerate(signals):
            batch[index, : signal.size] = signal
        return np.asarray(
            self._session.run([config.model_output], {"signal": batch})[0]
        )


class AccentModel:
    """Adapter for the WhisperAccent model."""

    def __init__(self) -> None:
        self._model = None

    @staticmethod
    def _load_model():
        import torch

        model_dir = (
            Path(__file__).resolve().parents[1]
            / "vox-profile-release"
            / "src"
            / "model"
            / "accent"
        )
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from whisper_accent import WhisperWrapper

        return WhisperWrapper.from_pretrained(ACCENT_MODEL_ID).cuda().eval()

    def predict(self, wav_paths: list[str], _config: MeasureConfig) -> np.ndarray:
        if self._model is None:
            self._model = self._load_model()

        import torch

        signals = [torch.from_numpy(load_audio(path)) for path in wav_paths]
        lengths = torch.tensor([signal.numel() for signal in signals], dtype=torch.long)
        batch = torch.nn.utils.rnn.pad_sequence(signals, batch_first=True)
        with torch.inference_mode():
            logits = self._model(batch, length=lengths)
        return logits.detach().float().cpu().numpy()


MODEL_ADAPTERS = {"gender_age": GenderAgeModel, "accent": AccentModel}
_MODELS: dict[str, GenderAgeModel | AccentModel] = {}


def get_model(model_name: str) -> GenderAgeModel | AccentModel:
    if model_name not in _MODELS:
        try:
            _MODELS[model_name] = MODEL_ADAPTERS[model_name]()
        except KeyError as error:
            raise ValueError(f"Unknown model adapter: {model_name}") from error
    return _MODELS[model_name]


def read_wav_scp(path: Path) -> list[tuple[str, str]]:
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


def read_baseline_score_scp(
    path: Path,
) -> list[tuple[str, str, np.ndarray]]:
    """Read ID, group, original, codec, and SAE scores."""
    entries = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as score_file:
        for line_number, line in enumerate(score_file, start=1):
            parts = line.strip().split()
            if len(parts) not in (5, 6):
                raise ValueError(
                    f"Expected 5 or 6 fields at {path}:{line_number}, got {len(parts)}"
                )
            item_id, source_group = parts[:2]
            if item_id in seen_ids:
                raise ValueError(f"Duplicate utterance ID in {path}: {item_id}")
            seen_ids.add(item_id)
            entries.append(
                (
                    item_id,
                    source_group,
                    np.asarray(parts[2:5], dtype=np.float64),
                )
            )
    return entries


def classify_audio_batch(wav_paths: list[str], measure: str = "gender") -> list[Score]:
    """Score a batch of audio files for one selected attribute."""
    if not wav_paths:
        return []
    try:
        config = MEASURE_CONFIGS[measure]
    except KeyError as error:
        raise ValueError(f"Unknown measure: {measure}") from error

    logits = get_model(config.model_name).predict(wav_paths, config)
    if logits.shape[0] != len(wav_paths):
        raise ValueError(
            f"Expected {len(wav_paths)} model outputs for {measure}, got {logits.shape}"
        )
    return [config.score_transform(item_logits) for item_logits in logits]




def classify_audio_paths(
    wav_paths: list[str], batch_size: int, measure: str
) -> list[Score]:
    scores = []
    for start in tqdm(range(0, len(wav_paths), batch_size), desc="Batches"):
        scores.extend(classify_audio_batch(wav_paths[start : start + batch_size], measure))
    return scores


def primary_score(score: Score, index: int | None) -> float:
    return float(score if index is None else score[index])


def _validate_companion_ids(
    original_entries: list[tuple[str, str]],
    codec: dict[str, str],
    sae: dict[str, str],
    interventions: dict[str, tuple[str, str]],
) -> None:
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


def classify_paired_wav_scps(
    original_wav_scp: Path | None,
    codec_wav_scp: Path | None,
    sae_wav_scp: Path | None,
    source_to_target_wav_scp: Path,
    target_to_source_wav_scp: Path,
    output_dir: Path,
    batch_size: int,
    measure: str,
    sample_stride: int = SAMPLE_STRIDE,
    mode: str = "all",
    baseline_score_scp: Path | None = None,
) -> None:
    """Score baselines, steering audio, or all four audio variants."""
    config = MEASURE_CONFIGS[measure]
    source_label, target_label = config.groups
    source_to_target = dict(read_wav_scp(source_to_target_wav_scp))
    target_to_source = dict(read_wav_scp(target_to_source_wav_scp))

    overlap = set(source_to_target) & set(target_to_source)
    if overlap:
        raise ValueError(
            f"Intervention SCPs contain overlapping IDs, including {next(iter(overlap))}"
        )
    interventions = {
        **{item_id: (source_label, path) for item_id, path in source_to_target.items()},
        **{item_id: (target_label, path) for item_id, path in target_to_source.items()},
    }

    paired_entries = []
    baseline_scores = {}
    if mode == "steer-only":
        if baseline_score_scp is None:
            raise ValueError("--baseline-score-scp is required with --mode steer-only")
        baseline_entries = read_baseline_score_scp(baseline_score_scp)
        for item_id, source_group, scores in baseline_entries:
            intervention = interventions.get(item_id)
            if intervention is None:
                raise ValueError(
                    f"Baseline ID missing from intervention SCPs: {item_id}"
                )
            expected_group, intervention_path = intervention
            if source_group != expected_group:
                raise ValueError(
                    f"Group mismatch for {item_id}: baseline has {source_group}, "
                    f"intervention requires {expected_group}"
                )
            baseline_scores[item_id] = scores
            paired_entries.append((item_id, source_group, (intervention_path,)))
        original_count = len(baseline_entries)
    else:
        if original_wav_scp is None or codec_wav_scp is None or sae_wav_scp is None:
            raise ValueError(
                "Original, codec, and SAE wav SCPs are required unless "
                "--mode steer-only is used"
            )
        original_entries = read_wav_scp(original_wav_scp)
        codec = dict(read_wav_scp(codec_wav_scp))
        sae = dict(read_wav_scp(sae_wav_scp))
        _validate_companion_ids(original_entries, codec, sae, interventions)

        for item_id, original_path in original_entries:
            intervention = interventions.get(item_id)
            if intervention is None:
                continue
            source_group, intervention_path = intervention
            paths = (original_path, codec[item_id], sae[item_id])
            if mode == "all":
                paths += (intervention_path,)
            paired_entries.append((item_id, source_group, paths))
        paired_entries = paired_entries[::sample_stride]
        original_count = len(original_entries)

    wav_paths = [path for _, _, paths in paired_entries for path in paths]
    score_iterator = iter(classify_audio_paths(wav_paths, batch_size, measure))

    output_dir.mkdir(parents=True, exist_ok=True)
    score_scp = output_dir / f"{measure}.scp"
    mean_name = f"mean_{measure}.csv"
    mean_csv = output_dir / mean_name
    metric_name = (
        measure
        if config.primary_index is None
        else config.groups[config.primary_index].lower()
    )
    output_names = ["original", "codec", "sae"]
    if mode != "baselines-only":
        output_names.append("intervention")
    totals = {
        group: np.zeros(len(output_names), dtype=np.float64)
        for group in config.groups
    }
    counts = {group: 0 for group in config.groups}

    with score_scp.open("w", encoding="utf-8") as output_file:
        for item_id, source_group, paths in paired_entries:
            new_scores = [
                primary_score(next(score_iterator), config.primary_index)
                for _ in paths
            ]
            if mode == "steer-only":
                scores = np.append(baseline_scores[item_id], new_scores)
            else:
                scores = np.asarray(new_scores, dtype=np.float64)
            totals[source_group] += scores
            counts[source_group] += 1
            output_file.write(
                f"{item_id} {source_group} "
                + " ".join(f"{score:.8f}" for score in scores)
                + "\n"
            )

    with mean_csv.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "source",
                "target",
                "count",
                *[f"{name}_{metric_name}_mean" for name in output_names],
            ]
        )
        for source_group, target_group in (
            (source_label, target_label),
            (target_label, source_label),
        ):
            if counts[source_group] == 0:
                raise ValueError(f"No {source_group} intervention utterances found")
            means = totals[source_group] / counts[source_group]
            writer.writerow(
                [source_group, target_group, counts[source_group]]
                + [f"{value:.8f}" for value in means]
            )

    skipped = original_count - sum(counts.values())
    print(f"Saved {sum(counts.values())} {mode} scores to {score_scp}")
    print(f"Skipped {skipped} original utterances without an intervention")
    print(f"Saved mean scores to {mean_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare original, codec, SAE, and attribute-intervention wav.scp files."
    )
    parser.add_argument("--original-wav-scp", type=Path)
    parser.add_argument("--codec-wav-scp", type=Path)
    parser.add_argument("--sae-wav-scp", type=Path)
    parser.add_argument(
        "--mode",
        choices=("all", "baselines-only", "steer-only"),
        default="all",
        help=(
            "Run all variants, cache only original/codec/SAE, or classify only "
            "steering audio using --baseline-score-scp (default: all)."
        ),
    )
    parser.add_argument(
        "--baseline-score-scp",
        type=Path,
        help=(
            "SCP produced by baselines-only (or a previous all/steer-only run). "
            "Required for --mode steer-only."
        ),
    )
    parser.add_argument(
        "--source-to-target-wav-scp",
        "--female-to-male-wav-scp",
        "--us-to-uk-wav-scp",
        dest="source_to_target_wav_scp",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--target-to-source-wav-scp",
        "--male-to-female-wav-scp",
        "--uk-to-us-wav-scp",
        dest="target_to_source_wav_scp",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--batch-size",
        "--num-workers",
        dest="batch_size",
        type=int,
        default=8,
        help=(
            "Number of audio files per model forward pass. --num-workers is "
            "retained as a compatibility alias. Defaults to 8 for gender/age "
            "and 4 for accent."
        ),
    )
    parser.add_argument(
        "--measure",
        choices=tuple(MEASURE_CONFIGS),
        default="gender",
        help="Attribute to measure (default: gender).",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=SAMPLE_STRIDE,
        help="Score every Nth eligible utterance (default: 10).",
    )
    args = parser.parse_args()

    batch_size = args.batch_size if args.batch_size is not None else (
        4 if args.measure == "accent" else 8
    )
    if batch_size <= 0:
        parser.error("--batch-size/--num-workers must be positive")
    if args.sample_stride <= 0:
        parser.error("--sample-stride must be positive")
    if args.mode == "steer-only":
        if args.baseline_score_scp is None:
            parser.error("--baseline-score-scp is required with --mode steer-only")
    elif not all(
        (args.original_wav_scp, args.codec_wav_scp, args.sae_wav_scp)
    ):
        parser.error(
            "--original-wav-scp, --codec-wav-scp, and --sae-wav-scp are "
            f"required with --mode {args.mode}"
        )

    classify_paired_wav_scps(
        args.original_wav_scp,
        args.codec_wav_scp,
        args.sae_wav_scp,
        args.source_to_target_wav_scp,
        args.target_to_source_wav_scp,
        args.output_dir,
        batch_size,
        args.measure,
        args.sample_stride,
        args.mode,
        args.baseline_score_scp,
    )


if __name__ == "__main__":
    main()
