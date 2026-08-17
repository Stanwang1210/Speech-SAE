"""Identify attribute-related SAE features from sparse-index frequencies.

This implements Section 3.2.1 of "Sparse Autoencoders for Interpretable
Emotion Control in Text-to-Speech", replacing emotion/neutral conditions with
two attribute tags in VoxProfile. Every occurrence of a saved Top-K index is
counted, including repeated occurrences across frames.

Example:
    python -m src.identify_feature \
        exp/voxprofile_accent/mimi_nlatent5120_k51 --attribute age
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np


DEFAULT_DATA_DIR = Path("data/voxprofile/test")
ATTRIBUTE_CRITERIA = {
    "gender": ("female", "male"),
    "age": ("young", "senior"),
    "accent": ("US", 'UK'),
}

# VoxProfile mixes numeric ages with decade buckets. The middle adult group is
# intentionally excluded because feature identification compares two groups.
AGE_GROUPS = {
    "teens": "young",
    "twenties": "young",
    "thirties": None,
    "forties": None,
    "fourties": None,
    "fifties": None,
    "sixties": "senior",
    "seventies": "senior",
    "eighties": "senior",
    "nineties": "senior",
}

ACCENT_GROUPS = {
    "North America": "US",
    "English": "UK",
    "Scottish": "UK",
    "Welsh": "UK",
    "Northern Irish": "UK",
}

def normalize_label(attribute, label):
    label = label.lower()
    if attribute == "accent":
        return ACCENT_GROUPS.get(label.title())
    elif attribute == "gender":
        return label if label in ATTRIBUTE_CRITERIA[attribute] else None
    elif attribute == "age":
        return AGE_GROUPS.get(label) or (label if label in ATTRIBUTE_CRITERIA[attribute] else None)
    else:
        raise ValueError(f"Unknown attribute: {attribute}")


def load_labels(path, attribute):
    labels = {}
    with path.open("r", encoding="utf-8") as label_file:
        for line_number, line in enumerate(label_file, start=1):
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 1:
                labels[parts[0]] = None
                continue
            if len(parts) != 2:
                raise ValueError(f"Malformed label at {path}:{line_number}")
            item_id, raw_label = parts
            label = normalize_label(attribute, raw_label)
            if item_id in labels and labels[item_id] != label:
                raise ValueError(f"Conflicting labels for {item_id}")
            labels[item_id] = label
    return labels


def iter_utterance_ranges(ids, chunk_size=100_000):
    """Yield (utterance_id, start, end) for contiguous frame-level IDs."""
    if len(ids) == 0:
        return

    run_start = 0
    run_id = str(ids[0])
    for chunk_start in range(0, len(ids), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(ids))
        chunk = ids[chunk_start:chunk_end]

        # A run can end exactly at a chunk boundary.
        first_id = str(chunk[0])
        if first_id != run_id:
            yield run_id, run_start, chunk_start
            run_start = chunk_start
            run_id = first_id

        changes = np.flatnonzero(chunk[1:] != chunk[:-1]) + chunk_start + 1
        for change in changes:
            yield run_id, run_start, int(change)
            run_start = int(change)
            run_id = str(ids[run_start])

    yield run_id, run_start, len(ids)


def top_features(scores, rates, source, target, top_n):
    ranking = np.argsort(scores)[::-1][:top_n]
    return [
        {
            "rank": rank,
            "feature_id": int(feature_id),
            "selectivity": float(scores[feature_id]),
            "source_activation_rate": float(rates[source][feature_id]),
            "target_activation_rate": float(rates[target][feature_id]),
            "total_activation_rate": float(
                rates[source][feature_id] + rates[target][feature_id]
            ),
        }
        for rank, feature_id in enumerate(ranking, start=1)
    ]



def identify_features(exp_dir, attribute, label_file, top_n, tau_coeff):
    criterion = ATTRIBUTE_CRITERIA[attribute]
    if criterion is None:
        raise ValueError(f"Source and target criteria for {attribute} are not defined")
    source, target = criterion

    activation_dir = exp_dir / "activations" / "test"
    ids = np.load(activation_dir / "ids.npy", mmap_mode="r")
    inds = np.load(activation_dir / "inds.npy", mmap_mode="r")

    if ids.ndim != 1 or inds.ndim != 2:
        raise ValueError(f"Unexpected shapes: ids={ids.shape}, inds={inds.shape}")
    if len(ids) != len(inds):
        raise ValueError(f"Frame count mismatch: ids={len(ids)}, activations={len(inds)}")

    config_path = exp_dir / "checkpoints" / "model_config.json"
    with config_path.open("r", encoding="utf-8") as config_file:
        n_latent = int(json.load(config_file)["n_latent"])

    labels = load_labels(label_file, attribute)
    occurrence_counts = {
        label: np.zeros(n_latent, dtype=np.int64) for label in (source, target)
    }
    sample_counts = {label: 0 for label in (source, target)}
    seen_ids = set()

    for item_id, start, end in tqdm(iter_utterance_ranges(ids), total=len(np.unique(ids)), desc="Processing utterances"):
        if item_id in seen_ids:
            print("Warning: Duplicate utterance ID found in activations:", item_id)
            continue
        seen_ids.add(item_id)

        if item_id not in labels:
            print("Warning: No label found for activation ID:", item_id)
            continue
        label = labels[item_id]
        if label is None:
            continue
        
        utterance_inds = inds[start:end]
        if utterance_inds.size and (
            utterance_inds.min() < 0 or utterance_inds.max() >= n_latent
        ):
            raise ValueError(f"Feature index outside [0, {n_latent}) for {item_id}")

        occurrence_counts[label] += np.bincount(
            utterance_inds.reshape(-1), minlength=n_latent
        )
        sample_counts[label] += 1

    for label, count in sample_counts.items():
        if count == 0:
            raise ValueError(f"No samples found for {attribute} {label} label")

    total_occurrences = sum(occurrence_counts.values())
    rates = {
        label: np.divide(
            occurrence_counts[label],
            sample_counts[label],
            out=np.zeros(n_latent, dtype=np.float64),
            where=total_occurrences > np.mean(total_occurrences) * 0.1,
        )
        for label in (source, target)
    }

    total_rates = rates[source] + rates[target]
    positive_total_rates = total_rates[total_rates > 0]
    if positive_total_rates.size == 0:
        raise ValueError("No feature occurrences found for the selected labels")
    tau = np.median(positive_total_rates)
    source_minus_target = (rates[source] - rates[target]) / (total_rates + tau*tau_coeff)

    return {
        "method": "frame-level sparse-index frequency difference",
        "counting_rule": "count every saved Top-K index occurrence in every frame",
        "attribute": attribute,
        "label_file": str(label_file),
        "source": source,
        "target": target,
        "activation_dir": str(activation_dir),
        "n_latent": n_latent,
        "sample_counts": sample_counts,
        "tau": float(tau),
        "tau_coeff": float(tau_coeff),
        "comparisons": {
            f"{source}_to_{target}": top_features(
                source_minus_target, rates, source, target, top_n
            ),
            f"{target}_to_{source}": top_features(
                -source_minus_target, rates, source, target, top_n
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Rank source- and target-related SAE latent features."
    )
    parser.add_argument(
        "--exp_dir",
        type=Path,
        help="SAE experiment directory containing activations/test and checkpoints.",
    )
    parser.add_argument(
        "--attribute",
        choices=tuple(ATTRIBUTE_CRITERIA),
        default="gender",
        help="Attribute to identify (default: gender).",
    )
    parser.add_argument(
        "--label-file",
        type=Path,
        default=None,
        help="Label file (default: data/voxprofile/test/attr_<attribute>).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=6,
        help="Number of features to select in each direction (default: 6).",
    )
    parser.add_argument(
        "--tau_coeff",
        type=float,
        default=1.0,
        help="Tau coefficient (default: 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <exp_dir>/<attribute>_features.json).",
    )
    args = parser.parse_args()

    if args.top_n <= 0:
        parser.error("--top-n must be positive")
    if ATTRIBUTE_CRITERIA[args.attribute] is None:
        parser.error(f"source and target criteria for {args.attribute} are not defined")
    if args.tau_coeff < 0:
        parser.error("--tau_coeff must be non-negative")

    label_file = args.label_file or DEFAULT_DATA_DIR / f"attr_{args.attribute}"
    result = identify_features(args.exp_dir, args.attribute, label_file, args.top_n, args.tau_coeff)
    output_path = args.output or args.exp_dir / f"{args.attribute}_{args.tau_coeff}_features.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)
        output_file.write("\n")

    print(json.dumps(result, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
