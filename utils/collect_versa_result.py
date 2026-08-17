import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def collect(result_dir):
    totals = defaultdict(float)
    counts = defaultdict(int)
    wer = defaultdict(int)

    for path in (
        result_dir / "versa_result.cpu.txt",
        result_dir / "versa_result.gpu.txt",
    ):
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                result = json.loads(line)
                for name, value in result.items():
                    if name.startswith("whisper_wer_"):
                        wer[name.rsplit("_", 1)[-1]] += value
                    elif (
                        name != "key"
                        and "_cer_" not in name
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                    ):
                        totals[name] += value
                        counts[name] += 1

    averages = {name: total / counts[name] for name, total in totals.items()}
    reference_words = wer["delete"] + wer["replace"] + wer["equal"]
    averages["wer"] = (
        wer["delete"] + wer["insert"] + wer["replace"]
    ) / reference_words
    return averages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=Path, required=True)
    args = parser.parse_args()

    results = {
        name: collect(args.result_dir / name) for name in ("codec", "sae")
    }
    metrics = sorted(set().union(*(result.keys() for result in results.values())))
    output_file = args.result_dir / "codec_vs_sae.csv"

    with output_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "codec", "sae"])
        for metric in metrics:
            writer.writerow(
                [metric, results["codec"].get(metric, ""), results["sae"].get(metric, "")]
            )

    print(output_file)


if __name__ == "__main__":
    main()
