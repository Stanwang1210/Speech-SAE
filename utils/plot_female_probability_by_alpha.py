import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ATTRIBUTE_PLOTS = {
    "gender": {
        "csv_name": "mean_gender.csv",
        "metric_column": "intervention_female_mean",
        "original_column": "sae_female_mean",
        "ylabel": "Mean female probability",
        "bounds": (0.0, 1.0),
        "output": Path("female_probability_by_alpha.png"),
    },
    "age": {
        "csv_name": "mean_age.csv",
        "metric_column": "intervention_age_mean",
        "original_column": "sae_age_mean",
        "ylabel": "Mean predicted age (years)",
        "bounds": None,
        "output": Path("age_by_alpha.png"),
    },
    "accent": {
        "csv_name": "mean_accent.csv",
        "metric_column": "intervention_us_mean",
        "original_column": "sae_us_mean",
        "ylabel": "Mean US probability",
        "bounds": (0.0, 1.0),
        "ylims": ((0.4, 0.9), (0.0, 0.65)),
        "output": Path("accent_by_alpha.png"),
    },
}
DIRECTIONS = {
    "age": (
        ("source", "Young Adults → Senior Adults"),
        ("target", "Senior Adults → Young Adults"),
    ),
    "gender": (
        ("source", "Female → Male"),
        ("target", "Male → Female"),
    ),
    "accent": (
        ("source", "US → UK"),
        ("target", "UK → US"),
    ),
}

def codec_label(result_dir):
    for parent in result_dir.parents:
        if parent.name.startswith("reconstruct_audio"):
            return parent.parent.name.split("_nlatent", maxsplit=1)[0]
    return result_dir.name


def load_alpha_results(result_dir, attribute):
    config = ATTRIBUTE_PLOTS[attribute]
    results = {"source": [], "target": []}
    original_results = {"source": [], "target": []}
    for alpha_dir in result_dir.glob("alpha_*"):
        try:
            alpha = float(alpha_dir.name.removeprefix("alpha_"))
        except ValueError:
            continue

        csv_path = alpha_dir / config["csv_name"]
        if not csv_path.is_file():
            continue

        with csv_path.open("r", encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))

        if len(rows) != 2:
            raise ValueError(f"Expected two source/target rows in {csv_path}")
        for direction, row in zip(results, rows):
            try:
                intervention_value = float(row[config["metric_column"]])
                original_value = float(row[config["original_column"]])
            except KeyError as error:
                raise ValueError(
                    f"Missing metric column in {csv_path}: {error.args[0]}"
                ) from error
            results[direction].append((alpha, intervention_value))
            original_results[direction].append((alpha, original_value))

    for direction, values in results.items():
        values.sort()
        original_results[direction].sort()
        if original_results[direction] and not any(
            alpha == 0 for alpha, _ in values
        ):
            values.insert(0, (0.0, original_results[direction][0][1]))
    if not any(results.values()):
        raise ValueError(
            f"No {config['csv_name']} alpha results found in {result_dir}"
        )
    return results


def set_dynamic_y_limits(axes, bounds=None):
    values = [
        value
        for axis in axes.flat
        for line in axis.lines
        for value in line.get_ydata()
    ]
    if not values:
        return

    lower, upper = min(values), max(values)
    span = upper - lower
    padding = span * 0.1 if span else max(abs(lower) * 0.05, 0.01)
    lower -= padding
    upper += padding

    if bounds is not None:
        lower = max(lower, bounds[0])
        upper = min(upper, bounds[1])
    for axis in axes.flat:
        axis.set_ylim(lower, upper)


def main():
    parser = argparse.ArgumentParser(
        description="Plot an intervention metric as alpha changes."
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more classification directories containing alpha_* subdirectories.",
    )
    parser.add_argument(
        "--attribute",
        choices=tuple(ATTRIBUTE_PLOTS),
        default="gender",
        help="Attribute metric to plot (default: gender).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path (default depends on --attribute).",
    )
    args = parser.parse_args()

    config = ATTRIBUTE_PLOTS[args.attribute]
    n_codecs = len(args.result_dir)
    figure, axes = plt.subplots(
        2, n_codecs, figsize=(5 * n_codecs, 8), squeeze=False
    )
    directions = DIRECTIONS[args.attribute]

    for column, result_dir in enumerate(args.result_dir):
        results = load_alpha_results(result_dir, args.attribute)
        label = codec_label(result_dir)
        for row, (direction, title) in enumerate(directions):
            axis = axes[row, column]
            values = results[direction]
            if values:
                alphas, metric_values = zip(*values)
                axis.plot(alphas, metric_values, marker="o")
            axis.set_title(f"{label}\n{title}")
            axis.set_xlabel("Alpha")
            axis.grid(alpha=0.3)

    if "ylims" in config:
        for row, ylim in enumerate(config["ylims"]):
            for axis in axes[row]:
                axis.set_ylim(*ylim)
    else:
        set_dynamic_y_limits(axes, config["bounds"])

    axes[0, 0].set_ylabel(config["ylabel"])
    axes[1, 0].set_ylabel(config["ylabel"])

    figure.tight_layout()
    output_path = args.output or config["output"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
