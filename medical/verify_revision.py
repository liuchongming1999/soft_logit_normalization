"""Rebuild the revised MedMNIST summaries from the archived run records."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

from scipy.stats import t

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records" / "revision"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, entries in sorted(groups.items()):
        summary = dict(zip(keys, group), n=len(entries))
        for metric in metrics:
            values = [float(entry[metric]) for entry in entries]
            summary.update({f"{metric}_mean": mean(values), f"{metric}_sd": stdev(values)})
        result.append(summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "revision")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="sln_medical_archive_") as scratch:
        subprocess.run([
            sys.executable, str(ROOT / "verify_records.py"),
            "--output-dir", scratch,
        ], check=True)
        original = read_csv(Path(scratch) / "medical_per_seed.csv")
    reruns = json.loads((RECORDS / "bloodmnist_reruns.json").read_text())["runs"]
    new = {(r["method"], r["seed"]): r for r in reruns}
    assert len(new) == 15
    replacements = 0
    for row in original:
        run = new.get((row["method"], int(row["seed"])))
        if row["dataset"] == "bloodmnist" and run is not None:
            if row["setting"] == "selected" or row["method"] == "ce":
                for key in ("acc", "auc", "macro_f1", "balanced_accuracy"):
                    row[key] = run[key]
                replacements += 1
    assert replacements == 20
    table4 = summarize(original, ("dataset", "setting", "method"), ("acc", "auc"))
    table16 = summarize(reruns, ("method",), ("nll", "brier", "ece_pct"))

    selected = read_csv(RECORDS / "selected_per_seed.csv")
    indexed = {(r["dataset"], r["method"], int(r["seed"])): r for r in selected}
    assert len(indexed) == len(selected) == 135
    table4_runs = {
        (row["dataset"], row["method"], int(row["seed"])): row
        for row in original if row["setting"] == "selected"
    }
    for key, row in indexed.items():
        if key[2] <= 4:
            base = table4_runs[key]
            for col in ("acc", "auc"):
                assert isclose(float(row["test_" + col]), 100 * float(base[col]), abs_tol=1e-10)

    critical = t.ppf(0.975, 14)
    effects = []
    for dataset in sorted({r["dataset"] for r in selected}):
        for metric in ("test_acc", "test_auc"):
            for baseline in ("ce", "ln"):
                differences = [
                    float(indexed[dataset, "sln", seed][metric]) -
                    float(indexed[dataset, baseline, seed][metric])
                    for seed in range(15)
                ]
                gain = mean(differences)
                half_width = critical * stdev(differences) / sqrt(15)
                effects.append(dict(dataset=dataset, metric=metric, baseline=baseline, seeds=15,
                                    mean_pp=gain, ci95_low_pp=gain-half_width,
                                    ci95_high_pp=gain+half_width))
    trajectories = read_csv(RECORDS / "training_logit_trajectories.csv")
    for row in trajectories:
        row["epoch"] = int(row["epoch"])
    epochs = summarize(trajectories, ("dataset", "method", "epoch"),
                       ("cdnv", "separation", "within_class_variance"))
    assert len(epochs) == 2 * 3 * 101 and all(row["n"] == 5 for row in epochs)
    write_csv(args.output_dir / "table4.csv", table4)
    write_csv(args.output_dir / "table12.csv", effects)
    write_csv(args.output_dir / "table16.csv", table16)
    write_csv(args.output_dir / "training_trajectory_means.csv", epochs)
    print(f"Rebuilt Tables 4, 12, and 16 and the mean training trajectories in {args.output_dir}")


if __name__ == "__main__":
    main()
