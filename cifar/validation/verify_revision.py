"""Rebuild the validation-selected CIFAR tables from the archived runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(row, seeds):
    runs = row["per_seed"]
    assert sorted(run["seed"] for run in runs) == seeds
    assert all(0 <= run["val_acc"] <= 1 and 0 <= run["test_acc"] <= 1 for run in runs)
    assert all(len(run["checkpoint_sha256"]) == 64 for run in runs)
    test = [run["test_acc"] for run in runs]
    return {
        "validation_mean_percent": 100 * mean(run["val_acc"] for run in runs),
        "test_mean_percent": 100 * mean(test),
        "test_sd_percent": 100 * stdev(test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "revision")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "records" / "revision_results.json").read_text())
    seeds = data["seeds"]

    depths = []
    for row in data["depth_comparison"]:
        config = {name: row[name] for name in ("dataset", "depth", "method", "gamma", "tau")}
        depths.append({**config, **summarize(row, seeds)})
    assert len({(r["dataset"], r["depth"], r["method"]) for r in depths}) == len(depths) == 24

    ablations = {
        (r["gamma"], r["tau"]): {
            "gamma": r["gamma"], "tau": r["tau"], **summarize(r, seeds),
        }
        for r in data["ablations"]
    }
    exponent = data["exponent_sweep"]
    exponent_rows = [ablations[g, exponent["tau"]] for g in exponent["gammas"]]
    temperatures = data["temperature_sweep"]
    temperature_rows = []
    for gamma in temperatures["gammas"]:
        candidates = [ablations[gamma, tau] for tau in temperatures["taus"]]
        selected = max(candidates, key=lambda row: row["validation_mean_percent"])
        temperature_rows.extend(dict(row, selected_by_validation=row is selected) for row in candidates)
    assert len(ablations) == 23

    with TemporaryDirectory(prefix="sln_cifar_archive_") as scratch:
        subprocess.run([
            sys.executable, str(ROOT / "verify_records.py"),
            "--output-dir", scratch,
        ], check=True)
        with (Path(scratch) / "table3.csv").open(newline="") as stream:
            comparison = [
                {
                    "method": row["method"],
                    "test_mean_percent": row["validation_selected_mean_percent"],
                    "test_sd_percent": row["validation_selected_sd_percent"],
                }
                for row in csv.DictReader(stream)
            ]
    assert len(comparison) == 15
    write_table(args.output_dir / "table2.csv", depths)
    write_table(args.output_dir / "table3.csv", comparison)
    write_table(args.output_dir / "table9.csv", temperature_rows)
    write_table(args.output_dir / "cifar10_exponent.csv", exponent_rows)
    print(f"Rebuilt Tables 2, 3, and 9 and the exponent sweep in {args.output_dir}")


if __name__ == "__main__":
    main()
