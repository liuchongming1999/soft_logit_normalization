"""Rebuild the revised biomedical tables from the archived predictions and run records."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from validation_grid import DATASETS, METHODS, matched_candidates, matched_run_id

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records" / "revision"
GEOMETRY_DATASETS = DATASETS[:2]
sys.path.insert(0, str(ROOT / "vendor"))
from medmnist.evaluator import getACC, getAUC
from medmnist.info import INFO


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


def verify_selection():
    screening = read_csv(RECORDS / "validation_screen.csv")
    locked = json.loads((RECORDS / "selected_configs.json").read_text())
    groups = defaultdict(list)
    for row in screening:
        cfg = float(row["gamma"]), float(row["tau"])
        assert int(row["seed"]) == 0 and 1 <= int(row["best_epoch"]) <= 100
        assert row["run_id"] == matched_run_id(row["dataset"], *cfg)
        assert 0 <= float(row["val_auc"]) <= 1
        groups[row["dataset"], row["method"]].append((cfg, row))
    by_config = {(x["dataset"], x["method"]): x for x in locked}
    assert groups.keys() == by_config.keys() == {(d, m) for d in DATASETS for m in METHODS}
    assert len(screening) == 180 and len(locked) == 9
    for key, candidates in groups.items():
        assert len(candidates) == 20 and {cfg for cfg, _ in candidates} == set(matched_candidates(key[1]))
        cfg, winner = min(candidates, key=lambda item: (-float(item[1]["val_auc"]), item[1]["run_id"]))
        reference = by_config[key]
        assert cfg == (reference["gamma"], reference["tau"])
        assert winner["run_id"] == reference["run_id"]
        assert float(winner["val_auc"]) == reference["val_auc"]
        assert int(winner["best_epoch"]) == reference["best_epoch"]
    return by_config


def selected_panel(configs):
    rows = read_csv(RECORDS / "selected_per_seed.csv")
    panel = {}
    for r in rows:
        key = r["dataset"], r["method"], int(r["seed"])
        cfg = configs[key[:2]]
        assert key not in panel and (float(r["gamma"]), float(r["tau"])) == (cfg["gamma"], cfg["tau"])
        assert len(r["initial_state_sha256"]) == 64
        assert 1 <= int(r["best_epoch"]) <= 100
        panel[key] = r
    assert panel.keys() == {(d, m, seed) for d in DATASETS for m in METHODS for seed in range(15)}
    for d in DATASETS:
        for seed in range(15):
            assert len({panel[d, m, seed]["initial_state_sha256"] for m in METHODS}) == 1
    return panel


def probability_metrics(raw, probabilities, labels, predictions, gamma, tau):
    scores = raw / (tau * (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8) ** gamma)
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    sums = weights.sum(axis=1, keepdims=True)
    prob = weights / sums
    assert np.max(np.abs(prob - probabilities)) < 2e-5
    assert np.array_equal(prob.argmax(axis=1), predictions)
    sample = np.arange(len(labels))
    nll = float(np.mean(np.log(sums[:, 0]) - shifted[sample, labels]))
    residual = prob.copy()
    residual[sample, labels] -= 1
    brier = float(np.sum(residual ** 2) / len(labels))
    confidence = prob.max(axis=1)
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:], confidence, side="left")
    correct = np.bincount(bins, weights=predictions == labels, minlength=15)
    confidence_sum = np.bincount(bins, weights=confidence, minlength=15)
    ece = float(100 * np.abs(correct - confidence_sum).sum() / len(labels))
    return dict(nll=nll, brier=brier, ece=ece)


def verify_primary_predictions(configs, panel):
    cases = json.loads((RECORDS / "primary_test_runs.json").read_text())
    references = {}
    rows, seen = [], set()
    for case in cases:
        dataset, method, seed = (case[k] for k in ("dataset", "method", "seed"))
        key = dataset, method, seed
        assert key not in seen
        seen.add(key)
        cfg = configs[dataset, method]
        path = ROOT / case["prediction_file"]
        assert sha256(path.read_bytes()).hexdigest() == case["sha256"], path
        with np.load(path, allow_pickle=False) as saved:
            probabilities = saved["probabilities"].astype(np.float64)
            raw = saved["raw_logits"].astype(np.float64)
            labels = saved["labels"].reshape(-1).astype(np.int64)
            indices = saved["indices"].reshape(-1)
        info = INFO[dataset]
        classes = len(info["label"])
        assert probabilities.shape == raw.shape == (info["n_samples"]["test"], classes)
        assert len(labels) == len(probabilities) and np.array_equal(indices, np.arange(len(labels)))
        assert np.array_equal(references.setdefault(dataset, labels), labels)
        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1, atol=1e-6)
        predictions = probabilities.argmax(axis=1)
        metrics = dict(
            acc=float(getACC(labels, probabilities, info["task"])),
            auc=float(getAUC(labels, probabilities, info["task"])),
            macro_f1=float(f1_score(labels, predictions, average="macro", zero_division=0)),
            balanced_accuracy=float(balanced_accuracy_score(labels, predictions)),
        )
        if dataset == "pneumoniamnist":
            tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
            metrics.update(tn=tn, fp=fp, fn=fn, tp=tp, sensitivity=tp/(tp+fn), specificity=tn/(tn+fp))
        if dataset == "bloodmnist":
            metrics.update(probability_metrics(raw, probabilities, labels, predictions, cfg["gamma"], cfg["tau"]))
        recorded = case["recorded_metrics"]
        assert metrics.keys() == recorded.keys()
        for name, value in metrics.items():
            assert isclose(value, recorded[name], rel_tol=0, abs_tol=1e-12), (key, name, value, recorded[name])
        for name in ("acc", "auc"):
            assert isclose(100 * metrics[name], float(panel[key]["test_" + name]), abs_tol=1e-10)
        rows.append(dict(dataset=dataset, method=method, seed=seed, setting="selected", **metrics))
    assert seen == {(d, m, seed) for d in DATASETS for m in METHODS for seed in range(5)}
    return rows


def default_runs(selected):
    with TemporaryDirectory(prefix="sln_medical_archive_") as scratch:
        subprocess.run([sys.executable, str(ROOT / "verify_records.py"), "--output-dir", scratch], check=True)
        original = read_csv(Path(scratch) / "medical_per_seed.csv")
    rows = [dict(row, seed=int(row["seed"])) for row in original if row["setting"] == "default"]
    # In the paper, BloodMNIST uses the same CE runs in both columns of Table 4.
    ce = {r["seed"]: r for r in selected if (r["dataset"], r["method"]) == ("bloodmnist", "ce")}
    for row in rows:
        if (row["dataset"], row["method"]) == ("bloodmnist", "ce"):
            row.update(ce[row["seed"]], setting="default")
    assert len(rows) == 75
    return rows


def paired_effects(indexed, settings, metrics, scale):
    effects = []
    for setting, seeds in settings:
        for dataset in DATASETS:
            for metric in metrics:
                for baseline in ("ce", "ln"):
                    diffs = [
                        scale * (float(indexed[setting, dataset, "sln", seed][metric]) -
                                 float(indexed[setting, dataset, baseline, seed][metric]))
                        for seed in seeds
                    ]
                    gain = mean(diffs)
                    half_width = t.ppf(0.975, len(diffs) - 1) * stdev(diffs) / sqrt(len(diffs))
                    effects.append(dict(setting=setting, dataset=dataset, metric=metric, baseline=baseline,
                                        seeds=len(diffs), mean_pp=gain, ci95_low_pp=gain-half_width,
                                        ci95_high_pp=gain+half_width))
    return effects


def trajectory_summaries(configs):
    trajectories = read_csv(RECORDS / "training_logit_trajectories.csv")
    keyset = {(r["dataset"], r["method"], int(r["seed"]), int(r["epoch"])) for r in trajectories}
    expected = {(d, m, seed, epoch) for d in GEOMETRY_DATASETS for m in METHODS for seed in range(5)
                for epoch in range(101)}
    assert keyset == expected and len(trajectories) == len(keyset)
    for row in trajectories:
        row["epoch"] = int(row["epoch"])
    epochs = summarize(trajectories, ("dataset", "method", "epoch"), ("cdnv", "separation", "within_class_variance"))
    diagnostic = json.loads((RECORDS / "diagnostic_snapshots.json").read_text())
    assert len(diagnostic) == 30
    checkpoints = []
    for r in diagnostic:
        cfg = configs[r["dataset"], r["method"]]
        assert (r["gamma"], r["tau"]) == (cfg["gamma"], cfg["tau"])
        if r["dataset"] == "pneumoniamnist":
            saved = r["snapshots"]
            epoch = str(r["best_epoch"])
            checkpoints.append(dict(method=r["method"], seed=r["seed"], acc=r["test"]["acc"],
                                    auc=r["test"]["auc"], train_cdnv=saved["train"][epoch]["cdnv"],
                                    val_cdnv=saved["val"][epoch]["cdnv"]))
    assert {(r["method"], r["seed"]) for r in checkpoints} == {(m, s) for m in METHODS for s in range(5)}
    assert len(checkpoints) == 15
    return epochs, summarize(checkpoints, ("method",), ("acc", "auc", "train_cdnv", "val_cdnv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "revision")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    configs = verify_selection()
    panel = selected_panel(configs)
    selected = verify_primary_predictions(configs, panel)
    rows = default_runs(selected) + selected
    keys = ("dataset", "setting", "method")
    primary_index = {(r["setting"], r["dataset"], r["method"], r["seed"]): r for r in rows}
    additional, pooled = ("additional", range(5, 15)), ("pooled", range(15))
    panel_index = {(name, *key): row for name in ("additional", "pooled") for key, row in panel.items()}
    epochs, checkpoints = trajectory_summaries(configs)
    calibration = summarize([r for r in selected if r["dataset"] == "bloodmnist"], ("method",),
                            ("nll", "brier", "ece"))
    for row in calibration:
        for stat in ("mean", "sd"):
            row[f"ece_pct_{stat}"] = row.pop(f"ece_{stat}")

    outputs = {
        "table4.csv": summarize(rows, keys, ("acc", "auc")),
        "table10.csv": list(configs.values()),
        "table11.csv": paired_effects(primary_index, (("default", range(5)), ("selected", range(5))), ("acc", "auc"), 100),
        "table12.csv": paired_effects(panel_index, (additional, pooled), ("test_acc", "test_auc"), 1),
        "table13.csv": summarize([r for r in rows if r["dataset"] == "pneumoniamnist"], keys,
                                 ("sensitivity", "specificity", "tn", "fp", "fn", "tp")),
        "table14.csv": summarize([r for r in rows if r["dataset"] != "pneumoniamnist"], keys,
                                 ("macro_f1", "balanced_accuracy")),
        "table15.csv": checkpoints,
        "table16.csv": calibration,
        "training_trajectory_means.csv": epochs,
    }
    for name, data in outputs.items():
        write_csv(args.output_dir / name, data)
    print(f"Rebuilt Tables 4 and 10–16 and the mean training trajectories in {args.output_dir}")


if __name__ == "__main__":
    main()
