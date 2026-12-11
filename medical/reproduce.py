"""Print MedMNIST training commands, or run them sequentially on the visible GPU."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from validation_grid import DATASETS, METHODS, matched_candidates, matched_run_id

ROOT = Path(__file__).resolve().parent
ALL_METHODS = (*METHODS, "focal", "cbce")
REVISED_SETTINGS = ("revision-screen", "revision-selected", "revision-trajectory")


def historical_grid(method, default):
    temperatures = (0.05, 0.1, 0.2, 0.4, 1)
    if method in ("ce", "ln"):
        return [dict(default, tau=tau) for tau in temperatures]
    if method == "sln":
        return [dict(default, gamma=gamma, tau=tau) for gamma in (0.2, 0.4, 0.7, 0.9) for tau in temperatures]
    if method == "focal":
        return [dict(default, focal_exponent=q) for q in (1, 2, 3)]
    return [dict(default, beta=beta) for beta in (0.99, 0.999, 0.9999)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=("default", "selected", "screen", "trajectory", *REVISED_SETTINGS), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=ALL_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--output-root", default=str(ROOT / "runs"))
    parser.add_argument("--config-file", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    revised = args.setting in REVISED_SETTINGS
    if revised and args.method is not None and args.method not in METHODS:
        parser.error("Revision selection and trajectories use CE, LN, and SLN. Use --setting default for Focal or CB-CE.")
    if args.setting == "revision-trajectory" and args.dataset == "pathmnist":
        parser.error("Revision trajectories use PneumoniaMNIST and BloodMNIST.")
    selected = {}
    choose_locked = args.setting in ("selected", "revision-selected", "revision-trajectory")
    if choose_locked:
        archive = ROOT / "records"
        if revised:
            archive = archive / "revision"
        config_path = args.config_file or archive / "selected_configs.json"
        selected = {(x["dataset"], x["method"]): x for x in json.loads(config_path.read_text())}

    datasets = (args.dataset,) if args.dataset else DATASETS
    methods = (args.method,) if args.method else (METHODS if revised else ALL_METHODS)
    screen = args.setting in ("screen", "revision-screen")
    for dataset in datasets:
        for method in methods:
            default = dict(gamma={"ln": 1, "sln": 0.7}.get(method, 0),
                           tau=0.2 if method in ("ln", "sln") else 1,
                           focal_exponent=2, beta=0.999)
            configs = [default]
            if args.setting == "revision-trajectory" and dataset == "pathmnist":
                continue
            if choose_locked:
                if (dataset, method) not in selected:
                    parser.error(f"No locked configuration for {dataset}, {method} in {config_path}.")
                configs = [selected[dataset, method]]
            elif args.setting == "screen":
                configs = historical_grid(method, default)
            elif args.setting == "revision-screen":
                configs = [dict(default, gamma=gamma, tau=tau) for gamma, tau in matched_candidates(method)]
            elif args.setting == "trajectory":
                if dataset != "pneumoniamnist" or method not in METHODS:
                    continue
                if method == "ln":
                    configs = [dict(default, tau=0.4), dict(default, tau=0.3)]
                elif method == "sln":
                    configs = [dict(default, gamma=0.9, tau=1)]

            for cfg in configs:
                gamma, tau = cfg["gamma"], cfg["tau"]
                q, beta = cfg.get("focal_exponent", 2), cfg.get("beta", 0.999)
                for seed in ([0] if screen else args.seeds):
                    tag = f"{args.setting}_{dataset}_{method}_g{gamma:g}_t{tau:g}_q{q:g}_b{beta:g}_s{seed}".replace(".", "p")
                    if args.setting == "revision-screen":
                        tag = matched_run_id(dataset, gamma, tau)
                    cmd = [
                        sys.executable, str(ROOT / "train.py"), "--dataset", dataset, "--method", method,
                        "--gamma", str(gamma), "--tau", str(tau), "--seed", str(seed), "--run-id", tag,
                        "--stage", "screen" if screen else "confirm", "--data-root", args.data_root,
                        "--output-root", args.output_root, "--focal-exponent", str(q), "--beta", str(beta),
                    ]
                    if args.setting in ("trajectory", "revision-trajectory"):
                        cmd.append("--record-trajectories")
                    print(shlex.join(cmd), flush=True)
                    if args.execute:
                        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
