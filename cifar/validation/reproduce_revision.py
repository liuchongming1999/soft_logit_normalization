"""Prepare or run the CIFAR training grid for the JORSC revision."""

import argparse
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEPTHS = (20, 32, 56, 110)


def jobs(data, datasets, depths, seeds, experiment):
    if experiment == "ablation":
        exponent = data["exponent_sweep"]
        temperature = data["temperature_sweep"]
        settings = sorted({
            (gamma, exponent["tau"]) for gamma in exponent["gammas"]
        } | set(itertools.product(temperature["gammas"], temperature["taus"])))
        grids = [("cifar10", 20, settings)]
    else:
        grids = [
            (dataset, depth, [tuple(pair) for group in data["depth_grids"][dataset].values()
                              for pair in group])
            for dataset, depth in itertools.product(datasets, depths)
        ]
    for dataset, depth, settings in grids:
        deep_cifar100 = dataset == "cifar100" and depth >= 56
        for setting_id, (gamma, tau) in enumerate(settings):
            if gamma == 0 and tau == 1:
                method = "ce"
            else:
                method = "ln" if gamma == 1 else "sln"
            for seed in seeds:
                tag = f"{dataset}_r{depth}_g{gamma:g}_t{tau:g}_s{seed}"
                yield dataset, tag, dict(
                    job_id=tag, depth=depth, method=method, setting_id=setting_id,
                    seed=seed, gamma=gamma, tau=tau, lr=data["optimizer"]["lr"],
                    wd=data["optimizer"]["weight_decay"], momentum=data["optimizer"]["momentum"],
                    batch_size=data["optimizer"]["batch_size"], workers=4, memory_fraction=0.15,
                    epochs=200 if deep_cifar100 else 160,
                    milestones=[101, 151] if deep_cifar100 else [81, 121],
                    warmup_epochs=5 if deep_cifar100 else 0, warmup_start_factor=0.1,
                )


def prepare_cifar10_trainer(folder):
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT / "source"
    files = {
        "train.py": source / "standalone",
        "resnet_cifar.py": source / "standalone",
        "methods.py": source / "cifar10",
        "reference_train.py": source / "cifar10",
    }
    for name, origin in files.items():
        target = folder / name
        if target.exists():
            if target.read_bytes() != (origin / name).read_bytes():
                raise ValueError(f"Existing training source differs at {target}")
        else:
            shutil.copy2(origin / name, target)
    return folder / "train.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("depth", "ablation"), default="depth")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"))
    parser.add_argument("--depth", type=int, choices=DEPTHS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.experiment == "ablation" and (args.dataset == "cifar100" or args.depth not in (None, 20)):
        parser.error("The ablation uses CIFAR-10 and ResNet-20.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide each seed once.")

    data = json.loads((ROOT / "records" / "revision_results.json").read_text())
    datasets = (args.dataset,) if args.dataset else ("cifar10", "cifar100")
    depths = (args.depth,) if args.depth else DEPTHS
    output = args.output_root.resolve() / args.experiment
    plans = list(jobs(data, datasets, depths, args.seeds, args.experiment))
    config_dir = output / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    trainers = {"cifar100": ROOT / "source" / "standalone" / "train.py"}
    if any(dataset == "cifar10" for dataset, _, _ in plans):
        trainers["cifar10"] = prepare_cifar10_trainer(output / "cifar10_source")
    for dataset, tag, config in plans:
        path = config_dir / f"{tag}.json"
        config.update(data_root=str(args.data_root.resolve()), out_dir=str(output / "runs" / tag))
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(f"Existing run configuration differs at {path}")
        path.write_text(json.dumps(config, indent=2) + "\n")
        command = [sys.executable, str(trainers[dataset]), "--config", str(path)]
        print(f"CUDA_VISIBLE_DEVICES={shlex.quote(args.gpu)} {shlex.join(command)}", flush=True)
        if args.execute:
            subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu}, check=True)


if __name__ == "__main__":
    main()
