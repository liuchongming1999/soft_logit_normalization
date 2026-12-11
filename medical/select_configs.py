"""Lock loss settings using screening validation AUC."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from validation_grid import METHODS, matched_candidates, matched_run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched-budget", action="store_true", help="Use the 20-candidate revision grid.")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in args.run_root.glob("*/result.json"):
        result = json.loads(path.read_text())
        cfg = result["config"]
        if cfg.get("stage") != "screen":
            continue
        if args.matched_budget:
            method = result["method"]
            if method not in METHODS or result["run_id"] != matched_run_id(result["dataset"], cfg["gamma"], cfg["tau"]):
                continue
            assert result["seed"] == 0, path
        assert not result["test_evaluated"] and "test" not in result["metrics"], path
        groups[result["dataset"], result["method"]].append(result)

    rows = []
    for (dataset, method), group in sorted(groups.items()):
        if args.matched_budget:
            grid = set(matched_candidates(method))
            observed = {(r["config"]["gamma"], r["config"]["tau"]) for r in group}
            assert len(group) == len(grid) == 20 and observed == grid, (dataset, method)
            best = min(group, key=lambda r: (-r["selection_validation_auc"], r["run_id"]))
        else:
            expected = {"ce": 5, "ln": 5, "sln": 20, "focal": 3, "cbce": 3}[method]
            assert len(group) == expected, (dataset, method, len(group), expected)
            best = min(group, key=lambda r: (
                -r["selection_validation_auc"], r["config"].get("focal_exponent") or 0,
                r["config"].get("class_balanced_beta") or 0, r["run_id"],
            ))
        cfg = best["config"]
        rows.append(dict(dataset=dataset, method=method, gamma=cfg["gamma"], tau=cfg["tau"],
                         focal_exponent=cfg.get("focal_exponent") or 2, beta=cfg.get("class_balanced_beta") or 0.999,
                         screen_run=best["run_id"], validation_auc=best["selection_validation_auc"]))
    if args.matched_budget and not rows:
        parser.error("No completed matched-budget screening groups were found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Locked {len(rows)} configurations by validation AUC.")


if __name__ == "__main__":
    main()
