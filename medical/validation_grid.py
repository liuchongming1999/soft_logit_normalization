"""Validation search used by the revised MedMNIST experiments."""

DATASETS = ("pneumoniamnist", "bloodmnist", "pathmnist")
METHODS = ("ce", "ln", "sln")


def matched_candidates(method):
    if method == "sln":
        return [(gamma, tau) for gamma in (0.2, 0.4, 0.7, 0.9) for tau in (0.05, 0.1, 0.2, 0.4, 1.0)]
    gamma = {"ce": 0, "ln": 1}[method]
    return [(gamma, step / 20) for step in range(1, 21)]


def matched_run_id(dataset, gamma, tau):
    return f"screen_{dataset}_g{gamma:g}_t{tau:g}_s0".replace(".", "p")
