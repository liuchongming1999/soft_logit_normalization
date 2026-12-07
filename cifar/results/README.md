# Earlier CIFAR results

`cifar100_besttest.json` contains the 216 completed configuration rows and
24 selected method/depth rows used in the earlier full-training comparison. Each configuration has seeds 0-4. Accuracy is stored as a fraction;
`sd` is the sample standard deviation of the five seed-wise best-test values.

The experiments completed on 2026-10-07. The audited training histories,
effective arguments and checkpoint selection were reconciled before this
export. Data paths, server paths and resource-control metadata are omitted
from the public results; scientific settings and seed-wise values are retained.

The complete configuration indices match `../protocol.py`. Regenerate the
training outputs using `../reproduce.py`, then aggregate with `../summarize.py`.
The fixed-optimizer panel uses configuration index 2 for CE/LN/SLN and
index 3 for the four normalized-head objectives.

`cifar10_temperature_ablation.json` records the original CIFAR-10 temperature
ablation from the earlier manuscript. It uses method-specific optimizer settings,
SLN gamma=0.7, and the original reported means/standard deviations. Its retained
caption does not specify a separate run count; no count is inferred.

The [validation experiment guide](../validation/README.md) describes the
CIFAR results in the JORSC revision.
