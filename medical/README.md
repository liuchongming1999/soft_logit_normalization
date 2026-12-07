# Biomedical classification experiments

This directory reproduces the medical experiments in **Optimization Dynamics of
Soft Logit Normalization with Applications to Biomedical Image Classification**.
The main comparison uses official MedMNIST v2 PneumoniaMNIST, BloodMNIST and
PathMNIST splits, native 28x28 images and the official ResNet-18. No original
images or trained weights are distributed here. Frozen prediction archives contain
class scores, labels and sample indices, so published tables can be rebuilt offline.
The fixed snapshot also checks every archived file against its SHA256 manifest.

## Rebuild the revised results

Install NumPy, SciPy, pandas, and scikit-learn for the offline verification.
The training environment includes PyTorch 2.8.0, torchvision 0.23.0,
and CUDA 12.8. The versions used for the archive are recorded in
[environment.json](environment.json).

```bash
python medical/verify_revision.py
```

The verifier rebuilds Table 4 from the original predictions and the saved
BloodMNIST rerun results. For BloodMNIST it takes validation-selected CE, LN,
and SLN and the identical fixed-default CE configuration from the paired
trajectory runs. It also computes the paired effects in Table 12 and the
probability metrics in Table 16 from the seed records and summarizes the
training trajectories plotted in Figure 7. The per-seed data for Figure 14
are in `records/revision/selected_per_seed.csv`.

`verify_records.py` and `plot_trajectories.py` verify and render the earlier
submission archive. The files those commands generate follow the earlier
table and figure numbering.

## Data and training recipe

```bash
python medical/prepare_data.py --data-root medical/data
python medical/reproduce.py --setting default --dataset pneumoniamnist --method sln
CUDA_VISIBLE_DEVICES=0 python medical/reproduce.py --setting default \
  --dataset pneumoniamnist --method sln --execute
```

Commands are printed by default. `--execute` runs them sequentially on the visible
GPU. `--data-root`, `--output-root`, `--dataset`, `--method`, and `--seeds` control
scope. Adam uses lr0.001, weight decay0, batch128,100epochs and learning-rate
multipliers0.1 after epochs50 and75. Training uses float32, channels-last, cuDNN
TF32 enabled, matrix-multiplication TF32 disabled, and no augmentation. Official
uint8-to-tensor normalization is checked exactly. All methods in a seed share
initialization and the sample permutation generator (`seed+1000003`). The training
runner is a portable adaptation of the exact archived sources in
`historical_sources/`, with configurable paths and an optional trajectory hook.

Checkpoints maximize validation AUC, taking the earliest epoch on ties. Test scores
are evaluated after the checkpoint is locked. AUC uses softmax of the scores used
by the loss; accuracy uses argmax of the same scores. Class-balanced CE weights
are normalized to mean one across classes; reduction is the arithmetic mean of
weighted per-example CE, as in the recorded experiments.

## Default and validation-selected settings

Defaults: CE(0,1), LN(1,0.2), SLN(0.7,0.2), focal exponent2, CB-CE beta0.999.
The original validation search uses seed0, temperatures0.05/0.1/0.2/0.4/1 and
SLN exponents0.2/0.4/0.7/0.9. Focal searches1/2/3 and CB-CE searches
0.99/0.999/0.9999. Every screening run trains100epochs and evaluates validation
only. `records/selected_configs.json` contains the original locked choices.

| Dataset | CE tau | LN tau | SLN (gamma,tau) | Focal exponent | CB-CE beta |
|---|---:|---:|---|---:|---:|
| PneumoniaMNIST |1|0.4|(0.9,1)|1|0.999|
| BloodMNIST |1|0.05|(0.7,1)|3|0.99|
| PathMNIST |0.4|0.05|(0.4,0.4)|2|0.999|

```bash
# Reproduce the original locked choices directly:
python medical/reproduce.py --setting selected --execute
# Or rerun validation selection from scratch, then lock choices before testing:
python medical/reproduce.py --setting screen --execute
python medical/select_configs.py --run-root medical/runs --output medical/new_selected.json
python medical/reproduce.py --setting selected --config-file medical/new_selected.json --execute
```

Five-seed summaries include the screening seed0. Exact repeated configurations
reused prior runs in the reported archive; `table4_cases.json` identifies each
source and prediction file, including this reuse. The command generator starts
fresh runs by default. cuDNN benchmarking/TF32 and hardware can produce run-to-run
variation; archived predictions fix the exact outputs used for the reported tables.

## Revision trajectories and additional seeds

The following command prints the training jobs for the new paired trajectory
analysis on PneumoniaMNIST and BloodMNIST. Add `--execute` to train with the
locked validation-selected configurations and record raw-logit geometry from
initialization through epoch 100.

```bash
python medical/reproduce.py --setting revision-trajectory
```

The additional seed study uses the same locked loss configurations for CE, LN,
and SLN on all three datasets. For example, this command generates the additional
SLN runs for seeds 5–14.

```bash
python medical/reproduce.py --setting selected --method sln \
  --seeds 5 6 7 8 9 10 11 12 13 14
```

The earlier `--setting trajectory` mode reruns the PneumoniaMNIST archive,
including the earlier LN temperature comparison. The corresponding
temperature-extension runs are recorded in `records/temperature_extension*`.

## Sources

The official architecture comes from MedMNIST/experiments commit
`70b6b3a7ad7afddff1df2a3b735235830fbdb142`; official dataset information and
metric functions come from MedMNIST/MedMNIST commit
`805b74237fb5bd2db376fd94e50646b6a8905d9d`. Their Apache2.0 license texts are
included. The tiny vendored package initializer exposes only INFO and Evaluator.
The SLN loss uses the project implementation, with numerical norm epsilon1e-8.
Data are downloaded from the providers under their own terms; dataset provenance
and label mappings are documented in the manuscript and official MedMNIST metadata.
