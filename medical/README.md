# Biomedical classification experiments

This directory reproduces the medical experiments in **Optimization Dynamics of
Soft Logit Normalization with Applications to Biomedical Image Classification**.
The experiments use the official MedMNIST v2 splits for PneumoniaMNIST,
BloodMNIST, and PathMNIST, native 28×28 inputs, and the official ResNet-18.
The archive contains test probabilities, logits, labels, and split indices
for the primary comparisons, plus metrics for the additional seeds and
training-trajectory summaries.

## Rebuild the revised results

Install NumPy, SciPy, pandas, scikit-learn, and Matplotlib for the offline
commands below. The [environment record](environment.json) lists the
training software and hardware.

```bash
python medical/verify_revision.py
python medical/plot_revision.py
```

The verifier checks all 180 validation candidates against the matched search
grid and restores the nine locked configurations in Table 10. It verifies
the saved predictions and recomputes test metrics for the 45 validation-selected
runs at seeds 0–4. The 75 fixed-default runs are reconstructed from the
original frozen predictions. The published BloodMNIST CE setting uses the same
five runs in both columns of Table 4. The verifier rebuilds Table 4, the paired
comparisons in Tables 11 and 12, and the task, trajectory, and probability
metrics in Tables 13–16.

[Selected test runs](records/revision/selected_per_seed.csv) gives the scores for
all 135 runs at seeds 0–14. [Training trajectories](records/revision/training_logit_trajectories.csv)
covers epochs 0–100 for five paired seeds per method and dataset on
PneumoniaMNIST and BloodMNIST. [Diagnostic snapshots](records/revision/diagnostic_snapshots.json)
gives the class-mean and covariance measurements on the training and validation
splits and the separate PneumoniaMNIST checkpoints used in Table 15.
The plotting command recreates Figures 7, 14, and 15 from these records.

## Data and training recipe

```bash
python medical/prepare_data.py --data-root medical/data
python medical/reproduce.py --setting default --dataset pneumoniamnist --method sln
```

The command generator prints jobs by default. Add `--execute` to run them
sequentially on the visible GPU. The common Adam recipe uses a learning rate of
0.001, weight decay of 0, a batch size of 128, and 100 epochs. The learning rate
drops by a factor of ten after epochs 50 and 75. Training uses float32 with cuDNN
TF32 enabled and no augmentation. Methods in a paired comparison use the same
initial weights and sample order.

Checkpoints maximize validation AUC, with the earliest epoch selected in a tie.
Test scores are evaluated at the locked checkpoint. AUC uses the softmax scores
supplied by each loss and accuracy uses their argmax. Fixed settings are CE
`(γ, τ) = (0, 1)`, LN `(1, 0.2)`, and SLN `(0.7, 0.2)`. Focal uses an exponent
of 2. CB-CE uses β = 0.999 with class weights normalized to mean one.

## Matched-budget validation selection

CE, LN, and SLN each screen 20 settings per dataset at seed 0. CE and LN vary τ from
0.05 to 1.00 in steps of 0.05. SLN crosses γ in {0.2, 0.4, 0.7, 0.9} with τ in
{0.05, 0.1, 0.2, 0.4, 1}. We select the setting by peak validation AUC and
break ties by lexicographic run identifier. The primary test comparison uses
seeds 0–4. The additional runs use seeds 5–14 with the same locked settings.

| Dataset | CE τ | LN τ | SLN (γ, τ) |
|---|---:|---:|---:|
| PneumoniaMNIST | 1 | 0.3 | (0.9, 1) |
| BloodMNIST | 1 | 0.15 | (0.7, 1) |
| PathMNIST | 0.7 | 0.05 | (0.4, 0.4) |

```bash
# Print the matched-budget screening jobs. Add --execute to train the grid.
python medical/reproduce.py --setting revision-screen
# After screening, lock the settings using validation records.
python medical/select_configs.py --matched-budget --run-root medical/runs \
  --output medical/runs/selected_revision.json
# Print the test runs using the settings archived with the paper.
python medical/reproduce.py --setting revision-selected --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
# Print the paired PneumoniaMNIST and BloodMNIST diagnostic jobs.
python medical/reproduce.py --setting revision-trajectory
```

Supply `--config-file medical/runs/selected_revision.json` to the two revision
evaluation modes to use a fresh search. The archived
[validation scores](records/revision/validation_screen.csv) and
[locked settings](records/revision/selected_configs.json) fix the selections
reported in the paper. The `screen`, `selected`, and `trajectory` options and
`verify_records.py` also support the original submission archive.

## Sources

The official architecture comes from MedMNIST/experiments commit
`70b6b3a7ad7afddff1df2a3b735235830fbdb142`; official dataset information and
metric functions come from MedMNIST/MedMNIST commit
`805b74237fb5bd2db376fd94e50646b6a8905d9d`. Their Apache2.0 license texts are
included. The tiny vendored package initializer exposes only INFO and Evaluator.
The SLN loss uses the project implementation, with numerical norm epsilon1e-8.
Data are downloaded from the providers under their own terms; dataset provenance
and label mappings are documented in the manuscript and official MedMNIST metadata.
