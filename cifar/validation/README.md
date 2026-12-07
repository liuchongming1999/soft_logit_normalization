# CIFAR validation-selected experiments

The JORSC revision splits the official training data into 45,000 training and
5,000 validation images with a stratified split and seed 12345. Each candidate
is trained with seeds 0–4. We select the earliest checkpoint attaining each
run's highest validation accuracy and select the shared configuration by mean
validation accuracy. The reported test accuracies come from the official
10,000-image test split.

## Check the revised results

```bash
python cifar/validation/verify_revision.py
```

The script checks the saved seed records and writes Tables 2, 3, and 9 and the
CIFAR-10 exponent sweep to `generated/revision/`. Table 9 identifies each
temperature selected by mean validation accuracy. Table 3 uses the archive of
675 validation histories, configuration choices, and test evaluation receipts.
The earlier [archive verifier](verify_records.py) also reconstructs the
original side-by-side comparison on the same ResNet-20 dataset.

## Train the Table 2 and ablation grids

Table 2 uses SGD with learning rate 0.1, weight decay 0.0001, momentum 0.9, and
batch size 128. With the same optimizer, the CIFAR-10 ablation sweeps gamma
from 0 to 1 at tau 0.2 and sweeps tau in {0.1, 0.2, 0.4, 0.8, 1} at gamma
0, 0.7, and 1. At gamma 0, changing tau gives temperature-scaled CE.
The two sweeps share three settings. The [run records](records/revision_results.json)
give the exact grids and the archived validation checkpoint scores.

With the torchvision CIFAR data already present under `./data`, run the
following commands from the repository root. The launcher writes portable
validation-training configurations and prints their commands. Add
`--execute` to run them on the GPU set by `--gpu`.

```bash
python cifar/validation/reproduce_revision.py --dataset cifar10 --depth 20 \
  --data-root ./data --output-root ./runs/cifar_revision
python cifar/validation/reproduce_revision.py --experiment ablation \
  --data-root ./data --output-root ./runs/cifar_revision
```

All depths use 160 epochs on CIFAR-10. CIFAR-100 uses the same 160-epoch
schedule for ResNet-20 and ResNet-32 and 200 epochs with five warm-up epochs
for ResNet-56 and ResNet-110. The launcher uses the archived CUDA trainer.
The trainers read the training and validation splits and save validation-selected
checkpoints. The result verifier uses the archived test evaluations.

## Train the broader Table 3 comparison

On CIFAR-100 with ResNet-20, each method searches nine configurations using
five seeds per configuration. This search includes optimizer settings.
There are 405 standalone runs and 270 runs for label smoothing, Mixup, and SAM.
Use the stored configurations with the existing launcher.

```bash
python cifar/validation/reproduce.py --data-root ./data --output-root ./runs/validation
python cifar/validation/reproduce.py --data-root ./data --output-root ./runs/validation \
  --methods sam_sln --gpu 0 --execute
```

The first command prints all 675 commands. The second trains one method's 45
runs sequentially. The archived evaluators in `source/*/evaluate*.py`
document the validation lock and official test evaluation used for this table.
The saved outcomes and original source hashes are in `records/` and
`manifest.json`.
