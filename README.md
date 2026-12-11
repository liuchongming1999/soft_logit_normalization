# Soft Logit Normalization (SLN)

Official code for the paper **"Optimization Dynamics of Soft Logit Normalization with Applications
to Biomedical Image Classification"** (Chong-ming Liu,
Song-ting Li, Douglas Zhou).

SLN is a minimal, drop-in loss modification. It rescales the logits before the
softmax to

$$
\tilde{\mathbf f}=\frac{\mathbf f}{\tau\,\lVert\mathbf f\rVert_2^{\gamma}},
$$

and then applies the standard cross-entropy. The single new exponent
$\gamma$ interpolates between two well-known objectives:

| $\gamma$ | objective |
|---|---|
| $\gamma=0,\ \tau=1$ | standard Cross-Entropy (CE) |
| $\gamma=1$ | Logit Normalization (LN, [Wei et al. 2022](https://arxiv.org/abs/2203.11772)) |
| $0<\gamma<1$ | **Soft Logit Normalization (SLN)** |

Geometrically, the Jacobian of the SLN logit transform has a *tangential*
eigenvalue $1/(\tau\lVert\mathbf f\rVert_2^\gamma)$ and a *radial* eigenvalue
$(1-\gamma)/(\tau\lVert\mathbf f\rVert_2^\gamma)$, whose ratio is exactly
$1-\gamma$ — independent of the datapoint. LN ($\gamma=1$) deletes the radial
component entirely; SLN restores a controlled fraction $1-\gamma$ of it.

<p align="center">
  <img src="assets/gradient_sln.png" width="90%">
</p>

*Trainable-feature toy example: a linear model on 2D points whose inputs are
themselves optimized. Features drift along the loss-induced directions
(here SLN). See [`toy_example/`](toy_example/).*

---

## Reproduce the revised manuscript

The JORSC revision reports validation-selected CIFAR comparisons and evaluations
on PneumoniaMNIST, BloodMNIST, and PathMNIST. The result records and training
commands are linked in the [CIFAR guide](cifar/README.md) and the
[MedMNIST guide](medical/README.md).

The following commands rebuild the revised tables and medical figures from the archived records.

```bash
python cifar/validation/verify_revision.py
python medical/verify_revision.py
python medical/plot_revision.py
```

The [thesis supplement](supplementary/thesis/README.md) provides the ImageNet
and GLUE results and their evaluation code.

## Installation

```bash
git clone https://github.com/liuchongming1999/soft_logit_normalization.git
cd soft_logit_normalization
pip install -r requirements.txt
```

The core loss has **no other dependency than PyTorch** and can also be used
standalone (just copy [`sln/losses.py`](sln/losses.py)).

## Use SLN in your own training

```python
import torch
from sln import SLNLoss

criterion = SLNLoss(gamma=0.7, tau=0.2)   # practical starting defaults

for images, targets in train_loader:
    logits = model(images)                # raw logits
    loss = criterion(logits, targets)     # SLN cross-entropy
    loss.backward()
    optimizer.step()
```

If you already compute logits and prefer to transform them yourself:

```python
from sln import sln_logits
loss = torch.nn.functional.cross_entropy(sln_logits(logits, gamma=0.7, tau=0.2), targets)
```

`LogitNormalizationLoss(tau=0.04)` is provided as the $\gamma=1$ endpoint.

The package also provides M-Softmax, the original unnormalized L-Softmax
head, and class-level NormFace/ArcFace/CosFace/Circle implementations. The
CIFAR-100 comparison uses the [validation-selected benchmark archive](cifar/validation/README.md).

```python
from sln import MSoftmaxLoss, LSoftmaxLoss

m_criterion = MSoftmaxLoss(margin=1.0)          # M-Softmax (logit-level, like CE)
head = LSoftmaxLoss(in_features=256, out_features=10, margin=4)  # L-Softmax
loss = head(backbone.feature(images), targets)   # replaces the final linear layer
```

**Choosing the exponent and temperature.** The practical starting pair is
$\gamma=0.7$, $\tau=0.2$. The local contraction balance and empirical sweeps
motivate this default; accuracy-maximizing settings depend on the task and recipe.
For class-count changes under comparable data distributions, backbone and
initialization scales, and optimization/training recipes, approximately iid
initial logit coordinates with comparable second moments give
$\tau\propto k^{-\gamma/2}$ as an initialization-scale reference. Its constant
depends on the setting. The validation-selected configurations and CIFAR-10
exponent and temperature sweeps are listed in the
[CIFAR validation guide](cifar/validation/README.md).


---

## Repository structure

```
sln/            # the core SLN loss (importable, dependency-free except torch)
toy_example/    # 2D trainable-feature toy experiment + figures/gifs
cifar/          # CIFAR training, validation-selected comparisons, and earlier archives
medical/        # MedMNIST training, paired results, and logit trajectories
theory/         # multiclass formulas, population-flow validation and binary orbits
imagenet/       # ImageNet-1K training (timm-based, ResNet / ViT)
glue/           # additional GLUE fine-tuning (BERT / DeBERTa, CE / LN / SLN)
supplementary/thesis/  # additional ImageNet and GLUE results
assets/         # figures used in this README
```

Each sub-directory has its own README with exact commands.

---

## Multiclass dynamics

The multiclass extension resolves radial, class-tangent and common-logit
directions under balanced, locally concentrated populations with
regular-simplex class means and direct logit gradient flow. Independent
float64 checks of the Hessian blocks, variance trajectories and local
covariance dynamics are provided in [`theory/`](theory/).

```bash
python theory/verify_multiclass.py
```

The manuscript also directly compares predicted mean separation, covariance
blocks and CDNV with independently integrated logit particle flows. Archived
240-case population-flow data and 432-case binary-orbit checks, with numerical
sources and figure-generation commands, are in
[`theory/population_flow/`](theory/population_flow/) and
[`theory/binary_orbits/`](theory/binary_orbits/).

```bash
python theory/verify_archives.py --recompute-selected
python theory/population_flow/plot_figures.py
python theory/binary_orbits/plot_orbits.py
```


## Results

### CIFAR-10 and CIFAR-100 across ResNet depths

Table 2 uses the same SGD settings for each loss, with learning rate 0.1 and
weight decay 0.0001. We select the loss settings and checkpoints on the
validation split and report official test accuracy as mean ± sample standard
deviation across five seeds.

| Dataset | Model | Params | CE (%) | LN (%) | SLN (%) |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | ResNet-20 | 0.27M | 91.09 ± 0.34 | 90.97 ± 0.12 | **91.29 ± 0.32** |
| CIFAR-10 | ResNet-32 | 0.47M | 91.63 ± 0.19 | 91.75 ± 0.10 | **91.97 ± 0.24** |
| CIFAR-10 | ResNet-56 | 0.86M | 91.95 ± 0.23 | 92.35 ± 0.22 | **92.37 ± 0.31** |
| CIFAR-10 | ResNet-110 | 1.73M | 91.97 ± 0.66 | 92.53 ± 0.33 | **92.97 ± 0.24** |
| CIFAR-100 | ResNet-20 | 0.30M | 65.98 ± 0.18 | 66.57 ± 0.19 | **66.87 ± 0.49** |
| CIFAR-100 | ResNet-32 | 0.49M | 67.32 ± 0.36 | 67.72 ± 0.31 | **68.87 ± 0.28** |
| CIFAR-100 | ResNet-56 | 0.88M | 69.00 ± 0.47 | 69.98 ± 0.22 | **70.45 ± 0.16** |
| CIFAR-100 | ResNet-110 | 1.76M | 70.23 ± 0.49 | 70.98 ± 0.44 | **71.16 ± 0.32** |

### Broader comparisons on CIFAR-100 with ResNet-20

Table 3 selects learning rate, weight decay, loss settings, and checkpoints
by validation accuracy. All methods use the same 45,000/5,000 training and
validation split. Detailed search grids are in the
[CIFAR validation guide](cifar/validation/README.md).

| Method | Test accuracy (%) |
|---|---:|
| CE | 68.19 ± 0.29 |
| LN | 67.87 ± 0.45 |
| SLN | 68.42 ± 0.26 |
| Label smoothing + CE | 67.53 ± 0.32 |
| Mixup + CE | 69.05 ± 0.20 |
| SAM + CE | 69.40 ± 0.39 |
| Label smoothing + SLN | 68.51 ± 0.45 |
| Mixup + SLN | 68.91 ± 0.33 |
| SAM + SLN | **69.68 ± 0.21** |
| M-Softmax | 68.54 ± 0.53 |
| L-Softmax | 50.94 ± 0.67 |
| NormFace | 67.63 ± 0.31 |
| ArcFace | 67.38 ± 0.46 |
| CosFace | 67.52 ± 0.21 |
| Circle Loss | 66.07 ± 0.16 |

### Biomedical classification

CE, LN, and SLN use the same 20-candidate validation search budget on each
MedMNIST task. The revised archive includes the locked settings, primary test
predictions, paired results for seeds 0–14, and logit trajectories. The
five-seed mean test accuracy of validation-selected SLN on BloodMNIST is
96.46 ± 0.17%. See the [MedMNIST guide](medical/README.md).

---

## Citation

If you find this code useful, please cite:

```bibtex
@article{liu2026soft,
  title  = {Optimization Dynamics of Soft Logit Normalization with Applications
            to Biomedical Image Classification},
  author = {Liu, Chongming and Li, Songting and Zhou, Douglas},
  year   = {2026}
}
```

## License

[MIT](LICENSE) © 2026 Chongming Liu (Truman)
