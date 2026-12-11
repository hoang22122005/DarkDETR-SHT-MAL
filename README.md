# DarkDETR-SHT-MAL

Research code for *Semantic Head Transplant and Gated Matchability-Aware Loss for Low-Light Object Detection with RF-DETR* by Dang Hoang and Nguyen Duc Anh.

Semantic Head Transplant (SHT) transfers corresponding COCO classifier rows into the RF-DETR Large encoder proposal and decoder heads, then adjusts biases using the training class frequencies. Gated Matchability-Aware Loss (MAL) blends the original and matchability-aware classification objectives during training. All three variants share the RF-DETR inference graph.

## Reported results

The ExDark comparison reports one matched run selected by validation EMA AP. Test AP uses COCO bounding-box AP averaged over IoU 0.50–0.95. The NOD columns report AP on both cameras combined and use the paper's separate RGB protocols.

| Variant | ExDark Test AP (%) | NOD zero-shot AP (%) | NOD supervised AP (%) |
| --- | ---: | ---: | ---: |
| RF-DETR Large baseline | 64.119 | 30.49 | 56.21 |
| + SHT | 64.544 | 31.26 | 56.30 |
| + SHT + MAL | 64.822 | 31.57 | 56.65 |

See [paper metrics](results/paper_metrics.json) for per-class, per-camera and aggregate scores, and [efficiency provenance](results/efficiency_profile.json) for the 704-pixel Tesla T4 profile. Reported values come from the archived experiments.

## Installation

Use a CUDA-capable Linux environment with Python 3.11 or 3.12 and a CUDA-compatible PyTorch installation. Follow the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to match the environment's driver. The archived training workflows ran on Kaggle with one Tesla T4.

```bash
git clone https://github.com/roboflow/rf-detr.git ../rf-detr
git -C ../rf-detr checkout 7433d5919d0f7e72cc6cb78663e0a731afd499e0
python -m pip install -e '../rf-detr[train,augment]'
python -m pip install pycocotools
python reproduce.py --help
```

## Data and checkpoints

Obtain [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) and [NOD](https://github.com/igor-morawski/NOD) from their maintainers and follow their dataset terms. Obtain the paper's prepared COCO split and any archived checkpoints required for exact replay from the corresponding author. Images, third-party annotations and weights are distributed separately under their own terms. Expected digests are stored in [the experiment configs](configs). The ExDark training entry point also checks the upstream `rf-detr-large-2026.pth` by SHA-256. Use the upstream Large detector checkpoint associated with the pinned repository revision.

Prepare an ExDark development root with `train/` and `valid/` and no `test/`. Each folder contains its exact `_annotations.coco.json` with images at the relative paths in that file. For held-out replay use a separate root with all 1,473 Test images in `test/` and the verified `train/_annotations.coco.json` as category metadata. Training images are unnecessary in the replay root. The frozen split contains 5,301 Train, 589 Validation and 1,473 Test images. The commands reject annotation or selected-weight hashes that differ from the manuscript protocol.

## Reproduce the experiments

Run training variants in separate Kaggle sessions or with clean `/kaggle/working` directories. The training runners keep their archived Kaggle output structure and save the checkpoint selected by Validation EMA AP.

```bash
python reproduce.py verify-exdark --dataset /path/to/exdark-development train valid
python reproduce.py exdark-train sht-mal \
  --dataset /path/to/exdark-development --weights /path/to/rf-detr-large-2026.pth
python reproduce.py exdark-test sht-mal \
  --dataset /path/to/exdark-heldout --checkpoint /path/to/archived-mal.pth \
  --output outputs/exdark-mal
```

Replace `sht-mal` with `baseline` or `sht` for the matched controls. Exact replay checks the archived checkpoint SHA-256. A fresh training run's checkpoint must not be substituted for the archived one when reporting exact replay.

On Kaggle, the NOD training workflow expects `NOD_Sony_Nikon_train.json`, `NOD_Sony_Nikon_val.json`, their official JPEGs or camera archives, and the matching ExDark checkpoint as `m0.pth`, `sht.pth` or `mal.pth` in `/kaggle/input`. For zero-shot replay, attach the authors' frozen NOD bundle or its unpacked equivalent with empty Train and Validation metadata and the three frozen ExDark checkpoints. For supervised Test replay attach the original NOD Test annotation, its JPEGs and the three NOD-trained checkpoint files named in [the supervised config](configs/nod_supervised/test.json).

```bash
python reproduce.py nod-train sht-mal
python reproduce.py nod-zero-shot
python reproduce.py nod-supervised-test
```

Each protocol has a readable source snapshot under [src](src) and a frozen config under [configs](configs). Shared support modules are retained where imported by the archived runners. [Notebook digests](provenance/notebook_sha256.json) identify the original snapshots. The release wrapper separates data from code and exposes only the manuscript variants.

The release check parsed the exported Python sources, verified ExDark split hashes and Test image coverage, and ran the MAL smoke checks. Full training and evaluation runs were performed by the archived workflows. The exported entry points have not been rerun end to end.

## Acknowledgments

- [RF-DETR](https://github.com/roboflow/rf-detr) provides the detector. Follow its license for the installed dependency.
- [DEIM](https://github.com/Intellindust-AI-Lab/DEIM) provides the matchability-aware loss formulation used by the adaptation.
- The study uses [ExDark](https://doi.org/10.1016/j.cviu.2018.10.010) and [NOD](https://doi.org/10.5244/C.35.317). Dataset permissions remain with their respective rights holders.
