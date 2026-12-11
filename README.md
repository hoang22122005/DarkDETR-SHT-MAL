# DarkDETR-SHT-MAL

Research code for *Semantic Head Transplant and Gated Matchability-Aware Loss for Low-Light Object Detection with RF-DETR* by Dang Hoang and Nguyen Duc Anh.

Semantic Head Transplant (SHT) transfers corresponding COCO classifier rows into the RF-DETR Large encoder proposal and decoder heads, then adjusts biases using the training class frequencies. Gated Matchability-Aware Loss (MAL) blends the original and matchability-aware classification objectives during training. All three variants share the RF-DETR inference graph.

[Checkpoint release](https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/tag/v1.0.0) · [Installation](#installation) · [Image inference](#inference-on-one-image) · [Reproduction](#reproduce-the-experiments) · [Citation](CITATION.cff)

## Model zoo

The ExDark comparison reports one matched run selected by validation EMA AP. Test AP uses COCO bounding-box AP averaged over IoU 0.50–0.95. The NOD columns report AP on both cameras combined and use the paper's separate RGB protocols.

| Variant | ExDark Test AP (%) | NOD zero-shot AP (%) | NOD supervised AP (%) | ExDark checkpoint | NOD supervised checkpoint | Training configs |
| --- | ---: | ---: | ---: | --- | --- | --- |
| RF-DETR Large baseline | 64.119 | 30.49 | 56.21 | [exdark-baseline.pth][exdark-baseline] | [NOD baseline][nod-baseline] | [ExDark](configs/exdark_train/baseline.json), [NOD](configs/nod/baseline.json) |
| + SHT | 64.544 | 31.26 | 56.30 | [exdark-sht.pth][exdark-sht] | [NOD + SHT][nod-sht] | [ExDark](configs/exdark_train/sht.json), [NOD](configs/nod/sht.json) |
| + SHT + MAL | 64.822 | 31.57 | 56.65 | [exdark-sht-mal.pth][exdark-mal] | [NOD + SHT + MAL][nod-mal] | [ExDark](configs/exdark_train/sht-mal.json), [NOD](configs/nod/sht-mal.json) |

Use the ExDark checkpoints for 12-class detection on ExDark and zero-shot transfer to NOD. Use the NOD checkpoints for 3-class detection after supervised NOD fine-tuning. Each checkpoint contains the selected EMA weights, takes RGB inputs at 704 × 704, and is approximately 135 MB. The release provides a [SHA256SUMS manifest][checksums], and the evaluation commands check the expected digests in their [frozen configurations](configs).

See [paper metrics](results/paper_metrics.json) for per-class, per-camera and aggregate scores, and [efficiency provenance](results/efficiency_profile.json) for the 704-pixel Tesla T4 profile. Reported values come from the archived experiments.

## Installation

Use a CUDA-capable Linux environment with Python 3.11 or 3.12 and a CUDA-compatible PyTorch installation. Follow the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to match the environment's driver. The archived training workflows ran on Kaggle with one Tesla T4.

```bash
git clone https://github.com/hoang22122005/DarkDETR-SHT-MAL.git
cd DarkDETR-SHT-MAL
git clone https://github.com/roboflow/rf-detr.git ../rf-detr
git -C ../rf-detr checkout 7433d5919d0f7e72cc6cb78663e0a731afd499e0
python -m pip install -e '../rf-detr[train,augment]'
python -m pip install pycocotools
python reproduce.py --help
```

## Inference on one image

Download a checkpoint from the model zoo. This example uses the final ExDark model and writes the detected class, score and box coordinates to JSON. For the NOD counterpart, select `nod` and pass the NOD checkpoint. The inference command also accepts `--device cpu`.

```bash
mkdir -p weights
curl -fL https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/exdark-sht-mal.pth \
  -o weights/exdark-sht-mal.pth
python predict.py exdark sht-mal --checkpoint weights/exdark-sht-mal.pth \
  --image /path/to/image.jpg --device cuda:0 --threshold 0.28 > detections.json
```

After downloading all six files, save [SHA256SUMS][checksums] in the same directory and run `(cd weights && sha256sum -c SHA256SUMS)`.

## Datasets

Obtain [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) and [NOD](https://github.com/igor-morawski/NOD) from their maintainers and follow their dataset terms. Request the exact prepared ExDark COCO split from the corresponding author in [CITATION.cff](CITATION.cff). ExDark training starts from the upstream [COCO-pretrained RF-DETR Large checkpoint](https://storage.googleapis.com/rfdetr/rf-detr-large-2026.pth). The training entry point verifies that file's SHA-256.

Prepare an ExDark development root with `train/` and `valid/` and no `test/`. Each folder contains its exact `_annotations.coco.json` with images at the relative paths in that file. For held-out replay use a separate root with all 1,473 Test images in `test/` and the verified `train/_annotations.coco.json` as category metadata. Training images are unnecessary in the replay root. The frozen split contains 5,301 Train, 589 Validation and 1,473 Test images. The commands reject annotation or selected-weight hashes that differ from the manuscript protocol.

## Reproduce the experiments

### ExDark

Run training variants in separate Kaggle sessions or with clean `/kaggle/working` directories. The training runners keep their archived Kaggle output structure and save the checkpoint selected by Validation EMA AP.

```bash
python reproduce.py verify-exdark --dataset /path/to/exdark-development train valid
python reproduce.py exdark-train sht-mal \
  --dataset /path/to/exdark-development --weights /path/to/rf-detr-large-2026.pth
python reproduce.py exdark-test sht-mal \
  --dataset /path/to/exdark-heldout --checkpoint weights/exdark-sht-mal.pth \
  --output outputs/exdark-mal
```

Replace `sht-mal` with `baseline` or `sht` for the matched controls. Exact replay checks the archived checkpoint SHA-256. A fresh training run's checkpoint must not be substituted for the archived one when reporting exact replay.

If the evaluation reports non-finite detections on your GPU, add `--fp32`. This runs the same checkpoint and COCO evaluator in full precision. Compare the resulting AP with the archived scores allowing for differences in hardware and arithmetic precision.

### NOD

For both evaluation protocols, prepare the following root using the 721 official NOD RGB JPEGs. Download the [original combined Test annotation](https://raw.githubusercontent.com/igor-morawski/NOD/main/annotations/Combined/NOD_Sony_Nikon_test.json) and save it byte-for-byte under the filename shown. The two marker files contain `{"images": [], "annotations": [], "categories": [...]}`, with `categories` copied from the Test annotation.

```text
nod-test/
  test/_annotations.coco.json
  test/<JPEG files at the paths named in the annotation>
  train/_annotations.coco.json
  valid/_annotations.coco.json
  checkpoints/m0.pth
  checkpoints/sht.pth
  checkpoints/mal.pth
```

The `checkpoints/` entries are required for zero-shot evaluation. Copy `exdark-baseline.pth`, `exdark-sht.pth` and `exdark-sht-mal.pth` to `m0.pth`, `sht.pth` and `mal.pth`, respectively. For supervised evaluation, supply the separate NOD weights directory with the three original filenames from the release.

```bash
python reproduce.py nod-zero-shot --dataset /path/to/nod-test --output outputs
python reproduce.py nod-supervised-test --dataset /path/to/nod-test \
  --checkpoints /path/to/nod-weights --output outputs
```

Both NOD evaluation commands accept `--variant sht-mal` to evaluate only the final model, or `--fp32` to use full precision. Save the JSON annotations as UTF-8 without a byte-order mark.

For NOD training on Kaggle, attach the official `NOD_Sony_Nikon_train.json`, `NOD_Sony_Nikon_val.json`, their JPEGs or camera archives, and the matching ExDark checkpoint under its short filename (`m0.pth`, `sht.pth` or `mal.pth`) in `/kaggle/input`.

```bash
python reproduce.py nod-train sht-mal
```

Each protocol has a readable source snapshot under [src](src) and a frozen config under [configs](configs). Shared support modules are retained where imported by the archived runners. [Notebook digests](provenance/notebook_sha256.json) identify the original snapshots. The release wrapper separates data from code and exposes only the manuscript variants.

## Verification

The six released checkpoints passed SHA-256 verification and single-image GPU inference through `predict.py`. The release check also verified the locked ExDark split annotation hashes and the 1,473 Test image paths, and ran the MAL smoke checks. The paper reports the archived training and evaluation runs.

## Citation

If you use these checkpoints or this code, cite the companion manuscript by Dang Hoang and Nguyen Duc Anh. See [CITATION.cff](CITATION.cff) for the manuscript title and machine-readable citation metadata.

## Acknowledgments

- The released checkpoints fine-tune [Roboflow RF-DETR Large](https://github.com/roboflow/rf-detr). Its Apache 2.0 terms are included in [the upstream license](third_party/RF-DETR-LICENSE.txt).
- [DEIM](https://github.com/Intellindust-AI-Lab/DEIM) provides the matchability-aware loss formulation used by the adaptation.
- The study uses [ExDark](https://doi.org/10.1016/j.cviu.2018.10.010) and [NOD](https://doi.org/10.5244/C.35.317). Dataset permissions remain with their respective rights holders.

[exdark-baseline]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/exdark-baseline.pth
[exdark-sht]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/exdark-sht.pth
[exdark-mal]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/exdark-sht-mal.pth
[nod-baseline]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/rf-detr-nod-rgb-m0-s42-10e_best.pth
[nod-sht]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/rf-detr-nod-rgb-sht-s42-10e_best.pth
[nod-mal]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/rf-detr-nod-rgb-mal-sht-s42-10e_best.pth
[checksums]: https://github.com/hoang22122005/DarkDETR-SHT-MAL/releases/download/v1.0.0/SHA256SUMS
