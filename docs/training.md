[Overview](../README.md) · [Catalog](catalog.md) · [Experiments](benchmark.md)

# Training and validation

Run all commands from the repository root after installing [the requirements](../requirements.txt). The released weights come from the [eight-epoch run](#rebuild-the-eight-epoch-run). To prepare another dataset, see [Train with your own images](#train-with-your-own-images).

## Validation

We evaluated the retrained model on **2,563 photos** after excluding five exact training matches and one near-duplicate. The constant baseline predicts the training median for continuous tags and the most common class for categorical tags.

| Validation metric | Constant | ResNet-50, epoch 8 |
| --- | ---: | ---: |
| Weighted tag distance ↓ | 4.810 | 2.158 |
| Top hair direction accuracy ↑ | 23.72% | 59.66% |
| Braid presence accuracy ↑ | 77.45% | 93.91% |
| Catalog hit at 1 ↑ | 0.31% | 22.67% |
| Catalog hit at 5 ↑ | 2.11% | 36.95% |

We release the last epoch. Epoch 7 had slightly lower validation distance (2.149). The audit flagged exact file hashes and 32 × 32 RGB thumbnails within two pixel levels RMS of a training image. Similar identities or alternate views can still cross the split.

Hits measure agreement with the reference **tag-based search**. We accept any asset tied for the lowest reference cost in the 517-profile catalog. These are proxy retrieval metrics, distinct from the paper’s human judgments. The 204 original study images were held out of training and validation.

[All eight epochs](results/validation.csv) · [Supplementary experiments](benchmark.md)

## Data sources and reconstruction

An April 2023 training archive contained tag definitions, an early training loop and votes for 610 avatar assets. This release takes the mode of each field, breaking ties toward the lower code. It excludes 93 assets with out-of-domain votes. The original direction field allowed multiple selections. We use one category as in Appendix A. The catalog contains aggregated asset tags only.

[match.py](../match.py) implements Appendix A's normalized L1 and categorical mismatch costs. [neural.py](../neural.py) reconstructs the ResNet-50 predictor with four sigmoid regression heads, five classification heads, summed MSE and cross entropy, and Adam. It uses rotation and color jitter and omits horizontal flips to preserve direction labels. These scripts are a reconstruction. The original trained weights remain unavailable. A separate archive contained the 14,610 training photos, the split assignments and 17,383 sets of human-image tag votes. The training and evaluation sets remain private. The photos come from [FairFace](https://github.com/joojs/fairface) by Kärkkäinen and Joo, WACV 2021 (CC BY 4.0).

## Rebuild the eight-epoch run

We used the modal vote for each human attribute, resolving ties toward the lower ID. The human archive encodes side length from 0 to 5. The six-level flag maps that fraction to the catalog’s continuous 0–4 scale. Omit it for data that already follows the catalog scale. The original training split contained 14,592 unique file hashes in 14,610 rows. We preserved that sampling frequency.

Prepare CSVs with relative image paths as described below. This run caches resized images on the GPU, fine-tunes the ImageNet encoder and heads together with AdamW, and uses a one-cycle schedule with peak learning rates 0.00008 and 0.001 respectively. It applies brightness and contrast jitter, uses batch size 64 and seed 42, and enables bfloat16 where supported. We ran this configuration on an RTX 6000 Ada with PyTorch 2.3.0.

```bash
python -m experiments.finetune train.csv --six-level-side
python -m experiments.audit train.csv val.csv
python -m experiments.evaluate train.csv filtered.csv --six-level-side
python -m experiments.export runs/nesy/epoch-08.pt --out retrained.safetensors
```

## Train with your own images

Install a matching PyTorch 2.3+ and torchvision pair plus Pillow. Supply a CSV with an `image` column followed by the nine tag columns from the catalog, one row per licensed training image. Paths resolve relative to the CSV. The avatar catalog alone cannot train the image encoder.

```bash
python neural.py --train annotations.csv --checkpoint tags.pt
python neural.py --predict example.jpg --checkpoint tags.pt
```

The command in this section loads ImageNet initialization and trains for 100 epochs at 0.001 with batch size 32. Use `--scratch` to skip the download. Prediction returns nine values and five ranked catalog entries with individual distance terms.
