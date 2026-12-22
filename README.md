# Neurosymbolic Tag-Based Annotation for Interpretable Avatar Creation

**NeSy 2025** · Minghao Liu, Zeyu Cheng, Shen Sang, Jing Liu, James Davis

[Paper](https://proceedings.mlr.press/v284/liu25a.html) · [Interactive search](https://mikelmh025.github.io/Minghao-web-page/labs/avatar-tags/) · [Hugging Face catalog](https://huggingface.co/datasets/mikelmh025/avatar-hairstyle-tags) · [Earlier study](https://arxiv.org/abs/2308.12642)

Describe a hairstyle using nine tags. Search 517 virtual hairstyles and inspect the cost of every mismatch. The matching step runs offline with Python 3.10+ and no third-party dependencies.

```bash
python match.py 3 4 1 2 1 0 0 0 0 -k 3
python match.py 3 4 1 2 1 0 0 0 0 --collection google_cartoon
python -m unittest
```

The first query's closest match is `bitmoji/139`. Only top length differs, by two of five intervals. Its cost is 2.25 × 2/5 = **0.90**. See [catalog.csv](catalog.csv) for column order and [the dataset card](https://huggingface.co/datasets/mikelmh025/avatar-hairstyle-tags) for code ranges and weights. Ties sort by collection and item.

## What was recovered

An April 2023 training archive contained tag definitions, an early training loop and votes for 610 avatar assets. This release takes the mode of each field, breaking ties toward the lower code. It excludes 93 assets with out-of-domain votes. The original direction field allowed multiple selections. We use one category as in Appendix A. The catalog contains aggregated asset tags only.

[match.py](match.py) implements Appendix A's normalized L1 and categorical mismatch costs. [neural.py](neural.py) reconstructs the ResNet-50 predictor with four sigmoid regression heads, five classification heads, summed MSE and cross entropy, and Adam. It uses rotation and color jitter and omits horizontal flips to preserve direction labels. These scripts are a reconstruction. The original trained weights and human-image training set are unavailable here.

## Train with your own images

Install a matching PyTorch 2.3+ and torchvision pair plus Pillow. Supply a CSV with an `image` column followed by the nine tag columns from the catalog, one row per licensed training image. Paths resolve relative to the CSV. The avatar catalog alone cannot train the image encoder.

```bash
python neural.py --train annotations.csv --checkpoint tags.pt
python neural.py --predict example.jpg --checkpoint tags.pt
```

The default loads ImageNet initialization and trains for 100 epochs at 0.001 with batch size 32. Use `--scratch` to skip the download. Prediction returns nine values and five ranked catalog entries with individual distance terms.

## Connecting a description to an edit

Start with the top row of portraits. Compare the hairline, part and outline of each hairstyle with the avatar underneath it. Which features did the prediction preserve?

[![Six portraits above the corresponding predicted hairstyles](examples/tags.jpg)](examples/tags.jpg)

*Hairstyle predictions using semantic tags. Figure 1 of [Neurosymbolic Tag-Based Annotation for Interpretable Avatar Creation](https://proceedings.mlr.press/v284/liu25a.html), NeSy 2025.*

## Why annotations need context

Compare the nose shapes below. Even within a single drawing style, a short label has to distinguish between small visual differences. Across styles, a similar label can correspond to a different shape.

[![Nose variations in two avatar styles](examples/annotation.png)](examples/annotation.png)

*Nose variants from Figure 1 of [Tag-Based Annotation for Avatar Face Creation](https://arxiv.org/abs/2308.12642), 2023.*
