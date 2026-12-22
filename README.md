<p align="center">
  <a href="https://mikelmh025.github.io/Minghao-web-page/labs/avatar-tags/"><img width="100%" src="docs/figures/cover.svg" alt="Interpretable avatar creation · NeSy 2025 · 9 editable tags, 517 hairstyles and 6 collections"></a>
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v284/liu25a.html"><b>Paper</b></a> ·
  <a href="https://mikelmh025.github.io/Minghao-web-page/labs/avatar-tags/#search"><b>Try the demo</b></a> ·
  <a href="https://huggingface.co/mikelmh025/avatar-hairstyle-resnet50"><b>Model</b></a> ·
  <a href="https://huggingface.co/datasets/mikelmh025/avatar-hairstyle-tags"><b>Dataset</b></a> ·
  <a href="docs/training.md"><b>Training</b></a> ·
  <a href="docs/citation.bib"><b>BibTeX</b></a>
</p>

What if the curls look right but the part is wrong? Edit one tag and rerun the search. A ResNet-50 predicts nine hairstyle attributes from a portrait. A separate search ranks 517 hairstyles and explains every mismatch. You can add a new style without retraining the network.

## From a photo to an avatar

[![Six portraits paired with the original paper’s avatar predictions](docs/figures/tags.jpg)](https://proceedings.mlr.press/v284/liu25a.html)

*Figure 1 from the paper. The downloadable model was retrained for this release.*

## Search with nine tags

Run from the repository root with Python 3.10+. The search works offline with no extra packages.

```bash
python match.py 3 4 1 2 1 0 0 0 0 -k 3
```

The closest match is **bitmoji/139**. Eight tags match. Top length differs by two steps out of five, so the total cost is **2.25 × 2/5 = 0.90**. [Explore the scoring rules](docs/catalog.md)

## Predict tags from a portrait

```bash
python -m pip install -r requirements.txt
curl -fL https://huggingface.co/mikelmh025/avatar-hairstyle-resnet50/resolve/main/model.safetensors -o model.safetensors
python neural.py --predict portrait.jpg --checkpoint model.safetensors
```

Use a cropped portrait you have permission to process. Inference runs locally and returns the five closest catalog entries with per-tag costs.

[Train and validate](docs/training.md) · [Additional experiments](docs/benchmark.md) · [Run tests](tests/README.md)

---

**[Neurosymbolic Tag-Based Annotation for Interpretable Avatar Creation](https://proceedings.mlr.press/v284/liu25a.html)**<br>
Minghao Liu, Zeyu Cheng, Shen Sang, Jing Liu and James Davis · NeSy 2025
