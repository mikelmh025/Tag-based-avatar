[Overview](../README.md) · [Interactive search](https://mikelmh025.github.io/Minghao-web-page/labs/avatar-tags/#search) · [Download CSV](../catalog.csv)

# How a match is scored

The search adds nine penalties. Ordered tags use the fraction of the full scale separating two values. Categorical tags charge the full weight for a mismatch. Each term is scored independently. A score of zero means the tags agree exactly. Ties sort by collection and numeric item ID.

```bash
python match.py 3 4 1 2 1 0 0 0 0 -k 3
```

| Rank | Catalog ID | What differs | Cost |
| ---: | --- | --- | ---: |
| 1 | bitmoji/139 | Top length | 0.900 |
| 2 | google_cartoon/36 | Top and side length | 1.012 |
| 3 | novelai_male/37 | Top length and curl, side curl | 1.117 |

For the first result, top length differs by two of five intervals. Its cost is 2.25 × 2/5 = 0.90.

## Tag dictionary

| Column | Zero-based codes | Distance | Weight |
| --- | --- | --- | ---: |
| top_length | 0–5 | absolute difference / 5 | 2.25 |
| top_direction | 0–7 | mismatch | 2 |
| top_curly | 0–3 | absolute difference / 3 | 1 |
| side_length | 0–4 | absolute difference / 4 | 2.25 |
| side_curly | 0–3 | absolute difference / 3 | 1 |
| braid_tf | 0–1 | mismatch | 5 |
| braid_count | 0–3 | mismatch | 2 |
| braid_position | 0–2 | mismatch | 1 |
| braid_type | 0–4 | mismatch | 1 |

Sum the weighted terms for the distance in Appendix A. Codes for discrete fields are category IDs. Direction codes in order denote down, diagonally down, horizontal, diagonally up, center part, side part, up, and swept back. Some historical votes combined directions. This release retains one modal code per field.

## Provenance and limitations

Derived from the authors' April 2023 avatar annotation archive. Of 610 entries, 92 had a side-length vote outside the published domain and one had an out-of-range top curliness vote. We excluded those entire rows. For each remaining attribute we took the most frequent code, breaking ties toward the lower ID. This deterministic reconstruction loses ambiguity and can produce combinations of braid attributes that no individual selected.

| Collection | Rows |
| --- | ---: |
| bitmoji | 119 |
| google_cartoon | 110 |
| metahuman_female | 34 |
| metahuman_male | 34 |
| novelai_female | 107 |
| novelai_male | 113 |

Collection names reflect source library labels. The filtered catalog is a research companion and may differ from the asset set used for reported results. No rights to third-party assets are conveyed.

Minghao Liu, Zeyu Cheng, Shen Sang, Jing Liu and James Davis. *Neurosymbolic Tag-Based Annotation for Interpretable Avatar Creation*. PMLR 284, 2025.
