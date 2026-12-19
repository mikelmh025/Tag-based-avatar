# Tag-based avatar creation

How can a person ask for a different hairstyle or a subtly different nose without learning the parameters of a face model?

[NeSy 2025 paper](https://proceedings.mlr.press/v284/liu25a.html) · [Earlier annotation study](https://arxiv.org/abs/2308.12642)

## Connecting a description to an edit

Start with the top row of portraits. Compare the hairline, part and outline of each hairstyle with the avatar underneath it. Which features did the prediction preserve?

[![Six portraits above the corresponding predicted hairstyles](examples/tags.jpg)](examples/tags.jpg)

*Hairstyle predictions using semantic tags. Figure 1 of [Neurosymbolic Tag-Based Annotation for Interpretable Avatar Creation](https://proceedings.mlr.press/v284/liu25a.html), NeSy 2025.*

## Why annotations need context

Compare the nose shapes below. Even within a single drawing style, a short label has to distinguish between small visual differences. Across styles, a similar label can correspond to a different shape.

[![Nose variations in two avatar styles](examples/annotation.png)](examples/annotation.png)

*Nose variants from Figure 1 of [Tag-Based Annotation for Avatar Face Creation](https://arxiv.org/abs/2308.12642), 2023.*

## Availability

This companion page includes the published figures from [Minghao Liu’s research site](https://mikelmh025.github.io/Minghao-web-page/pub/). The original external archive is no longer accessible to anonymous visitors. Training code, model weights and the underlying annotations are unavailable here.
