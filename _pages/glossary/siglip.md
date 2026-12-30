---
layout: term
permalink: /glossary/siglip/
term: siglip
title: "SigLIP"
aka: "SigLIP 2, sigmoid loss"
seo_title: "SigLIP, a model that judges every pair separately"
seo_description: "SigLIP compares pictures with texts like CLIP, but asks about each pair separately whether it fits. What this changes, with both ways calculated in Python."
answer: "SigLIP is a pair of neural networks from Google that compares pictures with texts, like CLIP. The difference is in how it was trained. CLIP chooses for each picture the best caption out of all of them. SigLIP answers a separate question about each pair, does this picture fit this text, yes or no. The answers don’t compete, so several texts can fit one picture, and training is easier to spread over many computers."
draw:
  label: "What the two models answer about a picture that two captions with the same meaning fit. CLIP gives 50 and 50%, SigLIP gives 95 and 95%."
  rows:
    - { name: "CLIP, text 1", width: 50, text: "50%", rest: true }
    - { name: "CLIP, text 2", width: 50, text: "50%", rest: true }
    - { name: "SigLIP, text 1", width: 95, text: "95%" }
    - { name: "SigLIP, text 2", width: 95, text: "95%" }
  note: "Two captions with the same meaning fit one picture. In CLIP they have to share 100% between them. SigLIP says “fits” about each. This is a calculation with made-up similarities."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "SigLIP’s loss on real photos, and a comparison with CLIP"
sources:
  - "Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). [Sigmoid loss for language image pre-training](https://arxiv.org/abs/2303.15343). ICCV."
  - "Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). [SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features](https://arxiv.org/abs/2502.14786). arXiv."
near: [clip, contrastive-learning, vision-transformer, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-siglip.png
og_image_alt: "SigLIP, a model that judges every pair separately"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## One choice or many questions

Both models have two networks. One turns a picture into a vector, a list of numbers, the other turns a text into one. Then the similarity of each picture to each text is calculated. The difference begins after this.

**[CLIP](/glossary/clip/)** divides 100% among all the texts. If one gets more, the others get less.

**SigLIP** turns every similarity into the probability of “yes” by itself.

$$P = \frac{1}{1 + e^{-(t \cdot s + b)}}$$

Here $$s$$ is the similarity of a picture and a text, and $$P$$ is the probability that they fit. The numbers $$t$$ and $$b$$ are learned in training, they set where “no” turns into “yes”. The number $$e$$ is about 2.718. The function is called a sigmoid, and the letters *Sig* in the name come from it.

## A calculation

We take three pictures and three captions, and the similarities are made up. For SigLIP we chose $$t = 10$$ and $$b = -5$$ ourselves, in the real model these numbers are learned. The second and the third captions say the same thing, for example “a sofa” and “a couch”.

```python
import numpy as np

similarity = np.array([[0.9, 0.1, 0.1],                  # rows are pictures, columns are captions
                       [0.1, 0.8, 0.8],                  # captions 2 and 3 say the same thing
                       [0.1, 0.8, 0.8]])

clip = np.exp(similarity / 0.1)
clip = clip / clip.sum(1, keepdims=True)                 # one choice out of all the captions
siglip = 1 / (1 + np.exp(-(10 * similarity - 5)))        # a separate "do they match?" for every pair

print("CLIP");   print(clip.round(2))
print("SigLIP"); print(siglip.round(2))
```

<pre class="gl-out" markdown="0"><code>CLIP
[[1.  0.  0. ]
 [0.  0.5 0.5]
 [0.  0.5 0.5]]
SigLIP
[[0.98 0.02 0.02]
 [0.02 0.95 0.95]
 [0.02 0.95 0.95]]</code></pre>

The rows are pictures, and the columns are captions. For the first picture the two models give almost the same answer, 1 and 0.98. For the second and the third CLIP divided its certainty in half, though both captions are right. SigLIP answered 0.95 about each.

## Why it is easier to train

To divide 100% among all the captions, CLIP has to see them all at once. A step of training has tens of thousands of pairs, they are spread over many computers, and each computer has to collect the vectors from all the others.

In SigLIP each pair is judged separately, so the table of pairs can be worked through in pieces, and no computer has to hold all of it. One can also simply take fewer pairs per step. In 2023 Xiaohua Zhai and colleagues showed that with few pairs per step this way of training gives better results than CLIP’s, and that more than 32,000 pairs per step hardly help.

There is one difficulty. If a step takes 1,000 pairs, each of 1,000 pictures is compared with each of 1,000 captions. That makes 1,000 right combinations and 999,000 wrong ones. If the model began by saying “perhaps” about everything, almost all of the error would come from the wrong ones, and the first steps would be spent learning to say “no”. So $$b$$ is set to −10 at the beginning, and the model starts by answering “no” to everything.

## Where it is used

SigLIP is often taken as the eye of [vision-language models](/glossary/vision-language-model/), it is used inside the models PaliGemma and LLaVA-OneVision. In 2025 SigLIP 2 came out, which understands more languages and finds objects in a picture better.

If you are choosing between CLIP and SigLIP for a search over photos, start with SigLIP. In our lesson it put the right photo first for 48% of the captions, and CLIP for 31%, though this version of SigLIP cut photos into smaller squares. For work with Stable Diffusion you need the CLIP it was trained with, the vectors of different models can’t replace each other.
