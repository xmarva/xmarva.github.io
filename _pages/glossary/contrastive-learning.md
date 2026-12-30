---
layout: term
permalink: /glossary/contrastive-learning/
term: contrastive-learning
title: "Contrastive learning"
aka: "Contrastive loss"
seo_title: "Contrastive learning, how a model learns what is alike"
seo_description: "Contrastive learning brings matching pairs together and moves the others apart. The table behind CLIP worked out by hand, and a small network trained in Python."
answer: "Contrastive learning teaches a neural network, a program that learns from examples, which things belong together. It is given pairs, for example a photo and its caption, and turns each of them into a list of numbers. The lists of one pair should come out alike, and the lists from different pairs should differ. After that a new photo can be compared with a new text by comparing their lists. This is how search by meaning works, and how a photo is found by its description."
draw:
  label: "How four pictures match four captions. The first, second and fourth pictures choose their own caption with 100, 99 and 100%. The third gives 24% to its own caption and 64% to the fourth."
  cells:
    - { name: "picture 1", cells: ["+100%", "-0%", "-0%", "-0%"] }
    - { name: "picture 2", cells: ["-0%", "+99%", "-1%", "-0%"] }
    - { name: "picture 3", cells: ["-3%", "-9%", "+24%", "-64%"] }
    - { name: "picture 4", cells: ["-0%", "-0%", "-0%", "+100%"] }
  note: "Each row is a picture, and each column is a caption, from the first to the fourth. The number shows how sure the model is that they belong together. The right pairs are marked. The third picture has been matched with a wrong caption, and training will correct this."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, the model that learned pictures and captions in this way"
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How the same idea is used to train search by meaning"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
  - "van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). arXiv."
near: [embedding, softmax, cross-entropy, bi-encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-contrastive-learning.png
og_image_alt: "Contrastive learning, how a model learns what is alike"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A table of pairs

Suppose we have four photos with their four captions. A network turns every photo into a vector, that is, a list of numbers, and another network does the same with every caption. Then each photo is compared with each caption, which gives a table of 4 × 4.

The right pairs stand on the diagonal, the first photo with the first caption and so on. The other twelve cells are wrong pairs, and nobody had to prepare them. They appear by themselves when the pairs are put together.

Training wants each photo to choose its own caption.

$$L_i = -\ln \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}$$

Here $$L_i$$ is the error for photo $$i$$, $$s_{ij}$$ is its similarity to caption $$j$$, and $$s_{ii}$$ is its similarity to its own caption. Below the line the sum runs over all the captions, and $$e$$ is a constant, about 2.718. The letter $$\tau$$ (tau) is the temperature. The smaller it is, the more a small difference in similarity matters. The fraction is the function [softmax](/glossary/softmax/), which turns similarities into probabilities. The whole is [cross-entropy](/glossary/cross-entropy/), the error with one right answer. This version of it is called InfoNCE. In CLIP it is computed the other way round too, so that each caption chooses its photo.

Let us make up the similarities for four pictures and four captions and compute the probabilities with a temperature of 0.1.

```python
import torch

# how similar four pictures (rows) are to four captions (columns)
similar = torch.tensor([[0.9, 0.2, 0.1, 0.3],
                        [0.1, 0.8, 0.3, 0.2],
                        [0.2, 0.3, 0.4, 0.5],
                        [0.1, 0.2, 0.3, 0.9]])
chances = (similar / 0.1).softmax(dim=-1)  # 0.1 is the temperature
right = chances.diagonal()                 # the pairs stand on the diagonal
for number, row in enumerate(chances):
    print(f"picture {number + 1}", " ".join(f"{p:4.0%}" for p in row),
          f"  error {-right[number].log():.2f}")
print(f"mean error {-right.log().mean():.2f}")
```

<pre class="gl-out" markdown="0"><code>picture 1 100%   0%   0%   0%   error 0.00
picture 2   0%  99%   1%   0%   error 0.01
picture 3   3%   9%  24%  64%   error 1.44
picture 4   0%   0%   0% 100%   error 0.00
mean error 0.36</code></pre>

In each line there are the probabilities of the four captions for one picture and its error. The third picture gave its own caption only 24% and took the fourth, so its error is 1.44, and the others have almost none. The last line is the mean error of the four. When the networks are corrected, the vectors of picture 3 and caption 3 will come closer, and picture 3 and caption 4 will move apart.

## Halves of digits

Let us train two small networks to find pairs. We cut pictures of handwritten digits into a left and a right half. One network reads the left halves and another the right ones. Then we take a hundred new digits, and for each left half the program looks for the right half most similar to it among a hundred.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

data = load_digits()
digits = torch.tensor(data.data / 16, dtype=torch.float32).view(-1, 8, 8)
left, right = digits[:, :, :4].flatten(1), digits[:, :, 4:].flatten(1)  # two halves

def network():
    return nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 32))

torch.manual_seed(0)
first, second = network(), network()
optimizer = torch.optim.Adam([*first.parameters(), *second.parameters()], lr=0.001)

def similarity(part):
    a = nn.functional.normalize(first(left[part]), dim=-1)
    b = nn.functional.normalize(second(right[part]), dim=-1)
    return a @ b.T

new = torch.arange(1500, 1600)  # a hundred digits that training never sees
name = torch.tensor(data.target)[new]
for step in range(1001):
    if step in (0, 100, 1000):
        found = similarity(new).argmax(dim=-1)
        print(f"step {step:4}   its own half {(found == torch.arange(100)).sum():2}%,",
              f"a half of the same digit {(name[found] == name).sum()}%")
    part = torch.randint(0, 1500, (128,))
    scores = similarity(part) / 0.1
    loss = nn.functional.cross_entropy(scores, torch.arange(128))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<pre class="gl-out" markdown="0"><code>step    0   its own half  1%, a half of the same digit 8%
step  100   its own half 21%, a half of the same digit 73%
step 1000   its own half 32%, a half of the same digit 71%</code></pre>

Before training it finds the half of the same picture in 1% of cases, as if it answered at random. After 1,000 steps, that is, corrections of the networks, it finds it in 32%. *A half of the same digit* counts the cases when it took the half of another picture, but of the same digit, for example of another 3. This happens in 71% of cases, together with the exact ones, and before training it was 8%.

Nobody told the networks which digits these were. They learned to recognise them because halves of the same digit go together.

## Many pairs at once

The more pairs there are in one step, the more wrong captions each photo is compared with. To tell its own caption from thousands of others, the model has to notice small differences. So such models are given many pairs at each step. CLIP, which OpenAI published in 2021, was trained on 400 million pictures with captions from the web, 32,768 pairs in each step.

After this CLIP could sort photos into classes without extra training for these classes. It is enough to compare a photo with the texts *a photo of a dog* and *a photo of a cat* and take the more similar one.

## Where the pairs come from

| Task | The pair |
|---|---|
| Search by description | a photo and its caption |
| Search by meaning in texts | a question and a passage with the answer |
| Pictures without captions | two crops of the same photo |
| Voices | two recordings of one person |

The pairs decide what the model will consider alike. If two crops of a photo differ in colour, the model learns that colour doesn’t matter. This is good for recognising animals and bad for sorting flowers.

The lists of numbers that come out are called [embeddings](/glossary/embedding/).
