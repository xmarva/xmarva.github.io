---
layout: term
permalink: /glossary/texture-bias/
term: texture-bias
title: "Texture bias"
aka: "Shape bias, cue conflict"
seo_title: "Texture bias, why a network takes a cat for an elephant"
seo_description: "Texture bias is the habit of neural networks to recognise things by surface, while people go by shape. The cat with elephant skin, how it is measured, code."
answer: "Texture bias is the habit of a neural network to recognise things by their surface, by the pattern of fur, bark or scales, while people go mostly by shape. If a picture of a cat is repainted so that its skin looks like an elephant’s, a person will still say that it is a cat, and many networks will say that it is an elephant. The habit does no harm while the photos are ordinary, but the network makes mistakes when the surface changes, for example in fog or in a drawing."
draw:
  label: "Share of answers by shape on pictures where shape and texture disagree. People 96 percent, a very large vision transformer 87, ResNet-50 22."
  rows:
    - { name: "people", width: 96, text: "96%" }
    - { name: "ViT-22B", width: 87, text: "87%", rest: true }
    - { name: "ResNet-50", width: 22, text: "22%", rest: true }
  note: "The share of answers by shape among all that named the shape or the texture, when the two disagreed. ResNet-50 is a common network of 2015 for recognising photos, and ViT-22B is a very large one from 2023."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "People and a network look at the same 1,280 repainted pictures"
sources:
  - "Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2018). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). ICLR 2019."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
near: [ventral-stream, vision-transformer, typographic-attack, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-texture-bias.png
og_image_alt: "Texture bias, why a network takes a cat for an elephant"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A cat with the skin of an elephant

In 2018 Robert Geirhos and colleagues from Tübingen took pictures of 16 kinds of things and repainted each with the surface of another. One had the outline of a cat and the grey wrinkled skin of an elephant. Then they asked people and several neural networks what was in the picture.

From the answers one calculates the *shape bias*, the share of answers by shape among all that named either the shape or the texture. For people it was about 96%, for the network ResNet-50 about 22%. For the network the surface was more important than the outline.

## Where the habit comes from

A network looks for the easiest way to give the right answer. If in the training photos the surface is enough, it doesn’t need the shape.

We can see this in a small example. In the training pictures circles are always striped and squares always dotted. A network can tell them apart by either feature. Then we show it dotted circles and striped squares and look at what it has chosen.

```python
import numpy as np, torch
from torch import nn

torch.manual_seed(0); rng = np.random.default_rng(0)
y, x = np.mgrid[-16:16, -16:16]

def picture(shape, texture):                                 # 0 is a circle or stripes, 1 is a square or dots
    a, b, size = rng.integers(-5, 6, 2).tolist() + [rng.integers(7, 11)]
    u, v = x - a, y - b
    inside = u ** 2 + v ** 2 < size ** 2 if shape == 0 else np.maximum(abs(u), abs(v)) < size * 0.89
    p = rng.integers(0, 4)
    paint = (x + y + p) % 4 < 2 if texture == 0 else ((x + p) % 4 < 2) & ((y + p) % 4 < 2)
    return (inside * (0.3 + 0.7 * paint)).astype("float32")

def batch(shapes, textures):
    return torch.tensor(np.stack([picture(s, t) for s, t in zip(shapes, textures)]))[:, None]

net = nn.Sequential(nn.Conv2d(1, 16, 5, 2), nn.ReLU(), nn.Conv2d(16, 32, 5, 2), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 25, 2))
steps = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(300):                                         # circles are always striped, squares are always dotted
    kind = rng.integers(0, 2, 64)
    loss = nn.functional.cross_entropy(net(batch(kind, kind)), torch.tensor(kind))
    steps.zero_grad(); loss.backward(); steps.step()

kind = rng.integers(0, 2, 1000)
usual = net(batch(kind, kind)).argmax(1).numpy()
mixed = net(batch(kind, 1 - kind)).argmax(1).numpy()         # a dotted circle, a striped square
print(f"usual pictures   right answers {np.mean(usual == kind):.0%}")
print(f"mixed pictures   named by shape {np.mean(mixed == kind):.0%}   named by texture {np.mean(mixed != kind):.0%}")
```

<pre class="gl-out" markdown="0"><code>usual pictures   right answers 100%
mixed pictures   named by shape 0%   named by texture 100%</code></pre>

On the usual pictures it makes no mistakes. On the mixed ones it named all of them by texture and none by shape. No one had told it to look at the texture, but a small pattern is easier to find than the outline of the whole figure.

And nothing in the results on the usual pictures gives a hint of this. All the answers are right, and yet the network hasn’t learned what a circle is.

## How it is corrected

- **Make the texture useless in training.** Geirhos and colleagues trained the network on photos repainted in the styles of different paintings. The surface no longer helped, and the network began to look at the shape. It also became more resistant to noise and other damage to the picture.
- **Take much more data and a larger model.** The transformer ViT-22B, trained on billions of pictures, reached a shape bias of 87%.
- **Change the pictures at random**, their colours, contrast and blur, so that the network can’t rely on one feature.

## Why one should know about it

If a network recognises things by an accidental feature, it will fail where this feature is different. A model that has learned to recognise cows by the green grass may not recognise a cow on a beach. Therefore a model is checked on pictures that differ from the training ones, for example taken in another place, in bad weather or drawn by hand.

This is one of the clear differences between today’s networks and the [ventral stream](/glossary/ventral-stream/) of the brain. Children, when they learn the names of things, go by shape already at two or three years.
