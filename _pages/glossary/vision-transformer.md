---
layout: term
permalink: /glossary/vision-transformer/
term: vision-transformer
title: "Vision Transformer"
aka: "ViT"
seo_title: "Vision Transformer, a network that reads a picture"
seo_description: "A Vision Transformer (ViT) cuts a picture into squares and reads them like the words of a sentence. How it works, why places matter, and code in PyTorch."
answer: "A Vision Transformer, or ViT, is a neural network that reads a picture as if it were a sentence. The picture is cut into small squares, and each square becomes a “word”, a list of numbers. Then the words go into a transformer, the same kind of network that language models are made of. Every square can be compared with every other one at once, even if they are in opposite corners. ViT is the “eye” of most models that understand both pictures and text."
draw:
  label: "Share of right answers on new handwritten digits. 87% when the network is told the place of each square, 64% when it isn’t."
  rows:
    - { name: "places known", width: 87, text: "87%" }
    - { name: "places unknown", width: 64, text: "64%", rest: true }
  note: "How often a small Vision Transformer recognised a handwritten digit. In the second case it saw the same squares but didn’t know where each had been in the picture."
lessons:
  - url: /blog/2026/transformer-architectures-11-vit/
    why: "How ViT is built, step by step, on a photo of a bear"
sources:
  - "Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2020). [An image is worth 16x16 words: transformers for image recognition at scale](https://arxiv.org/abs/2010.11929). ICLR 2021."
near: [clip, vision-language-model, self-attention, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-vision-transformer.png
og_image_alt: "Vision Transformer, a network that reads a picture"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## From a picture to a sentence

Take the usual sizes. The picture is 224 × 224 dots (pixels), and the squares, called patches, are 16 × 16. There are 14 of them in width and 14 in height, 196 in all. The picture became a “sentence” of 196 words.

Each square has 16 × 16 × 3 = 768 numbers, because the colour of a dot is described by three numbers, how much red, green and blue there is in it. A small layer of the network turns them into a vector, just as a language model turns a word into a vector.

One more vector is added to it, which says where the square was. Without it the transformer would get the squares like a pile of cut-up pieces, since by itself it doesn’t see the order.

After that everything goes as in a language model. In every layer each square gathers from the others what it needs, by means of [self-attention](/glossary/self-attention/). At the end everything is gathered into one vector, for example by averaging, and the answer is worked out from it.

## A tiny ViT

We teach a very small ViT to recognise handwritten digits. The pictures are 8 × 8 dots, and the squares are 2 × 2, so there are 16 in each. We train it twice, with the places of the squares and without them.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
digits = load_digits()                                              # 1,797 pictures of 8 × 8 dots
x, y = torch.tensor(digits.images, dtype=torch.float32) / 16, torch.tensor(digits.target)

def patches(pictures):                                              # 8 × 8 dots -> 16 patches of 2 × 2
    return pictures.unfold(1, 2, 2).unfold(2, 2, 2).reshape(len(pictures), 16, 4)

class ViT(nn.Module):
    def __init__(self, places=True, d=64):
        super().__init__()
        self.enter, self.places = nn.Linear(4, d), places           # a patch becomes a vector, like a word
        self.place = nn.Parameter(torch.randn(16, d) * 0.02)        # and is told where it was
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
        self.read, self.answer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, 10)
    def forward(self, pictures):
        v = self.enter(patches(pictures))
        return self.answer(self.read(v + self.place if self.places else v).mean(1))

print("one picture", tuple(x[0].shape), "-> patches", tuple(patches(x[:1])[0].shape))
for places in (True, False):
    model = ViT(places); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(700):
        pick = torch.randint(1400, (128,))
        loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    right = (model(x[1400:]).argmax(1) == y[1400:]).float().mean()
    print(f"{'with' if places else 'without'} the places of patches   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>one picture (8, 8) -&gt; patches (16, 4)
with the places of patches   right answers 87%
without the places of patches   right answers 64%</code></pre>

The first line of the output says that a picture of 8 × 8 became 16 squares of 4 numbers each. The network that was told the places recognised 87% of digits it hadn’t seen in training. Guessing would give about 10%. The other got 64%. It knew which strokes there were in the picture and didn’t know where.

## What is special about it

Before ViT pictures were read by convolutional networks. They look through a small window and move it over the picture, so they know from the start that neighbouring dots are connected. ViT knows nothing of the kind and has to learn it from examples.

So it needs a lot of them. In 2020 Alexey Dosovitskiy and colleagues from Google showed that ViT is weaker than convolutional networks if it is trained on about a million pictures. When it was first trained on 300 million, it overtook them.

Usually you don’t have to collect that many yourself. You take a pretrained ViT and [train it a little further](/glossary/fine-tuning/) on your own pictures, and a few hundred are often enough.

## Where it is used

- In [CLIP](/glossary/clip/) and [SigLIP](/glossary/siglip/), which compare pictures with texts.
- In [vision-language models](/glossary/vision-language-model/), where it reads the picture you sent to a chatbot.
- In medicine and astronomy, where pictures are searched for something rare.

The smaller the squares, the more details can be seen, and the more work there is. If the side of a square is halved, there are four times as many squares, and the comparisons of each with each grow sixteen times.
