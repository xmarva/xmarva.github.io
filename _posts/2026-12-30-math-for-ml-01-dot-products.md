---
layout: post
title: "Dot products and cosine similarity in 4,096 dimensions"
date: 2026-12-30 09:01:00
description: "Why 0.30 in one model is worth almost as much as 0.78 in another, what a good cosine similarity is, and how guilt becomes the nearest neighbour of Monday."
tags: [math-for-ml, linear-algebra, cosine-similarity, embeddings, attention, johnson-lindenstrauss, qwen3, kimi-k2]
categories: machine-learning
thumbnail: /assets/posts/math/01/cover.png
og_image: https://modelsofmind.com/assets/posts/math/01/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Math for modern machine learning</strong> · lesson 1 of 21 · <a href="/teaching/math-for-machine-learning/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-01-dot-products-and-cosines">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m01_dot_products.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">code on GitHub</a></p>

There is a line like `if similarity > 0.7` somewhere in your code, or in the code of a colleague you respect. Ask
where the 0.7 came from, and you'll hear that it looked about right.

Here is a small test for it. One model gives two words a similarity of 0.78.

Another model gives two words 0.30. Nobody can get more than 1. Which two words are closer?

They are the same two words, Monday and Tuesday. The 0.78 comes from Qwen3-0.6B, a language model small enough for a laptop, and the 0.30 from Qwen3-8B, a much larger model of the same family.

The larger one knows the days of the week perfectly well. With a threshold of 0.7 it would have to deny that Monday has anything to do with Tuesday.

The number is called *cosine similarity*. Semantic search stands on it, so do recommendations, and so do the chatbots that look something up in your documents before they answer.

It behaves like a mark at school. There are teachers who never give more than a B, and there are teachers who give an A for turning up.

To know what a mark is worth, you have to know what this teacher gives to everybody else. For a cosine it means comparing it with the cosines of random pairs in the same model.

It gets worse. In some models you can change the cosines as you like, and every answer of the model stays the same.
To see it, take a napkin, two films and one viewer.

Describe a film by two numbers, how much comedy it has and how much space. Film A is $$(1, 1)$$. Film B is $$(1, -1)$$, just as funny, and the minus says that it never leaves the ground.

Drawn as arrows, the two films stand at a right angle. The cosine of a right angle is 0, so by this measure they have nothing in common.

A viewer is two numbers as well, how much they like each of the two things, say $$(3, 1)$$. To predict how much the
viewer will enjoy a film, the model multiplies the numbers in pairs and adds the results up: $$3 \cdot 1 + 1 \cdot 1
= 4$$ for film A and $$3 \cdot 1 - 1 \cdot 1 = 2$$ for film B.

Now multiply the first number of every film by 3 and divide the second by 3, and do the opposite to the viewer.

The films become $$(3, \frac13)$$ and $$(3, -\frac13)$$, the viewer becomes $$(1, 3)$$, and the predictions are $$1 \cdot 3 + 3 \cdot \frac13 = 4$$ and $$1 \cdot 3 - 3 \cdot \frac13 = 2$$, the same as before. The cosine between the two films is now 0.98. Do it the other way round, and it is −0.98.

<figure class="tfs-play tfs-stretch" markdown="0">
<p class="tfs-play-title">Stretch the plane and watch the numbers under it</p>
<div class="tfs-stretch-planes">
<svg viewBox="-112 -112 224 224" role="img" aria-label="Two films as arrows. Their directions follow the slider"><path class="axis" d="M-108 0H108M0 -108V108"/><text x="106" y="-6" text-anchor="end">comedy</text><text x="-6" y="-101" text-anchor="end">space</text><path class="arc"/><path class="a"/><path class="b"/><text class="a-name">A</text><text class="b-name">B</text></svg>
<svg viewBox="-12 -112 324 224" role="img" aria-label="The viewer as an arrow, stretched the opposite way"><path class="axis" d="M-8 0H306M0 -108V108"/><text x="304" y="-6" text-anchor="end">likes comedy</text><text x="6" y="-101">likes space</text><path class="u"/><text class="u-name">viewer</text></svg>
</div>
<dl><div><dt>prediction, film A</dt><dd class="pa">4.00</dd></div><div><dt>prediction, film B</dt><dd class="pb">2.00</dd></div><div class="hot"><dt>cosine of A and B</dt><dd class="cos">0.00</dd></div></dl>
<label><span>comedy <b class="by">× 1.0</b></span><input type="range" min="-100" max="100" step="1" value="0" aria-label="Stretch of the comedy column"></label>
<figcaption>Films are multiplied by the stretch in the first number and divided by it in the second, the viewer the other way round. The predictions are computed anew at every step.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 32;
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size;
    var bx = tx - ux * 9, by = ty - uy * 9;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * 4.5) + " " + (by + ux * 4.5) + "L" + (bx + uy * 4.5) + " " + (by - ux * 4.5) + "Z";
  }
  function name(node, x, y, dx, dy) { node.setAttribute("x", x * unit + dx); node.setAttribute("y", -y * unit + dy); }
  function number(value) { return value.toFixed(2).replace("-0.00", "0.00").replace("-", "−"); }
  function draw() {
    var s = Math.pow(3, slider.value / 100);
    var a = [s, 1 / s], b = [s, -1 / s], u = [3 / s, s];
    pick(".a").setAttribute("d", arrow(a[0], a[1]));
    pick(".b").setAttribute("d", arrow(b[0], b[1]));
    pick(".u").setAttribute("d", arrow(u[0], u[1]));
    name(pick(".a-name"), a[0], a[1], 5, -5); name(pick(".b-name"), b[0], b[1], 5, 13); name(pick(".u-name"), u[0], u[1], u[0] > 7 ? -44 : 8, u[1] > 2.2 ? 12 : -8);
    var half = Math.atan2(a[1], a[0]), r = 20;
    pick(".arc").setAttribute("d", "M" + r * Math.cos(half) + " " + -r * Math.sin(half) + "A" + r + " " + r + " 0 0 1 " + r * Math.cos(half) + " " + r * Math.sin(half));
    var lengths = Math.sqrt((a[0] * a[0] + a[1] * a[1]) * (b[0] * b[0] + b[1] * b[1]));
    pick(".pa").textContent = number(u[0] * a[0] + u[1] * a[1]);
    pick(".pb").textContent = number(u[0] * b[0] + u[1] * b[1]);
    pick(".cos").textContent = number((a[0] * b[0] + a[1] * b[1]) / lengths);
    pick(".by").textContent = s >= 1 ? "× " + s.toFixed(1) : "÷ " + (1 / s).toFixed(1);
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/stretch-light.png" width="760" alt="The same two films and the same viewer in three versions of one model. In the middle the films are arrows at a right angle, cosine 0. On the left the space is squeezed sideways and the films point in almost opposite directions, cosine −0.98. On the right it is stretched sideways and they almost coincide, cosine 0.98. Under every version the predictions are the same, 4 for film A and 2 for film B" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/stretch-dark.png" width="760" alt="The same two films and the same viewer in three versions of one model. In the middle the films are arrows at a right angle, cosine 0. On the left the space is squeezed sideways and the films point in almost opposite directions, cosine −0.98. On the right it is stretched sideways and they almost coincide, cosine 0.98. Under every version the predictions are the same, 4 for film A and 2 for film B" loading="lazy"></noscript>

Nothing has changed for the viewer, and two films with nothing in common have become twins, or opposites, whichever
you like. Harald Steck, Chaitanya Ekanadham and Nathan Kallus of Netflix put the question into the title of a paper:
[Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440)

In section 5 we do the same to a working language model. In the table it uses to choose the next word, the nearest
neighbour of <code markdown="0">&nbsp;Monday</code> becomes <code markdown="0">&nbsp;guilt</code>, as many of us have long suspected, and every answer of the model stays the
same to the last bit.

Before that we take the number apart and measure five models against their own random pairs. After that we throw
away fifteen columns out of sixteen and see which angles survive. And in the last two sections the length of the
vectors, which the cosine throws away, comes back and spoils the training of a large model.

**What you need**: some Python and school algebra. The notebook runs on a CPU in a few minutes. It downloads about 2.6 GB of open models from the Hugging Face Hub, and 164 MB of that is the slice of Qwen3-8B.

## Setup

One small helper package, `tfs`, draws the course's plots and token chips and knows where the notebook runs
(Kaggle, Colab or your own machine). Everything the lesson teaches is written out in the notebook itself.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import json
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import HfFileSystem, hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. What a dot product measures

A *vector* is a list of numbers in a fixed order. A language model has one for every [token](https://modelsofmind.com/glossary/token/), a word or a piece of a word.

In Qwen3-8B the token <code markdown="0">&nbsp;Monday</code> is a list of 4,096 numbers, one row of a large table. Training filled the table in, and nobody ever wrote down what any of its columns means.

A list of two numbers can be drawn as an arrow on paper. A list of 4,096 can't, but the arithmetic is the same, and
in a moment we'll see that the geometry is too.

The *dot product* takes two vectors of the same size and returns one number. Multiply them position by position and
add everything up, as we did with the viewer and the films:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i\, b_i$$

Here $$d$$ is the number of dimensions and $$a_i$$ is the number in position $$i$$ of $$\mathbf{a}$$. Where the two vectors
have the same sign, the sum goes up. Where the signs differ, it goes down, and a zero on either side adds nothing.

The same number can be seen. Take $$\mathbf{a} = (3, 4)$$ and $$\mathbf{b} = (5, 0)$$ and shine a light straight down on
$$\mathbf{b}$$. The arrow $$\mathbf{a}$$ casts a shadow of length 3 on it, called the *projection* of $$\mathbf{a}$$ on
$$\mathbf{b}$$. The shadow times the length of $$\mathbf{b}$$ is $$3 \cdot 5 = 15$$, and the arithmetic gives $$3 \cdot 5 +
4 \cdot 0 = 15$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/projection-light.png" width="760" alt="The dot product as a shadow, in three panels. The arrow b is (5, 0) in all three, and the arrow a has length 5. When a is (3, 4), its shadow on b is 3 long and the dot product is 15. When a is (0, 5), it stands at a right angle to b, has no shadow, and the dot product is 0. When a is (−3, 4), the shadow falls behind the origin and the dot product is −15" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/projection-dark.png" width="760" alt="The dot product as a shadow, in three panels. The arrow b is (5, 0) in all three, and the arrow a has length 5. When a is (3, 4), its shadow on b is 3 long and the dot product is 15. When a is (0, 5), it stands at a right angle to b, has no shadow, and the dot product is 0. When a is (−3, 4), the shadow falls behind the origin and the dot product is −15" loading="lazy">

The length of a vector comes from Pythagoras: square the numbers, add them up, take the root. For $$(3, 4)$$ it is
$$\sqrt{9 + 16} = 5$$. The sum of squares is the dot product of the vector with itself, so $$\lVert \mathbf{a} \rVert =
\sqrt{\mathbf{a} \cdot \mathbf{a}}$$, where the double bars stand for length.

Now the shadow in symbols, with $$\theta$$ for the angle between the two vectors:

$$\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta$$

The factor $$\lVert \mathbf{a} \rVert \cos\theta$$ is the shadow: in a right triangle the side next to the angle is
the long side times the cosine. It is negative when the angle is wider than 90° and the shadow falls on the far side
of the origin.

What business does a sum of products have with shadows? To find out, measure the distance between the tips of the
two arrows twice. Pythagoras, applied to the coordinates, says

$$\begin{aligned} \lVert \mathbf{a} - \mathbf{b} \rVert^2 &= \sum_i (a_i - b_i)^2 \\ &= \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2 \sum_i a_i\, b_i. \end{aligned}$$

The law of cosines from school, applied to the triangle, says

$$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\, \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta.$$

It is the same distance, so the last terms are equal, and that is the formula.

The argument never asked how many dimensions there are. Any two arrows lie in one flat plane, even in a space of
4,096 dimensions, and in that plane they make an ordinary triangle. The angle between <code markdown="0">&nbsp;Monday</code> and <code markdown="0">&nbsp;Tuesday</code> is as
real as the one on the napkin.

```python
def dot(a, b):
    return (a * b).sum()


def length(a):
    return dot(a, a) ** 0.5


def cosine(a, b):
    return dot(a, b) / (length(a) * length(b))


b = torch.tensor([5.0, 0.0])
for a in [torch.tensor([3.0, 4.0]), torch.tensor([0.0, 5.0]), torch.tensor([-3.0, 4.0])]:
    print(f"a = {a.tolist()}  a·b = {dot(a, b):5.1f}  length {length(a):.0f}  "
          f"cosine {cosine(a, b):5.2f}")
```

<pre class="tfs-printed" markdown="0"><code>a = [3.0, 4.0]  a·b =  15.0  length 5  cosine  0.60
a = [0.0, 5.0]  a·b =   0.0  length 5  cosine  0.00
a = [-3.0, 4.0]  a·b = -15.0  length 5  cosine -0.60</code></pre>

## 2. Cosine similarity drops the lengths

So a dot product has two things packed into it, the lengths of the vectors and the angle between them. Divide by
both lengths, and only the angle is left:

$$\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}$$

This is cosine similarity. It is 1 for two arrows in the same direction, 0 for a right angle and −1 for opposite directions.

The length of a vector is also called its *norm*, and dividing a vector by its norm, so that its length becomes 1, is *normalizing* it. For normalized vectors the cosine and the dot product are the same number.

Now the real thing. Qwen3-8B is about 16 GB of weights, and we need only the beginning of one table. The file opens
with a header that says where each table lies, so we can ask the server for just these bytes and leave the rest
where it is.

```python
QWEN_8B = "Qwen/Qwen3-8B"
index = json.load(open(hf_hub_download(QWEN_8B, "model.safetensors.index.json")))
shard = f"{QWEN_8B}/{index['weight_map']['model.embed_tokens.weight']}"

hub = HfFileSystem()
header_size = int.from_bytes(hub.cat_file(shard, start=0, end=8), "little")
header = json.loads(hub.cat_file(shard, start=8, end=8 + header_size))
table_info = header["model.embed_tokens.weight"]
print(table_info["dtype"], table_info["shape"])

ROWS, DIM = 20_000, table_info["shape"][1]
start = 8 + header_size + table_info["data_offsets"][0]
raw = hub.cat_file(shard, start=start, end=start + ROWS * DIM * 2)  # 2 bytes a number
big = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(ROWS, DIM).float()
print(f"{len(raw) / 1e6:.0f} MB, {tuple(big.shape)}")
```

<pre class="tfs-printed" markdown="0"><code>BF16 [151936, 4096]
164 MB, (20000, 4096)</code></pre>

Each row is an [embedding](https://modelsofmind.com/glossary/embedding/), the vector the model reads in place of the
token. We took the first 20,000 of them, which are the more common ones. Here are the closest neighbours of three of
them by cosine.

```python
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")  # all Qwen3 models share it


def token_id(word):
    ids = tok.encode(word)
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens"
    return ids[0]


def visible(token):
    return token.replace(" ", "␣").replace("\n", "⏎")


def normalize(M):
    return M / M.norm(dim=1, keepdim=True)


def neighbours(M, word, k=5):
    unit = normalize(M)
    cosines = unit @ unit[token_id(word)]  # one dot product per row
    values, ids = cosines.topk(k + 1)
    names = [visible(tok.decode([i])) for i in ids[1:].tolist()]
    return [f"{name} {value:.2f}" for name, value in zip(names, values[1:])]


words = [" Monday", " brain", " dream"]
table(pd.DataFrame({visible(w): neighbours(big, w) for w in words}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣brain</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">␣dream</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣heart 0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Dream 0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣mind 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣dreams 0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣breast 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">REAM 0.14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣bird 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣fantasy 0.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣jaw 0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ream 0.13</td></tr></tbody></table></div>

The mark ␣ stands for the space in front of a word, which is part of the token.

The words in the lists are sensible, and the numbers next to them look miserable. The day closest to <code markdown="0">&nbsp;Monday</code> gets
0.30 on a scale that goes up to 1. The next section shows how much that is.

First, a look at what the division threw away. The rows of this table have different lengths, and the shortest ones
have something in common.

```python
lengths = big.norm(dim=1)
place = lengths.argsort().argsort() + 1  # 1 is the shortest row
pairs = [(" lawy", " lawyer"), (" guarante", " guarantee"), (" weap", " weapon"),
         (" oppon", " opponent"), (" strugg", " struggle")]
rows = []
for piece, word in pairs:
    i, j = token_id(piece), token_id(word)
    rows.append([visible(piece), lengths[i].item(), place[i].item(),
                 visible(word), lengths[j].item()])
shortest = [tok.decode([i]) for i in lengths.argsort()[:100].tolist()]
broken = [t for t in shortest if "\ufffd" in t]  # the sign for bytes that make no character
print(f"median length {lengths.median():.2f}")
print(f"of the 100 shortest rows {len(broken)} are pieces of characters, "
      "lower-case ones among the rest:")
leftovers = ", ".join(t for t in shortest if t.isalpha() and t.islower())
print(textwrap.fill(leftovers, 76, initial_indent="  ", subsequent_indent="  "))
table(pd.DataFrame(rows, columns=["piece", "length", "place from the shortest",
                                  "whole word", "its length"]))
```

<pre class="tfs-printed" markdown="0"><code>median length 1.66
of the 100 shortest rows 38 are pieces of characters, lower-case ones among the rest:
  itempty, utowired, umbn, ecycle, unately, edback, redients, antity,
  ereotype, rray, contri, lluminate, theless, stroy, lyphicon, ntax,
  perature, izontal</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">place from the shortest</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">whole word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">its length</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣lawyer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarante</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guarantee</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣weapon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣oppon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣opponent</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣strugg</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣struggle</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.65</td></tr></tbody></table></div>

The hundred shortest rows are leftovers, like shavings on the floor of a workshop. There are back halves of words
such as `unately` and `redients` and front halves such as <code markdown="0">&nbsp;lawy</code>. Another 38 hold only some of the bytes of a
character, for example a part of a Chinese one.

They come from the way a *tokenizer* makes its tokens. It glues frequent neighbours together, first letters, then
pieces, then whole words. Qwen's made <code markdown="0">&nbsp;lawy</code> on the way to <code markdown="0">&nbsp;lawyer</code>, and once the word had a token of its own, the
piece almost stopped appearing in texts.

The usual explanation of the short rows goes like this. A row the model hardly ever reads gets hardly any corrections. Meanwhile most training pulls all the numbers a little towards zero at every step, which is called *weight decay*.

Where it is applied to the table, the neglected row shrinks. Where it isn't, the row stays near its small starting value.

Sander Land and Max Bartolo of Cohere used short rows to hunt for *glitch tokens*, the ones that make a model
misbehave because it barely met them in training<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Land, S., &amp; Bartolo, M. (2024). Fishing for Magikarp: automatically detecting under-trained tokens in large language models. arXiv:2405.05417.">1</a>]</sup>.

So the length remembers something about the life of a token, and the cosine has thrown it out. If you want to know what the token means, that is a fair price.

If you want to know how often the model has seen it, look at the length. We'll need it again in section 7.

## 3. Random vectors in high dimensions are almost perpendicular

To find out how much 0.30 is, we need to know what chance gives. Take two arrows that point in random directions. In a flat drawing every angle between them is equally likely.

In three dimensions angles near 90° are more common. If the first arrow points to the north pole of a globe, a right angle means the equator, and there is more room along the equator than around the poles. With every added dimension the equator gets more of the space.

How much more follows from one argument about symmetry. Turning the whole space doesn't change the angle between two
arrows, so turn it until the first arrow points along the first axis. The cosine is then simply $$u_1$$, the first
coordinate of the second arrow $$\mathbf{u}$$, whose length we set to 1:

$$u_1^2 + u_2^2 + \dots + u_d^2 = 1.$$

A random direction has no favourite axis, so all $$d$$ squares have the same average, and since they add up to 1, that
average is $$1/d$$. The cosine itself averages to zero, because a direction and its opposite are equally likely. Its
typical size, the *standard deviation*, is the square root of its average square:

$$\text{typical size of } \cos\theta = \frac{1}{\sqrt{d}}$$

For three dimensions that is 0.58. For 4,096, which is 64 squared, it is $$1/64 \approx 0.016$$, or about one degree
away from perpendicular. Every ray below is a random vector drawn at its true angle to the horizontal arrow.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/fans-light.png" width="760" alt="Four half-circles, for 3, 30, 300 and 4,096 dimensions. In each, 300 random vectors are drawn as rays at their true angle to a horizontal reference arrow. In 3 dimensions the rays fill the half-circle. In 30 they form a wide fan around the vertical, in 300 a narrow one, and in 4,096 a thin vertical brush, typically one degree from the vertical. In the last panel one rose ray, Tuesday measured against Monday in Qwen3-8B, stands at 73 degrees, far outside the brush" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/fans-dark.png" width="760" alt="Four half-circles, for 3, 30, 300 and 4,096 dimensions. In each, 300 random vectors are drawn as rays at their true angle to a horizontal reference arrow. In 3 dimensions the rays fill the half-circle. In 30 they form a wide fan around the vertical, in 300 a narrow one, and in 4,096 a thin vertical brush, typically one degree from the vertical. In the last panel one rose ray, Tuesday measured against Monday in Qwen3-8B, stands at 73 degrees, far outside the brush" loading="lazy">

The rose ray in the last picture is <code markdown="0">&nbsp;Tuesday</code>, measured against <code markdown="0">&nbsp;Monday</code> in Qwen3-8B. A cosine of 0.30 is an angle
of 73°, and in a flat drawing you would call it nearly a right angle. In 4,096 dimensions it stands about nineteen
typical sizes away from what chance gives.

```python
rows = []
for d in [2, 3, 30, 300, 4096]:
    a, b = torch.randn(20_000, d), torch.randn(20_000, d)
    c = (normalize(a) * normalize(b)).sum(1)
    near = (c.abs() < math.cos(math.radians(80))).float().mean()
    rows.append([d, c.std().item(), 1 / math.sqrt(d), f"{100 * near:.0f}%"])
monday_tuesday = cosine(big[token_id(" Monday")], big[token_id(" Tuesday")]).item()
print(f"Monday–Tuesday: cosine {monday_tuesday:.3f}, "
      f"angle {math.degrees(math.acos(monday_tuesday)):.0f}°, "
      f"{monday_tuesday * math.sqrt(DIM):.0f} times the typical size")
table(pd.DataFrame(rows, columns=["dimensions", "typical size, measured", "1/√d",
                                  "pairs within 10° of a right angle"]), digits=4)
```

<pre class="tfs-printed" markdown="0"><code>Monday–Tuesday: cosine 0.297, angle 73°, 19 times the typical size</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">dimensions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical size, measured</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√d</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pairs within 10° of a right angle</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7080</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5790</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5774</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1818</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1826</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">65%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0576</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0577</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0156</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

The case of three dimensions was settled in the third century BC. In *On the Sphere and Cylinder* Archimedes showed that slices of a sphere of equal thickness get [equal shares of its surface](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder), however different they look.

The height of a point on the sphere is its cosine with the vertical arrow, so in three dimensions every cosine from −1 to 1 is equally likely.

(Equal steps of the cosine are unequal steps of the angle: from 0 to 0.1 it is about 6°, from 0.9 to 1 about 26°. That is why the angles still crowd near 90°.)

In more dimensions the same slices stop being equal.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/slices-light.png" width="760" alt="A sphere cut into ten slices of equal thickness, with the share of random directions that fall into each. In 3 dimensions every slice gets 10 percent, as Archimedes found. In 30 dimensions the two slices next to the equator get 36 percent each and the outer ones almost nothing. In 4,096 dimensions the two middle slices get everything, 50 percent each" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/slices-dark.png" width="760" alt="A sphere cut into ten slices of equal thickness, with the share of random directions that fall into each. In 3 dimensions every slice gets 10 percent, as Archimedes found. In 30 dimensions the two slices next to the equator get 36 percent each and the outer ones almost nothing. In 4,096 dimensions the two middle slices get everything, 50 percent each" loading="lazy">

There is a useful side to this. A space of $$d$$ dimensions has room for only $$d$$ directions that are *exactly*
perpendicular to each other. If you settle for cosines within ±0.2, which means angles between 78° and 102°, there
is room for far more.

The share of directions whose cosine with a given one is above $$\varepsilon$$ is at most $$e^{-d\varepsilon^2/2}$$
<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Ball, K. (1997). An elementary introduction to modern convex geometry. In S. Levy (Ed.), Flavors of Geometry, MSRI Publications 31, 1–58. Cambridge University Press.">2</a>]</sup>. Among $$N$$ random vectors there are about
$$N^2/2$$ pairs, and each can fail on two sides, so we expect fewer than one bad pair as long as

$$N^2 \, e^{-d\varepsilon^2/2} < 1, \qquad \text{that is,} \qquad N < e^{d\varepsilon^2/4}.$$

For cosines within ±0.2 and $$d = 1{,}024$$ the bound is about 28,000 vectors, 27 times more than there are
dimensions. For $$d = 4{,}096$$ it is about $$6 \cdot 10^{17}$$. The first claim is small enough to test, so we draw
20,000 random vectors and check all 200 million pairs.

```python
def largest_cosine(M, block=4_000):
    unit, largest = normalize(M), 0.0
    for i in range(0, len(unit), block):
        cosines = unit[i : i + block] @ unit[i:].T
        cosines.fill_diagonal_(0)  # a vector against itself
        largest = max(largest, cosines.abs().max().item())
    return largest


N = 2_000 if SMOKE else 20_000
worst = largest_cosine(torch.randn(N, 1024))
print(f"{N:,} random vectors in 1,024 dimensions, {N * (N - 1) // 2:,} pairs")
print(f"largest cosine {worst:.3f}, an angle of {math.degrees(math.acos(worst)):.1f}°")
for d in [1024, 4096]:
    room = math.exp(d * 0.2**2 / 4)
    print(f"d = {d}: room for {room:.1e} vectors with cosines within ±0.2")
```

<pre class="tfs-printed" markdown="0"><code>20,000 random vectors in 1,024 dimensions, 199,990,000 pairs
largest cosine 0.180, an angle of 79.6°
d = 1024: room for 2.8e+04 vectors with cosines within ±0.2
d = 4096: room for 6.1e+17 vectors with cosines within ±0.2</code></pre>

Of 200 million pairs the closest one is still 80° apart. Neural networks appear to use this room.

A model can keep many more concepts than it has dimensions, each as its own direction, and pay with a little interference between them. It is called *superposition*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy models of superposition. Transformer Circuits Thread.">3</a>]</sup>, and lesson 20 takes it apart.

## 4. What is a good cosine similarity

People type this question into search engines, and an honest answer begins with another question, in which model.
Here are the same pairs of words in the two models from the beginning. Qwen3-0.6B is small enough to load whole, and
its table has 1,024 columns.

```python
QWEN_SMALL = "Qwen/Qwen3-0.6B"
small_lm = AutoModelForCausalLM.from_pretrained(QWEN_SMALL, dtype=torch.float32).eval()
small = small_lm.model.embed_tokens.weight.detach()[:ROWS].clone()

pairs = [(" Monday", " Tuesday"), (" three", " four"), (" mother", " father"),
         (" brain", " mind"), (" Paris", " Berlin"), (" Monday", " brain")]
models = {"Qwen3-0.6B": small, "Qwen3-8B": big}
some = torch.randperm(ROWS)[:5_000]
upper = torch.triu_indices(len(some), len(some), offset=1)
chance, columns = {}, {"pair": [f"{a} –{b}" for a, b in pairs]}
for name, M in models.items():
    unit = normalize(M)
    chance[name] = (unit[some] @ unit[some].T)[upper[0], upper[1]]
    values = [(unit[token_id(a)] @ unit[token_id(b)]).item() for a, b in pairs]
    higher = [(chance[name] > v).float().mean().item() for v in values]
    columns[name] = values
    columns[f"{name}, random pairs above"] = [f"{100 * h:.3f}%" for h in higher]
table(pd.DataFrame(columns))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-0.6B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-0.6B, random pairs above</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Qwen3-8B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Qwen3-8B, random pairs above</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.004%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> three – four</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.007%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> mother – father</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.011%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.006%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> brain – mind</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.036%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.090%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Paris – Berlin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.045%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.055%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> Monday – brain</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49.984%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">16.937%</td></tr></tbody></table></div>

There they are, 0.78 and 0.30 for the same two days.

The columns with percentages show how much each of them is. We took 12 million pairs of random tokens in each model and counted how many have a higher cosine.

In both models only a few pairs in a hundred thousand beat <code markdown="0">&nbsp;Monday</code> and <code markdown="0">&nbsp;Tuesday</code>. Among the random pairs of its own model, 0.30 is as rare as 0.78.

What do the two numbers look like from the inside? Scale both vectors to length 1, and their cosine is a sum over the columns.

A column adds to it when the two words have the same sign there and takes away when the signs differ. So let's count the signs.

```python
rows = []
for name, M in models.items():
    unit = normalize(M)
    steps = unit * unit[token_id(" Monday")]  # what every column adds, for every token
    tuesday = steps[token_id(" Tuesday")]
    angle = math.degrees(math.acos(tuesday.sum()))
    crowd = steps.sum(1)
    crowd = crowd[crowd < 0.999]  # everybody except Monday itself
    rows.append([name, f"{angle:.0f}°", f"{angle / 180:.0%}",
                 f"{(tuesday < 0).float().mean():.0%}", f"{(steps < 0).float().mean():.0%}",
                 tuesday.abs().max().item(),
                 f"{((tuesday.sum() - crowd.mean()) / crowd.std()).item():.1f}"])
table(pd.DataFrame(rows, columns=["model", "angle", "angle ÷ 180°", "signs differ, Tuesday",
                                  "signs differ, any token", "largest step",
                                  "height over the crowd, in its spreads"]), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">angle ÷ 180°</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">signs differ, any token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">largest step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">height over the crowd, in its spreads</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-0.6B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">21%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">48%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">73°</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">40%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">41%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">49%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.003</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.7</td></tr></tbody></table></div>

In the large model <code markdown="0">&nbsp;Monday</code> and <code markdown="0">&nbsp;Tuesday</code> have different signs in 41% of the columns and the same sign in 59%.

For <code markdown="0">&nbsp;Monday</code> and any other token it is about half and half. So the two days have a modest majority, but it holds over 4,096 columns, and no single column adds more than 0.003.

In the small model they disagree in only 21% of the columns, and the sum climbs to 0.78.

Find the column *signs differ, Tuesday* in the table and compare it with the one before it. The share of columns
where the signs differ is almost exactly the angle divided by 180°.

To see why, look at the flat plane that holds the two arrows. Every column draws a line through its origin, with plus on one side of the line and minus on the other.

The two arrows get different signs when the line runs between them. If the line has a random direction, the chance of that is the angle divided by 180°. The columns of a trained model aren't random, and they come close.

The last column of the table compares <code markdown="0">&nbsp;Tuesday</code> with the crowd, which is all the other tokens measured against <code markdown="0">&nbsp;Monday</code>. It takes the distance from the middle of the crowd and divides it by the typical spread of the crowd.

The result is about 14 in the large model and 15.5 in the small one. This is the comparison we were missing at the beginning, and here it is column by column:

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/01/walks-film-en-light.mp4" poster="/assets/posts/math/01/walks-film-en-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="The cosine of Monday and Tuesday grows column by column. In the table of Qwen3-8B the first 20 columns leave the sum near zero, all 4,096 bring it to 0.30, while the sums of random words stay near zero. In the smaller Qwen3-0.6B the same words reach 0.78, and the random words are scattered more widely too. When the left picture is stretched until both crowds are equally tall, 0.30 stands almost as high as 0.78"></video>
<video class="tfs-dark" src="/assets/posts/math/01/walks-film-en-dark.mp4" poster="/assets/posts/math/01/walks-film-en-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="The same film in the colours of the dark theme"></video>
<div class="tfs-modes" hidden><button type="button" data-film="toggle" data-pause="Pause">Play</button><button type="button" data-film="restart">Start over</button></div>
<script>
(function () {
  var root = document.currentScript.parentNode, films = root.querySelectorAll("video");
  var toggle = root.querySelector("[data-film='toggle']"), words = { play: toggle.textContent, pause: toggle.dataset.pause };
  var waits = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function shown() { return getComputedStyle(films[0]).display === "none" ? films[1] : films[0]; }
  function play(film) { film.muted = true; film.play()["catch"](function () {}); }
  function name() { toggle.textContent = shown().paused ? words.play : words.pause; }
  var screen = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) entry.target.pause();
      else if (!waits) play(entry.target);
      name();
    });
  }, { threshold: 0.4 });
  films.forEach(function (film) {
    film.controls = false;
    film.addEventListener("play", name);
    film.addEventListener("pause", name);
    screen.observe(film);
  });
  toggle.addEventListener("click", function () {
    waits = !shown().paused;
    if (waits) shown().pause(); else play(shown());
  });
  root.querySelector("[data-film='restart']").addEventListener("click", function () {
    waits = false; shown().currentTime = 0; play(shown());
  });
  root.querySelector(".tfs-modes").hidden = false;
})();
</script>
</figure>
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/01/walks-light.png" width="760" alt="The cosine of Monday and Tuesday added up column by column, in two panels. In Qwen3-8B the sum climbs almost in a straight line over 4,096 columns and ends at 0.30. In Qwen3-0.6B it climbs over 1,024 columns to 0.78. Under it the sums of Monday with a hundred random words stay in a narrow bundle near zero. The left panel is stretched so that both bundles are equally tall, and then 0.30 stands almost as high as 0.78" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/01/walks-dark.png" width="760" alt="The cosine of Monday and Tuesday added up column by column, in two panels. In Qwen3-8B the sum climbs almost in a straight line over 4,096 columns and ends at 0.30. In Qwen3-0.6B it climbs over 1,024 columns to 0.78. Under it the sums of Monday with a hundred random words stay in a narrow bundle near zero. The left panel is stretched so that both bundles are equally tall, and then 0.30 stands almost as high as 0.78" loading="lazy"></noscript>

These numbers don't tell why training left the large model with smaller cosines. They do tell how to read them.

A hundred random words make a small crowd. Here are all 12 million random pairs.

```python
fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
for ax, (name, M) in zip(axes, models.items()):
    d = M.shape[1]
    grid = np.linspace(-0.2, 0.9, 1200)
    bell = np.exp(-(grid**2) * d / 2) * math.sqrt(d / (2 * math.pi))
    ax.hist(chance[name].numpy(), bins=300, range=(-0.2, 0.9), density=True,
            color=COLORS["data"], alpha=0.55, label="random tokens")
    ax.plot(grid, bell, color=COLORS["muted"], lw=1.4, label="random directions")
    top = ax.get_ylim()[1]
    for (a, b), height in zip([pairs[0], pairs[3]], [0.32, 0.55]):
        value = cosine(M[token_id(a)], M[token_id(b)]).item()
        ax.plot([value, value], [0, top * height], color=COLORS["dec"], lw=1.6)
        ax.text(value + 0.008, top * height * 0.86, f"{a} –{b}", color=COLORS["dec_ink"])
    ax.set_title(f"{name}, {d:,} dimensions")
    ax.set_yticks([])
axes[0].legend(loc="upper right")
axes[1].set_xlabel("cosine")
fig.suptitle("Cosines of random pairs of tokens in two Qwen models", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/01/output-01.png" alt="Cosines of random pairs of tokens in two Qwen models" loading="lazy">

The thin line is what section 3 promised for random directions, and the coloured hill is made of real tokens. They
follow the promise loosely. Their cosines spread wider, and the whole hill sits a little to the right of zero. So
$$1/\sqrt{d}$$ is a good ruler for random directions, and the nineteen typical sizes of section 3 were counted with
it. For real words the crowd has to be measured, as we did in the table.

The shift to the right has an exact explanation. Take $$N$$ normalized vectors and average the cosines of all pairs,
counting each vector with itself. The double sum splits into a product of two identical sums:

$$\begin{aligned} &\frac{1}{N^2} \sum_{i} \sum_{j} \mathbf{u}_i \cdot \mathbf{u}_j \\ &= \Bigl(\frac{1}{N}\sum_i \mathbf{u}_i\Bigr) \cdot \Bigl(\frac{1}{N}\sum_j \mathbf{u}_j\Bigr) \\ &= \boldsymbol{\mu} \cdot \boldsymbol{\mu} = \lVert \boldsymbol{\mu} \rVert^2 \end{aligned}$$

Here $$\boldsymbol{\mu}$$ is the average vector, and the average cosine is its squared length. If the vectors point
every which way, they cancel, $$\boldsymbol{\mu}$$ is close to zero, and so is the average cosine. If they share a
direction, every pair gets a bonus for nothing.

In *sentence encoders*, the models behind most semantic search, the bonus can be huge. Such a model reads a
sentence, gives every token a vector that depends on its neighbours, and boils them down to one vector for the whole
sentence: MiniLM and E5 average them, BGE keeps the first.

We take these three and the [STS benchmark](https://arxiv.org/abs/1708.00055), whose test part has 1,379 pairs of
sentences with a similarity that people rated from 0 to 5.

```python
sts = load_dataset("sentence-transformers/stsb", split="test")
if SMOKE:
    sts = sts.select(range(100))
human = 5 * np.array(sts["score"])
print(sts["sentence1"][0], "|", sts["sentence2"][0], "| people say", human[0])

encoders = {  # name: (repository, how a sentence becomes one vector, required prefix)
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", ""),
    "BGE": ("BAAI/bge-small-en-v1.5", "first", ""),
    "E5": ("intfloat/e5-small-v2", "mean", "query: "),
}


@torch.no_grad()
def encode(sentences, repo, pooling, prefix):
    tokenizer = AutoTokenizer.from_pretrained(repo)
    encoder = AutoModel.from_pretrained(repo).eval()
    vectors = []
    for i in range(0, len(sentences), 64):
        texts = [prefix + s for s in sentences[i : i + 64]]
        batch = tokenizer(texts, padding=True, return_tensors="pt")
        states = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        if pooling == "mean":
            vectors.append((states * mask).sum(1) / mask.sum(1))
        else:
            vectors.append(states[:, 0])
    return normalize(torch.cat(vectors))


left, right = {}, {}
for name, how in encoders.items():
    left[name] = encode(list(sts["sentence1"]), *how)
    right[name] = encode(list(sts["sentence2"]), *how)
```

<pre class="tfs-printed" markdown="0"><code>A girl is styling her hair. | A girl is brushing her hair. | people say 2.5</code></pre>

For each model we look at two groups of pairs: sentences that people rated 4 or higher, which mean nearly the same,
and sentences put together at random.

```python
shuffled = torch.randperm(len(sts))


def strangers(A, B):
    return (A * B[shuffled]).sum(1).numpy()  # almost every sentence meets a stranger


fig, axes = plt.subplots(3, 1, figsize=(8.5, 5.2), sharex=True)
rows = []
for ax, name in zip(axes, encoders):
    same = (left[name] * right[name]).sum(1).numpy()
    unrelated = strangers(left[name], right[name])
    mu = torch.cat([left[name], right[name]]).mean(0)
    rows.append([name, unrelated.mean(), dot(mu, mu).item(),
                 f"{100 * (unrelated > 0.7).mean():.0f}%",
                 np.quantile(unrelated, 0.99), same[human >= 4].mean(),
                 spearmanr(same, human).statistic])
    bins = np.linspace(-0.25, 1, 80)
    ax.hist(unrelated, bins, density=True, color=COLORS["data"], alpha=0.6,
            label="random pairs of sentences")
    ax.hist(same[human >= 4], bins, density=True, color=COLORS["enc"], alpha=0.6,
            label="pairs people rated 4 or higher")
    ax.axvline(0.7, color=COLORS["dec"], lw=1.4)
    ax.set_title(name)
    ax.set_yticks([])
axes[2].legend(loc="upper left")
axes[2].set_xlabel("cosine (the rose line is a threshold of 0.7)")
fig.suptitle("Cosines of unrelated and similar sentences", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["model", "random pairs, average", "squared length of μ",
                                  "random pairs above 0.7",
                                  "99% of random pairs are below",
                                  "similar pairs, average",
                                  "rank correlation with people"]))
```

<img class="tfs-output" src="/assets/posts/math/01/output-02.png" alt="Cosines of unrelated and similar sentences" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">squared length of μ</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">random pairs above 0.7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">54%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

E5 is the teacher who gives an A for turning up. Two sentences that have nothing to do with each other get 0.71 on
average, and more than half of the random pairs pass the threshold of 0.7. In MiniLM almost no random pair passes
it, though about one similar pair in eight is lost as well.

All three models agree with people about equally well. The last column is the *rank correlation*, which compares
only the order of the pairs: 1 means the model orders them exactly as people do. So E5 judges as well as the others
and starts counting from a different place.

Now we can answer the question of this section. A good cosine similarity is the one your model gives to pairs you
call similar, and two measurements help to find it.

The first is the cosine that 99% of random pairs stay below. Up to there it may be chance. In a search over a
million documents 1% is ten thousand, so take a higher percentile there.

The second is the average for pairs you have judged to be similar yourself.

For MiniLM the two are 0.37 and 0.84, for E5 they are 0.84 and 0.96. The same 0.8 is a close match in the first
model and could be chance in the second. If you need a single threshold, look for it between your two numbers, on
pairs you have labelled yourself.

The column with the squared length of $$\boldsymbol{\mu}$$ is the bonus from the formula above. In E5 all sentences
lean in one direction, the squared length of the average vector is 0.71, and that is where two unrelated sentences
begin.

The authors of E5 [say so in the model card](https://huggingface.co/intfloat/e5-small-v2#faq): they trained it with
a very low temperature, and *"what matters is the relative order of the scores"*. The temperature decides how small
a difference between two cosines still counts in training (lesson 7). When a hundredth is enough, the model has no
reason to spread the cosines out.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/cone-light.png" width="760" alt="Why unrelated sentences can have a cosine of 0.7, in two panels. On the left, embeddings of sentences are arrows inside a narrow cone around their average vector mu, so any two of them make a small angle. On the right the average has been subtracted, the arrows start from the middle of the bundle and point in all directions, and unrelated ones are close to a right angle again" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/cone-dark.png" width="760" alt="Why unrelated sentences can have a cosine of 0.7, in two panels. On the left, embeddings of sentences are arrows inside a narrow cone around their average vector mu, so any two of them make a small angle. On the right the average has been subtracted, the arrows start from the middle of the bundle and point in all directions, and unrelated ones are close to a right angle again" loading="lazy">

If you want zero to mean "unrelated" again, subtract the average vector and normalize once more. Jiaqi Mu and Pramod
Viswanath proposed this for word vectors, along with removing a few more directions that all words share<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Mu, J., &amp; Viswanath, P. (2018). All-but-the-top: simple and effective postprocessing for word representations. ICLR 2018.">4</a>]</sup>.

```python
rows = []
for name in encoders:
    mu = torch.cat([left[name], right[name]]).mean(0)
    A, B = normalize(left[name] - mu), normalize(right[name] - mu)
    same, unrelated = (A * B).sum(1).numpy(), strangers(A, B)
    average = round(unrelated.mean(), 2) + 0.0  # + 0.0 turns −0.00 into 0.00
    rows.append([name, average, np.quantile(unrelated, 0.99),
                 same[human >= 4].mean(), spearmanr(same, human).statistic])
table(pd.DataFrame(rows, columns=["model, average subtracted", "random pairs, average",
                                  "99% of random pairs are below", "similar pairs, average",
                                  "rank correlation with people"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model, average subtracted</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">random pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">99% of random pairs are below</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">similar pairs, average</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rank correlation with people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BGE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">E5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr></tbody></table></div>

Now random pairs average zero in all three models, and similar pairs average between 0.83 and 0.87. The agreement with people has barely moved, so the models know as much as before, and only the zero has moved.

How far the random pairs spread still differs from model to model, and the first of the two numbers still has to be measured.

## 5. One model can have many sets of cosines

So far every model had its own cosines, and we only had to learn how to read them. The Netflix paper goes further.

In some models training fixes only the predictions, and the cosines depend on a scale of the columns that anybody can change without touching a single prediction. That is what we did with the films.

Take one viewer $$\mathbf{v}$$ and one film $$\mathbf{f}$$. Multiply every number of the film by a number $$D_i$$ of our
choice, any number except zero, and divide the same number of the viewer by it:

$$\sum_{i=1}^{d} \frac{v_i}{D_i} \cdot f_i D_i = \sum_{i=1}^{d} v_i f_i$$

Every $$D_i$$ cancels, so the prediction stays the same, and it does so for all viewers and all films at once.

The cosine between two films does change, because both films were multiplied and nothing cancels. After the stretch
the dot product of films $$\mathbf{b}$$ and $$\mathbf{c}$$ is

$$\sum_{i=1}^{d} D_i^2\, b_i\, c_i.$$

Every column gets a weight that we are free to choose. Large weights on the columns where the two films agree make
them twins, and large weights where they disagree make them opposites. On the napkin there were two columns and one
of each kind.

A language model has the same freedom in its last step. Qwen3 turns the text so far into a vector
$$\hat{\mathbf{x}}$$, multiplies its numbers by a learned list of *gains* $$\mathbf{g}$$, and takes the dot product with
one row $$\mathbf{w}_t$$ of the output table for every token $$t$$:

$$\text{score}_t = \sum_{i=1}^{d} \hat{x}_i \; g_i \, w_{ti}$$

The larger the score, the more likely the token is to come next. The gain and the table appear only as the product
$$g_i w_{ti}$$. Multiply a column of the table by 4, divide its gain by 4, and every score stays where it was.

Qwen3-0.6B uses one table for two jobs: it reads tokens from it and scores tokens with it. We leave the reading
alone and stretch a separate copy that only scores. (Qwen3-8B keeps two separate tables from the start.)

The aim is to bring <code markdown="0">&nbsp;Monday</code> closer to <code markdown="0">&nbsp;guilt</code> than to <code markdown="0">&nbsp;Tuesday</code>. In every column we compare two products, the numbers of <code markdown="0">&nbsp;Monday</code> and <code markdown="0">&nbsp;guilt</code>, and the numbers of <code markdown="0">&nbsp;Monday</code> and <code markdown="0">&nbsp;Tuesday</code>.

Where the first product is larger, the column speaks for <code markdown="0">&nbsp;guilt</code>, and we multiply it by 4. The other columns are divided by 4. We chose a power of two because a computer multiplies by it without rounding.

```python
W = small_lm.lm_head.weight.detach().clone()  # the output table, one row per token
gain = small_lm.model.norm.weight.detach().clone()
monday, tuesday, guilt = [W[token_id(w)] for w in [" Monday", " Tuesday", " guilt"]]
for_guilt = monday * guilt > monday * tuesday
stretch = torch.where(for_guilt, 4.0, 0.25)
print(f"{for_guilt.sum()} columns multiplied by 4, {(~for_guilt).sum()} divided by 4")


@torch.no_grad()
def answer(text):
    inputs = tok(text, return_tensors="pt")
    scores = small_lm(**inputs).logits[0]
    written = small_lm.generate(**inputs, max_new_tokens=12, do_sample=False,
                                pad_token_id=0)
    return scores, tok.decode(written[0])


texts = ["The meeting was moved from Monday to", "What I feel on Monday morning is"]
original = [answer(text) for text in texts]
small_lm.lm_head.weight = torch.nn.Parameter(W * stretch)
small_lm.model.norm.weight.data = gain / stretch
for text, (scores, written) in zip(texts, original):
    new_scores, new_written = answer(text)
    assert torch.equal(new_scores, scores) and new_written == written
    print(f"{scores.numel():,} scores, all equal to the last bit")
    print(textwrap.fill(written, 76, initial_indent="  ", subsequent_indent="  "))

table(pd.DataFrame({"neighbours of Monday": neighbours(W, " Monday", 6),
                    "after the stretch": neighbours(W * stretch, " Monday", 6)}))
```

<pre class="tfs-printed" markdown="0"><code>347 columns multiplied by 4, 677 divided by 4
1,063,552 scores, all equal to the last bit
  The meeting was moved from Monday to Wednesday, and the meeting was held
  in the afternoon. The
1,063,552 scores, all equal to the last bit
  What I feel on Monday morning is that I am going to be a good person. I
  feel</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">neighbours of Monday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after the stretch</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣guilt 0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Tuesday 0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday 0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Wednesday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Mondays 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Friday 0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Thursday 0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣monday 0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣Sunday 0.56</td></tr></tbody></table></div>

The model writes the same words with the same scores, down to the last bit. (The resolution to be a good person is
its own.) In its output table <code markdown="0">&nbsp;guilt</code> is now the nearest neighbour of <code markdown="0">&nbsp;Monday</code>, ahead of `Monday` without the
space, and <code markdown="0">&nbsp;Tuesday</code> has left the list.

Another stretch turns the two days against each other.

```python
apart = torch.where(monday * tuesday > 0, 0.25, 4.0)
rows = []
for name, D in [("as trained", 1.0), ("towards guilt", stretch), ("days apart", apart)]:
    rows.append([name, cosine(monday * D, tuesday * D).item(),
                 cosine(monday * D, guilt * D).item()])
table(pd.DataFrame(rows, columns=["output table", "Monday – Tuesday", "Monday – guilt"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – Tuesday</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Monday – guilt</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">as trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">towards guilt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">days apart</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr></tbody></table></div>

To be fair to Qwen, we picked these stretches knowing what we wanted, and nobody trains a model this way. What the
experiment does show is that the answers of the model can't tell you which of the three tables is the right one.

Something in training usually picks one. Weight decay applied to the two tables separately prefers a particular
balance between them, and for the simple model from the napkin Steck and his co-authors prove that the cosines are
then unique. Whether the unique ones measure similarity of meaning well, they leave as an open question<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Steck, H., Ekanadham, C., &amp; Kallus, N. (2024). Is cosine-similarity of embeddings really about similarity? Companion Proceedings of the ACM Web Conference 2024. doi:10.1145/3589335.3651526.">5</a>]</sup>.

When can you trust a cosine, then? Look at what the model was trained for. The sentence encoders of section 4 were trained on the cosine itself.

A stretch would change the very numbers that training was correcting, so their cosines are pinned down.

A recommender or a language model is trained on dot products, and its cosines are a by-product. Before you rely on
them, test them on pairs you have judged yourself.

This goes for the table of sections 2 and 4 too, the one Qwen reads from. It can't be stretched as freely as the
output table: its rows go through all the layers, and every layer starts by dividing a vector by its overall size,
which a stretch would change. But nobody trained its cosines either.

## 6. Random projection and the Johnson–Lindenstrauss lemma

The stretch changed the cosines and spared the answers. There is an operation with the opposite habit: it throws
most of a table away and nearly keeps the angles.

It helps when there are many vectors. A search index keeps one for every document, and a hundred million vectors of
4,096 numbers, two bytes each, take 819 GB of memory. With 256 numbers each they take 51 GB.

The recipe looks as if it should ruin everything. To get from 4,096 numbers to $$k$$, fill a matrix $$\mathbf{P}$$ with
random numbers, 4,096 rows by $$k$$ columns, and replace every vector $$\mathbf{x}$$ by its dot products with the $$k$$
columns:

$$\mathbf{x}' = \mathbf{x}\mathbf{P}, \qquad P_{ij} \sim \mathcal{N}(0, 1/k)$$

The notation on the right says that every entry is drawn from a normal distribution, the bell curve, with mean 0 and
*variance* $$1/k$$, which is the average square of such a number. The matrix knows nothing about your data, and
nothing is trained.

It works because every column of $$\mathbf{P}$$ takes a noisy measurement of every dot product, and many noisy
measurements add up to a good one.

Let $$\mathbf{p}$$ be one column. It turns $$\mathbf{x}$$ and $$\mathbf{y}$$ into the two numbers $$\mathbf{x} \cdot
\mathbf{p}$$ and $$\mathbf{y} \cdot \mathbf{p}$$. Multiply out $$(\mathbf{x} \cdot \mathbf{p})(\mathbf{y} \cdot
\mathbf{p})$$, and you get terms $$x_i y_j\, p_i p_j$$.

When $$i$$ and $$j$$ differ, the random numbers $$p_i$$ and $$p_j$$ are independent, and the term averages to zero. When
they are the same, $$p_i^2$$ averages to $$1/k$$. So one column gives $$\mathbf{x} \cdot \mathbf{y} / k$$ on average, and
$$k$$ columns together give $$\mathbf{x} \cdot \mathbf{y}$$.

Adding up $$k$$ independent measurements is averaging, and the error of an average shrinks as $$1/\sqrt{k}$$ (lesson 6
shows why). Lengths are dot products too, so they survive in the same way, and with them the cosines.

```python
sample = big[torch.randperm(ROWS)[:1_500]]
unit = normalize(sample)
upper = torch.triu_indices(len(sample), len(sample), offset=1)  # every pair once
before = (unit @ unit.T)[upper[0], upper[1]]
chosen, closest = torch.randperm(len(before))[:4_000], before.topk(300).indices


def nearest(M, k):  # for each token of the sample, its k nearest among all rows
    cosines = normalize(M)[asked] @ normalize(M).T
    cosines[torch.arange(len(asked)), asked] = -1  # a vector against itself
    return cosines.topk(k).indices


asked = torch.randperm(ROWS)[:1_000]
true_neighbour = nearest(big, 1)
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), sharex=True, sharey=True)
rows = []
for ax, k in zip(axes, [64, 256, 1024]):
    P = torch.randn(DIM, k) / math.sqrt(k)
    squeezed = normalize(sample @ P)
    after = (squeezed @ squeezed.T)[upper[0], upper[1]]
    kept = (nearest(big @ P, 5) == true_neighbour).any(dim=1).float().mean().item()
    rows.append([k, (after - before).std().item(), 1 / math.sqrt(k), f"{100 * kept:.0f}%"])
    ax.plot([-0.4, 0.8], [-0.4, 0.8], color=COLORS["line"], lw=1)
    ax.scatter(before[chosen], after[chosen], s=4, alpha=0.35, color=COLORS["data"], lw=0)
    ax.scatter(before[closest], after[closest], s=5, alpha=0.6, color=COLORS["dec"], lw=0)
    ax.set_title(f"{k} columns kept")
    ax.set_xlabel("cosine in 4,096 dimensions")
    ax.set_xticks([-0.4, 0, 0.4, 0.8])
axes[0].set_ylabel("cosine after the projection")
fig.suptitle("Cosines before and after a random projection", x=0.02, ha="left")
plt.tight_layout()
plt.show()
table(pd.DataFrame(rows, columns=["columns kept", "typical error of a cosine", "1/√k",
                                  "nearest neighbour still in the top 5"]), digits=3)
```

<img class="tfs-output" src="/assets/posts/math/01/output-03.png" alt="Cosines before and after a random projection" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">columns kept</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">typical error of a cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/√k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">nearest neighbour still in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.124</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.125</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.062</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">47%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">83%</td></tr></tbody></table></div>

Amber dots are 4,000 random pairs of tokens, rose dots are the 300 closest pairs. On the diagonal nothing would have
changed. Most pairs are nearly perpendicular, and for them the typical error is $$1/\sqrt{k}$$, as promised.

Whether that is good depends on the cosine you care about. With 256 columns the error is 0.06. A cosine of 0.30 stays clearly visible, while two neighbours at 0.13 and 0.12 can easily change places.

The last column shows it: with 1,024 columns the nearest neighbour of a token is still among the top five in about five cases out of six, with 256 in about half of them.

William Johnson and Joram Lindenstrauss proved in 1984 that some such map always works<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Johnson, W. B., &amp; Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. Contemporary Mathematics, 26, 189–206.">6</a>]</sup>. Take $$N$$ points and choose an error $$\varepsilon$$ between 0 and 1 that you can live with.

The points can be moved into $$k$$ dimensions so that every squared distance between them changes by at most a factor of $$1 \pm \varepsilon$$, and this many dimensions are enough<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Dasgupta, S., &amp; Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. Random Structures &amp; Algorithms, 22(1), 60–65.">7</a>]</sup>:

$$k \ge \frac{4 \ln N}{\varepsilon^2/2 - \varepsilon^3/3}$$

Look at what the formula contains. The number of points is inside a logarithm, so for 20 million points instead of 20 thousand you need only 1.7 times more columns, as the next lines show.

The number of columns you started with is absent. A table with a million columns would need no more than ours.

```python
eps = 0.2
for N in [20_000, 20_000_000]:
    k = 4 * math.log(N) / (eps**2 / 2 - eps**3 / 3)
    print(f"{N:>10,} points, squared distances within {eps:.0%}: k = {k:,.0f}")
```

<pre class="tfs-printed" markdown="0"><code>    20,000 points, squared distances within 20%: k = 2,285
20,000,000 points, squared distances within 20%: k = 3,880</code></pre>

That is far more than the 256 columns of our picture, because the theorem promises more. It speaks about squared
distances, and every one of the 200 million pairs has to stay within 20% at once. Our typical error of a cosine
leaves room for unlucky pairs.

## 7. The largest attention score in GPT-2

Time to bring back the length we threw out in section 2. The dot product does its heaviest work inside
[attention](https://modelsofmind.com/glossary/self-attention/), and in GPT-2 it works there with the lengths still
in it.

In attention every token produces two vectors, a *query* $$\mathbf{q}$$ that says what it is looking for and a *key*
$$\mathbf{k}$$ that says what it offers. How much one token looks at another is decided by a score:

$$s = \frac{\mathbf{q} \cdot \mathbf{k}}{\sqrt{d}} = \frac{\lVert \mathbf{q} \rVert \, \lVert \mathbf{k} \rVert \cos\theta}{\sqrt{d}}$$

The scores of one query then go through [softmax](https://modelsofmind.com/glossary/softmax/), which turns them into
shares that add up to 1. An advantage of 1 in the score makes the share $$e \approx 2.7$$ times larger, an advantage
of 10 makes it 22,000 times larger.

The $$\sqrt{d}$$ comes from section 3. Suppose the $$d$$ numbers in a query and a key are random, each about 1 in size.
Then both vectors have length about $$\sqrt{d}$$, their typical cosine is $$1/\sqrt{d}$$, and the typical dot product is
$$\sqrt{d} \cdot \sqrt{d} \cdot 1/\sqrt{d} = \sqrt{d}$$.

Dividing by $$\sqrt{d}$$ brings it back to about 1, whatever the number of dimensions. The authors of the Transformer
give the same reason in a footnote<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.">8</a>]</sup>.

Training doesn't leave queries and keys random, so the scores do grow. The second form of the formula shows how far
they can go. The cosine can't be larger than 1, and the lengths can be anything.

Let's find the largest score GPT-2 gives on a short text. We take the opening of *Flatland* (1884), narrated by a
square who has recently learned that there is a third dimension, and who would have a hard time with the other
4,093.

```python
FLATLAND = (
    "I call our world Flatland, not because we call it so, but to make its nature "
    "clearer to you, my happy readers, who are privileged to live in Space.\n\n"
    "Imagine a vast sheet of paper on which straight Lines, Triangles, Squares, "
    "Pentagons, Hexagons, and other figures, instead of remaining fixed in their "
    "places, move freely about, on or in the surface, but without the power of "
    "rising above or sinking below it, very much like shadows - only hard and "
    "with luminous edges - and you will then have a pretty correct notion of my "
    "country and countrymen."
)
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYERS, HEADS, WIDTH = gpt.config.n_layer, gpt.config.n_head, gpt.config.n_embd
d = WIDTH // HEADS  # numbers in one query or key

caught = {}
for number, block in enumerate(gpt.transformer.h):
    def keep(module, inputs, output, number=number):
        caught[number] = output[0].detach()  # queries, keys and values side by side
    block.attn.c_attn.register_forward_hook(keep)
inputs = gpt_tok(FLATLAND, return_tensors="pt")
with torch.no_grad():
    gpt(**inputs)
tokens = [gpt_tok.decode([i]) for i in inputs["input_ids"][0]]
T = len(tokens)
print(f"{T} tokens, {LAYERS} layers of {HEADS} heads, d = {d}")
```

<pre class="tfs-printed" markdown="0"><code>123 tokens, 12 layers of 12 heads, d = 64</code></pre>

Each layer has 12 *heads*, small attention mechanisms that work side by side. For every head we compute all scores
and keep the largest. A token may look only at itself and the tokens before it, so the scores that look ahead are
removed.

```python
Q, K, S = {}, {}, {}
for layer in range(LAYERS):
    q, k, _ = caught[layer].split(WIDTH, dim=1)
    Q[layer] = q.view(T, HEADS, d).transpose(0, 1)  # heads, tokens, d
    K[layer] = k.view(T, HEADS, d).transpose(0, 1)
    scores = Q[layer] @ K[layer].transpose(1, 2) / math.sqrt(d)
    ahead = torch.ones(T, T, dtype=torch.bool).triu(1)
    S[layer] = scores.masked_fill(ahead, -math.inf)

S_max = torch.stack([S[layer].amax(dim=(1, 2)) for layer in range(LAYERS)])  # layers, heads
rows = []
for flat in S_max.flatten().topk(4).indices.tolist():
    layer, head = divmod(flat, HEADS)
    i, j = divmod(S[layer][head].argmax().item(), T)
    q, k = Q[layer][head, i], K[layer][head, j]
    rows.append([f"{layer + 1}, {head + 1}", visible(tokens[i]), visible(tokens[j]),
                 S_max[layer, head].item(), cosine(q, k).item(),
                 length(q).item(), length(k).item()])
table(pd.DataFrame(rows, columns=["layer, head", "query from", "key from", "score",
                                  "cosine", "length of q", "length of k"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer, head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">query from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">key from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of q</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">length of k</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">men</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣country</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.98</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">angles</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1, 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣pretty</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12, 12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣instead</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">⏎</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.92</td></tr></tbody></table></div>

```python
top_layer, top_head = divmod(S_max.argmax().item(), HEADS)
weights = S[top_layer][top_head].softmax(dim=1)
i, j = divmod(S[top_layer][top_head].argmax().item(), T)
previous = (weights[1:].argmax(dim=1) == torch.arange(T - 1)).float().mean()
print(f"{tokens[i]!r} gives {weights[i, j]:.5f} of its attention to {tokens[j]!r}")
print(f"this head looks mostly at the previous token in {previous:.0%} of the cases")

fig, ax = plt.subplots(figsize=(8.5, 3.6))
for layer in range(LAYERS):
    ax.scatter([layer + 1] * HEADS, S_max[layer], s=26, color=COLORS["att"],
               alpha=0.55, lw=0)
ax.annotate("“men” looks at “ country”", (top_layer + 1, S_max.max()),
            xytext=(12, -4), textcoords="offset points", color=COLORS["dec_ink"])
ax.scatter([top_layer + 1], [S_max.max()], s=46, color=COLORS["dec"])
ax.set_xticks(range(1, LAYERS + 1))
ax.set_xlabel("layer")
ax.set_title("The largest attention score of every head on this text")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>&#x27;men&#x27; gives 0.99998 of its attention to &#x27; country&#x27;
this head looks mostly at the previous token in 98% of the cases</code></pre>

<img class="tfs-output" src="/assets/posts/math/01/output-04.png" alt="The largest attention score of every head on this text" loading="lazy">

The record belongs to head 12 of layer 5, where the end of "countrymen" looks back at its beginning. The cosine there is only 0.17, little more than chance, which in 64 dimensions is $$1/\sqrt{64} = 0.125$$.

By its angle this pair would never have made it into any list of close neighbours. But the key is 72 long, far longer than the others in the table, and that lifts the score above the rest.

Compare the best score of any other head. In layer 1 a token looks at itself with a cosine of 0.83, which is an
angle of only 34°, and gets less than half the score, because both vectors are short.

Nothing is broken in GPT-2. This head has one job, to look at the previous token ([Wang et al., 2022](https://arxiv.org/abs/2211.00593) found it among the parts of a circuit that handles names, as head 4.11, because they count from zero).

To give one token everything, its score has to be far above the others. In a separate run, on passages of 1,024 tokens, the longest GPT-2 can read, it went above 100.

The trouble starts when scores keep growing during training. Training nudges the weights and watches how the *loss*
responds, the number that says how wrong the model is. When one score is far ahead, softmax gives that token
everything, a small nudge changes nothing, and the head has nothing to learn from.

A larger nudge is dangerous. When a query changes a little, its score changes by the dot product of this change with
the key, so the longer the key, the bigger the jump. With long keys and queries one step of training can throw the
attention of a head from one token to another, and the loss jumps with it.

## 8. How QK-Clip in Kimi K2 shortens queries and keys

In July 2025 Moonshot AI published the [technical report of Kimi K2](https://arxiv.org/abs/2507.20534), a model with a trillion parameters trained on 15.5 trillion tokens without a single spike of the loss.

The *optimizer* behind it, the rule that turns the model's mistakes into changes of its weights, fits on pages 3 and 4: half a page of formulas and about ten symbols that the authors assume you have met.

If you haven't, you are in the right place, because those two pages are the target of this course. Here is their core, with the number of the lesson that explains each line.

In lesson 21 we'll read it from top to bottom. The amber lines you can read today.

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/k2-page-light.png" width="760" alt="The core of the Kimi K2 report&#x27;s training algorithm as six formulas, each marked with the lesson of this course that explains it. Momentum, lesson 11. The Newton–Schulz step of Muon, lesson 12. The weight update with weight decay, lesson 11. Highlighted in amber, for lesson 1: the largest attention score of a head, the factor gamma that brings it down to the cap, and the rescaling of the query and key weights by the square root of gamma" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/k2-page-dark.png" width="760" alt="The core of the Kimi K2 report&#x27;s training algorithm as six formulas, each marked with the lesson of this course that explains it. Momentum, lesson 11. The Newton–Schulz step of Muon, lesson 12. The weight update with weight decay, lesson 11. Highlighted in amber, for lesson 1: the largest attention score of a head, the factor gamma that brings it down to the cap, and the rescaling of the query and key weights by the square root of gamma" loading="lazy">

The amber lines deal with scores that keep growing. In a trial run of a smaller model, 53 billion parameters trained with the Muon optimizer, the largest attention score quickly passed 1,000.

At that level, the team reports, the loss usually spikes and the training sometimes falls apart. So they wrote down the quantity to watch, for every head $$h$$:

$$S^{h}_{\max} = \frac{1}{\sqrt{d}} \, \max_{\mathbf{X} \in B} \, \max_{i,j} \, \bigl[\mathbf{Q}^{h} \mathbf{K}^{h\top}\bigr]_{ij}$$

<img class="tfs-figure tfs-light" src="/assets/posts/math/01/attention-line-light.png" width="760" alt="The formula for the largest attention score, taken apart. A grid shows the scores of one head: rows are the queries of tokens i, columns the keys of tokens j, and every cell is the dot product of one query with one key. Cells to the right of the diagonal are empty, because a token can&#x27;t look ahead. The largest cell is highlighted. Labels explain each part of the formula: divide by the square root of d, take every text X of the batch B, take every pair of tokens, keep the largest" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/01/attention-line-dark.png" width="760" alt="The formula for the largest attention score, taken apart. A grid shows the scores of one head: rows are the queries of tokens i, columns the keys of tokens j, and every cell is the dot product of one query with one key. Cells to the right of the diagonal are empty, because a token can&#x27;t look ahead. The largest cell is highlighted. Labels explain each part of the formula: divide by the square root of d, take every text X of the batch B, take every pair of tokens, keep the largest" loading="lazy">

You have just computed it. $$\mathbf{Q}^h \mathbf{K}^{h\top}$$ is the table of dot products of every query with every key in head $$h$$, and $$[\;]_{ij}$$ picks the cell for tokens $$i$$ and $$j$$.

The inner maximum runs over the pairs of tokens in one text $$\mathbf{X}$$, the outer one over the texts of the batch $$B$$. Our `S_max` did this for a batch of one text.

The next two lines of the page say what to do with it. When the largest score is above a cap $$\tau$$, which the team
set to 100, compute the factor $$\gamma$$ that brings it down to the cap, and shorten the queries and the keys:

$$\begin{aligned} \gamma &= \frac{\tau}{S^{h}_{\max}} \\ \mathbf{W}_q &\leftarrow \sqrt{\gamma}\, \mathbf{W}_q, \quad \mathbf{W}_k \leftarrow \sqrt{\gamma}\, \mathbf{W}_k \end{aligned}$$

$$\mathbf{W}_q$$ and $$\mathbf{W}_k$$ are the tables of weights that produce queries and keys, and the arrow means
"replace by". Suppose the largest score is 400. Then $$\gamma = 1/4$$ and $$\sqrt{\gamma} = 1/2$$. Every query and every
key of the head becomes half as long, every score a quarter of what it was, and the largest is 100.

The authors named it QK-Clip. All the angles stay as they are, and only the lengths change.

```python
tau = 20.0  # this text never gets to 100, so we set the cap lower
q, k = Q[top_layer][top_head], K[top_layer][top_head]
gamma = tau / S_max[top_layer, top_head]
clipped = (gamma.sqrt() * q) @ (gamma.sqrt() * k).T / math.sqrt(d)
print(f"largest score {S_max[top_layer, top_head]:.1f}, gamma {gamma:.3f}, "
      f"after the clip {clipped[i, j]:.1f}")
print(f"cosine before {cosine(q[i], k[j]):.4f}, "
      f"after {cosine(gamma.sqrt() * q[i], gamma.sqrt() * k[j]):.4f}")
```

<pre class="tfs-printed" markdown="0"><code>largest score 41.9, gamma 0.477, after the clip 20.0
cosine before 0.1710, after 0.1710</code></pre>

This is the rule for ordinary attention. In Kimi K2 all heads share one part of every key, and nobody can shorten it for a single head.

So the part of the query that meets it takes the whole factor $$\gamma$$, and there the angles do shift a little. Lesson 21 comes back to it.

There are other ways to hold the lengths. Qwen3, which gave us Monday and Tuesday, divides every query and every key
by its overall size before it multiplies them, and then applies gains learned in training.

The other lines of the page work with whole tables of numbers: the weights $$\mathbf{W}$$, the running sum
$$\mathbf{M}$$ and the step $$\mathbf{O}$$. Lesson 2 is about multiplying such tables, which is thousands of today's dot
products done at once.

And what about the 0.7 in your code? Go and look at it this week. Take a thousand random pairs from your own data and see what cosines your model gives them.

Then take fifty pairs that you call similar yourself. If 0.7 lies between the two groups, leave it in peace, and now you know what it is doing there.

## References

1. {:#ref-1} Land, S., & Bartolo, M. (2024). [Fishing for Magikarp: automatically detecting under-trained tokens in large language models](https://arxiv.org/abs/2405.05417). arXiv:2405.05417. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Ball, K. (1997). [An elementary introduction to modern convex geometry](https://library.slmath.org/books/Book31/files/ball.pdf). In S. Levy (Ed.), *Flavors of Geometry*, MSRI Publications 31, 1–58. Cambridge University Press. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). *Transformer Circuits Thread*. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Mu, J., & Viswanath, P. (2018). [All-but-the-top: simple and effective postprocessing for word representations](https://arxiv.org/abs/1702.01417). *ICLR 2018*. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Steck, H., Ekanadham, C., & Kallus, N. (2024). [Is cosine-similarity of embeddings really about similarity?](https://arxiv.org/abs/2403.05440) *Companion Proceedings of the ACM Web Conference 2024*. [doi:10.1145/3589335.3651526](https://doi.org/10.1145/3589335.3651526). <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Johnson, W. B., & Lindenstrauss, J. (1984). [Extensions of Lipschitz mappings into a Hilbert space](https://doi.org/10.1090/conm/026/737400). *Contemporary Mathematics*, 26, 189–206. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Dasgupta, S., & Gupta, A. (2003). [An elementary proof of a theorem of Johnson and Lindenstrauss](https://doi.org/10.1002/rsa.10073). *Random Structures & Algorithms*, 22(1), 60–65. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
10. {:#ref-10} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Weights: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
11. {:#ref-11} Archimedes (3rd century BC). [*On the Sphere and Cylinder*](https://en.wikipedia.org/wiki/On_the_Sphere_and_Cylinder).
12. {:#ref-12} Cer, D., Diab, M., Agirre, E., Lopez-Gazpio, I., & Specia, L. (2017). [SemEval-2017 task 1: semantic textual similarity, multilingual and cross-lingual focused evaluation](https://arxiv.org/abs/1708.00055). *SemEval 2017*. Data: [sentence-transformers/stsb](https://huggingface.co/datasets/sentence-transformers/stsb).
13. {:#ref-13} Wang, L., Yang, N., Huang, X., et al. (2022). [Text embeddings by weakly-supervised contrastive pre-training](https://arxiv.org/abs/2212.03533). arXiv:2212.03533. Weights: [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2), MIT.
14. {:#ref-14} Xiao, S., Liu, Z., Zhang, P., et al. (2023). [C-Pack: packed resources for general Chinese embeddings](https://arxiv.org/abs/2309.07597). arXiv:2309.07597. Weights: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
15. {:#ref-15} Wang, W., Wei, F., Dong, L., et al. (2020). [MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained Transformers](https://arxiv.org/abs/2002.10957). arXiv:2002.10957. Weights: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0.
16. {:#ref-16} Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). [Interpretability in the wild: a circuit for indirect object identification in GPT-2 small](https://arxiv.org/abs/2211.00593). arXiv:2211.00593.
17. {:#ref-17} Abbott, E. A. (1884). [*Flatland: A Romance of Many Dimensions*](https://www.gutenberg.org/ebooks/201). Seeley & Co.
{: .tfs-refs}





{% endraw %}
