---
layout: post
title: "Matrix multiplication and einsum in a Transformer"
date: 2026-12-30 09:02:00
description: "Why your laptop takes no notice of AlphaEvolve's record, four ways to read a matrix product, attention of Qwen3 written with einsum, and one pair of brackets worth a hundredfold."
tags: [math-for-ml, linear-algebra, matrix-multiplication, einsum, attention, strassen, alphaevolve, qwen3, gpt-2]
categories: machine-learning
thumbnail: /assets/posts/math/02/cover.png
og_image: https://modelsofmind.com/assets/posts/math/02/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Math for modern machine learning</strong> · lesson 2 of 21 · <a href="/teaching/math-for-machine-learning/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-02-matrix-multiplication-and-einsum">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m02_matrix_multiplication.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">code on GitHub</a></p>

Work out 37 × 25 × 4 in your head.

If you went from left to right, you are holding 925 in your memory right now and feeling slightly sorry for
yourself. Somebody else looked at the other end first, saw that 25 × 4 is a hundred, said "3,700" and went to make
tea.

The numbers were the same, they stood in the same places, and the answer is the same. The only thing that moved was
a pair of brackets, from (37 × 25) × 4 to 37 × (25 × 4).

A language model does sums like this all day, with whole tables in place of numbers. Qwen3-0.6B, a model small
enough for a laptop, makes about 600 million multiplications for every token of a short text. It would be nice to
know which of the two people it takes after.

In May 2025 Google DeepMind [announced](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) that its agent AlphaEvolve can multiply two 4 × 4 tables of numbers with 48 multiplications. The school method needs 64 of them.

In 1969 Volker Strassen published a scheme that gets by with 49 and works even when the numbers are tables themselves. It took 56 years to save one more without losing this property, if we leave aside the exotic arithmetic in which 1 + 1 = 0.

You would think that every computer switched to the new scheme by the weekend. Mine didn't, and I'm sure yours
didn't either. They go on multiplying the way they teach it at school.

This lesson is about why they are right and where the large savings are hiding. In section 7 we move one pair of
brackets in a product of three tables, and for a long text the same answer arrives more than a hundred times sooner.
Then we find out who won't let an ordinary Transformer do the same.

Before that you'll learn to read a matrix product in four ways, to write it with `einsum`, the notation of today's
code, and to see its price before you run it. At the end we check DeepMind's 48 multiplications ourselves, with one
line.

**What you need**: some Python and the dot product from [lesson 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/). The notebook runs on a CPU in a few minutes and downloads two open models, Qwen3-0.6B and GPT-2, about 2 GB together.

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
import ast
import itertools
import json
import math
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read models, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. Four ways to read a matrix product

A *matrix* is a table of numbers. Let's go back to the films of lesson 1 and seat three viewers in front of them.

Each viewer is a row of the table $$\mathbf{V}$$: the first number says how much they like comedy, the second how much they like space. Four films go into a table $$\mathbf{F}$$ in the same way:

$$\mathbf{V} = \begin{pmatrix} 3 & 1 \\ 1 & 2 \\ 0 & 1 \end{pmatrix}, \qquad \mathbf{F} = \begin{pmatrix} 1 & 1 \\ 1 & -1 \\ 2 & 0 \\ 0 & 3 \end{pmatrix}$$

The size of a table is written as rows × columns, so $$\mathbf{V}$$ is 3 × 2 and $$\mathbf{F}$$ is 4 × 2. The third
viewer doesn't care for jokes at all, and the fourth film hasn't got any. Remember this viewer, we'll need them in
section 2.

We want to know what every viewer will think of every film. A matrix product pairs the rows of the first table with the *columns* of the second, and our films are lying in rows.

So we stand them up, and every row becomes a column. This is called *transposing* and is marked with a small T:

$$\mathbf{F}^\top = \begin{pmatrix} 1 & 1 & 2 & 0 \\ 1 & -1 & 0 & 3 \end{pmatrix}$$

Now the product $$\mathbf{P} = \mathbf{V}\mathbf{F}^\top$$ is the table of all predictions. The cell for viewer $$v$$
and film $$f$$ is their dot product, a sum over the tastes $$t$$:

$$P_{vf} = \sum_{t} V_{vt}\, F_{ft}$$

For the first viewer and the first film it is $$3 \cdot 1 + 1 \cdot 1 = 4$$, as in lesson 1.

The sizes tell you at once whether two tables can be multiplied. Write them side by side, (3 × 2)(2 × 4).

The two inner numbers have to be equal, because the sum runs over them, here over two tastes. They vanish from the answer, and the outer numbers remain: 3 viewers × 4 films.

The sizes also give you the bill. Every viewer meets every film in every taste, which makes $$3 \cdot 4 \cdot 2 = 24$$
multiplications. Two tables of 4 × 4 give $$4 \cdot 4 \cdot 4 = 64$$ in the same way, and this is the 64 that Strassen
and AlphaEvolve were bringing down.

In which order you make the multiplications is up to you, and each order shows something that the others hide. Try
all four:

<figure class="tfs-play tfs-readings" markdown="0">
<p class="tfs-play-title">Build the product step by step</p>
<div class="tfs-modes" role="group" aria-label="Ways to read the product"><button type="button" aria-pressed="true">by cells</button><button type="button" aria-pressed="false">by rows</button><button type="button" aria-pressed="false">by columns</button><button type="button" aria-pressed="false">by sheets</button></div>
<div class="tfs-readings-board">
<svg viewBox="0 0 320 206" role="img" aria-label="The table of viewers on the left, the table of films on top, and the answer that fills up step by step"></svg>
<dl><div><dt>this step</dt><dd class="sum" aria-live="polite"></dd></div><div class="hot"><dt>multiplications so far</dt><dd><span class="count">2</span> of 24</dd></div></dl>
</div>
<label><span>step <b class="step">1 of 12</b></span><input type="range" min="1" max="12" step="1" value="1" aria-label="Step of the multiplication"></label>
<figcaption>Amber is the table of viewers, teal the table of films turned on its side, rose the answer. Every way of reading ends with the same table and the same 24 multiplications.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var svg = pick("svg"), slider = pick("input"), buttons = root.querySelectorAll("button");
  var V = [[3, 1], [1, 2], [0, 1]], F = [[1, 1, 2, 0], [1, -1, 0, 3]], size = 38, gap = 4;
  var steps = [12, 3, 4, 3], cost = [2, 8, 6, 12], mode = 0;
  function sign(value) { return String(value).replace("-", "−"); }
  function list(values) { return "(" + values.map(sign).join(", ") + ")"; }
  function board(x, y, rows, columns, kind) {
    var cells = [];
    for (var i = 0; i < rows; i++) for (var j = 0; j < columns; j++) {
      var g = document.createElementNS(svg.namespaceURI, "g"), box = document.createElementNS(svg.namespaceURI, "rect"), text = document.createElementNS(svg.namespaceURI, "text");
      box.setAttribute("x", x + j * size); box.setAttribute("y", y + i * size); box.setAttribute("width", size - gap); box.setAttribute("height", size - gap); box.setAttribute("rx", 5);
      text.setAttribute("x", x + j * size + (size - gap) / 2); text.setAttribute("y", y + i * size + (size - gap) / 2 + 5); text.setAttribute("text-anchor", "middle");
      g.appendChild(box); g.appendChild(text); svg.appendChild(g);
      cells.push({ node: g, text: text, i: i, j: j, kind: kind });
    }
    return cells;
  }
  var films = board(88, 2, 2, 4, "films"), viewers = board(2, 90, 3, 2, "viewers"), answer = board(88, 90, 3, 4, "answer");
  ["comedy", "space"].forEach(function (taste, t) {
    var text = document.createElementNS(svg.namespaceURI, "text");
    text.setAttribute("x", 246); text.setAttribute("y", 24 + t * size); text.setAttribute("class", "taste"); text.textContent = taste; svg.appendChild(text);
  });
  function paint(cells, value, hot) {
    cells.forEach(function (c) {
      var shown = value(c.i, c.j);
      c.text.textContent = shown === null ? "" : sign(shown);
      c.node.setAttribute("class", c.kind + (hot(c.i, c.j) ? " on" : "") + (shown === null ? " empty" : ""));
    });
  }
  function draw() {
    var s = slider.value - 1, row = mode === 0 ? Math.floor(s / 4) : s, column = mode === 0 ? s % 4 : s;
    var product = function (i, j) { return V[i][0] * F[0][j] + V[i][1] * F[1][j]; };
    var done = [function (i, j) { return i * 4 + j <= s; }, function (i) { return i <= s; }, function (i, j) { return j <= s; }, function () { return true; }][mode];
    var hot = [function (i, j) { return i === row && j === column; }, function (i) { return i === row; }, function (i, j) { return j === column; }, function () { return true; }][mode];
    paint(viewers, function (i, j) { return V[i][j]; }, function (i, j) { return mode === 2 || (mode === 3 ? s === 2 || j === s : i === row); });
    paint(films, function (i, j) { return F[i][j]; }, function (i, j) { return mode === 1 || (mode === 3 ? s === 2 || i === s : j === column); });
    paint(answer, function (i, j) { return !done(i, j) ? null : mode === 3 && s < 2 ? V[i][s] * F[s][j] : product(i, j); }, hot);
    var v = V.map(function (r) { return r[mode === 3 ? s % 2 : 0]; }), all = [0, 1, 2, 3], sum;
    if (mode === 0) sum = V[row][0] + " · " + sign(F[0][column]) + " + " + V[row][1] + " · " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " = " + sign(product(row, column));
    if (mode === 1) sum = V[row][0] + " · " + list(F[0]) + " + " + V[row][1] + " · " + list(F[1]) + " = " + list(all.map(function (j) { return product(row, j); }));
    if (mode === 2) sum = F[0][column] + " · " + list(v) + " + " + (F[1][column] < 0 ? "(" + sign(F[1][column]) + ")" : F[1][column]) + " · " + list(V.map(function (r) { return r[1]; })) + " = " + list([0, 1, 2].map(function (i) { return product(i, column); }));
    if (mode === 3) sum = s === 2 ? "the two sheets added cell by cell" : "column " + list(v) + " times row " + list(F[s]);
    pick(".sum").textContent = sum;
    pick(".count").textContent = Math.min(24, (s + 1) * cost[mode]);
    pick(".step").textContent = (s + 1) + " of " + steps[mode];
  }
  buttons.forEach(function (button, k) {
    button.addEventListener("click", function () {
      mode = k; slider.max = steps[k]; slider.value = 1;
      buttons.forEach(function (other, n) { other.setAttribute("aria-pressed", String(n === k)); });
      draw();
    });
  });
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/readings-light.png" width="760" alt="The same product of a 3 by 2 table of viewers and a 2 by 4 table of films, read in four ways. By cells: the first viewer&#x27;s row (3, 1) meets the first film&#x27;s column (1, 1) and gives the cell 4. By rows: 3 parts of the comedy row and 1 part of the space row give the first row of the answer, (4, 2, 6, 3). By columns: 1 part of the first viewers&#x27; column and 1 part of the second give the first column, (4, 3, 1). By sheets: the comedy column times the comedy row gives a whole table, the space column times the space row gives another, and their sum is the answer" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/readings-dark.png" width="760" alt="The same product of a 3 by 2 table of viewers and a 2 by 4 table of films, read in four ways. By cells: the first viewer&#x27;s row (3, 1) meets the first film&#x27;s column (1, 1) and gives the cell 4. By rows: 3 parts of the comedy row and 1 part of the space row give the first row of the answer, (4, 2, 6, 3). By columns: 1 part of the first viewers&#x27; column and 1 part of the second give the first column, (4, 3, 1). By sheets: the comedy column times the comedy row gives a whole table, the space column times the space row gives another, and their sum is the answer" loading="lazy"></noscript>

By cells, every number of the answer is a dot product: one viewer, one film, one verdict. This is how to read the
attention scores $$\mathbf{Q}\mathbf{K}^\top$$ of lesson 1, where every query meets every key.

By rows, every row of the answer is a cocktail. The rows of the second table are the bottles, and the first table holds the recipe: for the first viewer, three parts of comedy and one part of space. This is how to read the output of attention.

The new vector of a token is mixed from the vectors of the tokens it looks at, itself included, and the attention weights say how much of each to pour in.

By columns, every column of the answer is a mixture of the columns of the first table. A layer that multiplies a
vector $$\mathbf{x}$$ by a table of weights $$\mathbf{W}$$ does this: the numbers in $$\mathbf{x}$$ say how much of each
column of $$\mathbf{W}$$ to take.

By sheets, one column times one row gives a whole table, and the answer is the sum of such tables. Here there are two, one for comedy and one for space.

A single sheet is a dull thing, since all its rows are multiples of one row, and such a table is said to have *rank one*.

Add up 8 or 16 of these dull sheets, and you have a [LoRA](https://modelsofmind.com/glossary/lora/) adapter, which is put on top of a large table of weights to teach a model something new.

In code each reading takes one line. If I haven't been fooling you, all four give the same table.

```python
V = np.array([[3, 1], [1, 2], [0, 1]])
F = np.array([[1, 1], [1, -1], [2, 0], [0, 3]])
comedy, space = F.T

cells = np.array([[viewer @ film for film in F] for viewer in V])
rows = np.array([viewer[0] * comedy + viewer[1] * space for viewer in V])
columns = np.array([film[0] * V[:, 0] + film[1] * V[:, 1] for film in F]).T
sheets = [np.outer(V[:, t], F[:, t]) for t in range(2)]

print(V @ F.T)
for name, answer in [("cells", cells), ("rows", rows), ("columns", columns),
                     ("sheets", sum(sheets))]:
    print(f"by {name}:", "the same" if np.array_equal(answer, V @ F.T) else "different")
```

<pre class="tfs-printed" markdown="0"><code>[[ 4  2  6  3]
 [ 3 -1  2  6]
 [ 1 -1  0  3]]
by cells: the same
by rows: the same
by columns: the same
by sheets: the same</code></pre>

## 2. How many multiplications one token costs

Back to the viewer who doesn't care for jokes. Their numbers are $$(0, 1)$$, and their row of the answer is the space row, copied without a change.

A row with a single 1 and zeros elsewhere picks one row out of a table and takes no notice of the rest. Such a row is called *one-hot*.

Every language model starts by picking rows. A [token](https://modelsofmind.com/glossary/token/) is a number, and the model takes the row with this number from its [embedding](https://modelsofmind.com/glossary/embedding/) table.

In formulas this step is written as a product with one-hot rows. Let's do honestly what the formula says and look at the bill. The model is Qwen3-0.6B, and its table has 151,936 rows of 1,024 numbers.

```python
QWEN = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(QWEN)
qwen = AutoModelForCausalLM.from_pretrained(
    QWEN, dtype=torch.float32, attn_implementation="eager").eval()
E = qwen.model.embed_tokens.weight

text = ("On Tuesday the committee agreed to postpone the meeting, "
        "because on Monday nobody had read the report.")
ids = tok(text, return_tensors="pt")["input_ids"]
length = ids.shape[1]
one_hot = torch.zeros(length, len(E))
one_hot[torch.arange(length), ids[0]] = 1

print(f"one-hot rows {tuple(one_hot.shape)} times the table {tuple(E.shape)}")
print("the product equals the picked rows:", torch.equal(one_hot @ E, E[ids[0]]))
print(f"multiplications spent on it: {length * E.numel():,}")
```

<pre class="tfs-printed" markdown="0"><code>one-hot rows (19, 151936) times the table (151936, 1024)
the product equals the picked rows: True
multiplications spent on it: 2,956,066,816</code></pre>

The product is right, and it took three billion multiplications to copy out 19 rows. Nearly all of them were multiplications by zero.

Nobody works like this, of course. Programs copy the rows, and the product stays in the formulas, where it costs nothing.

Keep this example in mind. A formula tells you what the answer is, and it leaves the way there to you.

The rest of the model has no shortcut as good as this one. When a vector of 1,024 numbers goes through a table of
2,048 × 1,024 weights, every weight takes part in exactly one multiplication. So to get the price of a token, count
the weights.

The table below does it for one layer. The first four rows belong to attention: they make the queries and keys of lesson 1 and the values, which section 4 explains, and bring the result back to 1,024 numbers.

The other three belong to the [feed-forward](https://modelsofmind.com/glossary/feed-forward/) part, which works on every token by itself. After the last layer the embedding table is used a second time. The model takes the dot product of the vector with each of its 151,936 rows, and every token of the vocabulary gets a score.

```python
layer = qwen.model.layers[0]
rows = []
for name, weights in layer.named_parameters():
    if weights.dim() == 2:
        size = "{:,} × {:,}".format(*weights.shape)
        rows.append([name.split(".")[1], size, f"{weights.numel():,}"])
one_layer = sum(w.numel() for w in layer.parameters() if w.dim() == 2)
all_layers = len(qwen.model.layers) * one_layer
rows.append(["one layer", "", f"{one_layer:,}"])
rows.append([f"{len(qwen.model.layers)} layers", "", f"{all_layers:,}"])
rows.append(["scores of all tokens", "{:,} × {:,}".format(*E.shape), f"{E.numel():,}"])
rows.append(["one token", "", f"{all_layers + E.numel():,}"])
table(pd.DataFrame(rows, columns=["table", "size", "multiplications"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">multiplications</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,048 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">k_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">v_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,048,576</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">o_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2,097,152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gate_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">up_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,072 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">down_proj</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1,024 × 3,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one layer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15,728,640</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">28 layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">440,401,920</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scores of all tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">151,936 × 1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155,582,464</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">595,984,384</td></tr></tbody></table></div>

The 0.6B in the model's name turns out to be a price tag as well: 0.6 billion weights, and 0.6 billion
multiplications for every token. (Looking back at the earlier text costs extra, and the longer the text, the more.
That bill comes in section 7.)

Now imagine the same price tag on Kimi K2 from lesson 1, which has a trillion parameters. Its authors imagined it
too, and built the model so that each token passes through only [32 billion](https://arxiv.org/abs/2507.20534) of
them.

## 3. A matrix product is one map after another

Why is the product defined in this odd way, rows by columns? You were probably told to memorise it. There is a
reason, though, and it fits into one picture.

Read a table as a *map*, a rule that moves every point of the plane to a new place. Here are two:

$$\mathbf{R} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad \mathbf{S} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}$$

$$\mathbf{R}$$ turns the plane by 90° to the left, and $$\mathbf{S}$$ makes everything twice as wide. You can see it in
the columns. The first axis arrow is $$(1, 0)$$, and a table times this arrow gives one part of its first column and
nothing of the second. So the first arrow lands on the first column, and the second arrow, $$(0, 1)$$, lands on the
second.

Suppose we stretch first and then turn. The point $$\mathbf{x}$$ goes to $$\mathbf{S}\mathbf{x}$$ and from there to
$$\mathbf{R}(\mathbf{S}\mathbf{x})$$. We would like to have one table that does both steps at once, and the product
$$\mathbf{R}\mathbf{S}$$ is that table. By columns, it is what $$\mathbf{R}$$ does to the columns of $$\mathbf{S}$$:

$$\mathbf{R}\mathbf{S} = \begin{pmatrix} 0 & -1 \\ 2 & 0 \end{pmatrix}, \qquad \mathbf{S}\mathbf{R} = \begin{pmatrix} 0 & -2 \\ 1 & 0 \end{pmatrix}$$

The recipe with rows and columns was made for this purpose. When Arthur Cayley laid down the algebra of matrices in
1858, a product meant one substitution carried out after another<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Cayley, A. (1858). A memoir on the theory of matrices. Philosophical Transactions of the Royal Society of London, 148, 17–37.">1</a>]</sup>.

The two products above differ, and a small house shows why. Stretch it and then turn it, and you get a wide, squat
house lying on its side. Turn it first, and the stretch pulls it along its own height, so you get a tower lying on
its side.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/maps-light.png" width="760" alt="A small house drawn on the plane goes through two maps in both orders. In the upper row it is first stretched twice sideways and then turned by 90 degrees to the left, and ends as a wide, squat house lying on its side, 1.5 across and 2 up. In the lower row it is first turned and then stretched, and ends as a tower lying on its side, 3 across and 1 up. Two axis arrows, amber and teal, travel with the house, and where they land gives the columns of the product" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/maps-dark.png" width="760" alt="A small house drawn on the plane goes through two maps in both orders. In the upper row it is first stretched twice sideways and then turned by 90 degrees to the left, and ends as a wide, squat house lying on its side, 1.5 across and 2 up. In the lower row it is first turned and then stretched, and ends as a tower lying on its side, 3 across and 1 up. Two axis arrows, amber and teal, travel with the house, and where they land gives the columns of the product" loading="lazy">

So the tables can't change places, any more than you can post a letter first and write it afterwards.

Brackets are another matter. In $$\mathbf{A}\mathbf{B}\mathbf{C}$$ you may multiply the first two or the last two, since the three maps run in the same order either way.

Mathematicians call this *associativity*. This is the right that our tea drinker used with 37 × 25 × 4.

One warning for those who go from a paper to code, because there things often stand the other way round. In a
formula like $$\mathbf{W}\mathbf{x}$$ the vector of a token is a column, and the map stands to its left. In
$$\mathbf{Q}\mathbf{K}^\top$$ and in code a token is a row, and the maps stand to its right in the order of use. The
two are linked by $$(\mathbf{W}\mathbf{x})^\top = \mathbf{x}^\top \mathbf{W}^\top$$: transposing turns columns into
rows, so the factors change places.

The libraries haven't agreed on what to store either. PyTorch keeps the table of the paper, output × input, so `q_proj` in the last section was 2,048 × 1,024.

GPT-2 keeps the transposed one, input × output, and its tables can be read from left to right. We are about to do that.

## 4. A head of GPT-2 that turns Monday into Tuesday

If several maps in a row are one map, then a piece of a language model can be collected into one table and read like
a timetable. Let's do it with one [attention](https://modelsofmind.com/glossary/self-attention/) head.

A head has two jobs. With the queries and keys of lesson 1 it decides which token to look at.

With two more tables it decides what to bring back from there: $$\mathbf{W}_V$$ squeezes the 768 numbers of the token into 64, called the *values*, and $$\mathbf{W}_O$$ spreads them back into 768. Suppose the head looks at <code markdown="0">&nbsp;Monday</code>. What does it come back with?

To get the answer in words, let the seven weekdays in at one end of the chain and collect votes for the seven
weekdays at the other:

$$\underset{7 \times 7}{\mathbf{N}} = \underset{7 \times 768}{\mathbf{X}} \;\; \underset{768 \times 64}{\mathbf{W}_V} \;\; \underset{64 \times 768}{\mathbf{W}_O} \;\; \underset{768 \times 7}{\mathbf{D}^\top}$$

Here $$\mathbf{X}$$ is what the feed-forward part of the first layer of GPT-2 makes of the days. $$\mathbf{D}$$ is seven rows of the table that gives every token its score, and so it says which day the head votes for.

The cell in the row of <code markdown="0">&nbsp;Monday</code> and the column of <code markdown="0">&nbsp;Tuesday</code> shows how strongly the head pushes the answer <code markdown="0">&nbsp;Tuesday</code> when it looks at <code markdown="0">&nbsp;Monday</code>.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/chain-light.png" width="760" alt="Four tables in a row, not to scale. X holds seven weekdays with 768 numbers each. The table of the values squeezes 768 numbers into 64, the output table spreads 64 back into 768, and the last table compares the result with the seven weekdays. Sides that meet have the same length: 768, 64 and 768. What is left is a table of 7 by 7, from the day the head looks at to the day it pushes" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/chain-dark.png" width="760" alt="Four tables in a row, not to scale. X holds seven weekdays with 768 numbers each. The table of the values squeezes 768 numbers into 64, the output table spreads 64 back into 768, and the last table compares the result with the seven weekdays. Sides that meet have the same length: 768, 64 and 768. What is left is a table of 7 by 7, from the day the head looks at to the day it pushes" loading="lazy">

Here too it matters where you start. Begin with $$\mathbf{W}_V\mathbf{W}_O$$, and you pay almost 38 million multiplications for a table of 768 × 768, for every head.

Begin with the seven days, and the whole chain costs about 0.7 million. The code below begins with the days.

We leave out three things: the attention of the first layer, the word's own vector, which the model adds to the
result, and all the rescaling after the first layer. So the numbers come out in the hundreds, and it only makes
sense to compare them with each other.

GPT-2 has 144 heads, and none of them wears a name badge. So we question all of them, about weekdays, months and
numbers, and count how often the largest number in a row belongs to the next item.

```python
gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
blocks, vocabulary = gpt.transformer.h, gpt.transformer.wte.weight

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
WORDS = "one two three four five six seven eight nine ten".split()
DIGITS = [str(n) for n in range(1, 11)]


def token_ids(words):
    return torch.tensor([gpt_tok.encode(" " + word)[0] for word in words])


def head_table(layer, head, words):
    D = vocabulary[token_ids(words)]
    X = blocks[0].mlp(blocks[0].ln_2(D))  # what the first block makes of each word
    part = slice(64 * head, 64 * (head + 1))
    W_V = blocks[layer].attn.c_attn.weight[:, 2 * 768:][:, part]  # stored as Q, K, V
    W_O = blocks[layer].attn.c_proj.weight[part]
    return X @ W_V @ W_O @ D.T


def next_ones(scores, circle):  # how many rows have their largest number at the next item
    best = scores.argmax(dim=1).tolist()
    steps = len(scores) if circle else len(scores) - 1  # after ten the list ends
    return sum(best[i] == (i + 1) % len(scores) for i in range(steps))


rows = []
for layer in range(12):
    for head in range(12):
        days = next_ones(head_table(layer, head, DAYS), circle=True)
        months = next_ones(head_table(layer, head, MONTHS), circle=True)
        words = next_ones(head_table(layer, head, WORDS), circle=False)
        digits = next_ones(head_table(layer, head, DIGITS), circle=False)
        rows.append([layer + 1, head + 1, days, months, words, digits,
                     days + months + words + digits])
heads = pd.DataFrame(rows, columns=["layer", "head", "days, of 7", "months, of 12",
                                    "words, of 9", "digits, of 9", "all, of 37"])
table(heads.sort_values("all, of 37", ascending=False).head(4))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">head</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">days, of 7</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">months, of 12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">words, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">digits, of 9</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all, of 37</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr></tbody></table></div>

```python
best = heads["all, of 37"].idxmax()
week = head_table(best // 12, best % 12, DAYS) / 100
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2), width_ratios=[1, 1.15])
fig.suptitle("Which heads of GPT-2 know what comes next", x=0.02, ha="left")
left.scatter(heads["layer"], heads["all, of 37"], s=26, color=COLORS["att"], alpha=0.5,
             lw=0)
left.scatter([best // 12 + 1], [heads["all, of 37"].max()], s=46, color=COLORS["dec"])
left.set_xticks(range(1, 13))
left.set_xlabel("layer")
left.set_title("correct answers of each head, of 37")
right.imshow(week, cmap="YlOrBr", vmin=0)
for i in range(7):
    for j in range(7):
        label = f"{week[i, j]:.0f}".replace("-0", "0").replace("-", "−")
        right.text(j, i, label, ha="center", va="center",
                   color="white" if week[i, j] > 9 else "#33353B")
right.set_xticks(range(7), [day[:3] for day in DAYS])
right.set_yticks(range(7), [day[:3] for day in DAYS])
right.grid(False)
right.set_xlabel("the day it pushes")
right.set_ylabel("the day the head looks at")
right.set_title(f"layer {best // 12 + 1}, head {best % 12 + 1}, in hundreds")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/output-01.png" alt="Which heads of GPT-2 know what comes next" loading="lazy">

One head has left the crowd far behind. On the right is its table, and the darkest cells lie one step to the right of the diagonal: Monday votes for Tuesday, Tuesday for Wednesday.

In the row of Sunday the darkest cell is Monday, so it even knows that the week starts again. (The 12 in the first row means 1,200, the push that <code markdown="0">&nbsp;Monday</code> gives to <code markdown="0">&nbsp;Tuesday</code> in our simplified count.)

Head 2 of layer 10 gives 34 correct answers out of 37. Nobody taught GPT-2 the calendar on purpose. It learned to guess the next word, and somewhere along the way it grew a part that counts one step forward.

We have found this part without showing the model a single sentence. The researchers who described such parts call them *successor heads* and have found them in GPT-2, Pythia and Llama 2<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Gould, R., Ong, E., Ogden, G., &amp; Conmy, A. (2023). Successor heads: recurring, interpretable attention heads in the wild. arXiv:2312.09230.">2</a>]</sup>.

At this point it is very tempting to announce that we have found the place where GPT-2 keeps its calendar. I'd rather check first. The table shows what the head says, and how much the rest of the model listens is another question.

So give GPT-2 the beginning "Monday, Tuesday, Wednesday," and the six others like it, switch the head off, and compare the score of the right day with the average of the other six.

```python
starts = [f"{DAYS[i]}, {DAYS[(i + 1) % 7]}, {DAYS[(i + 2) % 7]}," for i in range(7)]
prompts = gpt_tok(starts, return_tensors="pt")
right_day = torch.tensor([(i + 3) % 7 for i in range(7)])


def without_head(module, inputs):
    kept = inputs[0].clone()
    kept[..., 64 * (best % 12) : 64 * (best % 12 + 1)] = 0
    return (kept,)


def lead():
    scores = gpt(**prompts).logits[:, -1][:, token_ids(DAYS)]
    right = scores[torch.arange(7), right_day]
    others = (scores.sum(dim=1) - right) / 6
    return (right - others).mean().item(), (scores.argmax(dim=1) == right_day).sum().item()


print("all heads:        lead {:.2f}, correct days {} of 7".format(*lead()))
hook = blocks[best // 12].attn.c_proj.register_forward_pre_hook(without_head)
print("without this one: lead {:.2f}, correct days {} of 7".format(*lead()))
hook.remove()
```

<pre class="tfs-printed" markdown="0"><code>all heads:        lead 4.28, correct days 7 of 7
without this one: lead 3.39, correct days 7 of 7</code></pre>

Without the head the lead of the right day shrinks by a fifth, and GPT-2 still puts the right day above the other
six all seven times. So the head helps, and the model gets through the week without it. A good thing we didn't
announce anything.

## 5. How einsum works

So far our tables had two sides, rows and columns. The queries of one layer have four: a side for texts, one for heads, one for tokens and one for the numbers inside a head.

Such a table with any number of sides is called a *tensor*, and here "row times column" gives up, because nobody can say which of the four is the row. The sides need names.

The way to name them came from physics. In 1916 Einstein was writing out general relativity, and his formulas were overgrown with summation signs.

He noticed that the index under the sign always appears twice in the expression, like the $$t$$ in our $$\sum_t V_{vt} F_{ft}$$, so the sign can be dropped and nothing is lost<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Einstein, A. (1916). Die Grundlage der allgemeinen Relativitätstheorie. Annalen der Physik, 354(7), 769–822.">3</a>]</sup>. Later he [joked to a friend](https://mathworld.wolfram.com/EinsteinSummation.html) that this was his great discovery in mathematics.

In 2011 the discovery reached [NumPy](https://numpy.org/doc/stable/release/1.6.0-notes.html) under the name of
`einsum`, short for Einstein summation. You give every side of every table a letter:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/einsum-light.png" width="760" alt="How to read the einsum string vt,ft-&gt;vf. Before the comma stand the sides of the first table: v goes down over three viewers, t goes across over two tastes. After the comma stand the sides of the second table: f over four films and t over two tastes. After the arrow stand the sides of the answer, v and f. The letter t is missing there, so it is summed over. Below, the same string as three loops in Python" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/einsum-dark.png" width="760" alt="How to read the einsum string vt,ft-&gt;vf. Before the comma stand the sides of the first table: v goes down over three viewers, t goes across over two tastes. After the comma stand the sides of the second table: f over four films and t over two tastes. After the arrow stand the sides of the answer, v and f. The letter t is missing there, so it is summed over. Below, the same string as three loops in Python" loading="lazy">

Every letter is a loop. The letters after the arrow are the sides of the answer.

A letter that is missing there is summed over. These three sentences are the whole language, and a working `einsum` fits into twenty lines.

```python
def my_einsum(formula, *tables):
    inputs, output = formula.split("->")
    inputs = inputs.split(",")
    size = {}
    for letters, one in zip(inputs, tables):
        for letter, n in zip(letters, one.shape):
            size[letter] = n

    answer = np.zeros([size[letter] for letter in output])
    for step in itertools.product(*[range(n) for n in size.values()]):
        at = dict(zip(size, step))  # the current value of every letter
        product = 1
        for letters, one in zip(inputs, tables):
            product *= one[tuple(at[letter] for letter in letters)]
        answer[tuple(at[letter] for letter in output)] += product
    return answer


rows = []
for formula, tables, meaning in [
    ("vt,ft->vf", [V, F], "all predictions"),
    ("vt,ft->vft", [V, F], "the sheets of section 1, before they are added"),
    ("vt->tv", [V], "the table transposed"),
    ("vt,vt->v", [V, V], "squared length of every viewer"),
    ("vt,ft->", [V, F], "the sum of all predictions"),
]:
    mine = my_einsum(formula, *tables)
    assert np.array_equal(mine, np.einsum(formula, *tables))
    rows.append([formula, meaning, " × ".join(map(str, mine.shape)) or "one number"])
table(pd.DataFrame(rows, columns=["formula", "what it computes", "size of the answer"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">formula</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it computes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size of the answer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vf</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;vft</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sheets of section 1, before they are added</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 × 4 × 2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt-&gt;tv</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the table transposed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 × 3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,vt-&gt;v</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">squared length of every viewer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vt,ft-&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the sum of all predictions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one number</td></tr></tbody></table></div>

In the first formula the films stay lying in rows, and nobody has to stand them up. Einsum finds the sides that meet
by their letters, so it doesn't matter where they stand.

The second formula shows what the arrow does. Keep the letter `t`, and you get the two sheets of section 1 side by
side. Drop it, and they are added into one table.

Without einsum the code of attention is full of calls like `transpose(1, 2)`. Which sides were number 1 and number 2
is known to the author, and a month later to nobody. In einsum the letters stand in the string itself, so there is
nothing to remember.

## 6. Attention in Qwen3 written with einsum

Now a real one. Let's take the first layer of Qwen3-0.6B and rewrite its attention so that every product is one
string.

The layer has 16 heads, and they live in pairs. Each head asks its own queries, but the keys and values are shared
by the pair, like the kitchen in a shared flat. This is [grouped-query
attention](https://modelsofmind.com/glossary/grouped-query-attention/), and it saves memory when the model writes
long texts<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). GQA: training generalized multi-query transformer models from multi-head checkpoints. arXiv:2305.13245.">4</a>]</sup>.

We need six letters: `g` for the 8 pairs, `h` for the 2 heads of a pair, `q` for the token that looks, `k` for the
token it looks at, `c` for the 128 numbers inside a head and `d` for the 1,024 numbers of a token.

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/attention-light.png" width="760" alt="Attention of one pair of heads in Qwen3-0.6B, from left to right. Two tables of queries, one for each head, meet one shared table of keys. Every head gets its own triangle of attention weights for the tokens On Tuesday the committee agreed to: the first head spreads its attention, the second looks almost only at the token itself. Both triangles mix rows of one shared table of values. Under every step stands its einsum string" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/attention-dark.png" width="760" alt="Attention of one pair of heads in Qwen3-0.6B, from left to right. Two tables of queries, one for each head, meet one shared table of keys. Every head gets its own triangle of attention weights for the tokens On Tuesday the committee agreed to: the first head spreads its attention, the second looks almost only at the token itself. Both triangles mix rows of one shared table of values. Under every step stands its einsum string" loading="lazy">

Read the first string aloud, `ghcd,qd->ghqc`. For every pair `g`, head `h` and token `q` it multiplies the 1,024
numbers of the token by the weights and sums over `d`. What remains are the 128 numbers `c` of a query.

The string worth stopping at is the one for the scores, `ghqc,gkc->ghqk`. The queries have the letter `h`, and the keys don't. This missing letter is grouped-query attention: both heads of a pair meet the same key, and one string later the same value.

The code of the library makes a copy of the keys for the second head before it multiplies. In einsum you just don't write the letter.

The other steps stay in ordinary code, because no two tables meet in them. Queries and keys are normalized, which we borrow from the library, and [RoPE](https://modelsofmind.com/glossary/rope/) turns them by an angle that depends on the position of the token.

The scores are divided by $$\sqrt{c}$$. The scores of later tokens are hidden, so that no token looks at words that haven't been written yet. Then [softmax](https://modelsofmind.com/glossary/softmax/) turns every row of scores into shares.

```python
G, H, C = 8, 2, 128  # pairs of heads, heads in a pair, numbers in a head


def turn(x, cos, sin):  # RoPE
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-right, left], dim=-1) * sin


def attention(x, layer, rope, steps=None):
    W_Q = layer.q_proj.weight.view(G, H, C, -1)
    W_K = layer.k_proj.weight.view(G, C, -1)
    W_V = layer.v_proj.weight.view(G, C, -1)
    W_O = layer.o_proj.weight.view(-1, G, H, C)

    queries = layer.q_norm(torch.einsum("ghcd,qd->ghqc", W_Q, x))
    keys = layer.k_norm(torch.einsum("gcd,kd->gkc", W_K, x))
    values = torch.einsum("gcd,kd->gkc", W_V, x)
    cos, sin = rope[0][0], rope[1][0]
    queries, keys = turn(queries, cos, sin), turn(keys, cos, sin)

    scores = torch.einsum("ghqc,gkc->ghqk", queries, keys) / math.sqrt(C)
    ahead = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
    weights = scores.masked_fill(ahead, -math.inf).softmax(dim=-1)

    mixed = torch.einsum("ghqk,gkc->ghqc", weights, values)
    answer = torch.einsum("ghqc,dghc->qd", mixed, W_O)
    if steps is not None:
        steps += [("queries", queries), ("keys", keys), ("values", values),
                  ("weights", weights), ("mixed values", mixed), ("answer", answer)]
    return answer


caught = {}


def keep(module, args, kwargs, output):
    caught["x"], caught["answer"] = kwargs["hidden_states"][0], output[0][0]


hook = qwen.model.layers[0].self_attn.register_forward_hook(keep, with_kwargs=True)
library = qwen(ids).logits[0]
hook.remove()

rope = qwen.model.rotary_emb(caught["x"], torch.arange(length)[None])
steps = []
mine = attention(caught["x"], qwen.model.layers[0].self_attn, rope, steps)
error = (mine - caught["answer"]).abs().max() / caught["answer"].abs().max()
print(f"largest difference from the library: {error:.0e} of the largest number")

letters = ["ghqc", "gkc", "gkc", "ghqk", "ghqc", "qd"]
table(pd.DataFrame([[name, " ".join(sides), " × ".join(f"{n:,}" for n in value.shape)]
                    for (name, value), sides in zip(steps, letters)],
                   columns=["table", "letters", "size"]))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the library: 1e-06 of the largest number</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">table</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">letters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">size</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">queries</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g k c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q k</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mixed values</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">g h q c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 × 2 × 19 × 128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">answer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">q d</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">19 × 1,024</td></tr></tbody></table></div>

The two answers agree to six digits, and the rest is rounding. That was one layer and one sentence, though. Now
let's take the attention out of all 28 layers, put ours in its place and let the model write.

```python
prompt = tok("The day before yesterday was Monday, so tomorrow is", return_tensors="pt")


def write(tokens=12):
    out = qwen.generate(**prompt, max_new_tokens=tokens, do_sample=False, use_cache=False,
                        pad_token_id=0)
    return tok.decode(out[0])


def our_forward(hidden_states, position_embeddings, layer, **unused):
    return attention(hidden_states[0], layer, position_embeddings)[None], None


before = write()
for block in qwen.model.layers:
    layer = block.self_attn
    layer.forward = lambda layer=layer, **inputs: our_forward(layer=layer, **inputs)
ours = qwen(ids).logits[0]
print("the same most likely token at every place:",
      torch.equal(ours.argmax(dim=1), library.argmax(dim=1)))
print("the same text:", write() == before)
print(before)
```

<pre class="tfs-printed" markdown="0"><code>the same most likely token at every place: True
the same text: True
The day before yesterday was Monday, so tomorrow is...? Let&#x27;s see, if the day before yesterday was</code></pre>

The text is the same to the last character. The right answer is Thursday, by the way. The model was only gathering
its thoughts when the twelve tokens we had allowed it ran out.

## 7. The order of brackets and the price of attention

Now let's get back to the person who went to make tea.

Einsum shows the price of a product before you run it. Every letter is a loop, so multiply the sizes of all letters
in the string. For `vt,ft->vf` it is $$3 \cdot 2 \cdot 4 = 24$$, the number from section 1.

With three tables you have a choice. Take a column $$\mathbf{u}$$ of 1,000 numbers, a row $$\mathbf{v}$$ of 1,000 and
another column $$\mathbf{w}$$ of 1,000. From left to right, $$(\mathbf{u}\mathbf{v})\mathbf{w}$$ builds a table of a
million numbers and then multiplies it by $$\mathbf{w}$$, two million multiplications in all.

From the other end, $$\mathbf{v}\mathbf{w}$$ is a dot product, a single number, and $$\mathbf{u}(\mathbf{v}\mathbf{w})$$
is done after two thousand. The answer is the same. Whoever goes from left to right builds a table of a million
numbers only to throw it away.

So look for the order in which the big table never gets built. The ordinary `@` in Python won't look for you, it
goes from left to right. `torch.einsum` with three tables does look, provided the package `opt_einsum` is installed,
and NumPy does it when you add `optimize=True`.

LoRA lives off this choice. It leaves a large table of weights as it is and trains a small correction
$$\mathbf{B}\mathbf{A}$$ to it. Take a model with 4,096 numbers in a token and a correction made of 16 dull sheets
from section 1, which is said to have rank 16. The columns of the sheets make up $$\mathbf{B}$$, 4,096 × 16, and the
rows make up $$\mathbf{A}$$, 16 × 4,096.

Computed as $$\mathbf{B}(\mathbf{A}\mathbf{x})$$, the correction costs $$2 \cdot 16 \cdot 4096 = 131{,}072$$
multiplications per token. If you build the table $$\mathbf{B}\mathbf{A}$$ first, every token meets all $$4096^2$$
numbers of it, almost 17 million, 128 times more.

Now attention. For a text of $$n$$ tokens and heads of $$c$$ numbers, take the queries $$\mathbf{Q}$$, the keys
$$\mathbf{K}$$ and the values $$\mathbf{V}$$, three tables of $$n \times c$$. Their product
$$\mathbf{Q}\mathbf{K}^\top\mathbf{V}$$ can be computed in two ways, each with two multiplications of tables:

$$\begin{aligned} (\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V} &: \quad 2\,n^2 c \text{ multiplications} \\ \mathbf{Q}\,(\mathbf{K}^\top\mathbf{V}) &: \quad 2\,n\,c^2 \text{ multiplications} \end{aligned}$$

The first makes a table of $$n \times n$$ on the way, the second a table of $$c \times c$$. The text can be as long as
you like, and $$c$$ in our model is 128 and stays 128. For a text longer than $$c$$ tokens the second way is cheaper,
$$n/c$$ times.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/02/brackets-film-en-light.mp4" poster="/assets/posts/math/02/brackets-film-en-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="Two ways to multiply the same three tables, working at the same speed. The way that starts with queries and keys has to fill a big square table first. The way that starts with keys and values fills a small one and finishes 4 times sooner. When the text becomes twice as long, the big table grows 4 times, the small one stays as it was, and the difference becomes 8 times. Softmax needs the big table, so an ordinary Transformer has to go the long way"></video>
<video class="tfs-dark" src="/assets/posts/math/02/brackets-film-en-dark.mp4" poster="/assets/posts/math/02/brackets-film-en-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="The same film in the colours of the dark theme"></video>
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
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/02/brackets-light.png" width="760" alt="The product of queries, keys and values computed in two orders, drawn to scale. In the first order the tall table of queries times the wide table of keys gives a large square of n by n, which then meets the values. In the second order the keys times the values give a small square of c by c, which then meets the queries. The answers are equal, the first way costs 2 n squared c multiplications and the second 2 n c squared" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/02/brackets-dark.png" width="760" alt="The product of queries, keys and values computed in two orders, drawn to scale. In the first order the tall table of queries times the wide table of keys gives a large square of n by n, which then meets the values. In the second order the keys times the values give a small square of c by c, which then meets the queries. The answers are equal, the first way costs 2 n squared c multiplications and the second 2 n c squared" loading="lazy"></noscript>

```python
def fastest(function, *tables, seconds=1):  # the best of all runs that fit into a second
    results = []
    while len(results) < 3 or sum(results) < seconds:
        start = time.perf_counter()
        answer = function(*tables)
        results.append(time.perf_counter() - start)
    return min(results), answer


rows = []
for n in [512, 1024] if SMOKE else [1024, 4096, 16384]:
    Q, K, values = torch.randn(3, n, C)
    slow, first = fastest(lambda Q, K, V: (Q @ K.T) @ V, Q, K, values)
    fast, second = fastest(lambda Q, K, V: Q @ (K.T @ V), Q, K, values)
    difference = ((first - second).abs().max() / first.abs().max()).item()
    rows.append([n, f"{1000 * slow:,.1f} ms", f"{1000 * fast:,.2f} ms", f"{n / C:.0f}",
                 f"{slow / fast:.0f}", f"{difference:.0e}"])
table(pd.DataFrame(rows, columns=[
    "tokens", "(QKᵀ)V", "Q(KᵀV)", "times cheaper, by count", "times faster, by the clock",
    "difference of the answers"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">(QKᵀ)V</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Q(KᵀV)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times cheaper, by count</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">times faster, by the clock</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">difference of the answers</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.5 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.06 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.3 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3e-06</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,384</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">216.9 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.28 ms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">169</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8e-06</td></tr></tbody></table></div>

At 16,384 tokens one pair of brackets makes the product more than a hundred times faster, and the answers differ
only by rounding. Strassen and AlphaEvolve can't dream of numbers like these.

On my laptop the clock shows even more than the count promised. A table of 16,384 × 16,384 takes a gigabyte, and
carrying it to memory and back takes time too.

And an ordinary Transformer can't use it. Attention is
$$\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top)\,\mathbf{V}$$, and softmax turns a row of scores into shares, so
it needs the whole row before the values can be mixed. In the order $$\mathbf{Q}(\mathbf{K}^\top\mathbf{V})$$ the
scores never appear, and there is nothing to apply softmax to.

So the model takes after the person with 925 in their head. It has no choice, and softmax is the reason.

Here is the bill promised in section 2. For every token it looks back at, a head of Qwen3-0.6B makes 128 multiplications for the score and 128 more to mix in the value. With 16 heads and 28 layers that is $$2 \cdot 128 \cdot 16 \cdot 28 = 114{,}688$$.

By about the 5,200th token of a text, looking back costs as much as all the weights of the model together, and the bill goes on growing. Make the whole text twice as long, and this part becomes four times as expensive.

Some people have shown softmax the door. [Linear attention](https://modelsofmind.com/glossary/linear-attention/)
applies a simple function to queries and keys separately, so the cheap order is possible again<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Katharopoulos, A., Vyas, A., Pappas, N., &amp; Fleuret, F. (2020). Transformers are RNNs: fast autoregressive transformers with linear attention. ICML 2020.">5</a>]</sup>. In a model that writes from left to right,
$$\mathbf{K}^\top\mathbf{V}$$ becomes a running sum, and every new token adds its part to it.

Softmax was useful, however. Without it a head is worse at picking one token out of many, so many recent models mix
the two kinds of layers, for example [Kimi Linear](https://arxiv.org/abs/2510.26692). I wrote about them in the
article on [hybrid attention](https://modelsofmind.com/blog/2026/hybrid-attention/).

The page of the Kimi K2 report that this course is learning to read has the same choice in it. Its optimizer, a
version of Muon, takes a table $$\mathbf{X}$$ of planned changes to the weights and computes
$$\mathbf{X}\mathbf{X}^\top\mathbf{X}$$ several times in a row. Lesson 12 explains what for, and the price we can
count today.

The largest tables in a layer of Qwen3-0.6B are 3,072 × 1,024. For such a table
$$\mathbf{X}(\mathbf{X}^\top\mathbf{X})$$ is three times cheaper than $$(\mathbf{X}\mathbf{X}^\top)\mathbf{X}$$, and the
[published code of Muon](https://kellerjordan.github.io/posts/muon/) takes care to build the smaller of the two
tables in the middle.

## 8. Strassen's algorithm on a real processor

Brackets change the order of the products and leave the products alone. Strassen got inside the product itself. For
two tables of 2 × 2 the school method makes 8 multiplications, and he found a way to make 7, by adding and
subtracting some of the numbers first:

<img class="tfs-figure tfs-light" src="/assets/posts/math/02/strassen-light.png" width="760" alt="Strassen&#x27;s seven products on the example (1, 2; 3, 4) times (5, 6; 7, 8), one product per column. In every column an amber board shows which cells of the first table are added or subtracted, a teal board shows the same for the second table, then come the two sums and their product, and a rose board shows to which cells of the answer the product is added or subtracted. The products are 65, 35, −2, 8, 24, 22 and −30, and the answer is (19, 22; 43, 50)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/02/strassen-dark.png" width="760" alt="Strassen&#x27;s seven products on the example (1, 2; 3, 4) times (5, 6; 7, 8), one product per column. In every column an amber board shows which cells of the first table are added or subtracted, a teal board shows the same for the second table, then come the two sums and their product, and a rose board shows to which cells of the answer the product is added or subtracted. The products are 65, 35, −2, 8, 24, 22 and −30, and the answer is (19, 22; 43, 50)" loading="lazy">

Take product 1. From the first table add the cells 1 and 4, from the second the cells 5 and 8, and multiply: $$5
\cdot 13 = 65$$. The rose board says where the result goes, to the upper left and the lower right cell of the answer.
The upper left cell collects four products in this way, $$65 + 8 - 24 - 30 = 19$$. The school method gives the same,
$$1 \cdot 5 + 2 \cdot 7 = 19$$.

One multiplication saved, and 18 additions to pay for it, where the school method has 4. For two tables of 2 × 2
this is a ridiculous deal.

It becomes a good one when the four "numbers" of each table are tables themselves. Cut a 4 × 4 table into four
blocks of 2 × 2. Strassen's scheme makes 7 products of blocks, and each of them takes 7 multiplications by the same
scheme, 49 in all.

This works because the scheme never swaps the two factors of a product. With blocks a swap would change the answer, as the house of section 3 has shown.

A scheme with 48 multiplications has existed since 1968, but it swaps factors, so it can't be repeated on blocks<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Winograd, S. (1968). A new algorithm for inner product. IEEE Transactions on Computers, C-17(7), 693–694.">6</a>]</sup>. AlphaEvolve's scheme can, and this is why its 48 counts as a record.

The larger the tables, the more times you can cut them, and on paper you save more with every cut. Let's cut once
and look at the clock.

```python
def strassen(A, B):
    n = len(A) // 2
    a, b, c, d = A[:n, :n], A[:n, n:], A[n:, :n], A[n:, n:]
    e, f, g, h = B[:n, :n], B[:n, n:], B[n:, :n], B[n:, n:]
    p1 = (a + d) @ (e + h)
    p2 = (c + d) @ e
    p3 = a @ (f - h)
    p4 = d @ (g - e)
    p5 = (a + b) @ h
    p6 = (c - a) @ (e + f)
    p7 = (b - d) @ (g + h)
    top = torch.cat([p1 + p4 - p5 + p7, p3 + p5], dim=1)
    bottom = torch.cat([p2 + p4, p1 - p2 + p3 + p6], dim=1)
    return torch.cat([top, bottom])


print(strassen(torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])).tolist())
rows = []
for n in [256, 512] if SMOKE else [1024, 2048, 4096]:
    A, B = torch.randn(2, n, n)
    usual, _ = fastest(torch.matmul, A, B)
    clever, _ = fastest(strassen, A, B)
    rows.append([n, f"{usual:.3f} s", f"{clever:.3f} s", clever / usual])
table(pd.DataFrame(rows, columns=["rows", "usual", "Strassen", "ratio"]))
```

<pre class="tfs-printed" markdown="0"><code>[[19, 22], [43, 50]]</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">usual</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Strassen</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ratio</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.002 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.003 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.017 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.020 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.151 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr></tbody></table></div>

On my laptop Strassen's method loses on small tables and is about level with the usual one at 4,096 rows. The
largest table in a layer of Qwen3-0.6B has 3,072, so the laptop loses nothing by multiplying the way they teach it
at school.

One cut saves an eighth of the multiplications, and the extra additions of whole blocks eat the gain. Multiplying two blocks with $$n$$ rows takes $$n^3$$ multiplications and adding them takes $$n^2$$ additions, so for very large blocks the additions stop mattering.

With a thousand or two rows they still matter, because each of them has to bring two blocks from memory, and a processor spends more time waiting for memory than doing sums.

Specialists can squeeze something out of it. Jianyu Huang, Chenhan Yu and Robert van de Geijn rewrote the innermost
code of matrix multiplication for a GPU so that Strassen's additions happen along the way. One cut made it up to 11%
faster, starting from about 1,500 rows, and two cuts up to 19%, starting from 7,680<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Huang, J., Yu, C. D., &amp; van de Geijn, R. A. (2018). Implementing Strassen&#x27;s algorithm with CUTLASS on NVIDIA Volta GPUs. arXiv:1808.07984.">7</a>]</sup>.

So the saving exists. It is a tenth or a fifth, and it goes to people who are ready to rewrite the lowest level of
the code. The brackets of section 7 cost us two characters.

## 9. Checking AlphaEvolve with one line of einsum

None of this makes the 48 less beautiful. When a machine says it has saved a multiplication that people had been
looking for since 1969, I want to check it with my own hands.

Look at Strassen's picture once more. It says which numbers of the first table go into each of the seven products,
which numbers of the second, and where the products end up. So the whole algorithm is three tables of plus ones,
minus ones and zeros, with 4 rows for the four cells and 7 columns for the seven products. Papers call them
$$\mathbf{U}$$, $$\mathbf{V}$$ and $$\mathbf{W}$$, and here these letters have nothing to do with viewers, values or
weights.

AlphaEvolve searched for three such tables with 16 rows, for the 16 cells of a 4 × 4 table, and as few columns as possible. It began with a simple program that looks for them.

A language model, Gemini, kept rewriting the program, and the versions that found tables with fewer columns were kept and rewritten again. DeepMind has [published the result](https://github.com/google-deepmind/alphaevolve_results), so we can load it.

```python
SOURCE = ("https://raw.githubusercontent.com/google-deepmind/alphaevolve_results/"
          "4226acbf237ff9ad10ba7673a2af127a2d8a5971/mathematical_results.ipynb")
notebook = json.load(urllib.request.urlopen(SOURCE))
cells = ["".join(cell["source"]) for cell in notebook["cells"]]
numbers = next(cell for cell in cells if "decomposition_444 = " in cell).split(" = ", 1)[1]
numbers = numbers.replace("np.array(", "(").replace("dtype=np.complex64", "")
found = ast.literal_eval(numbers)  # it reads numbers and runs no code
alpha = [np.array(one[0]) for one in found]

strassen_tables = [
    np.array([[1, 0, 1, 0, 1, -1, 0], [0, 0, 0, 0, 1, 0, 1],
              [0, 1, 0, 0, 0, 1, 0], [1, 1, 0, 1, 0, 0, -1]]),
    np.array([[1, 1, 0, -1, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0],
              [0, 0, 0, 1, 0, 0, 1], [1, 0, -1, 0, 1, 0, 1]]),
    np.array([[1, 0, 0, 1, -1, 0, 1], [0, 0, 1, 0, 1, 0, 0],
              [0, 1, 0, 1, 0, 0, 0], [1, -1, 1, 0, 0, 1, 0]]),
]
print("Strassen:   ", [one.shape for one in strassen_tables])
print("AlphaEvolve:", [one.shape for one in alpha])
```

<pre class="tfs-printed" markdown="0"><code>Strassen:    [(4, 7), (4, 7), (4, 7)]
AlphaEvolve: [(16, 48), (16, 48), (16, 48)]</code></pre>

You could multiply a few random tables with it and see that the answers are right. This would prove that it is right
for a few random tables. We want all of them at once.

Any method of multiplying tables is described by which cells are multiplied and which cell of the answer gets the
result. In the school method cell $$(i, j)$$ of the first table meets cell $$(j, k)$$ of the second, and the product
goes to cell $$(i, k)$$ of the answer.

Write this down as a tensor with three sides: the cells of the first table, the cells of the second and the cells of
the answer. Put a 1 where the school method makes a product and a 0 everywhere else. For 2 × 2 tables the tensor has
$$4 \cdot 4 \cdot 4 = 64$$ cells, and eight of them hold a 1, one for each multiplication.

Now take an algorithm with three tables. Its product number $$r$$ takes cell $$a$$ of the first table with the weight
$$U_{ar}$$, cell $$b$$ of the second with the weight $$V_{br}$$, and sends the result to cell $$c$$ of the answer with the
weight $$W_{cr}$$. Altogether the pair of cells $$a$$ and $$b$$ reaches cell $$c$$ with this weight:

$$\sum_{r} U_{ar}\, V_{br}\, W_{cr}$$

If this number is 1 for the eight triples of the school method and 0 for all others, the algorithm gives the same
answer as the school method for any two tables. In einsum the check is one string, `ar,br,cr->abc`.

```python
def usual_method(n):
    tensor = np.zeros((n * n, n * n, n * n))
    for i, j, k in itertools.product(range(n), repeat=3):
        tensor[i * n + j, j * n + k, i * n + k] = 1
    return tensor


# DeepMind lists the cells of the answer column by column, we go row by row
alpha[2] = alpha[2].reshape(4, 4, -1).transpose(1, 0, 2).reshape(16, -1)
for name, n, (U, V, W) in [("Strassen", 2, strassen_tables), ("AlphaEvolve", 4, alpha)]:
    built = np.einsum("ar,br,cr->abc", U, V, W)
    wrong = (built != usual_method(n)).sum()
    print(f"{name}: {U.shape[1]} multiplications replace {int(usual_method(n).sum())}, "
          f"{wrong} wrong cells out of {built.size:,}")
```

<pre class="tfs-printed" markdown="0"><code>Strassen: 7 multiplications replace 8, 0 wrong cells out of 64
AlphaEvolve: 48 multiplications replace 64, 0 wrong cells out of 4,096</code></pre>

There isn't a single wrong cell among the 4,096. All the weights are built from halves, which a computer adds
without rounding. So the check is exact, and the 48 multiplications are right for any two tables.

The weights are $$\frac12$$, $$\frac12 i$$ and sums of the two, with a plus or a minus, where $$i$$ is the square root of
−1. They don't count as multiplications, since halving a large block costs no more than adding two.

There is a catch, though. With $$i$$ inside, the 48 products are products of complex numbers, and each of them costs
at least three ordinary ones. For tables of ordinary numbers that makes at least 144 multiplications, against the school
method's 64. A month after the announcement Jean-Guillaume Dumas, Clément Pernet and Alexandre
Sedoglavic published a version [without $$i$$](https://arxiv.org/abs/2506.13242), also with 48.

Strassen's seven products can be learned by heart in an evening. Here are AlphaEvolve's 48, drawn in the same way but without the weights. Every group of three squares is one multiplication: which cells it takes from the first table, which from the second, and where the product goes.

In the first group the first two columns of the first table meet the first column of the second, and the product goes to columns 1, 2 and 4 of the answer. I wouldn't try to memorise the rest.

```python
fig, ax = plt.subplots(figsize=(9.5, 5))
colors = [COLORS["data"], COLORS["enc"], COLORS["dec"]]
for board, (one, color) in enumerate(zip(alpha, colors)):
    cell, product = np.nonzero(np.ones_like(one))
    x = 18 * (product % 6) + 5 * board + cell % 4
    y = 6.5 * (product // 6) + cell // 4
    used = one[cell, product] != 0
    ax.scatter(x[~used], y[~used], s=18, marker="s", color=COLORS["line"], lw=0)
    ax.scatter(x[used], y[used], s=18, marker="s", color=color, lw=0)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.axis("off")
ax.set_title("The 48 multiplications found by AlphaEvolve")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/02/output-02.png" alt="The 48 multiplications found by AlphaEvolve" loading="lazy">

The same announcement had a second result. The agent was asked to speed up the matrix multiplication that Google uses to train Gemini. This time it left the formula alone, all $$n^3$$ multiplications of it, and found a better way to cut large tables into pieces that fit the chip.

The operation became 23% faster, and the training of Gemini 1% shorter<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131. Data: alphaevolveresults, CC BY 4.0.">8</a>]</sup>. So when AlphaEvolve had to earn its keep, it too went and changed the order of the work.

You can do the same this week. Find three tables multiplied in a row in your own code, look at the largest one that
gets built on the way, and ask whether anybody needs it.

In lesson 3 we go back to the table of weekdays. It moves every day one step forward, and after seven steps Monday
is Monday again. In geometry a movement like that is a turn, and we'll look for the circle it turns on inside a
language model.

## References

1. {:#ref-1} Cayley, A. (1858). [A memoir on the theory of matrices](https://doi.org/10.1098/rstl.1858.0002). *Philosophical Transactions of the Royal Society of London*, 148, 17–37. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Gould, R., Ong, E., Ogden, G., & Conmy, A. (2023). [Successor heads: recurring, interpretable attention heads in the wild](https://arxiv.org/abs/2312.09230). arXiv:2312.09230. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Einstein, A. (1916). [Die Grundlage der allgemeinen Relativitätstheorie](https://doi.org/10.1002/andp.19163540702). *Annalen der Physik*, 354(7), 769–822. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). arXiv:2305.13245. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). *ICML 2020*. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Winograd, S. (1968). [A new algorithm for inner product](https://doi.org/10.1109/TC.1968.227420). *IEEE Transactions on Computers*, C-17(7), 693–694. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Huang, J., Yu, C. D., & van de Geijn, R. A. (2018). [Implementing Strassen's algorithm with CUTLASS on NVIDIA Volta GPUs](https://arxiv.org/abs/1808.07984). arXiv:1808.07984. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). [AlphaEvolve: a coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131). arXiv:2506.13131. Data: [alphaevolve_results](https://github.com/google-deepmind/alphaevolve_results), CC BY 4.0. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Strassen, V. (1969). [Gaussian elimination is not optimal](https://doi.org/10.1007/BF02165411). *Numerische Mathematik*, 13(4), 354–356.
10. {:#ref-10} Dumas, J.-G., Pernet, C., & Sedoglavic, A. (2025). [A non-commutative algorithm for multiplying 4 × 4 matrices using 48 non-complex multiplications](https://arxiv.org/abs/2506.13242). arXiv:2506.13242.
11. {:#ref-11} Yang, A., Li, A., Yang, B., et al. (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. Weights: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
12. {:#ref-12} Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
13. {:#ref-13} Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv:2510.26692.
14. {:#ref-14} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
15. {:#ref-15} Jordan, K., Jin, Y., Boza, V., et al. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
16. {:#ref-16} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Weights: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}





{% endraw %}
