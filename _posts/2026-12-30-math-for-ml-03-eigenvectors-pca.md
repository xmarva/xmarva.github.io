---
layout: post
title: "Eigenvectors, PCA and the ring of weekdays inside a language model"
date: 2026-12-30 09:03:00
description: "How PCA finds the widest view of 768 numbers, why random data draws pretty curves too, and what GPT-2 answers when you turn its ring of weekdays."
tags: [math-for-ml, linear-algebra, eigenvectors, pca, covariance, power-method, gpt-2, interpretability]
categories: machine-learning
thumbnail: /assets/posts/math/03/cover.png
og_image: https://modelsofmind.com/assets/posts/math/03/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Math for modern machine learning</strong> · lesson 3 of 21 · <a href="/teaching/math-for-machine-learning/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/math-for-ml-03-eigenvectors-and-pca">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/math-for-machine-learning/blob/main/notebooks/colab/m03_eigenvectors_pca.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/math-for-machine-learning">code on GitHub</a></p>

Draw a bicycle. The back of a receipt will do, nobody is going to hang it in a museum.

You drew it from the side, didn't you? Nobody asked you to. From the front a bicycle is a narrow stripe with handlebars, from above it is a longer stripe, and from the side there are two wheels, a frame and a saddle, and anybody can see what it is.

Without giving it a thought, you turned the bicycle so that as much of it as possible got into the picture.

Now look at the chain on your drawing. In 2006 the psychologist Rebecca Lawson of the University of Liverpool asked people how a bicycle is built.

More than a third of those who don't cycle thought that the chain runs round both wheels<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Lawson, R. (2006). The science of cycology: failures to understand how everyday objects work. Memory &amp; Cognition, 34(8), 1667–1675.">1</a>]</sup>. On paper such a bicycle looks perfectly well. You just can't steer it, because the chain won't let the front wheel turn to the side.

So there are two questions to ask about a drawing, from which side it was made and whether the thing would go. In
this lesson we ask both about something nobody has ever seen.

GPT-2, a small language model from 2019, keeps the word <code markdown="0">&nbsp;Monday</code> as a list of 768 numbers. A thing with 768 dimensions has a great many sides, and from almost every one of them the seven days of the week look like a heap.

From one side they stand in a ring, in the order of the calendar, and after Sunday comes Monday again.

This side is found by *principal component analysis*, or PCA, and PCA stands on *eigenvectors*. It goes about it the way you did with your receipt and looks for the side from which the thing is widest.

It has the same weakness as well. A good view shows how a thing looks and tells you nothing about whether it would go.

First we'll find the ring. Then we'll get suspicious, because PCA draws beautiful curves out of random numbers too, and you'll see one that puts the days in the right order every single time without knowing that days exist.

And in the end we get on the bicycle and turn the pedals. We turn the ring inside the running model and see whether its answer to "Today is Monday. Tomorrow is" turns with it.

On the way there will be four weeks of coffee, the method with which Google ranked its first web pages, and a pile
of old newspapers in which the same ring has been lying all along, with no neural network anywhere near it.

**What you need**: some Python, the dot product from [lesson 1](https://modelsofmind.com/blog/2026/math-for-ml-01-dot-products/) and the matrix as a map from [lesson 2](https://modelsofmind.com/blog/2026/math-for-ml-02-matrix-multiplication/). The notebook runs on a CPU in a minute or two and downloads GPT-2 and a collection of news, about 0.6 GB together.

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
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)  # we only read the model, nothing is trained
SMOKE = env.smoke()  # a quick check runs the lesson on less data; you run it in full
```

## 1. What a covariance matrix tells you

Let's start with something smaller than a language model, four weeks of a working life. For every week write down
two numbers, how many cups of coffee a day and how many deadlines: (5, 4), (4, 5), (2, 1) and (1, 2).

An average week has 3 cups and 3 deadlines. Subtract it, the way a photographer first points the camera at the
middle of the group. Now every week is described by how far it is from the average:

$$\mathbf{X} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \\ -1 & -2 \\ -2 & -1 \end{pmatrix}$$

In the first week there were 2 cups more than usual and 1 deadline more. The last two were quiet ones, on both
counts.

We would like to describe a week by one number in place of two and lose as little as we can.

In the language of lesson 1 this means choosing a direction, an arrow $$\mathbf{u}$$ of length 1, and letting every point cast a shadow on the line along it. The shadow of a point $$\mathbf{x}$$ is the dot product $$\mathbf{x} \cdot \mathbf{u}$$.

The further apart the shadows fall, the easier it is to tell one week from another. To measure how far, square the
shadows and take the average. This number is called the *variance*, and I'll also call it the spread.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/shadows-light.png" width="760" alt="The same four weeks as points on a plane of coffee and deadlines, looked at along three directions. Along coffee alone the shadows of the points are 2, 1, −1 and −2, and the average of their squares is 2.5. Along both together, the direction (1, 1), the shadows are 2.12, 2.12, −2.12 and −2.12, and the spread is 4.5. Along one against the other, (1, −1), the shadows are 0.71 and −0.71, and the spread is 0.5" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/shadows-dark.png" width="760" alt="The same four weeks as points on a plane of coffee and deadlines, looked at along three directions. Along coffee alone the shadows of the points are 2, 1, −1 and −2, and the average of their squares is 2.5. Along both together, the direction (1, 1), the shadows are 2.12, 2.12, −2.12 and −2.12, and the spread is 4.5. Along one against the other, (1, −1), the shadows are 0.71 and −0.71, and the spread is 0.5" loading="lazy">

Look along coffee alone, $$\mathbf{u} = (1, 0)$$. The shadows are 2, 1, −1 and −2, and the spread is
$$(4 + 1 + 1 + 4)/4 = 2.5$$. Deadlines alone give 2.5 as well.

Now look along both together, $$\mathbf{u} = (1, 1)/\sqrt2$$, where the root only makes the length 1. The spread is
4.5. And along one against the other, $$(1, -1)/\sqrt2$$, the four weeks nearly run into each other, with a spread of
0.5.

Why squares? Because Pythagoras works with them. The squared distance of a point from the middle is the sum of its squared shadows on two perpendicular lines.

So the spreads along two perpendicular directions always add up to the same total, $$2.5 + 2.5 = 4.5 + 0.5 = 5$$, and it makes sense to speak of shares.

The direction $$(1, 1)$$ holds 4.5 out of 5, which is 90% of everything that tells these weeks apart. It is easy to give it a name, too: how hard the week was.

Trying directions one at a time gets boring, so let's do the sum once for all of them. The shadows of all the points
are the product $$\mathbf{X}\mathbf{u}$$. The average of their squares is this column times itself, divided by the
number of points $$n$$:

$$\text{spread}(\mathbf{u}) = \frac{1}{n}\,(\mathbf{X}\mathbf{u})^\top(\mathbf{X}\mathbf{u}) = \mathbf{u}^\top \Big(\frac{1}{n}\,\mathbf{X}^\top\mathbf{X}\Big)\, \mathbf{u} = \mathbf{u}^\top \mathbf{C}\, \mathbf{u}$$

All we did was move the brackets, as in lesson 2. The points have gathered in the middle, in a table $$\mathbf{C}$$
that has no $$\mathbf{u}$$ in it. It is called the *covariance matrix*. For our weeks

$$\mathbf{C} = \frac{1}{4}\,\mathbf{X}^\top\mathbf{X} = \begin{pmatrix} 2.5 & 2 \\ 2 & 2.5 \end{pmatrix}$$

On the diagonal are the spreads of coffee and of deadlines. The 2 beside them is the average product of the two, and it says that they go up and down together.

It stands in both corners, because coffee times deadlines is the same as deadlines times coffee. A table that stays the same when its rows become columns is called *symmetric*. Remember this word, the next section rests on it.

Now the table answers for any direction at once. For $$(1, 1)/\sqrt2$$ it gives $$\frac12 (2.5 + 2 + 2 + 2.5) = 4.5$$,
the same as the shadows did.

```python
X = torch.tensor([[2.0, 1], [1, 2], [-1, -2], [-2, -1]])  # weeks minus the average
C = X.T @ X / len(X)
print(C)

rows = []
for name, direction in [("coffee alone", [1.0, 0]), ("deadlines alone", [0, 1.0]),
                        ("both together", [1.0, 1]), ("one against the other", [1.0, -1])]:
    u = torch.tensor(direction)
    u = u / u.norm()
    shadows = X @ u
    rows.append([name, ", ".join(f"{s:.2f}" for s in shadows.tolist()),
                 (shadows**2).mean().item(), (u @ C @ u).item()])
table(pd.DataFrame(rows, columns=["direction", "four shadows", "average of their squares",
                                  "uᵀCu"]), digits=2)
```

<pre class="tfs-printed" markdown="0"><code>tensor([[2.5000, 2.0000],
        [2.0000, 2.5000]])</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">direction</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">four shadows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">average of their squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">uᵀCu</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">coffee alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.00, 1.00, -1.00, -2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">deadlines alone</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.00, 2.00, -2.00, -1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">both together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.12, 2.12, -2.12, -2.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one against the other</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.71, -0.71, 0.71, -0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td></tr></tbody></table></div>

## 2. Eigenvectors are the directions a matrix doesn't turn

In lesson 2 a table was a map, a rule that moves every point of the plane. Let's see where the map $$\mathbf{C}$$
sends arrows.

The arrow of pure coffee, $$(1, 0)$$, lands on $$(2.5, 2)$$. It has been turned by 39° towards the deadlines.

The arrow of pure deadlines gets turned towards the coffee. Take nearly any arrow you like, and $$\mathbf{C}$$ will turn it.

But $$(1, 1)$$ lands on $$(4.5, 4.5)$$. The arrow is 4.5 times as long, and it points where it pointed before. And
$$(1, -1)$$ lands on $$(0.5, -0.5)$$, half as long and in the same direction.

A direction that a matrix doesn't turn is called its *eigenvector*, and the number by which its length is multiplied
is the *eigenvalue*, written as $$\lambda$$:

$$\mathbf{C}\mathbf{u} = \lambda \mathbf{u}$$

The word is half German. *Eigen* means "own", and it came to us with a paper by David Hilbert in 1904 <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Miller, J. Earliest known uses of some of the words of mathematics. MacTutor, University of St Andrews.">2</a>]</sup>. So the eigenvectors are the matrix's own directions.

(A negative $$\lambda$$ would turn the arrow back to front and leave it on its line. A covariance matrix has no negative ones, as you'll see in a moment.)

<figure class="tfs-play tfs-widest" markdown="0">
<p class="tfs-play-title">Look at the four weeks from any direction</p>
<div class="tfs-widest-planes">
<svg viewBox="-128 -122 256 244" role="img" aria-label="Four weeks as points, their shadows on a line, the direction of the line and the place where the matrix sends it"><path class="axis" d="M-124 0H124M0 -118V118"/><text x="124" y="-6" text-anchor="end">coffee</text><text x="-6" y="-108" text-anchor="end">deadlines</text><path class="line"/><path class="drops"/><g class="weeks"></g><g class="feet"></g><path class="cu"/><path class="u"/></svg>
<svg viewBox="-34 -8 250 208" role="img" aria-label="The spread of the shadows for every direction, a wave with its top at 45 degrees and its bottom at 135"><path class="axis" d="M0 0V160H208"/><text x="-6" y="24" text-anchor="end">4.5</text><text x="-6" y="150" text-anchor="end">0.5</text><text x="0" y="178" text-anchor="middle">0°</text><text x="52" y="178" text-anchor="middle">45°</text><text x="156" y="178" text-anchor="middle">135°</text><text x="104" y="196" text-anchor="middle">direction</text><text x="8" y="6">spread</text><path class="curve"/><circle class="now" r="5.5"/></svg>
</div>
<dl><div class="hot"><dt>spread of the shadows</dt><dd class="spread">2.50</dd></div><div><dt>rose arrow, times as long</dt><dd class="long">3.20</dd></div><div><dt>angle between the arrows</dt><dd class="angle">39°</dd></div></dl>
<label><span>direction <b class="by">0°</b></span><input type="range" min="0" max="180" step="1" value="0" aria-label="Direction to look along"></label>
<figcaption>Amber points are weeks, teal ones are their shadows. The teal arrow is the direction, the rose arrow shows where the matrix sends it. At 45° and at 135° the arrows fall on one line, and the length is multiplied by exactly the spread.</figcaption>
<script>
(function () {
  var root = document.currentScript.parentNode;
  var pick = function (name) { return root.querySelector(name); };
  var slider = pick("input"), unit = 34, weeks = [[2, 1], [1, 2], [-1, -2], [-2, -1]];
  function dots(place, name) {
    return weeks.map(function () {
      var dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("class", name); dot.setAttribute("r", name === "week" ? 5.5 : 4);
      place.appendChild(dot);
      return dot;
    });
  }
  var points = dots(pick(".weeks"), "week"), feet = dots(pick(".feet"), "foot");
  weeks.forEach(function (week, i) { points[i].setAttribute("cx", week[0] * unit); points[i].setAttribute("cy", -week[1] * unit); });
  function arrow(x, y) {
    var tx = x * unit, ty = -y * unit, size = Math.sqrt(tx * tx + ty * ty), ux = tx / size, uy = ty / size, head = Math.min(9, size * 0.6);
    var bx = tx - ux * head, by = ty - uy * head;
    return "M0 0L" + bx + " " + by + "M" + tx + " " + ty + "L" + (bx - uy * head / 2) + " " + (by + ux * head / 2) + "L" + (bx + uy * head / 2) + " " + (by - ux * head / 2) + "Z";
  }
  function spread(t) { return 2.5 + 2 * Math.sin(2 * t); }
  function spot(t) { return [t / Math.PI * 208, 160 - spread(t) * 31]; }
  var wave = [];
  for (var k = 0; k <= 90; k++) wave.push(spot(k * Math.PI / 90).join(" "));
  pick(".curve").setAttribute("d", "M" + wave.join("L"));
  function draw() {
    var t = slider.value * Math.PI / 180, x = Math.cos(t), y = Math.sin(t), cx = 2.5 * x + 2 * y, cy = 2 * x + 2.5 * y;
    var size = Math.sqrt(cx * cx + cy * cy), gap = Math.acos(Math.min(1, (x * cx + y * cy) / size)) * 180 / Math.PI, drops = "";
    pick(".line").setAttribute("d", "M" + -116 * x + " " + 116 * y + "L" + 116 * x + " " + -116 * y);
    weeks.forEach(function (week, i) {
      var shadow = (week[0] * x + week[1] * y) * unit;
      feet[i].setAttribute("cx", shadow * x); feet[i].setAttribute("cy", -shadow * y);
      drops += "M" + week[0] * unit + " " + -week[1] * unit + "L" + shadow * x + " " + -shadow * y;
    });
    pick(".drops").setAttribute("d", drops);
    pick(".u").setAttribute("d", arrow(x, y));
    pick(".cu").setAttribute("d", arrow(cx, cy));
    var top = pick(size < 1 ? ".cu" : ".u");
    if (top.nextSibling) top.parentNode.appendChild(top);
    pick(".now").setAttribute("cx", spot(t)[0]); pick(".now").setAttribute("cy", spot(t)[1]);
    pick(".spread").textContent = spread(t).toFixed(2);
    pick(".long").textContent = size.toFixed(2);
    pick(".angle").textContent = Math.round(gap) + "°";
    pick(".by").textContent = slider.value + "°";
  }
  slider.addEventListener("input", draw);
  draw();
})();
</script>
</figure>
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/arrows-light.png" width="760" alt="Two panels with arrows of length 1 and the places where the matrix (2.5, 2; 2, 2.5) sends them. On the left the arrow (1, 0) lands on (2.5, 2) and the arrow (0, 1) lands on (2, 2.5), and both have been turned. On the right the arrow along (1, 1) becomes 4.5 times as long and the arrow along (1, −1) half as long, and neither has been turned. The ends of all arrows of length 1 make a circle, and the matrix makes a long narrow ellipse of it" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/arrows-dark.png" width="760" alt="Two panels with arrows of length 1 and the places where the matrix (2.5, 2; 2, 2.5) sends them. On the left the arrow (1, 0) lands on (2.5, 2) and the arrow (0, 1) lands on (2, 2.5), and both have been turned. On the right the arrow along (1, 1) becomes 4.5 times as long and the arrow along (1, −1) half as long, and neither has been turned. The ends of all arrows of length 1 make a circle, and the matrix makes a long narrow ellipse of it" loading="lazy"></noscript>

Teal arrows are directions you look along, and rose ones show where $$\mathbf{C}$$ sends them. The two fall on one line at $$(1, 1)$$ and at $$(1, -1)$$.

These are the widest and the narrowest view, and the length is multiplied by 4.5 and 0.5, the same numbers as the spreads. It always comes out this way, and three short steps show why.

First, the length. If $$\mathbf{u}$$ is an eigenvector of length 1, then the spread along it is
$$\mathbf{u}^\top \mathbf{C}\mathbf{u} = \lambda\, \mathbf{u}^\top \mathbf{u} = \lambda$$. The eigenvalue is the
spread, and an average of squares is never below zero.

Second, the widest direction has to be an eigenvector. Suppose you've found the widest $$\mathbf{u}$$, and
$$\mathbf{C}$$ still turns it. Then a part of $$\mathbf{C}\mathbf{u}$$ points sideways. Call the direction of this part
$$\mathbf{w}$$, an arrow of length 1 perpendicular to $$\mathbf{u}$$. Tilt your view from $$\mathbf{u}$$ towards
$$\mathbf{w}$$ by a small angle $$t$$. The tilted arrow is $$\cos t\,\mathbf{u} + \sin t\,\mathbf{w}$$. Put it into
$$\mathbf{u}^\top\mathbf{C}\mathbf{u}$$ in place of $$\mathbf{u}$$, multiply out, and the spread is

$$\cos^2 t \;\, \mathbf{u}^\top\mathbf{C}\mathbf{u} \;+\; 2 \sin t \cos t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{u} \;+\; \sin^2 t \;\, \mathbf{w}^\top\mathbf{C}\mathbf{w}$$

Take $$t = 0.01$$. The first factor has gone down from 1 to 0.9999 and the last one has grown from 0 to 0.0001, while
the one in the middle is already 0.02. It stands beside $$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, the length of the
sideways part, which is greater than zero. So a small enough tilt makes the view wider. But $$\mathbf{u}$$ was
supposed to be the widest already. So there can't be any sideways part, and $$\mathbf{C}\mathbf{u}$$ points along
$$\mathbf{u}$$.

The 2 in the middle is where symmetry comes in. There were two terms, $$\mathbf{u}^\top\mathbf{C}\mathbf{w}$$ and
$$\mathbf{w}^\top\mathbf{C}\mathbf{u}$$, and for a symmetric table they are equal.

Third, the next best view. Look for it among the directions perpendicular to the first. If $$\mathbf{w}$$ is
perpendicular to $$\mathbf{u}$$, then so is $$\mathbf{C}\mathbf{w}$$, because
$$\mathbf{u}^\top\mathbf{C}\mathbf{w} = (\mathbf{C}\mathbf{u})^\top\mathbf{w} = \lambda\, \mathbf{u}^\top\mathbf{w} = 0$$.
The map never leads out of these directions, so the whole argument can be repeated among them, and then once more,
until the directions run out.

With $$d$$ columns you get $$d$$ directions, all perpendicular to each other, all eigenvectors, sorted from the widest
view to the narrowest. This is true for every symmetric matrix and is called the *spectral theorem*. Augustin-Louis
Cauchy proved it in the 1820s<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: O&#x27;Connor, J. J., &amp; Robertson, E. F. Matrices and determinants. MacTutor, University of St Andrews.">3</a>]</sup>.

A matrix that isn't symmetric promises nothing of the kind. The quarter turn $$\mathbf{R}$$ from lesson 2 turns every
arrow in the plane by 90°, so it has no direction of its own there.

PCA is all of this applied to data. Subtract the average, find the eigenvectors of the covariance matrix, keep the two or three with the largest eigenvalues, and look at the shadows of the points on them.

The directions are called *principal components*. I'll call them views, since this is what they are for us.

Two views make a photograph. The shadow on the first says how far to the right to put a point, the shadow on the second how far up.

Your bicycle was drawn this way. Its widest direction runs along the road and the second widest goes up, while the third, across the handlebars, didn't get into the picture.

Karl Pearson described the idea in 1901, when he was looking for the line and the plane that pass closest to a cloud
of points<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. Philosophical Magazine, 2(11), 559–572.">4</a>]</sup>. Harold Hotelling came to it again in 1933
and gave it the name we use<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. Journal of Educational Psychology, 24(6), 417–441, and 24(7), 498–520.">5</a>]</sup>.

## 3. How the power method finds an eigenvector

In a plane you can find the widest direction by eye. In 768 dimensions you wouldn't know where to begin.

Luckily it doesn't matter where you begin. Take any arrow and let the matrix work on it again and again.

Start with pure coffee, $$(1, 0)$$. It is half of $$(1, 1)$$ plus half of $$(1, -1)$$. The matrix multiplies the first
half by 4.5 and the second by 0.5, so after one step we are at
$$\frac12 \cdot 4.5 \cdot (1, 1) + \frac12 \cdot 0.5 \cdot (1, -1) = (2.5, 2)$$. After two steps we are at
$$(10.25, 10)$$, after three at $$(45.625, 45.5)$$.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/power-light.png" width="760" alt="The arrow (1, 0) multiplied by the matrix three times and cut back to the same length each time. At the start it is made of two equal parts, one along (1, 1) and one along (1, −1), and stands 45 degrees away from the answer. After one step the second part is 9 times smaller than the first and the arrow is 6.3 degrees away, after two steps 0.7 degrees, after three 0.08 degrees" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/power-dark.png" width="760" alt="The arrow (1, 0) multiplied by the matrix three times and cut back to the same length each time. At the start it is made of two equal parts, one along (1, 1) and one along (1, −1), and stands 45 degrees away from the answer. After one step the second part is 9 times smaller than the first and the arrow is 6.3 degrees away, after two steps 0.7 degrees, after three 0.08 degrees" loading="lazy">

At every step the unwanted half gets 9 times smaller compared with the other one, because $$4.5 / 0.5 = 9$$. After three steps the arrow is less than a tenth of a degree away from the answer.

Whatever you start with, the direction with the largest eigenvalue wins. (Only an arrow exactly along $$(1, -1)$$ would stay where it is, and a random one never lands exactly there.)

This is the *power method*. Left to itself, the arrow would soon be longer than the universe, so after every step we
cut it back to length 1.

In 1998 two graduate students at Stanford used it to find out which web pages matter. They wrote down which page links to which as one enormous table and multiplied by it until the numbers settled.

For 26 million pages this took a few hours on a single workstation, and the ranks of the pages were the main eigenvector of the table<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Brin, S., &amp; Page, L. (1998). The anatomy of a large-scale hypertextual Web search engine. Computer Networks and ISDN Systems, 30(1–7), 107–117.">6</a>]</sup>. They called their search engine Google.

We don't even have to build $$\mathbf{C}$$, which would have $$768 \times 768$$ cells for GPT-2. As in lesson 2, look at
the brackets: $$(\mathbf{X}^\top\mathbf{X})\mathbf{u}$$ needs the big table and
$$\mathbf{X}^\top(\mathbf{X}\mathbf{u})$$ doesn't. The division by $$n$$ can go too, because it changes only the length.

And the second view? Take away from every point its shadow on the first one and start again. In what is left, the
widest direction is the second eigenvector.

```python
def widest(X, steps=200):
    u = torch.randn(X.shape[1])
    for _ in range(steps):
        u = X.T @ (X @ u)
        u = u / u.norm()
    return u


def pca(X, k=2):
    X = X - X.mean(0)
    total = (X**2).sum()
    directions, shares = [], []
    for _ in range(k):
        u = widest(X)
        shadows = X @ u
        directions.append(u)
        shares.append(((shadows**2).sum() / total).item())
        X = X - torch.outer(shadows, u)  # what is left after this view
    return torch.stack(directions), shares


directions, shares = pca(X)
print("our directions:\n", directions)
print("their shares of the spread:", [round(s, 3) for s in shares])
found = torch.linalg.eigh(C).eigenvalues
print("eigenvalues from the library:", [round(v, 3) for v in found.tolist()])
```

<pre class="tfs-printed" markdown="0"><code>our directions:
 tensor([[ 0.7071,  0.7071],
        [ 0.7071, -0.7071]])
their shares of the spread: [0.9, 0.1]
eigenvalues from the library: [0.5, 4.5]</code></pre>

Our directions are $$(1, 1)$$ and $$(1, -1)$$, cut to length 1. They hold 0.9 and 0.1 of the spread, and the library
agrees with its 4.5 and 0.5.

The same trick is at work in Muon, the optimizer that trained Kimi K2, whose report this course is learning to read.

Muon too multiplies by the same table several times in a row. But at every step it mixes the result with what it had before, in shares chosen so that all the directions come out about equally strong. Lesson 12 explains what for.

## 4. PCA of 5,000 tokens in GPT-2

Now for the model. A [token](https://modelsofmind.com/glossary/token/), a word or a piece of a word, passes through
the 12 layers of GPT-2, and each layer leaves it with a new list of 768 numbers. We'll look in the middle, after
layer 6.

Let's first photograph a crowd. We take the first 5,000 tokens of the vocabulary, which begins with single
characters and goes on with the most frequent pieces of words, and show them to the model one by one.

In front of each we put the mark that separates texts. GPT-2 has a peculiarity here, the numbers for the very first
token of a text come out some 36 times larger than for the others. One such giant in the crowd, and PCA would show
you nothing except the giant.

```python
tok = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER = 6

N = 1_000 if SMOKE else 5_000
START = tok.eos_token_id  # the mark that separates texts
pairs = torch.stack([torch.full((N,), START), torch.arange(N)], dim=1)
crowd = torch.cat([gpt(part, output_hidden_states=True).hidden_states[LAYER][:, 1]
                   for part in pairs.split(500)])
print("tokens and numbers in each:", tuple(crowd.shape))
first = gpt(pairs[:1], output_hidden_states=True).hidden_states[LAYER][0, 0]
print(f"length of an average list: {crowd.norm(dim=1).mean():.0f}, "
      f"of the first one in a text: {first.norm():.0f}")

views, shares = pca(crowd)
places = (crowd - crowd.mean(0)) @ views.T
rows = []
for k in range(2):
    order = places[:, k].argsort().tolist()
    for end, ids in [("one end", order[:9]), ("other end", order[::-1][:9])]:
        names = "  ".join(tok.decode([i]).replace(" ", "␣") for i in ids)
        rows.append([k + 1, f"{shares[k]:.1%}", end, names])
table(pd.DataFrame(rows, columns=["view", "share of the spread", "where", "tokens"]))
```

<pre class="tfs-printed" markdown="0"><code>tokens and numbers in each: (5000, 768)
length of an average list: 83, of the first one in a text: 3029</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">view</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">where</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tokens</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣public  ␣custom  ␣limited  ␣private  ␣slow  ␣fast  ␣transport  ␣search  ␣starting</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ue  ech  ild  ict  omen  uth  ead  og  uf</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0  +  ␣|  |  ]  #  ␣*  ␣]  ␣+</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other end</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">␣scient  ␣charact  ␣histor  ␣indust  ␣conserv  ␣manufact  ␣sens  ␣differe  ␣wom</td></tr></tbody></table></div>

The mark ␣ stands for the space in front of a word, which is part of the token.

The widest view of five thousand tokens sorts them by how they are written. At one end are whole words with a space in front, at the other `ech` and `ild`, scraps from the middle of words.

In the second view there are digits and signs at one end. At the other are our acquaintances from lesson 1, front halves such as <code markdown="0">&nbsp;scient</code> and <code markdown="0">&nbsp;histor</code>, left over from *scientist* and *history*.

The days of the week are in this crowd too, and in this photograph all seven stand on the same spot. We'll measure
it in the next section. The two views keep less than a thousandth of what tells the days apart.

PCA chooses its views for whatever you feed it, and we fed it five thousand tokens. From the top row of a stadium
you see how the stands are filled, and seven friends in row 12 look like one spot. Feed it the seven days alone, and
it will look for the side from which the days differ most.

## 5. The ring of weekdays in GPT-2

So the other 4,993 tokens go home, and the seven days stay in front of the camera.

Put each of them into the same twelve sentences, "We met on Monday", "The shop is closed every Monday" and so on, take the list of numbers that the model has for the day after layer 6, and average it over the sentences.

The sentences are the same for all the days, so when we subtract the average day, most of what they added goes away. The months get the same treatment.

<figure class="tfs-play tfs-film" markdown="0">
<video class="tfs-light" src="/assets/posts/math/03/sides-film-en-light.mp4" poster="/assets/posts/math/03/sides-film-en-light.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="A bicycle seen from the front is a narrow stripe that holds 32 percent of its spread. It turns, the picture gets wider, and from the side it holds 99 percent and can be recognised. Then the seven days of the week in GPT-2, each a list of 768 numbers. From a random side they are a heap with 0.3 percent of the spread, and under a magnifying glass they stand in no order. They turn to the widest side, which holds 68 percent, and open into a ring in the order of the calendar, with Monday next to Sunday"></video>
<video class="tfs-dark" src="/assets/posts/math/03/sides-film-en-dark.mp4" poster="/assets/posts/math/03/sides-film-en-dark.webp" width="760" height="560" controls muted loop playsinline preload="none" aria-label="The same film in the colours of the dark theme"></video>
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
<noscript><img class="tfs-figure tfs-light" src="/assets/posts/math/03/sides-light.png" width="760" alt="Two rows of three views. Above, a bicycle seen from the front is a narrow stripe with handlebars, a little turned it gets wider, and from the side the wheels and the frame can be seen. Below, the seven days of the week in GPT-2 seen from two random sides are heaps without any order, and from the widest side they stand in a ring in the order of the calendar" loading="lazy"><img class="tfs-figure tfs-dark" src="/assets/posts/math/03/sides-dark.png" width="760" alt="Two rows of three views. Above, a bicycle seen from the front is a narrow stripe with handlebars, a little turned it gets wider, and from the side the wheels and the frame can be seen. Below, the seven days of the week in GPT-2 seen from two random sides are heaps without any order, and from the widest side they stand in a ring in the order of the calendar" loading="lazy"></noscript>

```python
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September "
          "October November December").split()
ON = ["We met on", "The shop is closed every", "It rained all day on",
      "The letter arrived on", "She was born on a", "I will call you on",
      "The train leaves on", "They got married last", "The report is due next",
      "He never works on", "The concert was moved to", "Nobody came on"]
IN = ["We met in", "The shop is closed every", "It rained all through",
      "The letter arrived in", "She was born in", "I will call you in",
      "The museum opens in", "They got married last", "The report is due next",
      "He never works in", "The concert was moved to", "Nobody came in"]


def average_vectors(words, beginnings):  # words × 13 depths × 768
    result = []
    for word in words:
        seen = []
        for beginning in beginnings:
            ids = tok(f"{beginning} {word}", return_tensors="pt").input_ids
            states = gpt(ids, output_hidden_states=True).hidden_states
            seen.append(torch.stack([state[0, -1] for state in states]))
        result.append(torch.stack(seen).mean(0))
    return torch.stack(result)


def in_order(places):  # do the points go round the middle in the order of the list?
    angles = torch.atan2(places[:, 1], places[:, 0])
    round_trip = angles.argsort().tolist()
    start = round_trip.index(0)
    round_trip = round_trip[start:] + round_trip[:start]
    n = len(places)
    return round_trip in (list(range(n)), [0] + list(range(n - 1, 0, -1)))


def draw_ring(ax, places, words, color, closed=True):
    line = torch.cat([places, places[:1]]) if closed else places
    ax.plot(line[:, 0], line[:, 1], color=COLORS["line"], lw=1.6, zorder=1)
    ax.scatter(places[:, 0], places[:, 1], s=46, color=COLORS[color], zorder=2)
    for word, (x, y) in zip(words, places.tolist()):
        size = math.hypot(x, y)
        ax.annotate(word[:3], (x, y), (16 * x / size, 16 * y / size), ha="center",
                    va="center", textcoords="offset points")
    ax.set_aspect("equal")
    ax.margins(0.16)
    ax.axis("off")


last_step = gpt.transformer.ln_f  # rescales the list after layer 12, let it wait
gpt.transformer.ln_f = torch.nn.Identity()
day_states, month_states = average_vectors(DAYS, ON), average_vectors(MONTHS, IN)
gpt.transformer.ln_f = last_step

fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2))
fig.suptitle("Days and months in GPT-2 from their widest side", x=0.02, ha="left")
for ax, words, states in [(axes[0], DAYS, day_states), (axes[1], MONTHS, month_states)]:
    points = states[:, LAYER]
    print(words[0], "…", words[-1], tuple(points.shape))
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    draw_ring(ax, places, words, "dec")
    ax.set_title(f"{sum(shares):.0%} of the spread, calendar order: "
                 f"{'yes' if in_order(places) else 'no'}")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Monday … Sunday (7, 768)
January … December (12, 768)</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/output-01.png" alt="Days and months in GPT-2 from their widest side" loading="lazy">

Go round the left picture and read the names. Monday, Tuesday, Wednesday, and so on to Sunday, and next to Sunday is Monday again.

PCA knew nothing about the calendar. It was given seven lists of numbers, and we wrote the names beside the points afterwards.

These two views hold 68% of everything by which the days differ. The ring is a little lopsided, and Saturday and
Sunday stand further out than the working days. The twelve months make a ring of their own, and nobody is out of
turn there either, although two views hold only 41% of their spread.

Now the other layers, and the promised number for the crowd.

```python
found = []
for depth in range(13):
    points = day_states[:, depth]
    views, _ = pca(points)
    found.append(in_order((points - points.mean(0)) @ views.T))
print("calendar order after 0, 1, … 12 layers:", *["yes" if ok else "no" for ok in found])
crowd_views, _ = pca(crowd)
days = day_states[:, LAYER] - day_states[:, LAYER].mean(0)
kept = ((days @ crowd_views.T) ** 2).sum() / (days**2).sum()
print(f"spread of the days in the two views of the crowd: {kept:.2%}")

tries = 50 if SMOKE else 1_000
lucky = sum(in_order(days @ torch.linalg.qr(torch.randn(768, 2)).Q) for _ in range(tries))
print(f"calendar order from a random side: {lucky} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>calendar order after 0, 1, … 12 layers: yes yes yes yes yes yes yes yes yes yes yes yes yes
spread of the days in the two views of the crowd: 0.06%
calendar order from a random side: 65 of 1,000</code></pre>

The ring is there before the first layer has done anything, in the table where the model looks up its tokens, and it
lives through all twelve layers.

And the photograph of the crowd keeps 0.06% of what tells the days apart. Random sides are poor as well.

Of a thousand, 65 show the days in the right order. Remember this number, in the next section we'll see how many it would be by pure luck.

Joshua Engels and colleagues found this ring in GPT-2 and Mistral 7B by another road, with a tool we'll get to in
lesson 20<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Engels, J., Michaud, E. J., Liao, I., Gurnee, W., &amp; Tegmark, M. (2025). Not all language model features are one-dimensionally linear. ICLR 2025.">7</a>]</sup>.

## 6. What PCA draws from random numbers

It is a beautiful picture, which makes this a good moment to become unpleasant.

Maybe we were just lucky. Seven points always stand somehow, and you can always go round them. How many ways are there to do it?

Start from Monday. The other six can follow in $$6! = 720$$ orders, and going round clockwise or the other way is the same ring, so there are 360 of them.

One is the calendar. So pure luck would have shown us the right order from about 3 random sides in a thousand.

We counted 65, so even a random side catches a little of the ring, and PCA found the side where it is widest. For the months there are $$11!/2$$, almost 20 million rings. GPT-2 got both right, so luck is out.

There is a second explanation, and it is much more cunning. Take a *random walk*. The first point is random, and every next one is the previous point plus a random step, all in 768 dimensions.

All it has is points that stand close to the one before. Write the names of the days on seven such points, in the order of the walk, and take a photograph.

```python
def look(points):
    views, shares = pca(points)
    places = (points - points.mean(0)) @ views.T
    steps = (points - points.roll(-1, 0)).norm(dim=1)  # the last leads back to the first
    return sum(shares), in_order(places), (steps[-1] / steps[:-1].mean()).item(), places


rows, pictures = [], []
for name, make in [("random points", lambda: torch.randn(7, 768)),
                   ("a random walk", lambda: torch.randn(7, 768).cumsum(0))]:
    looks = [look(make()) for _ in range(tries)]
    share, order, back, _ = zip(*looks)
    rows.append([name, f"{np.mean(share):.0%}", f"{sum(order)} of {tries:,}",
                 np.mean(back)])
    pictures.append((name, looks[0][3]))
share, order, back, places = look(day_states[:, LAYER])
rows.append(["weekdays in GPT-2", f"{share:.0%}", "yes" if order else "no", back])
pictures.append(("weekdays in GPT-2", places))
table(pd.DataFrame(rows, columns=["seven points", "share of the two views",
                                  "calendar order", "from last to first, in steps"]),
      digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">seven points</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of the two views</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">calendar order</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">from last to first, in steps</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random points</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">37%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a random walk</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">80%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1000 of 1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">weekdays in GPT-2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.27</td></tr></tbody></table></div>

The random walk put the "days" in calendar order 1,000 times out of 1,000. Its two views hold 80% of the spread,
more than those of GPT-2.

```python
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9))
fig.suptitle("Seven points through PCA, two sets of them random", x=0.02, ha="left")
for ax, (name, places) in zip(axes, pictures):
    draw_ring(ax, places, DAYS, "dec" if "GPT-2" in name else "att", closed=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/output-02.png" alt="Seven points through PCA, two sets of them random" loading="lazy">

If I had shown you the picture in the middle alone, with the names on it, you might well have believed that random
numbers know the days of the week. (The GPT-2 ring now runs the other way round. An eigenvector has no front and
back, so a photograph can come out mirrored.)

PCA draws a smooth curve from anything that changes little by little. Joseph Antognini and Jascha Sohl-Dickstein worked out that all long random walks in many dimensions look the same through PCA.

They turn into Lissajous curves, which you may remember from the screen of an oscilloscope, and however long the walk is, the first two views get between three quarters and 80% of the spread<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Antognini, J. M., &amp; Sohl-Dickstein, J. (2018). PCA of high dimensional random walks with comparison to neural network training. NeurIPS 2018.">8</a>]</sup>.

People have been caught by this. Luigi Luca Cavalli-Sforza and colleagues drew maps of the principal components of human genes, saw waves running across the continents, and read them as traces of ancient migrations.

In 2008 John Novembre and Matthew Stephens showed that PCA makes such waves whenever people who live close to each other have similar genes, even if there has never been a great migration<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Reference 9: Novembre, J., &amp; Stephens, M. (2008). Interpreting principal component analyses of spatial population genetic variation. Nature Genetics, 40(5), 646–649.">9</a>]</sup>.

So the right order in a photograph proves that neighbours are alike, and in a random walk they are alike too. Then
what does the week have that the walk hasn't?

Look at the last column of the table. The walk goes away and doesn't come back. Its six steps are nearly
perpendicular to each other, as random arrows in many dimensions are (lesson 1), so by Pythagoras its end is about
$$\sqrt6 \approx 2.45$$ steps away from its beginning. In GPT-2 the way from Sunday back to Monday is 1.27 of an
average step, and a perfect ring would give 1.

Random points give 1 as well, but in our table they stood in the right order 7 times in a thousand. So random points
come back and have no order, the walk has the order and doesn't come back, and the week does both.

That settles the drawing. Whether the bicycle goes, we still don't know, and we'll get on it in section 9. First
let's see where the ring comes from.

## 7. Why similar neighbours make a ring

Why a ring, of all shapes? Four seasons are enough to see it, and all the sums can be done in the head.

Write down how similar the seasons are to each other, as dot products. Let every season have 4 with itself, 2 with
its neighbours and 1 with the opposite one. In the order winter, spring, summer, autumn this makes the table

$$\mathbf{G} = \begin{pmatrix} 4 & 2 & 1 & 2 \\ 2 & 4 & 2 & 1 \\ 1 & 2 & 4 & 2 \\ 2 & 1 & 2 & 4 \end{pmatrix}$$

Every row is the row above moved by one place. The only thing this table knows is how far apart two seasons are.

Let's find its eigenvectors. Here an eigenvector is a pattern, one number for each season. Take $$(1, 0, -1, 0)$$,
winter with a plus and summer with a minus. The first row gives $$4 - 1 = 3$$, the second $$2 - 2 = 0$$, the third
$$1 - 4 = -3$$ and the fourth $$2 - 2 = 0$$. That is the same pattern, three times as large.

Move the pattern by one season, to $$(0, 1, 0, -1)$$, and it gives 3 again, because no season is special in this
table. The pattern $$(1, -1, 1, -1)$$ gives 1. And $$(1, 1, 1, 1)$$ gives 9, but this one stands for what all the
seasons have in common, and PCA subtracts it before it starts.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/seasons-light.png" width="760" alt="Four seasons and three patterns of plus and minus over them. The pattern winter plus, summer minus becomes three times as large when multiplied by the table of likeness. The same pattern moved by one season, spring plus and autumn minus, becomes three times as large as well. The pattern that alternates plus and minus stays as large as it was. Taken as the distance to the right and the distance up, the first two patterns put winter, spring, summer and autumn on a ring" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/seasons-dark.png" width="760" alt="Four seasons and three patterns of plus and minus over them. The pattern winter plus, summer minus becomes three times as large when multiplied by the table of likeness. The same pattern moved by one season, spring plus and autumn minus, becomes three times as large as well. The pattern that alternates plus and minus stays as large as it was. Taken as the distance to the right and the distance up, the first two patterns put winter, spring, summer and autumn on a ring" loading="lazy">

So the two widest views are equally wide, 3 and 3. The first pattern says how far to the right to put each season, the second how far up.

Winter gets $$(1, 0)$$, spring $$(0, 1)$$, summer $$(-1, 0)$$ and autumn $$(0, -1)$$. Join them, and there is the ring, though nobody has said a word about circles. We only said that the likeness falls with distance and that the year closes.

For seven days or twelve months the patterns are waves, a cosine and a sine that go once round the calendar. Such
waves come in pairs of equal width, and lesson 5 is about them. When the number of points is even, one pattern is
left without a pair, like our plus, minus, plus, minus.

One thing doesn't fit yet. PCA looked for the eigenvectors of $$\mathbf{C}$$, a table of 768 × 768, and here we have
$$\mathbf{G}$$ with one row for each season. They are made of the same points, $$\mathbf{X}^\top\mathbf{X}$$ (divided by
$$n$$) and $$\mathbf{X}\mathbf{X}^\top$$. If a pattern $$\mathbf{p}$$ is an eigenvector of the small table, move the
brackets once more:

$$\mathbf{X}^\top\mathbf{X}\,(\mathbf{X}^\top\mathbf{p}) = \mathbf{X}^\top(\mathbf{X}\mathbf{X}^\top\mathbf{p}) = \lambda\,(\mathbf{X}^\top\mathbf{p})$$

So $$\mathbf{X}^\top\mathbf{p}$$ is an eigenvector of the large table with the same $$\lambda$$. And the shadows of the
points on it are $$\mathbf{X}(\mathbf{X}^\top\mathbf{p}) = \lambda\,\mathbf{p}$$, which is the pattern itself, only
stretched. For the seven days of GPT-2 a table of 7 × 7 is enough to get the whole photograph.

```python
G = days @ days.T
G = G / G.diag().mean()
by_distance = [torch.stack([G[i, (i + k) % 7] for i in range(7)]).mean().item()
               for k in range(4)]
print("likeness of days that are 0, 1, 2 and 3 apart:", [round(s, 2) for s in by_distance])

small = torch.linalg.eigvalsh(days @ days.T).flip(0)
print("eigenvalues of the 7 × 7 table:", [round(v) for v in small.tolist()])
views, _ = pca(days)
large = ((days @ views.T) ** 2).sum(0)
print("from the 768 numbers:          ", [round(v) for v in large.tolist()])

even = torch.tensor([[by_distance[min((i - j) % 7, (j - i) % 7)] for j in range(7)]
                     for i in range(7)])
print("eigenvalues of the evened-out week:",
      [round(v, 2) for v in torch.linalg.eigvalsh(even).flip(0).tolist()])
```

<pre class="tfs-printed" markdown="0"><code>likeness of days that are 0, 1, 2 and 3 apart: [1.0, 0.26, -0.27, -0.49]
eigenvalues of the 7 × 7 table: [953, 671, 294, 227, 201, 43, 0]
from the 768 numbers:           [953, 671]
eigenvalues of the evened-out week: [2.33, 2.33, 0.76, 0.76, 0.41, 0.41, 0.0]</code></pre>

In GPT-2 the likeness falls with distance in the same way. A day has 1 with itself, 0.26 with its neighbours, −0.27
with days two steps away and −0.49 with days three steps away. (The minuses appear because we subtracted the average
day.)

The small table and the 768 numbers give the same eigenvalues, 953 and 671. The two aren't equal, since the real week is a bit uneven.

Even it out, so that all pairs at the same distance are equally alike, and the eigenvalues stand in pairs, 2.33 and 2.33, 0.76 and 0.76, 0.41 and 0.41. Every pair is a wave.

## 8. The same ring in a pile of newspapers

Then where did GPT-2 get this likeness? It has never seen a calendar on a wall. All it had was text.

If that is so, the ring must be lying in the texts, and we should be able to pick it up without any neural network.

Take 120,000 old news items<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Reference 10: Zhang, X., Zhao, J., &amp; LeCun, Y. (2015). Character-level convolutional networks for text classification. NeurIPS 2015. Data: AG News.">10</a>]</sup> and count, for every two days, the items that name both. Then divide by the number we would expect if the days got into the items independently of each other, and call the average pair 1.

What to write on the diagonal? How often Monday meets Monday is a silly question, so we put 0 in all seven cells.
Any positive number would give the same photograph. Adding $$t$$ to the whole diagonal adds $$t$$ to the eigenvalue of
every pattern we look at and leaves the patterns as they are, since
$$\mathbf{G}\mathbf{p} + t\,\mathbf{p} = (\lambda + t)\,\mathbf{p}$$.

```python
items = load_dataset("fancyzhx/ag_news", split="train[:20000]" if SMOKE else "train")
news, topics = items["text"], items["label"]
named = torch.tensor([[bool(re.search(rf"\b{day}\b", item)) for day in DAYS]
                      for item in news], dtype=torch.float64)
several = named[named.sum(1) > 1]
print(f"{len(news):,} items, {len(several):,} of them name two days or more")


def ring_of(several):
    together = several.T @ several  # items that name both days
    alone = named.sum(0)
    ratio = together / torch.outer(alone, alone)
    ratio.fill_diagonal_(0)
    ratio = ratio / (ratio.sum() / 42)  # 1 is the average pair
    centred = ratio - ratio.mean(0) - ratio.mean(1, keepdim=True) + ratio.mean()
    patterns = torch.linalg.eigh(centred).eigenvectors
    return ratio, patterns[:, -2:].flip(1)  # the two with the largest eigenvalues


ratio, places = ring_of(several)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.8), width_ratios=[1.05, 1])
fig.suptitle("The days of the week in 120,000 news items", x=0.02, ha="left")
left.imshow(ratio, cmap="YlOrBr", vmin=0, vmax=2.4)
for i in range(7):
    for j in range(7):
        if i != j:
            left.text(j, i, f"{ratio[i, j]:.1f}", ha="center", va="center",
                      color="white" if ratio[i, j] > 1.5 else "#33353B")
left.set_xticks(range(7), [day[:3] for day in DAYS])
left.set_yticks(range(7), [day[:3] for day in DAYS])
left.grid(False)
left.set_title("two days in one news item, 1 is the average pair")
draw_ring(right, places, DAYS, "data")
right.set_title("the ring this table gives")
plt.tight_layout()
plt.show()

again = sum(in_order(ring_of(several[torch.randint(len(several), (len(several),))])[1])
            for _ in range(tries))
shuffled = sum(in_order(ring_of(several)[1][torch.randperm(7)]) for _ in range(tries))
print(f"calendar order with items drawn anew: {again} of {tries:,}")
print(f"calendar order with the names of the days shuffled: {shuffled} of {tries:,}")
```

<pre class="tfs-printed" markdown="0"><code>120,000 items, 1,055 of them name two days or more</code></pre>

<img class="tfs-output" src="/assets/posts/math/03/output-03.png" alt="The days of the week in 120,000 news items" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>calendar order with items drawn anew: 967 of 1,000
calendar order with the names of the days shuffled: 3 of 1,000</code></pre>

A journalist writes on Tuesday about what happened on Monday, so Monday and Tuesday share an item 1.3 times as often
as the average pair. Monday and Thursday have little to say to each other, 0.3.

Now treat this table as the table of likeness from the last section. Take away what all the days have in common,
find the two widest patterns, and they give every day its place on the picture to the right. It is the same ring,
and it took 1,055 news items and a table of 7 × 7.

Luck is out here too. If we draw the items anew, with repetition, the calendar order survives in 967 cases of 1,000.
Shuffle the names of the days, and it comes up 3 times in 1,000, which is the 1 in 360 that we counted.

The ring is dented, and the dents can be explained.

```python
TOPICS = ["world", "sport", "business", "science and technology"]
topics = torch.tensor(topics)
rows = []
for a, b in [("Monday", "Tuesday"), ("Saturday", "Sunday"), ("Friday", "Monday")]:
    both = (named[:, DAYS.index(a)] * named[:, DAYS.index(b)]) > 0
    counts = topics[both].bincount(minlength=4).tolist()
    rows.append([f"{a} and {b}", sum(counts)] + counts)
table(pd.DataFrame(rows, columns=["items that name", "all"] + TOPICS))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">items that name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">world</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sport</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">business</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">science and technology</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Monday and Tuesday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">102</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Saturday and Sunday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Friday and Monday</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr></tbody></table></div>

Saturday and Sunday have almost run into each other because of sport, 58 of the 89 items that name both are about it.

Friday and Monday are three days apart and still get 1.2, while Monday and Thursday, three days apart as well, got 0.3. Of the 85 items with Friday and Monday 56 are business news, and I suspect the stock exchange, which closes on Friday and opens on Monday.

For the months this has been done on a grander scale. Dhruva Karkada and colleagues took Wikipedia and found that
how often two months meet in a text depends only on the time between them. From this they derived, on paper, the
ring that word vectors and language models show<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Reference 11: Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., &amp; Bahri, Y. (2026). Symmetry in language statistics shapes the geometry of model representations. ICML 2026.">11</a>]</sup>.

## 9. Does GPT-2 use the ring of weekdays

Time to get on the bicycle.

The ring is in the model, and a pile of newspapers has one just like it. But so far we have only seen the drawing.
The ring may be left over from the texts, while the model answers questions about days with something else entirely.

So let's turn the pedals. GPT-2 reads "Today is Monday. Tomorrow is", and of the seven days Tuesday gets the highest score. We stop the model after layer 6, at the word Monday, and exchange two numbers, its shadows on the two views of the ring.

We put in the shadows of Thursday. In the other 766 directions it is still Monday. If the model takes the day from the ring, it should now answer Friday.

<img class="tfs-figure tfs-light" src="/assets/posts/math/03/turning-light.png" width="760" alt="What is exchanged inside GPT-2. The model reads Today is Monday. Tomorrow is, and after layer 6 the list of 768 numbers of the word Monday is split into its place on the ring, two numbers, and its shadows on the other 766 directions. The place on the ring is moved from Monday to Thursday, the rest stays, and layers 7 to 12 go on from there. Without the exchange the model answers Tuesday, and if it reads the day off the ring, it should now answer Friday" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/math/03/turning-dark.png" width="760" alt="What is exchanged inside GPT-2. The model reads Today is Monday. Tomorrow is, and after layer 6 the list of 768 numbers of the word Monday is split into its place on the ring, two numbers, and its shadows on the other 766 directions. The place on the ring is moved from Monday to Thursday, the rest stays, and layers 7 to 12 go on from there. Without the exchange the model answers Tuesday, and if it reads the day off the ring, it should now answer Friday" loading="lazy">

We do this with six sentences, seven days and six turns, from one day to six, which makes 252 questions.

What shall we compare it with? Seven points differ in six directions at most, so the days have only six views in
all. Let's exchange views 3 and 4 in the same way, then 5 and 6, then all six, and at last all 768 numbers.

```python
PROMPTS = ["If today is {}, then tomorrow is", "Today is {} and tomorrow is",
           "Today is {}. Tomorrow is", "Yesterday was {}, so today is",
           "Yesterday was {}. Today is", "If yesterday was {}, today is"]
day_ids = torch.tensor([tok.encode(" " + day)[0] for day in DAYS])


def answers(ids):  # the number of the day with the highest score
    return gpt(ids).logits[:, -1][:, day_ids].argmax(dim=1)


def exchange(prompt, directions):  # moved[k, m]: a turn by k moved the answer by m
    ids = tok([prompt.format(day) for day in DAYS], return_tensors="pt").input_ids
    place = (ids[0] == day_ids[0]).nonzero().item()
    states = gpt(ids, output_hidden_states=True).hidden_states[LAYER][:, place]
    moved = np.zeros((7, 7), dtype=int)
    for k in range(7):
        other = states.roll(-k, 0)  # the vector of the day k days later
        new = states + (other - states) @ directions.T @ directions

        def put_in(module, inputs, new=new):
            hidden = inputs[0].clone()
            hidden[:, place] = new
            return (hidden,) + inputs[1:]

        hook = gpt.transformer.h[LAYER].register_forward_pre_hook(put_in)
        said = answers(ids)
        hook.remove()
        for i in range(7):
            moved[k, (said[i] - i - 1) % 7] += 1
    return moved


views, _ = pca(day_states[:, LAYER], k=6)
rows, moves = [], {}
for name, directions in [("the ring, views 1 and 2", views[:2]),
                         ("views 3 and 4", views[2:4]), ("views 5 and 6", views[4:]),
                         ("all six views", views), ("all 768 numbers", torch.eye(768))]:
    moved = sum(exchange(prompt, directions) for prompt in PROMPTS)
    moves[name] = moved
    followed, middle = np.trace(moved[1:, 1:]), np.trace(moved[2:6, 2:6])
    held = ((days @ directions.T) ** 2).sum() / (days**2).sum()
    rows.append([name, f"{held:.0%}", f"{followed} of {moved[1:].sum()}",
                 f"{middle} of {moved[2:6].sum()}"])
print("right answers with nothing exchanged:", moved[0, 0], "of", moved[0].sum())
table(pd.DataFrame(rows, columns=["what was exchanged", "its share of the spread",
                                  "answers that followed", "in turns by 2 to 5 days"]))
```

<pre class="tfs-printed" markdown="0"><code>right answers with nothing exchanged: 39 of 42</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what was exchanged</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">its share of the spread</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answers that followed</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">in turns by 2 to 5 days</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the ring, views 1 and 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">68%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">129 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">104 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 3 and 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">39 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">views 5 and 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all six views</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">232 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">155 of 168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all 768 numbers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">239 of 252</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">161 of 168</td></tr></tbody></table></div>

Half of the answers followed the ring, 129 of 252. With all six views it is 232, almost as many as with all 768
numbers.

The last column is there to keep us honest. A model that is confused by our surgery sometimes repeats the day it was given. Monday in place of Tuesday looks exactly like a turn by six days, though nothing has turned.

So in that column I left only the turns by two, three, four and five days, where such accidents don't count. The ring moved 104 answers of 168, and views 3 and 4 moved 6.

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
fig.suptitle("Where the answers of GPT-2 went after a turn", x=0.02, y=1.03, ha="left")
for ax, name in zip(axes, ["the ring, views 1 and 2", "views 3 and 4"]):
    ax.imshow(moves[name], cmap="YlOrBr", vmin=0, vmax=42)
    for k in range(7):
        for m in range(7):
            if moves[name][k, m]:
                ax.text(m, k, moves[name][k, m], ha="center", va="center",
                        color="white" if moves[name][k, m] > 22 else "#33353B")
    ax.set_title(name)
    ax.set_xlabel("days the answer moved")
    ax.grid(False)
axes[0].set_ylabel("days we turned by")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/math/03/output-04.png" alt="Where the answers of GPT-2 went after a turn" loading="lazy">

Every row is a turn. On the left the dark cells run down the diagonal, so if you turn the ring by three days, the answer moves by three days, 30 times out of 42. Where it misses, it mostly misses by a day.

On the right there is no diagonal at all. Whatever we do to views 3 and 4, the answer mostly stays where it was, and every fourth time or so the model repeats the day it was given. Only a turn by one day has some followers there, 15 of 42.

The ring has weak spots too, the rows 1 and 6 on the left, a turn by one day forward or one day back. There only 12
and 13 answers of 42 followed, and about half stayed where they were. The point has moved only one place along the
ring, and the other directions go on saying Monday.

So the bicycle goes. GPT-2 does use the ring, and two directions out of 768 carry half of the answers with them. For
the other half the ring alone is too little, because four more views still say Monday.

Something similar has been done with larger models. In Mistral 7B and Llama 3 8B Engels and colleagues moved a day along such a circle and replaced everything outside the circle by the average.

In the early layers the scores of the answers to "Two days from Monday is" shifted almost as much as if the whole list of numbers had been replaced.

You'll meet a PCA picture within a week, they are in every second paper. Ask it what share of the spread it shows,
who was in the crowd, and what a random walk would have drawn in its place. And if somebody tells you that the model
uses what you see there, ask whether they have tried to turn it.

Eigenvectors like square tables, and the full set of them, all perpendicular, is promised only for symmetric ones.
The weights of a language model are usually neither. In lesson 4 we get round this with the singular value
decomposition and learn to tell what a model has learned from the noise it started with.

## References

1. {:#ref-1} Lawson, R. (2006). [The science of cycology: failures to understand how everyday objects work](https://doi.org/10.3758/BF03195929). *Memory & Cognition*, 34(8), 1667–1675. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Miller, J. [Earliest known uses of some of the words of mathematics](https://mathshistory.st-andrews.ac.uk/Miller/mathword/e/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} O'Connor, J. J., & Robertson, E. F. [Matrices and determinants](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/). MacTutor, University of St Andrews. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Pearson, K. (1901). [On lines and planes of closest fit to systems of points in space](https://doi.org/10.1080/14786440109462720). *Philosophical Magazine*, 2(11), 559–572. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Hotelling, H. (1933). [Analysis of a complex of statistical variables into principal components](https://doi.org/10.1037/h0071325). *Journal of Educational Psychology*, 24(6), 417–441, and 24(7), 498–520. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Brin, S., & Page, L. (1998). [The anatomy of a large-scale hypertextual Web search engine](https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf). *Computer Networks and ISDN Systems*, 30(1–7), 107–117. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2025). [Not all language model features are one-dimensionally linear](https://arxiv.org/abs/2405.14860). *ICLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Antognini, J. M., & Sohl-Dickstein, J. (2018). [PCA of high dimensional random walks with comparison to neural network training](https://arxiv.org/abs/1806.08805). *NeurIPS 2018*. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Novembre, J., & Stephens, M. (2008). [Interpreting principal component analyses of spatial population genetic variation](https://doi.org/10.1038/ng.139). *Nature Genetics*, 40(5), 646–649. <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level convolutional networks for text classification](https://arxiv.org/abs/1509.01626). *NeurIPS 2015*. Data: [AG News](https://huggingface.co/datasets/fancyzhx/ag_news). <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., & Bahri, Y. (2026). [Symmetry in language statistics shapes the geometry of model representations](https://arxiv.org/abs/2602.15029). *ICML 2026*. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
13. {:#ref-13} Radford, A., Wu, J., Child, R., et al. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). Weights: [gpt2](https://huggingface.co/openai-community/gpt2), MIT.
{: .tfs-refs}





{% endraw %}
