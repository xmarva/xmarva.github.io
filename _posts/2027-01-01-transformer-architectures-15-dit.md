---
layout: post
title: "Diffusion Transformers from DiT to Stable Diffusion 3"
date: 2027-01-01 09:15:00
description: "How diffusion Transformers draw: flow matching from scratch on a two-dimensional butterfly, the DiT block with adaLN-Zero checked against Meta's DiT-XL/2, guidance, a small DiT trained on a thousand butterflies and tested for copying, and the two-stream MM-DiT block of Stable Diffusion 3 with FLUX.2 klein."
tags: [transformer-architectures, diffusion-transformer, dit, stable-diffusion-3, flow-matching, mmdit, image-generation, flux]
categories: machine-learning
thumbnail: /assets/posts/arch/15/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/15/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformer architectures: from BERT to diffusion</strong> · lesson 15 of 15 · <a href="/teaching/transformer-architectures/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-15-dit-and-sd3">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a15_dit.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">code on GitHub</a></p>

The Smithsonian has photographed its butterflies and given the pictures away. We take a thousand of them, wings
spread, seen from above, no background. In half an hour a small Transformer will learn to draw the
thousand-and-first.

And then we'll have to ask it an awkward question. Did it draw that butterfly, or did it remember one?

A thousand pictures is very little for a network with 32 million weights, and a network that has learned its pictures by heart looks wonderful right up to the moment you open the drawer and find the original. So we'll open the drawer.

Until now the Transformers of this course have read something, or written something one token at a time. This one does neither. It is given a picture covered in noise and says which part of it is noise.

That is the whole job. Ask it fifty times, take a small step each time, and out of pure static comes a butterfly.

Until 2022 this work belonged to the U-Net, a convolutional network with a waist. Then William Peebles and Saining Xie took a Vision Transformer, the one from [lesson 11](https://modelsofmind.com/blog/2026/transformer-architectures-11-vit/), found a way to tell it what to draw, and beat every diffusion model there was on ImageNet<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Peebles, W., &amp; Xie, S. (2022). Scalable diffusion models with Transformers. ICCV 2023. Code: facebookresearch/DiT; weights: facebook/DiT-XL-2-256, CC BY-NC 4.0.">1</a>]</sup>.

They called it DiT. Stable Diffusion 3, FLUX, Qwen-Image and the video models all descend from it.

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

A diffusion Transformer cuts a compressed, noisy picture into patches, reads them as tokens and predicts the noise, or the velocity, which is the way from the picture to the noise.

What to draw and how noisy it is arrive through the layer norms, a trick called adaLN-Zero. Stable Diffusion 3 gives words and patches separate weights and lets them meet in one attention.

<div class="stats">
<div class="stat"><span class="stat-value">256</span><span class="stat-label">tokens are enough for DiT to draw a 256×256 picture</span></div>
<div class="stat"><span class="stat-value">⅓</span><span class="stat-label">of DiT's weights never touch the picture, they only set scales and shifts</span></div>
<div class="stat"><span class="stat-value">1,000</span><span class="stat-label">butterflies, and a model that would love to learn them by heart</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/hero-light.png" width="760" alt="A diffusion Transformer in one picture. A noisy 32 by 32 latent is cut into 256 patches, which go through 28 Transformer blocks. The time and the class enter every block from above, through its layer norms. Out comes the noise the network sees in it, a little of it is taken away, and the slightly cleaner latent goes in again, fifty times. At the end a decoder turns the clean latent into a picture" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/hero-dark.png" width="760" alt="A diffusion Transformer in one picture. A noisy 32 by 32 latent is cut into 256 patches, which go through 28 Transformer blocks. The time and the class enter every block from above, through its layer norms. Out comes the noise the network sees in it, a little of it is taken away, and the slightly cleaner latent goes in again, fifty times. At the end a decoder turns the clean latent into a picture" loading="lazy">

**What you'll do**

1. Squeeze a photo into a grid 48 times smaller with the autoencoder of Stable Diffusion and see what is lost.
2. Turn a cloud of random points into a butterfly in two dimensions, with flow matching written from scratch.
3. Work out what a *perfect* model would draw, and be disappointed.
4. Write DiT with its adaLN-Zero block, load Meta's weights of DiT-XL/2 into it, and let it draw a monarch.
5. Change your mind halfway through a drawing and find out when the model decides what it is drawing.
6. Train your own DiT on the thousand butterflies and ask it for butterflies by colour.
7. Open the drawer and look for the originals.
8. Write the two-stream block of Stable Diffusion 3, then run FLUX.2 klein, a descendant with open weights, and see
   which patch listens to which word.

**What you need**: a GPU. On Kaggle, *Settings → Accelerator → GPU T4 x2*; on Colab, *Runtime → Change runtime type →
T4 GPU*. The notebook runs for about an hour and downloads
about 20 GB, most of it FLUX.2 klein in the last act.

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
import copy
import functools
import io
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. A thousand butterflies, 48 times smaller

The pictures come from the Smithsonian's open collections and are in the public domain (CC0). Somebody kind has already removed the backgrounds and kept one picture per name<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Smithsonian Open Access, butterflies and moths, CC0: ceyda/smithsonianbutterflies and its subset with the background removed.">2</a>]</sup>. By the museum's own labels 76 of the thousand are moths.

I'll go on saying "butterflies". We fit every picture into a white square of 256×256 and leave its proportions alone. Nobody likes a squashed butterfly.

```python
DATA = "huggan/smithsonian_butterflies_subset"
SIZE = 256
file = hf_hub_download(DATA, "data/train-00000-of-00001.parquet", repo_type="dataset")
frame = pd.read_parquet(file)
if SMOKE:
    frame = frame.head(40)


def square(raw):
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    photo.thumbnail((SIZE, SIZE), Image.LANCZOS)
    page = Image.new("RGB", (SIZE, SIZE), "white")
    page.paste(photo, ((SIZE - photo.width) // 2, (SIZE - photo.height) // 2))
    return np.asarray(page)


images = np.stack([square(row["bytes"]) for row in frame["image"]])
names = frame["name"].fillna("no name").tolist()
print("pictures:", images.shape, " numbers in one picture:", images[0].size)
```

<pre class="tfs-printed" markdown="0"><code>pictures: (1000, 256, 256, 3)  numbers in one picture: 196608</code></pre>

```python
def show(pictures, titles=None, columns=8, width=1.55):
    rows = math.ceil(len(pictures) / columns)
    size = (columns * width, rows * (width + 0.24 * bool(titles)))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(pictures):
            ax.imshow(pictures[k])
            if titles:
                ax.set_title(titles[k], fontsize=8)
    plt.tight_layout(pad=0.3)
    plt.show()


some = np.random.default_rng(SEED).permutation(len(images))[:24]
short = [name if len(name) < 20 else name[:17] + "…" for name in names]
show(images[some], [short[i] for i in some])
```

<img class="tfs-output" src="/assets/posts/arch/15/output-01.png" alt="Twenty-four of the thousand butterflies. Photographs from above with the wings spread, on white, each with its name over it." loading="lazy">

One picture is almost two hundred thousand numbers, and most of them say "white" or "the same brown as next door". Diffusion on raw pixels works, but it costs a fortune.

In 2021 Robin Rombach and his colleagues put a compressor in front of it, an *autoencoder* trained once on all sorts of pictures, and ran the diffusion on what came out <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2021). High-resolution image synthesis with latent diffusion models. CVPR 2022. Autoencoder: stabilityai/sd-vae-ft-ema, MIT.">3</a>]</sup>. That became Stable Diffusion.

The encoder turns every 8×8 square of pixels into 4 numbers, so a picture becomes a grid of 32×32 with 4 channels, the *latent*. The decoder turns the grid back into a picture.

We borrow both, trained and frozen, the same pair DiT uses. In the code they're called a VAE, a variational autoencoder. It gives every number as a mean with a spread, and we take the mean.

The factor 0.18215 is a habit of the family: it scales the latents to a spread of about 1, the same as the noise we're going to add.

```python
import diffusers
from diffusers import AutoencoderKL

diffusers.utils.logging.set_verbosity_error()
diffusers.utils.logging.disable_progress_bar()
SCALE = 0.18215
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()


@torch.no_grad()
def encode(pictures):  # (n, 256, 256, 3) bytes -> (n, 4, 32, 32)
    x = torch.tensor(pictures).permute(0, 3, 1, 2).float() / 127.5 - 1
    parts = [vae.encode(part.to(device)).latent_dist.mean.cpu() for part in x.split(16)]
    return torch.cat(parts) * SCALE


@torch.no_grad()
def decode(z):  # and back
    z = z.float().cpu() / SCALE
    x = torch.cat([vae.decode(part.to(device)).sample.cpu() for part in z.split(8)])
    return ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()


latents = encode(images)
print("one picture:", images[0].size, "numbers; one latent:", latents[0].numel())
print("times smaller:", images[0].size / latents[0].numel())
print(f"spread of the latents: {latents.std():.2f}")
```

<pre class="tfs-printed" markdown="0"><code>one picture: 196608 numbers; one latent: 4096
times smaller: 48.0
spread of the latents: 1.05</code></pre>

```python
k = int(some[19])
back = decode(latents[k : k + 1])[0]
fig, axes = plt.subplots(1, 6, figsize=(13, 2.5))
axes[0].imshow(images[k])
axes[0].set_title("the photo", fontsize=10)
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
signed = LinearSegmentedColormap.from_list("signed", ends)
for c in range(4):
    axes[c + 1].imshow(latents[k, c], cmap=signed, vmin=-2.5, vmax=2.5)
    axes[c + 1].set_title(f"channel {c + 1}, 32×32", fontsize=10)
axes[5].imshow(back)
axes[5].set_title("decoded again", fontsize=10)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
error = np.abs(images[k].astype(float) - back.astype(float)).mean()
print(f"average error per colour value: {error:.1f} of 255")
```

<img class="tfs-output" src="/assets/posts/arch/15/output-02.png" alt="A photo, its latent and the photo decoded again. Four 32×32 channels in red and green, where the outline of the wings can still be made out, and after them the decoded picture, which looks like the original." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>average error per colour value: 5.1 of 255</code></pre>

You can still see the butterfly in the four channels, as if through frosted glass. The decoded picture has lost some of the finest hairs and gained a few of its own.

The decoder invents texture it has no numbers for, and it's good at it. From here on the Transformer never sees a pixel. It lives in the 32×32 grid.

## 2. How noise becomes a picture, in two dimensions

A latent has 4,096 numbers and nobody can look at 4,096 dimensions. So first we'll do all of it where we can look, on a sheet of paper.

Our "pictures" will be points, and the collection of all good pictures will be a curve that Temple Fay, a mathematician at the University of Southern Mississippi, published in 1989<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Fay, T. H. (1989). The butterfly curve. American Mathematical Monthly, 96(5), 442–443.">4</a>]</sup>. You'll recognise it.

```python
def butterfly(n):
    a = torch.rand(n) * 12 * math.pi
    r = torch.exp(torch.cos(a)) - 2 * torch.cos(4 * a) - torch.sin(a / 12) ** 5
    points = torch.stack([torch.sin(a) * r, torch.cos(a) * r], dim=1)
    return (points - torch.tensor([0.0, 0.6])) / 1.9


torch.manual_seed(SEED)
clean, noise = butterfly(6000), torch.randn(6000, 2)


def scatter(ax, points, title, color="data", size=1.2):
    ax.scatter(points[:, 0], points[:, 1], s=size, color=COLORS[color], linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.3, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, t in zip(axes, [0, 0.15, 0.4, 0.7, 1]):
    scatter(ax, (1 - t) * clean + t * noise, f"t = {t}")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-03.png" alt="The same points with more and more noise. Five clouds at t = 0, 0.15, 0.4, 0.7 and 1: a butterfly made of dots blurs step by step into a round cloud." loading="lazy">

Read it from left to right and it's vandalism. Every point of the butterfly gets its own random point for a partner
and walks to it in a straight line. At time $$t = 0$$ it stands on the butterfly, at $$t = 1$$ on its partner, and the
butterfly is gone:

$$\mathbf{z}_t = (1 - t)\,\mathbf{x} + t\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim
\mathcal{N}(0, \mathbf{I}).$$

Here $$\mathbf{x}$$ is a clean picture, $$\boldsymbol{\varepsilon}$$ is pure noise, and $$\mathbf{z}_t$$ is what you have
on the way. We would like to read it from right to left, because random points are free and butterflies aren't.

A point that walks in a straight line has a constant *velocity*, the place it goes to minus the place it came from:

$$\mathbf{v} = \boldsymbol{\varepsilon} - \mathbf{x}.$$

Take one number in place of a whole picture. The clean value is 0.8, the noise is −1.2, and a quarter of the way has been walked, $$t = 0.25$$. Then $$z = 0.75 \cdot 0.8 + 0.25 \cdot (-1.2) = 0.3$$ and the velocity is $$-1.2 - 0.8 = -2$$.

Whoever knows the velocity can walk back: $$0.3 - 0.25 \cdot (-2) = 0.8$$, and there is the clean value.

In training we know the velocity, because we chose both ends ourselves. When we draw, all we have is the point and the
time. So we train a network $$\mathbf{v}_\theta$$ with weights $$\theta$$ to guess it from those two, and the loss is the
plainest there is:

$$\mathcal{L} = \mathbb{E}_{\mathbf{x},\, \boldsymbol{\varepsilon},\, t}\; \big\lVert
\mathbf{v}_\theta(\mathbf{z}_t, t) - (\boldsymbol{\varepsilon} - \mathbf{x}) \big\rVert^2 .$$

This is *flow matching*<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., &amp; Le, M. (2022). Flow matching for generative modeling. ICLR 2023.">5</a>]</sup>, and with straight lines it also
goes by the name of *rectified flow*<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Liu, X., Gong, C., &amp; Liu, Q. (2022). Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.">6</a>]</sup>. Three groups posted the
idea within a month of each other ([the third](https://arxiv.org/abs/2209.15571) called it stochastic interpolants),
which usually means that it was ripe.

```python
class Guess(nn.Module):  # a point and a time in, a velocity out
    def __init__(self, d=256):
        super().__init__()
        self.register_buffer("waves", 0.7 * 2.0 ** torch.arange(5))
        sizes = [33, d, d, d]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(d, 2))

    def forward(self, z, t):
        x = torch.cat([z, t[:, None]], dim=1)  # (n, 3)
        angles = (x[:, :, None] * self.waves).flatten(1)  # finer and finer waves
        return self.layers(torch.cat([x, angles.sin(), angles.cos()], dim=1))


guess = Guess()
steps = 300 if SMOKE else 6000
optimizer = torch.optim.Adam(guess.parameters(), lr=2e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
start = time.time()
for step in range(steps):
    x, eps, t = butterfly(1024), torch.randn(1024, 2), torch.rand(1024)
    z = (1 - t[:, None]) * x + t[:, None] * eps
    loss = ((guess(z, t) - (eps - x)) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()
    if step in [0, steps // 10, steps - 1]:
        print(f"step {step:5d}  loss {loss.item():.2f}")
print(f"{time.time() - start:.0f} s on a CPU")
```

<pre class="tfs-printed" markdown="0"><code>step     0  loss 1.46
step   600  loss 1.05
step  5999  loss 0.94
49 s on a CPU</code></pre>

The loss goes down a little and then stays there, close to 1. In any other lesson I'd be looking for the bug. Here it's as it should be.

Many walkers pass through almost any point on the sheet, each on the way to a partner of its own, and no network can tell from a place and a time which of them it is looking at.

So it gives the average of all their velocities, and the loss that's left is how far the walkers stray from that average.

The average turns out to be exactly what we need. Lipman and his colleagues proved that a cloud of points that
follows the average velocity has the same shape at every moment as the cloud of the walkers themselves. So start
with random points at $$t = 1$$, ask for the velocity, take a small step against it, and ask again:

$$\mathbf{z}_{t - \Delta} = \mathbf{z}_t - \Delta \cdot \mathbf{v}_\theta(\mathbf{z}_t, t).$$

```python
@torch.no_grad()
def walk_back(z, steps, velocity):
    path, times = [z], torch.linspace(1, 0, steps + 1)
    for now, after in zip(times[:-1], times[1:]):
        z = z - (now - after) * velocity(z, now.expand(len(z)))
        path.append(z)
    return path


torch.manual_seed(SEED)
static = torch.randn(6000, 2)
path = walk_back(static, 100, guess)
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, k in zip(axes, [0, 50, 75, 90, 100]):
    scatter(ax, path[k], f"t = {1 - k / 100:.2f}", "att")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-04.png" alt="The way back from noise in a hundred steps. Five clouds at t = 1, 0.5, 0.25, 0.1 and 0, from a round cloud to the butterfly made of dots." loading="lazy">

Out of static, a butterfly. None of these six thousand points was ever on the curve, each came from a random number
generator and was talked into it.

A hundred steps are a hundred runs of the network, and with a large network that is the whole bill. So how few can
we get away with?

```python
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, n in zip(axes, [1, 2, 4, 8, 16]):
    scatter(ax, walk_back(static, n, guess)[-1], f"{n} step" + "s" * (n > 1), "att")
plt.tight_layout()
plt.show()
one = walk_back(static, 1, guess)[-1]
print("where one step lands, on average:", [round(v, 2) for v in one.mean(0).tolist()])
print("the middle of the butterfly:     ", [round(v, 2) for v in clean.mean(0).tolist()])
```

<img class="tfs-output" src="/assets/posts/arch/15/output-05.png" alt="The same walk in 1, 2, 4, 8 and 16 steps. After one step all points lie in a lump in the middle, with more steps the butterfly appears." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>where one step lands, on average: [0.0, -0.03]
the middle of the butterfly:      [-0.01, -0.01]</code></pre>

With one step you get a dot. It isn't the network's fault. At $$t = 1$$ there is nothing but noise, nothing to go by, and the best guess about a picture you know nothing about is the average of all pictures.

So every point is sent to the middle of the butterfly. Two steps give it shoulders, four give it wings, and after eight you'd recognise it from across the room.

We'll meet this dot again.

The walkers went in straight lines. Their average doesn't have to, and that is why one step isn't enough:

```python
track = torch.stack(path)[:, :70]  # (101 moments, 70 points, 2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for k in range(70):
    ends = torch.stack([clean[k], noise[k]])
    axes[0].plot(ends[:, 0], ends[:, 1], color=COLORS["data"], linewidth=0.7)
    axes[1].plot(track[:, k, 0], track[:, k, 1], color=COLORS["att"], linewidth=0.7)
axes[1].scatter(track[-1, :, 0], track[-1, :, 1], s=9, color=COLORS["dec"], zorder=3)
axes[0].set_title("training: 70 walkers, each to a random partner", fontsize=10)
axes[1].set_title("drawing: 70 points that follow the average", fontsize=10)
for ax in axes:
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-06.png" alt="Straight paths in training, bent ones in drawing. On the left 70 straight lines that cross each other, on the right 70 curves that bend away from each other and end on the butterfly." loading="lazy">

On the left the walkers go straight through each other. On the right they can't, because at one place and one time the network has one answer, and two points that met there would have to go on together.

(Where two lines cross in the right picture, their owners passed at different times.) So paths that are about to meet turn away from each other, and there are your bends. Most of them come late, close to the butterfly, where it starts to matter which wing you end up on.

## 3. What a perfect model would draw

For a finite collection of pictures you don't need a network at all. The best possible answer to the loss above can
be written down. Rearrange the walk: since $$\mathbf{z}_t = (1-t)\mathbf{x} + t\boldsymbol{\varepsilon}$$, the velocity
is $$(\mathbf{z}_t - \mathbf{x}) / t$$, and the average velocity is

$$\mathbf{v}^*(\mathbf{z}, t) = \frac{\mathbf{z} - \hat{\mathbf{x}}(\mathbf{z}, t)}{t}, \qquad
\hat{\mathbf{x}}(\mathbf{z}, t) = \sum_i w_i\, \mathbf{x}_i, \qquad
w = \mathrm{softmax}_i \left( - \frac{\lVert \mathbf{z} - (1-t)\,\mathbf{x}_i \rVert^2}{2 t^2} \right).$$

In words: look at every picture in the collection, ask how likely it is that this noisy thing started there, and average the pictures with those weights. If it looks familiar, it should.

A query, a set of keys, a softmax over the distances, a weighted sum of values. The perfect diffusion model is one head of attention over the training set.

So let's give it 150 points of the butterfly and let it draw.

```python
def perfect(pictures):
    def velocity(z, t):
        t = t[:, None].clamp(min=1e-3)
        distance = ((z[:, None] - (1 - t[:, None]) * pictures[None]) ** 2).sum(-1)
        weights = (-distance / (2 * t**2)).softmax(dim=-1)  # (drawn points, pictures)
        return (z - weights @ pictures) / t

    return velocity


torch.manual_seed(SEED)
collection = butterfly(150)
drawn_perfect = walk_back(static[:1500], 100, perfect(collection))[-1]
drawn_network = path[-1][:1500]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
scatter(axes[0], collection, "the collection, 150 points", size=9)
scatter(axes[1], drawn_perfect, "1,500 drawings of the perfect model", "dec", size=9)
scatter(axes[2], drawn_network, "1,500 drawings of the network", "att", size=4)
plt.tight_layout()
plt.show()
gap = torch.cdist(drawn_perfect, collection).min(dim=1).values
print(f"from a perfect drawing to the nearest original: {gap.median():.4f} (median)")
```

<img class="tfs-output" src="/assets/posts/arch/15/output-07.png" alt="The perfect model only repeats its collection. Left, 150 points; in the middle, 1,500 drawings of the perfect model, all of them on the same 150 points; right, 1,500 drawings of the network, which fill in the butterfly between them." loading="lazy">

<pre class="tfs-printed" markdown="0"><code>from a perfect drawing to the nearest original: 0.0000 (median)</code></pre>

Fifteen hundred drawings, and nearly every one of them lies exactly on top of an original. The model with the best
possible loss is a photocopier.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Key point</p>

This isn't a quirk of the toy. Give the same formula the pictures of ImageNet and it will give you back
ImageNet. When a diffusion model draws something new, it's because the network *failed* to reach the minimum of its
own loss.
</div>

It had too few weights, or too little time, or it is built so that some mistakes come easier to it than others, or it
saw so many pictures that it was cheaper to learn what wings are than to learn all of them one by one.

Xiangming Gu and colleagues took this apart carefully<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Gu, X., Du, C., Pang, T., Li, C., Lin, M., &amp; Wang, Y. (2023). On memorization in diffusion models. TMLR 2025.">7</a>]</sup>. They trained a U-Net on small pictures, 32×32, ten times longer than is usual.

Trained on ten or twenty thousand pictures, it copied next to nothing. Trained on a thousand, it copied more than nine times out of ten.

We have a thousand butterflies. We'll come back to that number in section 8.

## 4. The older road, DDPM

DiT was born a little too early for straight lines. It stands on *denoising diffusion*, DDPM for short, the recipe of
2020 that made diffusion work<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Ho, J., Jain, A., &amp; Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS 2020.">8</a>]</sup>. You only need two things about
it to read DiT's weights.

The way from picture to noise is an arc there, and it's cut into a thousand steps:

$$\mathbf{z}_t = \sqrt{\bar\alpha_t}\,\mathbf{x} + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\varepsilon}, \qquad
\bar\alpha_t = \prod_{s \le t} (1 - \beta_s),$$

where $$\beta_s$$ is how much noise step $$s$$ adds, from 0.0001 at the first step to 0.02 at the last, and $$\bar\alpha_t$$
is how much of the picture's variance is left after $$t$$ steps. The network predicts the noise
$$\boldsymbol{\varepsilon}$$, not the velocity. From the noise you get the picture and from the picture you get the
velocity, so it's the same knowledge written down in another way.

```python
betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
kept = torch.cumprod(1 - betas, dim=0).float()  # the share of the picture's variance left

k = int(some[10])
eps = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(SEED))
moments = [0.1, 0.3, 0.5, 0.7, 0.9]
straight = [(1 - t) * latents[k : k + 1] + t * eps for t in moments]
arc = []
for t in moments:
    a = kept[int(1000 * t)]
    arc.append(a.sqrt() * latents[k : k + 1] + (1 - a).sqrt() * eps)
pictures = decode(torch.cat(straight + arc))
fig = plt.figure(figsize=(13, 4.3))
for i, picture in enumerate(pictures):
    ax = fig.add_axes([0.36 + 0.128 * (i % 5), 0.5 - 0.5 * (i // 5), 0.123, 0.44])
    ax.imshow(picture)
    ax.axis("off")
    road = "straight" if i < 5 else "DDPM"
    ax.set_title(f"{road}, t = {moments[i % 5]}", fontsize=9)
ax = fig.add_axes([0.04, 0.12, 0.27, 0.78])
t = np.linspace(0, 1, 1000)
ax.plot(t, 1 - t, color=COLORS["data"], label="picture, straight road")
ax.plot(t, t, color=COLORS["att"], label="noise, straight road")
ax.plot(t, kept.sqrt(), "--", color=COLORS["data"], label="picture, DDPM")
ax.plot(t, (1 - kept).sqrt(), "--", color=COLORS["att"], label="noise, DDPM")
ax.set_xlabel("t")
ax.set_title("how much of each is in the mixture", fontsize=10)
ax.set_ylim(0, 1.45)
ax.set_yticks([0, 0.5, 1])
ax.legend(frameon=False, fontsize=8, loc="upper center", ncols=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-08.png" alt="The straight road and DDPM&#x27;s. Left, the shares of picture and noise over time; right, a butterfly in noise at five moments on each road." loading="lazy">

DDPM drowns the butterfly much earlier. Halfway along the straight road you can still tell what it was, halfway along
DDPM's you can't, and the whole second half of the thousand steps is spent on pictures in which there is almost
nothing left to see.

It's an arc because the squares of the two shares always add up to 1, like the coordinates of a point on a circle. Even a walker that knows its partner has to keep turning there, and turns have to be taken in small steps.

On the straight road only the bends of section 2 are left, and that's what the Stable Diffusion 3 team was hoping for when they switched.

If you were expecting grey static, the coloured shards come from the decoder. The noise was added to the latent, and
the decoder makes a picture out of anything you give it.

## 5. DiT, a ViT that is told how noisy the picture is

The body of DiT you know already. Cut the 32×32 latent into patches of 2×2, and you have 256 squares of 16 numbers each. Project each one to a vector, add positions, run the Transformer encoder of lesson 11.

At the end a linear layer turns every vector back into a 2×2 patch. There's no class token, and the whole picture is corrected at once.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/tokens-light.png" width="760" alt="From a latent to tokens and back. A latent of 4 channels by 32 by 32 numbers is cut into 2 by 2 patches; each patch is 16 numbers, projected to a vector; there are 256 of them. After the blocks a linear layer turns every vector back into 16 numbers, and the patches are put back in place" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/tokens-dark.png" width="760" alt="From a latent to tokens and back. A latent of 4 channels by 32 by 32 numbers is cut into 2 by 2 patches; each patch is 16 numbers, projected to a vector; there are 256 of them. After the blocks a linear layer turns every vector back into 16 numbers, and the patches are put back in place" loading="lazy">

What's left is the one question ViT never had to ask. How do you tell the network that this is moment 700 of 1,000 and that the thing under the noise is supposed to be a monarch?

The time becomes a vector the way positions did in the first Transformer, through sines and cosines, and a class has a vector of its own, like a word. But where do they go in?

You could put the time and the class into the sequence as two more tokens. You could give every block an extra cross-attention, like the decoder of [lesson 5](https://modelsofmind.com/blog/2026/transformer-architectures-05-t5/).

Peebles and Xie tried both, and then something odder, and the odder thing won. The numbers in the picture are FID, a measure of how far the drawings are from real photos, the smaller the better.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/blocks-light.png" width="760" alt="Four ways to tell a block the time and the class, and the Fréchet distance each reached after 400,000 steps, lower is better. As two extra tokens in the sequence, 35.24. Through an extra cross-attention, 26.14. By computing the layer norms&#x27; scale and shift, adaLN, 25.21. The same with gates that start at zero, adaLN-Zero, 19.47" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/blocks-dark.png" width="760" alt="Four ways to tell a block the time and the class, and the Fréchet distance each reached after 400,000 steps, lower is better. As two extra tokens in the sequence, 35.24. Through an extra cross-attention, 26.14. By computing the layer norms&#x27; scale and shift, adaLN, 25.21. The same with gates that start at zero, adaLN-Zero, 19.47" loading="lazy">

The winner leaves the sequence alone and goes for the layer norm. A layer norm brings every token to mean 0 and spread 1, and then normally multiplies by a learned scale and adds a learned shift, the same for every input.

In DiT these numbers aren't learned directly. A linear layer computes them from the time and the class, afresh for every picture, every moment and every block. This is called adaptive layer norm, adaLN for short:

$$\mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha} \odot \mathrm{Attention}\big((1 + \boldsymbol{\gamma}) \odot
\mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}\big), \qquad
(\boldsymbol{\beta}, \boldsymbol{\gamma}, \boldsymbol{\alpha}) = \mathbf{W}\,\mathrm{SiLU}(\mathbf{c}).$$

Here $$\mathbf{c}$$ is the sum of the time's vector and the class's vector, $$\boldsymbol{\beta}$$ is the shift,
$$\boldsymbol{\gamma}$$ the scale, and $$\boldsymbol{\alpha}$$ the *gate*, which decides how much of what the layer has
computed gets into the stream. The MLP gets three vectors of its own, which makes six per block. All tokens get the
same six. Think of a sound engineer at a mixing desk. She can't play a note, and everything you hear has gone through
her hands. In papers and in code this is called *modulation*, in case you go looking for it. (The letters are the
paper's. They have nothing to do with the $$\alpha$$ and $$\beta$$ of section 4.)

*Zero* in adaLN-Zero is about the first second of training. $$\mathbf{W}$$ starts as a matrix of zeros, so every gate is closed and every block returns exactly what it was given.

The network begins with every fader down and pushes them up as it finds a use for them. It isn't stuck.

The last layer starts at zero as well, but it gets a gradient from the first step, and once it has moved, the gates get theirs. In the paper adaLN beat the cross-attention by a point, and with the zeros it was almost seven.

```python
def time_features(t, dim=256, less=0):  # `less` is for the check in section 6
    half = dim // 2
    powers = torch.arange(half, device=t.device) / (half - less)
    rates = torch.exp(-math.log(10000) * powers)
    angles = t[:, None].float() * rates
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def grid_positions(d, side):  # half of the vector for the column, half for the row
    def waves(place, d):
        rates = 1 / 10000 ** (torch.arange(d // 2).double() / (d / 2))
        angles = place.flatten().double()[:, None] * rates
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    line = torch.arange(side)
    rows, columns = torch.meshgrid(line, line, indexing="ij")
    return torch.cat([waves(columns, d // 2), waves(rows, d // 2)], dim=1).float()


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out(x.transpose(1, 2).reshape(b, n, d))
```

And the block itself. The layer norms have no weights of their own (`elementwise_affine=False`), because their scale
and shift come from outside.

```python
class DiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)  # the mixing desk

    def forward(self, x, c):
        six = self.to_six(F.silu(c)).chunk(6, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2 = six
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        h = self.fc1(modulate(self.norm2(x), shift2, scale2))
        return x + gate2[:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class DiT(nn.Module):
    def __init__(self, d, layers, heads, classes, out=4, side=32, patch=2):
        super().__init__()
        self.patch, self.out = patch, out
        self.patch_embed = nn.Conv2d(4, d, kernel_size=patch, stride=patch)
        positions = grid_positions(d, side // patch)[None]
        self.register_buffer("pos", positions, persistent=False)
        self.time1, self.time2 = nn.Linear(256, d), nn.Linear(d, d)
        self.label = nn.Embedding(classes + 1, d)  # the last one means "no class given"
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.to_two = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, patch * patch * out)

    def condition(self, t, label):
        return self.time2(F.silu(self.time1(time_features(t)))) + self.label(label)

    def unpatchify(self, x):
        b, side, p = len(x), int(x.shape[1] ** 0.5), self.patch
        x = x.view(b, side, side, p, p, self.out).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.out, side * p, side * p)

    def forward(self, z, t, label):  # t from 0 to 1,000
        x = self.patch_embed(z).flatten(2).transpose(1, 2) + self.pos
        c = self.condition(t, label)
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.to_two(F.silu(c)).chunk(2, dim=-1)
        return self.unpatchify(self.head(modulate(self.norm(x), shift, scale)))
```

PyTorch fills new layers with small random numbers, so the zeros have to be put in by hand, in every mixing desk and
in the last layer. Let's check that an untrained DiT does nothing at all.

```python
def start(model, zero=True):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    nn.init.xavier_uniform_(model.patch_embed.weight.view(len(model.pos[0, 0]), -1))
    for layer in [model.label, model.time1, model.time2]:
        nn.init.normal_(layer.weight, std=0.02)
    if zero:
        for layer in [*(block.to_six for block in model.blocks), model.to_two, model.head]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


torch.manual_seed(SEED)
newborn = start(DiT(384, 12, 6, classes=8))
z, t, y = latents[:2], torch.tensor([100.0, 900.0]), torch.tensor([0, 5])
with torch.no_grad():
    x = newborn.patch_embed(z).flatten(2).transpose(1, 2) + newborn.pos
    through = newborn.blocks[0](x, newborn.condition(t, y))
    answer = newborn(z, t, y)
print("tokens:", tuple(x.shape), " answer:", tuple(answer.shape))
print("the first block changes nothing:", torch.equal(through, x))
print("the answer before training:", answer.abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>tokens: (2, 256, 384)  answer: (2, 4, 32, 32)
the first block changes nothing: True
the answer before training: 0.0</code></pre>

## 6. Meta's DiT-XL/2 draws a monarch

Now the real one. Meta published DiT-XL/2, where XL is the size and 2 the patch, trained on ImageNet's thousand classes for seven million steps.

The licence is CC BY-NC, so play with it as much as you like and don't build a business on it. Six of the thousand classes are butterflies, which is why we're here.

We load the weights into our class. The names are different, the numbers fit.

Two things will puzzle you if you open the file. It holds 28 identical copies of the small layers for the time and the class, one per block, and we take one.

Meta's model also gives out eight channels where we expected four. The other four say how unsure it is of each step, and the sampler we're going to use doesn't ask.

```python
REPO = "facebook/DiT-XL-2-256"


def rename(state):
    table = {"attn.out": "attn1.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2"}
    table["to_six"] = "norm1.linear"
    first = "transformer_blocks.0.norm1.emb."
    pairs = {"patch_embed": "pos_embed.proj", "to_two": "proj_out_1", "head": "proj_out_2"}
    pairs["time1"] = first + "timestep_embedder.linear_1"
    pairs["time2"] = first + "timestep_embedder.linear_2"
    ours = {"label.weight": state[first + "class_embedder.embedding_table.weight"]}
    for kind in ["weight", "bias"]:
        for name, theirs in pairs.items():
            ours[f"{name}.{kind}"] = state[f"{theirs}.{kind}"]
        for i in range(28):
            old, new = f"transformer_blocks.{i}.", f"blocks.{i}."
            qkv = [state[f"{old}attn1.to_{letter}.{kind}"] for letter in "qkv"]
            ours[f"{new}attn.qkv.{kind}"] = torch.cat(qkv)
            for name, theirs in table.items():
                ours[f"{new}{name}.{kind}"] = state[f"{old}{theirs}.{kind}"]
    return ours
```

```python
if SMOKE:  # a small model with random weights stands in for Meta's
    xl = start(DiT(96, 4, 4, classes=1000, out=8), zero=False)
else:
    with torch.device("meta"):
        xl = DiT(1152, 28, 16, classes=1000, out=8)
    file = hf_hub_download(REPO, "transformer/diffusion_pytorch_model.bin")
    state = torch.load(file, map_location="cpu", weights_only=True)
    print(xl.load_state_dict(rename(state), assign=True))
    del state
    xl.pos = grid_positions(1152, 16)[None]
xl = xl.to(device).eval().requires_grad_(False)
size = sum(p.numel() for p in xl.parameters())
desks = sum(p.numel() for block in xl.blocks for p in block.to_six.parameters())
print(f"{size / 1e6:.0f} million weights, of them {desks / size:.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
675 million weights, of them 33% in the mixing desks</code></pre>

Before we believe a single picture, a check. The `diffusers` library has the same model, so both get the same noise and have to give the same answer. There's one catch.

Meta's code divides the exponents of the sines by 128, the library by 127, so for the check, and only for the check, we do as the library does.

```python
if not SMOKE:
    from diffusers import DiTTransformer2DModel

    theirs = DiTTransformer2DModel.from_pretrained(
        REPO, subfolder="transformer", use_safetensors=False)
    theirs = theirs.to(device).eval()
    z = torch.randn(2, 4, 32, 32, device=device)
    t, y = torch.tensor([500, 20], device=device), torch.tensor([323, 207], device=device)
    metas = time_features
    with torch.no_grad():
        answer = theirs(z, timestep=t, class_labels=y).sample
        print(f"a typical number in the answer: {answer.abs().mean():.1f}")
        for less, way in [(0, "as Meta counts"), (1, "as the library counts")]:
            time_features = functools.partial(metas, less=less)
            gap = (xl(z, t, y) - answer).abs().max()
            print(f"{way}, the two differ by up to {gap:.0e}")
    time_features = metas
    del theirs
```

<pre class="tfs-printed" markdown="0"><code>a typical number in the answer: 0.5
as Meta counts, the two differ by up to 6e-02
as the library counts, the two differ by up to 2e-06</code></pre>

The same model. What looks like a trifle in the sines can move the answer by a tenth of a typical number, so if your
numbers ever refuse to match a library's, look in the most boring function first.

And look at the mixing desks again. A third of the model sits in the layers that compute scales, shifts and gates, and never sees a single patch.

The people who came later noticed. In FLUX.2, which we run at the end, blocks of one kind share their desks, and hardly anything is left of that third.

To draw, we walk back along DDPM's road. At every step the network names the noise, we subtract it and get a guess of the finished picture, and then put the same noise back, only as much of it as belongs to the next moment.

This is the sampler called DDIM<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Reference 9: Song, J., Meng, C., &amp; Ermon, S. (2020). Denoising diffusion implicit models. ICLR 2021.">9</a>]</sup>. It doesn't mind skipping, so we cross the thousand moments in fifty strides.

There's one more trick, and for years no image generator was worth looking at without it. During training the class was hidden one time in ten, so the same network can also draw *something*, no matter what.

Ask it twice, with the class and without, and take the difference. This is the direction in which a picture gets more like a monarch. Then walk further in that direction than the network suggested:

$$\tilde{\boldsymbol{\varepsilon}} = \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) + g \cdot \big(
\boldsymbol{\varepsilon}_\theta(\mathbf{z}, c) - \boldsymbol{\varepsilon}_\theta(\mathbf{z}, \varnothing) \big).$$

This is *classifier-free guidance*<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Reference 10: Ho, J., &amp; Salimans, T. (2022). Classifier-free diffusion guidance. arXiv.">10</a>]</sup>. With $$g = 1$$ you get
the honest model, with $$g > 1$$ a caricature of the class, and people like caricatures.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/guidance-light.png" width="760" alt="Classifier-free guidance as arrows. From the noisy picture one arrow shows the network&#x27;s answer without a class, another its answer for a monarch. The difference between them is multiplied by g and added to the first, so that with g = 4 the final direction points far beyond the monarch arrow" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/guidance-dark.png" width="760" alt="Classifier-free guidance as arrows. From the noisy picture one arrow shows the network&#x27;s answer without a class, another its answer for a monarch. The difference between them is multiplied by g and added to the first, so that with g = 4 the final direction points far beyond the monarch arrow" loading="lazy">

```python
NOTHING = 1000  # the class "no class given"
kept = kept.to(device)


@torch.no_grad()
def draw_xl(noise, label, guidance=4.0, steps=50, swap=None, watch=False):
    z, seen = noise.to(device), []
    label = torch.as_tensor(label, device=device).expand(len(z))
    times = torch.linspace(999, 0, steps).long().tolist() + [None]
    for i, (now, after) in enumerate(zip(times[:-1], times[1:])):
        if swap and i == swap[0]:  # change of plan: from this step on, another class
            label = torch.full_like(label, swap[1])
        both = torch.cat([label, torch.full_like(label, NOTHING)])
        t = torch.full((len(both),), now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            eps = xl(torch.cat([z, z]), t, both)[:, :4].float()
        given, free = eps.chunk(2)
        eps = free + guidance * (given - free)
        picture = (z - (1 - kept[now]).sqrt() * eps) / kept[now].sqrt()
        seen.append(torch.stack([z[0], picture[0]]).cpu())
        level = kept[after] if after is not None else torch.tensor(1.0)
        z = level.sqrt() * picture + (1 - level).sqrt() * eps
    return (z, seen) if watch else z
```

```python
kinds = {321: "admiral", 322: "ringlet", 323: "monarch"}
kinds |= {324: "cabbage butterfly", 325: "sulphur butterfly", 326: "lycaenid"}
torch.manual_seed(3)
static = torch.randn(6, 4, 32, 32)
steps = 4 if SMOKE else 50
strengths = [4.0] if SMOKE else [1.0, 1.5, 4.0, 8.0]
drawn = [decode(draw_xl(static, list(kinds), g, steps)) for g in strengths]
titles = [f"{kind}, g = {g}" for g in strengths for kind in kinds.values()]
show(np.concatenate(drawn), titles, columns=6, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-09.png" alt="Six butterflies of ImageNet at four strengths of guidance. At 1 they are a little sloppy, at 4 clear and large, at 8 their colours are too strong." loading="lazy">

Every column starts from the same noise, so you can watch what guidance does to one and the same picture. At 1 the butterflies are plausible and a bit sloppy.

At 4 each has become a very good example of itself, and the background has gone soft to keep out of the way. At 8 the colours scream.

In the paper's table the best score belongs to a mere 1.5, an FID of 2.27 against 9.62 without guidance.

FID, the Fréchet distance, compares two crowds, tens of thousands of drawings and a great many photos, and it punishes bad pictures and a lack of variety alike. Guidance mends the first and spoils the second, so a little of it is best.

The pictures the authors picked to show you were drawn with 4. Nobody looks at tens of thousands of drawings. You look at one, and you want it to be a good one.

Look at one drawing from the inside. The upper row is what the network is given, the lower one what it believes the
finished picture to be, at ten moments out of fifty.

```python
final, seen = draw_xl(static[2:3], 323, steps=steps, watch=True)
picks = np.linspace(0, steps - 1, min(10, steps)).round().astype(int)
given = decode(torch.stack([seen[i][0] for i in picks]))
believed = decode(torch.stack([seen[i][1] for i in picks]))
titles = [f"step {i + 1}" for i in picks] + [""] * len(picks)
show(np.concatenate([given, believed]), titles, columns=len(picks), width=1.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-10.png" alt="One monarch in ten moments out of fifty. Above, what the network is given, from noise to picture; below, what it believes the finished picture to be, from a brown smudge on green to a monarch." loading="lazy">

The first picture of the lower row is a mess. To get at the guess you divide by the picture's share of the mixture, and at that moment it's almost nothing.

Then there's a brown smudge in the middle of a green one, something like the average of all monarchs in all meadows. Then comes a wing, then the veins and the spots on the edge, and the antennae and the last of the colour come at the end.

It works from the large to the small without being told to. Noise drowns the fine detail first and the large shapes last, so on the way back the large shapes come up first.

So at some step the model must be deciding what it's going to draw, and we can find out when. Begin a monarch, and
after a few steps ask for a cabbage butterfly instead.

```python
moments = [0, 1, 2, 3] if SMOKE else [0, 6, 9, 12, 15, 20, 25, 30, 40, 50]
swapped = [draw_xl(static[2:3], 323, steps=steps, swap=(m, 324)) for m in moments]
titles = [f"monarch for {m} steps" for m in moments]
show(decode(torch.cat(swapped)), titles, columns=5, width=2.0)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-11.png" alt="A monarch changed into a cabbage butterfly after 0 to 50 steps. Changed early, it is a white butterfly; then a white butterfly on an orange flower; then the monarch&#x27;s large wing painted over in pale green; changed late, a monarch." loading="lazy">

My favourite picture of this lesson. Change your mind after six steps and you get a cabbage butterfly, as if nothing
had happened. Change it after forty and it's too late, this is a monarch and it will stay one.

In between, from nine steps to fifteen, the network is stuck with an orange thing in the middle of the picture and an order for a white butterfly. And it finds a way out.

The orange thing becomes a flower, and the cabbage butterfly sits down on it. A little later the large wing is there already and can't be wished away. So the wing stays and is painted over, and after thirty steps the old paint shows through.

So the model settles on a subject early and spends the rest of the time on details. An image editor that starts from your photo adds noise to it and walks back from there, and the slider called "strength" sets how far back towards the noise your photo is sent.

A little, and only the veins can change. A lot, and your monarch may come home as a flower.

Now look inside the mixing desks.

```python
moments = torch.arange(0, 1000, 25, device=device)
with torch.no_grad():
    asked = F.silu(xl.condition(moments, torch.full_like(moments, 323)))
    silent = F.silu(xl.condition(moments, torch.full_like(moments, NOTHING)))
    desk = torch.stack([block.to_six(asked) for block in xl.blocks])  # (28, 40, 6 d)
    plain = torch.stack([block.to_six(silent) for block in xl.blocks])
parts = desk.unflatten(-1, (6, -1))
changes = (desk - plain).unflatten(-1, (6, -1))
charts = {
    "gate after attention": parts[:, :, 2].abs().mean(-1),
    "gate after the MLP": parts[:, :, 5].abs().mean(-1),
    "what the class changes in the scales": changes[:, :, [1, 4]].abs().mean((-1, -2)),
}
warm = LinearSegmentedColormap.from_list("warm", [COLORS["card"], COLORS["att"]])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (title, values) in zip(axes, charts.items()):
    extent = [0, 1000, 0.5, len(values) + 0.5]
    image = ax.imshow(
        values.float().cpu(), aspect="auto", origin="lower", cmap=warm, extent=extent
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("t, from a clean picture to pure noise")
    ax.grid(False)
    plt.colorbar(image, ax=ax)
axes[0].set_ylabel("block")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-12.png" alt="What the mixing desks do in each block at each moment. Heatmaps with the 28 blocks as rows and time as columns. The gates are widest in blocks 24 to 27, the class counts most in blocks 6 to 17." loading="lazy">

Here the rows are blocks and the columns are moments. Drawing goes from right to left.

The gates of the late blocks are the widest, all but the very last, and they open wider still as the picture gets clean. My guess is that this is where the veins are drawn.

The class is heard best between the sixth block and the seventeenth, and it's just as loud at every moment. At the
fortieth step it shouts "cabbage butterfly" as it did at the first. By then there's just too much monarch
in the picture.

## 7. Your own DiT, on a thousand butterflies

DiT-XL saw more than a million photos and needed a pod of TPUs. We have a thousand photos and one borrowed graphics
card from 2018. So we take the smallest DiT of the paper, S/2, with 12 blocks and vectors of 384, and the straight
road in place of DDPM's.

It needs classes, or there'll be nothing to ask for. The names won't do, because almost every butterfly has its own. But colours will.

We take the average colour of the wings and let *k-means* sort the thousand into eight heaps, in the colour space CIELAB, where equal distances look more or less equally large to the eye.

```python
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans

COLOURS = 4 if SMOKE else 8
colours = rgb2lab(images / 255.0)
wings = images.min(axis=-1) < 235  # everything that isn't the white page
average = np.stack([c[w].mean(axis=0) for c, w in zip(colours, wings)])
heaps = KMeans(COLOURS, n_init=10, random_state=SEED).fit(average)
label = torch.tensor(heaps.labels_).long()
paint = lab2rgb(heaps.cluster_centers_[None])[0]

fig, axes = plt.subplots(COLOURS, 13, figsize=(13, COLOURS * 1.0))
for c in range(COLOURS):
    members = np.flatnonzero(heaps.labels_ == c)
    axes[c, 0].imshow(paint[c][None, None])
    axes[c, 0].set_title(f"{c}: {len(members)} pictures", fontsize=8)
    for ax, i in zip(axes[c, 1:], members):
        ax.imshow(images[i])
    for ax in axes[c]:
        ax.axis("off")
plt.tight_layout(pad=0.2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-13.png" alt="The butterflies sorted into eight heaps by colour. Each row shows the average colour of a heap, the number of pictures in it and twelve of its butterflies. One photo in the last row has a ruler in it." loading="lazy">

There's no blue heap. Blue butterflies are rare in this drawer, and the brightest of them has landed among the greyish browns, because an average knows nothing about a black border.

It'll do. We want orders the model can tell apart, and these are.

A tenth of the butterflies we set aside and never show to the model. We'll need them as witnesses later. The others go
in twice, as they are and mirrored.

The training step is the one from the toy in section 2. Housekeeping aside, three things are different. One label in ten is replaced by "nothing", so that guidance will work.

The times aren't picked evenly, they follow the recipe of Stable Diffusion 3, a normal random number squeezed through a sigmoid, which favours the middle moments. At the ends there's little to learn, either the picture is almost there or there's nothing of it.

And next to the model goes a shadow, a running average of its weights (the papers call it EMA). It jitters less than the model itself, and it's the shadow that will draw. The model expects the time from 0 to 1,000, as Meta's does, hence the `1000 * t`.

```python
order = np.random.default_rng(SEED).permutation(len(images))
held, shown = order[: len(order) // 10], order[len(order) // 10 :]
mirrored = encode(images[:, :, ::-1].copy())
train_z = torch.cat([latents[shown], mirrored[shown]]).to(device)
train_y = torch.cat([label[shown], label[shown]]).to(device)
seen = shown[: len(held)]  # as many of the others, to compare
print("to learn from:", len(shown), "and their reflections; set aside:", len(held))


def flow_loss(model, z, y, t, eps):
    road = t[:, None, None, None]
    guess = model((1 - road) * z + road * eps, 1000 * t, y)
    return ((guess - (eps - z)) ** 2).mean(dim=(1, 2, 3))


@torch.no_grad()
def exam(model, rows):  # the same noise and the same moments every time
    z, y, scores = latents[rows].to(device), label[rows].to(device), []
    rng = torch.Generator(device).manual_seed(0)
    eps = torch.randn(z.shape, generator=rng, device=device)
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            t = torch.full((len(z),), t, device=device)
            scores.append(flow_loss(model, z, y, t, eps).mean().item())
    return np.mean(scores)
```

<pre class="tfs-printed" markdown="0"><code>to learn from: 900 and their reflections; set aside: 100</code></pre>

```python
def step_rate(step, peak=3e-4, warmup=200):
    return peak * min(1, step / warmup)


def train(model, steps, album=None, marks=(), look=None, quiet=False, batch=64):
    all_z, all_y = album or (train_z, train_y)
    shadow = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    diary, losses, begun = [], [], time.time()
    for step in range(1, steps + 1):
        pick = torch.randint(len(all_z), (batch,), device=device)
        z, y = all_z[pick], all_y[pick].clone()
        y[torch.rand(batch, device=device) < 0.1] = COLOURS  # one in ten has no class
        t = torch.randn(batch, device=device).sigmoid()
        optimizer.param_groups[0]["lr"] = step_rate(step)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            loss = flow_loss(model, z, y, t, torch.randn_like(z)).mean()
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        keep = min(0.9995, (1 + step) / (10 + step))  # a short memory at first
        with torch.no_grad():
            for slow, fast in zip(shadow.parameters(), model.parameters()):
                slow.lerp_(fast, 1 - keep)
        losses.append(loss.item())
        if step in marks:
            scores = [exam(shadow, seen), exam(shadow, held)]
            diary.append([step, np.mean(losses[-250:]), *scores])
            if look:
                look(shadow, step)
            minutes = (time.time() - begun) / 60
            if not quiet:
                print(f"step {step:6,}  loss {diary[-1][1]:.3f}  {minutes:4.1f} min")
    return shadow, pd.DataFrame(diary, columns=["step", "loss", "shown", "set aside"])
```

And the way back, from noise to a butterfly, is `walk_back` of section 2 with guidance added.

```python
@torch.no_grad()
def draw(model, noise, y, steps=50, guidance=2.0):
    z, times = noise.to(device), torch.linspace(1, 0, steps + 1).tolist()
    y = torch.as_tensor(y, device=device).expand(len(z))
    for now, after in zip(times[:-1], times[1:]):
        t = torch.full((len(z),), 1000 * now, device=device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            free = model(z, t, torch.full_like(y, COLOURS))
            v = free + guidance * (model(z, t, y) - free)
        z = z - (now - after) * v.float()
    return z
```

First a small argument with the paper. Do the zeros in adaLN-Zero matter, or is it a nice story? Two newborn models,
the same in everything except how the mixing desks and the last layer are filled at the start, five hundred steps
each.

```python
shape = (96, 2, 4) if SMOKE else (384, 12, 6)
trial = 20 if SMOKE else 500
every = range(trial // 10, trial + 1, trial // 10)
fig, ax = plt.subplots(figsize=(7, 3.4))
starts = [(True, "att", "gates start at zero"), (False, "data", "random start")]
for zero, color, name in starts:
    torch.manual_seed(SEED)
    model = start(DiT(*shape, classes=COLOURS), zero).to(device)
    _, diary = train(model, trial, marks=every, quiet=True)
    ax.plot(diary["step"], diary["set aside"], "o-", color=COLORS[color], label=name)
    final = diary["set aside"].iloc[-1]
    print(f"{name:20s} loss on the butterflies set aside: {final:.3f}")
ax.set_xlabel("step")
ax.set_ylabel("loss, butterflies set aside")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gates start at zero  loss on the butterflies set aside: 0.514
random start         loss on the butterflies set aside: 0.551</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/output-14.png" alt="Zeros against random numbers at the start. Two loss curves over 500 steps. The zeros start slower, catch up by about step 200 and stay a little lower." loading="lazy">

The zeros start slower, because at first most of the network is shut. By step 200 they've caught up, and from there on they stay ahead.

It's one run of each, so I wouldn't bet on the last digit. But the paper saw something similar on a much larger scale, and there it was worth almost six points of FID.

Now the long run, about half an hour. We stop a few times on the way and let the shadow draw eight
butterflies, one of every colour, always from the same noise.

```python
rng = torch.Generator("cpu").manual_seed(1)
same_noise = torch.randn(8, 4, 32, 32, generator=rng)
same_colours = torch.arange(8) % COLOURS
diary_pictures = {}


def look(shadow, step):
    diary_pictures[step] = decode(draw(shadow, same_noise, same_colours, steps=25))


torch.manual_seed(SEED)
mine = start(DiT(*shape, classes=COLOURS)).to(device)
size = sum(p.numel() for p in mine.parameters())
print(f"{size / 1e6:.1f} million weights")
total = 40 if SMOKE else 5000
marks = [10, 40] if SMOKE else [250, 500, 1000, 2000, 3000, 4000, 5000]
mine, diary = train(mine, total, marks=marks, look=look)
```

<pre class="tfs-printed" markdown="0"><code>32.5 million weights
step    250  loss 1.139   1.4 min
step    500  loss 0.550   2.9 min
step  1,000  loss 0.478   5.7 min
step  2,000  loss 0.434  11.3 min
step  3,000  loss 0.409  16.8 min
step  4,000  loss 0.391  22.4 min
step  5,000  loss 0.373  28.0 min</code></pre>

```python
pages = list(diary_pictures)
titles = [f"step {s:,}" if k == 0 else "" for s in pages for k in range(8)]
show(np.concatenate(list(diary_pictures.values())), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-15.png" alt="Eight butterflies drawn at seven moments of the training. From mosaics after 250 steps to butterflies with veins and antennae after 5,000. Over the second one, a pale butterfly, hangs a strip with marks like a ruler&#x27;s." loading="lazy">

After 250 steps they look like something the cat brought in. The network knows that there are two sides and that they are alike, and the rest is mosaic. You can see the patches.

After a thousand the outline is settled. Then come the borders of the wings, the veins, the antennae. And because the noise in a column is always the same, you can follow one butterfly as it grows up.

The second one has had a hard childhood. Over its head hangs a pale strip with marks on it, and the network isn't to
blame. In some of the museum's photographs there is a ruler or a label (look for the ruler in the last heap above),
and how should it know that they don't belong to the butterfly?

```python
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for column, color in [("shown", "att"), ("set aside", "dec")]:
    ax.plot(diary["step"], diary[column], "o-", color=COLORS[color], label=column)
ax.set_xlabel("step")
ax.set_ylabel("loss, same noise, same moments")
ax.legend(frameon=False)
plt.show()
print(diary.round(3).to_string(index=False))
```

<img class="tfs-output" src="/assets/posts/arch/15/output-16.png" alt="The loss on butterflies shown and set aside. Both curves fall together at first. Later the one for the shown butterflies keeps falling and the other flattens out." loading="lazy">

<pre class="tfs-printed" markdown="0"><code> step  loss  shown  set aside
  250 1.139  0.634      0.609
  500 0.550  0.532      0.514
 1000 0.478  0.488      0.474
 2000 0.434  0.452      0.446
 3000 0.409  0.432      0.435
 4000 0.391  0.415      0.430
 5000 0.373  0.399      0.430</code></pre>

At first the two curves go down together. What the network learns about one butterfly is good for all of them. After about three thousand steps they part.

The loss on the butterflies it has been shown keeps falling, and on the others it has almost stopped. From there on the network is learning *these* butterflies, and section 3 has told us where that road ends.

The loss on the others isn't rising yet, so five thousand steps are still fine. I wouldn't go much further. (The ones set aside happen to be a little easier, so look at the slopes and not at which curve is lower.)

The drawings alone won't warn you. They only get prettier.

```python
rng = torch.Generator("cpu").manual_seed(7)
fresh = torch.randn(8, 4, 32, 32, generator=rng)
rows, titles = [], []
for g in [2.0] if SMOKE else [1.0, 2.0, 4.0]:
    rows.append(decode(draw(mine, fresh, torch.arange(8) % COLOURS, guidance=g)))
    titles += [f"colour {c % COLOURS}, g = {g:.0f}" for c in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-17.png" alt="Eight colours at three strengths of guidance. The same noise in every column; with more guidance the colours get stronger." loading="lazy">

You ask for a colour and you get it. Without guidance ($$g = 1$$) it's roughly the colour you asked for, and now and then a butterfly falls to pieces, like the last one.

With 2 it holds together. With 4 the colours are laid on thick. I'd stay at 2.

```python
counts = [1, 2] if SMOKE else [1, 2, 4, 8, 16, 50]
strip = [decode(draw(mine, fresh[:6], torch.arange(6) % COLOURS, steps=n)) for n in counts]
titles = [f"{n} step" + "s" * (n > 1) if k == 0 else "" for n in counts for k in range(6)]
show(np.concatenate(strip), titles, columns=12, width=1.1)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-18.png" alt="Six butterflies drawn in 1 to 50 steps. After one step they are blurred, after 16 they hardly differ from those after 50." loading="lazy">

One step, and there's the dot again. Here it has wings. The photographers of the Smithsonian put every butterfly in the middle with its head up, so the average of all butterflies of one colour is a butterfly out of focus (in stronger colours than it should have, that's the guidance).

With eight steps you have to look twice to see what is missing, and after sixteen I can hardly find it.

## 8. Open the drawer

So, did it draw them or remember them? For every drawing we look for the nearest picture it was trained on.

Near in the latents, with the mirrored ones included. And we ask for the second nearest as well, because "near" means nothing by itself. Two plain white butterflies are always near each other.

Gu and colleagues count a drawing as a copy if the nearest original is at least three times closer than the second nearest. That's the rule we'll use.

```python
many = 16 if SMOKE else 200
rng = torch.Generator("cpu").manual_seed(11)
wishes = torch.randn(many, 4, 32, 32, generator=rng)
asked = torch.arange(many) % COLOURS
made = torch.cat([draw(mine, a, b) for a, b in zip(wishes.split(50), asked.split(50))])


def originals(z, book, rows):  # the two nearest; a mirror image is the same butterfly
    gaps = torch.cdist(z.flatten(1).float(), book.flatten(1).float())
    gaps = torch.stack(gaps.chunk(2, dim=1)).min(dim=0).values  # (drawings, butterflies)
    near = gaps.topk(2, largest=False)
    return near.values.cpu(), rows[near.indices[:, 0].cpu().numpy()]


gaps, source = originals(made, train_z, shown)
ratio = gaps[:, 0] / gaps[:, 1]
copies = (ratio < 1 / 3).float().mean()
print(f"copies by the one-third rule: {copies:.0%} of {many} drawings")
real_gaps, _ = originals(latents[held].to(device), train_z, shown)
real_ratio = real_gaps[:, 0] / real_gaps[:, 1]
copies = (real_ratio < 1 / 3).float().mean()
print(f"the same for real butterflies it never saw: {copies:.0%}")
print(f"nearest original, median distance: drawings {gaps[:, 0].median():.1f}", end=", ")
print(f"real butterflies {real_gaps[:, 0].median():.1f}")
```

<pre class="tfs-printed" markdown="0"><code>copies by the one-third rule: 0% of 200 drawings
the same for real butterflies it never saw: 0%
nearest original, median distance: drawings 36.6, real butterflies 37.2</code></pre>

```python
closest = ratio.argsort()
picks = closest[torch.linspace(0, many - 1, 8).long()]
top, bottom = decode(made[picks.to(device)]), images[source[picks.numpy()]]
titles = [f"drawn, ratio {ratio[i]:.2f}" for i in picks] + ["nearest original"] * 8
show(np.concatenate([top, bottom]), titles, columns=8, width=1.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-19.png" alt="Eight drawings and the nearest original to each. Most pairs share the kind of wing and the colours, but they are different butterflies." loading="lazy">

Not one copy. The nearest original is as far from a drawing as it is from a real butterfly that the network has never seen, and the second nearest is hardly any further (that's the ratio above each picture, close to 1).

The first pair has the lowest ratio of all two hundred, so if there were a copy, it would be this one. Look at it, and at the others. Mostly you see the family, the same kind of wing, often the same palette, and another butterfly.

So what about Gu's network, which copied nine times out of ten? It went through its thousand pictures forty thousand times.

Ours has seen each of its nine hundred about 350 times, half of them in the mirror. We simply stopped much earlier.

Only, a test that always says "no copies" isn't worth much. It could be blind. So let's raise a cheat. The same
network, the same recipe, but only sixteen butterflies to learn from.

```python
few = shown[:16]
book = torch.cat([latents[few], mirrored[few]]).to(device)
tags = torch.cat([label[few], label[few]]).to(device)
whose, growing = tags[torch.arange(len(wishes[:48])) % len(few)], {}


def catch(shadow, step):
    global source
    forged = draw(shadow, wishes[:48], whose, steps=25)
    gaps, source = originals(forged, book, few)
    copies = (gaps[:, 0] / gaps[:, 1] < 1 / 3).float().mean()
    print(f"step {step:5,}: copies {copies:4.0%} of {len(forged)} drawings")
    growing[step] = decode(forged[:8])


torch.manual_seed(SEED)
cheat = start(DiT(*shape, classes=COLOURS)).to(device)
marks = [10, 20] if SMOKE else [300, 600, 900, 1200, 1500]
_ = train(cheat, marks[-1], album=(book, tags), marks=marks, look=catch, quiet=True)
```

<pre class="tfs-printed" markdown="0"><code>step   300: copies   0% of 48 drawings
step   600: copies   6% of 48 drawings
step   900: copies  60% of 48 drawings
step 1,200: copies  81% of 48 drawings
step 1,500: copies 100% of 48 drawings</code></pre>

```python
stops = [marks[0], marks[1], marks[-1]]
rows = [growing[m] for m in stops] + [images[source[:8]]]
heads = [f"after {m} steps" for m in stops] + ["the original"]
titles = [head if k == 0 else "" for head in heads for k in range(8)]
show(np.concatenate(rows), titles, columns=8, width=1.55)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-20.png" alt="The same network with only sixteen butterflies to learn from. Three rows of drawings after 300, 600 and 1,500 steps, and under them the nearest originals. The last drawings look the same as the originals, down to a scrap of a label." loading="lazy">

After 300 steps it still draws butterflies of its own, rough ones. After 1,500 all it has is its sixteen originals,
with every spot in place and every torn edge, down to the scrap of a label over the last one. Only the collection was
smaller, so each butterfly came round about six thousand times.

The rule is a lenient judge. At 600 steps it finds only a few copies, and my eyes find a good many more.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trap</p>

The cheat's drawings are *better* than the honest ones. Sharper, with finer veins. If you judge a model by
its prettiest pictures, this is the one you'd choose.
</div>

Large models do it, too. In 2023 Nicholas Carlini and colleagues took the 350,000 pictures that occurred most often
in the training set of Stable Diffusion, had 175 million images drawn from their captions, and found 109 that were
copies<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Reference 11: Carlini, N., Hayes, J., Nasr, M., et al. (2023). Extracting training data from diffusion models. USENIX Security 2023.">11</a>]</sup>. That's very few, and each of them had been
somebody's picture.

So if you train on your own pictures, whether the model draws or remembers depends on how many there are, how often it sees them, how many of them are the same picture twice, and how big the model is.

Throw out the duplicates first. Then put a tenth aside, watch where the two curves part, and before you show anybody the results, open the drawer.

Most people don't train from scratch, they fine-tune an open model on twenty pictures of their own, with LoRA or without. Then the drawer is only twenty pictures deep, and it takes a minute to look.

## 9. Stable Diffusion 3 gives the words their own weights

Our model knows eight colours and not one word. A class is a number, and a number is easy to hand to a layer norm. "A blue butterfly on a red flower next to a glass teapot" is another matter.

Press the sentence into one vector and you'll get a blue teapot sooner or later, because one vector knows that there was something blue and something red, and has trouble remembering which was which.

The team of Stable Diffusion 3 uses the sentence twice<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Reference 12: Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow Transformers for high-resolution image synthesis. ICML 2024.">12</a>]</sup>. A
short summary of it goes to the layer norms together with the time, as the class did in DiT. The whole sentence, token
by token, goes into the attention.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/text-light.png" width="760" alt="What Stable Diffusion 3 reads. Two CLIP text encoders and T5 read the prompt. The pooled vectors of the two CLIPs, 768 and 1,280 numbers, make one vector of 2,048 that joins the time in the modulation. Their 77 token vectors, padded with zeros to 4,096 numbers, and T5&#x27;s 77 token vectors of 4,096 make a sequence of 154 tokens that goes to attention" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/text-dark.png" width="760" alt="What Stable Diffusion 3 reads. Two CLIP text encoders and T5 read the prompt. The pooled vectors of the two CLIPs, 768 and 1,280 numbers, make one vector of 2,048 that joins the time in the modulation. Their 77 token vectors, padded with zeros to 4,096 numbers, and T5&#x27;s 77 token vectors of 4,096 make a sequence of 154 tokens that goes to attention" loading="lazy">

Three encoders read the prompt, two CLIPs and a T5, and the T5, the largest of them, can be left at home. The model was trained with each encoder switched off almost half of the time, so it copes.

People found the pictures equally beautiful with and without T5, but the lettering was noticeably worse without it. T5 knows how to spell.

Now there are two kinds of tokens in one Transformer, words and patches. They have about as much in common as a recipe and a cake. So each kind gets its own set of weights, its own layer norms, projections, MLP and mixing desk.

There's only one place where they meet. In the attention the two sequences are put end to end, and every patch can look at every word, and every word at every patch.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/mmdit-light.png" width="760" alt="The block of Stable Diffusion 3. Text and picture each have their own layer norms, projections, MLP and modulation. Only in the attention the two sequences are joined: every patch can look at every word and every word at every patch. Then they are separated again" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/mmdit-dark.png" width="760" alt="The block of Stable Diffusion 3. Text and picture each have their own layer norms, projections, MLP and modulation. Only in the attention the two sequences are joined: every patch can look at every word and every word at every patch. Then they are separated again" loading="lazy">

The authors called it MM-DiT, for multimodal. In code it's our DiT block twice, with the attention pulled out between the two halves, and with the norm on the queries and keys from [lesson 6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/).

When the authors went on to large pictures in half precision, the dot products grew until the loss blew up, and this norm keeps them on a leash.

```python
class Stream(nn.Module):  # everything that belongs to one kind of token
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm_q = nn.RMSNorm(d // heads, eps=1e-6)
        self.norm_k = nn.RMSNorm(d // heads, eps=1e-6)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.to_six = nn.Linear(d, 6 * d)

    def before(self, x, six):
        b, n, d = x.shape
        qkv = self.qkv(modulate(self.norm1(x), six[0], six[1]))
        q, k, v = qkv.view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.norm_q(q), self.norm_k(k), v

    def after(self, x, six, mixed):
        x = x + six[2][:, None] * self.out(mixed.transpose(1, 2).flatten(2))
        h = self.fc1(modulate(self.norm2(x), six[3], six[4]))
        return x + six[5][:, None] * self.fc2(F.gelu(h, approximate="tanh"))


class MMDiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.patches, self.words = Stream(d, heads), Stream(d, heads)

    def forward(self, patches, words, c):
        six = [s.to_six(F.silu(c)).chunk(6, dim=-1) for s in (self.patches, self.words)]
        left = self.patches.before(patches, six[0])
        right = self.words.before(words, six[1])
        q, k, v = [torch.cat(pair, dim=2) for pair in zip(left, right)]  # the meeting
        mixed = F.scaled_dot_product_attention(q, k, v)
        n = patches.shape[1]
        patches = self.patches.after(patches, six[0], mixed[:, :, :n])
        return patches, self.words.after(words, six[1], mixed[:, :, n:])
```

The weights of Stable Diffusion 3 lie behind a form you have to fill in, so we check the block another way. We take
the block of the `diffusers` library with random weights, copy them into ours and give both the same input.

```python
from diffusers.models.attention import JointTransformerBlock

theirs = JointTransformerBlock(128, 4, 32, qk_norm="rms_norm").eval()
block = MMDiTBlock(128, 4).eval()
source, ours = theirs.state_dict(), {}
spelling = {
    "patches": ["norm1.linear", "attn.to_{}", "attn.to_out.0", "attn.norm_{}", "ff"],
    "words": ["norm1_context.linear", "attn.add_{}_proj", "attn.to_add_out"]
    + ["attn.norm_added_{}", "ff_context"],
}
for stream, (six, letter, out, norm, mlp) in spelling.items():
    for kind in ["weight", "bias"]:
        ours[f"{stream}.to_six.{kind}"] = source[f"{six}.{kind}"]
        qkv = [source[f"{letter.format(x)}.{kind}"] for x in "qkv"]
        ours[f"{stream}.qkv.{kind}"] = torch.cat(qkv)
        ours[f"{stream}.out.{kind}"] = source[f"{out}.{kind}"]
        ours[f"{stream}.fc1.{kind}"] = source[f"{mlp}.net.0.proj.{kind}"]
        ours[f"{stream}.fc2.{kind}"] = source[f"{mlp}.net.2.{kind}"]
    for x in "qk":
        ours[f"{stream}.norm_{x}.weight"] = source[f"{norm.format(x)}.weight"]
print(block.load_state_dict(ours))

torch.manual_seed(SEED)
patches, words, c = torch.randn(2, 64, 128), torch.randn(2, 20, 128), torch.randn(2, 128)
with torch.no_grad():
    a, b = block(patches, words, c)
    their_words, their_patches = theirs(patches, words, c)
print(f"patches differ by {(a - their_patches).abs().max():.0e}")
print(f"words differ by   {(b - their_words).abs().max():.0e}")
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;
patches differ by 0e+00
words differ by   0e+00</code></pre>

The sizes follow one rule. A model of depth $$N$$ has $$N$$ blocks, $$N$$ heads and vectors of $$64N$$. We can weigh the one
that was given away in June 2024 and the largest one in the paper without downloading a byte:

```python
for depth, name in [(24, "Stable Diffusion 3 Medium"), (38, "the largest in the paper")]:
    with torch.device("meta"):
        block = MMDiTBlock(64 * depth, depth)
    weights = depth * sum(p.numel() for p in block.parameters())
    print(f"{name}: width {64 * depth:,}, blocks weigh {weights / 1e9:.1f} billion")
```

<pre class="tfs-printed" markdown="0"><code>Stable Diffusion 3 Medium: width 1,536, blocks weigh 2.0 billion
the largest in the paper: width 2,432, blocks weigh 8.1 billion</code></pre>

Two and eight billion, as announced.

The rest of the paper is an enormous tournament. Sixty-one ways of adding noise and choosing the moments were trained and ranked, and only one beat the old way consistently, straight lines with the moments picked mostly from the middle.

For large pictures the moments are moved closer to the noise, for 1024×1024 by $$t' = 3t / (1 + 2t)$$. Neighbouring pixels of a large picture say almost the same thing, so it takes more noise to hide it.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/times-light.png" width="760" alt="Which moments a model practises on. Uniform sampling takes all moments equally. Stable Diffusion 3 draws a normal number and squeezes it with a sigmoid, so the middle of the road comes up most often. With the shift of 3 used at 1024 pixels the curve moves towards noise" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/times-dark.png" width="760" alt="Which moments a model practises on. Uniform sampling takes all moments equally. Stable Diffusion 3 draws a normal number and squeezes it with a sigmoid, so the middle of the road comes up most often. With the shift of 3 used at 1024 pixels the curve moves towards noise" loading="lazy">

## 10. FLUX.2 klein, and who listens to which word

Some of the authors of Stable Diffusion 3 left Stability AI, founded Black Forest Labs and went on with the same idea. Their smallest image model, FLUX.2 klein 4B, came out in January 2026 under Apache 2.0, with no form to fill in, and it fits on our T4.

It begins with five MM-DiT blocks with separate weights. Then words and patches are poured together and go through twenty more blocks where both use the same ones. By then they've lived side by side long enough.

Words are read by Qwen3, a language model of the kind we built in [lesson
6](https://modelsofmind.com/blog/2026/transformer-architectures-06-modern/). This reader weighs as much as the
Transformer that paints, and together they don't fit. So we let the reader read, write down what it understood, and
send it home before the painter comes in.

The prompt is dressed up as a chat message, because that's how Qwen3 is used to being spoken to, and padded to 64
tokens. For each of them the painter gets 7,680 numbers, the outputs of three of Qwen3's layers side by side.

```python
del xl
torch.cuda.empty_cache()
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
PROMPTS = {
    "teapot": "a blue butterfly on a red flower next to a glass teapot, morning light",
    "swapped": "a red butterfly on a blue flower next to a glass teapot, morning light",
    "paper": "a butterfly made of folded newspaper on a grey background, studio photo",
    "drawer": "a museum drawer of pinned butterflies, the label says LESSON 15",
    "count": "three yellow butterflies and one black butterfly on a white wall",
}
if not SMOKE:
    from diffusers import Flux2KleinPipeline

    half = torch.bfloat16
    reader = Flux2KleinPipeline.from_pretrained(
        KLEIN, transformer=None, vae=None, torch_dtype=half
    ).to(device)
    understood, tokens = {}, {}
    for name, prompt in PROMPTS.items():
        with torch.no_grad():
            understood[name] = reader.encode_prompt(prompt, max_sequence_length=64)[0]
        chat = reader.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = reader.tokenizer(chat, padding="max_length", max_length=64)["input_ids"]
        tokens[name] = [reader.tokenizer.decode([i]) for i in ids]
    print("what the painter gets:", tuple(understood["teapot"].shape))
    del reader
    torch.cuda.empty_cache()
    painter = Flux2KleinPipeline.from_pretrained(
        KLEIN, text_encoder=None, tokenizer=None, torch_dtype=half
    ).to(device)
    painter.set_progress_bar_config(disable=True)
    sizes = {name: p.numel() for name, p in painter.transformer.named_parameters()}
    desks = sum(n for name, n in sizes.items() if "modulation" in name)
    print(f"{sum(sizes.values()) / 1e9:.1f} billion weights", end=", ")
    print(f"{desks / sum(sizes.values()):.0%} in the mixing desks")
```

<pre class="tfs-printed" markdown="0"><code>what the painter gets: (1, 64, 7680)
3.9 billion weights, 4% in the mixing desks</code></pre>

```python
def paint(name, steps=4, seed=0):
    rng = torch.Generator("cpu").manual_seed(seed)
    embedded = understood[name].to(device)
    settings = {"height": 512, "width": 512, "guidance_scale": 1.0}
    settings["num_inference_steps"] = steps
    return painter(prompt_embeds=embedded, generator=rng, **settings).images[0]


if not SMOKE:
    begun = time.time()
    drawn = {name: paint(name) for name in PROMPTS if name != "count"}
    print(f"{(time.time() - begun) / len(drawn):.0f} s per picture")
    show(list(drawn.values()), list(drawn), columns=4, width=3.3)
```

<pre class="tfs-printed" markdown="0"><code>15 s per picture</code></pre>

<img class="tfs-output" src="/assets/posts/arch/15/output-21.png" alt="Four pictures by FLUX.2 klein. A blue butterfly on a red flower next to a glass teapot, the same scene with the two colours swapped, a butterfly folded from newspaper, and a museum drawer of butterflies with a label that says Lesson 15 behind the drawer&#x27;s knob." loading="lazy">

Blue butterfly, red flower. Swap the two words and the colours change places, while the garden, the light and the teapot stay where they were, because the noise is the same.

It folds a butterfly out of newspaper if you ask. It can write, too, and we'll overlook the knob it has screwed right through the label.

This model needs only four steps, because it was taught to. It doesn't need guidance either, the library ignores it
for models of this kind, so there's one run of the network per step. Here is what it does with fewer steps, and with
more:

```python
if not SMOKE:
    counts = [1, 2, 3, 4, 8]
    strip = [paint("teapot", steps=n) for n in counts]
    show(strip, [f"{n} step" + "s" * (n > 1) for n in counts], columns=5, width=2.6)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-22.png" alt="The teapot picture in different numbers of steps. After one step it is blurred, after four it is finished." loading="lazy">

After one step the picture is blurred for the same reason as the dot in section 2, only this dot is far better
educated. It knows that there's something red here and something glassy there.

Now let's watch the meeting of words and patches. We replace PyTorch's attention function by one that does the same
and writes down who looked at whom. A picture of 512×512 is a grid of 32×32 patches here, and for each of these 1,024
we get its attention to every token of the prompt.

```python
real_attention, notes = F.scaled_dot_product_attention, []


def noting(query, key, value, **rest):
    if query.shape[2] > 1024 and query.shape[1] == 24:  # words and patches together
        scores = query.float() @ key.float().transpose(-1, -2)
        weights = (scores / query.shape[-1] ** 0.5).softmax(-1).mean(1)[0]
        words = len(weights) - 1024  # the words come first
        notes.append(weights[words:, :words].cpu())
    return real_attention(query, key, value, **rest)


def word_maps(name):
    notes.clear()
    F.scaled_dot_product_attention = noting
    picture = paint(name)
    F.scaled_dot_product_attention = real_attention
    return picture, torch.stack(notes).mean(0)  # over blocks and steps
```

```python
if not SMOKE:
    heard = [" blue", " butterfly", " red", " flower", " glass", " light"]
    sky = LinearSegmentedColormap.from_list("sky", [COLORS["card"], COLORS["att"]])
    fig, axes = plt.subplots(2, 7, figsize=(13, 4.4))
    for row, name in zip(axes, ["teapot", "swapped"]):
        picture, maps = word_maps(name)
        row[0].imshow(picture)
        for ax, word in zip(row[1:], heard):
            ax.imshow(maps[:, tokens[name].index(word)].reshape(32, 32), cmap=sky)
            ax.set_title(word.strip(), fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/15/output-23.png" alt="Which patches listen to which word. Two rows, one for each prompt: the picture and a map for each of several words. In the first row blue belongs to the butterfly, in the second to the flower." loading="lazy">

Look at the word "blue". In the upper row the patches of the butterfly listen to it, in the lower row the patches of the flower.

It's the same word, and who it belongs to has been settled by the sentence. This is what one vector for the whole prompt couldn't do, and why the words come into the attention as separate tokens.

Or look at "light". There's no thing to point at, and still it's heard, in the garden behind and in the sunny corner
at the bottom.

An attention map is only a hint. To know whether the picture depends on a word, change the word. That's why there are
two rows.

Now ask it for three yellow butterflies and a black one, and count:

```python
if not SMOKE:
    strip = [paint("count", seed=s) for s in range(4)]
    show(strip, columns=4, width=3.3)
```

<img class="tfs-output" src="/assets/posts/arch/15/output-24.png" alt="Three yellow butterflies and a black one, asked for four times. Only the first picture has three yellow ones, the others have two." loading="lazy">

The first is right. In the other three there are two yellow ones and a black one, beautifully lit. It has heard every
word, but it can't count.

## 11. Where diffusion Transformers are in 2026

**They won, nearly.** Most of the leading open image models are Transformers trained with flow matching. Qwen-Image has 60 two-stream blocks and about 20 billion weights<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Reference 13: Wu, C., Li, J., Zhou, J., et al. (2025). Qwen-Image technical report. arXiv.">13</a>]</sup>, FLUX.2 dev has 32 billion<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Reference 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>.

Then they began to shrink. FLUX 3 Image Klein, October 2026, makes do with 5.6 billion, and by its makers' own tests it beats the 9-billion sister of our klein <sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Reference 14: Black Forest Labs (2025–2026). FLUX.2, FLUX.2 klein and FLUX 3 Image Klein. Weights: FLUX.2-klein-4B, Apache 2.0.">14</a>]</sup>. Video went the same way.

Wan, for one, is a DiT with flow matching, too<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Reference 15: Wan team (2025). Wan: open and advanced large-scale video generative models. arXiv.">15</a>]</sup>. Not everybody agrees. Emu3.5 draws the way a language model writes, one token after another<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Reference 16: Cui, Y., Chen, H., Deng, H., et al. (2025). Emu3.5: native multimodal models are world learners. arXiv.">16</a>]</sup>.

**One stream or two.** Separate weights for words cost a lot, and it isn't clear that they're needed all the way up. FLUX gives them up after a few blocks.

Z-Image, a 6-billion model from Alibaba, allows each side two small blocks of its own to settle in, and then everything goes through thirty common ones, as in a language model<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Reference 17: Z-Image team (2025). Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer. arXiv.">17</a>]</sup>. Its Turbo version draws in 8 runs of the network.

**Fewer steps.** Fifty steps are for those who have time. For everybody else a large model teaches a copy of itself to take long strides, which is called distillation, and FLUX.2 klein makes do with four.

You've seen what happens with one step if the model wasn't taught to do it.

**A better start.** The network spends a good part of its training finding out what a butterfly is, and DINOv2 from lesson 11 has known that for years. REPA makes the inner vectors of a DiT resemble those of such a model, and then 400 thousand steps are worth seven million<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Reference 18: Yu, S., Kwak, S., Jang, H., et al. (2024). Representation alignment for generation: training diffusion Transformers is easier than you think. ICLR 2025.">18</a>]</sup>.

Representation autoencoders go further, throw out the compressor of section 1 and run the diffusion directly in DINOv2's vectors. Without any guidance that gives an FID of 1.51 on ImageNet<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Reference 19: Zheng, B., Ma, N., Tong, S., &amp; Xie, S. (2025). Diffusion Transformers with representation autoencoders. ICLR 2026.">19</a>]</sup>. DiT had 9.62.

**Licences.** DiT's weights and FLUX.2 dev are for non-commercial use. Stable Diffusion 3.5 is free as long as you earn less than a million dollars a year, FLUX 3 Image Klein as long as you earn less than five.

FLUX.2 klein 4B, Qwen-Image and Z-Image are under Apache 2.0, and if you're building something, start with these.

DiT's passport, and the family tree, with its last branch:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/passport-light.png" width="760" alt="DiT-XL/2&#x27;s passport. Published December 2022 by William Peebles at UC Berkeley and Saining Xie at New York University; weights CC BY-NC 4.0. A Transformer encoder with 28 blocks of width 1,152 and 675 million parameters. In: a noisy latent of 4 by 32 by 32, a time and one of 1,000 ImageNet classes. Out: the noise and its variance. Good at pictures of a known class; not for prompts in words" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/passport-dark.png" width="760" alt="DiT-XL/2&#x27;s passport. Published December 2022 by William Peebles at UC Berkeley and Saining Xie at New York University; weights CC BY-NC 4.0. A Transformer encoder with 28 blocks of width 1,152 and 675 million parameters. In: a noisy latent of 4 by 32 by 32, a time and one of 1,000 ImageNet classes. Out: the noise and its variance. Good at pictures of a known class; not for prompts in words" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/15/family-light.png" width="760" alt="The Transformer&#x27;s family as this course covers it, lesson 15, diffusion transformers, highlighted. From the 2017 Transformer: encoders (BERT, RoBERTa to ModernBERT, embeddings and search), decoders (GPT, modern LLMs, mixture of experts, the KV cache and latent attention, long context, Mamba and hybrids), encoder–decoders (T5 and BART, Whisper) and models beyond text (ViT, CLIP and SigLIP, vision–language models, diffusion transformers)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/15/family-dark.png" width="760" alt="The Transformer&#x27;s family as this course covers it, lesson 15, diffusion transformers, highlighted. From the 2017 Transformer: encoders (BERT, RoBERTa to ModernBERT, embeddings and search), decoders (GPT, modern LLMs, mixture of experts, the KV cache and latent attention, long context, Mamba and hybrids), encoder–decoders (T5 and BART, Whisper) and models beyond text (ViT, CLIP and SigLIP, vision–language models, diffusion transformers)" loading="lazy">

The tree is complete. In lesson 1 a Transformer guessed the word under a mask.

Fourteen lessons later it's given a whole picture under noise and guesses what was there. It's the same game, if you think about it, only with the mask spread thinly over everything.

## References

1. {:#ref-1} Peebles, W., & Xie, S. (2022). [Scalable diffusion models with Transformers](https://arxiv.org/abs/2212.09748). *ICCV 2023*. Code: [facebookresearch/DiT](https://github.com/facebookresearch/DiT); weights: [facebook/DiT-XL-2-256](https://huggingface.co/facebook/DiT-XL-2-256), CC BY-NC 4.0. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Smithsonian Open Access, butterflies and moths, CC0: [ceyda/smithsonian_butterflies](https://huggingface.co/datasets/ceyda/smithsonian_butterflies) and its [subset with the background removed](https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset). <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. Autoencoder: [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema), MIT. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Fay, T. H. (1989). [The butterfly curve](https://doi.org/10.2307/2325155). *American Mathematical Monthly*, 96(5), 442–443. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). *ICLR 2023*. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). *ICLR 2023*. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Gu, X., Du, C., Pang, T., Li, C., Lin, M., & Wang, Y. (2023). [On memorization in diffusion models](https://arxiv.org/abs/2310.02664). *TMLR 2025*. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). *NeurIPS 2020*. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). *ICLR 2021*. <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). *arXiv*. <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Carlini, N., Hayes, J., Nasr, M., et al. (2023). [Extracting training data from diffusion models](https://arxiv.org/abs/2301.13188). *USENIX Security 2023*. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow Transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. <a class="ref-back" href="#cite-12" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Wu, C., Li, J., Zhou, J., et al. (2025). [Qwen-Image technical report](https://arxiv.org/abs/2508.02324). *arXiv*. <a class="ref-back" href="#cite-13" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Black Forest Labs (2025–2026). [FLUX.2](https://bfl.ai/blog/flux-2), [FLUX.2 klein](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence) and [FLUX 3 Image Klein](https://bfl.ai/blog/flux-3-image-klein). Weights: [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache 2.0. <a class="ref-back" href="#cite-14" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} Wan team (2025). [Wan: open and advanced large-scale video generative models](https://arxiv.org/abs/2503.20314). *arXiv*. <a class="ref-back" href="#cite-16" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Cui, Y., Chen, H., Deng, H., et al. (2025). [Emu3.5: native multimodal models are world learners](https://arxiv.org/abs/2510.26583). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Z-Image team (2025). [Z-Image: an efficient image generation foundation model with single-stream diffusion Transformer](https://arxiv.org/abs/2511.22699). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Yu, S., Kwak, S., Jang, H., et al. (2024). [Representation alignment for generation: training diffusion Transformers is easier than you think](https://arxiv.org/abs/2410.06940). *ICLR 2025*. <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). [Diffusion Transformers with representation autoencoders](https://arxiv.org/abs/2510.11690). *ICLR 2026*. <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} Albergo, M. S., & Vanden-Eijnden, E. (2022). [Building normalizing flows with stochastic interpolants](https://arxiv.org/abs/2209.15571). *ICLR 2023*.
{: .tfs-refs}





{% endraw %}
