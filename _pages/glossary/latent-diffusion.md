---
layout: term
permalink: /glossary/latent-diffusion/
term: latent-diffusion
title: "Latent diffusion"
aka: "Stable Diffusion, VAE"
seo_title: "Latent diffusion, drawing in a compressed picture"
seo_description: "Latent diffusion makes a picture out of noise in a compressed record and unpacks it at the end. Why this is 48 times fewer numbers, and what is lost, in Python."
answer: "Latent diffusion is a way to generate pictures in which the main work goes on in a compressed copy of the picture. First one neural network learns to pack pictures into a small set of numbers, called latent, that is, hidden, and to unpack them. Then another network makes such a set out of random noise, removing the noise step by step. At the end it is unpacked, and a picture comes out. The compressed copy has dozens of times fewer numbers than the picture itself. That is why Stable Diffusion, an image generator built this way, works even on a home computer."
draw:
  label: "How many numbers have to be cleaned of noise for one picture of 512 by 512 dots. 786,432 if it is done with the dots, 16,384 in the compressed record."
  rows:
    - { name: "full picture", width: 100, text: "786,432", rest: true }
    - { name: "latent", width: 2, text: "16,384" }
  note: "How many numbers have to be cleaned of noise at each step to make a picture of 512 × 512 dots. In Stable Diffusion the compressed record is 64 × 64 × 4."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, the network that tells Stable Diffusion what to draw"
sources:
  - "Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). CVPR 2022."
near: [diffusion-model, flow-matching, classifier-free-guidance, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-latent-diffusion.png
og_image_alt: "Latent diffusion, drawing in a compressed picture"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why work with a compressed picture

A [diffusion model](/glossary/diffusion-model/) starts with random noise and removes it in several dozen steps until a picture is left. At each step a large network looks at the whole picture.

A picture of 512 × 512 dots is 786,432 numbers, because each dot has three, for red, green and blue. Most of them say little. Neighbouring dots of the sky are almost the same, and the exact grain of the sand matters to nobody. The network would spend its strength on them at every step.

In Stable Diffusion the same picture is packed into a grid of 64 × 64 cells with 4 numbers in each. That is 16,384 numbers, 48 times fewer. The steps go over them, and the dots appear only once, at the end.

## Three parts

1. **The packer and the unpacker.** This is a pair of networks called an autoencoder, or VAE. It learned to pack a picture and restore it as closely as possible.
2. **The network that removes noise.** It works only with packed records and never sees dots.
3. **The network that reads the request.** It turns the words “a red house by the sea” into numbers, and the second part takes them into account at each step.

The parts are trained separately. The packer is trained once, and then many models can use it.

## How much is lost in packing

We pack pictures of handwritten digits, 8 × 8 dots. In place of a neural network we take a simple method, principal component analysis. It finds the main ways in which the pictures differ and keeps only them.

```python
import numpy as np
from sklearn.datasets import load_digits

pictures = load_digits().data / 16                        # 1,797 pictures of 64 dots
train, new = pictures[:1400], pictures[1400:]
mean = train.mean(0)
_, _, directions = np.linalg.svd(train - mean, full_matrices=False)

for size in (4, 8, 16, 32):
    packed = (new - mean) @ directions[:size].T           # the short record, the latent
    back = packed @ directions[:size] + mean              # unpacked again
    lost = ((new - back) ** 2).sum() / ((new - mean) ** 2).sum()
    print(f"64 dots -> {size:2} numbers -> 64 dots   lost {lost:.0%}")

print("Stable Diffusion", 512 * 512 * 3, "->", 64 * 64 * 4, "numbers,", 512 * 512 * 3 // (64 * 64 * 4), "times fewer")
```

<pre class="gl-out" markdown="0"><code>64 dots -&gt;  4 numbers -&gt; 64 dots   lost 52%
64 dots -&gt;  8 numbers -&gt; 64 dots   lost 34%
64 dots -&gt; 16 numbers -&gt; 64 dots   lost 17%
64 dots -&gt; 32 numbers -&gt; 64 dots   lost 4%
Stable Diffusion 786432 -&gt; 16384 numbers, 48 times fewer</code></pre>

In each line there is how many numbers are left of 64 dots and what share of the differences between the pictures was lost (*lost*). With 16 numbers 17% are lost, with 32 only 4%. A neural network can pack more tightly with the same loss, because it also finds more complicated patterns.

What is lost can’t be restored by the unpacker, and it draws something plausible in that place. This is one reason why small text and distant faces often come out badly in such pictures. In newer models each cell of the record has more numbers, for example 16 in place of 4, and small details have become better.

## Where it came from

The method was described in 2021 by Robin Rombach and colleagues from Munich and Heidelberg. In August 2022 Stable Diffusion, built on it, was published with its weights, and pictures could be generated on an ordinary graphics card. Now many models for video and sound work in the same way, only the packer is a different one.
