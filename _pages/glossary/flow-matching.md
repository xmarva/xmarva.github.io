---
layout: term
permalink: /glossary/flow-matching/
term: flow-matching
title: "Flow matching"
aka: "Rectified flow, conditional flow matching"
seo_title: "Flow matching, how noise is led to a picture"
seo_description: "In flow matching a network learns in which direction to move random noise so that it becomes a picture. How it is trained, why it needs fewer steps, and code."
answer: "Flow matching is a way to teach a neural network to turn random noise into pictures, sound or other data. To a computer a picture is a set of numbers, and the network learns to answer one question, in which direction each of them has to change now. In training, noise is turned into a real picture evenly, as if along a straight line, and the direction of this change is the right answer. To make a new picture, one begins with noise and takes a few steps in the directions the network gives. This is how the image generator Stable Diffusion 3 and many video models work."
draw:
  label: "Share of points that got into one of the two heaps after different numbers of steps. 1 step 0%, 2 steps 44%, 4 steps 86%, 8 steps 94%."
  rows:
    - { name: "1 step", width: 0, text: "0%", rest: true }
    - { name: "2 steps", width: 44, text: "44%", rest: true }
    - { name: "4 steps", width: 86, text: "86%" }
    - { name: "8 steps", width: 94, text: "94%" }
  note: "A small network turned random numbers into numbers near −2 and near 2. The bars show what share got close to one of these values when it moved in one step, two, four or eight."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Where diffusion models get their understanding of a request from"
sources:
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). ICLR 2023."
near: [diffusion-model, latent-diffusion, classifier-free-guidance]
og_image: https://modelsofmind.com/assets/img/glossary/card-flow-matching.png
og_image_alt: "Flow matching, how noise is led to a picture"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it is trained

Training needs only pairs, a piece of noise and a real example, and they are put together at random.

$$x_t = (1 - t)\, x_0 + t\, x_1, \qquad v = x_1 - x_0$$

Here $$x_0$$ is noise, $$x_1$$ is a real picture, and $$t$$ is a number from 0 to 1, the place on the way. With $$t = 0$$ there is only noise, with $$t = 1$$ only the picture, and with $$t = 0.5$$ half of each. The letter $$v$$ is the direction from the noise to the picture. The network is given $$x_t$$ and $$t$$ and has to name $$v$$. The error is the squared difference between its answer and the right one.

There are very many such lines, and they cross. At a crossing the network can’t know which of them it is on, so it learns the average direction. This is enough to bring noise to where the real pictures are. This movement of all the numbers together is called a flow.

## The simplest flow

In place of pictures we take ordinary numbers. The real data lies in two heaps, near −2 and near 2, and the noise is random numbers around zero.

```python
import torch

torch.manual_seed(0)
data = torch.cat([torch.randn(5000, 1) * 0.2 - 2, torch.randn(5000, 1) * 0.2 + 2])     # two heaps, at -2 and 2
net = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(3000):
    x = data[torch.randint(len(data), (1024,))]
    noise, t = torch.randn(1024, 1), torch.rand(1024, 1)
    point = (1 - t) * noise + t * x                       # a place on the straight line from noise to data
    loss = ((net(torch.cat([point, t], 1)) - (x - noise)) ** 2).mean()        # learn the direction
    optimizer.zero_grad(); loss.backward(); optimizer.step()

def draw(x, steps):
    path = [x]
    for k in range(steps):
        with torch.no_grad():
            x = x + net(torch.cat([x, torch.full_like(x, k / steps)], 1)) / steps
        path.append(x)
    return path

path = draw(torch.tensor([[-1.0], [-0.2], [0.5]]), 8)
for start in range(3):
    print("from", f"{path[0][start, 0]:5.2f}", "to", " ".join(f"{p[start, 0]:5.2f}" for p in path[1:]))
for steps in (1, 2, 4, 8, 32):
    x = draw(torch.randn(10_000, 1), steps)[-1]
    print(f"{steps:2} steps   {((x.abs() - 2).abs() < 0.5).float().mean():.0%} of the points got into a heap")
```

<pre class="gl-out" markdown="0"><code>from -1.00 to -0.85 -0.80 -0.87 -1.05 -1.29 -1.52 -1.76 -1.99
from -0.20 to -0.15 -0.14 -0.17 -0.29 -0.59 -1.03 -1.42 -1.74
from  0.50 to  0.43  0.41  0.46  0.64  0.96  1.30  1.61  1.89
 1 steps   0% of the points got into a heap
 2 steps   44% of the points got into a heap
 4 steps   86% of the points got into a heap
 8 steps   94% of the points got into a heap
32 steps   97% of the points got into a heap</code></pre>

The first three lines show the path of three numbers over eight steps. The number −1.00 first moved a little to the middle, −0.80, and then went to −1.99. The number 0.50 came to 1.89. At the beginning, when almost everything is noise, the network doesn’t yet know which heap the number will go to, so it leads it to the middle between them, to zero. Later it becomes clear which heap is closer, and the number moves there.

Below is the share of points that got into a heap. In one step no point got there, because the direction at the start leads to zero, to the empty place between the heaps. In four steps 86% did, and in 32 it was 97%.

## How it differs from diffusion

A [diffusion model](/glossary/diffusion-model/) learns to guess what noise was added. The noise is added there by a more complicated rule, and the way from noise to picture is curved. In flow matching the lines in training are straight, so the path the network takes usually comes out straighter too, though it can still bend, as in the example above. The straighter it is, the fewer steps are needed.

On the page about the [diffusion model](/glossary/diffusion-model/#flow-matching) we taught two small networks to gather points into a drawing of a brain and counted how many points landed on its lines. With 16 steps it was 72% for flow matching and 66% for diffusion, and pure noise gives 24%. With 64 steps they were almost equal, 77 and 75%. The two approaches are closely related, and one can be translated into the other.

The method was described in 2022 by Yaron Lipman and colleagues. At almost the same time Xingchao Liu and colleagues came to it by a different route and called it rectified flow. Their second idea was to train the network once more on pairs it had made itself. Then the paths become almost straight, and a picture can be made in one or two steps, with some loss of quality.

## Where it is used

Stable Diffusion 3 and Flux make pictures this way. The same method is used in models for video, for voice and for the movements of robots, and in biology for the shape of proteins. In all of these cases a network leads random numbers to something that looks like real data.
