---
layout: term
permalink: /glossary/diffusion-model/
term: diffusion-model
title: Diffusion model
aka: DDPM, DDIM, Stable Diffusion
seo_title: Diffusion model, how noise turns into a picture
seo_description: "How a diffusion model removes noise step by step and how flow matching differs from it. Points that gather into a drawing, and code in PyTorch."
answer: A picture is spoiled with noise little by little, and a network learns to guess what noise was added. Once trained, it can go the other way. It takes pure noise and removes it bit by bit until there is a picture that didn’t exist before.
play:
  diffusion: Diffusion
  picture: Points that gather into a drawing of a brain
  noise: Step
  go: Draw
  note: "The buttons switch between two networks, diffusion and flow matching, which is explained below. Both remove the same noise in forty steps. They are small and were trained for this page on a drawing of a brain made of dots."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, which reads the caption and suggests what to draw"
sources:
  - "Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015). [Deep unsupervised learning using nonequilibrium thermodynamics](https://arxiv.org/abs/1503.03585). ICML."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
  - "Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). ICLR 2021."
  - "Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). CVPR 2022."
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). ICML."
near: [clip, vision-transformer, contrastive-learning, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-diffusion-model.png
og_image_alt: Diffusion model, how noise turns into a picture
last_modified_at: 2026-12-29
---

{% include glossary/diffusion-model.liquid %}

## The formula

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

Here $$x_0$$ is the picture, $$\varepsilon$$ is the noise, $$t$$ is the number of the step, $$x_t$$ is the picture as spoiled by that step, and $$\bar\alpha_t$$ says how much of the picture is still there. The network sees $$x_t$$ and guesses $$\varepsilon$$. Here is a whole model, only instead of pictures it learns from numbers around −2 and 2. The output shows that it turned pure noise into the same two heaps, with about half of the numbers in each.

```python
import math, torch

torch.manual_seed(0)
data = torch.cat([torch.randn(5000, 1) * 0.2 - 2, torch.randn(5000, 1) * 0.2 + 2])    # two heaps, at -2 and 2
net = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
signal = lambda t: torch.cos(t * math.pi / 2) ** 2                                     # 1 is clean, 0 is pure noise

for step in range(3000):
    x = data[torch.randint(len(data), (1024,))]
    t, noise = torch.rand(1024, 1), torch.randn(1024, 1)
    noisy = signal(t).sqrt() * x + (1 - signal(t)).sqrt() * noise
    loss = ((net(torch.cat([noisy, t], 1)) - noise) ** 2).mean()                       # guess the noise
    optimizer.zero_grad(); loss.backward(); optimizer.step()

x = torch.randn(10_000, 1)
times = torch.linspace(0.99, 0, 51)
with torch.no_grad():
    for t, after in zip(times[:-1], times[1:]):
        noise = net(torch.cat([x, t.expand(len(x), 1)], 1))
        clean = ((x - (1 - signal(t)).sqrt() * noise) / signal(t).sqrt()).clamp(-3, 3)
        x = signal(after).sqrt() * clean + (1 - signal(after)).sqrt() * noise
print(f"left heap: {(x < 0).float().mean():.0%} of the points around {x[x < 0].mean():.2f}")
print(f"right heap: {(x > 0).float().mean():.0%} of the points around {x[x > 0].mean():.2f}")
```

<pre class="gl-out" markdown="0"><code>left heap: 50% of the points around -1.96
right heap: 50% of the points around 2.04</code></pre>

## Flow matching {#flow-matching}

Here the network guesses in which direction to move a point so that noise becomes a picture. In training a point of noise is joined to a point of the picture by a straight line, and the network learns to show the direction along it. So the square roots of the formula above aren’t needed here, and the picture and the noise are added in the shares $$1-t$$ and $$t$$. Stable Diffusion 3 and many models after it were trained this way. In our test it needs slightly fewer steps.

| Steps | Diffusion | Flow matching |
|---|---|---|
| 4 | 32% | 34% |
| 8 | 55% | 62% |
| 16 | 66% | 72% |
| 64 | 75% | 77% |

The table gives the share of points that landed on the lines of the drawing. Noise by itself lands on them in 24% of cases.

## Latent diffusion {#latent-diffusion}

Removing noise from every pixel is expensive. Stable Diffusion first squeezes a 512 × 512 picture into a 64 × 64 grid with 48 times fewer numbers. Such a compressed record is called latent. The noise is removed from it, and then one more network, the decoder, unfolds it into a picture.

## How a picture obeys words {#guidance}

$$\hat\varepsilon = \varepsilon(x_t) + w\,\big(\varepsilon(x_t, c) - \varepsilon(x_t)\big)$$

At every step the network is asked twice. $$\varepsilon(x_t, c)$$ is the noise it guessed with the description $$c$$, and $$\varepsilon(x_t)$$ without it. The difference is made $$w$$ times stronger, which gives $$\hat\varepsilon$$, the guess by which the noise is removed. With a small $$w$$ the pictures are varied but follow the description badly. With a large one they follow it closely, but they look alike and their colours are too harsh. This is classifier-free guidance.
