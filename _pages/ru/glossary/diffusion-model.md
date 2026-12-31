---
layout: term
permalink: /ru/glossary/diffusion-model/
term: diffusion-model
title: Диффузионная модель
aka: Diffusion model, DDPM, Stable Diffusion
seo_title: Диффузионная модель, как из шума получается картинка
seo_description: "Как диффузионная модель убирает шум шаг за шагом и чем от неё отличается flow matching. Точки, которые складываются в рисунок, и код на PyTorch."
answer: "Диффузионная модель — это нейросеть, которая делает картинку из случайного шума. Чтобы её обучить, готовые картинки понемногу портят шумом, а она угадывает, какой шум добавили. Потом обученной сети дают чистый шум, и она убирает его по чуть-чуть, пока не останется картинка, которой раньше не было."
play:
  diffusion: Диффузия
  picture: Точки, которые складываются в рисунок мозга
  noise: Шаг
  go: Рисовать
  note: "Кнопки переключают две сети, диффузию и flow matching, о котором рассказано ниже. Обе убирают один и тот же шум за сорок шагов. Они маленькие, их обучили для этой страницы на рисунке мозга из точек."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, который читает подпись и подсказывает, что рисовать"
sources:
  - "Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015). [Deep unsupervised learning using nonequilibrium thermodynamics](https://arxiv.org/abs/1503.03585). ICML."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
  - "Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). ICLR 2021."
  - "Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). CVPR 2022."
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). ICML."
near: [clip, vision-transformer, contrastive-learning, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-diffusion-model.png
og_image_alt: Диффузионная модель, как из шума получается картинка
last_modified_at: 2026-12-30
---

{% include glossary/diffusion-model.liquid %}

## Как сеть учится убирать шум

Сначала картинку $$x_0$$ портят. К ней подмешивают шум $$\varepsilon$$, и чем больше номер шага $$t$$, тем меньше остаётся от картинки. Сколько именно, говорит число $$\bar\alpha_t$$.

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

Сеть видит испорченную картинку $$x_t$$ и угадывает $$\varepsilon$$. Вот модель целиком, только вместо картинок она учится на числах, которые лежат двумя кучками, около −2 и около 2.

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

Из чистого шума она собрала те же две кучки, левую (*left heap*) и правую (*right heap*), примерно по половине чисел в каждой.

## Flow matching {#flow-matching}

Можно учить сеть и другому: в какую сторону менять числа, чтобы из шума получилась картинка. Этот способ называют [flow matching](/glossary/flow-matching/). При обучении верное направление показывает прямой отрезок от шума к картинке. Поэтому корни из формулы выше здесь не нужны, картинку и шум складывают в долях $$1-t$$ и $$t$$. Так обучены Stable Diffusion 3 и многие модели после неё.

Обе сети мы проверили на рисунке мозга из точек, он в начале страницы. В таблице доля точек, попавших на его линии.

| Шагов | Диффузия | Flow matching |
|---|---|---|
| 4 | 32 % | 34 % |
| 8 | 55 % | 62 % |
| 16 | 66 % | 72 % |
| 64 | 75 % | 77 % |

Даже чистый шум попадает на эти линии в 24 % случаев, так что за четыре шага обе сети ушли от него недалеко. Flow matching впереди в каждой строке, и шагов ему нужно чуть меньше.

## Латентная диффузия {#latent-diffusion}

На большой картинке убирать шум с каждого пикселя дорого. Поэтому Stable Diffusion работает со [сжатой записью](/glossary/latent-diffusion/), её называют латентной. Картинку 512 × 512 по 3 числа на точку заменяет в ней сетка 64 × 64 по 4 числа на клетку, и чисел выходит в 48 раз меньше. Шум убирают в этой записи, а потом ещё одна сеть, декодер, разворачивает её в картинку.

## Как картинка слушается слов {#guidance}

Чтобы картинка вышла по описанию $$c$$, сеть на каждом шаге спрашивают дважды. С описанием она угадывает шум $$\varepsilon(x_t, c)$$, без него $$\varepsilon(x_t)$$, а разницу между ответами усиливают в $$w$$ раз.

$$\hat\varepsilon = \varepsilon(x_t) + w\,\big(\varepsilon(x_t, c) - \varepsilon(x_t)\big)$$

Получается $$\hat\varepsilon$$, догадка, по которой и убирают шум. При маленьком $$w$$ картинки выходят разными, но плохо следуют описанию. При большом следуют точно, но похожи друг на друга, а цвета слишком резкие. Приём называют [classifier-free guidance](/glossary/classifier-free-guidance/) или усилением подсказки.
