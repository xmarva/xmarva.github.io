---
layout: term
permalink: /ru/glossary/diffusion-model/
term: diffusion-model
title: Диффузионная модель
aka: Diffusion model, DDPM, Stable Diffusion
seo_title: Диффузионная модель, как из шума получается картинка
seo_description: "Как диффузионная модель убирает шум шаг за шагом и чем от неё отличается flow matching. Точки, которые складываются в рисунок, и код на PyTorch."
answer: Картинку понемногу портят шумом, а сеть учат угадывать, какой шум добавили. Обученная сеть умеет и обратное. Она берёт чистый шум и убирает его по чуть-чуть, пока не останется картинка, которой раньше не было.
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
last_modified_at: 2026-12-29
---

{% include glossary/diffusion-model.liquid %}

## Формула

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

Здесь $$x_0$$ — картинка, $$\varepsilon$$ — шум, $$t$$ — номер шага, $$x_t$$ — картинка, испорченная к этому шагу, а $$\bar\alpha_t$$ говорит, сколько от картинки ещё осталось. Сеть видит $$x_t$$ и угадывает $$\varepsilon$$. Вот вся модель целиком, только вместо картинок она учится на числах вокруг −2 и 2. Вывод показывает, что из чистого шума она собрала те же две кучки, левую (left heap) и правую (right heap), примерно по половине чисел в каждой.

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

Здесь сеть угадывает, в какую сторону двигать точку, чтобы из шума получилась картинка. При обучении точку шума соединяют с точкой картинки прямым отрезком, и сеть учится показывать направление вдоль него. Поэтому корни из формулы выше здесь не нужны, картинку и шум складывают в долях $$1-t$$ и $$t$$. Так обучены Stable Diffusion 3 и многие модели после неё. Мы проверили обе сети на рисунке мозга с этой страницы, и flow matching нужно чуть меньше шагов.

| Шагов | Диффузия | Flow matching |
|---|---|---|
| 4 | 32 % | 34 % |
| 8 | 55 % | 62 % |
| 16 | 66 % | 72 % |
| 64 | 75 % | 77 % |

В таблице доля точек, попавших на линии рисунка. Сам шум попадает на них в 24 % случаев.

## Латентная диффузия {#latent-diffusion}

Убирать шум с каждого пикселя дорого. Stable Diffusion сначала сжимает картинку 512 × 512 в сетку 64 × 64, где чисел в 48 раз меньше. Такую сжатую запись называют латентной. Шум убирают в ней, а потом ещё одна сеть, декодер, разворачивает её обратно в картинку.

## Как картинка слушается слов {#guidance}

$$\hat\varepsilon = \varepsilon(x_t) + w\,\big(\varepsilon(x_t, c) - \varepsilon(x_t)\big)$$

На каждом шаге сеть спрашивают дважды. $$\varepsilon(x_t, c)$$ — шум, который она угадала с описанием $$c$$, а $$\varepsilon(x_t)$$ — без него. Разницу усиливают в $$w$$ раз и получают $$\hat\varepsilon$$, догадку, по которой и убирают шум. При маленьком $$w$$ картинки выходят разными, но плохо следуют описанию. При большом они точно ему следуют, зато похожи друг на друга, а цвета получаются слишком резкими. Приём называют classifier-free guidance.
