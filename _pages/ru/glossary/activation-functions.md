---
layout: term
permalink: /ru/glossary/activation-functions/
term: activation-functions
title: Функции активации
aka: ReLU, GELU, SiLU, сигмоида
seo_title: Функции активации, чем отличаются ReLU, GELU и сигмоида
seo_description: "Зачем нейросети нелинейность и чем ReLU отличается от GELU, SiLU и сигмоиды. График, по которому можно ходить, формулы и код на PyTorch."
answer: Функция активации стоит между слоями и гнёт прямую линию. Без неё сто слоёв подряд сложились бы в один, потому что умножение на матрицу после умножения на матрицу — это снова умножение на матрицу.
play:
  sigmoid: Сигмоида
  value: Значение
  slope: Наклон
  note: Ведите ползунок и следите за наклоном. По нему ошибка идёт обратно при обучении. Где он равен нулю, там нейрон ничего не узнаёт.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "SwiGLU вместо ReLU, и что от этого изменилось в переводчике"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Чем современные модели отличаются от трансформера 2017 года"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-activation-functions.png
og_image_alt: Функции активации, чем отличаются ReLU, GELU и сигмоида
last_modified_at: 2026-12-28
---

{% include glossary/activation-functions.liquid %}

## Формулы

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Здесь $$\Phi$$ — доля нормального распределения левее $$x$$.

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-3., -1., -0.1, 0., 0.1, 1., 3.], requires_grad=True)
for name, f in [("sigmoid", torch.sigmoid), ("ReLU", F.relu), ("GELU", F.gelu), ("SiLU", F.silu)]:
    y = f(x)
    slope, = torch.autograd.grad(y.sum(), x)
    print(f"{name:8}", [round(v, 2) for v in y.tolist()], [round(v, 2) for v in slope.tolist()])
```

<pre class="gl-out" markdown="0"><code>sigmoid [0.05, 0.27, 0.48, 0.5, 0.52, 0.73, 0.95] [0.05, 0.2, 0.25, 0.25, 0.25, 0.2, 0.05]
ReLU [0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 3.0] [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
GELU [-0.0, -0.16, -0.05, 0.0, 0.05, 0.84, 3.0] [-0.01, -0.08, 0.42, 0.5, 0.58, 1.08, 1.01]
SiLU [-0.14, -0.27, -0.05, 0.0, 0.05, 0.73, 2.86] [-0.09, 0.07, 0.45, 0.5, 0.55, 0.93, 1.09]</code></pre>

## Почему сигмоиду потеснили

Её наклон никогда не бывает больше 0,25. Ошибка, проходя назад через десять таких слоёв, уменьшается не меньше чем в миллион раз, и первые слои почти не учатся. Это и есть затухающий градиент. Там, где нужна вероятность или вентиль, сигмоида осталась.

## ReLU {#relu}

У ReLU наклон справа ровно единица, поэтому ошибка проходит насквозь. Считать её легко, нужно только сравнить с нулём. Слева наклон ноль, и нейрон, который застрял там на всех примерах, уже не вернётся. Такие нейроны называют мёртвыми.

## GELU и SiLU {#gelu}

Обе сглаживают угол и чуть заходят ниже нуля, поэтому слева тоже есть за что зацепиться. На глаз они почти неотличимы.

| Функция | Где встречается |
|---|---|
| ReLU | трансформер 2017 года, свёрточные сети |
| GELU | BERT, GPT-2, ViT |
| SiLU | внутри SwiGLU, Llama и Qwen |
| Сигмоида | вентили LSTM, вероятность на выходе |
