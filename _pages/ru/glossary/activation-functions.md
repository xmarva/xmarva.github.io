---
layout: term
permalink: /ru/glossary/activation-functions/
term: activation-functions
title: Функции активации
aka: ReLU, GELU, SiLU, сигмоида
seo_title: Функции активации, чем отличаются ReLU, GELU и сигмоида
seo_description: "Зачем нейросети нелинейность и чем ReLU отличается от GELU, SiLU и сигмоиды. Интерактивный график, формулы и код на PyTorch."
answer: Функция активации стоит между слоями и пропускает каждое число через изогнутую кривую, например обращает все отрицательные в ноль. Без этого изгиба сто слоёв подряд сложились бы в один, потому что умножение на матрицу после умножения на матрицу — это снова умножение на матрицу.
play:
  sigmoid: Сигмоида
  value: Значение
  slope: Наклон
  note: Ведите ползунок и следите за наклоном. При обучении ошибка идёт по слоям назад, и в каждом слое её умножают на этот наклон. Где он равен нулю, до весов ничего не доходит, и нейрон не учится.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Что изменилось в модели-переводчике, когда ReLU заменили на SwiGLU"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Чем современные модели отличаются от трансформера 2017 года"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-activation-functions.png
og_image_alt: Функции активации, чем отличаются ReLU, GELU и сигмоида
last_modified_at: 2026-12-29
---

{% include glossary/activation-functions.liquid %}

## Формулы

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Здесь $$\Phi(x)$$ — вероятность того, что случайное число из нормального распределения окажется меньше $$x$$. Сигмоида — это $$1/(1+e^{-x})$$, а SiLU — это $$x$$, умноженный на неё.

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

Первый список в каждой строке — значения функции, второй — её наклон в тех же точках.

## Почему сигмоиду потеснили

Сигмоида сжимает любое число в промежуток от нуля до единицы. Её наклон никогда не бывает больше 0,25. При обучении ошибка идёт назад, от выхода ко входу, и в каждом слое умножается на наклон. После десяти таких слоёв от неё остаётся меньше одной миллионной, и первые слои почти не учатся. Это и есть затухающий градиент. Сигмоиду оставили там, где нужно число от нуля до единицы. Это вероятность на выходе модели или вентиль, то есть множитель, который решает, какую долю сигнала пропустить.

## ReLU {#relu}

Справа от нуля наклон ReLU ровно единица, поэтому ошибка проходит через неё без потерь. Считать ReLU легко, нужно только сравнить число с нулём. Слева от нуля наклон равен нулю. Если на всех примерах на вход нейрона приходит отрицательное число, его веса больше не меняются, и он всегда выдаёт ноль. Такие нейроны называют мёртвыми.

## GELU и SiLU {#gelu}

Обе сглаживают излом, который у ReLU в нуле, и чуть заходят ниже нуля. Поэтому слева от нуля у них есть наклон, и нейрон там продолжает учиться. На глаз они почти неотличимы.

| Функция | Где встречается |
|---|---|
| ReLU | трансформер 2017 года, свёрточные сети |
| GELU | BERT, GPT-2, ViT |
| SiLU | Llama и Qwen, внутри блока [SwiGLU](/blog/2026/transformers-from-scratch-05-llama/#7-swiglu) |
| Сигмоида | вентили в рекуррентных сетях LSTM, вероятность на выходе |
