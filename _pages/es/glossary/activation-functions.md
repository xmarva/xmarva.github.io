---
layout: term
permalink: /es/glossary/activation-functions/
term: activation-functions
title: Funciones de activación
aka: ReLU, GELU, SiLU, sigmoide
seo_title: Funciones de activación, ReLU, GELU y sigmoide
seo_description: "Para qué necesita una red neuronal una curva y en qué se distingue ReLU de GELU, SiLU y la sigmoide. Una gráfica que se puede recorrer, fórmulas y código."
answer: La función de activación está entre las capas y dobla la línea recta. Sin ella, cien capas seguidas se plegarían en una, porque multiplicar por una matriz después de multiplicar por otra es volver a multiplicar por una matriz.
play:
  sigmoid: Sigmoide
  value: Valor
  slope: Pendiente
  note: Mueva el control y mire la pendiente. Por ella vuelve el error durante el entrenamiento. Donde es cero, la neurona no aprende nada.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "SwiGLU en lugar de ReLU, y qué cambió en un traductor"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "En qué se distinguen los modelos de hoy del transformer de 2017"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-activation-functions.png
og_image_alt: Funciones de activación, ReLU, GELU y sigmoide
last_modified_at: 2026-12-28
---

{% include glossary/activation-functions.liquid %}

## Fórmulas

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Aquí $$\Phi$$ es la parte de la distribución normal que queda a la izquierda de $$x$$.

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

## Por qué la sigmoide perdió terreno

Su pendiente nunca pasa de 0,25. Un error que vuelve a través de diez capas así se encoge al menos un millón de veces, y las primeras capas casi no aprenden. Es el gradiente que se desvanece. Donde hace falta una probabilidad o una compuerta, la sigmoide se quedó.

## ReLU {#relu}

A la derecha la pendiente de ReLU es exactamente uno, así que el error pasa de largo. Es barata, una sola comparación con cero. A la izquierda la pendiente es cero, y una neurona que se atascó allí en todos los ejemplos ya no vuelve. A esas neuronas las llaman muertas.

## GELU y SiLU {#gelu}

Las dos suavizan la esquina y bajan un poco de cero, así que a la izquierda también hay de dónde agarrarse. A simple vista casi no se distinguen.

| Función | Dónde aparece |
|---|---|
| ReLU | el transformer de 2017, las redes convolucionales |
| GELU | BERT, GPT-2, ViT |
| SiLU | dentro de SwiGLU, en Llama y Qwen |
| Sigmoide | las compuertas de una LSTM, una probabilidad a la salida |
