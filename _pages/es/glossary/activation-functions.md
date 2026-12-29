---
layout: term
permalink: /es/glossary/activation-functions/
term: activation-functions
title: Funciones de activación
aka: ReLU, GELU, SiLU, sigmoide
seo_title: Funciones de activación, ReLU, GELU y sigmoide
seo_description: "Para qué necesita una red neuronal una curva y en qué se distingue ReLU de GELU, SiLU y la sigmoide. Una gráfica que se puede recorrer, fórmulas y código."
answer: La función de activación está entre las capas y pasa cada número por una curva, por ejemplo convierte en cero todos los negativos. Sin ella, cien capas seguidas se plegarían en una, porque multiplicar por una matriz después de multiplicar por otra es volver a multiplicar por una matriz.
play:
  sigmoid: Sigmoide
  value: Valor
  slope: Pendiente
  note: Mueva el control y mire la pendiente. Durante el entrenamiento el error vuelve por las capas, y cada una lo multiplica por esta pendiente. Donde es cero, no llega nada a los pesos y la neurona no aprende.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Qué cambió en un modelo traductor al poner SwiGLU en lugar de ReLU"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "En qué se distinguen los modelos de hoy del transformer de 2017"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-activation-functions.png
og_image_alt: Funciones de activación, ReLU, GELU y sigmoide
last_modified_at: 2026-12-29
---

{% include glossary/activation-functions.liquid %}

## Fórmulas

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Aquí $$\Phi(x)$$ es la probabilidad de que un número al azar de la distribución normal sea menor que $$x$$. La sigmoide es $$1/(1+e^{-x})$$, y SiLU es $$x$$ multiplicado por ella.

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

La primera lista de cada línea son los valores de la función; la segunda, su pendiente en los mismos puntos.

## Por qué la sigmoide perdió terreno

La sigmoide comprime cualquier número al intervalo entre cero y uno. Su pendiente nunca pasa de 0,25. Durante el entrenamiento el error vuelve de la salida a la entrada, y cada capa lo multiplica por la pendiente. Después de diez capas así queda menos de una millonésima, y las primeras capas casi no aprenden. Es el gradiente que se desvanece. La sigmoide se quedó donde hace falta un número entre cero y uno. Puede ser una probabilidad a la salida o una compuerta, es decir, un factor que decide qué parte de la señal pasa.

## ReLU {#relu}

A la derecha del cero la pendiente de ReLU es exactamente uno, así que el error la atraviesa sin pérdidas. Es barata, basta con comparar un número con cero. A la izquierda la pendiente es cero. Si una neurona recibe un número negativo en todos los ejemplos, sus pesos ya no cambian y siempre da cero. A esas neuronas las llaman muertas.

## GELU y SiLU {#gelu}

Las dos suavizan el quiebre que ReLU tiene en el cero y bajan un poco por debajo de cero. Por eso también tienen pendiente a la izquierda, y la neurona sigue aprendiendo allí. A simple vista casi no se distinguen.

| Función | Dónde aparece |
|---|---|
| ReLU | el transformer de 2017, las redes convolucionales |
| GELU | BERT, GPT-2, ViT |
| SiLU | Llama y Qwen, dentro del bloque [SwiGLU](/blog/2026/transformers-from-scratch-05-llama/#7-swiglu) |
| Sigmoide | las compuertas de las redes recurrentes LSTM, una probabilidad a la salida |
