---
layout: term
permalink: /es/glossary/expert-router/
term: expert-router
title: "Enrutador"
aka: "Router, gating network"
seo_title: "Enrutador en una mezcla de expertos, cómo los elige"
seo_description: "Cómo puntúa a los expertos el enrutador de una mezcla de expertos, por qué tiende a preferir siempre a los mismos y cómo reparte el trabajo DeepSeek-V3."
answer: "Un enrutador es una parte pequeña de un modelo de lenguaje construido como mezcla de expertos. En un modelo así cada capa, es decir, cada paso del procesamiento, contiene muchas redes, los expertos, y cada token, una palabra o un trozo de palabra, lo procesan solo unos pocos. El enrutador decide cuáles. Da a cada experto una puntuación para ese token y elige las más altas. Aprende a hacerlo junto con el resto del modelo."
draw:
  label: "Las probabilidades de ocho expertos para un token. El experto 4 tiene un 38% y el experto 6 un 28%, y son los elegidos. Los demás tienen entre un 2 y un 9%."
  rows:
    - { name: "experto 1", width: 8, text: "8%", rest: true }
    - { name: "experto 2", width: 2, text: "2%", rest: true }
    - { name: "experto 3", width: 6, text: "6%", rest: true }
    - { name: "experto 4", width: 38, text: "38%" }
    - { name: "experto 5", width: 9, text: "9%", rest: true }
    - { name: "experto 6", width: 28, text: "28%" }
    - { name: "experto 7", width: 3, text: "3%", rest: true }
    - { name: "experto 8", width: 7, text: "7%", rest: true }
  note: "Las probabilidades que un enrutador da a ocho expertos para un token. Los números son inventados y están redondeados. Los dos expertos con la probabilidad más alta procesan el token, y los otros seis no hacen nada."
lessons:
  - url: /blog/2026/mixture-of-experts/
    why: "Cómo se comportan los enrutadores cuando el trabajo se reparte por igual y cuando no"
  - url: /blog/2026/transformer-architectures-07-moe/
    why: "El enrutador de OLMoE, un modelo real con 64 expertos por capa"
sources:
  - "Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). ICLR."
  - "Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch transformers: scaling to trillion parameter models with simple and efficient sparsity](https://arxiv.org/abs/2101.03961). JMLR."
  - "Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). [Auxiliary-loss-free load balancing strategy for mixture-of-experts](https://arxiv.org/abs/2408.15664). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [mixture-of-experts, softmax, feed-forward, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-expert-router.png
og_image_alt: "Enrutador en una mezcla de expertos, cómo los elige"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo elige

Un enrutador es una sola tabla de pesos, es decir, de números aprendidos. El modelo multiplica por ella el vector de un token, la lista de números que lo describe, y obtiene una puntuación para cada experto.

$$p = \text{softmax}(W x)$$

Aquí $$x$$ es el vector del token y $$W$$ es la tabla. La función [softmax](/glossary/softmax/) convierte las puntuaciones en probabilidades $$p$$ que suman 1. Aquí no hay ningún sorteo. Siempre se eligen los expertos con las probabilidades más altas, en este caso dos de ocho.

```python
import torch

# one score for each expert
scores = torch.tensor([0.4, -1.1, 0.1, 2.0, 0.6, 1.7, -0.5, 0.3])
chances = scores.softmax(dim=-1)
top, experts = chances.topk(2)
shares = top / top.sum()
print("chances", [round(p, 2) for p in chances.tolist()])
print("experts", (experts + 1).tolist())
print("shares ", [round(p, 2) for p in shares.tolist()])
```

<pre class="gl-out" markdown="0"><code>chances [0.08, 0.02, 0.06, 0.38, 0.09, 0.28, 0.03, 0.07]
experts [4, 6]
shares  [0.57, 0.43]</code></pre>

Las puntuaciones (*scores*) son inventadas. Las probabilidades más altas (*chances*) son las de los expertos 4 y 6, 0,38 y 0,28. El programa divide las dos, antes de redondear, entre su suma y obtiene las partes (*shares*) 0,57 y 0,43. Así, el 57% del resultado para este token viene del experto 4 y el 43%, del experto 6.

El número de expertos cambia de un modelo a otro. Estos son tres modelos de lenguaje publicados.

| Modelo | Expertos en una capa | Elegidos para un token |
|---|---|---|
| Mixtral 8x7B | 8 | 2 |
| OLMoE | 64 | 8 |
| DeepSeek-V3 | 256 | 8 |

## Por qué elige siempre a los mismos

A veces el enrutador envía casi todos los tokens a uno o dos expertos. Ocurre así. Al empezar el entrenamiento, uno de los expertos resulta por azar un poco mejor que los demás. El enrutador le envía más tokens. Ese experto aprende de más ejemplos, mejora todavía más y recibe aún más tokens. Los otros reciben pocos ejemplos y casi no aprenden. Noam Shazeer y sus colegas, que en 2017 usaron mezclas en modelos de lenguaje, escribieron que ese desequilibrio se refuerza a sí mismo.

En nuestra [lección sobre mezclas](/blog/2026/mixture-of-experts/#keeping-the-experts-busy) entrenamos un modelo pequeño con seis capas de este tipo y ocho expertos en cada una. En tres capas un solo experto recibía entre el 94 y el 98% de los tokens.

## Cómo repartir el trabajo por igual

La primera forma es una penalización. Al entrenarse, un modelo intenta reducir su error. Al error se le suma un número que crece cuando unos pocos expertos hacen casi todo el trabajo, y así el enrutador aprende a usar también a los demás.

DeepSeek-V3 lo hace de otra manera. Cada experto tiene una corrección, un número que se suma a su probabilidad solo en el momento de elegir. Después de cada paso del entrenamiento baja un poco para los expertos cargados y sube para los libres.

```python
import torch

torch.manual_seed(0)
# 4,096 vectors that have something in common
tokens = torch.randn(4096, 64) + 0.5 * torch.randn(64)
router = torch.randn(8, 64) / 8
chances = (tokens @ router.T).softmax(dim=-1)
bias = torch.zeros(8)

def load():  # how many tokens each expert receives, 1024 is an equal share
    return torch.bincount((chances + bias).topk(2).indices.flatten(), minlength=8)

print("before", load().tolist())
for step in range(2000):
    bias += 0.001 * torch.sign(1024 - load())  # busy experts down, idle ones up
print("after ", load().tolist())
```

<pre class="gl-out" markdown="0"><code>before [226, 1108, 1139, 1877, 1457, 863, 680, 842]
after  [1030, 1022, 1020, 1019, 1025, 1041, 1019, 1016]</code></pre>

Aquí hay 4096 tokens, y cada uno va a dos de los ocho expertos, así que un reparto igual sería de 4096 · 2 / 8 = 1024 tokens. Los vectores de los tokens se hicieron parecidos a propósito, para que el enrutador prefiera a unos expertos. Antes de las correcciones (*before*) el experto más libre recibe 226, y el más cargado, 1877. Después de 2000 correcciones pequeñas (*after*) cada uno recibe unos 1024.

Las partes con las que se suman los resultados de los expertos se calculan sin la corrección. La corrección solo influye en la elección de los expertos.

## Otro enrutador

La palabra tiene un segundo significado. También se llama enrutador al programa que envía la petición de un usuario a uno de varios modelos, por ejemplo una pregunta sencilla a uno barato. Ese programa mira la petición entera una sola vez. El enrutador de esta página trabaja dentro de un modelo y elige de nuevo para cada token en cada capa.
