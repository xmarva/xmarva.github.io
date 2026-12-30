---
layout: term
permalink: /es/glossary/mixed-precision/
term: mixed-precision
title: "Precisión mixta"
aka: "Mixed precision, AMP"
seo_title: "Precisión mixta, entrenar una red con 16 bits"
seo_description: "La precisión mixta guarda en 16 bits casi todos los números de una red neuronal y en 32 los delicados. Por qué solo con 16 bits no se aprende, con PyTorch."
answer: "La precisión mixta es una forma de entrenar redes neuronales en la que casi todos los cálculos se hacen con números cortos de 16 bits, y donde importa la exactitud, con números largos de 32. Los cortos ocupan la mitad de memoria, y los procesadores gráficos los multiplican mucho más rápido. Pero algunas correcciones son tan pequeñas que, al sumarlas a un número corto, no cambia nada. Por eso los pesos, los números que la red aprende, se guardan en 32 bits."
draw:
  label: "Qué números tienen 32 bits en el entrenamiento con precisión mixta y cuáles 16. Los pesos, el error y el gradiente tienen 32. Los resultados de las multiplicaciones y las puntuaciones tienen 16."
  rows:
    - { name: "pesos", width: 100, text: "32 bits" }
    - { name: "multiplicación", width: 50, text: "16 bits", rest: true }
    - { name: "puntuaciones", width: 50, text: "16 bits", rest: true }
    - { name: "error", width: 100, text: "32 bits" }
    - { name: "gradiente", width: 100, text: "32 bits" }
  note: "Cuántos bits ocupan los números en un paso del entrenamiento de una red pequeña. Las multiplicaciones, que se llevan casi todo el tiempo, se hacen en 16 bits. Los pesos y sus correcciones, es decir, el gradiente, tienen 32."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La precisión mixta en el entrenamiento de un traductor, con un gráfico de sus gradientes"
  - url: /blog/2025/inference-optimization/
    why: "Qué números cortos existen y cuánta memoria ahorran"
sources:
  - "Micikevicius, P., Narang, S., Alben, J., et al. (2017). [Mixed precision training](https://arxiv.org/abs/1710.03740). ICLR 2018."
  - "Kalamkar, D., Mudigere, D., Mellempudi, N., et al. (2019). [A study of BFLOAT16 for deep learning training](https://arxiv.org/abs/1905.12322). arXiv."
near: [number-formats, backpropagation, adam, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mixed-precision.png
og_image_alt: "Precisión mixta, entrenar una red con 16 bits"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué pierde un número corto

Una computadora guarda un número decimal en cierta cantidad de bits, es decir, ceros y unos. En las redes neuronales lo habitual son 32, y ese formato se llama float32. Hay dos formatos cortos de 16 bits. El primero, float16, es más exacto, pero no puede guardar números muy grandes ni muy pequeños. El segundo, bfloat16, abarca casi el mismo intervalo que float32, pero conserva solo dos o tres cifras significativas. Hay más detalles en la página sobre [formatos numéricos](/glossary/number-formats/).

Veamos qué le pasa al entrenamiento si todo es de 16 bits.

```python
import torch

update = 0.0001
for name in ("float32", "float16", "bfloat16"):
    kind = getattr(torch, name)
    weight = torch.tensor(1.0, dtype=kind)
    for step in range(1000):
        weight += update                     # a thousand small steps
    tiny = torch.tensor(1e-8, dtype=kind)    # a small gradient
    large = torch.tensor(70_000, dtype=kind)
    print(f"{name:8} 1 + 1000 steps = {weight.item():.4f}   1e-8 is {tiny.item():.0e}",
          f"  70,000 is {large.item():,.0f}")
```

<pre class="gl-out" markdown="0"><code>float32  1 + 1000 steps = 1.1000   1e-8 is 1e-08   70,000 is 70,000
float16  1 + 1000 steps = 1.0000   1e-8 is 0e+00   70,000 is inf
bfloat16 1 + 1000 steps = 1.0000   1e-8 is 1e-08   70,000 is 70,144</code></pre>

La primera columna es un peso que empieza en 1 y crece mil veces en 0,0001. En float32 llega a 1,1. En los dos formatos cortos sigue siendo 1, porque los números vecinos que pueden guardar están demasiado lejos entre sí, y 1,0001 se redondea cada vez de nuevo a 1. Los pesos de ese tamaño no se moverían nunca, aunque sus correcciones son acertadas.

La segunda columna es un gradiente pequeño, es decir, un número que muestra cómo corregir un peso. Vale 0,00000001, que Python escribe como `1e-08`. En float16 se convierte en cero, `0e+00`. La tercera es el número 70 000, demasiado grande para float16, donde se vuelve infinito (`inf`), y que bfloat16 guarda como 70 144.

## Qué se guarda en 32 bits

Por eso el trabajo se reparte. Las multiplicaciones por las tablas grandes de pesos se llevan casi todo el tiempo, y allí un pequeño error no hace daño, así que se hacen en 16 bits. Los pesos se guardan en 32 bits, y las correcciones se les suman también en 32 bits.

En PyTorch de esto se encarga `autocast`, que elige por sí mismo el formato de cada operación.

```python
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.Linear(512, 10))
x, y = torch.randn(8, 512), torch.randint(0, 10, (8,))

with torch.autocast("cpu", dtype=torch.bfloat16):
    inner = net[0](x)           # multiplication by a table
    normal = net[1](inner)      # LayerNorm
    scores = net[2](normal)
    loss = nn.functional.cross_entropy(scores, y)
loss.backward()

for name, value in (("weights", net[0].weight), ("after multiplication", inner),
                    ("scores", scores), ("error", loss), ("gradient", net[0].weight.grad)):
    print(f"{name:21} {value.dtype}")
```

<pre class="gl-out" markdown="0"><code>weights               torch.float32
after multiplication  torch.bfloat16
scores                torch.bfloat16
error                 torch.float32
gradient              torch.float32</code></pre>

El programa muestra el formato de los números en cada etapa de un paso del entrenamiento. Los pesos (*weights*) están en float32. Después de la multiplicación (*after multiplication*) salen números en bfloat16. Las puntuaciones (*scores*), los números que la red da a cada una de las diez respuestas posibles, también están en bfloat16. El error (*error*) se calcula en float32. El gradiente (*gradient*) tiene el mismo formato que los pesos, float32.

## Cómo salvar los gradientes pequeños

Con bfloat16 no hace falta nada más. Con float16 hay otro peligro. El gradiente terminado se guarda en 32 bits, pero los números del camino hacia él, desde el error hasta los pesos, se calculan en 16, y los pequeños se convierten en cero ya allí. Por eso se usa un truco llamado escalado de la pérdida (*loss scaling*), donde «pérdida» es otro nombre del error. El error se multiplica por un número grande, por ejemplo 65 536, y todos los gradientes crecen en la misma proporción, y los pequeños ya no se convierten en cero. Antes de cambiar los pesos, los gradientes se dividen por el mismo número. En PyTorch lo hace `GradScaler`.

En nuestra [lección sobre el entrenamiento de un traductor](/blog/2026/transformers-from-scratch-03-training/) un gradiente de 0,00000001 se convirtió en cero en float16, y multiplicado por 65 536 se conservó.

## Qué se gana

El método lo describieron en 2017 Paulius Micikevicius y sus colegas de NVIDIA y Baidu. En sus experimentos las redes necesitaban casi dos veces menos memoria, y los resultados eran los mismos que con 32 bits. La ganancia en velocidad depende del procesador gráfico. Los modernos tienen unidades especiales para los números cortos.

Hoy los modelos grandes suelen entrenarse así, a menudo con bfloat16. Los pesos de los modelos terminados, que ya no se entrenan, a menudo se comprimen aún más, hasta 8 o 4 bits.
