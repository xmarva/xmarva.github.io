---
layout: term
permalink: /es/glossary/label-smoothing/
term: label-smoothing
title: "Suavizado de etiquetas"
aka: "Label smoothing"
seo_title: "Suavizado de etiquetas, por qué no conviene el 100%"
seo_description: "El suavizado de etiquetas pide a un modelo un 91% de seguridad en vez del 100%. La fórmula, un experimento con dígitos escritos a mano y cuándo perjudica."
answer: "El suavizado de etiquetas es un pequeño cambio en el entrenamiento de un modelo que elige una respuesta entre varias. Normalmente se le enseña a dar el 100% a la respuesta correcta y 0 a las demás. Con el suavizado se le enseña a dar a la correcta un poco menos, por ejemplo el 91%, y a repartir el resto entre las otras. El modelo se vuelve menos seguro de sí mismo y a menudo se equivoca menos con ejemplos nuevos."
draw:
  label: "Qué se pide a un modelo que reconoce diez dígitos. Sin suavizado, el 100% para el correcto y 0 para los demás. Con suavizado, el 91% para el correcto y el 1% para cada uno de los demás."
  rows:
    - { name: "el correcto", width: 100, text: "100%", rest: true }
    - { name: "cada uno de los otros", width: 0, text: "0%", rest: true }
    - { name: "el correcto, suavizado", width: 91, text: "91%" }
    - { name: "los otros, suavizado", width: 1, text: "1%" }
  note: "Qué se pide a un modelo que debe decir cuál de los diez dígitos hay en la imagen. Las dos líneas de arriba son el entrenamiento habitual, y las dos de abajo, el entrenamiento con un suavizado de 0,1."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El suavizado de etiquetas en el entrenamiento de un traductor"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cuánto suavizado elegir, comprobado en una serie de pruebas"
sources:
  - "Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2015). [Rethinking the Inception architecture for computer vision](https://arxiv.org/abs/1512.00567). CVPR."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Müller, R., Kornblith, S., & Hinton, G. (2019). [When does label smoothing help?](https://arxiv.org/abs/1906.02629). NeurIPS."
near: [cross-entropy, softmax, knowledge-distillation, overfitting]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-label-smoothing.png
og_image_alt: "Suavizado de etiquetas, por qué no conviene el 100%"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$q = (1 - \varepsilon) \cdot \text{label} + \frac{\varepsilon}{K}$$

Aquí $$q$$ es la probabilidad que se le pide al modelo para una respuesta. La etiqueta (*label*) es 1 para la respuesta correcta y 0 para las demás, y $$K$$ es el número de respuestas posibles. El número $$\varepsilon$$ (épsilon) dice qué parte de la seguridad se quita a la respuesta correcta, y esa parte se reparte por igual entre todas las respuestas, incluida la correcta.

Lo más habitual es que $$\varepsilon$$ sea 0,1. Con diez dígitos la respuesta correcta recibe entonces 0,9 + 0,01 = 0,91, y cada una de las demás, 0,01.

## Qué tiene de malo el 100%

Un modelo da primero a cada respuesta una puntuación, que puede ser cualquier número, y la función [softmax](/glossary/softmax/) convierte las puntuaciones en probabilidades. Para obtener exactamente el 100%, la puntuación de la respuesta correcta tendría que ser infinitamente mayor que las otras. Por eso el entrenamiento sigue separando las puntuaciones aunque todas las respuestas sean ya correctas, y el modelo acaba casi seguro de todo lo que dice, incluidos sus errores.

Comparemos el error en los dos casos. El error es la [entropía cruzada](/glossary/cross-entropy/), un número que el entrenamiento reduce. En el entrenamiento habitual depende solo de la probabilidad de la respuesta correcta. Con suavizado cuentan las diez respuestas, la correcta con un peso de 0,91 y cada una de las demás con 0,01. El programa reparte el resto de la probabilidad por igual entre las nueve incorrectas.

```python
import math

classes, smoothing = 10, 0.1
low = smoothing / classes            # 0.01 for each class
high = 1 - smoothing + low           # 0.91 for the right one

print("chance   plain  smoothed")
for p in (0.5, 0.8, 0.91, 0.99, 0.9999):
    rest = (1 - p) / (classes - 1)   # the other nine share what is left
    plain = -math.log(p)
    smoothed = -high * math.log(p) - 9 * low * math.log(rest)
    print(f"{p:6}   {plain:5.2f}  {smoothed:8.2f}")
```

<pre class="gl-out" markdown="0"><code>chance   plain  smoothed
   0.5    0.69      0.89
   0.8    0.22      0.55
  0.91    0.09      0.50
  0.99    0.01      0.62
0.9999    0.00      1.03</code></pre>

La columna *chance* es la probabilidad que el modelo da a la respuesta correcta. En el entrenamiento habitual (*plain*) el error sigue bajando a medida que la probabilidad se acerca a 1. Con suavizado (*smoothed*) es mínimo en 0,91 y después vuelve a crecer. Un modelo seguro al 99,99% recibe un error de 1,03, mayor que el de un modelo seguro al 50%. Estar demasiado seguro deja de convenir.

## Una prueba con dígitos

Tomamos 500 imágenes de dígitos escritos a mano, entrenamos con ellas una red neuronal pequeña cinco veces sin suavizado y cinco veces con él, y la probamos con otras 1297 imágenes.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)

for smoothing in (0, 0.1):
    right, sure, wrong = [], [], []
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        loss = nn.CrossEntropyLoss(label_smoothing=smoothing)
        for step in range(500):
            optimizer.zero_grad()
            loss(net(x), y).backward()
            optimizer.step()
        with torch.no_grad():
            chance, answer = net(x_new).softmax(dim=-1).max(dim=-1)
        right.append((answer == y_new).float().mean())
        sure.append(chance[answer == y_new].mean())
        wrong.append(chance[answer != y_new].mean())
    print(f"smoothing {smoothing:3}   right {sum(right) / 5:.1%}",
          f"  sure when right {sum(sure) / 5:.0%}, when wrong {sum(wrong) / 5:.0%}")
```

<pre class="gl-out" markdown="0"><code>smoothing   0   right 96.2%   sure when right 98%, when wrong 75%
smoothing 0.1   right 98.1%   sure when right 84%, when wrong 38%</code></pre>

En promedio de las cinco veces, con suavizado (*smoothing 0.1*) la red acertó (*right*) en el 98,1% de los casos, y sin él, en el 96,2%.

Los otros dos números son la probabilidad media que la red daba a sus respuestas cuando acertaba (*sure when right*) y cuando se equivocaba (*when wrong*). En la red habitual eran el 98% y el 75%, y en la entrenada con suavizado, el 84% y el 38%. La diferencia es mayor, y así es más fácil ver qué respuestas conviene revisar.

## Dónde se usa

El método lo propusieron en 2015 Christian Szegedy y sus colegas para una red que reconoce qué hay en una foto. La proporción de errores bajó unos 0,2 puntos porcentuales.

Los autores del primer [transformer](/glossary/transformer/), el tipo de red neuronal de los modelos de lenguaje actuales, lo usaron en 2017 con $$\varepsilon = 0{,}1$$ en un modelo que traduce textos. Observaron que el modelo estaba menos seguro de cada palabra siguiente, pero las traducciones mejoraron.

## Cuándo perjudica

En 2019 Rafael Müller, Simon Kornblith y Geoffrey Hinton encontraron un caso en el que estorba. En la [destilación de conocimiento](/glossary/knowledge-distillation/) un modelo pequeño aprende de las probabilidades de uno grande. Le resulta útil saber que cierto 3 se parece a un 8 y casi nada a un 1. El suavizado enseña al modelo grande a considerar todas las respuestas incorrectas igual de malas, y esas pistas se pierden.

El suavizado cambia también el significado de las probabilidades. Ahora incluso el modelo más seguro dice cerca del 91% cuando hay diez respuestas, y hay que tenerlo en cuenta al tomar decisiones con ellas.
