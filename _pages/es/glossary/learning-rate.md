---
layout: term
permalink: /es/glossary/learning-rate/
term: learning-rate
title: "Tasa de aprendizaje"
aka: "Learning rate, tamaño del paso"
seo_title: "Tasa de aprendizaje, qué tamaño deben tener los pasos"
seo_description: "Qué es la tasa de aprendizaje de una red neuronal, qué pasa cuando es demasiado alta o baja, cómo cambia durante el entrenamiento y cómo elegirla."
answer: "La tasa de aprendizaje es un número que dice con qué fuerza cambia una red neuronal, un programa que aprende con ejemplos, después de cada grupo de ellos. La red da una respuesta, la compara con la correcta y corrige sus pesos, los números con los que trabaja. Si las correcciones son demasiado grandes, se salta una y otra vez una buena solución, y si son demasiado pequeñas, el entrenamiento tarda demasiado. Suele ser el primer ajuste que se elige."
draw:
  label: "Respuestas correctas tras el mismo entrenamiento con distintas tasas. 10% con 0,0001, 14% con 0,001, 66% con 0,01, 93% con 0,1, 97% con 1 y 10% con 10."
  rows:
    - { name: "0,0001", width: 10, text: "10%", rest: true }
    - { name: "0,001", width: 14, text: "14%", rest: true }
    - { name: "0,01", width: 66, text: "66%", rest: true }
    - { name: "0,1", width: 93, text: "93%" }
    - { name: "1", width: 97, text: "97%" }
    - { name: "10", width: 10, text: "10%", rest: true }
  note: "A la izquierda hay seis tasas de aprendizaje, y a la derecha, la proporción de respuestas correctas de la misma red tras el mismo entrenamiento. Aprende a leer dígitos escritos a mano, y son diez, así que respondiendo al azar se obtiene un 10%."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La tasa de aprendizaje de un traductor y por qué cambia por el camino"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cómo se eligió la tasa, con un gráfico de todos los intentos"
sources:
  - "Bengio, Y. (2012). [Practical recommendations for gradient-based training of deep architectures](https://arxiv.org/abs/1206.5533). arXiv."
  - "Loshchilov, I., & Hutter, F. (2016). [SGDR: stochastic gradient descent with warm restarts](https://arxiv.org/abs/1608.03983). ICLR."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [warmup, adam, gradient-descent, gradient-clipping]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-learning-rate.png
og_image_alt: "Tasa de aprendizaje, qué tamaño deben tener los pasos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$w \leftarrow w - \eta \, g$$

Aquí $$w$$ es uno de los pesos de la red, y la flecha indica que se sustituye por lo que hay a la derecha. El error es un número que muestra lo lejos que están las respuestas de la red de las correctas. El gradiente $$g$$ dice cómo cambia el error cuando ese peso crece un poco. Lo halla un cálculo llamado [retropropagación](/glossary/backpropagation/), que recorre la red desde el final hasta el principio.

La tasa de aprendizaje es la letra griega $$\eta$$ (eta). El signo menos está ahí porque queremos que el error baje. Esta forma de aprender se llama [descenso de gradiente](/glossary/gradient-descent/).

Por ejemplo, si el gradiente es 2 y la tasa es 0,1, el peso disminuye en 0,2.

## Seis tasas para una misma red

Tomamos una red pequeña y le enseñamos seis veces a leer dígitos escritos a mano. Cada vez todo es igual excepto la tasa.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for rate in (0.0001, 0.001, 0.01, 0.1, 1, 10):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    for epoch in range(20):
        for part in torch.randperm(1000).split(50):
            loss = nn.functional.cross_entropy(net(x[part]), y[part])
            net.zero_grad()
            loss.backward()
            with torch.no_grad():
                for w in net.parameters():
                    w -= rate * w.grad  # the step
    right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
    print(f"learning rate {rate:6}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>learning rate 0.0001   right answers 10%
learning rate  0.001   right answers 14%
learning rate   0.01   right answers 66%
learning rate    0.1   right answers 93%
learning rate      1   right answers 97%
learning rate     10   right answers 10%</code></pre>

Cada línea muestra la tasa (*learning rate*) y la proporción de respuestas correctas (*right answers*) con dígitos que la red no ha visto. Cada vez recorre los ejemplos veinte veces. Con 0,0001 no es suficiente, y no aprende casi nada. Con 0,01 va por buen camino, pero todavía no ha llegado. Con 1 lee el 97% de los dígitos nuevos. Con 10 los pasos son tan grandes que la red se estropea y no acierta más que respondiendo al azar.

Una tasa diez veces mayor o menor da un resultado muy distinto. Por eso primero se prueban tasas separadas por un factor de diez, como 0,01, 0,1 y 1, y después los números entre las mejores.

La tasa de 1 conviene a esta red y a este método. Con [Adam](/glossary/adam/) y sus variantes, los métodos más usados hoy, las tasas habituales son mucho menores, unos 0,001 para una red pequeña y 0,0001 para un gran modelo de lenguaje.

## Por qué cambia durante el entrenamiento

Los primeros pasos se hacen pequeños, porque los números de una red nueva son aleatorios y una corrección grande puede estropearla. Después la red todavía está lejos de una buena solución, y los pasos grandes son útiles. Al final estorban, porque la red se salta una y otra vez la solución. Por eso la tasa se cambia según un plan, que en inglés se llama *schedule*.

```python
import math

peak, warmup, total = 0.001, 1000, 10_000

def rate(step):
    if step < warmup:
        return peak * step / warmup               # the rate grows
    part = (step - warmup) / (total - warmup)     # how much is behind, from 0 to 1
    return peak * (1 + math.cos(math.pi * part)) / 2  # and slowly goes down

for step in (0, 100, 500, 1000, 3000, 5500, 8000, 10_000):
    print(f"step {step:6,}   rate {rate(step):.6f}")
```

<pre class="gl-out" markdown="0"><code>step      0   rate 0.000000
step    100   rate 0.000100
step    500   rate 0.000500
step  1,000   rate 0.001000
step  3,000   rate 0.000883
step  5,500   rate 0.000500
step  8,000   rate 0.000117
step 10,000   rate 0.000000</code></pre>

Durante los primeros mil pasos (*step*) la tasa (*rate*) crece desde cero, lo que se llama [calentamiento](/glossary/warmup/). Después baja por una curva que parece media onda, despacio al principio, más rápido en el medio y otra vez despacio cerca del final. Este plan se llama coseno (*cosine schedule*), por la función `math.cos` del programa.

Así se entrenó GPT-3, un gran modelo de lenguaje de 2020. Su tasa creció durante los primeros 375 millones de tokens, es decir, trozos de texto, y después bajó según un coseno hasta una décima parte de su valor máximo.

## Cómo elegirla

| Qué se ve | Qué probar |
|---|---|
| El error baja muy despacio desde el primer paso | una tasa diez veces mayor |
| El error baja y después salta arriba y abajo | una tasa dos o tres veces menor |
| El error crece, o el programa escribe `nan` («no es un número») | una tasa diez veces menor, y calentamiento |
| El error bajó rápido y se detuvo | reducir la tasa hacia el final |

Si cambia cuántos ejemplos ve la red antes de cada corrección, vuelva a buscar la tasa. Con más ejemplos el gradiente es más exacto, y los pasos suelen poder ser más grandes.
