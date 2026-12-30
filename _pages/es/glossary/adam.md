---
layout: term
permalink: /es/glossary/adam/
term: adam
title: "Adam"
aka: "Adaptive moment estimation, optimizador Adam"
seo_title: "Adam, un optimizador con un paso para cada peso"
seo_description: "Cómo funciona el optimizador Adam, con palabras sencillas. Por qué recuerda los gradientes, qué significan sus ajustes y cómo se compara con el descenso simple."
answer: "Adam, junto con sus variantes, es la forma más común de entrenar redes neuronales, programas que aprenden con ejemplos. Una red aprende corrigiendo sus pesos, los números con los que trabaja, y Adam decide de qué tamaño es cada corrección. Para cada peso recuerda en qué dirección se lo ha corregido últimamente y con cuánta fuerza. Un peso corregido siempre hacia el mismo lado avanza a toda velocidad, y uno corregido de un lado a otro se mueve mucho más despacio."
draw:
  label: "Respuestas correctas de una red entrenada con descenso simple y con Adam, con tres tasas cada uno. Descenso simple 22, 50 y 38%. Adam 58, 87 y 85%."
  rows:
    - { name: "descenso, 0,03", width: 22, text: "22%", rest: true }
    - { name: "descenso, 0,3", width: 50, text: "50%", rest: true }
    - { name: "descenso, 3", width: 38, text: "38%", rest: true }
    - { name: "Adam, 0,001", width: 58, text: "58%" }
    - { name: "Adam, 0,01", width: 87, text: "87%" }
    - { name: "Adam, 0,1", width: 85, text: "85%" }
  note: "Proporción de respuestas correctas de la misma red tras el mismo número de pasos, entrenada con descenso de gradiente simple y con Adam. Los números de la izquierda son tasas de aprendizaje, y con cada método se probaron tres."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Adam en el entrenamiento de un traductor"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Qué tasa de aprendizaje y qué calentamiento elegir, comprobado en una serie de pruebas"
sources:
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
near: [adamw, gradient-descent, learning-rate, muon]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-adam.png
og_image_alt: "Adam, un optimizador con un paso para cada peso"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

La regla con la que se cambian los pesos se llama optimizador. La más sencilla es el [descenso de gradiente](/glossary/gradient-descent/). En él, el paso es el gradiente multiplicado por la [tasa de aprendizaje](/glossary/learning-rate/), un número elegido de antemano que fija el tamaño de los pasos. El gradiente muestra cómo cambia el error de la red cuando un peso crece un poco. Por eso el peso se mueve en sentido contrario, y el error disminuye. Los gradientes de distintos pesos pueden ser muy diferentes, mil para uno y una milésima para otro, y una sola tasa no puede servir para los dos.

Adam guarda dos promedios para cada peso.

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$

Aquí $$g$$ es el gradiente nuevo. El número $$m$$ es el promedio de los gradientes recientes y muestra la dirección. El número $$v$$ es el promedio de sus cuadrados y muestra lo grandes que suelen ser. Los ajustes $$\beta_1 = 0{,}9$$ y $$\beta_2 = 0{,}999$$ dicen con qué lentitud se olvida el pasado. El primer promedio recuerda más o menos los últimos diez pasos, y el segundo, los últimos mil.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon}$$

Aquí $$w$$ es el peso, y las flechas indican que el número de la izquierda se sustituye por lo que hay a la derecha. El paso es el primer promedio dividido por la raíz del segundo y multiplicado por la tasa $$\eta$$. El número diminuto $$\epsilon$$ está ahí para no dividir por cero.

## Tres pesos

Demos a Adam tres pesos con gradientes distintos y veamos cuánto se mueve cada uno en diez pasos.

```python
import math

def adam(gradients, rate=0.001, keep=0.9, keep_size=0.999, tiny=1e-8):
    mean = size = weight = 0
    for step, g in enumerate(gradients, start=1):
        # where the gradient usually points, and how large it usually is
        mean = keep * mean + (1 - keep) * g
        size = keep_size * size + (1 - keep_size) * g * g
        # both start from zero, and at first this makes them too small
        m, s = mean / (1 - keep ** step), size / (1 - keep_size ** step)
        weight -= rate * m / (math.sqrt(s) + tiny)
    return weight

for name, gradients in (("1000 each time", [1000] * 10),
                        ("0.001 each time", [0.001] * 10),
                        ("5 and -5 in turn", [5, -5] * 5)):
    plain = -0.001 * sum(gradients)
    print(f"{name:16}  plain descent {plain:9.5f}   Adam {adam(gradients):8.5f}")
```

<pre class="gl-out" markdown="0"><code>1000 each time    plain descent -10.00000   Adam -0.01000
0.001 each time   plain descent  -0.00001   Adam -0.01000
5 and -5 in turn  plain descent  -0.00000   Adam -0.00155</code></pre>

Cada línea muestra cuánto ha cambiado un peso. El signo menos indica que disminuyó.

El primer peso recibe cada vez un gradiente de 1000, y el segundo, de 0,001 (*each time* es «cada vez»). La tasa es 0,001 en los dos métodos. Con el descenso simple (*plain descent*), el primero se mueve 10 y el segundo 0,00001, un millón de veces menos. Con Adam los dos se mueven 0,01, es decir, diez pasos de 0,001. Al dividir, el tamaño del gradiente se cancela como los factores iguales de una fracción, y solo queda la dirección.

El tercer peso recibe 5 y −5 por turnos (*in turn*). Con el descenso simple avanza 0,005 hacia un lado y luego otro tanto hacia atrás, así que tras diez pasos está donde empezó, y −0.00000 es simplemente cero. Adam lo mueve 0,00155, unas seis veces menos que a los otros, porque su promedio es casi cero mientras que el tamaño habitual es grande. Si las correcciones se contradicen, Adam da pasos pequeños.

Una línea del programa no está en las fórmulas de arriba. Los dos promedios empiezan en cero y en los primeros pasos son demasiado pequeños, así que se dividen por un número que lo corrige.

## Dónde ayuda

Preparemos a propósito una tarea en la que los pesos necesitan pasos distintos. Una red lee dígitos escritos a mano, pero cuanto más cerca del final de la imagen está un punto, más débil es, y el último es mil veces más débil que el primero.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
scale = torch.logspace(0, -3, 64)  # the last inputs are a thousand times weaker
x = torch.tensor(digits.data / 16, dtype=torch.float32) * scale
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for name, rates in (("SGD", (0.03, 0.3, 3)), ("Adam", (0.001, 0.01, 0.1))):
    for rate in rates:
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
        optimizer = getattr(torch.optim, name)(net.parameters(), lr=rate)
        for epoch in range(20):
            for part in torch.randperm(1000).split(50):
                optimizer.zero_grad()
                nn.functional.cross_entropy(net(x[part]), y[part]).backward()
                optimizer.step()
        right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
        print(f"{name:4} rate {rate:5}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>SGD  rate  0.03   right answers 22%
SGD  rate   0.3   right answers 50%
SGD  rate     3   right answers 38%
Adam rate 0.001   right answers 58%
Adam rate  0.01   right answers 87%
Adam rate   0.1   right answers 85%</code></pre>

*SGD* es el descenso de gradiente estocástico, es decir, el descenso simple con grupos de ejemplos al azar, y *rate* es la tasa. De las tres tasas probadas, su mejor resultado es un 50% de respuestas correctas (*right answers*), y Adam llega al 87%. Los pesos que trabajan con puntos débiles reciben gradientes pequeños, y el descenso simple casi no los mueve.

En un modelo de lenguaje pasa algo parecido sin buscarlo. Los pesos de una palabra rara reciben gradiente solo cuando la palabra aparece, mientras que los de una palabra frecuente lo reciben todo el tiempo.

## Cuánto cuesta

Adam guarda dos números más por cada peso. En un modelo con 8000 millones de pesos son otros 64 GB si cada número ocupa 4 bytes. Es una de las razones por las que entrenar requiere mucha más memoria que usar un modelo terminado.

La tasa todavía hay que elegirla. En PyTorch es 0,001 si no se indica otra, y para los modelos grandes suele ser menor y al principio crece poco a poco desde cero, lo que se llama [calentamiento](/glossary/warmup/).

Adam lo propusieron en 2014 Diederik Kingma y Jimmy Ba. Hoy los modelos grandes se entrenan sobre todo con su variante [AdamW](/glossary/adamw/). Entre los métodos más nuevos está [Muon](/glossary/muon/), que calcula la corrección de una tabla entera de pesos en conjunto.
