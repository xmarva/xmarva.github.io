---
layout: term
permalink: /es/glossary/backpropagation/
term: backpropagation
title: "Retropropagación"
aka: "Backpropagation, propagación hacia atrás"
seo_title: "Retropropagación, explicada con una red de dos pesos"
seo_description: "La retropropagación halla cuánta culpa tiene cada peso de una red neuronal en un error. Una red diminuta calculada a mano y comprobada con PyTorch."
answer: "La retropropagación es la forma en que una red neuronal, un programa que aprende con ejemplos, averigua cómo corregirse. La red da una respuesta, se compara con la correcta y después el cálculo va desde el final hasta el principio. Por el camino halla para cada peso, es decir, para cada número que la red ha aprendido, cómo cambiaría el error si ese peso creciera un poco. Puede haber miles de millones de pesos, y esto se halla para todos en un solo recorrido."
draw:
  label: "Tiempo para hallar las correcciones de un millón de pesos. 26 minutos probando los pesos uno por uno, 4,9 milisegundos con la retropropagación."
  rows:
    - { name: "uno por uno", width: 100, text: "26 min", rest: true }
    - { name: "retropropagación", width: 1, text: "0,005 s" }
  note: "Cuánto se tarda en hallar las correcciones de todos los pesos de una red que tiene un millón. En el primer caso cada peso se cambia un poco por turno y se calcula el error otra vez. El tiempo del primer caso está calculado a partir de lo que dura un solo intento."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Un paso del entrenamiento de un traductor, del error a los pesos nuevos"
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Por qué la normalización ayuda a los gradientes a llegar a las primeras capas"
sources:
  - "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). Nature, 323, 533–536."
  - "Linnainmaa, S. (1976). [Taylor expansion of the accumulated rounding error](https://doi.org/10.1007/BF01931367). BIT, 16(2), 146–160."
near: [gradient-descent, gradient-clipping, residual-connection, adam]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-backpropagation.png
og_image_alt: "Retropropagación, explicada con una red de dos pesos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos pesos a mano

Tomemos la red más pequeña en la que se ve la idea. Multiplica la entrada por el peso $$a$$, sustituye los números negativos por cero (es la función [ReLU](/glossary/relu/)) y multiplica el resultado por el peso $$b$$. La entrada es 2, la respuesta correcta es 10, y al principio $$a = 1{,}5$$ y $$b = 2$$.

Primero vamos hacia delante.

$$2 \xrightarrow{\times 1{,}5} 3 \xrightarrow{\text{ReLU}} 3 \xrightarrow{\times 2} 6$$

La red respondió 6, y debía responder 10. El error es el cuadrado de la diferencia, 16.

Ahora vamos hacia atrás y en cada paso preguntamos cómo depende el error de cierto número. El resultado dice cuántas veces mayor es el cambio del error que el cambio de ese número. Por ejemplo, −8 significa que si la respuesta de la red crece en 0,01, el error baja unos 0,08.

| Paso | ¿Cómo depende el error de…? | Resultado |
|---|---|---|
| 1 | la respuesta de la red, 6. El error es el cuadrado de la diferencia, y la derivada de un cuadrado es el doble del número elevado. | 2 · (6 − 10) = −8 |
| 2 | el peso $$b$$. La respuesta de la red es $$b$$ por 3. | −8 · 3 = −24 |
| 3 | el número 3 de dentro. La respuesta de la red es ese número por $$b$$, es decir, por 2. | −8 · 2 = −16 |
| 4 | el peso $$a$$. El número de dentro es $$a$$ por 2, y ReLU no cambia los números positivos. | −16 · 2 = −32 |

Cada paso, salvo el primero, toma el resultado de uno anterior y lo multiplica por un número más. Es la regla de la cadena de los cursos de cálculo.

Los dos resultados son negativos, así que si los pesos crecen, el error baja. Hay que aumentar los dos, y $$a$$ influye más. Estos números juntos se llaman gradiente.

```python
import torch

# a network of two weights: multiply, cut the negatives off, multiply again
x, right = 2.0, 10.0
a, b = torch.tensor(1.5, requires_grad=True), torch.tensor(2.0, requires_grad=True)

inner = torch.relu(a * x)     # forward: 3
answer = b * inner            # forward: 6
error = (answer - right) ** 2  # forward: 16

# backward, by hand, from the end to the beginning
d_answer = 2 * (answer - right)     # how the error depends on the answer
d_b = d_answer * inner              # the share of the weight b
d_inner = d_answer * b              # what is passed further back
d_a = d_inner * (inner > 0) * x     # the share of the weight a
print("by hand", d_a.item(), d_b.item())

error.backward()                    # the same, done by PyTorch
print("PyTorch", a.grad.item(), b.grad.item())
```

<pre class="gl-out" markdown="0"><code>by hand -32.0 -24.0
PyTorch -32.0 -24.0</code></pre>

El primer número de cada línea es para $$a$$ y el segundo para $$b$$. La línea *by hand* está calculada a mano, y PyTorch, una biblioteca de Python para redes neuronales, calcula lo mismo con una sola orden, `backward()`.

## Para qué ir hacia atrás

Se podría prescindir de ello. Se cambia un poco un peso, se calcula de nuevo el error, se mira qué ha pasado y se sigue con el siguiente. Para un millón de pesos es un millón de recorridos por la red.

```python
import time
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 1000), nn.ReLU(), nn.Linear(1000, 1000), nn.ReLU(),
                    nn.Linear(1000, 10))
x, y = torch.randn(100, 64), torch.randint(0, 10, (100,))
weights = sum(w.numel() for w in net.parameters())

def seconds(work, times=50):
    start = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - start) / times

def forward():
    with torch.no_grad():
        return nn.functional.cross_entropy(net(x), y)

def both():
    nn.functional.cross_entropy(net(x), y).backward()

forward(), both()
one, pair = seconds(forward), seconds(both)
print(f"{weights:,} weights")
print(f"nudging the weights one by one: {weights * one / 60:.0f} minutes")
print(f"backpropagation: {pair * 1000:.1f} milliseconds, {pair / one:.1f} forward passes")
```

<pre class="gl-out" markdown="0"><code>1,076,010 weights
nudging the weights one by one: 26 minutes
backpropagation: 4.9 milliseconds, 3.3 forward passes</code></pre>

La red tiene 1 076 010 pesos (*weights*). Cambiarlos un poco uno por uno (*nudging one by one*) llevaría 26 minutos. Con la retropropagación, la ida y la vuelta juntas tardan 4,9 milisegundos, más o menos lo que duran tres recorridos hacia delante (*forward passes*). El primer tiempo está calculado. El programa mide un recorrido y lo multiplica por el número de pesos.

Se ahorra tanto gracias al orden. El número −8 del primer paso lo necesitan todos los pesos, pero se calcula una sola vez. Lo mismo ocurre con cada número que se halla después, porque sirve para todos los pesos que están más cerca del comienzo.

## Cuánto cuesta

En el camino de vuelta la red necesita los números que obtuvo a la ida, como el 3 de nuestro ejemplo. Por eso hay que guardarlos en la memoria hasta el final del paso, y entrenar ocupa mucha más memoria que usar una red terminada.

Lo que se pasa hacia atrás se multiplica en cada capa, es decir, en cada etapa de procesamiento. Si los números disminuyen cada vez, las primeras capas casi no aprenden. Con esto ayudan las [conexiones residuales](/glossary/residual-connection/), que suman la entrada de una capa a su resultado, y la [normalización](/glossary/layernorm/), que lleva los números a una escala común.

Si los números crecen en cada capa, las correcciones se vuelven enormes. Entonces ayuda el [recorte del gradiente](/glossary/gradient-clipping/), un límite al tamaño de la corrección.

## Lo que la retropropagación no hace

Solo halla en qué dirección hay que cambiar cada peso y con cuánta fuerza depende de él el error. El paso lo da otra parte del programa, el optimizador, por ejemplo [Adam](/glossary/adam/). A menudo se confunden.

Los matemáticos conocían el método antes de que las redes neuronales se hicieran populares. En los años setenta Seppo Linnainmaa lo describió para los cálculos por computadora. Se hizo famoso en 1986, cuando David Rumelhart, Geoffrey Hinton y Ronald Williams mostraron en la revista Nature que las redes entrenadas así encuentran por sí solas lo que importa en los datos.
