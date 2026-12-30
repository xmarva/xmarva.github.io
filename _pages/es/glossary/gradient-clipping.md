---
layout: term
permalink: /es/glossary/gradient-clipping/
term: gradient-clipping
title: "Recorte del gradiente"
aka: "Gradient clipping"
seo_title: "Recorte del gradiente, un límite para cada paso"
seo_description: "El recorte del gradiente acorta una corrección demasiado grande para que un mal grupo de datos no arruine una red neuronal. Fórmula, experimento y Python."
answer: "El recorte del gradiente es un límite al tamaño de la corrección que una red neuronal, un programa que aprende con ejemplos, recibe en un paso del entrenamiento. Si la corrección supera ese límite, se acorta, pero su dirección no cambia. Se hace porque de vez en cuando la red se encuentra con un grupo de ejemplos raro o dañado, recibe una corrección enorme y puede perder en un solo paso lo que aprendió en muchos."
draw:
  label: "Respuestas correctas tras un grupo de ejemplos dañado. 92% antes, 12% después sin límite, 89% después con límite."
  rows:
    - { name: "antes", width: 92, text: "92%", rest: true }
    - { name: "después, sin límite", width: 12, text: "12%" }
    - { name: "después, con límite", width: 89, text: "89%" }
  note: "Un grupo de ejemplos se dañó a propósito. Se muestra la proporción de respuestas correctas de la red antes de ese grupo y justo después, sin límite y con él."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El recorte del gradiente en el entrenamiento de un traductor"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "El mismo límite en el entrenamiento de un traductor más moderno"
sources:
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [backpropagation, learning-rate, warmup, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gradient-clipping.png
og_image_alt: "Recorte del gradiente, un límite para cada paso"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)$$

Aquí $$g$$ es el gradiente, una lista con un número para cada peso de la red. Los pesos son los números que la red aprende, y el gradiente muestra cómo corregirlos. $$\lVert g \rVert$$ es el tamaño del gradiente. Se calcula como la longitud de un segmento en el teorema de Pitágoras, con la raíz cuadrada de la suma de los cuadrados de todos los números. $$c$$ es el límite. La flecha indica que el gradiente se sustituye por lo que hay a la derecha.

Si el tamaño es menor que el límite, no cambia nada. Si es mayor, todos los números se dividen por la misma cantidad para que el tamaño sea igual a $$c$$. Las proporciones entre ellos no cambian, y eso es lo que significa conservar la dirección.

```python
import torch

def clip(gradients, limit):
    length = torch.sqrt(sum((g ** 2).sum() for g in gradients))
    part = min(1, limit / length)
    return [g * part for g in gradients], length

gradients = [torch.tensor([3.0, 0.0]), torch.tensor([[0.0, -4.0]])]
clipped, length = clip(gradients, limit=1)
print("length before", length.item())
print("after", [[round(v, 2) for v in g.flatten().tolist()] for g in clipped])
print("length after ", round(clip(clipped, 1)[1].item(), 2))
print("short one    ", clip([torch.tensor([0.3, 0.4])], limit=1)[0])
```

<pre class="gl-out" markdown="0"><code>length before 5.0
after [[0.6, 0.0], [0.0, -0.8]]
length after  1.0
short one     [tensor([0.3000, 0.4000])]</code></pre>

Aquí el gradiente tiene dos partes, como en una red con dos tablas de pesos. El tamaño de las dos juntas (*length before*, «longitud antes») es √(3² + 4²) = 5. Con un límite de 1, cada número se hace cinco veces menor (*after*, «después»), y el tamaño nuevo (*length after*) es 1. El último gradiente (*short one*, «corto») mide 0,5 y se queda como estaba. `tensor` es el nombre que da PyTorch, la biblioteca que usamos, a sus listas y tablas de números.

## Un grupo dañado

Una red pequeña aprende a leer dígitos escritos a mano. Los ve en grupos de 50 imágenes. En el paso 300 le damos un grupo en el que todos los números son mil veces mayores de lo debido. En la vida real esto puede deberse a un archivo dañado o a un error en el programa que prepara los datos.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)

for limit in (None, 1.0):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    print("limit", limit, end="  ")
    for step in range(1, 401):
        part = torch.randint(0, 1000, (50,))
        inputs = x[part] * (1000 if step == 300 else 1)  # one spoiled batch
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(inputs), y[part]).backward()
        if limit:
            nn.utils.clip_grad_norm_(net.parameters(), limit)
        optimizer.step()
        if step in (299, 300, 400):
            right = (net(x[1000:]).argmax(dim=-1) == y[1000:]).float().mean()
            print(f"step {step}: {right:.0%}", end="  ")
    print()
```

<pre class="gl-out" markdown="0"><code>limit None  step 299: 92%  step 300: 12%  step 400: 86%  
limit 1.0  step 299: 92%  step 300: 89%  step 400: 93%  </code></pre>

El programa muestra la proporción de respuestas correctas con dígitos nuevos. Sin límite (*limit None*), la red cae del 92% al 12% en un solo paso, y cien pasos después sigue en el 86%. Con el límite pierde tres puntos porcentuales, y cien pasos después está en el 93%.

## De dónde salen las correcciones enormes

Los datos dañados son una causa. Otra es la propia red. El gradiente se calcula desde el final de la red hasta su comienzo, y por el camino se multiplica por los pesos de cada capa, es decir, de cada etapa de procesamiento. Si esos productos crecen de capa en capa, las correcciones de las primeras capas pueden ser gigantescas. A esto se lo llama explosión del gradiente (*exploding gradients*).

Era un obstáculo serio para las redes recurrentes, que leen un texto palabra por palabra y en cada una pasan por los mismos pesos, así que el gradiente se multiplica muchas veces por los mismos números. Para ellas propusieron el recorte Razvan Pascanu, Tomas Mikolov y Yoshua Bengio en un trabajo de 2012.

Los grandes modelos de lenguaje también se entrenan con él. En GPT-3, un modelo de 2020, el límite era 1,0, igual que en nuestro ejemplo, y es un valor habitual.

## Cómo usarlo

En PyTorch es una sola línea entre el cálculo del gradiente y el cambio de los pesos, `clip_grad_norm_(net.parameters(), 1.0)`. La función devuelve el tamaño antes del recorte, y conviene anotarlo durante el entrenamiento. Si hay que recortar casi en cada paso, todos los pasos salen del mismo tamaño, por grande que fuera el gradiente. Esto significa que el límite es demasiado bajo o que la [tasa de aprendizaje](/glossary/learning-rate/), el número por el que se multiplica el gradiente, es demasiado alta. Conviene subir el primero o reducir la segunda.

Hay una variante más sencilla en la que cada número se recorta por separado, por ejemplo al intervalo de −1 a 1. Pero también cambia la dirección de la corrección, porque los números grandes se reducen y los pequeños no. Por eso en las redes neuronales se suele limitar el tamaño del gradiente entero.
