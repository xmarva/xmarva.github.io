---
layout: term
permalink: /es/glossary/ia3/
term: ia3
title: "(IA)³"
aka: "IA3, Infused Adapter by Inhibiting and Amplifying Inner Activations"
seo_title: "IA3, ajuste fino con unos miles de multiplicadores"
seo_description: "(IA)³ enseña una tarea nueva a un modelo terminado multiplicando algunos de sus números internos. Cómo funciona, qué poco entrena y qué tal frente a LoRA."
answer: "(IA)³, o IA3, es una forma muy económica de enseñar una tarea nueva a un modelo ya terminado. El modelo en sí no se cambia. Algunos de los números que calcula de camino a la respuesta se multiplican por factores, y solo se entrenan esos factores. Un factor mayor que 1 refuerza su número, uno menor lo debilita, y el cero lo apaga. En BERT, un modelo que lee textos, hay 55 mil factores para 110 millones de números propios."
draw:
  label: "Cuántos números se entrenan con tres formas de enseñar a BERT una tarea nueva. Todos los pesos 110 millones, LoRA 294 912, IA3 55 296."
  rows:
    - { name: "todos los pesos", width: 100, text: "110 millones", rest: true }
    - { name: "LoRA", width: 2, text: "294 912" }
    - { name: "IA3", width: 1, text: "55 296" }
  note: "Cuántos números hay que entrenar para enseñar una tarea nueva a BERT, un modelo que lee textos. En el primer caso son todos los números del modelo, y en los otros dos, solo pequeños añadidos."
lessons:
  - url: /blog/2025/adapters/
    why: "Cómo añadir los factores a BERT en Python, con una comparación de diez métodos"
sources:
  - "Liu, H., Tam, D., Muqeeth, M., et al. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). NeurIPS."
near: [lora, adapter, prompt-tuning, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-ia3.png
og_image_alt: "IA3, ajuste fino con unos miles de multiplicadores"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cuatro números y cuatro factores

Una red neuronal se compone de capas, es decir, etapas de procesamiento. Cada una recibe una lista de números, la multiplica por una tabla de pesos, los números que ha aprendido, y pasa una lista nueva a la siguiente. En (IA)³ esa lista nueva se multiplica por factores, uno para cada número.

```python
import torch
from torch import nn

torch.manual_seed(0)
key = nn.Linear(4, 4, bias=False)        # a part of a finished model
key.weight.requires_grad = False         # it isn't trained
scale = nn.Parameter(torch.ones(4))      # one number for each output

x = torch.randn(1, 4)
print("before ", [round(v, 2) for v in key(x)[0].tolist()])
with torch.no_grad():
    scale.copy_(torch.tensor([1.0, 0.0, 2.0, 1.0]))  # as if training had found it
print("after  ", [round(v, 2) for v in (key(x) * scale)[0].tolist()])

layers, width = 12, 768                  # the sizes of bert-base
trained = layers * (width + width + 4 * width)  # keys, values, feed-forward network
print(f"numbers to train {trained:,}, that is {trained / 110e6:.2%} of the model")
```

<pre class="gl-out" markdown="0"><code>before  [0.07, 0.16, 0.05, 0.6]
after   [0.07, 0.0, 0.1, 0.6]
numbers to train 55,296, that is 0.05% of the model</code></pre>

Los factores son aquí 1, 0, 2 y 1. Entre antes (*before*) y después (*after*) el primer número no ha cambiado, el segundo se ha vuelto cero, el tercero se ha duplicado y el cuarto es el mismo. Estos factores los pusimos a mano. En un entrenamiento de verdad empiezan en uno, que no cambia nada, y el entrenamiento los mueve hacia arriba o hacia abajo.

De ahí viene el nombre largo, *Infused Adapter by Inhibiting and Amplifying Inner Activations*. *Activations*, «activaciones», son los números dentro de una red, *inhibiting* significa «debilitar», y *amplifying*, «reforzar». Las iniciales I y A aparecen en el nombre tres veces, y de ahí el ³.

## Dónde van los factores

En un [transformer](/glossary/transformer/), el tipo de red de los modelos de lenguaje actuales, se ponen en tres lugares de cada capa. Dos están en la [atención](/glossary/query-key-value/), la parte donde las palabras intercambian información. Allí los factores multiplican las claves, con las que se encuentran las palabras, y los valores, que son lo que se transmite. El tercer lugar está en medio de la [red feed-forward](/glossary/feed-forward/), la parte que procesa cada palabra por separado.

En BERT esto da 768 + 768 + 3072 = 4608 factores en cada capa. Hay 12 capas, así que son 55 296 en total. Es el número de la última línea del programa (*numbers to train*, «números que entrenar»), el 0,05% del modelo.

## Qué tal funciona

En [nuestra comparación](/blog/2025/adapters/#the-same-task-ten-ways) BERT aprendió de diez formas a distinguir las reseñas de cine buenas de las malas.

| Forma | Números entrenados | Respuestas correctas |
|---|---|---|
| Todos los pesos | 110 millones | 91,4% |
| [LoRA](/glossary/lora/) | 294 912 | 90,9% |
| (IA)³ | 55 296 | 89,6% |
| Solo la última capa, que da la respuesta | ninguno dentro del modelo | 85,9% |

(IA)³ queda 1,8 puntos porcentuales por detrás del entrenamiento de todos los pesos, aunque entrena dos mil veces menos números. Entre los dos está LoRA, que entrena dos tablas estrechas de números junto a algunas de las grandes.

## Cuándo es útil

Haokun Liu, Colin Raffel y sus colegas propusieron el método en 2022 para los casos en que hay muy pocos ejemplos, unas decenas. Hasta entonces esos ejemplos se solían poner directamente en la petición a un modelo grande. Los autores mostraron que entrenar con (IA)³ daba más respuestas correctas y exigía mucho menos cálculo por cada pregunta nueva.

Después del entrenamiento los factores se pueden incorporar a los pesos del modelo. Entonces tiene tantos números como antes y funciona a la misma velocidad.

Si hay muchos ejemplos o la tarea es difícil, se suele elegir LoRA. Tiene más números y puede cambiar más el modelo.
