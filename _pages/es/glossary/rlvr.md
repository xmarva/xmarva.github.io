---
layout: term
permalink: /es/glossary/rlvr/
term: rlvr
title: "RLVR"
aka: "Reinforcement learning with verifiable rewards, recompensas verificables"
seo_title: "RLVR, entrenar un modelo con respuestas verificables"
seo_description: "En RLVR un modelo de lenguaje resuelve problemas y un programa comprueba las respuestas y da la recompensa. Cómo funciona, una prueba en Python y fallos."
answer: "RLVR es una forma de entrenar un modelo de lenguaje en la que la recompensa la da un programa. El modelo resuelve un problema, por ejemplo de matemáticas o de programación, y el programa comprueba si la respuesta es correcta. Los intentos correctos se vuelven más probables, y los incorrectos, menos. Nadie tiene que poner notas, así que puede haber millones de intentos. Así se entrenaron muchos modelos que razonan antes de contestar."
draw:
  label: "Con qué frecuencia el modelo eligió la forma correcta de sumar fracciones tras 0, 160, 400 y 1600 intentos. 25, 67, 92 y 99%."
  rows:
    - { name: "0 intentos", width: 25, text: "25%", rest: true }
    - { name: "160 intentos", width: 67, text: "67%" }
    - { name: "400 intentos", width: 92, text: "92%" }
    - { name: "1600 intentos", width: 99, text: "99%" }
  note: "Con qué frecuencia un modelo diminuto eligió, entre cuatro, la forma correcta de sumar fracciones. Nadie le dijo cuál era. Tras cada intento solo se enteraba de si la respuesta era correcta."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Qué se le enseña a un modelo de chat antes de las recompensas"
sources:
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "DeepSeek-AI. (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [grpo, reasoning-model, reward-hacking, reward-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-rlvr.png
og_image_alt: "RLVR, entrenar un modelo con respuestas verificables"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo es una comprobación

La palabra *verifiable* del nombre significa «verificable», es decir, la respuesta se puede comprobar con una regla. Estos son algunos ejemplos.

| Tarea | Cómo la comprueba el programa |
|---|---|
| Un problema de matemáticas | compara el número con la respuesta conocida |
| Escribir una función en Python | la ejecuta con pruebas |
| Escribir una consulta a una base de datos | compara la tabla obtenida con la correcta |
| Contestar en un máximo de 50 palabras | cuenta las palabras |

Para un poema o una carta de pésame no hay una regla así. Ahí comparan las respuestas las personas, o un [modelo de recompensa](/glossary/reward-model/) que imita su elección.

## Fracciones de las que solo se sabe si están bien

Veamos cómo se puede aprender un método correcto solo a partir de una comprobación. Nuestro modelo es muy pequeño, son cuatro números que dicen con qué frecuencia elige cada una de cuatro formas de sumar fracciones. Tres de ellas son falsas. Por ejemplo, algunos alumnos suman numeradores con numeradores y denominadores con denominadores, y 1/2 + 1/3 se convierte en 2/5.

El programa da un problema al azar, y el modelo hace ocho intentos. El intento con la respuesta correcta recibe una recompensa de 1, y los demás, 0. Después las formas que recibieron más que la media se vuelven más probables.

```python
import random
from fractions import Fraction
import torch

ways = {  # four ways to add a/b and c/d, and only one of them is right
    "add tops, add bottoms": lambda a, b, c, d: Fraction(a + c, b + d),
    "add tops, multiply bottoms": lambda a, b, c, d: Fraction(a + c, b * d),
    "bring to one bottom": lambda a, b, c, d: Fraction(a * d + c * b, b * d),
    "multiply both": lambda a, b, c, d: Fraction(a * c, b * d),
}
names = list(ways)

def check(answer, a, b, c, d):  # the reward comes from a check, no person is needed
    return 1.0 if answer == Fraction(a, b) + Fraction(c, d) else 0.0

random.seed(0)
torch.manual_seed(0)
scores = torch.zeros(4, requires_grad=True)
optimizer = torch.optim.Adam([scores], lr=0.05)
seen = []
for step in range(201):
    chances = scores.softmax(0)
    if step in (0, 20, 50, 200):
        seen.append(chances.tolist())
    problem = [random.randint(1, 9) for _ in range(4)]
    tries = torch.multinomial(chances, 8, replacement=True)  # eight attempts at one problem
    reward = torch.tensor([check(ways[names[i]](*problem), *problem) for i in tries])
    loss = -(chances[tries].log() * (reward - reward.mean())).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

print(f"{'attempts made':27}   0  160  400 1600")
for name, row in zip(names, zip(*seen)):
    print(f"{name:26}", " ".join(f"{share:4.0%}" for share in row))
```

<pre class="gl-out" markdown="0"><code>attempts made                 0  160  400 1600
add tops, add bottoms       25%  11%   3%   0%
add tops, multiply bottoms  25%  11%   3%   0%
bring to one bottom         25%  67%  92%  99%
multiply both               25%  11%   2%   0%</code></pre>

En la línea de arriba está el número de intentos hechos (*attempts made*), y debajo, la proporción de cada forma. *Tops* son los numeradores, *bottoms*, los denominadores, y *bring to one bottom* significa «llevar a un denominador común», que es la forma correcta.

Al principio el modelo elige cada forma en el 25% de los casos. Tras 1600 intentos lleva las fracciones a un denominador común en el 99% de los casos. Nunca se le explicó la regla de la suma, solo se le decía si el resultado era correcto.

## En los modelos de lenguaje

Un modelo de lenguaje no tiene una lista de cuatro formas. Escribe una solución [paso a paso](/glossary/chain-of-thought/), y cada una es algo distinta. Las que acabaron en la respuesta correcta se vuelven más probables, y con ellas los hábitos que ayudaron, como comprobar un resultado o probar otro camino.

El nombre RLVR se lo dieron en 2024 los autores del modelo abierto Tulu 3, del Instituto Allen para la IA. Recompensaban al modelo por las respuestas correctas en matemáticas y por seguir instrucciones que un programa puede comprobar.

En 2025 DeepSeek mostró cuánto puede dar esto. Su modelo R1-Zero resolvía el 15,6% de los problemas de AIME, un concurso de matemáticas para estudiantes, al principio de ese entrenamiento, y el 77,9% al final. Los pesos se cambiaban con [GRPO](/glossary/grpo/), un método que compara varios intentos de un mismo problema.

## Dónde falla la comprobación

El programa mira solo el resultado. En nuestro ejemplo, si los dos denominadores son 1, la forma falsa *add tops, multiply bottoms* («sumar numeradores, multiplicar denominadores») también da la respuesta correcta y recibe la recompensa. Ocurre pocas veces, así que no hizo daño. Pero un modelo de lenguaje también puede llegar al número correcto con un razonamiento falso, y nadie lo notará.

Las pruebas débiles son peores. Si una función se comprueba con tres ejemplos, el modelo puede escribir una función que conozca solo esos tres. Eso es hacer [trampa a la recompensa](/glossary/reward-hacking/), y por eso una buena comprobación exige mucho trabajo.
