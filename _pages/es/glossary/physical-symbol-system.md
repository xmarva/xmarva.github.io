---
layout: term
permalink: /es/glossary/physical-symbol-system/
term: physical-symbol-system
title: Sistema físico de símbolos
aka: Una hipótesis de Allen Newell y Herbert Simon, 1976
seo_title: Sistema físico de símbolos, la hipótesis de Newell y Simon
seo_description: "Qué afirma la hipótesis del sistema físico de símbolos de Newell y Simon, de qué se compone y qué le objetan. Con el acertijo del lobo y la cabra."
answer: Un sistema físico de símbolos guarda signos, los combina en expresiones y convierte unas expresiones en otras según reglas. Newell y Simon propusieron que todo lo inteligente funciona así y que a la inteligencia no le hace falta nada más.
play:
  man: hombre
  wolf: lobo
  goat: cabra
  cabbage: repollo
  start: Todos están en una orilla. En la barca caben el hombre y un pasajero.
  eats_goat: Así no, el lobo se comería a la cabra.
  eats_cabbage: Así no, la cabra se comería el repollo.
  signs_wrong: "Así no, {a} y {b} se quedan sin {c}."
  count: "Viajes: {n}"
  done: "Todos han cruzado. Viajes: {n}, y con menos de siete no se puede."
  step: Que juegue la máquina
  restart: Empezar de nuevo
  names: Mostrar los nombres
  shapes: Dejar solo los signos
  note: Presione un pasajero y el hombre lo llevará a la otra orilla. Luego deje solo los signos. Los nombres desaparecen, y las reglas y la solución siguen siendo las mismas. La máquina no necesita los nombres para resolver el acertijo.
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Toda la historia, de McCulloch y Pitts a los modelos de lenguaje"
sources:
  - "Newell, A., & Simon, H. A. (1976). [Computer science as empirical inquiry: symbols and search](https://doi.org/10.1145/360018.360022). *Communications of the ACM*, 19(3), 113–126."
  - "Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457."
  - "Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). *Physica D*, 42(1–3), 335–346."
near: [global-workspace, free-energy-principle, somatic-marker]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-physical-symbol-system.png
og_image_alt: Sistema físico de símbolos, la hipótesis de Newell y Simon
last_modified_at: 2026-12-29
---

{% include glossary/physical-symbol-system.liquid %}

## Qué afirma la hipótesis

> Un sistema físico de símbolos tiene los medios necesarios y suficientes para la acción inteligente general.
>
> <cite>Allen Newell y Herbert Simon, 1976</cite>

- **Necesarios.** Todo lo que actúa con inteligencia es un sistema así, personas incluidas.
- **Suficientes.** Un sistema así, si es bastante grande y está bien organizado, será inteligente.

La propusieron como un físico propone una ley, para ponerla a prueba con la experiencia.

## De qué se compone

| | Qué es | En el acertijo del río |
|---|---|---|
| Símbolo | un patrón que se puede escribir y volver a reconocer | hombre, lobo, cabra, repollo |
| Expresión | una combinación de símbolos | quién está en cada orilla, 16 repartos |
| Proceso | una regla que saca una expresión de otra | un viaje, con pasajero o sin él |
| Búsqueda | recorrer expresiones de camino a la meta | 10 repartos seguros, 7 viajes |

Se llama físico porque sus símbolos están hechos de algo, de tinta, de cargas en una memoria o, si la hipótesis es cierta, de estados del cerebro.

## La búsqueda en Python

El programa ve cuatro signos y no sabe nada de lobos.

```python
from collections import deque

SIDES = "◆▲●■"  # the man, the wolf, the goat, the cabbage


def allowed(far):
    for bank in (far, set(SIDES) - far):
        if "◆" not in bank and "●" in bank and len(bank) > 1:
            return False
    return True


def crossings(far):
    here = far if "◆" in far else set(SIDES) - far
    for passenger in here:
        yield frozenset(far ^ {"◆", passenger})


start, goal = frozenset(), frozenset(SIDES)
steps = {start: 0}
queue = deque([start])
while queue:
    state = queue.popleft()
    for new in filter(allowed, crossings(state)):
        if new not in steps:
            steps[new] = steps[state] + 1
            queue.append(new)

print(len(steps), "arrangements,", steps[goal], "crossings")
```

<pre class="gl-out" markdown="0"><code>10 arrangements, 7 crossings</code></pre>

## Qué le objetan

- **No entiende nada.** En 1980 John Searle se imaginó en [una habitación con caracteres chinos](/glossary/chinese-room/) y un libro de reglas. Sus respuestas son impecables, y él no entiende ni una palabra de chino.
- **Sus símbolos no tienen de dónde sacar el significado.** Stevan Harnad lo comparó con aprender chino con un diccionario chino-chino, donde cada palabra se explica con otras palabras.
- **Las redes neuronales se las arreglan sin reglas.** Un modelo de lenguaje lee símbolos y escribe símbolos, pero por dentro trabaja con vectores, es decir, con listas de números, y nadie le puso reglas. Eso no refuta la hipótesis. Ahora se discute si la red ha aprendido símbolos propios.
