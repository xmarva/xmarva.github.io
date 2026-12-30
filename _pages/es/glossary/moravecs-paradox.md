---
layout: term
permalink: /es/glossary/moravecs-paradox/
term: moravecs-paradox
title: "Paradoja de Moravec"
aka: "Moravec’s paradox"
seo_title: "Paradoja de Moravec, por qué lo fácil cuesta a la IA"
seo_description: "La paradoja de Moravec dice que el ajedrez y los exámenes son más fáciles para una máquina que caminar, ver o doblar una toalla. Por qué ocurre, con código."
answer: "La paradoja de Moravec es la observación de que lo difícil para las personas suele ser fácil para una máquina, y al revés. Las computadoras ganan desde hace tiempo a los campeones de ajedrez y calculan en un instante, pero a un robot todavía le cuesta retirar los platos de una mesa, algo que un niño de cinco años hace sin pensar. La describió en 1988 Hans Moravec, especialista en robots, y la explicó por la evolución. La vista y el movimiento llevan cientos de millones de años mejorando, y no notamos cuánto trabajo hay detrás."
draw:
  label: "Con qué frecuencia una red pequeña reconoce una cifra escrita a mano. En su sitio 93 por ciento, movida un punto 55, movida dos puntos 16."
  rows:
    - { name: "en su sitio", width: 93, text: "93%", rest: true }
    - { name: "movida 1 punto", width: 55, text: "55%" }
    - { name: "movida 2 puntos", width: 16, text: "16%" }
  note: "Con qué frecuencia una red neuronal pequeña reconoce una cifra escrita a mano si se mueve uno o dos puntos hacia la derecha. La imagen tiene ocho puntos de ancho. A una persona el cambio casi no le estorbaría."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Qué saben hacer los robots y los modelos de video y qué sabe un bebé sobre los objetos que caen"
sources:
  - "Moravec, H. (1988). Mind children: the future of robot and human intelligence. Harvard University Press."
  - "Assran, M., Bardes, A., Fan, D., et al. (2025). [V-JEPA 2: self-supervised video models enable understanding, prediction and planning](https://arxiv.org/abs/2506.09985)."
near: [visual-search, marrs-levels, ventral-stream, physical-symbol-system]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-moravecs-paradox.png
og_image_alt: "Paradoja de Moravec, por qué lo fácil cuesta a la IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué notó Moravec

En los años ochenta los programas ya demostraban teoremas, resolvían problemas de pruebas de inteligencia y jugaban bastante bien a las damas y al ajedrez. En cambio, un carrito robot en el que trabajó el propio Moravec tardó en 1979 unas cinco horas en cruzar una habitación con sillas. Moravec escribió que es relativamente fácil lograr que una computadora juegue a las damas como un adulto, y difícil o imposible darle las habilidades de percepción y movimiento de un niño de un año.

## Una comprobación con dos tareas

La primera tarea parece «inteligente», jugar al tres en raya, que en otros países se llama gato, triqui o tatetí. Un programa puede recorrer todas las posiciones del juego y no perder nunca. La otra tarea es algo que cualquier escolar hace sin esfuerzo, reconocer una cifra escrita a mano, aunque esté un poco movida.

```python
from functools import lru_cache
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
@lru_cache(None)
def best(board, player):                                  # noughts and crosses, looked through to the end
    if any(board[a] == board[b] == board[c] != "." for a, b, c in lines):
        return -1                                         # the previous player has just won
    moves = [i for i in range(9) if board[i] == "."]
    if not moves:
        return 0
    other = "O" if player == "X" else "X"
    return max(-best(board[:i] + player + board[i + 1:], other) for i in moves)

print("noughts and crosses, perfect play:", {1: "win", 0: "draw", -1: "loss"}[best("." * 9, "X")])
print("positions looked through:", best.cache_info().currsize)

x, y = load_digits(return_X_y=True); x = x.reshape(-1, 8, 8) / 16
net = MLPClassifier((100,), max_iter=300, random_state=0).fit(x[:1200].reshape(1200, 64), y[:1200])
for shift in (0, 1, 2):                                   # move the picture of the digit to the right by some dots
    moved = np.roll(x[1200:], shift, axis=2)
    moved[:, :, :shift] = 0
    print(f"digit moved by {shift} dots  recognised {net.score(moved.reshape(-1, 64), y[1200:]):.0%}")
```

<pre class="gl-out" markdown="0"><code>noughts and crosses, perfect play: draw
positions looked through: 5478
digit moved by 0 dots  recognised 93%
digit moved by 1 dots  recognised 55%
digit moved by 2 dots  recognised 16%</code></pre>

El tres en raya (*noughts and crosses*) queda resuelto por completo, solo tiene 5478 posiciones (*positions looked through*), y si se juega sin errores siempre acaba en empate (*draw*). Con las cifras es distinto. Una red neuronal pequeña, un programa que aprende con ejemplos, vio 1200 cifras y reconoce (*recognised*) cifras nuevas en el 93% de los casos. Si movemos la imagen un punto (*digit moved by 1 dots*), queda el 55%, y con dos, el 16%, no muy lejos del 10% que se lograría contestando al azar.

Las redes grandes han aprendido a reconocer también las cifras movidas, pero hizo falta una estructura especial y muchísimos ejemplos.

## Por qué ocurre

**La evolución.** La vista y el movimiento llevan cientos de millones de años mejorando, porque de ellos dependía sobrevivir. El pensamiento abstracto, según la suposición de Moravec, tiene menos de cien mil. Nos parece difícil porque todavía no nos hemos acostumbrado a él.

**No vemos nuestro propio trabajo.** En los monos, cerca de la mitad de la corteza, la capa exterior del cerebro, se ocupa de la vista. Una persona dice «simplemente miro y veo», y no puede explicar cómo.

**El mundo no está escrito en reglas.** En el ajedrez hay 64 casillas y movimientos exactos. Una toalla puede quedar de infinitas maneras.

## Si sigue siendo cierto

En parte. Las redes han aprendido a reconocer imágenes y habla, tareas que en 1988 salían mal. Pero las manos siguen atrasadas. En 2025 un modelo llamado V-JEPA 2 planificaba los movimientos de un brazo robótico y logró tomar una taza en el 65% de los intentos y una caja en el 25%, pensando 16 segundos antes de cada movimiento. Mientras tanto, los modelos de lenguaje resuelven problemas de olimpiadas de matemáticas.

Una de las razones son los datos. En internet hay billones de palabras y casi ningún dato de lo que sienten los dedos al atarse los zapatos.

## Qué se deduce de esto

- Que una tarea sea difícil para una persona dice poco sobre lo difícil que será para una máquina. Hay que comprobarlo con la propia tarea.
- El éxito en un examen no promete que un modelo pueda con cosas prácticas sencillas.
- El trabajo manual en un lugar que cambia, como el de enfermería, plomería o cocina, resultó más difícil de automatizar que muchos trabajos con papeles.
