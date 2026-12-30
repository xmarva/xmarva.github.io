---
layout: term
permalink: /es/glossary/active-inference/
term: active-inference
title: "Inferencia activa"
aka: "Active inference, energía libre esperada"
seo_title: "Inferencia activa, actuar para que se cumpla lo esperado"
seo_description: "La inferencia activa dice que actuamos para que se cumpla lo que esperamos. Un ejemplo con una lagartija, la curiosidad y en qué difiere de las recompensas."
answer: "La inferencia activa es la idea de Karl Friston sobre por qué actuamos. Cuando el mundo no coincide con lo esperado, se pueden hacer dos cosas, corregir la expectativa o cambiar el mundo para que se cumpla. Lo segundo es la inferencia activa. Una lagartija «espera» sentir calor y por eso se arrastra hasta el sol. En esta teoría no hay una recompensa aparte. Un objetivo se describe como un pronóstico que el ser vivo intenta cumplir con sus propias acciones."
draw:
  label: "Qué temperatura sienten al final dos lagartijas. La que solo mira se queda en 23 grados, la que puede moverse llega a 38."
  rows:
    - { name: "solo mira", width: 61, text: "23°", rest: true }
    - { name: "se mueve", width: 100, text: "38°" }
  note: "Las dos lagartijas del programa esperan 38 grados y están a la sombra, donde hay 23. Una solo puede cambiar lo que espera. La otra se arrastra hacia el sol hasta que se cumple lo esperado."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Cómo elige un ser vivo entre buscar comida y buscar información"
sources:
  - "Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). [Active inference: a process theory](https://doi.org/10.1162/NECO_a_00912). Neural Computation, 29(1), 1–49."
  - "Smith, R., Friston, K. J., & Whyte, C. J. (2022). [A step-by-step tutorial on active inference and its application to empirical data](https://doi.org/10.1016/j.jmp.2021.102632). Journal of Mathematical Psychology, 107, 102632."
near: [free-energy-principle, predictive-coding, markov-blanket, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-active-inference.png
og_image_alt: "Inferencia activa, actuar para que se cumpla lo esperado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos lagartijas

Supongamos que una lagartija espera sentir 38 grados, y a la sombra hay 23. El error es de 15 grados. El programa de abajo compara dos maneras de quitarlo.

```python
import numpy as np

warmth = lambda place: 20 + 3 * place                        # places in a row, from the shade (0) to the sun (9)
expected = 38.0                                              # the lizard expects to feel this warmth

def live(can_move, place=1, belief=38.0, steps=8):
    path = []
    for _ in range(steps):
        felt = warmth(place)
        error = belief - felt
        path.append(f"{felt}")
        if can_move and abs(error) > 1.5:
            place += int(np.sign(error))                     # change the world so that it matches the expectation
        elif not can_move:
            belief -= 0.5 * error                            # change the expectation so that it matches the world
    return path, belief

for name, can_move in (("only looks", False), ("can move", True)):
    path, belief = live(can_move)
    print(f"{name:10}  feels {' '.join(path)}\n            expects in the end {belief:.0f}")
```

<pre class="gl-out" markdown="0"><code>only looks  feels 23 23 23 23 23 23 23 23
            expects in the end 23
can move    feels 23 26 29 32 35 38 38 38
            expects in the end 38</code></pre>

En las líneas *feels* está lo que siente la lagartija en cada paso, y *expects in the end* es lo que espera al final. La primera solo mira (*only looks*). El mundo quedó como estaba, y la expectativa bajó de 38 a 23. El error desapareció, pero la lagartija tiene frío. La segunda puede moverse (*can move*) y hace lo contrario. Mantiene su expectativa y pasa de un lugar a otro, cada uno 3 grados más cálido, hasta llegar a uno más cercano al sol, con 38 grados. Aquí el error también desapareció, solo que esta vez cambió el mundo.

Inferencia significa aquí una suposición sobre el mundo hecha a partir de lo que se siente, y se vuelve activa cuando a la suposición se le suman acciones. En la vida, claro, un animal hace las dos cosas. Corrige sus ideas sobre dónde está el sol y mantiene con firmeza la necesidad de calor.

## Cómo se explica el movimiento

Según Friston, cuando usted levanta la mano, el cerebro primero pronostica qué debería sentir la mano levantada. La mano está abajo, así que hay un error entre el pronóstico y la sensación. Los reflejos más simples lo quitan tensando los músculos, y la mano sube. Es decir, el lugar de la orden habitual a los músculos lo ocupa un pronóstico que se cumple.

## Para qué sirve la curiosidad

Para planificar hay que valorar las acciones por lo que saldrá de ellas. En esta teoría una buena acción promete dos cosas a la vez.

- **Lo deseado.** Comida, calor, compañía.
- **Claridad.** Tras esa acción el animal sabrá más del mundo.

De ahí sale la curiosidad. En un programa construido sobre esta teoría, un ratón en un laberinto mira primero una señal que indica dónde está el queso, aunque junto a la señal no haya queso. A un programa corriente que aprende con recompensas hay que darle un premio aparte por los lugares nuevos, y aquí el deseo de saber forma parte de la fórmula con la que se valoran las acciones. Sin embargo, sus críticos mostraron que esa parte no se deduce del principio de energía libre, la idea más general de Friston de que los seres vivos evitan lo inesperado. Los autores de la teoría decidieron incluirla.

## En qué se distingue del aprendizaje con recompensas

En el aprendizaje por refuerzo hay un número, la recompensa, y el programa intenta reunir más. Aquí, en lugar de la recompensa, hay una lista de lo que es habitual para el animal, y este intenta no salirse de ella. En tareas sencillas las dos descripciones suelen llevar a las mismas acciones, porque cualquier recompensa se puede reescribir como una expectativa.

En la práctica, la inferencia activa se usa por ahora sobre todo en tareas pequeñas, laberintos y juegos sencillos. En las grandes no ha superado a los métodos habituales.

## Qué se discute

- Llamar expectativa a un deseo resulta extraño. Puedo querer que haga sol y prever que lloverá, y son dos estados distintos.
- Con una lista de expectativas adecuada se puede describir cualquier conducta. Por eso la teoría dice poco mientras la lista no se mida de forma independiente.

Es una parte del [principio de energía libre](/glossary/free-energy-principle/), en el que la percepción y el aprendizaje reducen la misma cantidad.
