---
layout: term
permalink: /es/glossary/nash-equilibrium/
term: nash-equilibrium
title: "Equilibrio de Nash"
aka: "Nash equilibrium"
seo_title: "Equilibrio de Nash en palabras sencillas y ejemplos"
seo_description: "En un equilibrio de Nash nadie gana si cambia su elección por su cuenta. El tráfico, la traición, el juego de piedra, papel o tijera y cómo buscarlo con Python."
answer: "Un equilibrio de Nash es una situación de un juego en la que nadie gana si cambia su elección por su cuenta mientras los demás mantienen la suya. Por ejemplo, todos conducen por la derecha. A un solo conductor no le conviene pasarse a la izquierda, así que el orden se mantiene sin un policía en cada esquina. Un equilibrio no siempre es bueno. A veces todos se quedan atascados en una mala situación de la que nadie puede salir solo. El matemático John Nash demostró en 1950 que cualquier juego con un número finito de jugadores y jugadas tiene al menos un equilibrio, si se permite elegir al azar."
draw:
  label: "Dos autos se encuentran de frente. Si cada uno va por su izquierda, hay equilibrio, y si cada uno va por su derecha, también. Si uno va por su izquierda y el otro por su derecha, no lo hay."
  cells:
    - { name: "estable", cells: ["+los dos por su izquierda", "+los dos por su derecha"] }
    - { name: "inestable", cells: ["-uno por su izquierda, otro no"] }
  note: "Dos autos avanzan uno hacia el otro. Pueden pasar si cada uno va por su izquierda o si cada uno va por su derecha. En una situación estable ningún conductor quiere cambiar de lado por su cuenta."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Cómo es esta situación en el dilema del prisionero y en la caza del ciervo"
sources:
  - "Nash, J. F. (1950). [Equilibrium points in n-person games](https://doi.org/10.1073/pnas.36.1.48). PNAS, 36(1), 48–49."
  - "Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., et al. (2014). [Generative adversarial networks](https://arxiv.org/abs/1406.2661). arXiv."
near: [prisoners-dilemma, stag-hunt, tit-for-tat, social-contract]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-nash-equilibrium.png
og_image_alt: "Equilibrio de Nash en palabras sencillas y ejemplos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo encontrar un equilibrio de Nash

En la teoría de juegos, un juego es cualquier situación en la que el resultado de cada uno depende también de lo que elijan los demás. Para encontrar un equilibrio, haga una pregunta a cada jugador. Ahora que sabe lo que eligieron los demás, ¿querría cambiar su jugada? Si todos responden que no, es un equilibrio.

El programa de abajo hace esta pregunta para cada par de jugadas en tres juegos.

- **Dos autos** (*two cars*) se encuentran en una calle estrecha. Cada conductor va por su izquierda (*left*) o por su derecha (*right*). Si los dos eligen lo mismo, pasan y ganan un punto cada uno. Si uno va por su izquierda y el otro por su derecha, quedan frente a frente, nadie pasa y nadie gana puntos.
- **Dos cómplices** (*prisoners*) deciden si confiar (*trust*) o traicionar (*betray*). Si los dos confían, ganan 3 puntos cada uno. Si solo uno traiciona, él gana 5 y el otro 0. Si traicionan los dos, ganan 1 cada uno. Este juego se llama [dilema del prisionero](/glossary/prisoners-dilemma/).
- **Un juego con monedas** (*coin game*). Cada uno pone una moneda. Si muestran el mismo lado, gana el primero, y si no, el segundo.

```python
from itertools import product

games = {                                                    # my points and yours for every pair of moves
    "two cars": {("left", "left"): (1, 1), ("left", "right"): (0, 0),
                 ("right", "left"): (0, 0), ("right", "right"): (1, 1)},
    "prisoners": {("trust", "trust"): (3, 3), ("trust", "betray"): (0, 5),
                  ("betray", "trust"): (5, 0), ("betray", "betray"): (1, 1)},
    "coin game": {("heads", "heads"): (1, 0), ("heads", "tails"): (0, 1),
                  ("tails", "heads"): (0, 1), ("tails", "tails"): (1, 0)},
}

def stable(game, a, b):                                      # can either player gain by changing their own move alone?
    moves = {x for x, _ in game}
    mine = all(game[other, b][0] <= game[a, b][0] for other in moves)
    yours = all(game[a, other][1] <= game[a, b][1] for other in moves)
    return mine and yours

for name, game in games.items():
    found = [f"{a} + {b}" for a, b in game if stable(game, a, b)]
    print(f"{name:10}", ", ".join(found) or "none")
```

<pre class="gl-out" markdown="0"><code>two cars   left + left, right + right
prisoners  betray + betray
coin game  none</code></pre>

Los autos tienen dos equilibrios, cada uno por su izquierda (*left + left*) y cada uno por su derecha (*right + right*). El propio juego no dice cuál elegir. Las personas se ponen de acuerdo, y en distintos países han acordado cosas distintas.

Los cómplices tienen uno solo, y es malo. Los dos traicionan (*betray + betray*) y ganan 1 punto cada uno, aunque tendrían 3 si los dos confiaran.

En el juego de las monedas no hay ninguno (*none*). Sea cual sea el lado que muestren las monedas, uno de los dos ha perdido y querría dar la vuelta a la suya.

## Si no hay un par estable

En el juego de las monedas se puede elegir al azar. Lance la moneda sin trampas, y su rival no podrá acertar más de la mitad de las veces. Si los dos lo hacen, ninguno ganará más a menudo aunque empiece a elegir de otra manera, así que también es un equilibrio. La forma de jugar en la que la jugada se deja al azar se llama *estrategia mixta*.

Piedra, papel o tijera funciona igual. La forma estable de jugar es mostrar cada una de las tres figuras con una probabilidad de un tercio.

Eso dice el teorema de Nash. En un juego con un número finito de jugadores y jugadas siempre hay un equilibrio, si se permite elegir al azar. La demostración ocupó poco más de una página, y en 1994 Nash compartió el Premio Nobel de Economía con John Harsanyi y Reinhard Selten por sus trabajos sobre los equilibrios en los juegos.

## Qué no promete un equilibrio de Nash

- **Que a todos les vaya bien.** En una carrera de armamentos, a cada lado le resulta peligroso ser el único que se detiene, y los dos gastan cada vez más dinero.
- **Que sea el único.** Puede haber muchos equilibrios, como con los lados de la calle.
- **Que las personas lleguen a él.** Para eso hay que entender el juego y esperar que los demás también lo entiendan. En los experimentos a menudo se juega de otra manera, sobre todo la primera vez.

## El equilibrio de Nash en el aprendizaje automático

En 2014 se propuso entrenar una contra otra dos redes neuronales, es decir, dos programas que aprenden con ejemplos. Una dibuja imágenes falsas y la otra intenta distinguirlas de las reales. La meta del entrenamiento es un equilibrio en el que las imágenes son tan buenas que la segunda red solo puede responder al azar. Estas parejas se llaman GAN (*generative adversarial networks*, redes generativas adversarias). En la práctica, muchas veces cada red seguía cambiando en respuesta a la otra y el entrenamiento no llegaba a esa situación.

La misma idea se usa en los programas de póquer. Su juego se acerca a un equilibrio para que ningún rival encuentre en él un punto débil.
