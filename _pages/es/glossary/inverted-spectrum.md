---
layout: term
permalink: /es/glossary/inverted-spectrum/
term: inverted-spectrum
title: "Espectro invertido"
aka: "Inverted spectrum, qualia invertidos"
seo_title: "Espectro invertido, ¿es mi rojo igual que el suyo?"
seo_description: "¿Y si mi rojo se ve para mí como para usted el verde? Por qué nadie lo notaría, qué se demuestra con eso y un pequeño modelo en Python de dos personas."
answer: "El espectro invertido es un experimento mental sobre si dos personas pueden ver los colores de forma distinta y no enterarse nunca. Supongamos que el rojo se ve para mí como para usted el verde. Aun así aprendí a llamar rojo al tomate, me detengo ante la luz roja y me gustan los mismos cuadros que a usted. Parece que nada en mi conducta delataría la diferencia. La idea la describió John Locke en 1690, y se usa para defender que la experiencia no se reduce a la conducta."
draw:
  label: "Dos personas ven una luz roja. En Ann se activa la célula 1, en Bob la célula 2, y las dos dicen rojo."
  cells:
    - { name: "Ann", cells: ["+luz → célula 1 → «rojo»"] }
    - { name: "Bob", cells: ["-luz → célula 2 → «rojo»"] }
  note: "Dos personas inventadas, las del programa de abajo. Una misma luz roja activa en su interior células distintas, pero las dos dicen la misma palabra."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "A qué teorías de la conciencia amenaza este experimento y qué responden los científicos"
sources:
  - "Byrne, A. (2025). [Inverted qualia](https://plato.stanford.edu/entries/qualia-inverted/). Stanford Encyclopedia of Philosophy."
near: [qualia, functionalism, symbol-grounding, china-brain]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-inverted-spectrum.png
og_image_alt: "Espectro invertido, ¿es mi rojo igual que el suyo?"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué nadie lo notaría

Usted aprendió la palabra «rojo» cuando le mostraron un tomate, un camión de bomberos y una fresa. A mí me mostraron lo mismo. Si mis colores interiores estuvieran cambiados desde que nací, habría unido igualmente la palabra «rojo» con los tomates. Estaríamos de acuerdo en todo.

Este es un modelo diminuto de dos personas así, Ann y Bob. En Bob están cruzados los cables que llevan hacia dentro las señales del rojo y del verde. A los dos se les enseñan los nombres de los colores mostrándoles una luz y diciendo la palabra.

```python
import numpy as np

names = ["red", "green", "blue", "yellow"]
light = np.eye(4)                                            # four lights, each excites its own receptor
ann_wires = np.eye(4)                                        # inside Ann red light switches on cell 1, green cell 2
bob_wires = np.eye(4)[[1, 0, 2, 3]]                          # inside Bob the wires for red and green are crossed

def learn(wires, rounds=200):                                # both are taught the names of colours by pointing at things
    words = np.zeros((4, 4))
    for _ in range(rounds):
        inside = light @ wires
        words += 0.1 * inside.T @ (np.eye(4) - inside @ words)
    return words

ann, bob = learn(ann_wires), learn(bob_wires)
print("light    inside Ann  Ann says  inside Bob  Bob says")
for i, name in enumerate(names):
    a, b = light[i] @ ann_wires, light[i] @ bob_wires
    print(f"{name:8} cell {a.argmax() + 1}      {names[(a @ ann).argmax()]:8}  cell {b.argmax() + 1}      {names[(b @ bob).argmax()]}")
```

<pre class="gl-out" markdown="0"><code>light    inside Ann  Ann says  inside Bob  Bob says
red      cell 1      red       cell 2      red
green    cell 2      green     cell 1      green
blue     cell 3      blue      cell 3      blue
yellow   cell 4      yellow    cell 4      yellow</code></pre>

En las columnas están la luz (*light*), lo que ocurre dentro de Ann y de Bob (*inside Ann*, *inside Bob*) y lo que dicen (*Ann says*, *Bob says*). Las filas son cuatro colores, rojo (*red*), verde (*green*), azul (*blue*) y amarillo (*yellow*). Por sus palabras, Ann y Bob no se distinguen. Por dentro, la luz roja activa la célula (*cell*) 1 en Ann y la 2 en Bob. El programa solo muestra que detrás de las mismas palabras puede haber una organización distinta. Él mismo, claro, no siente nada.

## Qué se quiere demostrar con el espectro invertido

Si un cambio así es posible, las palabras, los actos y hasta todas las relaciones entre los estados de la mente no determinan cómo se ve el rojo. Eso pondría en duda el [funcionalismo](/glossary/functionalism/), la idea de que una sensación se define por completo por la función que cumple en la mente, es decir, por aquello que la causa y aquello que provoca. En dos personas con los colores cambiados el rojo cumpliría la misma función y se sentiría de forma distinta.

La idea de que todo en el mundo es físico corre menos peligro. Ann y Bob son distintos por dentro, tienen los cables distintos. Se puede decir que la diferencia en las sensaciones también es física.

## Por qué en la realidad el cambio de colores se notaría

Un intercambio sencillo de dos colores se descubriría, porque cada color se relaciona a su manera con los demás.

- El amarillo oscuro se vuelve marrón y parece ya otro color. El azul oscuro sigue siendo azul.
- Las personas distinguen más tonos entre el rojo y el azul que entre el verde y el amarillo.
- El rojo parece cálido y atrae la mirada, y los bebés lo miran más tiempo que el verde.

Si mi rojo y mi verde estuvieran cambiados, tarde o temprano diría algo extraño sobre los tonos. Los defensores de la idea responden que se pueden imaginar seres para los que todos los colores fueran intercambiables, y con ellos el argumento funciona.

## Diferencias reales al ver los colores

Hay de verdad personas que ven los colores de otra manera. En la forma más frecuente de daltonismo se confunden algunos tonos de rojo y de verde, y eso se descubre en una prueba. En 2015 dio la vuelta al mundo la foto de un vestido que unos veían azul y negro y otros blanco y dorado. Todo dependía de la iluminación que cada uno suponía en la foto. En los dos casos la diferencia se descubrió precisamente porque cambió lo que decían las personas.

Lo que quedaría cambiado en el experimento, la forma en que cada uno siente los colores, se llama [qualia](/glossary/qualia/).
