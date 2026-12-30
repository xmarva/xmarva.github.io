---
layout: term
permalink: /es/glossary/working-memory/
term: working-memory
title: "Memoria de trabajo"
aka: "Working memory, memoria a corto plazo"
seo_title: "Memoria de trabajo, cuánto cabe en la mente a la vez"
seo_description: "La memoria de trabajo guarda lo que una persona necesita ahora mismo, por lo general unas cuatro cosas. Cómo se mide con cuadrados y en qué se distingue la IA."
answer: "La memoria de trabajo es lo que una persona tiene en mente ahora mismo para hacer algo con ello, por ejemplo las cifras de un teléfono mientras lo marca o el resultado intermedio de un cálculo mental. Tiene poco espacio, en la mayoría de las personas tres o cuatro cosas, y si no se repiten, se borran en unos segundos. La memoria a largo plazo, donde están los nombres de los amigos y el camino a casa, no tiene un límite tan estrecho."
draw:
  label: "Proporción de pruebas en las que se recordó el color según el número de cuadrados. Con un cuadrado 99 por ciento, con dos 92, con cuatro 71 y con seis 56."
  rows:
    - { name: "1 cuadrado", width: 99, text: "99%" }
    - { name: "2 cuadrados", width: 92, text: "92%" }
    - { name: "4 cuadrados", width: 71, text: "71%" }
    - { name: "6 cuadrados", width: 56, text: "56%", rest: true }
  note: "Datos de un experimento de 2009. Se mostraban cuadrados de colores y después había que elegir en una rueda de colores el de uno de ellos. Esta tarea exige más que notar un cambio, y los errores aparecen ya con dos cuadrados. Las barras muestran en qué proporción de las pruebas se había recordado el color, según el número de cuadrados."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Cómo la memoria confunde colores y lugares en las personas y en un modelo"
sources:
  - "Luck, S. J., & Vogel, E. K. (1997). [The capacity of visual working memory for features and conjunctions](https://doi.org/10.1038/36846). Nature, 390, 279–281."
  - "Cowan, N. (2001). [The magical number 4 in short-term memory](https://doi.org/10.1017/S0140525X01003922). Behavioral and Brain Sciences, 24(1), 87–114."
  - "Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). [The precision of visual working memory is set by allocation of a shared resource](https://doi.org/10.1167/9.10.7). Journal of Vision, 9(10), 7."
near: [binding-problem, context-window, visual-search, needle-in-a-haystack]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-working-memory.png
og_image_alt: "Memoria de trabajo, cuánto cabe en la mente a la vez"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cuánto cabe en la memoria de trabajo

En 1956 el psicólogo George Miller escribió sobre «el mágico número siete, más o menos dos». Una persona puede repetir unas siete cifras oídas una sola vez. Pero las cifras son fáciles de juntar en grupos. Si se quita esa ayuda, quedan unas cuatro cosas. Ese número lo propuso Nelson Cowan en 2001.

Un grupo puede ser grande. Las letras O N U O M S son seis cosas, pero para quien conoce las siglas ONU y OMS son dos. Por eso un maestro de ajedrez recuerda de un vistazo la posición de una partida, pero si las piezas están puestas al azar, las recuerda apenas mejor que un principiante.

## Un experimento con cuadrados

En 1997 Steven Luck y Edward Vogel mostraron a unas personas varios cuadrados de colores durante una décima de segundo. Tras una pausa la imagen aparecía de nuevo, y había que decir si algún color había cambiado. Hasta tres o cuatro cuadrados casi no había errores, y después había cada vez más.

Hagamos un modelo de este experimento. En la memoria hay cuatro lugares. Si el cuadrado por el que se pregunta entró en la memoria, la respuesta es correcta, y si no, se contesta al azar.

```python
import numpy as np

rng = np.random.default_rng(0)
def share_right(squares, slots=4, tries=20000):
    right = 0
    for _ in range(tries):
        kept = rng.permutation(squares)[:slots]      # the squares that got into memory, four at most
        asked = rng.integers(squares)                # the question is whether this square has changed its colour
        if asked in kept:
            right += 1                               # it is remembered, so the answer is right
        else:
            right += rng.random() < 0.5              # it isn't, so the answer is a guess
    return right / tries

for squares in (2, 4, 6, 8, 12):
    print(f"{squares:2} squares   right answers {share_right(squares):4.0%}")
```

<pre class="gl-out" markdown="0"><code> 2 squares   right answers 100%
 4 squares   right answers 100%
 6 squares   right answers  83%
 8 squares   right answers  74%
12 squares   right answers  67%</code></pre>

Hasta cuatro cuadrados (*squares*) no hay errores, con ocho es correcto el 74% de las respuestas (*right answers*), y con doce, el 67%. En las personas se obtuvo una curva parecida.

## Errores de la memoria

A veces un color se recuerda bien, pero se asigna al cuadrado equivocado. En el experimento de Paul Bays y sus colegas, el del dibujo de arriba, con seis cuadrados las personas daban el color de otro cuadrado en cerca de una cuarta parte de las respuestas. Es de nuevo el [problema de la integración](/glossary/binding-problem/), ahora en la memoria.

Cómo funciona todo esto se discute. Unos creen que en la memoria hay varios lugares separados, como en nuestro programa. Otros piensan que hay una reserva común de atención, y que cuantas más cosas hay, con menos exactitud se recuerda cada una. En los datos reales se ven las dos cosas, un límite de número y una pérdida de exactitud.

## ¿Ocurre lo mismo en la IA?

Un modelo de lenguaje tiene una [ventana de contexto](/glossary/context-window/), el texto que ve en este momento. A veces se compara con la memoria de trabajo, pero es mucho mayor, cientos de páginas, y todo se guarda en ella palabra por palabra. Una persona conserva solo unas pocas cosas, pero sabe elegir las importantes.

Aun así, un modelo también puede confundirse. Cuando en el texto hay muchos detalles parecidos, encuentra con menos frecuencia lo que hace falta. Hay una prueba sencilla de esto en la página [«La aguja en el pajar»](/glossary/needle-in-a-haystack/).

## Qué es útil en la vida diaria

- Anote los resultados intermedios, y quedará espacio para pensar.
- Dé las instrucciones en partes de tres o cuatro pasos.
- No obligue a nadie a recordar algo de una pantalla para escribirlo en otra. Es una vieja regla de quienes diseñan programas.
