---
layout: term
permalink: /es/glossary/integrated-information/
term: integrated-information
title: "Teoría de la información integrada"
aka: "Integrated information theory, IIT, Φ, phi"
seo_title: "Teoría de la información integrada y qué es phi"
seo_description: "La teoría de la información integrada une la conciencia con cuánto actúan las partes como un todo. Qué mide Φ, un ejemplo en Python y la discusión."
answer: "La teoría de la información integrada relaciona la conciencia con la fuerza con que las partes de un sistema actúan como un todo. Si un sistema se puede cortar en dos y nada cambia, no tiene conciencia propia. Si cualquier corte destruye algo, hay conciencia, y hay más cuanto más se pierde. Esa cantidad se escribe con la letra griega Φ, «fi». La teoría la propuso el neurocientífico Giulio Tononi en 2004. Tiene partidarios fieles y adversarios igual de decididos, porque algunas de sus conclusiones son muy extrañas."
draw:
  label: "Cuántas señales se pierden en el corte más débil en tres sistemas de tres lámparas. En una cadena 0, en un anillo 1, si todas están unidas con todas 2."
  rows:
    - { name: "cadena", width: 3, text: "0", rest: true }
    - { name: "anillo", width: 50, text: "1" }
    - { name: "todas unidas", width: 100, text: "2" }
  note: "Tres lámparas se envían señales. Cuántas señales se pierden si se corta el sistema por su punto más débil. Es un cálculo simplificado, la Φ real se calcula de forma mucho más complicada."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Las predicciones de la teoría, cómo se comprobaron y la carta de 124 científicos"
sources:
  - "Tononi, G. (2004). [An information integration theory of consciousness](https://doi.org/10.1186/1471-2202-5-42). BMC Neuroscience, 5, 42."
  - "Albantakis, L., Barbosa, L., Findlay, G., et al. (2023). [Integrated information theory (IIT) 4.0](https://doi.org/10.1371/journal.pcbi.1011465). PLoS Computational Biology, 19(10), e1011465."
  - "Aaronson, S. (2014). [Why I am not an integrated information theorist](https://scottaaronson.blog/?p=1799). Shtetl-Optimized."
  - "Tononi, G., & Koch, C. (2015). [Consciousness: here, there and everywhere?](https://doi.org/10.1098/rstb.2014.0167) Philosophical Transactions of the Royal Society B, 370, 20140167."
  - "Cogitate Consortium. (2025). [Adversarial testing of global neuronal workspace and integrated information theories of consciousness](https://doi.org/10.1038/s41586-025-08888-1). Nature, 642, 133–142."
near: [global-workspace, covert-consciousness, panpsychism, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-integrated-information.png
og_image_alt: "Teoría de la información integrada y qué es phi"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué una cámara no ve

Una cámara tiene millones de puntos sensibles a la luz. Juntos registran una imagen con más detalle del que usted puede recordar. Pero cada punto trabaja por su cuenta. Corte el sensor por la mitad, y cada mitad seguirá registrando su parte como si nada hubiera pasado.

En usted es distinto. No ve por separado la mitad izquierda de la habitación y la derecha, ve una sola habitación. Según Tononi, esa unidad es una de las propiedades principales de la conciencia, y hay que buscarla en la forma en que están unidas las partes.

## Un cálculo simplificado

Tomemos tres lámparas, A, B y C, que se envían señales. Las dividimos en dos grupos de todas las maneras posibles y cada vez bloqueamos las señales que van del primer grupo al segundo. Las que van en sentido contrario siguen pasando. Después buscamos el corte en el que se pierde menos.

```python
from itertools import combinations

systems = {                                                  # who sends one yes-or-no signal to whom
    "three separate lamps": [],
    "a chain": [("A", "B"), ("B", "C")],
    "a pair and a third": [("A", "B"), ("B", "A")],
    "a ring": [("A", "B"), ("B", "C"), ("C", "A")],
    "all with all": [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B"), ("A", "C"), ("C", "A")],
}

def weakest_cut(links):                                      # stop the signals going from one group to the rest, lose the least
    groups = [set(g) for size in (1, 2) for g in combinations("ABC", size)]
    return min(sum(a in group and b not in group for a, b in links) for group in groups)

print("system                signals  lost at the weakest cut")
for name, links in systems.items():
    print(f"{name:21} {len(links):7}  {weakest_cut(links)}")
```

<pre class="gl-out" markdown="0"><code>system                signals  lost at the weakest cut
three separate lamps        0  0
a chain                     2  0
a pair and a third          2  0
a ring                      3  1
all with all                6  2</code></pre>

En cada línea hay un sistema (*system*), el número de señales que tiene (*signals*) y cuántas se pierden en el corte más débil (*lost at the weakest cut*). Las tres lámparas separadas (*three separate lamps*) y la pareja con una tercera lámpara aparte (*a pair and a third*) no pierden nada, porque se pueden cortar por donde no pasa ninguna señal.

En la cadena (*a chain*) A pasa una señal a B y B a C. Hay dos señales, pero a A no vuelve nada. Si se bloquean las señales de B y C *hacia* A, no cambia nada, así que la pérdida es 0. En el anillo (*a ring*) cada lámpara influye al final en las demás, y cualquier corte rompe algo. Si todas están unidas con todas (*all with all*), la pérdida es aún mayor.

La Φ real se calcula de otra manera, mucho más complicada, con las probabilidades de todos los estados del sistema. Pero la idea es la misma, Φ mide lo que se pierde en el corte que menos daño hace.

## Qué se deduce de la teoría

- **Importa cómo está hecha una cosa.** Lo que hace no basta. Dos aparatos pueden comportarse igual y tener uno una Φ grande y el otro una Φ nula.
- **Las señales tienen que volver.** En una red donde las señales solo van hacia delante y nunca vuelven, Φ es cero, por muy inteligentes que sean sus respuestas.
- **Una computadora corriente casi no tiene conciencia**, aunque imite con exactitud un cerebro humano. El programa puede ser complicado, pero las uniones entre las piezas del procesador son simples. Es lo contrario de lo que dice el [funcionalismo](/glossary/functionalism/), para el que solo importa la función que se cumple.

## Por qué se critica la teoría

En 2014 el informático Scott Aaronson mostró que, según la fórmula, una red grande pero simple de piezas iguales, unidas como una cuadrícula, puede tener más Φ que un cerebro humano. No haría nada inteligente. Tononi aceptó el cálculo y respondió que esa cuadrícula sería de verdad consciente. Para muchos fue un motivo para abandonar la teoría.

La segunda dificultad es práctica. Para un cerebro Φ no se puede calcular, hay demasiadas maneras de cortarlo.

En 2025 una gran prueba dio un resultado mixto. Lo que ve una persona se podía saber por la actividad de la parte trasera del cerebro, como dice la teoría. Pero no se encontró el trabajo conjunto y sostenido de sus áreas, que la teoría también predice. Ya en 2023, poco después de que se anunciaran los primeros resultados de esa prueba, 124 investigadores firmaron una carta en la que llamaban pseudociencia a la teoría. A otros les pareció demasiado duro.

La teoría tiene también una aplicación práctica. Inspiró una prueba en la que se envía al cerebro un impulso magnético y se registra la respuesta. Ayuda a encontrar signos de conciencia en pacientes que no responden. Más detalles en la página sobre la [conciencia oculta](/glossary/covert-consciousness/).
