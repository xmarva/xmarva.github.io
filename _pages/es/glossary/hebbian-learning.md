---
layout: term
permalink: /es/glossary/hebbian-learning/
term: hebbian-learning
title: "Regla de Hebb"
aka: "Aprendizaje hebbiano, plasticidad sináptica"
seo_title: "Regla de Hebb, cómo se refuerza un enlace entre neuronas"
seo_description: "La regla de Hebb dice que el enlace entre dos células nerviosas se refuerza cuando están activas a la vez. Qué confirmaron los experimentos y un ejemplo."
answer: "La regla de Hebb describe cómo pueden aprender las células nerviosas, llamadas también neuronas. Si una célula ayuda una y otra vez a excitar a otra, el enlace entre ellas se refuerza, y la próxima vez la primera excita a la segunda con más facilidad. Lo propuso el psicólogo Donald Hebb en 1949. Para aprender así no hace falta un maestro ni conocer la respuesta correcta, basta con que dos cosas ocurran a la vez. En el cerebro los enlaces cambian de un modo parecido, aunque las reglas reales son más complicadas."
draw:
  label: "Fuerza del enlace entre una campana y una célula nerviosa tras distinto número de repeticiones. Es 0,05 tras la primera; 0,43 tras 10; 0,61 tras 20 y 0,70 tras 40."
  rows:
    - { name: "1 vez", width: 5, text: "0,05", rest: true }
    - { name: "10 veces", width: 43, text: "0,43", rest: true }
    - { name: "20 veces", width: 61, text: "0,61" }
    - { name: "40 veces", width: 70, text: "0,70" }
  note: "La campana suena siempre junto con la comida. Las barras muestran con qué fuerza responde a la campana sola, tras ese número de repeticiones, una célula que al principio solo respondía a la comida."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Una neurona que aprende de fotografías con la regla de Hebb"
sources:
  - "Oja, E. (1982). [Simplified neuron model as a principal component analyzer](https://doi.org/10.1007/BF00275687). Journal of Mathematical Biology, 15, 267–273."
  - "Bliss, T. V. P., & Lømo, T. (1973). [Long-lasting potentiation of synaptic transmission in the dentate area of the anaesthetized rabbit](https://doi.org/10.1113/jphysiol.1973.sp010273). The Journal of Physiology, 232(2), 331–356."
near: [integrate-and-fire, backpropagation, reward-prediction-error, receptive-field]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hebbian-learning.png
og_image_alt: "Regla de Hebb, cómo se refuerza un enlace entre neuronas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué propuso Hebb

Una célula nerviosa recibe señales de miles de otras. Cuando son suficientes, envía la suya. El lugar donde una célula pasa la señal a otra se llama sinapsis, y las sinapsis pueden ser fuertes o débiles.

Hebb supuso que una sinapsis se refuerza si la primera célula participa una y otra vez en excitar a la segunda. Más tarde se resumió en una frase corta, *cells that fire together wire together*, «las células que se activan juntas se conectan».

$$\Delta w = \eta \cdot x \cdot y$$

Aquí $$x$$ es la actividad de la primera célula y $$y$$ es la de la segunda. La fuerza del enlace es $$w$$, y $$\Delta w$$ es cuánto cambia. El número pequeño $$\eta$$ fija la velocidad del cambio. Si una de las células calla, en el producto hay un cero, y el enlace queda como estaba.

## Un ejemplo con una campana y comida

A un perro se le hace agua la boca al ver comida. Si antes de cada comida suena una campana, al cabo de un tiempo le ocurre con la campana sola. Lo describió hace más de cien años Iván Pávlov. Hagamos una célula nerviosa que aprenda así. Tiene tres enlaces, desde la comida (*food*), desde la campana (*bell*) y desde una lámpara (*lamp*) que se enciende al azar.

```python
import numpy as np

rng = np.random.default_rng(0)
weights = np.array([1.0, 0.0, 0.0])                      # links from food, bell and lamp to the neuron
print("trial   food  bell  lamp   answer to the bell alone")
for trial in range(1, 41):
    food = 1.0
    bell = 1.0                                           # the bell always rings together with food
    lamp = float(rng.random() < 0.2)                     # the lamp lights by chance
    inputs = np.array([food, bell, lamp])
    answer = weights @ inputs
    weights += 0.05 * answer * (inputs - answer * weights)     # Hebb's rule with Oja's correction
    if trial in (1, 5, 10, 20, 40):
        print(f"{trial:5}   " + "  ".join(f"{w:.2f}" for w in weights) + f"   {weights @ [0, 1, 0]:.2f}")
```

<pre class="gl-out" markdown="0"><code>trial   food  bell  lamp   answer to the bell alone
    1   1.00  0.05  0.00   0.05
    5   0.97  0.24  0.10   0.24
   10   0.91  0.43  0.07   0.43
   20   0.78  0.61  0.15   0.61
   40   0.72  0.70  0.08   0.70</code></pre>

En la primera columna está el número de la repetición (*trial*), en las tres siguientes, la fuerza de cada enlace, y en la última, la respuesta de la célula a la campana sola (*answer to the bell alone*). Al principio solo la comida excita a la célula. La campana suena siempre junto con la comida, así que su enlace crece, y tras 40 repeticiones la campana sola da una respuesta de 0,70. La lámpara se encendió pocas veces y al azar, y su enlace quedó débil, 0,08.

Nadie le explicó a la célula qué significa la campana. El enlace creció solo porque la campana y la comida llegaban juntas.

## El punto débil de la regla

En su forma pura la regla solo refuerza. Un enlace más fuerte excita más a la célula, por eso se refuerza otra vez, y así sin fin.

En 1982 el científico finlandés Erkki Oja le añadió un pequeño olvido, y nuestro programa usa su versión. En cada paso todos los enlaces se debilitan un poco, tanto más cuanto más fuerte es la respuesta de la célula. La fuerza total queda limitada, y un enlace crece a costa de los otros. En la salida se ve que el enlace de la comida bajó de 1,00 a 0,72.

## Qué se halló en el cerebro

En 1973 Timothy Bliss y Terje Lømo enviaron impulsos eléctricos frecuentes a fibras nerviosas de un conejo, y después las sinapsis transmitieron la señal con más fuerza durante horas. Eso se llama potenciación a largo plazo.

Más tarde se vio que también importa el orden. Si la primera célula se activa unas milésimas de segundo antes que la segunda, el enlace se refuerza, y si lo hace después, se debilita. En muchos casos hace falta además una tercera señal, por ejemplo la dopamina, una sustancia que liberan algunas células del cerebro y que avisa de que ha pasado algo importante.

## En qué se diferencia del entrenamiento de las redes neuronales

Las redes neuronales, los programas en los que se basa la IA actual, se entrenan con [retropropagación](/glossary/backpropagation/). Allí primero se calcula el error en la salida, y después la información sobre él se pasa hacia atrás por todas las capas. Con la regla de Hebb cada enlace cambia por sí mismo y le basta con conocer las dos células que une. Eso se acerca más a cómo podría trabajar un cerebro, pero en tareas difíciles las redes entrenadas con esta regla son todavía mucho más débiles.
