---
layout: term
permalink: /es/glossary/china-brain/
term: china-brain
title: "El cerebro de China"
aka: "China brain, la nación china, el cerebro chino de Block"
seo_title: "El cerebro de China, mil millones hacen de neuronas"
seo_description: "En 1978 Ned Block preguntó si surgiría una mente si mil millones de personas con radios hicieran el trabajo de un cerebro. Las respuestas y un programa."
answer: "El cerebro de China es un experimento mental en el que mil millones de personas hacen el trabajo de un cerebro. Cada una recibe una radio y una regla sencilla, por ejemplo «si oye tal señal, envíe esta otra». Entre todas repiten lo que ocurre en la cabeza de una sola persona. ¿Sentirá esa multitud dolor o alegría? Lo ideó el filósofo Ned Block en 1978. Si usted cree que no sentirá nada, entonces duda de que para tener una mente baste con repetir el trabajo de un cerebro, lo haga quien lo haga."
draw:
  label: "Número de habitantes de China, unos 1400 millones, y número de células nerviosas de un cerebro, unos 86 000 millones."
  rows:
    - { name: "personas", width: 1.6, text: "1,4", rest: true }
    - { name: "células", width: 100, text: "86" }
  note: "Cuántas personas viven en China y cuántas células nerviosas tiene un cerebro, en miles de millones. En realidad no habría suficientes personas, hay unas sesenta veces más células. Para el argumento no importa, se puede imaginar que cada una hace el papel de varias células."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Este experimento junto a los otros y qué dice de las máquinas"
sources:
  - "Block, N. (1978). [Troubles with functionalism](https://doi.org/10.4159/harvard.9780674594623.c31). Reprinted in Readings in Philosophy of Psychology, 1, 268–305."
  - "Chalmers, D. J. (1995). [Absent qualia, fading qualia, dancing qualia](https://consc.net/papers/qualia.html). Conscious Experience."
near: [functionalism, chinese-room, inverted-spectrum, global-workspace]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-china-brain.png
og_image_alt: "El cerebro de China, mil millones hacen de neuronas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Contra qué idea va dirigido el experimento

Muchos filósofos piensan que la mente es cuestión de organización. El dolor es un estado que aparece por una lesión, hace retirar la mano y pone de mal humor. No importa quién haga ese trabajo, células nerviosas, un chip u otra cosa. Esa idea se llama [funcionalismo](/glossary/functionalism/).

Block propuso tomarla en serio. Si el material no importa, que haga el trabajo la población de China. Block eligió ese país porque allí viven mil millones de personas, y de ahí viene el nombre del experimento. Las personas se comunican por radio, y unas letras en el cielo, mostradas por satélites, indican en qué estado está todo el sistema. Durante una hora la multitud controla un cuerpo artificial, y el cuerpo se comporta como se comportaría usted.

Según el funcionalismo, durante esa hora habrá en el mundo una mente más. A la mayoría de la gente le cuesta creerlo.

## Una multitud que reconoce cifras

Mil millones de personas no caben en un programa, pero un «cerebro» pequeño sí. Tomamos una red neuronal, un programa formado por unidades de cálculo sencillas que se llaman células o neuronas. La nuestra tiene 40 y reconoce cifras escritas a mano. Sustituimos cada célula por una «persona». Esta solo conoce su lista de números, multiplica por ellos lo que oye por la radio y lo suma todo. Las primeras treinta personas transmiten el resultado, y si es menor que cero, transmiten un cero. Las últimas diez corresponden a las cifras del 0 al 9, aunque ellas mismas no lo saben. La respuesta de la multitud es la cifra de la persona que obtuvo el resultado más grande.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True)
x = x / 16
network = MLPClassifier((30,), max_iter=600, random_state=0).fit(x[:1200], y[:1200])

class Person:                                                # knows only a list of numbers and what is heard by radio
    def __init__(self, weights, add):
        self.weights, self.add = weights, add
    def reply(self, heard):
        total = self.add
        for number, weight in zip(heard, self.weights):
            total += number * weight
        return total

first = [Person(w, b) for w, b in zip(network.coefs_[0].T, network.intercepts_[0])]
last = [Person(w, b) for w, b in zip(network.coefs_[1].T, network.intercepts_[1])]

def crowd(picture):
    heard = [max(0, person.reply(picture)) for person in first]       # thirty people listen to the picture
    votes = [person.reply(heard) for person in last]                  # ten people listen to these thirty
    return int(np.argmax(votes))

answers = [crowd(p) for p in x[1200:]]
print(f"people in the crowd: {len(first) + len(last)}")
print(f"digits recognised by the crowd   {np.mean(answers == y[1200:]):.0%}")
print(f"digits recognised by the network {network.score(x[1200:], y[1200:]):.0%}")
print(f"same answers: {np.mean(answers == network.predict(x[1200:])):.0%}")
```

<pre class="gl-out" markdown="0"><code>people in the crowd: 40
digits recognised by the crowd   93%
digits recognised by the network 93%
same answers: 100%</code></pre>

La multitud de 40 personas (*people in the crowd*) reconoce el 93% de las cifras (*digits recognised by the crowd*), igual que la red (*digits recognised by the network*), y en todos los casos contesta lo mismo que ella (*same answers*). Ninguna de las cuarenta sabe qué cifra era, ni siquiera que se trataba de cifras. Así que la capacidad de reconocer pertenece al conjunto. Eso nadie lo discute. La pregunta es si también puede pertenecer al conjunto un *sentimiento*.

## Qué se responde al experimento de Block

**El sentimiento sería de la multitud.** Tampoco siente dolor ninguna célula de su cerebro, y usted sí. Que ninguna de las personas note nada no demuestra nada.

**Nos falla la imaginación.** El sistema es demasiado grande y lento para nuestra intuición. Nos cuesta ver en él una mente, igual que no la vería un ser diminuto que paseara entre nuestras células nerviosas.

**Falta algo.** Quizá importa de qué está hecha la mente. Entonces no servirían ni una multitud ni una computadora.

## Qué tiene que ver el cerebro de China con la IA

Un modelo de lenguaje, el programa que escribe las respuestas en un chat de IA, también consiste en una enorme cantidad de operaciones sencillas, multiplicaciones y sumas. En principio podrían hacerlas personas con lápices, solo que tardarían una eternidad. Si usted está seguro de que una multitud con lápices no siente nada, tendrá que explicar por qué las mismas operaciones en un chip sí sentirían algo. Y si cree que un chip puede sentir, la multitud también puede.

Un experimento parecido es la [habitación china](/glossary/chinese-room/) de John Searle. Allí una sola persona contesta mensajes en chino con un libro de reglas, y la pregunta es si algo ahí entiende el chino. Aquí hay muchísimas personas, y la pregunta es si entre todas sienten algo.
