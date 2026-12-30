---
layout: term
permalink: /es/glossary/synesthesia/
term: synesthesia
title: "Sinestesia"
aka: "Synesthesia"
seo_title: "Sinestesia, por qué algunos ven las letras en colores"
seo_description: "En la sinestesia un sentido despierta otro, y una letra tiene color o una palabra sabor. Cómo se distingue de la fantasía y de dónde viene."
answer: "La sinestesia es una particularidad de la percepción en la que una sensación trae consigo otra de forma automática. Una persona puede ver cada letra con su color, sentir el sabor de las palabras o ver los sonidos. No es una enfermedad, y la tienen unas cuatro personas de cada cien."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Cómo une el cerebro el color, la forma y el lugar en un solo objeto"
sources:
  - "Simner, J., Mulvenna, C., Sagiv, N., et al. (2006). [Synaesthesia: the prevalence of atypical cross-modal experiences](https://doi.org/10.1068/p5469). Perception, 35(8), 1024–1033."
  - "Eagleman, D. M., Kagan, A. D., Nelson, S. S., et al. (2007). [A standardized test battery for the study of synesthesia](https://doi.org/10.1016/j.jneumeth.2006.07.012). Journal of Neuroscience Methods, 159(1), 139–145."
  - "Nunn, J. A., Gregory, L. J., Brammer, M., et al. (2002). [Functional magnetic resonance imaging of synesthesia: activation of V4/V8 by spoken words](https://doi.org/10.1038/nn818). Nature Neuroscience, 5(4), 371–375."
  - "Witthoft, N., & Winawer, J. (2013). [Learning, memory, and synesthesia](https://doi.org/10.1177/0956797612452573). Psychological Science, 24(3), 258–265."
  - "Witthoft, N., Winawer, J., & Eagleman, D. M. (2015). [Prevalence of learned grapheme-color pairings in a large online sample of synesthetes](https://doi.org/10.1371/journal.pone.0118996). PloS One, 10(3), e0118996."
near: [visual-cortex, qualia, binding-problem, inverted-spectrum]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-synesthesia.png
og_image_alt: "Sinestesia, por qué algunos ven las letras en colores"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/synesthesia.liquid %}

## Una letra que tiene color

Para muchas personas con sinestesia la letra A siempre es, por ejemplo, roja. Saben perfectamente que está impresa en negro. El rojo simplemente está ahí, igual que la palabra «limón» tiene para usted un significado que no puede apagar.

Los colores son distintos en cada persona, y discuten sobre cuál es la A «correcta». El escritor Vladimir Nabokov dedicó varias páginas de sus memorias a los colores de sus letras. Su madre también los tenía, y solo coincidían algunos matices.

Las combinaciones pueden ser de lo más variadas. Los días de la semana tienen color, y este es el tipo más frecuente. Los números están en el espacio a lo largo de una línea. La música se ve como figuras en movimiento. En un tipo raro las palabras tienen sabor.

## Cómo comprobarlo desde fuera

Nadie puede asomarse a la percepción de otro. Pero se puede poner a prueba. Se pide a la persona que elija un color para cada letra, y un tiempo después se le pregunta otra vez sin aviso.

```python
import random

random.seed(4)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def chooses(own, slip):
    """The colour of a letter on a wheel of 360 degrees, with a small slip each time."""
    return {k: v + random.gauss(0, slip) for k, v in own.items()}

def difference(a, b):
    return sum(abs((a[k] - b[k] + 180) % 360 - 180) for k in letters) / len(letters)

own = {k: random.uniform(0, 360) for k in letters}
synesthete = [chooses(own, 6) for _ in range(2)]                # the letter really has a colour
others = [{k: random.uniform(0, 360) for k in letters} for _ in range(2)]   # each time a new guess
print(f"synesthete: between two tests the colour moved by {difference(*synesthete):.0f} degrees")
print(f"others:     between two tests the colour moved by {difference(*others):.0f} degrees")
```

<pre class="gl-out" markdown="0"><code>synesthete: between two tests the colour moved by 6 degrees
others:     between two tests the colour moved by 104 degrees</code></pre>

*Synesthete* es la persona con sinestesia; *others*, las demás; *the colour moved by*, cuántos grados se movió el color. En este modelo el color es un lugar en un círculo de 360 grados. En la persona con sinestesia se desplaza muy poco. Las demás no pueden recordar 26 elecciones al azar, y la segunda vez los colores son muy distintos. Las pruebas reales se hacen igual, y quienes solo tienen mucha imaginación no las superan.

En 2006 Julia Simner y sus colegas examinaron a quinientas personas que nadie había elegido de antemano. La sinestesia resultó 88 veces más frecuente de lo que se creía. Mujeres y hombres la tenían más o menos por igual.

## Qué pasa en el cerebro

En 2002 pusieron en un escáner a personas que ven colores al oír palabras. Cuando escuchaban hablar, se activaba el área de la [corteza visual](/glossary/visual-cortex/) que trabaja con el color, aunque delante no había nada de color. Es como si la señal destinada a una zona llegara también a la vecina.

Por qué ocurre no está resuelto. Quizá quedan conexiones de más desde la infancia, cuando hay muchas más entre las áreas. O quizá las conexiones son normales, pero en la mayoría de la gente están frenadas.

## Letras de la puerta del refrigerador

La sinestesia se da en familias, así que la herencia cuenta. Pero los colores concretos pueden ser aprendidos. Nathan Witthoft y Jonathan Winawer encontraron once personas cuyos colores coincidían con un juego de letras magnéticas de su infancia. Más tarde se revisaron los colores de 6588 personas, y en al menos el 6% se reconocía el mismo juego.

Así que la tendencia es innata, y qué se une con qué puede depender de un juguete. En esto la sinestesia se parece a un recuerdo común, solo que llega por sí sola y no se borra.
