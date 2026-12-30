---
layout: term
permalink: /es/glossary/fmri/
term: fmri
title: "fMRI"
aka: "Resonancia magnética funcional, RMf, señal BOLD"
seo_title: "fMRI, cómo ve un escáner el trabajo del cerebro"
seo_description: "La fMRI muestra, por la sangre que les llega, qué partes del cerebro trabajan. Qué mide el escáner, por qué se retrasa cinco segundos y qué no puede decir."
answer: "La fMRI, o resonancia magnética funcional, permite ver qué partes del cerebro de una persona viva están más ocupadas de lo normal, sin cirugía y sin inyecciones. La persona está acostada en un escáner magnético y mira imágenes, escucha o resuelve problemas. Donde las células nerviosas trabajan más, llega más sangre fresca, y el escáner lo nota. Solo ve la sangre y no tiene acceso directo a los pensamientos ni a cada célula por separado. Por eso la imagen se retrasa unos cinco segundos y describe millones de células a la vez."
draw:
  label: "Fuerza de la señal de fMRI tras un sonido corto. En el momento del sonido es cero, a los 2 segundos 21 por ciento, a los 5 segundos la máxima, a los 8 segundos 51 por ciento."
  rows:
    - { name: "0 segundos", width: 0, text: "0%", rest: true }
    - { name: "2 segundos", width: 21, text: "21%", rest: true }
    - { name: "5 segundos", width: 100, text: "100%" }
    - { name: "8 segundos", width: 51, text: "51%", rest: true }
  note: "Qué fuerza tiene la señal después de un sonido corto, en porcentaje de la máxima. El sonido termina enseguida, y la respuesta de la sangre llega a su punto más alto a los cinco segundos."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "Mediciones de un cerebro durante dieciséis horas de cuentos y qué se puede saber por ellas"
sources:
  - "Ogawa, S., Lee, T. M., Kay, A. R., & Tank, D. W. (1990). [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). PNAS, 87(24), 9868–9872."
  - "Logothetis, N. K. (2008). [What we can do and what we cannot do with fMRI](https://doi.org/10.1038/nature06976). Nature, 453, 869–878."
near: [encoding-model, noise-ceiling, language-network, face-cells]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-fmri.png
og_image_alt: "fMRI, cómo ve un escáner el trabajo del cerebro"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué mide el escáner

Las células nerviosas necesitan oxígeno, y lo trae la sangre. Cuando una parte del cerebro trabaja más, sus vasos sanguíneos se ensanchan y llega incluso más sangre fresca de la necesaria. La sangre con oxígeno y la sangre sin él se comportan de forma algo distinta en un campo magnético fuerte. El escáner ve esa diferencia. La señal se llama BOLD, de *blood-oxygen-level dependent*, «dependiente del nivel de oxígeno en la sangre».

La mostraron por primera vez en ratas en 1990 Seiji Ogawa y sus colegas, y en 1992 tres grupos obtuvieron con este método sus primeras imágenes del cerebro humano en funcionamiento.

En una medición así el cerebro se divide en cubos pequeños, llamados vóxeles, por lo general de 2 a 3 milímetros de lado. En un cubo hay cientos de miles o millones de células nerviosas, y el escáner da un solo número para todas.

## Por qué la respuesta se retrasa

La sangre es lenta. Veamos qué registraría el escáner tras un sonido corto. El programa usa la fórmula habitual de la respuesta de la sangre y toma una imagen cada dos segundos, como un escáner real. La señal se dibuja con puntos, dos puntos y letras O, y cuanto más denso es el signo, más fuerte es la señal.

```python
import numpy as np

time = np.arange(0, 30, 2.0)                                   # the scanner takes a picture every 2 seconds
def blood(t):                                                  # how the flow of blood answers one short event
    return np.where(t > 0, t ** 5 * np.exp(-t) / 120 - t ** 15 * np.exp(-t) / 1.3e12 / 6, 0)

def show(name, events):
    signal = sum(blood(time - e) for e in events)
    print(f"{name:26}" + "".join(" .:oO@"[int(np.clip(s / 0.18 * 3, 0, 5))] * 3 for s in signal))

print(f"{'seconds':26}" + "".join(f"{int(t):<3}" for t in time))
show("one sound at 0", [0])
show("sounds at 0 and at 14", [0, 14])
show("sounds at 0 and at 3", [0, 3])
signal = blood(np.arange(0, 30, 0.1))
print(f"the answer is strongest {signal.argmax() * 0.1:.0f} seconds after the sound")
```

<pre class="gl-out" markdown="0"><code>seconds                   0  2  4  6  8  10 12 14 16 18 20 22 24 26 28 
one sound at 0                  ::::::...                              
sounds at 0 and at 14           ::::::...            ::::::...         
sounds at 0 and at 3            :::OOOOOO:::                           
the answer is strongest 5 seconds after the sound</code></pre>

En la línea de arriba están los segundos (*seconds*). Tras un sonido (*one sound at 0*) la señal se ve en la salida desde el cuarto segundo, porque antes es demasiado débil. Llega a su máximo en el quinto (*the answer is strongest 5 seconds after the sound*) y luego se apaga. Dos sonidos separados por 14 segundos (*sounds at 0 and at 14*) se pueden distinguir. Si entre ellos hay solo tres segundos (*sounds at 0 and at 3*), se funden en una sola respuesta larga.

Por eso en los experimentos se hacen pausas entre las imágenes, o se eligen los momentos de modo que una computadora pueda separar después las respuestas.

## Qué se puede saber así

- Qué lugares del cerebro responden a los rostros, al habla o al movimiento.
- En qué se diferencia el cerebro de una persona del promedio, por ejemplo antes de una operación, para que el cirujano no toque las zonas del habla.
- Qué está mirando u oyendo una persona, si una computadora estudió antes las mediciones de esa misma persona. Para eso se construye un [modelo de codificación](/glossary/encoding-model/).

## Qué no puede decir

**Una mancha de color no es el lugar de un sentimiento.** En las imágenes de fMRI las zonas más activas se pintan de color. Si una zona se activa cuando alguien tiene miedo, puede activarse también en otros diez casos. Por la mancha sola no se puede concluir que la persona tenga miedo.

**Una mancha no muestra la causa.** La zona puede participar en el trabajo o solo recibir sus resultados. Para saber si es necesaria, se estudia a pacientes con una lesión en ese lugar o se la desactiva por un momento, por ejemplo con impulsos magnéticos.

**El azar también dibuja manchas.** En un cerebro hay unos cien mil vóxeles, y en algunos la señal coincidirá con el experimento por casualidad. En 2009 Craig Bennett y sus colegas pusieron en un escáner un salmón muerto, le mostraron fotos de personas y hallaron en su cerebro vóxeles «activos». Cuando el cálculo tuvo en cuenta cuántos vóxeles se habían comprobado, la actividad desapareció.
