---
layout: term
permalink: /es/glossary/eeg/
term: eeg
title: "EEG"
aka: "Electroencefalografía"
seo_title: "Qué muestra un EEG y cómo se leen las ondas cerebrales"
seo_description: "Un EEG registra la electricidad del cerebro con electrodos en la cabeza. Cómo se halla una respuesta mínima entre el ruido y qué dice del sueño y la epilepsia."
answer: "Un EEG, o electroencefalograma, es un registro de la actividad eléctrica del cerebro hecho con electrodos sobre la cabeza. No necesita operación y sigue los cambios con una precisión de milésimas de segundo. A cambio, solo indica de forma aproximada en qué lugar del cerebro ocurren."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "Cómo se usan los registros del cerebro para buscar la conciencia"
sources:
  - "Berger, H. (1929). [Über das Elektrenkephalogramm des Menschen](https://doi.org/10.1007/BF01797193). Archiv für Psychiatrie und Nervenkrankheiten, 87(1), 527–570."
  - "Kutas, M., & Hillyard, S. A. (1980). [Reading senseless sentences: brain potentials reflect semantic incongruity](https://doi.org/10.1126/science.7350657). Science, 207(4427), 203–205."
near: [neural-oscillations, fmri, rem-sleep, law-of-large-numbers]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-eeg.png
og_image_alt: "Qué muestra un EEG y cómo se leen las ondas cerebrales"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/eeg.liquid %}

## Qué captan los electrodos

Una sola célula nerviosa es demasiado débil para que se la oiga a través del cráneo. Pero en la corteza hay millones de células grandes, una junto a otra, como los árboles de un bosque. Cuando muchas reciben señales al mismo tiempo, sus corrientes débiles se suman. Esa suma llega a la piel de la cabeza.

Se mide en microvoltios, que son millonésimas de voltio. Una pila común da 1,5 voltios, es decir, decenas de miles de veces más. Por eso la señal se amplifica, y se pide a la persona que no parpadee ni apriete los dientes. La electricidad de los músculos de la cara es mucho más fuerte que la del cerebro.

El primer EEG humano lo registró el psiquiatra alemán Hans Berger en 1924. Durante cinco años dudó de si aquello era de verdad el cerebro, y no publicó el resultado hasta 1929.

## Ondas que cambian con nuestro estado

Berger notó que, cuando una persona cierra los ojos y se relaja, en la parte de atrás de la cabeza aparece una onda regular, de unas diez oscilaciones por segundo. Al abrir los ojos se apaga. Se llama ritmo alfa, y es el más conocido de los [ritmos del cerebro](/glossary/neural-oscillations/).

En el sueño profundo las ondas se vuelven lentas y altas. En el [sueño REM](/glossary/rem-sleep/) son casi como las de una persona despierta. En una crisis epiléptica miles de células se activan a la vez, y aparecen picos agudos. Por eso el EEG sirve para diagnosticar la epilepsia y distinguir las fases del sueño.

## Cómo se encuentra una respuesta pequeña

Supongamos que queremos saber cómo responde el cerebro a un pitido. Esa respuesta es varias veces más débil que todo lo demás que pasa en el cerebro. Así que el pitido se repite muchas veces y los registros se promedian. Hagamos un modelo en el que la respuesta verdadera tiene su pico a los 300 milisegundos.

```python
import numpy as np

rng = np.random.default_rng(2)
time = np.arange(0, 600, 2)                                     # milliseconds after a beep
answer = 5 * np.exp(-((time - 300) / 60) ** 2)                  # what the brain really does: a wave of 5 microvolts at 300 ms

def record():
    """One recording: the answer drowns in the other activity of the brain, which is four times stronger."""
    noise = np.convolve(rng.normal(size=len(time) + 40), np.ones(20) / 20 ** 0.5, "same")[20:-20]
    return answer + 20 * noise

for repeats in (1, 10, 100, 1000):
    mean = np.mean([record() for _ in range(repeats)], axis=0)
    peak = time[mean.argmax()]
    rest = mean[time < 150].std()
    print(f"{repeats:4d} beeps: highest point at {peak:3d} ms, noise {rest:4.1f} microvolts")
```

<pre class="gl-out" markdown="0"><code>   1 beeps: highest point at 408 ms, noise 11.8 microvolts
  10 beeps: highest point at 342 ms, noise  4.9 microvolts
 100 beeps: highest point at 328 ms, noise  1.1 microvolts
1000 beeps: highest point at 304 ms, noise  0.5 microvolts</code></pre>

*Beeps* es cuántas veces sonó el pitido; *highest point at*, dónde quedó el punto más alto; *noise*, cuánto ruido queda, en microvoltios. En un solo registro el punto más alto es casual. Tras cien pitidos el ruido es diez veces más débil, y tras mil el pico aparece a los 304 milisegundos, casi en su sitio. La misma ley funciona en las encuestas y al lanzar una moneda, y se llama [ley de los grandes números](/glossary/law-of-large-numbers/).

## Qué se supo de esta manera

En 1980 Marta Kutas y Steven Hillyard dieron a leer frases con un final extraño, como «Untó el pan caliente con calcetines». Unos 400 milisegundos después de la palabra extraña aparecía una onda que con una palabra normal apenas se nota. La persona aún no ha tenido tiempo de sorprenderse en voz alta, pero el cerebro ya lo ha notado.

## Qué no puede hacer un EEG

Con un EEG es difícil decir dónde nació exactamente la señal. El cráneo la difumina, y un electrodo oye un área grande a la vez. Para las preguntas sobre el lugar es mejor la [resonancia magnética funcional](/glossary/fmri/), aunque es cientos de veces más lenta.

Un EEG tampoco lee pensamientos. Muestra que una persona duerme, que ha oído un sonido o que tiene una crisis. En qué piensa exactamente no se ve en él.
