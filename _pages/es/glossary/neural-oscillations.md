---
layout: term
permalink: /es/glossary/neural-oscillations/
term: neural-oscillations
title: "Oscilaciones neuronales"
aka: "Neural oscillations, ondas cerebrales"
seo_title: "Oscilaciones neuronales, qué son las ondas cerebrales"
seo_description: "Las oscilaciones neuronales, u ondas cerebrales, aparecen cuando muchas células trabajan al mismo ritmo. Alfa, theta, delta y gamma, y un modelo en Python."
answer: "Las oscilaciones neuronales son ritmos que surgen cuando muchas células nerviosas se activan y callan juntas. También se llaman ondas cerebrales. Se pueden registrar con electrodos en la cabeza. Según la cantidad de ondas por segundo se dividen en delta, theta, alfa, beta y gamma. Cuando las células trabajan al mismo ritmo, sus señales llegan juntas y se oyen mejor."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Cómo un ritmo podría unir rasgos separados en una sola cosa"
sources:
  - "Buzsáki, G., & Draguhn, A. (2004). [Neuronal oscillations in cortical networks](https://doi.org/10.1126/science.1099745). Science, 304(5679), 1926–1929."
  - "Fries, P. (2015). [Rhythms for Cognition: Communication through Coherence](https://doi.org/10.1016/j.neuron.2015.09.034). Neuron, 88(1), 220–235."
  - "Ngo, H. V., Martinetz, T., Born, J., & Mölle, M. (2013). [Auditory closed-loop stimulation of the sleep slow oscillation enhances memory](https://doi.org/10.1016/j.neuron.2013.03.006). Neuron, 78(3), 545–553."
  - "Ingendoh, R. M., Posny, E. S., & Heine, A. (2023). [Binaural beats to entrain the brain? A systematic review of the effects of binaural beat stimulation on brain oscillatory activity, and the implications for psychological research and intervention](https://doi.org/10.1371/journal.pone.0286023). PloS One, 18(5), e0286023."
near: [eeg, binding-problem, memory-consolidation, selective-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-neural-oscillations.png
og_image_alt: "Oscilaciones neuronales, qué son las ondas cerebrales"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/neural-oscillations.liquid %}

## Cierre los ojos

En 1924 el psiquiatra alemán Hans Berger fue el primero en registrar la electricidad de un cerebro humano con electrodos en la cabeza. Lo publicó cinco años después, y al principio casi nadie le creyó.

Uno de sus hallazgos lo puede ver cualquiera que tenga un aparato de [EEG](/glossary/eeg/), que registra esa electricidad con electrodos. Cuando una persona cierra los ojos y se relaja, en la parte posterior de la cabeza aparecen ondas claras, unas diez por segundo. Cuando abre los ojos, desaparecen. Berger las llamó alfa, porque fueron las primeras.

| Ritmo | Ondas por segundo | Cuándo es fuerte |
|---|---|---|
| delta | 1–4 | sueño profundo |
| theta | 4–8 | somnolencia, memorizar, una rata que explora un lugar |
| alfa | 8–13 | ojos cerrados, calma |
| beta | 13–30 | al contener un movimiento, vigilia normal |
| gamma | más de 30 | trabajo de grupos pequeños de células |

Estos límites son un acuerdo entre científicos. En el propio cerebro no hay líneas nítidas.

## Por qué gritar a coro

Una sola señal apenas puede excitar a una célula. Tienen que llegar varias decenas casi a la vez. Veamos cuánto ayuda el ritmo. Cien células envían un pulso cada una. En el primer caso, en cualquier momento dentro de 25 milisegundos; en el segundo, todas más o menos al mismo tiempo.

```python
import numpy as np

rng = np.random.default_rng(0)
senders, window, needed = 100, 4, 25                # the receiver adds up what comes within 4 ms, and needs 25 pulses

def strongest(times):
    return max(((times >= t) & (times < t + window)).sum() for t in np.arange(-20, 45, 0.5))

scattered = [strongest(rng.uniform(0, 25, senders)) for _ in range(1000)]
together = [strongest(rng.normal(12, 3, senders)) for _ in range(1000)]
for name, peaks in (("each at its own time", scattered), ("in one rhythm", together)):
    print(f"{name:21s} at most {np.mean(peaks):4.1f} pulses at once, the receiver answers in {np.mean(np.array(peaks) >= needed):.0%} of cases")
```

<pre class="gl-out gl-told" markdown="0"><code>each at its own time  at most 23.2 pulses at once, the receiver answers in 24% of cases
in one rhythm         at most 51.9 pulses at once, the receiver answers in 100% of cases</code></pre>

*Each at its own time* significa cada una por su cuenta; *in one rhythm*, al mismo ritmo; después vienen la mayor cantidad de pulsos a la vez y la proporción de casos en que la célula receptora respondió. En los dos casos hay cien pulsos. Pero los dispersos alcanzan la fuerza necesaria en el 24% de los casos, y los que van a la par, siempre. Así que, al entrar en ritmo, un grupo de células puede hacerse oír sin gastar más energía. Según una hipótesis, así funciona la [atención](/glossary/selective-attention/). Las células que se ocupan de lo importante empiezan a trabajar más acompasadas.

## Causa o ruido

Se discute desde hace mucho. Un estadio también zumba, pero la gente no ha ido allí por el zumbido. ¿Y si las ondas cerebrales solo acompañan el trabajo de las células?

Hay argumentos a favor de su utilidad. En el sueño las ondas lentas van junto con la repetición de los recuerdos, y si se las refuerza con clics suaves al compás, por la mañana la gente recuerda mejor pares de palabras. Por otro lado, no está demostrado que las ondas gamma unan un color y una forma en un solo objeto; se cuenta en la página sobre el [problema de la integración](/glossary/binding-problem/).

## Sobre los aparatos que «afinan el cerebro»

Unos auriculares con «ondas alfa» y las aplicaciones con sonidos binaurales, un tono algo distinto en cada oído, prometen concentración y calma. Algunos estudios sí hallaron un beneficio, pero son pequeños y se contradicen, y una revisión de 2023 no pudo confirmar siquiera que esos sonidos cambien de forma fiable las ondas del cerebro. Las ondas alfa sí aparecen cuando estamos tranquilos. De ahí no se sigue que al crear las ondas creemos la calma.
