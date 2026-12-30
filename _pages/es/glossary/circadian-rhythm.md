---
layout: term
permalink: /es/glossary/circadian-rhythm/
term: circadian-rhythm
title: "Ritmo circadiano"
aka: "Circadian rhythm, reloj biológico"
seo_title: "Ritmo circadiano, cómo funciona el reloj de una célula"
seo_description: "El ritmo circadiano es un ciclo de unas 24 horas que corre en cada célula. Un reloj de una sola proteína en Python, moscas con días de 19 horas y la luz."
answer: "El ritmo circadiano es un ciclo interno de unas 24 horas según el cual cambian el sueño, la temperatura, las hormonas y la atención. Lo produce el propio cuerpo, por eso sigue incluso en la oscuridad. Cada mañana la luz pone el reloj en hora. El reloj principal es un pequeño grupo de células del cerebro situado sobre el cruce de los nervios ópticos."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo funciona una célula nerviosa viva y qué dejan fuera los modelos"
sources:
  - "Konopka, R. J., & Benzer, S. (1971). [Clock mutants of Drosophila melanogaster](https://doi.org/10.1073/pnas.68.9.2112). PNAS, 68(9), 2112–2116."
  - "Czeisler, C. A., Duffy, J. F., Shanahan, T. L., et al. (1999). [Stability, precision, and near-24-hour period of the human circadian pacemaker](https://doi.org/10.1126/science.284.5423.2177). Science, 284(5423), 2177–2181."
  - "Berson, D. M., Dunn, F. A., & Takao, M. (2002). [Phototransduction by retinal ganglion cells that set the circadian clock](https://doi.org/10.1126/science.1067262). Science, 295(5557), 1070–1073."
  - "Panda, S., Sato, T. K., Castrucci, A. M., et al. (2002). [Melanopsin (Opn4) requirement for normal light-induced circadian phase shifting](https://doi.org/10.1126/science.1076848). Science, 298(5601), 2213–2216."
  - "Nobel Prize Outreach (2017). [The Nobel Prize in Physiology or Medicine 2017](https://www.nobelprize.org/prizes/medicine/2017/summary/)."
near: [rem-sleep, neural-oscillations, memory-consolidation, neuron]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-circadian-rhythm.png
og_image_alt: "Ritmo circadiano, cómo funciona el reloj de una célula"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/circadian-rhythm.liquid %}

## Una planta en un armario

En 1729 el astrónomo francés de Mairan notó que una mimosa abre las hojas de día y las pliega de noche. La puso en un armario oscuro. Las hojas siguieron abriéndose por la mañana y plegándose al anochecer, aunque no había sol.

Así que la planta tiene su propio reloj. El mismo reloj corre en las moscas, los ratones, las personas y hasta en algunas bacterias.

## Moscas con días de 19 horas

En 1971 Ronald Konopka y Seymour Benzer hallaron tres tipos inusuales de moscas de la fruta. En unas el día duraba 19 horas, en otras 28, y en las terceras no había ningún ritmo. En las tres estaba cambiado el mismo gen. Los científicos que después averiguaron cómo funciona, Jeffrey Hall, Michael Rosbash y Michael Young, recibieron el Premio Nobel en 2017.

## Un reloj de una sola proteína

Con las instrucciones de ese gen la célula fabrica una proteína. Cuando hay mucha, la proteína entra en el núcleo y prohíbe que se la siga fabricando. Su cantidad baja, la prohibición se levanta y todo vuelve a empezar.

Lo más importante es la demora. Entre la orden y su efecto pasan varias horas. Sin ella la cantidad simplemente se quedaría en un nivel.

```python
delay, step = 8.8, 0.1                                  # hours between the order to make the protein and its effect
protein = [0.2] * int(delay / step)

for _ in range(int(24 * 20 / step)):
    old = protein[-int(delay / step)]                   # how much protein there was at that time
    protein.append(protein[-1] + step * (1 / (1 + (old / 0.5) ** 8) - 0.3 * protein[-1]))

tail = protein[-int(24 * 6 / step):]
peaks = [i for i in range(1, len(tail) - 1) if tail[i - 1] < tail[i] >= tail[i + 1]]
print(f"from peak to peak: {(peaks[-1] - peaks[0]) * step / (len(peaks) - 1):.1f} hours")
for hour in range(0, 25, 3):
    print(f"{hour:2d} h", "#" * round(20 * tail[peaks[0] + int(hour / step)]))
```

<pre class="gl-out" markdown="0"><code>from peak to peak: 24.0 hours
 0 h ##############################################################
 3 h ###########################
 6 h ###########
 9 h ####
12 h ##
15 h #####
18 h #######################################
21 h ########################################################
24 h ##############################################################</code></pre>

*From peak to peak* es de pico a pico; *hours*, horas; el largo de cada barra muestra cuánta proteína hay. En este modelo una vuelta dura 24 horas. La demora y la velocidad con que se degrada la proteína se eligieron para que fuera así. En una célula real participan decenas de proteínas.

## Para qué hace falta la luz

En las personas el día interno dura en promedio 24 horas y 11 minutos. Se midió en 1999, cuando varias personas vivieron semanas en penumbra y sin relojes. Por eso cada uno tiene que corregir un poco su reloj todos los días, y lo que mejor lo hace es la luz.

En el ojo hay células especiales para eso. Solo miden cuánta claridad hay alrededor, sin formar una imagen. Algunas personas ciegas han perdido todas las células de la vista y conservan estas, y sus relojes siguen al sol.

La luz de la mañana adelanta el reloj, y la de la noche lo atrasa. Por eso una luz intensa a última hora de la noche dificulta dormirse. Tras un vuelo a través de varios husos horarios el reloj se corre más o menos una hora por día, así que acostumbrarse a una diferencia de siete horas lleva cerca de una semana.
