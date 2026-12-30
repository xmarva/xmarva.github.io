---
layout: term
permalink: /es/glossary/predictive-coding/
term: predictive-coding
title: "Codificación predictiva"
aka: "Predictive coding, procesamiento predictivo"
seo_title: "Codificación predictiva, el cerebro avisa de lo inesperado"
seo_description: "La codificación predictiva es la idea de que el cerebro calcula lo que vendrá y transmite solo los errores. Un ejemplo con notas y qué muestran las pruebas."
answer: "La codificación predictiva es la idea de que el cerebro calcula por adelantado qué señales le van a llegar. Las áreas que procesan lo más complejo envían un pronóstico a las que reciben las señales, y estas devuelven solo lo que no coincidió con él, el error. Si todo va como se esperaba, casi no hay nada que transmitir. Por eso dejamos de notar el zumbido del refrigerador y notamos enseguida cuando se apaga. La idea es popular y explica muchas cosas, pero no está demostrado que todo el cerebro funcione así."
draw:
  label: "Tamaño del error transmitido en cuatro notas. La primera nota 110 hercios, la tercera, igual, 28, la séptima, igual, 2, y una nota distinta 219."
  rows:
    - { name: "1.ª nota", width: 50, text: "110" }
    - { name: "3.ª, igual", width: 13, text: "28", rest: true }
    - { name: "7.ª, igual", width: 1, text: "2", rest: true }
    - { name: "otra nota", width: 100, text: "219" }
  note: "Cuánto se apartó el pronóstico de la nota que sonó, en hercios, es decir, en vibraciones por segundo. Mientras la nota se repite, el error se apaga. Una nota inesperada lo vuelve a hacer grande."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Cómo se relaciona esta idea con el principio de energía libre y un ejemplo con cálculos"
sources:
  - "Rao, R. P. N., & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580). Nature Neuroscience, 2(1), 79–87."
  - "Walsh, K. S., McGovern, D. P., Clark, A., & O’Connell, R. G. (2020). [Evaluating the neurophysiological evidence for predictive processing as a model of perception](https://doi.org/10.1111/nyas.14321). Annals of the New York Academy of Sciences, 1464(1), 242–268."
near: [bayesian-brain, free-energy-principle, surprisal, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-predictive-coding.png
og_image_alt: "Codificación predictiva, el cerebro avisa de lo inesperado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una nota que se repite

Supongamos que el cerebro oye notas una tras otra. Antes de cada una hace un pronóstico de su altura, es decir, de lo grave o aguda que será. La altura se mide en hercios, y en el programa la nota *la* tiene 440 y la nota *mi*, más aguda, 660. Después lo compara con el sonido y transmite solo la diferencia. Luego el pronóstico se corrige en la mitad del error.

```python
notes = ["la"] * 7 + ["mi"] + ["la"] * 4                    # the same note over and over, and once another one
level = {"la": 440.0, "mi": 660.0}                          # their pitch in hertz
expected = 550.0                                            # at first the brain expects something in the middle

print("note  expected  error passed on")
for note in notes:
    error = level[note] - expected                          # only the difference goes further
    print(f"{note:4} {expected:9.0f}  {error:+5.0f}  {'#' * round(abs(error) / 10)}")
    expected += 0.5 * error                                 # and the expectation is corrected by half of it
```

<pre class="gl-out" markdown="0"><code>note  expected  error passed on
la         550   -110  ###########
la         495    -55  ######
la         468    -28  ###
la         454    -14  #
la         447     -7  #
la         443     -3  
la         442     -2  
mi         441   +219  ######################
la         550   -110  ###########
la         495    -55  ######
la         468    -28  ###
la         454    -14  #</code></pre>

En las columnas están la nota (*note*), lo que se esperaba (*expected*) y el error que se transmite (*error passed on*), que la fila de signos # muestra en forma de barra. Al principio el pronóstico está lejos, y el error es −110. Con cada *la* se reduce a la mitad, y en el séptimo solo se transmite −2. Después suena *mi*, y el error es de golpe +219. Tras él sorprende hasta el *la* de siempre, porque el pronóstico se ha desajustado.

Algo parecido se mide en las personas. Si se toca muchas veces un mismo sonido y después otro, unos 0,15 segundos más tarde aparece una onda adicional en la actividad eléctrica del cerebro. Se llama potencial de disparidad. Aparece incluso cuando la persona está leyendo y no presta atención a los sonidos.

## Para qué sirve

Transmitir solo lo inesperado ahorra esfuerzo. El video se comprime de forma parecida. El archivo de una película guarda enteros solo algunos fotogramas, y de los demás, lo que cambió respecto al anterior.

Además, un pronóstico ayuda donde la señal es mala. En un café ruidoso entendemos a un amigo porque completamos parte de las palabras.

## Cómo estaría construido en el cerebro

En 1999 Rajesh Rao y Dana Ballard describieron un modelo de la corteza visual, la parte del cerebro que procesa lo que vemos. Tiene varios niveles. Cada nivel predice lo que ocurre en el de abajo, y este envía hacia arriba el error. El modelo aprendió con fotografías, y en él aparecieron células artificiales parecidas a unas células de los animales que se conocían desde hacía tiempo y cuyo comportamiento nadie entendía bien. Respondían a una línea corta y callaban cuando la línea se alargaba. La explicación es sencilla. Una línea larga se predice fácilmente por sus partes vecinas, así que no hay error.

## La confianza en la señal

No todos los errores valen lo mismo. Con niebla los ojos son menos fiables, y a su error conviene darle menos peso. Ese peso se llama *precisión*. En esta teoría la atención es un aumento de la precisión. Cuando escuchamos con cuidado una voz, pesa más cada diferencia entre lo que esperábamos oír y lo que oímos.

Algunos científicos explican las alucinaciones por un fallo en esos pesos, cuando se cree más al pronóstico que a los sentidos. Los datos sobre esto son contradictorios.

## Qué muestran las pruebas

Que el cerebro espera unas cosas y se sorprende con otras está bien establecido. Que lo haga con células especiales para el pronóstico y otras para el error es menos seguro. En la corteza visual de los ratones se han hallado células que se comportan como las del error. En algunos experimentos con monos las respuestas a imágenes esperadas e inesperadas fueron casi iguales. Una revisión de 2020 concluyó que unos datos apoyan la idea y otros no.

Esta idea describe una manera en que podría funcionar el [cerebro bayesiano](/glossary/bayesian-brain/) y es una de las partes del [principio de energía libre](/glossary/free-energy-principle/).
