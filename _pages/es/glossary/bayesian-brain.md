---
layout: term
permalink: /es/glossary/bayesian-brain/
term: bayesian-brain
title: "Cerebro bayesiano"
aka: "Bayesian brain, hipótesis del cerebro bayesiano"
seo_title: "Cerebro bayesiano, por qué vemos lo que esperamos"
seo_description: "El cerebro bayesiano es la idea de que percibir une lo que dicen los sentidos con lo que esperábamos. Cómo se unen, qué muestran los experimentos y código."
answer: "El cerebro bayesiano es la idea de que vemos el mundo uniendo dos cosas, lo que informan los sentidos y lo que esperábamos ver. Si la imagen es clara, nos fiamos de los ojos. Si está oscuro o hay niebla, se impone lo esperado, y entonces es fácil tomar un abrigo en una silla por una persona. La idea lleva el nombre de Thomas Bayes, un matemático del siglo XVIII cuya regla muestra cómo unir las dos cosas correctamente. En muchos experimentos las personas se comportan de forma cercana a esa regla, aunque no en todos."
draw:
  label: "Cuánto conviene fiarse de los ojos según la luz. De día 94 por ciento, al anochecer 50, a oscuras 10."
  rows:
    - { name: "de día", width: 94, text: "94%" }
    - { name: "al anochecer", width: 50, text: "50%" }
    - { name: "a oscuras", width: 10, text: "10%", rest: true }
  note: "Cuánto se fía de sus ojos un observador imaginario que sigue la regla de Bayes cuando calcula la altura de un escalón. El resto corresponde a lo que sabe de los escalones en general. Los números son del programa de abajo."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Siete experimentos e ilusiones explicados por una sola regla"
sources:
  - "Ernst, M. O., & Banks, M. S. (2002). [Humans integrate visual and haptic information in a statistically optimal fashion](https://doi.org/10.1038/415429a). Nature, 415, 429–433."
  - "Weiss, Y., Simoncelli, E. P., & Adelson, E. H. (2002). [Motion illusions as optimal percepts](https://doi.org/10.1038/nn858). Nature Neuroscience, 5(6), 598–604."
  - "Xiang, Y., Graeber, T., Enke, B., & Gershman, S. J. (2021). [Confidence and central tendency in perceptual judgment](https://doi.org/10.3758/s13414-021-02300-6). Attention, Perception, & Psychophysics, 83(7), 3024–3034."
near: [prior, predictive-coding, free-energy-principle, surprisal]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bayesian-brain.png
og_image_alt: "Cerebro bayesiano, por qué vemos lo que esperamos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un escalón en la oscuridad

Usted sube una escalera. Los escalones suelen medir unos 17 centímetros de alto, y el cuerpo ya cuenta con esa altura. Uno de ellos es distinto, y los ojos dicen 23. ¿A quién creer?

Depende de la luz. De día los ojos casi no se equivocan. A oscuras pueden equivocarse en varios centímetros, y entonces es más sensato fiarse de la experiencia. La mejor manera de unir las dos cosas la da la regla de Bayes.

$$\text{lo visto} = w \cdot \text{ojos} + (1 - w) \cdot \text{lo esperado}$$

Aquí $$w$$ es la confianza en los ojos, de 0 a 1. Es mayor cuanto menos se equivocan los ojos en comparación con lo que varían los escalones entre sí.

```python
import numpy as np

heights = np.arange(5, 40, 0.1)                                  # possible heights of a step, in centimetres
bell = lambda middle, width: np.exp(-(heights - middle) ** 2 / (2 * width ** 2))
usual = bell(17, 2)                                              # what steps are usually like

print("light     eyes say  seen as  trust in eyes")
for light, blur in (("daylight", 0.5), ("dusk", 2), ("dark", 6)):
    belief = usual * bell(23, blur)                              # expectation times what the eyes say
    seen = (heights * belief).sum() / belief.sum()
    print(f"{light:8}  {23:8}  {seen:7.1f}  {(seen - 17) / (23 - 17):13.0%}")
```

<pre class="gl-out" markdown="0"><code>light     eyes say  seen as  trust in eyes
daylight        23     22.6            94%
dusk            23     20.0            50%
dark            23     17.6            10%</code></pre>

En las columnas están la luz (*light*), lo que dicen los ojos (*eyes say*), lo que al final vemos (*seen as*) y la confianza en los ojos (*trust in eyes*). De día (*daylight*) el escalón parece medir 22,6 centímetros, casi lo que dicen los ojos. Al anochecer (*dusk*) parece medir 20, justo en el medio. A oscuras (*dark*) parece medir 17,6, casi un escalón normal, y lo más probable es que la persona tropiece.

## Qué se ve en las personas

**Una mirada breve.** En un experimento se mostraron a 300 personas puntos en una pantalla, se les dijo cuántos solía haber y se les preguntó cuántos había en ese momento. Cuando los puntos se mostraban durante una décima de segundo, las respuestas se acercaban al número habitual mucho más que cuando se mostraban durante dos segundos. Así fue en el 93% de las personas cuyas respuestas se pudieron describir con la regla.

**Una imagen débil.** Las cosas que apenas se distinguen del fondo parecen moverse más despacio que las que se ven con claridad. Una explicación es que la mayoría de las cosas que nos rodean están quietas o se mueven despacio, y cuando la imagen es mala, el cerebro se inclina hacia lo lento.

**Vista y tacto.** En 2002 Marc Ernst y Martin Banks pidieron a unas personas que calcularan la altura de un bloque con los ojos y los dedos a la vez. Cuando la imagen se empeoraba a propósito, empezaban a fiarse más de los dedos, y casi exactamente en la medida que pide la regla.

## Las ilusiones como respuestas correctas

En la década de 1860 Hermann von Helmholtz escribió que vemos lo que normalmente habría causado las señales que reciben los ojos. Una ilusión aparece cuando la causa normal no está. Presione con suavidad la esquina exterior de un ojo cerrado y aparecerá una mancha de luz junto a la nariz. Normalmente una señal así viene de una luz que está del lado de la nariz, y el cerebro da su respuesta habitual.

## Qué se discute

- El cerebro puede comportarse como si usara la regla de Bayes sin calcular ninguna probabilidad. Una pelota vuela siguiendo una parábola y no resuelve ecuaciones.
- Eligiendo una expectativa adecuada se puede explicar casi cualquier resultado a posteriori. Por eso los experimentos más convincentes son aquellos en los que la expectativa se midió o se fijó antes.
- Las personas no siempre siguen la regla. En el experimento de los puntos sus respuestas variaban más de lo que ella predice.

Lo que esperamos antes de mirar se llama [expectativa previa](/glossary/prior/). Cómo podría el cerebro unir lo esperado y lo visto, comparando pronósticos con señales, se cuenta en la página de la [codificación predictiva](/glossary/predictive-coding/).
