---
layout: term
permalink: /es/glossary/sparse-coding/
term: sparse-coding
title: "Codificación dispersa"
aka: "Sparse coding, código disperso"
seo_title: "Codificación dispersa, por qué callan las neuronas"
seo_description: "En la codificación dispersa solo unas pocas células de muchas están activas a la vez. Ahorra energía, separa los recuerdos y explica la corteza visual."
answer: "La codificación dispersa es una forma de guardar información en la que en cada momento está activa solo una pequeña parte de las células. Una imagen son unas pocas células activas, y otra imagen son otras pocas. Así se ahorra energía, y los distintos recuerdos se estorban menos. En la IA la misma idea ayuda a entender qué ocurre dentro de los modelos de lenguaje."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Por qué al cerebro le cuesta menos el silencio que la actividad"
sources:
  - "Olshausen, B. A., & Field, D. J. (1996). [Emergence of simple-cell receptive field properties by learning a sparse code for natural images](https://doi.org/10.1038/381607a0). Nature, 381(6583), 607–609."
  - "Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822(03)00135-0). Current Biology, 13(6), 493–497."
  - "Quiroga, R. Q., Reddy, L., Kreiman, G., et al. (2005). [Invariant visual representation by single neurons in the human brain](https://doi.org/10.1038/nature03687). Nature, 435(7045), 1102–1107."
near: [population-coding, visual-cortex, receptive-field, mixture-of-experts]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-sparse-coding.png
og_image_alt: "Codificación dispersa, por qué callan las neuronas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/sparse-coding.liquid %}

## Una letra de tres trazos

Mire el dibujo de arriba. En el conjunto hay 24 trazos, y la letra A necesita tres. Para otra letra harán falta otros. Si cada célula se ocupa de su propio trazo, casi todas callan casi siempre.

Hay dos extremos. Uno es una célula para cada objeto. Es sencillo, pero no alcanzarán las células para todo lo que hay en el mundo. El otro es que en cada momento esté activa la mitad. Así se puede guardar una cantidad enorme de patrones, pero se confunden entre sí, y sale caro.

```python
from math import comb

cells = 1000
print("active  patterns possible   cells shared by two patterns")
for active in (1, 20, 500):
    patterns = comb(cells, active)
    size = len(str(patterns)) - 1
    print(f"{active:5d}   about 10^{size:<3d}          {active * active / cells:g}")
```

<pre class="gl-out" markdown="0"><code>active  patterns possible   cells shared by two patterns
    1   about 10^3            0.001
   20   about 10^41           0.4
  500   about 10^299          250</code></pre>

*Active* es la cantidad de células activas; *patterns possible*, los patrones posibles; *cells shared by two patterns*, las células que comparten en promedio dos patrones. Tomemos mil células. Si hay una activa, solo habrá mil patrones distintos. Si hay veinte, ya son 10^41, un uno con 41 ceros, muchos más de los que hacen falta. Dos de esos patrones comparten en promedio menos de una célula, así que es difícil confundirlos. Con quinientas activas, dos patrones cualesquiera comparten 250.

## La cuenta de la luz

Un pulso es caro. En 2003 Peter Lennie calculó cuántas células de la corteza humana pueden trabajar a fondo a la vez con la energía que recibe. Le salió, quizá, menos del 1%. El cerebro simplemente no puede pagar un código denso.

## Trazos que el programa halló solo

En 1996 Bruno Olshausen y David Field dieron a un programa fotografías de la naturaleza cortadas en cuadrados pequeños. Tenía que describir cada cuadrado con la menor cantidad posible de detalles de un conjunto común, y elegir él mismo ese conjunto.

Le salieron trazos cortos, cada uno en su lugar y con su ángulo. Justo a esos trazos responden las células de la [corteza visual](/glossary/visual-cortex/) de gatos y monos. Nadie le había hablado al programa del cerebro. Resultó que es una buena manera de describir el mundo que vemos.

## La célula de Jennifer Aniston

En 2005 Rodrigo Quian Quiroga y sus colegas registraron células sueltas en personas que esperaban una operación de epilepsia. Una célula respondía a distintas fotografías de la actriz Jennifer Aniston y casi callaba ante imágenes de otras personas, animales y lugares.

Eso no significa que una sola célula la conozca. Allí hay millones, y dar con la única por azar habría sido un milagro. Lo más probable es que respondan a ella miles, y que cada una responda también a otra cosa.

## Dentro de los modelos de lenguaje

Los números que hay dentro de un modelo de lenguaje son densos, en cada uno se mezclan cientos de nociones. Para separarlas, los investigadores entrenan un autoencoder disperso, que describe el estado del modelo con unos pocos rasgos activos entre muchos miles. Entonces se ve que un rasgo representa el puente Golden Gate, y otro, errores en el código.
