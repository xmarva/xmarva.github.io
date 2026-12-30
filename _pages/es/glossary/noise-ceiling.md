---
layout: term
permalink: /es/glossary/noise-ceiling/
term: noise-ceiling
title: "Techo de ruido"
aka: "Noise ceiling, límite de lo predecible"
seo_title: "Techo de ruido, el mejor resultado que permiten los datos"
seo_description: "El techo de ruido es el mejor resultado que puede alcanzar cualquier modelo con datos ruidosos. Cómo se estima repitiendo la medición, para qué sirve y código."
answer: "El techo de ruido es el mejor resultado que podría alcanzar incluso un modelo perfecto con los datos que hay. En las mediciones siempre hay errores aleatorios, y nadie puede predecirlos. Un escáner del cerebro, por ejemplo, da cada vez una imagen un poco distinta, aunque la persona escuche el mismo cuento. Para hallar el techo se repite la medición y se mira cuánto coinciden las repeticiones entre sí. Sin él no se puede saber si el resultado de un modelo es flojo o casi el mejor posible."
draw:
  label: "La mayor correlación posible con la medición del cerebro. Con una escucha, 0,45; con dos, 0,58; con diez, 0,84."
  rows:
    - { name: "1 vez", width: 45, text: "0,45", rest: true }
    - { name: "2 veces", width: 58, text: "0,58", rest: true }
    - { name: "10 veces", width: 84, text: "0,84" }
  note: "Un ejemplo inventado, en el que el ruido es dos veces más fuerte que la señal. Cuánto podría acercarse un modelo perfecto a una medición ruidosa del cerebro si la persona escuchó el cuento una vez, dos o diez. La coincidencia completa sería 1. Cuantas más repeticiones se promedian, menos ruido queda y más alto es el techo."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "El techo de ruido de cada punto del cerebro en mediciones reales"
sources:
  - "Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016). [Measuring the performance of neural models](https://doi.org/10.3389/fncom.2016.00010). Frontiers in Computational Neuroscience, 10, 10."
near: [encoding-model, fmri, data-leakage, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-noise-ceiling.png
og_image_alt: "Techo de ruido, el mejor resultado que permiten los datos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un ejemplo con notas escolares

Supongamos que dos maestros corrigen las mismas redacciones y solo están de acuerdo a grandes rasgos. Hacemos un programa que también pone notas y lo comparamos con el primer maestro. Si ni siquiera el segundo maestro coincide en todo con el primero, sería raro exigírselo al programa. El acuerdo entre los dos maestros indica más o menos qué se puede esperar.

## Cómo se calcula el techo

El acuerdo se mide con la correlación. Es un número que vale 1 cuando dos series de números suben y bajan exactamente igual, y 0 cuando no tienen nada en común.

1. Se mide lo mismo muchas veces. Por ejemplo, una persona escucha diez veces un cuento dentro del escáner.
2. Las repeticiones se dividen en dos mitades, y cada una se promedia.
3. Se calcula la correlación $$r$$ entre las dos mitades.
4. El techo es la raíz cuadrada de esa correlación.

$$\text{techo} = \sqrt{r}$$

¿Por qué una raíz? En cada mitad hay ruido, así que las mitades difieren por dos causas, el ruido de una y el ruido de la otra. Un modelo perfecto no tiene ruido propio, solo lo tiene la medición. Por eso coincide con una medición mejor de lo que coinciden dos mediciones entre sí. El cálculo exacto da la raíz cuadrada.

Si al final el modelo se compara con la media de todas las repeticiones, $$r$$ se corrige antes con la fórmula de Spearman-Brown. Esa fórmula dice cuánto más fiable es la media cuando se promedian más repeticiones.

## Comprobemos la fórmula del techo

Inventemos una señal que es igual cada vez y añadámosle un ruido dos veces más fuerte que ella. Aquí conocemos la señal sin ruido y podemos ver si la fórmula es correcta.

```python
import numpy as np

rng = np.random.default_rng(0)
signal = rng.normal(size=100_000)                          # what the brain does every time in the same way
def record(repeats):                                       # the mean of several recordings with noise
    return signal + rng.normal(0, 2, (repeats, len(signal))).mean(0)
corr = lambda a, b: np.corrcoef(a, b)[0, 1]

for repeats in (1, 2, 10):
    halves = corr(record(repeats), record(repeats))        # two recordings of the same thing
    print(f"{repeats:2} repeats   two recordings agree {halves:.2f}   ceiling {halves ** 0.5:.2f}"
          f"   a perfect model gets {corr(signal, record(repeats)):.2f}")
```

<pre class="gl-out gl-told" markdown="0"><code> 1 repeats   two recordings agree 0.20   ceiling 0.45   a perfect model gets 0.45
 2 repeats   two recordings agree 0.33   ceiling 0.58   a perfect model gets 0.58
10 repeats   two recordings agree 0.71   ceiling 0.84   a perfect model gets 0.85</code></pre>

En cada línea están el número de repeticiones (*repeats*), la correlación de dos mediciones, cada una promediada sobre ese número de repeticiones (*two recordings agree*), el techo según la fórmula (*ceiling*) y la correlación de un modelo perfecto, es decir, de la propia señal, con la medición ruidosa (*a perfect model gets*). Con una repetición el modelo perfecto llega solo a 0,45, aunque no se equivocó en nada. El techo, calculado solo con las dos mediciones, dio el mismo número. Con la media de diez repeticiones el techo sube a 0,84. El modelo perfecto obtuvo allí 0,85, porque el techo es una estimación y puede desviarse un poco.

## Para qué sirve el techo de ruido

Supongamos que un modelo predice la respuesta de una pequeña zona del cerebro con una correlación de 0,3. Si el techo allí es 0,35, el modelo ya predice casi todo lo que se puede predecir. Si el techo es 0,9, le queda mucho por mejorar.

En nuestra lección sobre la actividad del cerebro el techo se calculó para 81 mil pequeños volúmenes del cerebro, llamados vóxeles. En la mitad de ellos no pasaba de 0,34. Por eso los resultados de los modelos se promediaron solo en los vóxeles donde el techo pasa de 0,5.

El techo de ruido también sirve fuera del estudio del cerebro. Si las personas que etiquetaron los datos para una red neuronal, es decir, que anotaron las respuestas correctas, coinciden entre sí en el 90% de los casos, un modelo que coincide con una de ellas en el 89% ya es más o menos tan bueno como otra persona. Es difícil subir mucho más mientras las propias etiquetas no sean más exactas.

El techo depende de los datos, y se puede subir midiendo con más cuidado o más veces.
