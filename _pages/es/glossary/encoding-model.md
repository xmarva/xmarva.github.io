---
layout: term
permalink: /es/glossary/encoding-model/
term: encoding-model
title: "Modelo de codificación"
aka: "Encoding model, modelo de codificación por vóxeles"
seo_title: "Modelo de codificación, predecir la respuesta del cerebro"
seo_description: "Un modelo de codificación predice cómo responderá cada punto del cerebro a un sonido, una imagen o un cuento. Cómo se entrena y se comprueba, con un ejemplo."
answer: "Un modelo de codificación es un programa que predice cómo responderá el cerebro a lo que una persona ve u oye. Recibe una descripción en números de un cuento o de una imagen y da la actividad esperada de cada punto del cerebro. Se entrena con horas de mediciones de una sola persona. Si predice bien la respuesta a un cuento nuevo, los números que recibió describen algo a lo que esa parte del cerebro reacciona de verdad."
draw:
  label: "Cuánto coincidió la predicción con la medición en tres puntos de un cerebro inventado. 0,65 en un punto que escucha el sonido, 0,60 en uno que responde a personas y lugares, −0,12 en uno ajeno al cuento."
  rows:
    - { name: "sonido", width: 65, text: "0,65" }
    - { name: "personas", width: 60, text: "0,60" }
    - { name: "ajeno", width: 0, text: "−0,12", rest: true }
  note: "Cuánto coincidió la predicción con una medición nueva en tres puntos de un cerebro inventado. 1 es la coincidencia completa, y los valores cercanos a 0, también los negativos, indican que no se pudo predecir nada."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "Un modelo de codificación basado en GPT-2 para una medición real del cerebro"
sources:
  - "Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). Nature, 452, 352–355."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532, 453–458."
  - "Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). Nature Neuroscience, 26, 858–866."
near: [fmri, noise-ceiling, language-network, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-encoding-model.png
og_image_alt: "Modelo de codificación, predecir la respuesta del cerebro"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se hace

Supongamos que una persona escuchó cuentos durante varias horas en un escáner de [fMRI](/glossary/fmri/). Sabemos qué oía en cada momento y cómo respondía cada punto de su cerebro. Un punto es aquí un cubo pequeño de 2 a 3 milímetros de lado, llamado vóxel.

1. **Describir el cuento con números.** Para cada momento se anota, por ejemplo, lo fuerte que suena la voz, cuántas palabras hay por segundo y de qué tratan.
2. **Hallar los pesos.** Para cada punto del cerebro una computadora averigua con qué fuerza responde a cada uno de esos números. Esa fuerza se llama peso.
3. **Comprobar con un cuento nuevo.** El modelo predice la respuesta a un cuento que no estuvo en el entrenamiento, y la predicción se compara con la medición.

El paso principal es el tercero. Un modelo con muchos números se puede ajustar a cualquier medición vieja, y solo una nueva muestra si aprendió algo.

## Un cerebro inventado

Inventemos tres puntos. El primero responde al sonido, el segundo a las personas y los lugares del cuento, y el tercero a nada. Añadimos mucho ruido, como en una medición real, y vemos si el modelo descubre a qué responde cada punto.

```python
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)
names = ["loudness", "words a second", "people", "food", "places"]
story = rng.normal(size=(600, 5))                      # what was in the story at 600 moments
truth = np.array([[2, 1, 0, 0, 0],                     # a point of the brain that listens to sound
                  [0, 0, 2, 0, 1],                     # one that answers to people and places
                  [0, 0, 0, 0, 0]])                    # one that has nothing to do with the story
brain = story @ truth.T + rng.normal(0, 3, (600, 3))   # its activity, with a lot of noise

model = Ridge(alpha=10).fit(story[:500], brain[:500])  # learn on 500 moments
guess = model.predict(story[500:])                     # and predict the other 100
for point in range(3):
    found = ", ".join(f"{n} {w:.1f}" for n, w in zip(names, model.coef_[point]) if abs(w) > 0.5) or "nothing"
    match = np.corrcoef(guess[:, point], brain[500:, point])[0, 1]
    print(f"point {point + 1}   match with the recording {match:5.2f}   answers to: {found}")
```

<pre class="gl-out gl-told" markdown="0"><code>point 1   match with the recording  0.65   answers to: loudness 2.0, words a second 1.1
point 2   match with the recording  0.60   answers to: people 1.7, places 1.0
point 3   match with the recording -0.12   answers to: nothing</code></pre>

Tras *answers to* («responde a») está lo que halló el modelo. En el primer punto (*point 1*) importan el volumen (*loudness*) y la velocidad del habla (*words a second*), con pesos de 2,0 y 1,1. Nosotros habíamos puesto 2 y 1. En el segundo halló personas (*people*) y lugares (*places*). En el tercero, nada (*nothing*), y su predicción no coincide en absoluto con la medición.

La coincidencia (*match with the recording*) se mide con la correlación, donde 1 es el acuerdo completo. Se queda en 0,65 aunque los pesos se hallaron casi con exactitud, porque nadie puede predecir el ruido. El valor más alto posible se llama [techo de ruido](/glossary/noise-ceiling/).

## Para qué sirve

**Para saber de qué se ocupa una parte del cerebro.** Se comparan varias descripciones del mismo cuento. Si el significado de las palabras predice un punto mejor que el volumen, ese punto tiene más que ver con el significado. Así hicieron en 2016 Alexander Huth y sus colegas un mapa en el que se ve en qué lugares de la corteza, la capa exterior del cerebro, hay respuesta a palabras sobre personas, números o lugares.

**Para comparar un cerebro con una red neuronal.** Los números de la descripción se pueden tomar del interior de un modelo de lenguaje, una red neuronal que aprendió a predecir la palabra siguiente de un texto. En nuestra lección los tomamos del modelo GPT-2, y predijeron las respuestas a un cuento mejor que la velocidad del habla.

**Para averiguar qué ve u oye una persona.** En 2008 Kendrick Kay y sus colegas predijeron la respuesta a cada una de 120 fotos nuevas y miraron qué predicción se parecía más a la medición. En uno de los dos participantes se halló la foto correcta en el 92% de los casos, en el otro en el 72%, y al azar habría sido el 0,8%.

## Qué no demuestra un modelo de codificación

Que los números de un modelo de lenguaje predigan bien el cerebro no demuestra que el cerebro funcione como ese modelo. Los dos pueden depender simplemente de lo mismo, por ejemplo del significado de las palabras o de la longitud de la oración. Por eso un buen estudio comprueba también descripciones sencillas y muestra qué les añade la complicada.

El modelo sirve para una persona. Para otra hay que volver a hacer las mediciones. En 2023 Jerry Tang y sus colegas reconstruyeron con un modelo así el sentido general de los cuentos que oía una persona. Ella podía impedirlo, por ejemplo si nombraba animales mentalmente.
