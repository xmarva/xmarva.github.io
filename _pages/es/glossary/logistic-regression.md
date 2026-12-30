---
layout: term
permalink: /es/glossary/logistic-regression/
term: logistic-regression
title: "Regresión logística"
aka: "Logistic regression, modelo logit, clasificación binaria"
seo_title: "Regresión logística, de las horas de estudio al sí o no"
seo_description: "La regresión logística responde preguntas de sí o no con una probabilidad. Doce estudiantes y un examen en Python, la frontera y su lugar en las redes."
answer: "La regresión logística responde preguntas con dos respuestas posibles, por ejemplo, si un correo es spam o si un estudiante aprobará. Multiplica cada entrada por un número, su peso, suma los productos y luego dobla el resultado para que quede entre 0 y 1. Ese número se lee como una probabilidad. El modelo es pequeño, claro y robusto, así que sigue siendo lo primero que se prueba."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Una respuesta de sí o no para cada pareja de imagen y texto"
sources:
  - "Berkson, J. (1944). [Application of the logistic function to bio-assay](https://doi.org/10.2307/2280041). Journal of the American Statistical Association, 39(227), 357–365."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [sigmoid, logit, cross-entropy, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-logistic-regression.png
og_image_alt: "Regresión logística, de las horas de estudio al sí o no"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/logistic-regression.liquid %}

## ¿Aprobará el estudiante?

Doce estudiantes se prepararon para un examen durante distintas horas. Unos aprobaron y otros no. Queremos saber qué probabilidad tiene quien se ha preparado cinco horas.

Una recta no sirve. A quien estudió 20 horas le daría una probabilidad de más del 100%, y a quien no estudió nada, una negativa. Por eso la recta se usa solo para calcular una puntuación, y luego la puntuación se convierte en probabilidad con la [sigmoide](/glossary/sigmoid/).

$$p = \frac{1}{1 + e^{-(w x + b)}}$$

Aquí $$x$$ es la cantidad de horas, $$w$$ es el peso, $$b$$ es una constante y $$p$$ es la probabilidad de aprobar.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# hours of preparation and whether the exam was passed
hours = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7]).reshape(-1, 1)
passed = np.array([0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1])

model = LogisticRegression(C=1000).fit(hours, passed)
weight, start = model.coef_[0, 0], model.intercept_[0]
print(f"score = {weight:.2f} * hours - {-start:.2f}")
print(f"half and half at {-start / weight:.1f} hours")
for h in (1, 3, 5):
    print(f"hours {h}   score {weight * h + start:5.2f}   chance {model.predict_proba([[h]])[0, 1]:.0%}")
```

<pre class="gl-out" markdown="0"><code>score = 1.38 * hours - 4.51
half and half at 3.3 hours
hours 1   score -3.13   chance 4%
hours 3   score -0.37   chance 41%
hours 5   score  2.39   chance 92%</code></pre>

*Score* es la puntuación, *half and half*, el lugar donde las dos respuestas son igual de probables, y *chance*, la probabilidad. Tras una hora es del 4%, tras tres, del 41%, y tras cinco, del 92%. La puntuación es cero en 3,3 horas, y allí la probabilidad es exactamente la mitad. Es la frontera. A un lado el modelo responde «no» y al otro, «sí».

## Qué significa el peso

El peso 1,38 dice cuánto crece la puntuación con cada hora. La puntuación es el [logit](/glossary/logit/), el logaritmo de la razón entre la probabilidad de aprobar y la de no aprobar. Con cada hora esa razón se multiplica por $$e^{1{,}38}$$, es decir, por casi cuatro. Los médicos leen sus modelos igual, por ejemplo, para decir cuántas veces multiplica el tabaco la razón de probabilidades de una enfermedad.

## Cómo aprende

Para cada estudiante el modelo da una probabilidad, y la pérdida mira qué probabilidad recibió lo que ocurrió de verdad. Si el modelo prometió un 92% y el estudiante aprobó, la penalización es pequeña. Si no aprobó, es grande. Es la [entropía cruzada](/glossary/cross-entropy/). Su forma es [convexa](/glossary/convexity/), así que el entrenamiento siempre llega a la misma respuesta.

Hay un detalle importante. Si las horas separaran perfectamente a los estudiantes, el peso crecería sin fin, porque una curva cada vez más empinada sería siempre un poco mejor. Por eso casi siempre se añade una pequeña penalización por los pesos grandes, la [regularización](/glossary/regularization/).

## Su lugar en las redes grandes

La última capa de una red que responde sí o no es una regresión logística. La única diferencia es que en lugar de horas recibe rasgos que la red ha encontrado por sí misma. Cuando hay muchas respuestas posibles, la sigmoide se sustituye por [softmax](/glossary/softmax/). Un modelo de lenguaje lo hace en cada paso, y sus respuestas posibles son todas las palabras y trozos de palabras que conoce.
