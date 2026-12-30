---
layout: term
permalink: /es/glossary/regularization/
term: regularization
title: "Regularización"
aka: "Regularization, penalización L1 y L2, ridge, lasso"
seo_title: "Regularización, o cómo evitar que se aprenda el ruido"
seo_description: "La regularización pone precio a la complejidad para que el modelo aprenda la regla y deje el ruido. L1 y L2 en Python con 40 pacientes y 30 mediciones."
answer: "La regularización es cualquier medida que impide que un modelo se ajuste demasiado a los datos de entrenamiento. Lo más común es sumar al error una penalización que crece con el tamaño de los pesos, los números que el modelo aprende. Así cada peso tiene un costo, y el modelo lo usa solo si de verdad ayuda. Con los ejemplos conocidos empeora un poco, y con los nuevos mejora mucho."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Qué impide que un modelo pequeño memorice su texto de entrenamiento"
sources:
  - "Tibshirani, R. (1996). [Regression shrinkage and selection via the lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). Journal of the Royal Statistical Society: Series B, 58(1), 267–288."
  - "Hoerl, A. E., & Kennard, R. W. (1970). [Ridge regression: biased estimation for nonorthogonal problems](https://doi.org/10.1080/00401706.1970.10488634). Technometrics, 12(1), 55–67."
near: [overfitting, dropout, adamw, label-smoothing]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-regularization.png
og_image_alt: "Regularización, o cómo evitar que se aprenda el ruido"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/regularization.liquid %}

## Un modelo que lo explica todo

Supongamos que los médicos tienen 30 mediciones de cada uno de 40 pacientes y quieren predecir cómo irá una enfermedad. Solo dos de las mediciones tienen que ver con ella. Las otras 28 son ruido. Pero entre 28 columnas con ruido siempre habrá alguna que, por casualidad, suba y baje junto con la respuesta en estas 40 personas. El modelo la toma por una regla. Eso es el [sobreajuste](/glossary/overfitting/).

```python
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge

rng = np.random.default_rng(0)
x = rng.normal(size=(40, 30))                       # 40 patients, 30 measurements
y = 4 * x[:, 0] - 3 * x[:, 1] + rng.normal(size=40)  # only two of them matter
new_x = rng.normal(size=(1000, 30))
new_y = 4 * new_x[:, 0] - 3 * new_x[:, 1] + rng.normal(size=1000)

for name, model in (("none", LinearRegression()), ("L2", Ridge(5)), ("L1", Lasso(0.2))):
    model.fit(x, y)
    seen = ((model.predict(x) - y) ** 2).mean()
    fresh = ((model.predict(new_x) - new_y) ** 2).mean()
    zeros = (model.coef_ == 0).sum()
    print(f"{name:5} error on seen {seen:.2f}   on new {fresh:.2f}   zero weights {zeros}")
```

<pre class="gl-out" markdown="0"><code>none  error on seen 0.07   on new 5.28   zero weights 0
L2    error on seen 0.62   on new 4.34   zero weights 0
L1    error on seen 0.83   on new 1.49   zero weights 23</code></pre>

*None* es sin penalización, *error on seen*, el error con los pacientes conocidos, *on new*, con los nuevos, y *zero weights*, cuántos pesos quedaron en cero.

Sin restricciones el error con los pacientes conocidos es 0,07, casi perfecto. Con mil nuevos es 5,28. Las propias respuestas llevan aquí un ruido que ningún modelo puede prever, y por él el error con pacientes nuevos no puede bajar mucho de 1. Por eso, un 0,07 ya indica que el modelo se ha aprendido el ruido de memoria.

## Dos tipos de penalización

**L2** suma al error los cuadrados de todos los pesos. Un solo peso muy grande sale caro, así que todos se encogen un poco. También se llama regresión *ridge*. En el ejemplo, el error con pacientes nuevos baja a 4,34.

**L1** suma los pesos sin su signo. Aquí hasta un peso diminuto cuesta algo, y el modelo renuncia a todo aquello de lo que puede prescindir. De los 30 pesos, 23 quedaron en cero exacto, y el error es 1,49, cerca del límite. El método se conoce como *lasso*, y Robert Tibshirani lo publicó en 1996.

$$\text{pérdida} = \text{error} + \lambda \sum_i \lvert w_i \rvert$$

Aquí $$w_i$$ son los pesos, y el número $$\lambda$$ fija el precio. Si es cero, no hay penalización. Si es demasiado grande, el modelo no se atreve a usar ni lo útil. Un buen valor se busca con ejemplos que no participaron en el entrenamiento.

L1 ganó aquí porque solo importaban dos de las 30 mediciones. Cuando todo importa un poco, suele ser mejor L2.

## Cómo se ve en las redes neuronales

En las redes la penalización L2 suele tomar la forma del [decaimiento de los pesos](/glossary/adamw/). En cada paso todos los pesos se reducen en una fracción diminuta, y solo siguen siendo grandes los que el entrenamiento apoya sin cesar.

Hay otros caminos hacia la misma meta. El [dropout](/glossary/dropout/) apaga neuronas al azar durante el entrenamiento. El [suavizado de etiquetas](/glossary/label-smoothing/) no deja que el modelo esté completamente seguro. También se puede detener el entrenamiento en cuanto empieza a crecer el error con ejemplos apartados, o mostrar cada imagen girada y recortada de distintas maneras.

El remedio más fiable son más datos. Una coincidencia casual que se mantiene en 40 pacientes se deshace con 40 000.
