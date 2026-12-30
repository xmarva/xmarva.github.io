---
layout: term
permalink: /es/glossary/data-leakage/
term: data-leakage
title: "Fuga de datos"
aka: "Data leakage, filtración de datos en aprendizaje automático"
seo_title: "Fuga de datos, cuando el modelo ya vio las respuestas"
seo_description: "La fuga de datos ocurre cuando algo de la prueba entra en el entrenamiento y la nota sale demasiado alta. Cómo pasa, cómo notarla, cómo evitarla y código."
answer: "La fuga de datos en el aprendizaje automático es un error en el que un modelo aprende de algo que no tendrá en el trabajo real, casi siempre de las preguntas o respuestas de su propia prueba. En la prueba el resultado sale excelente, y en el trabajo real el modelo falla. Se parece a un examen cuyas preguntas se repartieron la víspera. Es fácil no notarla, porque nada se rompe y los números solo mejoran. La protección principal es apartar la prueba antes de empezar a trabajar con los datos."
draw:
  label: "Proporción de aciertos con datos en los que no hay nada que aprender. Con fuga 88%, sin ella 52%."
  rows:
    - { name: "con fuga", width: 88, text: "88%", rest: true }
    - { name: "sin fuga", width: 52, text: "52%" }
  note: "Un programa distingue «enfermos» de «sanos» por números aleatorios, aunque el diagnóstico se decidió lanzando una moneda. Un error en el orden de los pasos da un 88% de aciertos. Al corregirlo queda un 52%, más o menos como al azar."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Cómo dividir pares de oraciones para que la prueba no repita el entrenamiento"
sources:
  - "Kapoor, S., & Narayanan, A. (2022). [Leakage and the reproducibility crisis in ML-based science](https://arxiv.org/abs/2207.07048). Patterns, 2023."
near: [paired-bootstrap, f1, fine-tuning, noise-ceiling]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-data-leakage.png
og_image_alt: "Fuga de datos, cuando el modelo ya vio las respuestas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo entran las respuestas en el entrenamiento

Para saber lo bien que funciona un modelo, se le esconde una parte de los datos y se usa como prueba. La fuga empieza cuando esa parte no está escondida del todo.

**Repeticiones.** Una misma foto u oración está en el entrenamiento y en la prueba. En nuestro curso había pares de oraciones en inglés y en ruso. Cuando se dividieron al azar, en el 57% de los pares apartados para la prueba al menos una oración estaba también en la parte de entrenamiento.

**La misma persona en los dos lados.** Si diez radiografías de un paciente se reparten entre el entrenamiento y la prueba, el modelo puede reconocer al paciente, y nosotros creeremos que reconoce la enfermedad.

**Una pista del futuro.** El modelo tiene que predecir si un cliente se irá, y en una columna de la tabla está la fecha en que se canceló el contrato. En el trabajo real esa fecha no se conoce de antemano.

**Preparar todos los datos a la vez.** La prueba se apartó demasiado tarde. Para entonces ya se habían usado todos los datos para elegir las columnas útiles o para calcular la media con que se rellenan los huecos.

## Un 88% de aciertos con datos aleatorios

El último caso es el más difícil de notar, así que veámoslo en un programa. Hay 100 pacientes, cada uno con 5000 mediciones, y todas son números aleatorios. Quién está enfermo se decidió lanzando una moneda. Aquí no hay nada que aprender, y una comprobación honesta debe dar cerca del 50%.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
wrong, right = [], []
for _ in range(20):
    x = rng.normal(size=(100, 5000))                # 100 patients, 5,000 random measurements
    y = rng.integers(0, 2, 100)                     # sick or healthy, decided by a coin
    best = SelectKBest(f_classif, k=20).fit(x, y)   # the choice has already seen every answer
    wrong.append(cross_val_score(LogisticRegression(), best.transform(x), y, cv=5).mean())
    honest = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())      # chooses anew without the test part
    right.append(cross_val_score(honest, x, y, cv=5).mean())
print(f"measurements chosen on all the patients    right answers {np.mean(wrong):.0%}")
print(f"chosen without looking at the test part    right answers {np.mean(right):.0%}")
```

<pre class="gl-out" markdown="0"><code>measurements chosen on all the patients    right answers 88%
chosen without looking at the test part    right answers 52%</code></pre>

La primera línea de la salida corresponde a las mediciones elegidas con todos los pacientes (*measurements chosen on all the patients*). Entre 5000 mediciones tomamos las 20 que mejor se relacionan con el diagnóstico, y después comprobamos el modelo como siempre, con pacientes que no estuvieron en su entrenamiento. Los aciertos (*right answers*) son el 88%, en promedio de 20 repeticiones del experimento. Entre miles de mediciones aleatorias siempre hay algunas que por casualidad son más altas o más bajas en los enfermos que en los sanos. Elegimos justo esas, y los pacientes de la prueba participaron en la elección.

La segunda línea corresponde a las mediciones elegidas sin mirar la parte de prueba (*chosen without looking at the test part*). El modelo se comprueba cinco veces, cada vez con otros pacientes, y las 20 mediciones se eligen de nuevo en cada una sin mirar a esos pacientes. Queda el 52%, más o menos como al azar.

## Con qué frecuencia ocurre la fuga de datos

En 2022 Sayash Kapoor y Arvind Narayanan, de la Universidad de Princeton, reunieron revisiones de 17 campos de la ciencia, desde la medicina hasta la ciencia política. En su artículo de 2023 contaron 294 trabajos con fuga (329 en el borrador de 2022), y en algunos casos las conclusiones eran por eso demasiado optimistas.

Los modelos de lenguaje tienen su propia variante. Se entrenan con textos de internet, y allí están también las preguntas de pruebas conocidas con sus respuestas. Eso se llama contaminación de la prueba. Por eso una nota alta en una prueba pública dice menos que una nota alta en una prueba con preguntas recientes.

## Cómo evitar la fuga de datos

1. Aparte primero la prueba, y después limpie los datos, elija columnas y calcule medias.
2. Busque repeticiones entre las partes, exactas y casi exactas.
3. Divida los datos por personas, documentos o tiendas, de modo que todo lo que pertenece a una misma persona, a un documento o a una tienda quede en la misma parte.
4. Si los datos siguen un orden en el tiempo, entrene con los datos más antiguos y compruebe con los más recientes.
5. Si el resultado es sospechosamente bueno, mire en qué columna se apoya el modelo.
