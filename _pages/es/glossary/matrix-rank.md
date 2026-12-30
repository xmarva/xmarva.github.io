---
layout: term
permalink: /es/glossary/matrix-rank/
term: matrix-rank
title: "Rango de una matriz"
aka: "Matrix rank, matriz de rango bajo"
seo_title: "Rango de una matriz explicado con recetas y con LoRA"
seo_description: "El rango dice cuántas filas de una tabla son distintas de verdad. Recetas en Python, qué hace una tabla de rango uno y por qué LoRA usa un rango bajo."
answer: "El rango de una matriz dice cuántas de sus filas son distintas de verdad. Una fila que se puede formar con las demás no aporta nada nuevo y no cuenta. Si el rango es menor que el tamaño de la tabla, en ella hay repeticiones, y se puede escribir de forma mucho más corta. En esto se apoya LoRA, una manera barata de enseñar algo nuevo a un modelo grande."
lessons:
  - url: /blog/2026/math-for-ml-02-matrix-multiplication/
    why: "El producto como suma de hojas de rango uno y cómo ahorra LoRA con ellas"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Cómo se sustituye una tabla grande por dos estrechas"
sources:
  - "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [svd, lora, matrix, matrix-multiplication]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-matrix-rank.png
og_image_alt: "Rango de una matriz explicado con recetas y con LoRA"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/matrix-rank.liquid %}

## Tres filas y una sola receta

Imagine una tabla donde cada fila dice cuánta harina, cuánta leche y cuántos huevos lleva un plato. La primera fila son panqueques para dos, la segunda son los mismos panqueques para cuatro, y la tercera, para seis.

Hay tres filas, pero una sola receta. Las otras dos son la primera multiplicada por 2 y por 3. El rango de esta tabla es 1.

```python
import numpy as np

recipes = np.array([[100, 50, 2],     # flour, milk, eggs for pancakes
                    [200, 100, 4],    # the same for twice as many guests
                    [300, 150, 6]])   # for three times as many
print("three portions of one recipe:", np.linalg.matrix_rank(recipes))

recipes[2] = [250, 0, 3]              # noodles, there is no milk in them
print("with a second dish:", np.linalg.matrix_rank(recipes))

recipes[1] = [0, 30, 3]               # an omelette
print("with a third dish:", np.linalg.matrix_rank(recipes))
```

<pre class="gl-out" markdown="0"><code>three portions of one recipe: 1
with a second dish: 2
with a third dish: 3</code></pre>

La primera línea de la salida (*three portions of one recipe*) es esa tabla. Después sustituimos la tercera fila por fideos, que no llevan leche. Ahora hay dos recetas distintas (*with a second dish*), y el rango es 2. Con una tortilla de huevo en lugar de la segunda fila (*with a third dish*) el rango sube a 3. No puede ser mayor, porque solo hay tres filas.

Las repeticiones pueden notarse menos. Si una fila es la suma de otras dos, tampoco aporta nada. El rango cuenta cuántas filas quedan si se tachan, una tras otra, las que se pueden formar con el resto. La misma cuenta para las columnas da siempre el mismo número.

## Qué le hace a una imagen una tabla de rango bajo

Una matriz puede [mover puntos](/glossary/matrix/). Si su rango es igual a su tamaño, cada punto va a un lugar propio, y el movimiento se puede deshacer.

Una tabla de dos filas con rango 1 aplasta toda la hoja en una sola recta. Muchos puntos caen en el mismo lugar, y ninguna otra tabla puede volver a separarlos. Una parte de la información se ha perdido para siempre.

## Cómo ahorra espacio un rango bajo

Tomemos una tabla de 768 × 768. Tiene 589 824 números. Si su rango es 8, se puede escribir como el producto de dos tablas estrechas, una de 768 × 8 y otra de 8 × 768. Juntas tienen 12 288 números, cerca del 2% de los originales.

$$W = A \, B$$

Aquí $$W$$ es la tabla grande, y $$A$$ y $$B$$ son las dos estrechas. Al [multiplicarlas](/glossary/matrix-multiplication/) se recupera la grande.

Los autores de [LoRA](/glossary/lora/) lo aprovecharon en 2021. Para enseñar algo nuevo a un modelo ya listo hay que corregir sus tablas. Supusieron que bastaría una corrección de rango bajo y entrenaron solo las dos tablas estrechas. En GPT-3 eso significaba entrenar miles de veces menos números que sus 175 000 millones de pesos, y la calidad quedó igual que con el entrenamiento común, o incluso mejor.

## Las tablas reales rara vez son exactas

En una tabla de números medidos siempre hay pequeñas desviaciones, así que formalmente su rango casi siempre es el mayor posible. Por eso se suele hacer otra pregunta. ¿Cuánto podemos acercarnos a la tabla con un rango bajo? La respuesta la da la [SVD](/glossary/svd/), que separa una tabla en piezas simples de rango uno, de la mayor a la menor.
