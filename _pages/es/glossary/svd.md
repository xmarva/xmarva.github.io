---
layout: term
permalink: /es/glossary/svd/
term: svd
title: "Descomposición en valores singulares"
aka: "SVD, singular value decomposition"
seo_title: "SVD, cómo descomponer una tabla de números"
seo_description: "La descomposición en valores singulares separa una tabla de números en tablas simples, de la más importante a la menos. Con una foto comprimida en Python."
answer: "La descomposición en valores singulares, o SVD, separa una tabla de números en una suma de tablas muy simples y las ordena por importancia. Si se conservan solo las más importantes, se obtiene una tabla casi igual que ocupa mucho menos. Así se comprimen imágenes y se encuentran parecidos ocultos en los datos. En aprendizaje automático, la misma idea de una tabla simple está detrás de LoRA, una forma barata de ajustar modelos grandes."
draw:
  label: "Cuánto espacio hace falta y qué tan bien se restaura la foto. 5 partes ocupan el 2% y dan un error de 20,7, 20 partes el 8% y 14,7, 50 partes el 20% y 11,2, 100 partes el 39% y 8,4."
  rows:
    - { name: "5 partes", width: 2, text: "2%" }
    - { name: "20 partes", width: 8, text: "8%" }
    - { name: "50 partes", width: 20, text: "20%" }
    - { name: "100 partes", width: 39, text: "39%", rest: true }
  note: "Una foto en blanco y negro es una tabla de 427 × 640 números, de 0 para el negro a 255 para el blanco. Las barras muestran qué proporción de los números originales hay que guardar. El brillo de un punto difiere del verdadero, de media, en 20,7 con 5 partes, en 11,2 con 50 y en 8,4 con 100."
lessons:
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Qué hace una matriz, con imágenes, y cómo sustituye LoRA una tabla grande por dos estrechas"
sources:
  - "Eckart, C., & Young, G. (1936). [The approximation of one matrix by another of lower rank](https://doi.org/10.1007/BF02288367). Psychometrika, 1(3), 211–218."
  - "Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., & Harshman, R. (1990). [Indexing by latent semantic analysis](https://doi.org/10.1002/%28SICI%291097-4571%28199009%2941:6%3C391::AID-ASI1%3E3.0.CO;2-9). Journal of the American Society for Information Science, 41(6), 391–407."
near: [lora, embedding, fine-tuning, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-svd.png
og_image_alt: "SVD, cómo descomponer una tabla de números"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una tabla simple

Tomemos una columna de números y una fila y multipliquemos cada número de la columna por cada número de la fila. Sale una tabla. Por ejemplo, la columna 1, 2, 3 y la fila 1, 10 dan esta.

| | 1 | 10 |
|---|---|---|
| **1** | 1 | 10 |
| **2** | 2 | 20 |
| **3** | 3 | 30 |

Tiene seis números, pero basta con guardar cinco, la columna y la fila. Para una tabla de 1000 × 1000 serían 2000 en lugar de un millón. A una tabla así se la llama tabla de rango uno.

Una tabla cualquiera no se puede escribir de este modo. Pero toda tabla es una suma de varias de estas tablas simples, y la SVD las encuentra.

$$A = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \dots$$

Aquí $$A$$ es la tabla. La columna $$u_1$$ y la fila $$v_1^\top$$ dan la primera tabla simple cuando cada número de una se multiplica por cada número de la otra, como en el ejemplo de arriba. Las calcula la SVD y son distintas de las columnas y filas de la propia $$A$$. El signo $$\top$$ indica que los números se escriben en fila.

El número $$\sigma_1$$ (sigma) muestra cuánto pesa esa parte. Estos números se llaman valores singulares. Van del mayor al menor.

## Una tabla de tres filas

Descompongamos una tabla de tres filas y dos columnas, con 3 y 1 en la primera fila, 1 y 3 en la segunda, 0 y 2 en la tercera.

```python
import numpy as np

matrix = np.array([[3.0, 1.0], [1.0, 3.0], [0.0, 2.0]])
turn, stretch, second_turn = np.linalg.svd(matrix, full_matrices=False)
print("stretches", stretch.round(2))
print("put together again")
print((turn @ np.diag(stretch) @ second_turn).round(2))
print("only the larger stretch is left")
print((stretch[0] * np.outer(turn[:, 0], second_turn[0])).round(2))
```

<pre class="gl-out" markdown="0"><code>stretches [4.28 2.38]
put together again
[[3. 1.]
 [1. 3.]
 [0. 2.]]
only the larger stretch is left
[[1.5  2.08]
 [1.76 2.45]
 [0.95 1.32]]</code></pre>

La tabla se ha descompuesto en dos partes con los pesos 4,28 y 2,38, que están en la línea *stretches*, «estiramientos». Juntas (*put together again*, «unidas de nuevo») dan exactamente la tabla original.

Al final de la salida queda solo la primera parte (*only the larger stretch is left*, «solo queda el estiramiento mayor»). Los números se parecen a los originales, pero las diferencias se notan. En la primera fila, en lugar de 3 y 1, hay 1,5 y 2,08. Dos números de seis se desvían en uno o más, es decir, se ha quitado demasiado, y para esta tabla hacen falta las dos partes.

La palabra «estiramientos» viene de la geometría. Una tabla también puede mover puntos. Las coordenadas de un punto se multiplican por ella y sale un punto nuevo. La SVD muestra que todo movimiento así se puede componer con un giro, un estiramiento en dos direcciones y otro giro. Los valores singulares dicen cuántas veces se estira cada dirección. Hay una imagen de esto en nuestro [artículo sobre LoRA](/blog/2024/lora-algorithm-for-llms/#what-a-matrix-does).

## Una foto

Los datos reales rara vez son aleatorios. Los puntos vecinos de una foto se parecen, y las filas se repiten en parte. Por eso las primeras partes de la descomposición contienen la mayor parte de la imagen.

```python
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)  # a palace, in shades of grey
u, s, v = np.linalg.svd(photo, full_matrices=False)
print("numbers in the photo", photo.size)

for rank in (5, 20, 50, 100, len(s)):
    copy = u[:, :rank] * s[:rank] @ v[:rank]
    numbers = rank * (sum(photo.shape) + 1)
    error = np.abs(photo - copy).mean()
    print(f"parts {rank:3}   numbers {numbers / photo.size:4.0%}   mean error {error:4.1f}")
```

<pre class="gl-out" markdown="0"><code>numbers in the photo 273280
parts   5   numbers   2%   mean error 20.7
parts  20   numbers   8%   mean error 14.7
parts  50   numbers  20%   mean error 11.2
parts 100   numbers  39%   mean error  8.4
parts 427   numbers 167%   mean error  0.0</code></pre>

Tomamos la foto de un palacio chino. Tiene 273 280 puntos, y cada uno es un número de 0 a 255. *Parts* es cuántas tablas simples se conservaron, *numbers*, qué proporción de los números originales hay que guardar, y *mean error*, en cuánto difiere de media el brillo de un punto del verdadero.

Con 50 partes de 427 basta una quinta parte de los números, y el brillo de un punto se desvía 11 de media. Las 427 partes restauran la foto con exactitud, pero ocupan más que la propia foto, un 167%. Por eso la SVD solo conviene cuando se puede prescindir de la mayoría de las partes.

En 1936 Carl Eckart y Gale Young demostraron que no hay una forma mejor. Si se permite cierta cantidad de tablas simples, el menor error (la suma de los cuadrados de las diferencias) lo dan las primeras partes de la SVD.

## Dónde se usa

**En LoRA.** Para enseñar algo nuevo a un modelo grande hay que corregir sus grandes tablas de números. Los autores de [LoRA](/glossary/lora/) supusieron que basta con una corrección simple, una suma de unas pocas tablas de rango uno. Esa corrección se guarda como dos tablas estrechas, y las encuentra el entrenamiento, ya sin SVD.

**En la búsqueda.** En 1990 Scott Deerwester y sus colegas hicieron una tabla con palabras en las filas y documentos en las columnas y le aplicaron la SVD. Las palabras que aparecen en documentos parecidos recibieron listas cortas de números parecidas, y se podía encontrar un documento que no tenía ninguna de las palabras de la consulta. Es un antecesor de los [embeddings](/glossary/embedding/) actuales.

**En el análisis de datos.** El análisis de componentes principales, que halla en qué se diferencian más los datos, suele calcularse con la SVD.
