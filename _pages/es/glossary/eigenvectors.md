---
layout: term
permalink: /es/glossary/eigenvectors/
term: eigenvectors
title: "Vectores y valores propios"
aka: "Eigenvector, eigenvalue, autovector, autovalor"
seo_title: "Vectores y valores propios con el ejemplo de PageRank"
seo_description: "Un vector propio conserva su dirección cuando una matriz actúa sobre él, y el valor propio dice cuánto se estira. Con flechas y PageRank en Python."
answer: "Un vector propio de una matriz es una dirección que la matriz no gira. Todas las demás flechas cambian de dirección al multiplicarlas por ella, y esta solo se alarga o se acorta. El número que dice cuántas veces más larga queda se llama valor propio. Estas direcciones muestran el efecto principal de una tabla grande de números. La primera forma que tuvo Google de ordenar las páginas fue la búsqueda de un vector propio."
lessons:
  - url: /blog/2026/math-for-ml-03-eigenvectors-pca/
    why: "Cómo encontrarlos, por qué una matriz simétrica tiene un juego completo y qué muestran dentro de GPT-2"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Cómo gira y estira una matriz una imagen"
sources:
  - "Brin, S., & Page, L. (1998). [The anatomy of a large-scale hypertextual web search engine](https://doi.org/10.1016/S0169-7552%2898%2900110-X). Computer Networks and ISDN Systems, 30, 107–117."
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [matrix, pca, svd, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-eigenvectors.png
og_image_alt: "Vectores y valores propios con el ejemplo de PageRank"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/eigenvectors.liquid %}

## Flechas que no giran

Tomemos una tabla con las filas 2, 1 y 1, 2 y multipliquemos por ella tres flechas.

```python
import numpy as np

table = np.array([[2.0, 1.0],
                  [1.0, 2.0]])
for arrow in ([1, 0], [1, 1], [1, -1]):
    print(arrow, "->", (table @ arrow).tolist())

values, vectors = np.linalg.eigh(table)
print("eigenvalues ", values)
print("eigenvectors", vectors.T.round(2).tolist())
```

<pre class="gl-out" markdown="0"><code>[1, 0] -&gt; [2.0, 1.0]
[1, 1] -&gt; [3.0, 3.0]
[1, -1] -&gt; [1.0, -1.0]
eigenvalues  [1. 3.]
eigenvectors [[-0.71, 0.71], [0.71, 0.71]]</code></pre>

La flecha [1, 0] se convirtió en [2, 1], así que ahora mira a otro lado. La flecha [1, 1] pasó a ser [3, 3]. Es la misma dirección, y la flecha es tres veces más larga. La flecha [1, −1] no cambió en absoluto.

Por lo tanto, las dos últimas son vectores propios de esta tabla, con los valores propios 3 y 1. Más abajo el programa los encuentra solo: *eigenvalues* son los valores propios y *eigenvectors*, los vectores propios. Escribe cada dirección como una flecha de longitud 1, y por eso [1, 1] aparece como [0,71; 0,71]. La flecha [−0,71; 0,71] está en la misma recta que [1, −1].

Con una fórmula se escribe así.

$$A v = \lambda v$$

Aquí $$A$$ es la tabla, $$v$$ es el vector propio y $$\lambda$$ (lambda) es el valor propio. Multiplicar por toda la tabla da lo mismo que multiplicar por un solo número.

## El vector propio que ordenó la web

En 1998 Sergey Brin y Larry Page describieron el buscador Google. Tenían que decidir qué páginas son las más importantes. Su idea era que una página es importante si la enlazan páginas importantes. Parece un círculo vicioso, pero se puede calcular.

Imagine a muchos lectores que hacen clic en enlaces al azar. Tomemos un sitio diminuto de cuatro páginas y enviemos a los lectores de página en página 60 veces.

```python
import numpy as np

pages = ["home", "news", "shop", "contacts"]
links = {"home": ["news", "shop", "contacts"], "news": ["home", "shop"],
         "shop": ["home"], "contacts": ["home"]}

table = np.zeros((4, 4))
for start, ends in links.items():
    for end in ends:
        table[pages.index(end), pages.index(start)] = 1 / len(ends)

readers = np.array([0.25, 0.25, 0.25, 0.25])
for step in range(60):
    readers = table @ readers
print(dict(zip(pages, readers.round(3).tolist())))
print("one more step", (table @ readers).round(3).tolist())
```

<pre class="gl-out" markdown="0"><code>{'home': 0.462, 'news': 0.154, 'shop': 0.231, 'contacts': 0.154}
one more step [0.462, 0.154, 0.231, 0.154]</code></pre>

Las páginas se llaman *home* (inicio), *news* (noticias), *shop* (tienda) y *contacts* (contacto). Cada columna de la tabla dice adónde van los lectores de una página. Al principio hay una cuarta parte de los lectores en cada página. Después de 60 pasos el 46% está en la de inicio, el 23% en la tienda y un 15% en cada una de las otras dos.

Un paso más (*one more step*) no cambia nada. Es decir, la tabla multiplicada por este vector da el mismo vector. Es un vector propio con el valor propio 1, y sus números son la importancia de las páginas. En el PageRank real, los lectores a veces saltan además a una página al azar, para que nadie se quede atrapado en una página sin enlaces.

## Dónde aparecen en el aprendizaje automático

**En el análisis de datos.** El [análisis de componentes principales](/glossary/pca/) busca las direcciones en las que más se diferencian los datos. Son vectores propios de una tabla que dice cómo cambian juntos los rasgos.

**En el entrenamiento.** Si una señal se multiplica muchas veces por la misma tabla, la parte que sigue un vector propio con valor mayor que 1 crece en cada paso, y con valor menor que 1 se apaga. En 50 pasos, 1,1 se convierte en 117, y 0,9, en 0,005. Fue una de las razones por las que costaba tanto entrenar las primeras redes recurrentes, que leen un texto palabra por palabra con la misma tabla.

**En el estudio de los errores.** Los valores propios de la [hessiana](/glossary/hessian/) muestran cuán curvo es el valle por el que baja el entrenamiento, y con ellos se sabe qué paso es seguro.
