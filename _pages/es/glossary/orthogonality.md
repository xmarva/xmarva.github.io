---
layout: term
permalink: /es/glossary/orthogonality/
term: orthogonality
title: "Ortogonalidad"
aka: "Orthogonality, vectores ortogonales, direcciones perpendiculares"
seo_title: "Vectores ortogonales y para qué sirve un ángulo recto"
seo_description: "Dos vectores son ortogonales cuando forman un ángulo recto. Por qué las direcciones al azar en un espacio grande casi lo son, comprobado en Python."
answer: "Dos vectores son ortogonales cuando forman un ángulo recto, y entonces su producto escalar es cero. Eso significa que moverse a lo largo de uno no cambia nada a lo largo del otro. En una hoja de papel solo caben dos direcciones en ángulo recto entre sí, en una habitación caben tres, y en el espacio de un modelo de lenguaje, cientos. Las direcciones elegidas al azar en un espacio así también resultan casi ortogonales, y eso permite a la red guardar muchos significados a la vez."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "Por qué los vectores aleatorios forman un ángulo recto cuando hay muchas dimensiones"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Cómo se descompone cualquier tabla en giros y estiramientos"
sources:
  - "Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652)."
  - "Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). [Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120). ICLR 2014."
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
near: [dot-product, cosine-similarity, muon, curse-of-dimensionality]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-orthogonality.png
og_image_alt: "Vectores ortogonales y para qué sirve un ángulo recto"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/orthogonality.liquid %}

## Qué aporta un ángulo recto

Camine diez pasos hacia el norte y no se habrá movido nada hacia el este. El norte y el este son ortogonales, así que cada uno se puede cambiar sin tocar el otro.

Es fácil comprobarlo. Multiplique dos vectores por parejas y sume los productos, es decir, calcule su [producto escalar](/glossary/dot-product/). Si sale cero, los vectores son ortogonales. Por ejemplo, para [2, 1] y [−1, 2] obtenemos 2 · (−1) + 1 · 2 = 0.

Esto es útil cuando hay que guardar varios datos en un mismo vector. Si cada uno tiene su propia dirección y todas son ortogonales, los datos se pueden sumar y después leer por separado. El producto escalar con una de las direcciones devuelve solo su parte, y las demás dan cero.

## Direcciones al azar en un espacio grande

En el papel hay que dibujar con cuidado un ángulo recto. Veamos qué ocurre si las direcciones se eligen al azar y el vector tiene cada vez más números.

```python
import numpy as np

rng = np.random.default_rng(0)
for size in (2, 10, 100, 1000, 10000):
    a = rng.normal(size=(2000, size))
    b = rng.normal(size=(2000, size))
    lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    angles = np.degrees(np.arccos((a * b).sum(axis=1) / lengths))
    low, high = np.percentile(angles, [5, 95])
    print(f"numbers in a vector {size:6}   angles from {low:5.1f} to {high:5.1f}")
```

<pre class="gl-out" markdown="0"><code>numbers in a vector      2   angles from   8.7 to 172.1
numbers in a vector     10   angles from  57.6 to 120.8
numbers in a vector    100   angles from  81.0 to  99.1
numbers in a vector   1000   angles from  87.1 to  93.1
numbers in a vector  10000   angles from  89.1 to  91.0</code></pre>

Para cada tamaño (*numbers in a vector*, cuántos números tiene el vector) el programa toma 2000 parejas de vectores al azar y mide el ángulo entre ellos en grados. En cada fila hay dos límites, *from* y *to*, y entre ellos quedan nueve de cada diez parejas.

Con 2 números el ángulo puede ser casi cualquiera, de 9 a 172 grados. Con 1000, nueve de cada diez parejas están entre 87 y 93 grados, es decir, forman un ángulo casi recto.

La razón está en la suma. El producto escalar de dos vectores al azar se compone de muchos términos pequeños, unos positivos y otros negativos, que se anulan entre sí. Cuantos más términos hay, más cerca de cero queda el resultado en comparación con las longitudes de los vectores.

## Qué les da a las redes neuronales

En un espacio de 768 números puede haber exactamente 768 direcciones que formen ángulos rectos entre sí. Pero si se permite una pequeña desviación, de unos pocos grados, caben muchas más. En 2022 investigadores de Anthropic mostraron en redes pequeñas que estas lo aprovechan. Una red guarda en un vector más datos distintos que números hay en él, y acepta que se mezclen un poco. A esto se le llama superposición, y por eso un número suelto dentro de una red rara vez tiene un único significado claro.

Esto también explica por qué en algunos buscadores los textos sin relación reciben una similitud cercana a cero. Los vectores que no tienen nada en común son casi ortogonales.

## Tablas que solo giran

Una matriz cuyas columnas son ortogonales y tienen longitud 1 también se llama ortogonal. Gira o refleja una imagen y no cambia ni las longitudes ni los ángulos. Cuando una señal pasa por muchas capas, una tabla así ni la infla ni la deja apagarse, y por eso a veces se empieza a entrenar una red con pesos de este tipo. [Muon](/glossary/muon/), un método de entrenamiento, hace que sus pasos se parezcan a una tabla así.
