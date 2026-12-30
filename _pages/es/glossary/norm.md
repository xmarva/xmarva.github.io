---
layout: term
permalink: /es/glossary/norm/
term: norm
title: "Norma de un vector"
aka: "Norm, longitud de un vector, norma L1, norma L2"
seo_title: "Norma de un vector, la diferencia entre L1 y L2"
seo_description: "La norma dice cuán largo es un vector. Cómo miden L1, L2 y el máximo un mismo vector, por qué L1 lleva a ceros y dónde se usan al entrenar redes."
answer: "La norma de un vector es su longitud, un solo número que dice cuán grande es toda la lista. Se puede medir de varias maneras. L2 es la línea recta de siempre entre dos puntos. L1 suma todos los números sin su signo, como un paseo por las calles de una ciudad. En el aprendizaje automático las normas mantienen pequeños los pesos de una red e impiden que el entrenamiento dé un paso demasiado grande."
lessons:
  - url: /blog/2026/math-for-ml-01-dot-products/
    why: "Qué le pasa a la atención cuando las consultas y las claves se vuelven demasiado largas"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo se limita la longitud del gradiente mientras se entrena un modelo"
sources:
  - "Boyd, S., & Vandenberghe, L. (2018). [Introduction to applied linear algebra](https://web.stanford.edu/~boyd/vmls/). Cambridge University Press."
  - "Pascanu, R., Mikolov, T., & Bengio, Y. (2012). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML 2013."
near: [vector, regularization, gradient-clipping, rmsnorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-norm.png
og_image_alt: "Norma de un vector, la diferencia entre L1 y L2"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/norm.liquid %}

## Tres maneras de medir un camino

Usted está en una ciudad de calles rectas. Un amigo vive 3 cuadras al este y 4 al sur. Como vector es [3, −4]. El signo menos está porque en el mapa el sur queda abajo.

¿Está lejos? A pie se va por las calles, 3 + 4 = 7 cuadras. Es la norma **L1**. Un pájaro vuela en línea recta, y por el teorema de Pitágoras su camino es $$\sqrt{3^2 + 4^2} = 5$$. Es la norma **L2**, y a ella se refiere la gente cuando habla de la longitud de un vector. La tercera manera toma solo el mayor de los números sin su signo, aquí 4. Se llama norma del máximo.

$$\|x\|_1 = \sum_i \lvert x_i \rvert \qquad \|x\|_2 = \sqrt{\sum_i x_i^2}$$

Aquí $$x_i$$ son los números del vector, y $$\sum$$ significa que los recorremos todos y los sumamos.

```python
import numpy as np

walk = np.array([3, -4])
print("L1 ", np.abs(walk).sum())
print("L2 ", np.sqrt((walk ** 2).sum()))
print("max", np.abs(walk).max())

even = np.array([1.0, 1, 1, 1])
single = np.array([2.0, 0, 0, 0])
for name, vector in (("even", even), ("single", single)):
    print(name, "L1", np.abs(vector).sum(), "L2", np.linalg.norm(vector))
```

<pre class="gl-out" markdown="0"><code>L1  7
L2  5.0
max 4
even L1 4.0 L2 2.0
single L1 2.0 L2 2.0</code></pre>

Las tres primeras líneas de la salida son ese camino. Las dos últimas comparan dos vectores de cuatro números. *Even* («parejo») tiene cuatro unos, y *single* («único») tiene un 2 y tres ceros. Para L2 miden lo mismo. Para L1 el parejo es el doble de largo.

## Qué cambia con esta diferencia

Una red aprende cambiando sus pesos, los números por los que multiplica lo que recibe. Al entrenarla se suele querer que sigan siendo pequeños, porque así es menos probable que aprenda de memoria detalles casuales. Para eso se suma la norma de los pesos al error que el entrenamiento reduce. A esto se le llama [regularización](/glossary/regularization/).

Si la norma es L1, conviene tener unos pocos pesos grandes y muchos ceros exactos, como el vector *single*. Los números que no hacen falta desaparecen, y se ve qué usa de verdad el modelo. Si se suma el cuadrado de L2, los pesos grandes cuestan muchísimo y los pequeños casi nada. Entonces los pesos quedan pequeños y parejos, pero rara vez son cero exacto.

## Dónde más se usan las normas

**Para que el entrenamiento no se rompa.** El [gradiente](/glossary/gradient/) dice cómo cambiar los pesos en el paso siguiente. A veces se vuelve enorme de repente, y un solo paso así puede estropear una red. Por eso se mide su norma L2 y, si supera un límite, se acorta todo el vector sin cambiar su dirección. Es el [recorte del gradiente](/glossary/gradient-clipping/).

**Para comparar direcciones.** Si un vector se divide entre su norma, su longitud pasa a ser 1 y solo queda la dirección. Después, el [producto escalar](/glossary/dot-product/) de dos vectores así muestra solo el ángulo entre ellos. En los buscadores los vectores suelen guardarse de esta forma.

**Dentro de un transformer.** [RMSNorm](/glossary/rmsnorm/) divide el vector de cada token entre el tamaño medio de sus números, que se obtiene de la norma L2, y así los números no crecen de capa en capa.
