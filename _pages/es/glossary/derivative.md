---
layout: term
permalink: /es/glossary/derivative/
term: derivative
title: "Derivada"
aka: "Derivative, ritmo de cambio, pendiente de una curva"
seo_title: "Qué es una derivada, con un cuadrado que crece y Python"
seo_description: "Una derivada dice con qué rapidez cambia una cantidad cuando otra se mueve un poco. Con el área de un cuadrado, Python y el entrenamiento de redes."
answer: "Una derivada dice con qué rapidez cambia una cantidad cuando otra se mueve un poco. La velocidad de un auto es la derivada de la distancia, porque dice cuántos kilómetros se añaden en cada hora. En una gráfica, la derivada es la pendiente de la curva en un punto. Las redes neuronales aprenden con derivadas. Muestran si el error crecerá o bajará cuando uno de los números de la red, llamados pesos, se haga un poco mayor."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo sabe un modelo hacia dónde cambiar sus pesos"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [gradient, chain-rule, gradient-descent, hessian]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-derivative.png
og_image_alt: "Qué es una derivada, con un cuadrado que crece y Python"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/derivative.liquid %}

## Un cuadrado que crece

Tomemos un cuadrado de 3 centímetros de lado. Su área es 9. Alarguemos un poco el lado y veamos cuánto crece el área por cada unidad añadida.

```python
def area(side):
    return side ** 2

side = 3
for step in (1, 0.1, 0.01, 0.0001, 1e-16):
    speed = (area(side + step) - area(side)) / step
    print(f"step {step:<7}  growth of the area for each unit of the side {speed:.4f}")
```

<pre class="gl-out" markdown="0"><code>step 1        growth of the area for each unit of the side 7.0000
step 0.1      growth of the area for each unit of the side 6.1000
step 0.01     growth of the area for each unit of the side 6.0100
step 0.0001   growth of the area for each unit of the side 6.0001
step 1e-16    growth of the area for each unit of the side 0.0000</code></pre>

*Step* es el paso, es decir, cuánto se alarga el lado. A la derecha está el crecimiento del área por cada unidad de lado añadida. Si el lado crece un centímetro entero, el área pasa a ser 16, o sea 7 más. Con un paso de 0,1 sale 6,1, y con 0,01 sale 6,01. Los números se acercan cada vez más a 6, y 6 es la derivada del área cuando el lado mide 3.

Hay una regla para cualquier lado. Si el área es $$x^2$$, su derivada es $$2x$$. Se ve bien si se dibuja un cuadrado. Al agrandarlo un poco se añade una franja fina a lo largo de dos de sus lados, y cada franja mide $$x$$ de largo.

La definición escribe lo mismo en una línea.

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

Aquí $$f$$ es la cantidad que observamos, por ejemplo el área, $$x$$ es aquello de lo que depende, por ejemplo el lado, $$h$$ es el paso, y $$\lim$$ significa el número al que se acerca la fracción cuando el paso se hace cada vez más pequeño.

## Por qué la última línea es cero

El paso de la última línea de la salida, `1e-16`, es 0,0000000000000001. Según la regla, la respuesta debería estar aún más cerca de 6, pero el programa mostró 0. Una computadora guarda solo unas 16 cifras de un número, así que 3 más un paso tan diminuto se guarda como 3 exacto. El área no ha cambiado, y la diferencia es cero.

Por eso las redes grandes no buscan las derivadas con pasos pequeños. Usan reglas exactas, una para cada operación, y las unen. A esto se le llama [retropropagación](/glossary/backpropagation/).

## Qué dicen el signo y el tamaño

Si la derivada es positiva, la cantidad crece cuando nos movemos a la derecha. Si es negativa, la cantidad baja. Si es cero, el terreno es plano en ese punto, y eso pasa en el fondo de un valle, en la cima de una colina y también en una [silla de montar](/glossary/saddle-point/).

A una red le basta con eso para aprender. Su error depende de cada peso. Si la derivada para un peso es positiva, un peso mayor da un error mayor, así que hay que reducirlo. Si es negativa, hay que aumentarlo. Cuanto mayor es la derivada, sin contar el signo, más importa ese peso en este momento.

## Cuando hay muchos pesos

Una red tiene millones de pesos, y para cada uno hay una derivada. Cada una se halla como si todos los demás pesos estuvieran quietos, y se llama derivada parcial. Todas juntas forman una lista, el [gradiente](/glossary/gradient/). Y cuando las funciones se aplican una tras otra, sus derivadas se multiplican según la [regla de la cadena](/glossary/chain-rule/).
