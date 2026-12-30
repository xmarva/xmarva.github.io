---
layout: term
permalink: /es/glossary/convexity/
term: convexity
title: "Convexidad"
aka: "Convexity, función convexa, optimización convexa"
seo_title: "Funciones convexas y por qué es fácil bajar por un cuenco"
seo_description: "Una función convexa tiene forma de cuenco y un solo fondo, así que toda bajada lleva a él. Una prueba con un hilo en Python y el caso de las redes."
answer: "Una función convexa tiene forma de cuenco. Si se unen dos puntos cualesquiera con un hilo recto, el hilo nunca pasa por debajo de la curva. Un cuenco así tiene un solo fondo, por eso una bajada desde cualquier lugar termina en la mejor respuesta posible. Los modelos sencillos, como la regresión lineal y la logística, tienen un error convexo. El de las redes neuronales no lo es, y eso hace más difícil prever su entrenamiento."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo baja un modelo cuando su error tiene muchos valles"
sources:
  - "Boyd, S., & Vandenberghe, L. (2004). [Convex optimization](https://web.stanford.edu/~boyd/cvxbook/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [local-minimum, linear-regression, gradient-descent, saddle-point]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-convexity.png
og_image_alt: "Funciones convexas y por qué es fácil bajar por un cuenco"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/convexity.liquid %}

## La prueba del hilo

Dibuje una curva, elija dos puntos en ella y tienda un hilo entre los dos. En un cuenco el hilo queda en el aire por encima de la curva, estén donde estén sus extremos. Si hay una colina en alguna parte, los extremos se pueden elegir de modo que la colina atraviese el hilo.

Esa es la definición de convexidad. Basta con comparar la mitad del hilo con la curva que hay debajo. El programa lo hace con cuatro funciones y 10 000 parejas de puntos al azar para cada una.

```python
import math
import random

functions = {
    "square": lambda x: x ** 2,
    "distance to zero": lambda x: abs(x),
    "exponent": lambda x: math.exp(x),
    "two valleys": lambda x: x ** 4 - 3 * x ** 2 + x,
}
random.seed(0)
for name, f in functions.items():
    broken = 0
    for _ in range(10000):
        a, b = random.uniform(-2, 2), random.uniform(-2, 2)
        if f((a + b) / 2) > (f(a) + f(b)) / 2 + 1e-9:
            broken += 1
    print(f"{name:17} the middle is above the string {broken / 10000:.0%}")
```

<pre class="gl-out" markdown="0"><code>square            the middle is above the string 0%
distance to zero  the middle is above the string 0%
exponent          the middle is above the string 0%
two valleys       the middle is above the string 48%</code></pre>

A la derecha está la proporción de casos en que la curva quedó por encima de la mitad del hilo (*the middle is above the string*). El cuadrado de un número (*square*), la distancia a cero (*distance to zero*) y la exponencial (*exponent*) no rompieron la regla ni una vez. La última función (*two valleys*, «dos valles») tiene una colina entre dos valles, y en el 48% de los casos la curva quedó por encima del hilo.

## Por qué es útil un cuenco

En un cuenco no hay fondos falsos. Si usted está en un lugar desde el que todos los caminos suben, es el lugar más bajo de todos. Por eso la respuesta no depende de dónde empezó la búsqueda, y dos personas con los mismos datos obtendrán el mismo modelo.

También se puede demostrar cuántos pasos llevará la búsqueda y parar cuando la respuesta sea lo bastante exacta. Por eso los problemas de finanzas, logística e ingeniería se escriben a menudo de modo que resulten convexos.

La [regresión lineal](/glossary/linear-regression/) y la [regresión logística](/glossary/logistic-regression/) tienen un error de este tipo. Es una de las razones por las que se siguen usando mucho, aunque haya modelos más potentes.

## Por qué las redes son distintas

Tome una red con dos neuronas en una capa intermedia e intercámbielas junto con todas sus conexiones. La red hace exactamente lo mismo que antes, pero sus pesos están en otros lugares. Así que hay dos puntos igual de buenos y lejanos entre sí. A mitad de camino las dos neuronas tienen los mismos pesos promediados, y una red así suele funcionar mucho peor. Hay una colina entre dos valles, y eso no puede pasar en un cuenco.

Con miles de neuronas la cantidad de intercambios así es inmensa, y con ella la de valles iguales. Nadie puede prometer que el entrenamiento haya encontrado el mejor. En la práctica resultó menos terrible de lo que se temía. En las redes grandes, la mayoría de los valles a los que llega el entrenamiento son casi igual de buenos. Hay más sobre esto en la página del [mínimo local](/glossary/local-minimum/).
