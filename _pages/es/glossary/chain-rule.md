---
layout: term
permalink: /es/glossary/chain-rule/
term: chain-rule
title: "Regla de la cadena"
aka: "Chain rule, derivada de una función compuesta"
seo_title: "La regla de la cadena y la señal en las redes profundas"
seo_description: "La regla de la cadena multiplica los ritmos de cambio en una fila de pasos. Con ruedas dentadas y Python, y por qué la señal se apaga en redes muy profundas."
answer: "La regla de la cadena dice cómo hallar la derivada cuando varios pasos van uno detrás de otro. Si el primer paso duplica cada cambio y el segundo lo triplica, juntos lo hacen seis veces mayor. Es decir, los ritmos se multiplican a lo largo de la cadena. Una red neuronal es una larga fila de pasos así, y su entrenamiento se apoya en esta regla. También explica por qué en las redes muy profundas la señal puede apagarse o dispararse."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La regla de la cadena en acción dentro de la retropropagación"
sources:
  - "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). Nature, 323, 533–536."
  - "Glorot, X., & Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS."
near: [backpropagation, derivative, jacobian, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-chain-rule.png
og_image_alt: "La regla de la cadena y la señal en las redes profundas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/chain-rule.liquid %}

## Ruedas que mueven ruedas

Tres ruedas dentadas están en fila. Mientras la grande da una vuelta, la mediana da dos. Mientras la mediana da una vuelta, la pequeña da tres. ¿Cuántas vueltas da la pequeña por cada vuelta de la grande? Seis, porque 2 · 3 = 6.

Con las funciones pasa lo mismo. Supongamos que $$y$$ depende de $$x$$, y $$z$$ depende de $$y$$. Entonces el ritmo con que $$x$$ mueve a $$z$$ es el producto de los dos ritmos.

$$\frac{dz}{dx} = \frac{dz}{dy} \cdot \frac{dy}{dx}$$

Cada fracción es una [derivada](/glossary/derivative/). Dice cuánto cambia la cantidad de arriba cuando la de abajo se mueve un poco.

## Una comprobación con números

Tome un número, multiplíquelo por 3, súmele 1 y eleve el resultado al cuadrado. Para $$x = 2$$ sale $$y = 7$$ y $$z = 49$$.

```python
def inner(x):
    return 3 * x + 1

def outer(y):
    return y ** 2

x = 2
y = inner(x)
rate_inner = 3          # y grows by 3 when x grows by 1
rate_outer = 2 * y      # the derivative of y squared
print("y", y, "  rates", rate_inner, rate_outer, "  product", rate_inner * rate_outer)

step = 0.0001
print("measured", round((outer(inner(x + step)) - outer(inner(x))) / step, 2))

for layers in (5, 10, 20):
    print(f"layers {layers:2}   rate 0.25 -> {0.25 ** layers:.0e}   rate 1.5 -> {1.5 ** layers:.0f}")
```

<pre class="gl-out" markdown="0"><code>y 7   rates 3 14   product 42
measured 42.0
layers  5   rate 0.25 -&gt; 1e-03   rate 1.5 -&gt; 8
layers 10   rate 0.25 -&gt; 1e-06   rate 1.5 -&gt; 58
layers 20   rate 0.25 -&gt; 9e-13   rate 1.5 -&gt; 3325</code></pre>

El primer paso cambia $$y$$ en 3 cuando $$x$$ crece en 1. El segundo, elevar al cuadrado, tiene el ritmo $$2y$$, que aquí es 14. Los dos ritmos están en la salida después de la palabra *rates*, y su producto (*product*) es 42. La línea siguiente halla el mismo número con un experimento (*measured*, «medido»), moviendo $$x$$ muy poco, y también obtiene 42.

El resto de la salida trata de lo que ocurre en una cadena larga. *Layers* es el número de capas, *rate*, el ritmo de cada una, y tras la flecha está el producto de los ritmos de todas. La escritura `1e-06` significa 0,000001.

## Por qué se apaga la señal en las redes profundas

Cuando una red aprende, la señal sobre el error vuelve de la última capa a la primera, y cada capa la multiplica por su ritmo. Imagine que cada capa la hace cuatro veces menor, es decir, su ritmo es 0,25. Es el ritmo más alto que puede tener la [sigmoide](/glossary/sigmoid/), una función que estaba por todas partes en las primeras redes. Después de 5 capas queda una milésima parte de la señal, y después de 20, menos de una billonésima. A las primeras capas casi no les llegan noticias del error y no aprenden. A esto se le llama gradiente que se desvanece.

Si el ritmo de cada capa es 1,5 ocurre lo contrario. Después de 20 capas la señal es 3325 veces mayor. De ella depende el tamaño del paso de entrenamiento, y por eso los pesos salen lanzados muy lejos. Es el gradiente que explota.

Mucho de lo que forma las redes modernas apareció como respuesta a esto. La función [ReLU](/glossary/relu/) tiene ritmo 1 para los números positivos. Las [conexiones residuales](/glossary/residual-connection/) añaden un camino por el que la señal pasa sin cambios. La [normalización](/glossary/layernorm/) mantiene los números en un rango cómodo.

## La regla de la cadena en el entrenamiento

Para saber cómo influye en el error un peso de la primera capa hay que multiplicar los ritmos de todas las capas que vienen después. Si se hiciera de nuevo para cada peso, no se acabaría nunca. La [retropropagación](/glossary/backpropagation/) empieza por el error y va hacia atrás, y en cada capa usa el producto ya calculado. Así, todas las derivadas están listas en una sola pasada.

En las capas reales hay muchas entradas y muchas salidas, y el ritmo es una tabla entera, el [jacobiano](/glossary/jacobian/). La regla es la misma, solo que se multiplican tablas en lugar de números.
