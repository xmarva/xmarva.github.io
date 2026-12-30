---
layout: term
permalink: /es/glossary/sigmoid/
term: sigmoid
title: "Sigmoide"
aka: "Sigmoid, función logística, curva en S"
seo_title: "La sigmoide y por qué la abandonaron las capas ocultas"
seo_description: "La sigmoide comprime cualquier número entre 0 y 1. Su curva y su pendiente en Python, por qué la abandonaron las capas ocultas y dónde sigue haciendo falta."
answer: "La sigmoide es una función que toma cualquier número y devuelve uno entre 0 y 1. Los números negativos grandes se vuelven casi 0, los positivos grandes casi 1, y el cero se convierte en 0,5. Su gráfica parece una letra S estirada. Se usa donde hace falta una probabilidad o una proporción, por ejemplo qué parte de una señal dejar pasar. Las primeras redes la tenían en cada capa, pero la señal se apagaba en ella, y las capas ocultas, las que están entre la entrada y la salida, pasaron a otras funciones."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Cómo una sigmoide enseña a un modelo a unir imágenes y textos"
sources:
  - "Glorot, X., & Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS."
  - "Hochreiter, S., & Schmidhuber, J. (1997). [Long short-term memory](https://doi.org/10.1162/neco.1997.9.8.1735). Neural Computation, 9(8), 1735–1780."
near: [logistic-regression, relu, softmax, activation-functions]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-sigmoid.png
og_image_alt: "La sigmoide y por qué la abandonaron las capas ocultas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/sigmoid.liquid %}

## Cómo sacar una probabilidad de cualquier número

Un modelo calcula algo y obtiene 7,3, o −40, o 0,2. Queremos leerlo como respuesta a la pregunta «¿qué tan probable es?». Una probabilidad debe estar entre 0 y 1, y conviene que a un número mayor le corresponda una probabilidad mayor. Eso es exactamente lo que hace la sigmoide.

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

Si $$x$$ es grande, $$e^{-x}$$ es casi cero, y sale casi 1. Si $$x$$ es un número negativo grande, la parte de abajo de la fracción es enorme, y sale casi 0.

```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

for x in (-10, -2, 0, 2, 10):
    s = sigmoid(x)
    print(f"x {x:4}   sigmoid {s:.5f}   slope {s * (1 - s):.5f}")
```

<pre class="gl-out" markdown="0"><code>x  -10   sigmoid 0.00005   slope 0.00005
x   -2   sigmoid 0.11920   slope 0.10499
x    0   sigmoid 0.50000   slope 0.25000
x    2   sigmoid 0.88080   slope 0.10499
x   10   sigmoid 0.99995   slope 0.00005</code></pre>

*Slope* es la pendiente de la curva, de la que hablaremos enseguida. La curva es simétrica. Las respuestas para −2 y 2 suman 1. Es práctico, porque si un correo es spam con una probabilidad de 0,88, es un correo normal con una de 0,12.

No es nueva. En el siglo XIX Pierre François Verhulst describió con esta curva el crecimiento de una población. Al principio hay poca gente y el crecimiento es lento, luego se acelera, y después no alcanzan la tierra ni la comida y se detiene.

## Por qué la abandonaron las capas ocultas

Mire la última columna de la salida, la pendiente. Es la [derivada](/glossary/derivative/), y dice qué parte de un cambio pasa a través de la función. En el centro es 0,25, y ese es el máximo. En 10 es 0,00005.

Cuando una red aprende, la noticia del error vuelve hacia atrás por todas las capas, y en cada una se multiplica por la pendiente. En el mejor caso se hace cuatro veces menor en cada capa. Después de diez capas queda menos de una millonésima. Y si los números que recibe una neurona son muy grandes o muy negativos, casi no reacciona a nada y prácticamente deja de aprender. Se dice que está saturada.

En 2010 Xavier Glorot y Yoshua Bengio lo mostraron en detalle, y las capas ocultas empezaron a pasar a [ReLU](/glossary/relu/) y funciones parecidas, cuya pendiente para los números positivos no se reduce.

## Dónde sigue trabajando

**En la salida**, cuando hay dos respuestas. Es la [regresión logística](/glossary/logistic-regression/).

**Cuando varias etiquetas pueden ser correctas a la vez.** En una foto puede haber un perro y una playa, así que cada etiqueta recibe su propia sigmoide. Si solo se admite una respuesta, se usa [softmax](/glossary/softmax/).

**En las compuertas.** Una compuerta es un número entre 0 y 1 por el que se multiplica una señal. Cero significa cerrada y uno, abierta. Las redes recurrentes como la LSTM decidían así qué recordar y qué olvidar. La función [SwiGLU](/glossary/swiglu/) de los modelos de lenguaje modernos también es una compuerta, y en ella trabaja una pariente cercana de la sigmoide.
