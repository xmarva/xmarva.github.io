---
layout: term
permalink: /es/glossary/taylor-series/
term: taylor-series
title: "Serie de Taylor"
aka: "Taylor series, desarrollo de Taylor"
seo_title: "Serie de Taylor, sumas simples en lugar de una curva"
seo_description: "Una serie de Taylor sustituye una curva complicada cerca de un punto por una suma de potencias. Con el seno en Python y el descenso de gradiente."
answer: "Una serie de Taylor sustituye una curva complicada cerca de un punto por una suma de piezas simples, un número, una recta, una parábola y así sucesivamente. Cuantas más piezas hay, más lejos del punto se mantiene la copia cerca del original. En el aprendizaje automático se suelen tomar solo las dos o tres primeras. El descenso de gradiente se basa en la recta, y los métodos que tienen en cuenta la curvatura añaden la parábola."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Qué dice la pendiente del error sobre el siguiente paso del entrenamiento"
sources:
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
  - "Molchanov, P., Tyree, S., Karras, T., Aila, T., & Kautz, J. (2016). [Pruning convolutional neural networks for resource efficient inference](https://arxiv.org/abs/1611.06440). ICLR 2017."
near: [derivative, gradient-descent, hessian, activation-functions]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-taylor-series.png
og_image_alt: "Serie de Taylor, sumas simples en lugar de una curva"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/taylor-series.liquid %}

## Una copia hecha de piezas simples

Supongamos que usted lo sabe todo de una curva en un punto, su altura, su pendiente, la rapidez con que cambia la pendiente y así sucesivamente. En 1715 Brook Taylor publicó una manera de reconstruir la curva alrededor de ese punto solo con esos datos.

$$f(x + h) \approx f(x) + f'(x)\, h + \tfrac{1}{2} f''(x)\, h^2 + \dots$$

Aquí $$h$$ es cuánto nos hemos alejado del punto. La primera pieza es la altura en el propio punto. La segunda es una recta con la misma pendiente, es decir, con la misma [derivada](/glossary/derivative/) $$f'(x)$$. La tercera dobla la recta como se dobla la curva, y $$f''(x)$$ es la derivada de la derivada.

## El seno hecho de multiplicaciones

Para el seno cerca de cero la serie es especialmente limpia, $$x - \frac{x^3}{6} + \frac{x^5}{120} - \dots$$ Solo tiene multiplicaciones, divisiones y sumas. Veamos cuántas piezas hacen falta.

```python
from math import factorial, sin

def series(x, terms):
    total = 0
    for k in range(terms):
        power = 2 * k + 1
        total += (-1) ** k * x ** power / factorial(power)
    return total

for x in (0.5, 3):
    print(f"x = {x}, the sine is {sin(x):.4f}")
    for terms in (1, 2, 3, 5):
        print(f"   terms {terms}   {series(x, terms):8.4f}")
```

<pre class="gl-out" markdown="0"><code>x = 0.5, the sine is 0.4794
   terms 1     0.5000
   terms 2     0.4792
   terms 3     0.4794
   terms 5     0.4794
x = 3, the sine is 0.1411
   terms 1     3.0000
   terms 2    -1.5000
   terms 3     0.5250
   terms 5     0.1453</code></pre>

*The sine is* es el valor verdadero del seno, *terms*, cuántas piezas se tomaron, y a la derecha está el resultado. Cerca de cero, en 0,5, dos piezas ya dan el seno con un error menor que 0,0003. Más lejos, en 3, una sola pieza no sirve, 3 en lugar de 0,14. Tres piezas siguen lejos de la respuesta, y con cinco el error es de 0,004.

Es decir, una serie es buena cerca de su punto y empeora con la distancia. Los programas que calculan el seno dentro de una computadora lo aprovechan. El seno se repite a intervalos iguales, así que primero acercan el número a cero y luego aplican una suma corta del mismo tipo, con los coeficientes ligeramente ajustados.

## Con dos piezas sale el descenso de gradiente

El error de una red es una curva que nadie puede dibujar, porque tiene millones de direcciones. Pero en el lugar donde estamos conocemos su altura y su [gradiente](/glossary/gradient/). Las dos primeras piezas de la serie dicen que después de un paso pequeño el error será más o menos este.

$$\text{error tras el paso} \approx \text{error ahora} + \text{gradiente} \cdot \text{paso}$$

Para que esa suma sea lo más pequeña posible hay que ir en contra del gradiente. Esa es toda la idea del [descenso de gradiente](/glossary/gradient-descent/). También se ve por qué el paso debe ser pequeño. La recta solo es cierta cerca del punto.

Si se añade la tercera pieza entra la curvatura, que describe la [hessiana](/glossary/hessian/). Entonces se puede calcular también qué longitud debe tener el paso. Es más exacto, pero para las redes grandes resulta demasiado caro.

## Otro uso

Las mismas dos piezas ayudan a hacer redes más pequeñas. Si se quita un peso, ¿cuánto crecerá el error? Se podría probar con cada uno, pero hay millones. Quitar un peso es dar un paso desde su valor hasta cero, así que para estimarlo basta multiplicar el peso por su gradiente. En 2016 Pavlo Molchanov y sus colegas eligieron así qué partes de una red para imágenes se podían eliminar.
