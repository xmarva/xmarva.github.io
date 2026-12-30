---
layout: term
permalink: /es/glossary/marrs-levels/
term: marrs-levels
title: "Los tres niveles de Marr"
aka: "Niveles de análisis de Marr"
seo_title: "Los tres niveles de Marr, qué, cómo y de qué está hecho"
seo_description: "Los tres niveles de Marr son tres preguntas sobre cualquier mente o máquina. Qué calcula, con qué método y de qué está hecha. Ejemplos sencillos y código."
answer: "Los tres niveles de Marr son tres preguntas que se pueden hacer sobre cualquier aparato o mente. Qué tarea resuelve y para qué, con qué método la resuelve y de qué está hecho. Los describió David Marr, que estudiaba la visión, en un libro publicado en 1982. Las respuestas casi no dependen unas de otras. La misma tarea se puede resolver de distintas maneras, y el mismo método lo pueden llevar a cabo un cerebro, un procesador o una persona con un lápiz. Por eso en una discusión conviene acordar primero de cuál de las preguntas se habla."
draw:
  label: "Los tres niveles en el ejemplo de una caja registradora. Qué, suma precios. Cómo, en columnas, como en la escuela. De qué, ruedas o un chip."
  cells:
    - { name: "qué", cells: ["+suma precios"] }
    - { name: "cómo", cells: ["+en columnas, como en la escuela"] }
    - { name: "de qué", cells: ["+ruedas o un chip"] }
  note: "Las tres preguntas sobre la caja registradora de una tienda. Su tarea es la misma desde hace más de cien años, y el método y las piezas han cambiado."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Qué se quiere decir exactamente cuando se afirma que la mente es una computadora"
sources:
  - "Marr, D. (1982). [Vision](https://archive.org/details/vision00davi). W. H. Freeman."
near: [physical-symbol-system, language-of-thought, texture-bias, moravecs-paradox]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-marrs-levels.png
og_image_alt: "Los tres niveles de Marr, qué, cómo y de qué está hecho"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La caja de una tienda

**Qué calcula y para qué.** Suma precios. La suma sirve para esto porque el total no depende del orden en que se ponen los productos en el mostrador, y si se devuelve uno, basta con restar su precio. Es el nivel de la *tarea de cálculo*.

**Cómo.** Se puede sumar en columnas, como en la escuela, o con ceros y unos, como hacen las computadoras. Es el nivel de la *representación y el algoritmo*, es decir, cómo se escriben los números y qué pasos se hacen con ellos.

**De qué está hecha.** Una caja vieja tenía ruedas dentadas, y una nueva tiene un chip. Es el nivel de la *implementación*.

## Una tarea y tres métodos

Sumemos 478 y 356 de tres maneras y contemos los pasos (*steps*).

```python
def by_counting(a, b):                                  # add one, again and again
    steps = 0
    while b > 0:
        a, b, steps = a + 1, b - 1, steps + 1
    return a, steps

def by_columns(a, b):                                   # digit by digit with a carry, as at school
    result, carry, place, steps = 0, 0, 1, 0
    while a or b or carry:
        digit = a % 10 + b % 10 + carry
        result, carry, steps = result + digit % 10 * place, digit // 10, steps + 1
        a, b, place = a // 10, b // 10, place * 10
    return result, steps

def by_bits(a, b):                                      # with ones and zeros, as in a processor
    steps = 0
    while b:
        a, b, steps = a ^ b, (a & b) << 1, steps + 1
    return a, steps

for name, method in (("counting on", by_counting), ("in columns", by_columns), ("in binary", by_bits)):
    total, steps = method(478, 356)
    print(f"{name:11} 478 + 356 = {total}  steps {steps}")
```

<pre class="gl-out" markdown="0"><code>counting on 478 + 356 = 834  steps 356
in columns  478 + 356 = 834  steps 3
in binary   478 + 356 = 834  steps 5</code></pre>

La respuesta es la misma, así que en el primer nivel estos programas no se distinguen. En el segundo son muy diferentes. Sumar de uno en uno (*counting on*) requiere 356 pasos, en columnas (*in columns*) bastan tres, y con ceros y unos (*in binary*), cinco.

Quien hace un experimento y ve solo las respuestas no sabrá qué método se usa. Hay que mirar algo más, por ejemplo el tiempo. Si alguien tarda mucho más en sumar ocho que en sumar dos, quizá sume de uno en uno, como los niños pequeños.

## Para qué sirve en el estudio del cerebro

Marr pensaba que se empezaba por el lado equivocado. Los científicos medían la actividad de células nerviosas sueltas y esperaban entender la visión. Pero estudiar la percepción solo por las neuronas, escribió, es como estudiar el vuelo de un ave solo por las plumas. Primero hay que saber para qué sirven las alas y cómo se comporta el aire.

Un ejemplo es cómo calculamos la distancia con los dos ojos. La tarea es saber lo lejos que está algo por la diferencia entre las imágenes que reciben los dos ojos. El método es buscar en las imágenes puntos que coinciden. La implementación son ciertas células de la corteza visual, la parte del cerebro que procesa lo que vemos.

## Dónde ayuda a no confundirse

- «El cerebro no es una computadora, no tiene procesador» trata del tercer nivel. Quienes comparan la mente con un cálculo suelen hablar de los dos primeros.
- «La red neuronal resuelve la tarea tan bien como una persona» trata del primero. Puede hacerlo de una manera muy distinta, por ejemplo mirando la [textura](/glossary/texture-bias/) cuando las personas miran la forma.
- «Se descubrió cómo suma números una red neuronal por dentro» trata del segundo.

## Límites

El propio Marr admitía que los niveles están relacionados, aunque poco. El material influye en el método. Las células nerviosas son lentas, se activan como mucho unos cientos de veces por segundo, pero hay miles de millones, así que al cerebro le convienen los métodos en los que se hacen muchas cosas a la vez. Hoy muchos científicos toman del tercer nivel pistas sobre los otros dos.
