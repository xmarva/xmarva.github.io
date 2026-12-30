---
layout: term
permalink: /es/glossary/binding-problem/
term: binding-problem
title: "Problema de la integración"
aka: "Binding problem, problema de la unión, conjunciones ilusorias"
seo_title: "Problema de la integración, cómo une el cerebro los rasgos"
seo_description: "El problema de la integración pregunta cómo sabe el cerebro que el rojo es del cuadrado y el verde del círculo. Un experimento, hipótesis y un ejemplo."
answer: "El problema de la integración es la pregunta de cómo el cerebro vuelve a juntar los rasgos de una cosa. Del color, la forma y el movimiento se ocupan células distintas en lugares distintos, y aun así vemos un cuadrado rojo y un círculo verde, cada uno con su color. A veces el cerebro se equivoca, y una persona que vio algo por un instante está segura de que el rojo era el círculo. Cómo se unen exactamente los rasgos no se sabe del todo."
draw:
  label: "Respuestas tras un destello de 0,15 segundos. Color correcto 51 por ciento, color de otra letra 26, un color que no estaba 23."
  rows:
    - { name: "color correcto", width: 51, text: "51%" }
    - { name: "de otra letra", width: 26, text: "26%" }
    - { name: "no estaba", width: 23, text: "23%", rest: true }
  note: "Se mostraban tres letras de colores durante 0,15 segundos y se preguntaba de qué color era una de ellas. En el 26% de las respuestas se atribuyó a esa letra el color de una vecina."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "El experimento con letras de colores, con personas y con un modelo que ve imágenes"
sources:
  - "Treisman, A. (1996). [The binding problem](https://doi.org/10.1016/S0959-4388%2896%2980070-5). Current Opinion in Neurobiology, 6(2), 171–178."
  - "Treisman, A., & Schmidt, H. (1982). [Illusory conjunctions in the perception of objects](https://doi.org/10.1016/0010-0285%2882%2990006-8). Cognitive Psychology, 14(1), 107–141."
near: [visual-search, working-memory, ventral-stream, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-binding-problem.png
og_image_alt: "Problema de la integración, cómo une el cerebro los rasgos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dónde está la dificultad

Imagine un cerebro con una célula para el rojo, una para el verde, una para las líneas verticales y otra para las horizontales. En la pantalla hay dos barras. Veamos qué células se activan.

```python
first = [("red", "vertical"), ("green", "horizontal")]           # two bars on the screen
second = [("green", "vertical"), ("red", "horizontal")]          # the same colours, but the other way round

def cells(scene):                                                # which cells are active
    return sorted({feature for bar in scene for feature in bar})

print("first scene ", cells(first))
print("second scene", cells(second))
print("can they be told apart by single features?", cells(first) != cells(second))
print("and by pairs?                             ", set(first) != set(second))
print("cells for all pairs of 10 colours, 10 shapes and 100 places:", 10 * 10 * 100)
```

<pre class="gl-out" markdown="0"><code>first scene  ['green', 'horizontal', 'red', 'vertical']
second scene ['green', 'horizontal', 'red', 'vertical']
can they be told apart by single features? False
and by pairs?                              True
cells for all pairs of 10 colours, 10 shapes and 100 places: 10000</code></pre>

En la primera escena (*first scene*) la barra vertical es roja (*red*) y la horizontal, verde (*green*). En la segunda (*second scene*) es al revés. Las células activas son las mismas, así que ese cerebro no puede distinguir las escenas. A la pregunta de si se distinguen por rasgos sueltos (*can they be told apart by single features?*) el programa contesta *False*, «no».

Se podría tener una célula aparte para cada par, «rojo y vertical», «verde y vertical». Entonces las escenas se distinguen, y a la pregunta *and by pairs?* («¿y por pares?») el programa contesta *True*, «sí». Pero si se cuenta también el lugar, para 10 colores, 10 formas y 100 lugares hacen falta 10 000 células (última línea de la salida), y en la vida hay muchos más colores, formas y lugares. Cada cosa nueva tendría que tener ya su célula preparada.

## Un experimento con letras

En 1982 Anne Treisman y Hilary Schmidt mostraron a unas personas letras de colores durante una fracción de segundo, y además les pidieron recordar dos cifras que aparecían a los lados de las letras. La atención estaba ocupada con las cifras. Después les preguntaban qué letras habían visto, y a menudo decían una letra con el color de su vecina. Esos errores se llaman conjunciones ilusorias.

El experimento se repitió con doscientas personas. En la mitad de las respuestas el color era correcto. En el 26% dieron a la letra el color de otra que estaba en la pantalla, y en el 23%, un color que no estaba. Si hubieran contestado al azar, el color de una vecina habría salido dos veces y media menos que uno ausente, porque de los ocho colores dos eran de las vecinas y cinco no estaban en la pantalla.

## Cómo puede resolverse

**Con ayuda de la atención.** Treisman supuso que los rasgos se notan todos a la vez, y que para unirlos la atención tiene que detenerse en cada lugar por turno. Por eso se tarda más en hallar un cuadrado rojo entre círculos rojos y cuadrados verdes que cuando a su alrededor hay solo cuadrados verdes. Hay más sobre esto en la página de la [búsqueda visual](/glossary/visual-search/).

**Con ayuda del tiempo.** Quizá las células que responden a una misma cosa se activan en el mismo instante, y las de otra cosa, en otro. Esta idea la desarrollaron Christoph von der Malsburg y Wolf Singer. Hay datos a favor y en contra.

**Con ayuda del lugar.** En muchas zonas del cerebro las células conocen tanto el rasgo como el lugar donde se vio. Entonces el rojo y la línea vertical van juntos simplemente porque se vieron en el mismo punto.

## El mismo problema en las redes neuronales

Los modelos que trabajan con imágenes tienen el mismo problema. Si se pide dibujar un cubo rojo sobre una bola azul, los colores a veces se intercambian. Un modelo que describe fotos puede equivocarse sobre quién lleva el abrigo verde cuando hay mucha gente. Cuantos más objetos hay en la imagen y más juntos están, más errores de este tipo aparecen. Por eso, en los casos importantes, es mejor preguntar por cada cosa aparte o cortar la imagen en partes.
