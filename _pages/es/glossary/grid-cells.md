---
layout: term
permalink: /es/glossary/grid-cells/
term: grid-cells
title: "Células de rejilla"
aka: "Grid cells, corteza entorrinal, navegación del cerebro"
seo_title: "Células de rejilla, las coordenadas que dibuja el cerebro"
seo_description: "Las células de rejilla se activan en puntos de una habitación separados por distancias iguales. Cómo ayudan a saber dónde se está, quién las halló y un ejemplo."
answer: "Las células de rejilla son células nerviosas que ayudan a un animal a entender dónde está. Cada una se activa cuando el animal pasa por ciertos puntos de una habitación. Si se marcan todos esos puntos en un plano, forman un dibujo regular de triángulos por todo el suelo. En unas células esos puntos están más juntos y en otras más separados, y entre todas señalan un solo lugar, como la calle y el número en una dirección. Se hallaron en ratas en 2005, y en 2014 el descubrimiento recibió el Premio Nobel."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Si estas células aparecen por sí solas en las redes neuronales"
sources:
  - "Hafting, T., Fyhn, M., Molden, S., Moser, M.-B., & Moser, E. I. (2005). [Microstructure of a spatial map in the entorhinal cortex](https://doi.org/10.1038/nature03721). Nature, 436, 801–806."
  - "Doeller, C. F., Barry, C., & Burgess, N. (2010). [Evidence for grid cells in a human memory network](https://doi.org/10.1038/nature08704). Nature, 463, 657–661."
  - "Banino, A., Barry, C., Uria, B., et al. (2018). [Vector-based navigation using grid-like representations in artificial agents](https://doi.org/10.1038/s41586-018-0102-6). Nature, 557, 429–433."
near: [ventral-stream, fmri, reward-prediction-error, receptive-field]
film:
  name: grid-cells
  width: 1080
  height: 1170
  label: "Una rata corre por una habitación, vista desde arriba. Cada vez que se activa una célula de su cerebro, aparece un punto bajo la rata. En diez minutos los puntos forman manchas, y las manchas, una rejilla de triángulos iguales. Las rejillas de otras dos células son iguales, pero están desplazadas. La rata sigue corriendo y se activa la célula cuya mancha está pisando."
  play: "Ver"
  pause: "Pausar"
  restart: "Desde el principio"
og_image: https://modelsofmind.com/assets/img/glossary/card-es-grid-cells.png
og_image_alt: "Células de rejilla, las coordenadas que dibuja el cerebro"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/grid-cells.liquid %}

## Cómo se hallaron

Una rata corre por una caja y recoge migas, y un cable fino implantado en su cerebro mide la actividad de una célula nerviosa. En el plano de la caja se marcan los lugares donde la célula estuvo activa.

En 1971 John O’Keefe y Jonathan Dostrovsky hallaron células que se activan en un solo lugar, por ejemplo, en la esquina izquierda junto a la pared. Las llamaron células de lugar, y están en el hipocampo, una parte del cerebro necesaria para la memoria.

En 2005 Torkel Hafting, May-Britt y Edvard Moser y sus colegas miraron en la zona vecina, la corteza entorrinal. Allí cada célula se activaba en muchos puntos de la caja, y esos puntos formaban triángulos regulares, como si el suelo estuviera cubierto con una red. Esa red no existe en la caja. Es el cerebro el que divide así el espacio.

El video muestra cómo se forma ese dibujo a partir de los puntos de una sola célula.

{% include glossary/film.liquid %}

## Cómo es el dibujo que forman los puntos

Un dibujo así se obtiene al sumar tres ondas que cruzan la habitación con un ángulo de 60 grados entre ellas. Abajo está una habitación vista desde arriba. El signo *@* muestra dónde está más activa la célula, la letra *o*, dónde lo está algo menos, y el punto, dónde casi no responde.

```python
import numpy as np

y, x = np.mgrid[0:11, 0:40]                               # a room, seen from above
x = x / 2                                                 # letters are twice as high as they are wide
waves = sum(np.cos(2 * np.pi / 6 * (x * np.cos(a) + y * np.sin(a))) for a in np.radians([0, 60, 120]))
for row in waves:
    print("".join("@" if v > 1.8 else "o" if v > 0.9 else "." for v in row))

print("\nplace   groups with steps 3, 4, 5")
for place in (7, 19, 31, 43):
    print(f"{place:5}   {place % 3}  {place % 4}  {place % 5}")
codes = {(p % 3, p % 4, p % 5) for p in range(60)}
print("different codes for 60 places:", len(codes))
```

<pre class="gl-out" markdown="0"><code>@@@o.................o@@@@@o............
@@o...................o@@@o.............
..........ooooo...................ooooo.
.........o@@@@@o.................o@@@@@o
.........o@@@@@o.................o@@@@@o
...........ooo.....................ooo..
@@oo.................oo@@@oo............
@@@o.................o@@@@@o............
@@o...................o@@@o.............
..........ooooo...................ooooo.
.........o@@@@@o.................o@@@@@o

place   groups with steps 3, 4, 5
    7   1  3  2
   19   1  3  4
   31   1  3  1
   43   1  3  3
different codes for 60 places: 60</code></pre>

La parte de arriba de la salida es una célula. Las manchas vecinas están a distancias iguales y forman triángulos (cada signo impreso es el doble de alto que de ancho).

Una célula no puede decir dónde está el animal, porque en todas las manchas se activa igual. Pero las células están en grupos con pasos distintos, es decir, con distinta distancia entre las manchas, y juntas sí pueden. Lo muestra la parte de abajo, donde en lugar de una habitación hay un pasillo de 60 lugares. Hay tres grupos (*groups with steps 3, 4, 5*), y uno se repite cada 3 lugares, otro cada 4 y el tercero cada 5. La respuesta de cada grupo es el resto de dividir el número del lugar entre 3, 4 o 5. Para el lugar (*place*) 7 las respuestas son 1, 3 y 2. Cada uno de los 60 lugares tiene sus propias tres respuestas (*different codes for 60 places*), aunque solo hay 3 + 4 + 5 = 12 tipos de células.

Un reloj funciona de forma parecida. La aguja de las horas, la de los minutos y la de los segundos dan vueltas y se repiten, y juntas señalan un solo momento dentro de doce horas.

## Para qué las necesita el cerebro

Se cree que las células de rejilla ayudan a calcular el camino sin mirar alrededor. Si usted cruza una habitación a oscuras, sabe más o menos dónde está, porque el cerebro va sumando los pasos y los giros. Los pequeños errores se acumulan y se corrigen cuando ve algo conocido.

En las personas estas células se notaron primero de forma indirecta, con [fMRI](/glossary/fmri/) en 2010, y más tarde se registraron directamente en pacientes a los que se habían implantado electrodos antes de una operación del cerebro.

La corteza entorrinal es una de las primeras zonas que sufren en la enfermedad de Alzheimer. Quizá por eso las personas con esta enfermedad empiezan pronto a desorientarse en la calle.

## Rejillas en redes neuronales

En 2018 un equipo de la empresa DeepMind entrenó una red neuronal, un programa que aprende de ejemplos, para seguir su posición a partir de sus propios movimientos. Algunas de sus unidades, los elementos que hacen en ella el papel de células, mostraron un dibujo parecido a una rejilla. Parecía responder a la pregunta de para qué la tiene el cerebro. Pero en 2022 Rylan Schaeffer y sus colegas entrenaron más de 11 mil redes así, y la rejilla apareció en menos de una de cada diez, y solo con cierto ajuste elegido por personas. Así que la tarea por sí sola no explica la rejilla.
