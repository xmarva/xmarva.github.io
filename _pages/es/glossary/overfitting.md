---
layout: term
permalink: /es/glossary/overfitting/
term: overfitting
title: Sobreajuste
aka: Overfitting, sobreentrenamiento
seo_title: "Qué es el sobreajuste, cómo notarlo y cómo evitarlo"
seo_description: "Qué es el overfitting, por qué un resultado perfecto con los propios datos debería preocuparle y qué ayuda. Con código en Python y una curva para doblar."
answer: Hay sobreajuste cuando el modelo se aprende los ejemplos de memoria, con todo y erratas, y no ve la regla que hay detrás. Con los datos conocidos es impecable, con los nuevos dice disparates.
play:
  points: puntos con los que aprende la curva
  fresh: puntos nuevos que no ha visto
  degree: Grado del polinomio
  seen: Error en sus propios puntos
  unseen: Error en los nuevos
  says:
    - "Demasiado simple. Una curva así casi no sabe doblarse, y no acierta ni en sus puntos ni en los nuevos."
    - "En su punto. La curva captó la onda y no le hace caso al ruido."
    - "Con sus puntos va cada vez mejor, y con los nuevos ya va peor. Aquí había que parar."
    - "La curva recuerda cada punto, y entre uno y otro hace lo que quiere."
  note: Catorce puntos se tomaron de una sinusoide y se movieron un poco con ruido. El error en los nuevos se calcula con otros doscientos puntos, y se dibuja uno de cada cinco. Las curvas las ajusta numpy, y la imagen está recortada por arriba y por abajo.
draw:
  label: "El error en sus propias imágenes baja a cero, mientras que en las nuevas baja hasta la pasada 41 y después sube."
  passes: "pasadas por los datos"
  stop: "hora de parar"
  fresh: "en las nuevas"
  own: "en las suyas"
  note: "Una red pequeña aprende a leer cifras con trescientas imágenes, y una etiqueta de cada diez está mal a propósito. En la pasada 41 lee el 92% de las cifras nuevas. Después memoriza las etiquetas equivocadas y cae al 86%."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Cómo un robot de trading se aprendió el pasado de memoria, y qué salió de eso"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Dropout y suavizado de etiquetas, dos métodos que impiden al modelo traductor memorizar ejemplos"
sources:
  - "Dyson, F. (2004). [A meeting with Enrico Fermi](https://doi.org/10.1038/427297a). *Nature*, 427, 297."
  - "Mayer, J., Khairy, K., & Howard, J. (2010). [Drawing an elephant with four complex parameters](https://doi.org/10.1119/1.3254017). *American Journal of Physics*, 78(6), 648–649."
  - "Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530). ICLR."
  - "Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., & Sutskever, I. (2020). [Deep double descent: where bigger models and more data hurt](https://arxiv.org/abs/1912.02292). ICLR."
near: [dropout, data-leakage, label-smoothing, gradient-descent, lora]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-overfitting.png
og_image_alt: "Qué es el sobreajuste, cómo notarlo y cómo evitarlo"
last_modified_at: 2026-12-29
---

{% include glossary/overfitting.liquid %}

## Cuatro parámetros y un elefante

En 1953 un joven físico, Freeman Dyson, le llevó sus cálculos a Enrico Fermi. Coincidían de maravilla con el experimento. Fermi le preguntó cuántos parámetros había ajustado. Cuatro, dijo Dyson. Fermi recordó entonces que John von Neumann decía que con cuatro parámetros podía dibujar un elefante, y con cinco hacerle mover la trompa.

Ahí terminó la conversación. Dyson entendió que, con cuatro parámetros ajustados, una buena coincidencia no demuestra nada, y su grupo pasó a otro tema. En 2010 tres investigadores de Dresde sí dibujaron el elefante. Les bastaron cuatro números complejos, y el quinto movía la trompa.

La moraleja es sencilla. Con suficiente libertad, un modelo coincide con lo que sea, y eso solo no demuestra nada.

## En números

Tomemos catorce puntos de una sinusoide, movámoslos un poco con ruido y ajustemos a ellos curvas de distinto grado (degree). En la salida, seen es el error en esos puntos y new, el error en doscientos puntos nuevos.

```python
import numpy as np

rng = np.random.default_rng(12)
def measure(n):                         # a sine wave seen through noise
    x = np.sort(rng.uniform(0.02, 0.98, n))
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)

x, y = measure(14)                      # what the model learns from
x_new, y_new = measure(200)             # what it will meet later
miss = lambda curve, x, y: np.sqrt(np.mean((curve(x) - y) ** 2))
for degree in (1, 3, 8, 10, 13):
    curve = np.polynomial.Polynomial.fit(x, y, degree, domain=[0, 1])
    seen, new = miss(curve, x, y), miss(curve, x_new, y_new)
    print(f"degree {degree:2}: seen {seen:.2f}, new {new:,.2f}")
```

<pre class="gl-out" markdown="0"><code>degree 1: seen 0.48, new 0.52
degree 3: seen 0.12, new 0.29
degree 8: seen 0.08, new 0.39
degree 10: seen 0.07, new 2.53
degree 13: seen 0.00, new 10,719.83</code></pre>

La curva de grado trece pasa exactamente por los catorce puntos. Error cero, lista para enseñársela al jefe. Con datos nuevos se equivoca por diez mil, aunque la onda misma nunca pasa de uno.

La mejor resultó ser la de grado tres, que con sus propios puntos dista mucho de ser perfecta. Perdió un poco en lo conocido y adivinó la regla.

## Cómo notarlo

Se le esconde al modelo una parte de los datos, y de vez en cuando se le toma examen con ella.

{% include glossary/overfitting-stop.liquid %}

| Datos propios | Datos nuevos | Diagnóstico |
|---|---|---|
| mal | mal | subajuste, demasiado simple o poco entrenamiento |
| bien | bien | todo en orden |
| excelente | mal | sobreajuste |
| excelente | sospechosamente excelente | revise si las respuestas se colaron en los datos de entrenamiento |

La última fila de la tabla es una [fuga de datos](/blog/2026/transformers-from-scratch-01-tokenization/#a-validation-split-that-doesnt-leak), y ocurre más a menudo de lo que uno quisiera admitir.

## Qué ayuda

- **Más datos.** Memorizar un millón de ejemplos es más difícil que entender la regla.
- **Parar a tiempo.** En cuanto el error en los datos escondidos empieza a subir, ya basta.
- **Estorbarle a la memoria.** Dropout apaga neuronas al azar en cada paso, y una penalización por los pesos grandes impide que el modelo se ajuste a cada ejemplo suelto.
- **Estropear los ejemplos.** Girar la imagen, recortarle un pedazo, agregarle ruido. Así no hay dos ejemplos iguales, ni nada que memorizar.
- **Un modelo más modesto,** o entrenar solo un pequeño añadido, como hace [LoRA](/glossary/lora/).

## Lo raro de las redes grandes

Según todas las reglas, las redes enormes deberían sobreajustarse sin remedio. En 2016 Chiyuan Zhang y sus colegas revolvieron las etiquetas de las imágenes, y la red, obediente, se aprendió de memoria un disparate completo. O sea que sabe memorizar. Pero con datos honestos, esa misma red encuentra el patrón.

Y hay más. Si uno sigue agrandando el modelo más allá del punto en que ya lo memorizó todo, el error con datos nuevos a veces vuelve a bajar. A eso lo llamaron doble descenso, y todavía se discute por qué sucede.
