---
layout: term
permalink: /es/glossary/myelin/
term: myelin
title: "Mielina"
aka: "Myelin, vaina de mielina"
seo_title: "Mielina, la vaina con la que salta la señal nerviosa"
seo_description: "La mielina envuelve las fibras nerviosas, y la señal corre decenas de veces más rápido. Por qué sin ella una fibra mediría un centímetro de ancho."
answer: "La mielina es una vaina grasa enrollada alrededor de las fibras nerviosas. Con ella la señal corre decenas de veces más rápido, hasta 120 metros por segundo. Deja pequeños huecos a lo largo de la fibra, y la señal salta de uno a otro. Por la mielina una parte del cerebro se ve blanca, y se llama sustancia blanca. Cuando la vaina se daña, como en la esclerosis múltiple, las señales se retrasan o se pierden."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo lleva una neurona viva la señal hasta el final de su fibra"
sources:
  - "Hartline, D. K., & Colman, D. R. (2007). [Rapid conduction and the evolution of giant axons and myelinated fibers](https://doi.org/10.1016/j.cub.2006.11.042). Current Biology, 17(1), R29–35."
  - "Scholz, J., Klein, M. C., Behrens, T. E., & Johansen-Berg, H. (2009). [Training induces changes in white-matter architecture](https://doi.org/10.1038/nn.2412). Nature Neuroscience, 12(11), 1370–1371."
  - "McKenzie, I. A., Ohayon, D., Li, H., et al. (2014). [Motor skill learning requires active central myelination](https://doi.org/10.1126/science.1254960). Science, 346(6207), 318–322."
near: [action-potential, glia, neuron, neuroplasticity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-myelin.png
og_image_alt: "Mielina, la vaina con la que salta la señal nerviosa"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/myelin.liquid %}

## Primero el golpe, después el dolor

Usted se ha golpeado un dedo del pie con la pata de una mesa. Al principio siente solo el golpe, y un segundo después llega el dolor de verdad. Las dos señales salieron juntas del dedo, pero corrieron por fibras distintas.

El tacto va por fibras con mielina; el dolor sordo, por otras finas y desnudas.

```python
bare = lambda width: 25 * (width / 500) ** 0.5     # metres a second; the squid's axon, 500 µm wide, gives 25
wrapped = lambda width: 6 * width                  # with myelin, 6 metres a second for every µm

print("fibre 20 µm wide with myelin  ", wrapped(20), "m/s")
print("the same fibre without it     ", bare(20), "m/s")
print("width needed without myelin   ", round(500 * (wrapped(20) / 25) ** 2 / 1000, 1), "mm")

for name, speed in (("touch", 60), ("dull pain", 1)):
    print(f"{name:9} from toe to head     {1.6 / speed:.2f} s")
```

<pre class="gl-out" markdown="0"><code>fibre 20 µm wide with myelin   120 m/s
the same fibre without it      5.0 m/s
width needed without myelin    11.5 mm
touch     from toe to head     0.03 s
dull pain from toe to head     1.60 s</code></pre>

Las tres primeras líneas son una fibra nerviosa (*nerve*) de 20 micrómetros con mielina, la misma sin ella y el ancho que haría falta sin mielina. *Touch* es el tacto, *dull pain*, el dolor sordo, y *from toe to head*, del dedo del pie a la cabeza. En 1,6 metros la primera señal necesita tres centésimas de segundo, y la segunda, más de un segundo y medio.

## Por qué no basta con hacer un nervio grueso

También se puede acelerar la señal sin mielina. Cuanto más gruesa es una fibra, más rápido fluye la corriente. El calamar eligió este camino. El axón que inicia su huida del peligro tiene medio milímetro de grosor y conduce a 25 metros por segundo.

Pero en una fibra desnuda la velocidad crece solo como la raíz cuadrada del ancho. En la tercera línea del ejemplo se ve a qué lleva esto. Una fibra con mielina de 20 milésimas de milímetro da 120 metros por segundo. Una desnuda tendría que medir más de un centímetro. En los nervios del brazo hay miles de fibras gruesas, y sin mielina no cabrían en él.

## Cómo funciona

La vaina la fabrican [células de la glía](/glossary/glia/). Una de esas células enrolla su membrana alrededor del axón hasta cien veces, como cinta en un cable.

Un [potencial de acción](/glossary/action-potential/) tiene que renovarse por el camino, y cada renovación lleva tiempo. En una fibra desnuda eso ocurre en cada punto. Bajo la vaina la corriente casi no se escapa, así que llega enseguida al hueco siguiente y se renueva solo allí. Los huecos aparecen más o menos cada milímetro. Hay otra ventaja, la energía: las bombas tienen menos trabajo.

## La mielina y el aprendizaje

Un bebé nace con pocas de estas vainas. Las últimas en recibirlas son las áreas frontales, y esto sigue después de los veinte años.

En los adultos también cambian. En 2009 unas personas aprendieron malabares durante seis semanas, y en la sustancia blanca bajo las áreas de la visión y el movimiento había cambiado la estructura. En 2014 se quitó a unos ratones la capacidad de formar mielina nueva, y no lograron dominar una rueda con barrotes a distancias desiguales. Quizá la práctica también ajusta la rapidez con que llega una señal, para que todo esté a tiempo.

## Cuando se destruye

En la esclerosis múltiple el sistema inmunitario ataca la mielina. La señal se frena o se detiene a medio camino. Según el lugar, la visión se vuelve borrosa, se duerme una mano o cuesta caminar. A veces la vaina se recupera en parte, y los síntomas se alivian durante un tiempo.
