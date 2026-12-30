---
layout: term
permalink: /es/glossary/cerebellum/
term: cerebellum
title: "Cerebelo"
aka: "Cerebellum"
seo_title: "Cerebelo, cómo aprende el cerebro de sus propios fallos"
seo_description: "El cerebelo tiene la mayoría de las neuronas y da precisión a los movimientos. Un experimento con gafas de prisma en Python, las cosquillas y una mujer sin él."
answer: "El cerebelo es una región de la parte posterior del cerebro, debajo de la corteza. Compara lo que usted quería hacer con lo que salió y corrige un poco el movimiento siguiente. Gracias a él los movimientos se vuelven suaves y exactos. Contiene unas cuatro quintas partes de todas las neuronas del cerebro."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "En qué se diferencia una célula nerviosa viva de una artificial"
sources:
  - "Martin, T. A., Keating, J. G., Goodkin, H. P., et al. (1996). [Throwing while looking through prisms. I. Focal olivocerebellar lesions impair adaptation](https://doi.org/10.1093/brain/119.4.1183). Brain, 119 ( Pt 4), 1183–1198."
  - "Marr, D. (1969). [A theory of cerebellar cortex](https://doi.org/10.1113/jphysiol.1969.sp008820). Journal of Physiology, 202(2), 437–470."
  - "Blakemore, S. J., Wolpert, D. M., & Frith, C. D. (1998). [Central cancellation of self-produced tickle sensation](https://doi.org/10.1038/2870). Nature Neuroscience, 1(7), 635–640."
  - "Yu, F., Jiang, Q. J., Sun, X. Y., & Zhang, R. W. (2015). [A new case of complete primary cerebellar agenesis: clinical and imaging findings in a living patient](https://doi.org/10.1093/brain/awu239). Brain, 138(Pt 6), e353."
  - "Schmahmann, J. D., & Sherman, J. C. (1998). [The cerebellar cognitive affective syndrome](https://doi.org/10.1093/brain/121.4.561). Brain, 121 ( Pt 4), 561–579."
near: [motor-cortex, procedural-memory, predictive-coding, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-cerebellum.png
og_image_alt: "Cerebelo, cómo aprende el cerebro de sus propios fallos"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/cerebellum.liquid %}

## Cuatro quintas partes de las neuronas

El cerebelo pesa unos 150 gramos, la décima parte del cerebro. Pero en él están 69 000 millones de los 86 000 millones de neuronas. La mayoría son diminutas células granulares, las más pequeñas del cerebro.

Su nombre significa «cerebro pequeño» en latín. Durante mucho tiempo se creyó que solo se ocupaba del movimiento y el equilibrio. Cuando se daña, la persona camina insegura y no acierta con la taza al estirar la mano.

## Las gafas que desplazan el mundo

Póngase unas gafas con prismas que lo desplazan todo a un lado y lance una pelota a un blanco. El primer tiro fallará. Después de una o dos decenas de tiros ya acertará. Quítese las gafas y volverá a fallar, pero hacia el otro lado. Usted no nota nada especial. El cerebro ha corregido la puntería por su cuenta.

En 1996 el grupo de Tom Thach repitió esto con personas que tenían el cerebelo dañado. Muchas siguieron fallando todo el tiempo que llevaron las gafas. Al quitárselas acertaban enseguida, porque no había nada que deshacer.

```python
def throws(learning):
    """Where a ball lands, in centimetres from the target; the glasses shift everything by 30."""
    correction, landed = 0, []
    for shift, times in ((0, 3), (30, 15), (0, 15)):    # without glasses, with glasses, without again
        for _ in range(times):
            miss = shift + correction
            landed.append(round(miss))
            correction -= learning * miss               # the next throw is corrected by a share of the miss
    return landed

for name, learning in (("healthy cerebellum", 0.25), ("damaged cerebellum", 0.0)):
    t = throws(learning)
    print(name)
    print("  glasses on: ", *t[3:18])
    print("  glasses off:", *t[18:])
```

<pre class="gl-out" markdown="0"><code>healthy cerebellum
  glasses on:  30 22 17 13 9 7 5 4 3 2 2 1 1 1 1
  glasses off: -30 -22 -17 -12 -9 -7 -5 -4 -3 -2 -2 -1 -1 -1 -1
damaged cerebellum
  glasses on:  30 30 30 30 30 30 30 30 30 30 30 30 30 30 30
  glasses off: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</code></pre>

*Healthy cerebellum* es el cerebelo sano; *damaged*, el dañado; *glasses on*, con gafas; *glasses off*, sin gafas. Cada número dice a cuántos centímetros del blanco cayó el tiro. Un cerebelo sano corrige la puntería en un cuarto de cada fallo. Con el dañado no se corrige nada. En las personas reales los tiros se dispersan más, pero ocurre lo mismo.

## Un maestro dentro de la cabeza

En 1969 David Marr propuso cómo podría funcionar. Cada célula grande del cerebelo, una célula de Purkinje, recibe señales de unas 200 000 fibras. Una fibra especial le llega de otro sitio y le informa de un fallo. Después de su señal cambian los contactos que acababan de estar activos.

Se parece al aprendizaje supervisado de la IA. El programa compara su respuesta con la correcta, y sus conexiones cambian para que el error disminuya. Si todo funciona exactamente así, todavía se discute.

## Por qué uno no puede hacerse cosquillas

El cerebelo también predice qué sentirá usted con su propio movimiento. En 1998 Sarah-Jayne Blakemore y sus colegas hicieron cosquillas con una punta de espuma en la palma de unas personas que estaban en un escáner. Cuando la propia persona movía la espuma, sentía menos cosquillas, y la actividad de su cerebro indicaba que el cerebelo había predicho el roce de antemano. Lo que se ha predicho se siente más débil.

## Una vida sin cerebelo

En 2014 unos médicos en China examinaron a una mujer de 24 años que se quejaba de mareos. En el lugar del cerebelo había líquido. Aprendió a caminar tarde y con inseguridad y hablaba de forma un poco confusa, pero estaba casada y era madre. Si una parte del cerebro falta desde el nacimiento, otras pueden asumir algo de su trabajo.

El cerebelo ayuda a más cosas que a moverse. A las personas que lo tienen dañado suele costarles más planear, elegir palabras y manejar sus emociones.
