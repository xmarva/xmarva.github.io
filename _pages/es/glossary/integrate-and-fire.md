---
layout: term
permalink: /es/glossary/integrate-and-fire/
term: integrate-and-fire
title: Neurona de integración y disparo
aka: Leaky integrate-and-fire, LIF
seo_title: Neurona de integración y disparo con fuga, el modelo LIF
seo_description: "El modelo leaky integrate-and-fire en palabras sencillas. La ecuación, una simulación en Python y la comparación con una neurona humana del Instituto Allen."
answer: El modelo más simple de una neurona viva se parece a un balde con un agujero. La corriente lo llena, una parte se escapa, y si el agua llega a la marca, la neurona dispara y vuelve a empezar. El nivel del agua representa el voltaje de la célula.
play:
  plain: El modelo simple
  tired: Un modelo que se cansa
  current: Corriente
  threshold: umbral
  model: Impulsos por segundo, el modelo
  cell: La neurona viva
  note: La corriente, la resistencia y el umbral son de una célula real de la corteza humana, registrada en el Instituto Allen. El dibujo muestra los primeros 400 milisegundos. Con una corriente de 50 picoamperios (pA), el balde pierde tan rápido como se llena, y el voltaje no llega al umbral.
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Una neurona viva, este modelo y la red profunda que la reemplaza"
sources:
  - "Lapicque, L. (1907). Recherches quantitatives sur l’excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635."
  - "Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque’s 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339."
  - "Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709."
  - "Allen Institute for Brain Science. [Allen Cell Types Database, specimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210)."
near: [hebbian-learning, receptive-field, grid-cells, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-integrate-and-fire.png
og_image_alt: Neurona de integración y disparo con fuga, el modelo LIF
last_modified_at: 2026-12-29
---

{% include glossary/integrate-and-fire.liquid %}

## La ecuación

$$\tau \frac{du}{dt} = -(u - u_{\text{rest}}) + R\,I(t)$$

La corriente $$I$$ hace subir el voltaje $$u$$, y la fuga lo lleva todo el tiempo de vuelta al voltaje de reposo $$u_{\text{rest}}$$. $$R$$ es la resistencia de la célula. Cuanto mayor es $$\tau$$, más lenta es la fuga. En nuestra célula $$\tau$$ ronda los 24 milisegundos. Cuando el voltaje llega al umbral, el modelo anota un impulso, la breve descarga eléctrica con que una neurona envía una señal, y baja el voltaje.

```python
R, TAU = 0.25, 24.05                          # GΩ and ms, measured in a human neuron
REST, THRESHOLD, RESET = -60.4, -45.4, -51.5  # mV

def spikes(current, adaptation=0, ms=1000, dt=0.1):
    u, w, count, last = REST, 0.0, 0, -9.0
    for step in range(int(ms / dt)):
        if step * dt - last >= 2:             # silent for 2 ms after a spike
            u += dt / TAU * (REST - u + R * (current - w))
        w -= dt / 200 * w
        if u >= THRESHOLD:
            u, w, count, last = RESET, w + adaptation, count + 1, step * dt
    return count

for current in (50, 70, 130, 210):            # pA
    print(f"{current} pA: {spikes(current)} spikes, tired {spikes(current, 36)}")
```

<pre class="gl-out" markdown="0"><code>50 pA: 0 spikes, tired 0
70 pA: 31 spikes, tired 4
130 pA: 109 spikes, tired 13
210 pA: 178 spikes, tired 25</code></pre>

Cada línea indica la corriente, el número de impulsos en un segundo y ese mismo número en un modelo que se cansa (tired). De él se habla más abajo.

## Qué le falta al modelo simple

Cansancio. Con 210 pA la neurona viva da 24 impulsos en un segundo, y el modelo, 178. Con cada impulso entra calcio en la célula y abre canales de potasio, que siguen tirando del voltaje hacia abajo por un rato. El modelo se olvida del impulso enseguida.

Alcanza con una corrección. Cada impulso agrega una corriente contraria de 36 pA, que se apaga en 200 milisegundos. Con ese cansancio el modelo da 25 impulsos, casi como la célula viva.

## En qué se distingue de una neurona artificial

| | Integración y disparo | Neurona de una red |
|---|---|---|
| Qué entrega | impulsos, uno tras otro | un número |
| El tiempo | importa, hasta el momento en que llegó la señal | no existe |
| Memoria del pasado | hasta que se escapa | ninguna |

## Quién lo ideó

Louis Lapicque, en 1907, mucho antes de que alguien registrara una sola célula. Estimulaba con corriente el nervio de una rana y notó que la membrana se comporta como un condensador que pierde. El impulso y la vuelta al inicio los agregaron otros a su ecuación, décadas después.
