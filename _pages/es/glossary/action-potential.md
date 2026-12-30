---
layout: term
permalink: /es/glossary/action-potential/
term: action-potential
title: "Potencial de acción"
aka: "Action potential, impulso nervioso, espiga"
seo_title: "Potencial de acción, cómo dispara una célula nerviosa"
seo_description: "Un potencial de acción es un breve pulso eléctrico, siempre de la misma altura. Las ecuaciones de Hodgkin y Huxley en Python muestran el umbral."
answer: "Un potencial de acción es un breve pulso eléctrico con el que una célula nerviosa envía una señal. El voltaje de su membrana salta unos 100 milivoltios y vuelve en una o dos milésimas de segundo. Un pulso ocurre entero o no ocurre. Por eso la fuerza de una sensación se codifica en la frecuencia de los pulsos y en la cantidad de células que participan."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Espigas registradas en una neurona humana viva y en sus modelos"
sources:
  - "Hodgkin, A. L., & Huxley, A. F. (1952). [A quantitative description of membrane current and its application to conduction and excitation in nerve](https://doi.org/10.1113/jphysiol.1952.sp004764). Journal of Physiology, 117(4), 500–544."
  - "Attwell, D., & Laughlin, S. B. (2001). [An energy budget for signaling in the grey matter of the brain](https://doi.org/10.1097/00004647-200110000-00001). Journal of Cerebral Blood Flow and Metabolism, 21(10), 1133–1145."
near: [neuron, myelin, synapse, integrate-and-fire]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-action-potential.png
og_image_alt: "Potencial de acción, cómo dispara una célula nerviosa"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/action-potential.liquid %}

## El umbral

En reposo una célula nerviosa está cargada como una pila diminuta. Por dentro es unos 65 milivoltios más negativa que por fuera. Unas bombas de la membrana, la envoltura de la célula, sacan partículas de sodio y meten partículas de potasio sin parar, y unas y otras tienen carga positiva. En eso se va una gran parte de la energía del cerebro.

¿Qué pasa si se empuja la célula con una corriente? En 1952 Alan Hodgkin y Andrew Huxley lo describieron con ecuaciones, después de medir el axón gigante de un calamar, que tiene medio milímetro de grosor. Resolvamos esas ecuaciones.

```python
from math import exp

def spike_height(push, ms=30, dt=0.01):
    """The equations of Hodgkin and Huxley: a push of current for 1 ms, then we only watch."""
    v, m, h, n = -65.0, 0.053, 0.596, 0.318          # voltage; sodium gate, its plug, potassium gate
    top = v
    for step in range(int(ms / dt)):
        am, bm = 0.1 * (v + 40.001) / (1 - exp(-(v + 40.001) / 10)), 4 * exp(-(v + 65) / 18)
        ah, bh = 0.07 * exp(-(v + 65) / 20), 1 / (1 + exp(-(v + 35) / 10))
        an, bn = 0.01 * (v + 55.001) / (1 - exp(-(v + 55.001) / 10)), 0.125 * exp(-(v + 65) / 80)
        m, h, n = m + dt * (am * (1 - m) - bm * m), h + dt * (ah * (1 - h) - bh * h), n + dt * (an * (1 - n) - bn * n)
        current = push if step * dt < 1 else 0
        v += dt * (current - 120 * m**3 * h * (v - 50) - 36 * n**4 * (v + 77) - 0.3 * (v + 54.4))
        top = max(top, v)
    return top

for push in (3, 6, 7, 10, 20, 40):
    print(f"push {push:2}   voltage rises from -65 to {spike_height(push):5.0f} mV")
```

<pre class="gl-out" markdown="0"><code>push  3   voltage rises from -65 to   -63 mV
push  6   voltage rises from -65 to   -60 mV
push  7   voltage rises from -65 to    36 mV
push 10   voltage rises from -65 to    40 mV
push 20   voltage rises from -65 to    41 mV
push 40   voltage rises from -65 to    42 mV</code></pre>

*Push* es la fuerza del empujón, y *voltage rises from … to*, «el voltaje sube de … a». Mire entre 6 y 7. Tras un empujón de 6 el voltaje sube 5 milivoltios y se apaga. Tras uno de 7 se dispara 100. Y a partir de ahí casi no importa la fuerza: con 40 el pulso es casi igual que con 7. Se llama ley del todo o nada.

## Qué ocurre en la membrana

En la membrana hay compuertas que se abren cuando sube el voltaje.

Primero se abren las de sodio. El sodio entra de golpe, el voltaje sube, y por eso se abren aún más compuertas. Es una avalancha, y por eso el pulso siempre es completo.

En menos de un milisegundo las compuertas de sodio se taponan y se abren las de potasio, más lentas. El potasio sale y devuelve el voltaje al reposo. Durante un par de milisegundos la célula no puede volver a disparar, así que su límite son unos cientos de pulsos por segundo.

Por el camino el pulso abre compuertas en el tramo siguiente del axón, ese en el siguiente, y así hasta el final. No se debilita ni en un metro. En las fibras con [mielina](/glossary/myelin/) esto es más rápido.

## Cómo se codifica la fuerza

Si todos los pulsos son iguales, ¿cómo distinguimos una caricia de un golpe? Un roce suave da unos pocos pulsos por segundo; uno fuerte, decenas o cientos, y responden más células.

En las redes neuronales artificiales esto se simplificó. Sus neuronas dan un número como 3,7, que se puede entender como la frecuencia de los pulsos. También hay redes con pulsos de verdad. Los chips especiales para ellas gastan poca energía, porque una célula callada casi no consume nada. El modelo más simple de una neurona así es el de [integración y disparo](/glossary/integrate-and-fire/).

## Dónde aparece en la vida

Los dentistas aprovechan este mecanismo. La lidocaína tapona las compuertas de sodio en el nervio de un diente, no surgen pulsos y el dolor no llega al cerebro. El veneno del pez globo, la tetrodotoxina, también las tapona, pero en todo el cuerpo, y eso puede detener la respiración.
