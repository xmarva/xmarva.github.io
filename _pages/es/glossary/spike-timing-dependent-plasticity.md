---
layout: term
permalink: /es/glossary/spike-timing-dependent-plasticity/
term: spike-timing-dependent-plasticity
title: "Plasticidad dependiente del tiempo de los pulsos"
aka: "Spike-timing-dependent plasticity, STDP"
seo_title: "STDP, cuando los milisegundos deciden qué se aprende"
seo_description: "En la STDP un contacto se refuerza si su señal llegó justo antes de la respuesta de la célula. En Python se ve cómo una célula aprende a predecir."
answer: "La plasticidad dependiente del tiempo de los pulsos es una regla por la que un contacto entre células nerviosas cambia según cuál de las dos se activó primero. Si la señal llegó unos milisegundos antes de la respuesta de la célula receptora, el contacto se refuerza. Si llegó después, se debilita. Así una célula aprende a notar lo que precede a los sucesos importantes. Su nombre corto es STDP."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo una sola neurona aprende del orden de las señales"
sources:
  - "Bi, G. Q., & Poo, M. M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). Journal of Neuroscience, 18(24), 10464–10472."
  - "Markram, H., Lübke, J., Frotscher, M., & Sakmann, B. (1997). [Regulation of synaptic efficacy by coincidence of postsynaptic APs and EPSPs](https://doi.org/10.1126/science.275.5297.213). Science, 275(5297), 213–215."
  - "Song, S., Miller, K. D., & Abbott, L. F. (2000). [Competitive Hebbian learning through spike-timing-dependent synaptic plasticity](https://doi.org/10.1038/78829). Nature Neuroscience, 3(9), 919–926."
near: [hebbian-learning, long-term-potentiation, integrate-and-fire, classical-conditioning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-spike-timing-dependent-plasticity.png
og_image_alt: "STDP, cuando los milisegundos deciden qué se aprende"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/spike-timing-dependent-plasticity.liquid %}

## Causa y coincidencia

Usted oyó un clic y enseguida se encendió la luz. Lo más probable es que fuera el interruptor. Si el clic se oye después de encenderse la luz, no puede ser la causa.

Una sinapsis razona de forma parecida, solo que su «enseguida» es mucho más corto. En 1998 Guo-qiang Bi y Mu-ming Poo cultivaron en una placa células nerviosas de rata e hicieron disparar a dos conectadas con un retraso exacto, sesenta veces seguidas.

Cuando la primera disparaba hasta 20 milisegundos antes que la segunda, el contacto entre ellas se reforzaba. Cuando disparaba hasta 20 milisegundos después, se debilitaba. Con un intervalo mayor no cambiaba nada.

## Una célula que aprende a darse prisa

¿Qué resulta de una regla así? Supongamos que una célula recibe veinte señales, una cada dos milisegundos, siempre en el mismo orden. Las suma y responde cuando ha reunido bastantes. Tras cada repetición todos los contactos cambian según la regla.

```python
import math

arrive = [2 * i for i in range(20)]                 # 20 inputs, one every 2 ms
strength = [1.0] * 20
threshold = 10

def fires(strength):
    total = 0
    for t, s in zip(arrive, strength):
        total += s
        if total >= threshold:
            return t

for repeat in range(61):
    spike = fires(strength)
    if repeat in (0, 10, 20, 40, 60):
        print(f"repeat {repeat:2d}: the cell answers after {spike:2d} ms")
    for i, t in enumerate(arrive):
        gap = spike - t
        if gap >= 0:                                # came before the answer: stronger
            strength[i] += 0.05 * math.exp(-gap / 20)
        else:                                       # came too late: weaker
            strength[i] -= 0.05 * math.exp(gap / 20)
        strength[i] = min(max(strength[i], 0), 2)
```

<pre class="gl-out" markdown="0"><code>repeat  0: the cell answers after 18 ms
repeat 10: the cell answers after 14 ms
repeat 20: the cell answers after 12 ms
repeat 40: the cell answers after  8 ms
repeat 60: the cell answers after  8 ms</code></pre>

*Repeat* es el número de repetición, y *the cell answers after … ms*, los milisegundos que tarda la célula en responder. Al principio respondía a los 18 milisegundos, cuando había llegado la mitad de las señales. Tras cuarenta repeticiones bastaban 8. Las primeras señales se habían hecho fuertes, porque cada vez quedaban antes de la respuesta, y la respuesta se acercaba más y más al principio.

La célula ha aprendido a reconocer el suceso por sus primeras señales. Nadie le dijo que eso fuera útil.

## Dónde hace falta

**El orden de los sucesos.** En el cerebro de una rata hay [células de lugar](/glossary/place-cells/), y cada una se activa en un punto del camino. Si la rata recorre cada día el mismo camino, cada célula empieza a activarse un poco antes de que la rata llegue a su punto.

**El oído.** Una lechuza encuentra un ratón a oscuras por diferencias de millonésimas de segundo entre sus dos oídos. Sus conexiones tienen que estar ajustadas con gran precisión.

**Los chips.** La regla no necesita una señal de error común, cada contacto mira solo a las dos células que une. Es cómodo para los chips que trabajan con pulsos, como Loihi, de Intel.

## Lo que aún no está claro

En una placa todo parece ordenado. En un cerebro vivo las células disparan en series densas e irregulares, y la regla simple a menudo no funciona sin añadidos. El resultado depende de la frecuencia de los pulsos, del lugar en la [dendrita](/glossary/dendrite/) y de sustancias como la [dopamina](/glossary/dopamine/). Por eso hoy la STDP se considera uno de los ingredientes del aprendizaje.
