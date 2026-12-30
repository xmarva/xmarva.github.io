---
layout: term
permalink: /es/glossary/markov-blanket/
term: markov-blanket
title: "Manta de Markov"
aka: "Markov blanket, frontera de Markov"
seo_title: "Manta de Markov, dónde acaba un cuerpo y empieza el mundo"
seo_description: "La manta de Markov es lo que basta saber para que todo lo demás no añada nada. Un ejemplo con la piel y el frío, código en Python y la idea de Friston."
answer: "La manta de Markov es un conjunto de cantidades que separa una parte de un sistema de todo lo demás. Si se sabe qué ocurre en la manta, los datos sobre el resto ya no añaden nada. En una célula viva ese papel podría hacerlo su envoltura, la membrana, porque lo de fuera influye en lo de dentro solo a través de ella. El término lo introdujo Judea Pearl en 1988 para cálculos con probabilidades. Más tarde Karl Friston propuso definir así el límite de lo vivo, y todavía se discute."
draw:
  label: "Relación entre el tiempo que hace y el interior de un cuerpo. 0,69 por sí sola y 0,00 cuando se conoce el estado de la piel."
  rows:
    - { name: "por sí sola", width: 69, text: "0,69", rest: true }
    - { name: "con la piel conocida", width: 1, text: "0,00" }
  note: "Con qué fuerza se relaciona el interior de un cuerpo inventado con el tiempo que hace, de 0 a 1. Cuando se sabe cómo estaban la piel y el interior un momento antes, saber qué tiempo hace no añade nada."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Para qué necesita Friston la manta y qué le objetan los filósofos"
sources:
  - "Friston, K. (2013). [Life as we know it](https://doi.org/10.1098/rsif.2013.0475). Journal of the Royal Society Interface, 10(86)."
  - "Bruineberg, J., Dołęga, K., Dewhurst, J., & Baltieri, M. (2022). [The emperor’s new Markov blankets](https://doi.org/10.1017/S0140525X21002351). Behavioral and Brain Sciences, 45."
near: [free-energy-principle, active-inference, surprisal, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-markov-blanket.png
og_image_alt: "Manta de Markov, dónde acaba un cuerpo y empieza el mundo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un ejemplo con la piel

Fuera hace frío, la piel se enfría, y después baja la temperatura por dentro. El tiempo que hace fuera influye en el interior solo a través de la piel. Así que para predecir qué pasará dentro en un momento basta con saber cómo están ahora la piel y el propio interior. Saber qué tiempo hace ya no añade nada.

Comprobémoslo con un cuerpo inventado. El tiempo actúa sobre la piel, la piel sobre el interior, y el interior de nuevo sobre la piel.

```python
import numpy as np

rng = np.random.default_rng(0)
outside, skin, inside = np.zeros(200_000), np.zeros(200_000), np.zeros(200_000)
for t in range(1, 200_000):                                  # the inside meets the weather only through the skin
    outside[t] = 0.95 * outside[t - 1] + rng.normal()
    skin[t] = 0.5 * skin[t - 1] + 0.3 * outside[t - 1] + 0.2 * inside[t - 1] + rng.normal()
    inside[t] = 0.8 * inside[t - 1] + 0.2 * skin[t - 1] + rng.normal(0, 0.3)

now, before = inside[1:], np.stack([inside[:-1], skin[:-1]], 1)
weather = outside[:-1]
print(f"weather and inside              {np.corrcoef(outside, inside)[0, 1]:.2f}")

def rest(values, known):                                     # what is left of the values when the known part is taken away
    known = np.column_stack([known, np.ones(len(known))])
    return values - known @ np.linalg.lstsq(known, values, rcond=None)[0]

link = np.corrcoef(rest(now, before), rest(weather, before))[0, 1]
print(f"the same when the skin is known {abs(link):.2f}")
```

<pre class="gl-out" markdown="0"><code>weather and inside              0.69
the same when the skin is known 0.00</code></pre>

El primer número (*weather and inside*, «el tiempo que hace y el interior») es la correlación, que va de 0, cuando no hay relación, a 1, cuando es completa. El interior cambia claramente según el tiempo que hace, 0,69. Para el segundo (*the same when the skin is known*, «lo mismo cuando se conoce la piel») el programa tuvo en cuenta cómo estaban la piel y el interior un momento antes. De la relación no quedó nada, 0,00. En este programa la piel es una manta de Markov.

## La manta de Pearl

Pearl dibujaba esquemas en los que las flechas van de las causas a los efectos. En un esquema así, la manta de cualquier cantidad consta de tres grupos.

- **Sus causas.** En un césped mojado son la lluvia y el riego.
- **Sus efectos.** Los zapatos mojados.
- **Las otras causas de esos mismos efectos.** Los zapatos también pudieron mojarse en un charco.

Si se sabe todo eso, se puede olvidar el resto del esquema. En la práctica es útil. Supongamos que una tabla tiene mil columnas y hay que predecir una. Basta con encontrar su manta y dejar fuera las demás.

## La manta de Friston

En 2013 Karl Friston propuso ver en ella el límite de lo vivo. La manta tiene dos partes, los sentidos y las acciones. En los sentidos influye el mundo, y el interior no los cambia directamente. En las acciones influye el interior, y ellas cambian el mundo. Dentro de este límite está todo lo que se puede llamar «yo».

Según su razonamiento, todo lo que tiene un límite así y no se deshace se comporta como si hiciera suposiciones sobre el mundo exterior. Es una parte del [principio de energía libre](/glossary/free-energy-principle/).

## Qué se objeta

En 2022 el filósofo Jelle Bruineberg y sus colegas señalaron que con un mismo nombre se llama a dos cosas distintas. La manta de Pearl es una herramienta, pertenece a nuestro esquema del mundo. Friston habla de un límite real en la naturaleza. Que haya una línea en un esquema no significa que la haya en el mundo.

Hay además una dificultad práctica. Un mismo sistema se puede dividir con mantas de muchas maneras. Tiene una la célula, otra el órgano, otra la persona y, si se quiere, otra una pareja que baila. Cuál de ellos es un ser aparte no lo dicen las matemáticas.
