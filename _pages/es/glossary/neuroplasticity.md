---
layout: term
permalink: /es/glossary/neuroplasticity/
term: neuroplasticity
title: "Neuroplasticidad"
aka: "Neuroplasticity, plasticidad cerebral"
seo_title: "Neuroplasticidad, cómo la práctica cambia el cerebro"
seo_description: "La neuroplasticidad es la capacidad del cerebro de cambiar sus conexiones. Los taxistas de Londres, un dedo perdido y un modelo en Python con 60 células."
answer: "La neuroplasticidad es la capacidad del cerebro de cambiar sus conexiones por lo que hacemos y por lo que nos ocurre. Los contactos entre células nerviosas se fortalecen o se debilitan, aparecen otros nuevos, y hay zonas de la corteza que asumen otro trabajo. Así aprendemos y así se recuperan las personas tras un derrame cerebral. El cerebro cambia toda la vida, solo que en la infancia lo hace más rápido."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Cómo una neurona cambia sus conexiones mientras aprende"
sources:
  - "Maguire, E. A., Gadian, D. G., Johnsrude, I. S., et al. (2000). [Navigation-related structural change in the hippocampi of taxi drivers](https://doi.org/10.1073/pnas.070039597). PNAS, 97(8), 4398–4403."
  - "Woollett, K., & Maguire, E. A. (2011). [Acquiring \"the Knowledge\" of London's layout drives structural brain changes](https://doi.org/10.1016/j.cub.2011.11.018). Current Biology, 21(24), 2109–2114."
  - "Merzenich, M. M., Nelson, R. J., Stryker, M. P., et al. (1984). [Somatosensory cortical map changes following digit amputation in adult monkeys](https://doi.org/10.1002/cne.902240408). Journal of Comparative Neurology, 224(4), 591–605."
  - "Elbert, T., Pantev, C., Wienbruch, C., et al. (1995). [Increased cortical representation of the fingers of the left hand in string players](https://doi.org/10.1126/science.270.5234.305). Science, 270(5234), 305–307."
near: [long-term-potentiation, critical-period, hippocampus, hebbian-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-neuroplasticity.png
og_image_alt: "Neuroplasticidad, cómo la práctica cambia el cerebro"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/neuroplasticity.liquid %}

## Londres en la cabeza

Para conducir un taxi negro en Londres hay que aprender de memoria unas 25 000 calles. Lleva tres o cuatro años, y cerca de la mitad de los candidatos abandona.

En 2000 Eleanor Maguire y sus colegas compararon el cerebro de los taxistas con el de otras personas. En los taxistas era mayor la parte posterior del [hipocampo](/glossary/hippocampus/), que nos ayuda a orientarnos, y cuantos más años llevaban al volante, mayor era. Pero ¿y si las personas con ese cerebro simplemente se hacen taxistas más a menudo?

Para comprobarlo, examinaron a 79 principiantes antes de la formación y unos años después. Al principio no había diferencia. Después esa parte había crecido en quienes aprobaron el examen. En quienes no aprobaron no había cambiado.

## De quién es el lugar

La superficie del cuerpo está dispuesta en la corteza como un mapa, y cada dedo tiene su parte. En 1984 Michael Merzenich y sus colegas observaron qué ocurre en un mono que ha perdido un dedo. Al cabo de unos meses, su parte respondía al roce de los dedos vecinos.

Para eso basta una regla sencilla. Cada célula responde a un lugar de la mano. En cada roce, la célula que mejor responde y sus vecinas cambian un poco, y su lugar se acerca al del roce. Probémoslo con 60 células.

```python
import numpy as np

rng = np.random.default_rng(0)
cells = np.linspace(0, 5, 60)                       # 60 cells in a row, each answers to one place on the hand

def live(cells, touches):
    """The cell that answers best, and its neighbours in the row, move a little towards every touch."""
    cells = cells.copy()
    for touch in touches:
        best = np.argmin(abs(cells - touch))
        near = np.exp(-((np.arange(len(cells)) - best) ** 2) / 8)
        cells += 0.05 * near * (touch - cells)
    return cells

def share(cells):
    return [int(((cells >= f) & (cells < f + 1)).sum()) for f in range(5)]

hand = live(cells, rng.uniform(0, 5, 20_000))
no_third = [t for t in rng.uniform(0, 5, 20_000) if not 2 <= t < 3]
print("fingers               1   2   3   4   5")
print("an ordinary hand  ", "".join(f"{n:4d}" for n in share(hand)))
print("the third is gone ", "".join(f"{n:4d}" for n in share(live(hand, no_third))))
second = np.where(rng.random(20_000) < 0.6, rng.uniform(1, 2, 20_000), rng.uniform(0, 5, 20_000))
print("much work for 2   ", "".join(f"{n:4d}" for n in share(live(hand, second))))
```

<pre class="gl-out" markdown="0"><code>fingers               1   2   3   4   5
an ordinary hand     11  13  12  13  11
the third is gone    14  14   3  15  14
much work for 2       6  29   8   9   8</code></pre>

En la tabla están los números de los dedos (*fingers*) y las células de cada uno. *An ordinary hand* es una mano común; *the third is gone*, falta el tercer dedo; *much work for 2*, el segundo trabaja mucho. La mano común se reparte casi por igual. Sin el tercer dedo, 9 de sus 12 células han pasado a los demás. Y si la mayor parte del trabajo la hace el segundo, le tocan 29 células de 60. En los violinistas se ve algo parecido. La zona de la mano izquierda, cuyos dedos pisan las cuerdas, es mayor que en quienes no tocan.

## Lo que no puede hacer

Se suele decir que el cerebro se puede reconstruir de cualquier manera. No es así.

Tras un derrame las personas vuelven a aprender a caminar y a hablar, pero rara vez del todo. Las células muertas casi nunca vuelven. Las zonas sanas asumen parte del trabajo, y para eso hace falta muchísima práctica.

La mejora suele ser estrecha. Quien se entrena con juegos de memoria mejora en esos juegos, pero casi en nada más. Y no todo cambio es útil. El dolor crónico y la adicción también son huellas de un aprendizaje.

## Lo mismo en la IA

Los pesos de una red neuronal también cambian, pero por lo general solo durante el entrenamiento. Después se congelan, y un chatbot no aprende de la conversación con usted. Si se sigue entrenando con datos nuevos, la red pierde pronto las habilidades antiguas. Se llama olvido catastrófico. Cómo consigue el cerebro aprender toda la vida sin perder lo que sabía es una de las preguntas más interesantes para ambas ciencias.
