---
layout: term
permalink: /es/glossary/free-energy-principle/
term: free-energy-principle
title: "Principio de energía libre"
aka: "Free energy principle, FEP, principio de Friston"
seo_title: "Principio de energía libre de Friston, en pocas palabras"
seo_description: "El principio de energía libre dice que los seres vivos evitan lo inesperado. Qué es la energía libre, un cálculo en Python y las críticas."
answer: "El principio de energía libre es la idea de Karl Friston de que todo ser vivo procura quedarse en los estados que son habituales para él. Un pez se mantiene en el agua, y una persona conserva una temperatura de unos 37 grados. Para eso hay que evitar sorpresas, pero un ser vivo no puede calcular directamente lo sorprendente que es lo que ocurre. Según Friston, reduce otra cantidad, la energía libre, que sí se puede calcular y nunca es menor que la sorpresa. El nombre viene de la física, pero aquí se trata de una cantidad de la estadística."
draw:
  label: "Energía libre con cuatro grados de seguridad en que llovió. Con el 5 por ciento 1,74, con el 30 por ciento 1,16, con el 66 por ciento 0,89, la menor, y con el 95 por ciento 1,14."
  rows:
    - { name: "5%", width: 100, text: "1,74", rest: true }
    - { name: "30%", width: 67, text: "1,16", rest: true }
    - { name: "66%", width: 51, text: "0,89" }
    - { name: "95%", width: 66, text: "1,14", rest: true }
  note: "Usted ve la calle mojada y se pregunta si ha llovido. A la izquierda está la probabilidad que usted da a que haya llovido, y la barra muestra la energía libre. Es menor con el 66%, que es también la respuesta correcta según la regla de Bayes."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "El principio completo, con fórmulas, experimentos y objeciones"
sources:
  - "Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) Nature Reviews Neuroscience, 11, 127–138."
  - "Isomura, T., Kotani, K., Jimbo, Y., & Friston, K. J. (2023). [Experimental validation of the free-energy principle with in vitro neural networks](https://doi.org/10.1038/s41467-023-40141-z). Nature Communications, 14, 4547."
  - "Aguilera, M., Millidge, B., Tschantz, A., & Buckley, C. L. (2022). [How particular is the physics of the free energy principle?](https://doi.org/10.1016/j.plrev.2021.11.001) Physics of Life Reviews, 40, 24–50."
near: [surprisal, active-inference, markov-blanket, predictive-coding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-free-energy-principle.png
og_image_alt: "Principio de energía libre de Friston, en pocas palabras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Tres maneras de sorprenderse menos

Supongamos que usted entra en una habitación y hace más frío de lo que esperaba. La diferencia entre lo esperado y lo sentido se puede quitar de tres maneras.

1. **Cambiar de opinión.** Estará abierta la ventana. Es la percepción.
2. **Recordarlo para el futuro.** En esta habitación siempre hace frío. Es el aprendizaje.
3. **Cambiar el mundo.** Levantarse y cerrar la ventana. Es la acción, y Friston la llama [inferencia activa](/glossary/active-inference/).

Normalmente estas tres cosas se estudian por separado. El principio las describe de una misma manera, como una reducción de la energía libre.

## Qué es la energía libre

Usted mira por la ventana y ve la calle mojada. ¿Ha llovido? Tiene una opinión, digamos que le da a la lluvia una probabilidad del 30%. ¿Es buena esa opinión?

$$F = S + D$$

$$S$$ es la [sorpresa](/glossary/surprisal/) de la calle mojada, un número que muestra lo raro que es para usted verla así. $$D$$ es lo lejos que está su opinión de la mejor posible, la que da la regla de Bayes, que calcula cuánto cambiar de opinión ante un dato nuevo. Nunca es menor que cero. $$F$$ es la energía libre.

En la vida, lo que vemos tiene demasiadas causas posibles, y no se pueden calcular $$S$$ y $$D$$ por separado. Pero su suma se puede calcular con lo que sí sabe, con qué frecuencia llueve y con qué frecuencia está mojada la calle con lluvia y sin ella. Es lo que hace el programa de abajo. En él solo hay dos causas, la lluvia u otra cosa, así que para comprobarlo puede calcular también $$S$$.

```python
import numpy as np

rain = 0.3                                                # it rains on 30% of the days
wet_if_rain, wet_if_dry = 0.9, 0.2                        # how often the street is wet with rain and without it
joint = np.array([rain * wet_if_rain, (1 - rain) * wet_if_dry])     # wet and rain, wet and no rain
surprise = -np.log(joint.sum())                           # how unexpected a wet street is

print("belief in rain  free energy")
for q in (0.05, 0.30, 0.50, 0.66, 0.80, 0.95):
    belief = np.array([q, 1 - q])
    free = (belief * (np.log(belief) - np.log(joint))).sum()
    print(f"{q:14.0%}  {free:11.3f}")
print(f"surprise of a wet street {surprise:.3f}")
print(f"exact belief by Bayes’ rule {joint[0] / joint.sum():.0%}")
```

<pre class="gl-out" markdown="0"><code>belief in rain  free energy
            5%        1.735
           30%        1.158
           50%        0.945
           66%        0.892
           80%        0.940
           95%        1.144
surprise of a wet street 0.892
exact belief by Bayes’ rule 66%</code></pre>

A la izquierda está la probabilidad que usted da a la lluvia (*belief in rain*), y a la derecha, la energía libre (*free energy*). Llueve el 30% de los días. Si usted le da un 5%, la energía libre es grande, y con el 66% es la menor e igual a la propia sorpresa de la calle mojada (*surprise of a wet street*), 0,892. El programa usa el logaritmo natural, en bits serían 1,29. La regla de Bayes da el mismo 66% (*exact belief by Bayes’ rule*). Así que se puede llegar a la conclusión correcta simplemente cambiando de opinión hasta que el número deje de bajar.

De la misma manera se entrenan los autocodificadores variacionales, unos programas que aprenden con ejemplos a crear, por ejemplo, imágenes nuevas. Allí el mismo número se toma con el signo contrario y se llama ELBO.

## Una habitación oscura

Si los seres vivos evitan las sorpresas, ¿por qué no nos quedamos todos en una habitación oscura y silenciosa donde no pasa nada? Friston responde que la sorpresa depende de lo que se espera. Una persona espera comida, conversación y luz, así que un día en una habitación oscura será para ella muy sorprendente.

## Qué se ha comprobado

En 2023 Takuya Isomura, Friston y sus colegas cultivaron en un recipiente células nerviosas de rata y les enviaron señales. Un modelo basado en este principio, ajustado con las 10 primeras sesiones, predijo cómo cambiarían las conexiones entre las células durante las 90 siguientes, con un error menor del 4%. Es un resultado serio, aunque se trata de células en un recipiente y de una sola tarea.

## Qué se le critica

- **No se puede refutar.** Lo admite el propio Friston. En su opinión es un principio general, como algunos principios de la física, y solo se pueden comprobar las teorías concretas construidas sobre él, como la [codificación predictiva](/glossary/predictive-coding/).
- **Explica demasiado.** Si cualquier conducta encaja con el principio, dice poco sobre por qué esa conducta es como es.
- **Las matemáticas no siempre funcionan.** En 2022 Miguel Aguilera y sus colegas comprobaron el razonamiento matemático en sistemas sencillos y vieron que las condiciones necesarias se cumplen pocas veces.
