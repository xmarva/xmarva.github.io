---
layout: term
permalink: /es/glossary/reward-prediction-error/
term: reward-prediction-error
title: "Error de predicción de recompensa"
aka: "Reward prediction error, RPE, señal de dopamina"
seo_title: "Error de predicción de recompensa y dopamina"
seo_description: "El error de predicción de recompensa es la diferencia entre la recompensa que llegó y la esperada. Cómo lo muestran las células de dopamina y cómo lo usa la IA."
answer: "El error de predicción de recompensa es la diferencia entre la recompensa que llegó y la que se esperaba. Si salió mejor de lo esperado, el error es mayor que cero, si salió como se esperaba, es cero, y si salió peor, menor que cero. Gracias a esa diferencia, tanto los animales como los programas aprenden qué lleva a algo bueno. En el cerebro la transmite una parte de las células que liberan dopamina, una sustancia con la que unas células nerviosas envían señales a otras. Por eso algo agradable que se esperaba del todo casi no excita a esas células."
draw:
  label: "La señal de una célula de dopamina en el momento del jugo. Un jugo inesperado más 1, uno esperado 0, un jugo prometido que no llegó menos 1."
  cells:
    - { name: "jugo que nadie esperaba", cells: ["++1,0"] }
    - { name: "jugo esperado", cells: ["+0,0"] }
    - { name: "el jugo prometido no llegó", cells: ["-−1,0"] }
  note: "El error de predicción en el momento en que se dio el jugo o se debía dar. Los números son del programa de abajo."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Qué tienen en común las células de dopamina y el aprendizaje de los programas"
sources:
  - "Schultz, W., Dayan, P., & Montague, P. R. (1997). [A neural substrate of prediction and reward](https://doi.org/10.1126/science.275.5306.1593). Science, 275, 1593–1599."
  - "Dabney, W., Kurth-Nelson, Z., Uchida, N., et al. (2020). [A distributional code for value in dopamine-based reinforcement learning](https://doi.org/10.1038/s41586-019-1924-6). Nature, 577, 671–675."
  - "Jeong, H., Taylor, A., Floeder, J. R., et al. (2022). [Mesolimbic dopamine release conveys causal associations](https://doi.org/10.1126/science.abq6740). Science, 378(6626)."
near: [ppo, reward-model, hebbian-learning, grid-cells]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-reward-prediction-error.png
og_image_alt: "Error de predicción de recompensa y dopamina"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un experimento con jugo

En los años noventa Wolfram Schultz midió en el cerebro de unos monos la actividad de células que liberan dopamina, una por una. El mono estaba sentado tranquilo, y de vez en cuando se le daba una gota de jugo.

- Al principio el jugo llegaba sin aviso, y las células respondían con una ráfaga de impulsos eléctricos.
- Más tarde empezó a encenderse una luz antes del jugo. Tras muchas repeticiones las células respondían a la luz, y al jugo ya no.
- A veces la luz se encendía y no había jugo. Justo en el momento en que debía llegar, las células dejaban de enviar impulsos.

Si la dopamina significara placer, el jugo provocaría siempre una ráfaga. En 1997 Schultz, Peter Dayan y Read Montague notaron que las células se comportan como una cantidad bien conocida en la teoría del aprendizaje automático, el error de predicción.

## La fórmula

$$\delta = r + V_2 - V_1$$

Aquí $$\delta$$ es el error y $$r$$ es la recompensa que acaba de llegar. La recompensa que se esperaba un momento antes es $$V_1$$, y la que se espera desde este momento es $$V_2$$. El error es distinto de cero en dos casos, cuando la propia recompensa es una sorpresa y cuando llega una noticia que cambia lo esperado.

Después de cada error lo esperado se mueve un poco hacia lo que ocurrió. Esta forma de aprender se llama aprendizaje por diferencias temporales.

## El mismo mono en un programa

El tiempo está dividido en momentos (*moment*). En el segundo se enciende la luz (*light*), y en el quinto se da el jugo (*juice*).

```python
import numpy as np

value = np.zeros(8)                                       # how much juice is expected from now on
LIGHT, JUICE = 2, 5                                       # the moments of the light and of the juice

def trial(juice=1.0, learn=0.2):
    surprise = np.zeros(8)
    for t in range(1, 8):
        reward = juice if t == JUICE else 0.0
        surprise[t] = reward + value[t] - value[t - 1]    # what came minus what was expected
        if t > LIGHT:                                     # before the light nothing can be known
            value[t - 1] += learn * surprise[t]
    return surprise

show = lambda s: "".join(f"{abs(v) if abs(v) < 0.05 else v:5.1f}" for v in s[1:7])
print("moment         1    2    3    4    5    6")
print("               light          juice")
print("first time ", show(trial()))
for _ in range(8): trial()
print("tenth time ", show(trial()))
for _ in range(300): trial()
print("much later ", show(trial()))
print("no juice   ", show(trial(juice=0.0)))
```

<pre class="gl-out" markdown="0"><code>moment         1    2    3    4    5    6
               light          juice
first time    0.0  0.0  0.0  0.0  1.0  0.0
tenth time    0.0  0.3  0.3  0.3  0.1  0.0
much later    0.0  1.0  0.0  0.0  0.0  0.0
no juice      0.0  1.0  0.0  0.0 -1.0  0.0</code></pre>

La primera vez (*first time*) el error está en el jugo. A la décima (*tenth time*) está repartido por todos los momentos entre la luz y el jugo. Mucho después (*much later*) está solo en la luz, porque nada la anuncia, y el jugo da cero, porque se espera. Si el jugo no se da (*no juice*), en el quinto momento sale −1. Las filas primera, tercera y cuarta son las tres situaciones que Schultz vio en las células.

## Dónde se usa en la IA

En el aprendizaje por refuerzo un programa prueba acciones y recibe una recompensa, por ejemplo puntos en un juego. El error de predicción le indica cuáles de las muchas acciones llevaron al éxito. Así aprendieron los programas a jugar al backgammon y a los juegos de Atari.

La influencia fue también en sentido contrario. En 2020 Will Dabney y sus colegas de DeepMind comprobaron en ratones una idea de la IA, que distintas células pueden hacer pronósticos distintos, unos atrevidos y otros prudentes. En las mediciones hallaron esa variedad.

## Qué se discute todavía

No todas las células de dopamina se comportan así. Unas responden al movimiento, otras a todo lo nuevo. En 2022 Huijeong Jeong y sus colegas midieron la dopamina en ratones y llegaron a la conclusión de que más bien ayuda a buscar las causas de una recompensa. La discusión sigue abierta.

La frase popular «la dopamina es la hormona de la felicidad» no encuentra aquí apoyo. Estas células avisan de que las cosas van mejor o peor de lo esperado.
