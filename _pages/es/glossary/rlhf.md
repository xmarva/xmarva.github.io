---
layout: term
permalink: /es/glossary/rlhf/
term: rlhf
title: RLHF y DPO
aka: Reinforcement learning from human feedback, aprendizaje por refuerzo con opiniones humanas
seo_title: RLHF y DPO, aprender de las preferencias humanas
seo_description: "Cómo funciona RLHF, qué es un modelo de recompensa y en qué se distingue DPO. Las pérdidas en PyTorch, qué hallaron Ziegler e InstructGPT y un modelo para probar."
answer: RLHF le enseña a un modelo el gusto de la gente. A las personas se les muestran dos respuestas a una misma pregunta, eligen la mejor, y el modelo se acostumbra a escribir lo que se elige. DPO logra lo mismo por un camino más corto, sin un modelo de recompensa aparte.
play:
  question: ¿Por qué el cielo es azul?
  pieces:
    - ¡Excelente pregunta!
    - El aire dispersa la luz azul más que la roja.
    - Del mismo modo, las olas cortas rebotan en un muelle y las largas pasan de largo.
    - El azul de 450 nm se dispersa casi seis veces más que el rojo de 700 nm.
  start: ¿Qué respuesta le gusta más? Presiónela.
  first: Ya hay una primera elección. Antes, el modelo no sabía nada de usted.
  even: Aquí el modelo solo podía adivinar, las probabilidades eran iguales.
  right: "El modelo lo esperaba, con una probabilidad del {n}."
  wrong: "Sorpresa. El modelo le daba a esta elección un {n}."
  done: El modelo está listo. De las ocho respuestas posibles, para usted elegiría esta.
  best: La mejor, según el modelo
  worst: La peor
  round: "{n} de {all}"
  taste: Lo que el modelo aprendió de su gusto
  features: [Elogiar la pregunta, Dar una comparación, Dar números]
  restart: Empezar de nuevo
  note: Es un modelo de recompensa en miniatura. Tiene tres pesos, y después de cada elección los vuelve a ajustar con la fórmula de esta página. Todo se calcula en su navegador y no se envía a ninguna parte.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Las tres etapas por las que pasa un modelo de chat"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs](https://doi.org/10.1093/biomet/39.3-4.324). *Biometrika*, 39(3–4), 324–345."
  - "Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., & Amodei, D. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
  - "Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., & Irving, G. (2019). [Fine-tuning language models from human preferences](https://arxiv.org/abs/1909.08593). arXiv."
  - "Ouyang, L., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [lora, prompt-tuning, beam-search, qlora]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-rlhf.png
og_image_alt: RLHF y DPO, aprender de las preferencias humanas
last_modified_at: 2026-12-28
---

{% include glossary/rlhf.liquid %}

## Cómo se hace

1. Se toma un modelo que ya sabe responder y se le piden varias respuestas a cada pregunta.
2. Las personas comparan las respuestas de dos en dos. Para Llama 2 se reunieron 1 418 091 comparaciones.
3. Con ellas se entrena un modelo de recompensa. Lee una respuesta y le pone una nota.
4. El modelo de lenguaje se sigue entrenando, por refuerzo, para que sus notas suban, sin dejar que se aleje mucho de lo que era.

## Cómo una elección se vuelve una nota

$$P(a \text{ gana a } b) = \sigma\big(r(a) - r(b)\big) \qquad L = -\log \sigma\big(r(a) - r(b)\big)$$

Aquí $$r$$ es la nota de una respuesta y $$\sigma$$, la sigmoide. Solo importa la diferencia, y cuanto mayor es, más segura es la predicción. Ralph Bradley y Milton Terry lo idearon en 1952, mucho antes de que las computadoras opinaran.

## En qué se distingue DPO {#rlhf-vs-dpo}

| | RLHF | DPO |
|---|---|---|
| Datos | comparaciones de respuestas | las mismas |
| Modelo de recompensa | se entrena aparte | no hace falta |
| Cómo aprende el modelo de lenguaje | escribe respuestas nuevas y recibe notas | lee pares ya hechos, como en un entrenamiento común |
| Ejemplos | InstructGPT, Llama 2-Chat | TinyLlama-Chat |

```python
import torch
import torch.nn.functional as F


def reward_loss(better, worse):  # the reward model's scores of the two answers
    return -F.logsigmoid(better - worse).mean()


def dpo_loss(better, worse, old_better, old_worse, beta=0.1):
    # log-probabilities of the two answers: of the model in training and of its frozen copy
    gain = (better - old_better) - (worse - old_worse)
    return -F.logsigmoid(beta * gain).mean()


t = torch.tensor
print(reward_loss(t([2.0]), t([0.5])))  # the scores agree with the person
print(reward_loss(t([0.5]), t([2.0])))  # and disagree
print(dpo_loss(t([-40.0]), t([-42.0]), t([-40.0]), t([-42.0])))  # before the first step
print(dpo_loss(t([-35.0]), t([-50.0]), t([-40.0]), t([-42.0])))  # the better one grew likelier
```

<pre class="gl-out" markdown="0"><code>tensor(0.2014)
tensor(1.7014)
tensor(0.6931)
tensor(0.2410)</code></pre>

Cuanto mejor adivina el modelo de recompensa lo que eligió la persona, menor es la pérdida. En DPO empieza en $$\log 2 \approx 0{,}6931$$, porque el modelo y su copia congelada todavía son iguales.

## Qué mostraron los primeros trabajos

- **Christiano y sus colegas, 2017.** Un programa aprendió a jugar a los juegos de Atari y a mover robots simulados a partir de comparaciones de videos cortos. Las personas vieron menos del uno por ciento de lo que hacía.
- **Ziegler y sus colegas, 2019, Fine-Tuning Language Models from Human Preferences.** El mismo método, aplicado a un modelo de lenguaje. Para cambiar el estilo de un relato bastaron 5000 comparaciones, y el 86% de las veces la gente prefirió el modelo nuevo al original. Los resúmenes pidieron 60 000, y el modelo se aficionó a copiar frases enteras.
- **InstructGPT, 2022.** A la gente le gustaron más las respuestas de un modelo de 1300 millones de parámetros que las de GPT-3, que tiene 175 000 millones.

## Cuánto coinciden las personas

A menudo, aunque no siempre. Quienes anotaron los datos de InstructGPT coincidieron entre sí el 73% de las veces. Los autores del trabajo de Ziegler, al elegir la mejor de cuatro respuestas, coincidieron en cerca del 60%. El modelo hereda el gusto de las personas consultadas, con sus desacuerdos incluidos.
