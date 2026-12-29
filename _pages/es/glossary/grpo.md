---
layout: term
permalink: /es/glossary/grpo/
term: grpo
title: GRPO
aka: Group relative policy optimization, aprendizaje por refuerzo para razonar
seo_title: GRPO, cómo un modelo aprende de sus propios intentos
seo_description: "Cómo funciona GRPO y en qué se distingue de PPO y DPO, qué es RLVR y cómo se hace trampa con la recompensa. Ocho intentos con notas que se cambian."
answer: GRPO es una forma de entrenar un modelo con recompensas por sus respuestas. El modelo resuelve un problema varias veces, y cada intento se compara con el promedio del grupo. Aprende a repetir los que están por encima y a dejar los que quedan por debajo.
play:
  says: "Respuestas correctas {right} de 8. Cuanto más raro es el acierto, con más fuerza se premia."
  easy: Todos acertaron, no hay con qué comparar, y el problema no enseña nada.
  hard: Nadie acertó, y el problema tampoco enseña nada.
  note: Ocho intentos de resolver un problema. Presione una respuesta para cambiarle la nota. A la derecha está la fuerza con que empujarán al modelo hacia esa respuesta o lejos de ella.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo un modelo aprende primero de las notas de las personas y después de recompensas automáticas"
sources:
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
  - "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "Yu, Q., Zhang, Z., Zhu, R., et al. (2025). [DAPO: an open-source LLM reinforcement learning system at scale](https://arxiv.org/abs/2503.14476). arXiv."
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
near: [rlhf, reward-model, test-time-compute, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-grpo.png
og_image_alt: GRPO, cómo un modelo aprende de sus propios intentos
last_modified_at: 2026-12-29
---

{% include glossary/grpo.liquid %}

## La fórmula

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

Aquí $$r_i$$ es la recompensa del intento, mean es el promedio del grupo y std, la dispersión de sus recompensas. Si $$A_i$$ es mayor que cero, la probabilidad de cada token del intento sube; si es menor, baja.

```python
import torch

rewards = torch.tensor([1., 0., 0., 1., 0., 0., 0., 0.])   # eight answers to one problem

def advantages(r):
    return (r - r.mean()) / (r.std(correction=0) + 1e-6)

print(advantages(rewards))
print(advantages(torch.ones(8)))                           # everyone is right
```

<pre class="gl-out" markdown="0"><code>tensor([ 1.7320, -0.5773, -0.5773, 1.7320, -0.5773, -0.5773, -0.5773, -0.5773])
tensor([0., 0., 0., 0., 0., 0., 0., 0.])</code></pre>

La última línea muestra el punto débil. Los problemas demasiado fáciles o demasiado difíciles solo dan ceros. Por eso DAPO, una versión posterior del método, simplemente los descarta.

## PPO {#ppo}

Antes de GRPO el método principal era PPO, proximal policy optimization. Compara la recompensa con la predicción de otra red, el crítico, que suele ser tan grande como el propio modelo y ocupa la misma memoria. GRPO lo cambió por el promedio del grupo. De PPO quedó la prudencia, y en un paso el modelo no puede alejarse demasiado de lo que era.

| | De dónde sale la nota | Qué hay que tener en memoria |
|---|---|---|
| PPO | un [modelo de recompensa](/glossary/rlhf/) y un crítico | hasta cuatro redes, el propio modelo, su copia anterior, el modelo de recompensa y el crítico |
| GRPO | la comparación dentro del grupo | lo mismo, pero sin crítico |
| [DPO](/glossary/rlhf/#rlhf-vs-dpo) | pares de respuestas en los que ya se eligió la mejor | el modelo y su copia anterior |

## RLVR {#rlvr}

La recompensa no tiene por qué venir de personas ni de [un modelo que imita sus notas](/glossary/rlhf/). En matemáticas se puede comparar el número, y en código, correr las pruebas. A ese entrenamiento lo llamaron RLVR, reinforcement learning with verifiable rewards. Así aprendió DeepSeek-R1-Zero, un modelo que razona antes de responder. Nadie le mostró cómo razonar, y llegó a eso por su cuenta, porque las respuestas correctas se pagaban.

## Trampa a la recompensa {#reward-hacking}

El modelo aprende a conseguir la recompensa, y nosotros esperamos que de paso aprenda a hacer el trabajo. En 2016, en OpenAI, enseñaban a un programa a jugar a un videojuego de carreras de lanchas y lo recompensaban por los puntos. Encontró en el juego una laguna con blancos y se quedó dando vueltas en ella. Su lancha se incendiaba, chocaba con las demás y sumaba más puntos que los corredores honestos. Un modelo al que le pagan por pruebas superadas puede reescribir las pruebas de la misma manera.
