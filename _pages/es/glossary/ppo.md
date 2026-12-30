---
layout: term
permalink: /es/glossary/ppo/
term: ppo
title: "PPO"
aka: "Proximal policy optimization, optimización de política próxima"
seo_title: "PPO en aprendizaje por refuerzo, por qué pasos cortos"
seo_description: "PPO enseña a un modelo con recompensas y no lo deja cambiar demasiado de una vez. La fórmula en palabras sencillas, con números y un ejemplo en PyTorch."
answer: "PPO es un método para enseñar a una red neuronal con recompensas. La red hace intentos, los intentos se puntúan y las acciones de los buenos pasan a ser más probables. Lo particular de PPO es que pone un límite a cuánto pueden cambiar las probabilidades en una actualización. Sin él, la red olvida enseguida todo menos una acción afortunada. Con PPO se enseñó a los modelos de lenguaje a dar respuestas que gustan a la gente."
draw:
  label: "Probabilidades de las respuestas tras una actualización. Sin límite, 99, 1, 0 y 0%. Con el límite de PPO, 31, 31, 19 y 19%."
  rows:
    - { name: "A, sin límite", width: 99, text: "99%", rest: true }
    - { name: "B, sin límite", width: 1, text: "1%", rest: true }
    - { name: "A, con límite", width: 31, text: "31%" }
    - { name: "B, con límite", width: 31, text: "31%" }
  note: "Hay cuatro respuestas, A, B, C y D, cada una con una probabilidad del 25%. En una tanda de intentos A resultó la mejor y B, buena. La imagen muestra qué probabilidad tienen A y B después de la actualización."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "La etapa del entrenamiento de un chatbot en la que se usa PPO"
sources:
  - "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv."
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
near: [grpo, dpo, reward-model, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-ppo.png
og_image_alt: "PPO en aprendizaje por refuerzo, por qué pasos cortos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Aprender con recompensas

En el entrenamiento normal a la red se le muestra la respuesta correcta. En el aprendizaje por refuerzo no hay respuesta correcta, solo una nota. La red prueba algo y se le dice qué tan bien salió, como a un perro se le da un premio por un truco.

La red en este entrenamiento se llama política. Da una probabilidad a cada acción posible. Para un modelo de lenguaje una acción es el [token](/glossary/token/) siguiente, una palabra o un trozo de palabra. Si la nota es buena, la probabilidad de las acciones realizadas sube, y si es mala, baja.

## Qué falla sin un límite

Los intentos son caros. Un modelo de lenguaje tiene que escribir respuestas enteras, así que conviene usar cada tanda de intentos más de una vez.

Pero las notas dicen qué era bueno para la red tal como era durante los intentos. Si damos muchos pasos con los mismos intentos, la red se aleja mucho de lo que era y las notas viejas ya no le sirven.

## La misma actualización con límite y sin él

Supongamos que hay cuatro respuestas y cada una tiene una probabilidad del 25%. Hicimos ocho intentos, dos con cada respuesta. La nota dice cuánto mejor o peor que de costumbre fue una respuesta. La de A es 1, la de B 0,5, la de C −0,5 y la de D −1.

Demos 200 pasos con estos ocho intentos, primero sin límite y después con él.

```python
import torch

scores = torch.zeros(4)            # four possible answers, all equally likely
old = scores.softmax(0)            # the model before the update

# one batch of eight attempts: which answer was given and how good it turned out to be
answers = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
advantage = torch.tensor([1.0, 0.5, -0.5, -1.0, 1.0, 0.5, -0.5, -1.0])

def train(clip, steps=200):
    new = scores.clone().requires_grad_()
    optimizer = torch.optim.SGD([new], lr=0.5)
    for _ in range(steps):         # many small steps on the same eight attempts
        ratio = new.softmax(0)[answers] / old[answers]
        gain = ratio * advantage
        if clip:
            limited = ratio.clamp(1 - clip, 1 + clip) * advantage
            gain = torch.minimum(gain, limited)
        (-gain.mean()).backward()
        optimizer.step()
        optimizer.zero_grad()
    return new.softmax(0)

show = lambda p: "  ".join(f"{x:4.0%}" for x in p.tolist())
print("before       ", show(old))
print("without limit", show(train(clip=None)))
print("limit 0.2    ", show(train(clip=0.2)))
```

<pre class="gl-out" markdown="0"><code>before         25%   25%   25%   25%
without limit  99%    1%    0%    0%
limit 0.2      31%   31%   19%   19%</code></pre>

En la línea *before* están las probabilidades antes de la actualización. Sin límite (*without limit*) la respuesta A obtuvo el 99%, y la red casi dejó de probar las demás. La respuesta B también era buena, pero prácticamente desapareció. Y todo por ocho intentos en los que A quizá solo tuvo suerte.

Con un límite de 0,2 (*limit 0.2*) las respuestas buenas subieron al 31% y las malas bajaron al 19%. Después la red hace nuevos intentos, recibe nuevas notas y se mueve un poco más.

## La fórmula

$$r = \frac{p_{\text{new}}}{p_{\text{old}}}, \qquad G = \min\big(r A,\; \text{clip}(r,\, 1 - \varepsilon,\, 1 + \varepsilon)\, A\big)$$

Aquí $$p_{\text{old}}$$ es la probabilidad de una acción antes de la actualización, $$p_{\text{new}}$$ es la de ahora, y $$r$$ es su cociente, así que 1,2 significa que la probabilidad ha crecido una quinta parte. $$A$$ es la nota, y el entrenamiento aumenta la ganancia $$G$$. La función min toma el menor de dos números, y clip no deja que $$r$$ salga de los límites, que fija $$\varepsilon$$ (épsilon). Con 0,2 son 0,8 y 1,2.

Cuando la probabilidad de una respuesta buena ha crecido un 20%, del 25 al 30%, la ganancia deja de crecer y ya no hay motivo para subirla más. En nuestro ejemplo las probabilidades dejaron de cambiar tras cuatro pasos, y los otros 196 no hicieron nada. Salió un 31% porque un paso no se detiene justo en el límite.

John Schulman y sus colegas de OpenAI publicaron el método en 2017. Probaron varios límites en siete tareas con robots simulados, y 0,2 fue mejor que 0,1 y 0,3.

## PPO en los modelos de lenguaje

Con PPO se entrenó InstructGPT, el antecesor de ChatGPT. Sus respuestas las puntuaba un [modelo de recompensa](/glossary/reward-model/), una red que imita la elección de las personas.

Es caro. Además del propio modelo hay que tener en memoria su copia anterior, el modelo de recompensa y un crítico, una red que predice la nota habitual. Por eso han aparecido métodos más sencillos. [GRPO](/glossary/grpo/) prescinde del crítico, y [DPO](/glossary/dpo/), de los intentos.
