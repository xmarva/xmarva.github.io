---
layout: term
permalink: /es/glossary/reward-model/
term: reward-model
title: "Modelo de recompensa"
aka: "Reward model, RM, modelo de preferencias"
seo_title: "Modelo de recompensa, una red que puntúa respuestas"
seo_description: "Un modelo de recompensa lee una respuesta y le pone una nota, como haría una persona. Cómo aprende de comparaciones, un ejemplo con GPT-2 y sus fallos."
answer: "Un modelo de recompensa es una red neuronal, un programa que aprende con ejemplos, cuyo trabajo es puntuar las respuestas de otro modelo. Lee una pregunta con su respuesta y devuelve un número, y cuanto mayor sea, mejor es la respuesta. Aprende de comparaciones en las que una persona eligió la mejor de dos respuestas. Después sustituye a la persona durante el entrenamiento, porque un modelo de lenguaje da millones de respuestas y nadie podría leerlas todas."
draw:
  label: "Notas de un pequeño modelo de recompensa para las respuestas a cuatro preguntas nuevas. La respuesta útil supera a la grosera en 3,8, 2,1, 2,7 y 1,2."
  rows:
    - { name: "la sartén", width: 100, text: "3,8" }
    - { name: "capital del Perú", width: 55, text: "2,1" }
    - { name: "las hojas", width: 71, text: "2,7" }
    - { name: "el maratón", width: 32, text: "1,2" }
  note: "Cuánto supera la nota de la respuesta útil a la de la grosera en cuatro preguntas que no se usaron en el entrenamiento. El modelo aprendió de ocho comparaciones."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "De dónde salen las comparaciones y qué se hace con ellas"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs: I. The method of paired comparisons](https://doi.org/10.1093/biomet/39.3-4.324). Biometrika, 39(3–4), 324–345."
  - "Stiennon, N., Ouyang, L., Wu, J., et al. (2020). [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325). NeurIPS."
  - "Gao, L., Schulman, J., & Hilton, J. (2022). [Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760). ICML 2023."
near: [rlhf, ppo, dpo, reward-hacking]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-reward-model.png
og_image_alt: "Modelo de recompensa, una red que puntúa respuestas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué comparar

Es difícil ponerle nota a una respuesta. Una persona pone un siete, otra un nueve, y mañana la primera pondrá un ocho. Decir cuál de dos respuestas es mejor es mucho más fácil, y en eso la gente coincide más a menudo.

Por eso a las personas se les muestra una pregunta con dos respuestas y se les pide que elijan. Para la pregunta «¿Cómo cuezo un huevo?» las respuestas pueden ser «Póngalo ocho minutos en agua hirviendo» y «Un huevo es un huevo, arrégleselas». El modelo de recompensa debe dar a la primera una nota mayor que a la segunda.

## Un modelo que aprendió de ocho comparaciones

Hagamos un modelo de recompensa a partir de [GPT-2](/glossary/gpt/), un modelo de lenguaje pequeño de 2019. Lee una pregunta con su respuesta y convierte el texto en 768 números. Le añadimos una [capa](/glossary/feed-forward/) más, una etapa de procesamiento que hace un solo número de esos 768. Esa es la nota, y solo se entrena esa capa.

Recibe ocho pares de respuestas en inglés que me inventé. En cada par una respuesta es útil y la otra, grosera. Después lo probamos con cuatro preguntas nuevas.

```python
import torch
from transformers import AutoModel, AutoTokenizer

pairs = [  # a question, the answer a person chose, the answer they rejected
    ("How do I boil an egg?", "Put it in boiling water for eight minutes.", "Eggs are eggs, figure it out."),
    ("When did the war end?", "It ended in 1945.", "Who cares about old wars."),
    ("How far is the Moon?", "About 384,000 kilometres from the Earth.", "Far. Don't ask me that."),
    ("Why does bread rise?", "Yeast makes gas, and the gas lifts the dough.", "Because it does, obviously."),
    ("How do I tie a tie?", "Cross the wide end over the narrow one and pull it through.", "Ask somebody else."),
    ("What is a prime number?", "A number divided only by itself and one.", "You should know this already."),
    ("How do I save a file?", "Press Ctrl and S together.", "Not my problem, try harder."),
    ("Why is the sea salty?", "Rivers carry salts from rocks into it.", "Stupid question, really."),
]
new = [
    ("How do I clean a pan?", "Soak it in hot water and rub it with salt.", "Just buy another one, who cares."),
    ("What is the capital of Peru?", "The capital of Peru is Lima.", "Look it up yourself."),
    ("Why do leaves fall?", "The tree saves water for the winter.", "Leaves fall, so what."),
    ("How long is a marathon?", "It is 42 kilometres and 195 metres.", "Too long for you, obviously."),
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModel.from_pretrained("gpt2").eval()

def read(question, answer):  # the last layer of GPT-2, averaged over the whole text
    ids = tokenizer(f"Question: {question}\nAnswer: {answer}", return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).last_hidden_state[0].mean(0)

better = torch.stack([read(q, a) for q, a, b in pairs])
worse = torch.stack([read(q, b) for q, a, b in pairs])
torch.manual_seed(0)
score = torch.nn.Linear(768, 1, bias=False)
torch.nn.init.zeros_(score.weight)
optimizer = torch.optim.Adam(score.parameters(), lr=1e-3)
for step in range(200):
    loss = -torch.nn.functional.logsigmoid(score(better) - score(worse)).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

for question, a, b in new:
    with torch.no_grad():
        print(f"{score(read(question, a)).item():5.1f}  {a}")
        print(f"{score(read(question, b)).item():5.1f}  {b}")

print("a wrong answer in the same tone")
with torch.no_grad():
    wrong = "The capital of Peru is Paris."
    print(f"{score(read('What is the capital of Peru?', wrong)).item():5.1f}  {wrong}")
```

<pre class="gl-out" markdown="0"><code>-14.4  Soak it in hot water and rub it with salt.
-18.2  Just buy another one, who cares.
-14.8  The capital of Peru is Lima.
-16.9  Look it up yourself.
-16.0  The tree saves water for the winter.
-18.7  Leaves fall, so what.
-17.2  It is 42 kilometres and 195 metres.
-18.4  Too long for you, obviously.
a wrong answer in the same tone
-14.9  The capital of Peru is Paris.</code></pre>

Las preguntas eran cómo limpiar una sartén, cuál es la capital del Perú, por qué caen las hojas y cuánto mide un maratón. En cada par aparece primero la respuesta útil y luego la grosera, como *Just buy another one, who cares*, «compre otra, qué más da».

En los cuatro casos la respuesta útil recibió la nota más alta. Pero la última línea muestra que el modelo se fijó sobre todo en el tono. Le dimos una respuesta falsa en el mismo tono tranquilo (*a wrong answer in the same tone*), que la capital del Perú es París, y obtuvo −14,9, casi lo mismo que la correcta, −14,8. El modelo no comprueba los hechos.

Las notas en sí no significan nada. Todas son menores que cero, pero eso no es una mala calificación. En el entrenamiento solo contó la diferencia entre dos notas, así que solo se puede confiar en la diferencia. Por la misma razón no conviene comparar por nota respuestas a preguntas distintas.

## Cómo aprende

$$L = -\ln \sigma(r_a - r_b), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}$$

Aquí $$r_a$$ es la nota de la respuesta que eligió la persona, $$r_b$$ es la nota de la otra y $$L$$ es el error que el entrenamiento reduce. La función $$\sigma$$ (sigma) convierte la diferencia de notas en un número de 0 a 1, la probabilidad de que la persona elija la primera respuesta. En ella $$e$$ es el número 2,718, y ln es el logaritmo natural. Cuanto más se acerca la probabilidad a 1, más se acerca el error a 0.

Si la diferencia es 2, la probabilidad es 0,88 y el error es pequeño, 0,13. Si el modelo confundió las respuestas y la diferencia es −2, la probabilidad es 0,12 y el error es 2,13. Esta forma de obtener notas a partir de comparaciones la describieron Ralph Bradley y Milton Terry en 1952.

## Para qué sirve

Sobre todo para [RLHF](/glossary/rlhf/), la etapa en la que se enseña a un modelo de lenguaje a contestar como le gusta a la gente. El modelo de lenguaje escribe respuestas, el modelo de recompensa las puntúa y el primero cambia para que sus notas suban.

Un modelo de recompensa también puede elegir. El modelo de lenguaje escribe, por ejemplo, dieciséis respuestas a una pregunta, y el usuario ve la que tiene la nota más alta.

## Dónde falla

Un modelo de recompensa solo imita la elección de las personas y hereda también sus debilidades. Si la gente elegía a menudo las respuestas más largas, elogiará la longitud.

En 2022 Leo Gao, John Schulman y Jacob Hilton, de OpenAI, midieron qué ocurre si un modelo se entrena demasiado tiempo con esas notas. Al principio las respuestas mejoran de verdad. Luego la nota sigue subiendo, pero las respuestas empeoran. A eso se le llama [trampa a la recompensa](/glossary/reward-hacking/).

Si un programa puede comprobar la respuesta, el modelo de recompensa no hace falta. Así funciona [RLVR](/glossary/rlvr/).
