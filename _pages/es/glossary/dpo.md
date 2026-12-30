---
layout: term
permalink: /es/glossary/dpo/
term: dpo
title: "DPO"
aka: "Direct preference optimization, optimización directa de preferencias"
seo_title: "DPO, cómo enseñar a un modelo con pares de respuestas"
seo_description: "DPO enseña a un modelo de lenguaje con pares de respuestas en los que está marcada la mejor. En qué difiere de RLHF, la fórmula y una prueba con GPT-2."
answer: "DPO es una forma de enseñar a un modelo de lenguaje a contestar como prefiere la gente. Se le dan pares de respuestas ya escritas a una misma pregunta, y en cada par una persona ha marcado la mejor. El entrenamiento hace más probable la mejor y menos probable la peor. No hace falta una red aparte que ponga notas, y el modelo no tiene que escribir nada durante el entrenamiento. Por eso DPO es más sencillo y barato que RLHF, el método anterior."
draw:
  label: "Respuestas de GPT-2 antes y después de DPO. Antes, They drink milk. Después, Milk."
  cells:
    - { name: "antes", cells: ["-They drink milk."] }
    - { name: "después", cells: ["+Milk."] }
    - { name: "antes", cells: ["-Grass is a colour that is used to…"] }
    - { name: "después", cells: ["+White."] }
  note: "Qué contestaba el pequeño modelo de lenguaje GPT-2 a «¿Qué beben las vacas?» y «¿De qué color es la hierba?» antes y después del entrenamiento. En seis pares de respuestas la corta estaba marcada como mejor. El modelo aprendió a ser breve, pero no aprendió hechos nuevos, y para él la hierba es blanca, <em>White</em>."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Todas las etapas del entrenamiento de un chatbot, incluida la de DPO"
sources:
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [rlhf, reward-model, ppo, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-dpo.png
og_image_alt: "DPO, cómo enseñar a un modelo con pares de respuestas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo son los datos

Cada ejemplo consta de una pregunta, una respuesta mejor y otra peor. En nuestro programa hay seis, todos en inglés, y este es uno de ellos traducido.

| Pregunta | Mejor | Peor |
|---|---|---|
| ¿De qué color es la nieve? | Blanca. | Bueno, es una pregunta que se ha hecho mucha gente. |

Los mismos pares se reúnen para [RLHF](/glossary/rlhf/). Allí primero se entrena con ellos un [modelo de recompensa](/glossary/reward-model/), una red que pone notas a las respuestas. Después el modelo de lenguaje escribe respuestas, recibe notas y cambia. DPO se salta todo eso y cambia el modelo de lenguaje con los pares mismos.

## Seis pares y GPT-2

Tomemos GPT-2, un modelo de lenguaje pequeño de 2019, y seis preguntas. La respuesta mejor de cada par es corta, y la peor, larga y vacía. Recorremos todos los pares doce veces.

```python
import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = [  # the same question with a short answer, which was preferred, and a long one
    ("What colour is snow?", " White.", " Well, that is a question that many people have asked."),
    ("How many days are in a week?", " Seven.", " Well, there are many ways to think about a week."),
    ("What do bees make?", " Honey.", " Well, bees are insects and they do a lot of things."),
    ("What is the opposite of hot?", " Cold.", " Well, it depends on what you mean by the word."),
    ("What is frozen water called?", " Ice.", " Well, water is a very interesting thing."),
    ("How many legs does a dog have?", " Four.", " Well, dogs are animals that people love."),
]
new = ["What colour is grass?", "What do cows drink?", "What is the capital of France?"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
frozen = copy.deepcopy(model).requires_grad_(False)

def log_probability(net, question, answer):  # of the whole answer
    prompt = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    ids = torch.cat([prompt, tokenizer(answer, return_tensors="pt").input_ids], dim=1)
    logs = net(ids).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[0, 1:, None])[prompt.shape[1] - 1:].sum()

def write(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:]).split("\n")[0]

old = [(log_probability(frozen, q, a).item(), log_probability(frozen, q, b).item()) for q, a, b in pairs]
print("before")
for question in new:
    print("  ", question, repr(write(question)))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
for step in range(12):
    total = 0
    for (question, short, long), (old_short, old_long) in zip(pairs, old):
        short_grew = log_probability(model, question, short) - old_short
        long_grew = log_probability(model, question, long) - old_long
        loss = -torch.nn.functional.logsigmoid(0.1 * (short_grew - long_grew)) / len(pairs)
        loss.backward()
        total += loss.item()
    optimizer.step()
    optimizer.zero_grad()
    if step in (0, 11):
        print(f"step {step + 1:2}, loss {total:.3f}")
print("after")
for question in new:
    print("  ", question, repr(write(question)))
```

<pre class="gl-out gl-told" markdown="0"><code>before
   What colour is grass? ' Grass is a colour that is used to indicate the colour of'
   What do cows drink? ' They drink milk.'
   What is the capital of France? ' The capital of France is the capital of France.'
step  1, loss 0.693
step 12, loss 0.053
after
   What colour is grass? ' White.'
   What do cows drink? ' Milk.'
   What is the capital of France? ' The capital of France.'</code></pre>

Antes del entrenamiento (*before*) el modelo hablaba mucho y decía poco, por ejemplo «la capital de Francia es la capital de Francia». Después (*after*) las respuestas se volvieron cortas, aunque estas preguntas no estaban entre los ejemplos.

También se ve qué no da DPO. El modelo contestó que la hierba es blanca (*White*) y que la capital de Francia es «la capital de Francia». Los pares le mostraron qué estilo es mejor, pero no contenían nada sobre la hierba ni sobre París.

## La fórmula

$$L = -\ln \sigma\big(\beta\,(g_a - g_b)\big)$$

Aquí $$L$$ es el error que el entrenamiento reduce. Antes de empezar se aparta una copia del modelo, que no cambia. $$g_a$$ muestra cuánto más probable se ha vuelto la respuesta mejor en comparación con la copia, y $$g_b$$, lo mismo para la peor. Cada una es el logaritmo natural de la probabilidad nueva dividida por la antigua. Cero significa que nada ha cambiado, y 1, que la respuesta es unas 2,7 veces más probable. La función $$\sigma$$ (sigma) convierte cualquier número en un número de 0 a 1.

Al principio el modelo y la copia son iguales, así que $$g_a - g_b = 0$$, $$\sigma(0) = 0{,}5$$ y el error es 0,693. Es el primer número de nuestra salida (*loss*, «error»). En el paso doce (*step*) es 0,053, es decir, el modelo prefiere las respuestas cortas mucho más que la copia.

El número $$\beta$$ (beta) fija qué tan cerca de la copia debe quedarse el modelo, normalmente de 0,1 a 0,5. Cuanto menor es, más lejos puede ir.

## Cuándo se usa

Propusieron DPO en 2023 Rafael Rafailov y sus colegas de Stanford. En sus experimentos funcionó tan bien como RLHF con [PPO](/glossary/ppo/) o mejor, y era mucho más fácil de poner en marcha. Es popular en los modelos abiertos, porque se ejecuta como un entrenamiento normal.

También tiene un punto débil. El modelo aprende de respuestas ya escritas y no ve sus propios errores nuevos. Donde la respuesta se puede comprobar, por ejemplo en matemáticas, se usan más los métodos en los que el modelo hace los intentos él mismo, como [GRPO](/glossary/grpo/).
