---
layout: term
permalink: /es/glossary/prompt-tuning/
term: prompt-tuning
title: "Ajuste del prompt"
aka: "Prompt tuning, soft prompt, prefix tuning"
seo_title: "Ajuste del prompt, una petición de números entrenados"
seo_description: "El ajuste del prompt pone unos vectores entrenados delante del texto y no toca el modelo. Cómo cinco vectores enseñan a GPT-2 a nombrar capitales."
answer: "El ajuste del prompt, o prompt tuning, es una forma de enseñar una tarea nueva a un modelo de lenguaje sin cambiar el modelo. Normalmente le explicamos la tarea con palabras en el prompt, es decir, en el texto de la petición. Aquí en lugar de palabras se ponen listas de números, y el entrenamiento las encuentra por sí solo. A una persona no le dicen nada, pero el modelo reacciona a ellas como a una instrucción clara. Solo hay que entrenar unos miles de números."
draw:
  label: "Cuántas de diez capitales nuevas nombra GPT-2. Ninguna sin los vectores entrenados, las diez con ellos."
  rows:
    - { name: "sin vectores", width: 0, text: "0 de 10", rest: true }
    - { name: "con cinco vectores", width: 100, text: "10 de 10" }
  note: "El modelo de lenguaje GPT-2 recibe el nombre de un país y dos puntos. Sin vectores entrenados no entiende qué se le pide. Con cinco vectores entrenados con otros doce países nombra las capitales de diez nuevos."
lessons:
  - url: /blog/2025/adapters/
    why: "El ajuste del prompt en Python y su lugar entre diez métodos"
sources:
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). ACL."
near: [embedding, lora, ia3, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prompt-tuning.png
og_image_alt: "Ajuste del prompt, una petición de números entrenados"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Vectores en lugar de palabras

Un modelo de lenguaje trabaja con [tokens](/glossary/token/), es decir, palabras y trozos de palabras. Al comienzo cada token se sustituye por un vector, una lista de números tomada de una tabla grande. En GPT-2, un modelo de lenguaje pequeño de 2019, cada uno tiene 768 números.

Cuando escribimos una petición con palabras, solo podemos elegir vectores de esa tabla. Pero el modelo no comprueba de dónde viene un vector. Por eso se pueden poner delante del texto unos cuantos vectores propios con cualquier número dentro. Se los llama *soft prompt*, «prompt blando».

Se puede empezar con cualquier número. En nuestro programa son los vectores de cinco tokens al azar. Después se le muestran al modelo ejemplos con respuestas, se calcula el error, y las correcciones van solo a esos vectores. El modelo en sí queda igual.

## Cinco vectores que preguntan por la capital

Demos a GPT-2 una línea como *Germany:*, «Alemania:», y veamos qué escribe después. Ponemos cinco vectores delante de la línea y los entrenamos con doce países y sus capitales. Luego los probamos con otros diez.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

known = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo",
         "Russia": "Moscow", "Cuba": "Havana", "Greece": "Athens", "Iraq": "Baghdad",
         "Peru": "Lima", "Ireland": "Dublin", "Austria": "Vienna", "Kenya": "Nairobi"}
new = ["Germany", "Spain", "Poland", "Iran", "Norway",
       "Portugal", "Syria", "Turkey", "Afghanistan", "Belgium"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval().requires_grad_(False)

def scores(prompt, country):  # the scores of the next token
    ids = tokenizer(f" {country}:", return_tensors="pt").input_ids
    vectors = torch.cat([prompt, gpt2.transformer.wte(ids)[0]])  # the prompt goes first
    return gpt2(inputs_embeds=vectors[None]).logits[0, -1]

def answers(prompt):
    return [tokenizer.decode(scores(prompt, country).argmax()) for country in new]

torch.manual_seed(0)
# five vectors to train, at first they are the vectors of five random tokens
start = gpt2.transformer.wte.weight[torch.randint(0, 50257, (5,))]
prompt = start.clone().requires_grad_()
optimizer = torch.optim.Adam([prompt], lr=0.03)
print("before", answers(prompt[:0]))
for epoch in range(20):
    for country, capital in known.items():
        right = torch.tensor(tokenizer.encode(f" {capital}")[:1])
        torch.nn.functional.cross_entropy(scores(prompt, country)[None], right).backward()
    optimizer.step()
    optimizer.zero_grad()
print("after ", answers(prompt))
print("numbers trained", prompt.numel())
```

<pre class="gl-out gl-told" markdown="0"><code>before ['\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n']
after  [' Berlin', ' Madrid', ' Warsaw', ' Tehran', ' Oslo', ' Lisbon', ' Damascus', ' Ankara', ' Kabul', ' Brussels']
numbers trained 3840</code></pre>

En la línea *before*, «antes», está el primer token que el modelo escribe tras cada uno de los diez países sin los vectores. Siempre es `\n`, una línea nueva. El modelo no sabe qué se le pide.

En la línea *after*, «después», están las capitales de los diez, aunque ninguno de esos países estaba en el entrenamiento. Los vectores no podían enseñarle a GPT-2 dónde está Oslo. Lo había leído antes, y cinco vectores bastaron para decirle qué le estábamos preguntando.

Para ello se entrenaron (*numbers trained*) 3840 números, cinco vectores de 768. El modelo tiene 124 millones propios.

La tarea la elegimos a la medida de GPT-2. Lo que el modelo no sabe en absoluto, un *soft prompt* difícilmente se lo enseñará.

## Comparación con otros métodos

El método lo describieron en 2021 Brian Lester y sus colegas de Google. En su trabajo perdía frente al entrenamiento del modelo entero cuando el modelo era pequeño. Con un modelo de 11 000 millones de números los resultados se igualaron.

En [nuestra comparación](/blog/2025/adapters/#the-same-task-ten-ways) con BERT, un modelo que lee textos y tiene 110 millones de números, el ajuste del prompt quedó último. Dio un 85,5% de respuestas correctas, y el entrenamiento del modelo entero, un 91,4%.

| | Qué se entrena | Para qué sirve |
|---|---|---|
| Un prompt con palabras | nada | probar ideas, sin necesidad de ejemplos |
| Ajuste del prompt | unos vectores delante del texto | modelos grandes, muchas tareas pequeñas |
| Prefix tuning | vectores delante de cada capa | lo mismo, pero con más influencia |
| [LoRA](/glossary/lora/) | tablas pequeñas dentro del modelo | la mayoría de las tareas |

[Prefix tuning](/blog/2025/adapters/#prompt-tuning-and-prefix-tuning) es un método parecido. En él los vectores entrenados se añaden en cada capa, es decir, en cada etapa de procesamiento.

## Qué resulta incómodo

Un *soft prompt* no se puede leer. Si el modelo se comporta de forma extraña, solo hay números que mirar.

Sirve únicamente para el modelo con el que se entrenó. En otro, los mismos números significan otra cosa.

También tiene una ventaja. Una sola copia del modelo puede atender muchas tareas a la vez, porque cada petición trae simplemente sus propios vectores.
