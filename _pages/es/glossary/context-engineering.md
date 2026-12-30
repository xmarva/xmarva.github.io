---
layout: term
permalink: /es/glossary/context-engineering/
term: context-engineering
title: "Ingeniería de contexto"
aka: "Context engineering, ingeniería de prompts"
seo_title: "Ingeniería de contexto, qué mostrarle al modelo en cada paso"
seo_description: "La ingeniería de contexto decide qué poner en una petición a un modelo de lenguaje y qué quitar. Por qué los datos de más causan errores, medido en GPT-2."
answer: "La ingeniería de contexto es la elección de lo que un modelo de lenguaje ve en cada petición. El modelo no tiene otra memoria de su tarea. Todo lo que sabe de ella está en el contexto, el texto que se le ha dado. Son las instrucciones, los documentos, los mensajes anteriores y los resultados de programas. Si falta algo necesario, el modelo puede inventárselo, y si hay demasiado, puede confundirse. Por eso para cada paso se elige solo lo que hace falta en él."
draw:
  label: "Proporción de respuestas correctas de GPT-2 sobre la ciudad de una persona. 95% si en el contexto está solo esa persona, 50% con una más, 32% con tres más, 16% con siete más."
  rows:
    - { name: "una persona", width: 95, text: "95%" }
    - { name: "+ 1 de más", width: 50, text: "50%", rest: true }
    - { name: "+ 3 de más", width: 32, text: "32%", rest: true }
    - { name: "+ 7 de más", width: 16, text: "16%", rest: true }
  note: "Con qué frecuencia el pequeño modelo de lenguaje GPT-2 nombró bien la ciudad de una persona cuando el contexto hablaba solo de ella y cuando hablaba también de otras. Los modelos grandes se confunden menos y con contextos más largos."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo se añadieron herramientas a los modelos de lenguaje, y sus resultados al contexto"
sources:
  - "Liu, N. F., Lin, K., Hewitt, J., et al. (2023). [Lost in the middle: how language models use long contexts](https://arxiv.org/abs/2307.03172). TACL."
near: [context-window, ai-agent, agent-harness, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-context-engineering.png
og_image_alt: "Ingeniería de contexto, qué mostrarle al modelo en cada paso"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué más no es mejor

Parece que cuanto más sabe un modelo, mejor contesta. Comprobémoslo con GPT-2, un modelo de lenguaje pequeño de 2019.

Le damos líneas como *Anna lives in Paris*, «Anna vive en París», y preguntamos dónde vive Anna. La línea necesaria está siempre. Solo añadimos líneas sobre otras personas. Hay diez ciudades posibles, así que una respuesta al azar acertaría en el 10% de los casos.

```python
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
names = ["Anna", "Peter", "Maria", "Paul", "Laura", "Mark", "Julia", "Simon", "Alice", "Martin", "Sarah", "Daniel",
         "Emma", "Frank", "Helen", "George", "Linda", "Oscar", "Nina", "Victor", "Clara", "Henry", "Diana", "Philip"]
cities = [" London", " Paris", " Berlin", " Madrid", " Rome", " Vienna", " Moscow", " Tokyo", " Boston", " Chicago"]
city_ids = [tokenizer.encode(c)[0] for c in cities]

def right_answers(others, tries=200):
    random.seed(0)
    right = 0
    for _ in range(tries):
        people = random.sample(names, others + 1)
        homes = [random.randrange(len(cities)) for _ in people]
        lines = [f"{p} lives in{cities[h]}." for p, h in zip(people, homes)]
        random.shuffle(lines)
        prompt = " ".join(lines) + f" So the city where {people[0]} lives is"
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            scores = model(ids).logits[0, -1, city_ids]
        right += int(scores.argmax()) == homes[0]
    return right / tries

for others in (0, 1, 3, 7, 15, 23):
    print(f"{others:2} other people in the context   right answers {right_answers(others):4.0%}")
```

<pre class="gl-out" markdown="0"><code> 0 other people in the context   right answers  95%
 1 other people in the context   right answers  50%
 3 other people in the context   right answers  32%
 7 other people in the context   right answers  16%
15 other people in the context   right answers  16%
23 other people in the context   right answers  14%</code></pre>

A la izquierda está el número de personas de más (*other people in the context*), y a la derecha, la proporción de aciertos (*right answers*). Con solo la línea necesaria el modelo acertó en el 95% de los casos. Con una línea de más los aciertos bajaron al 50%, más o menos lo que daría elegir al azar una de las dos ciudades nombradas. Con siete fueron el 16%.

El modelo casi siempre nombraba una ciudad del contexto, pero no distinguía de quién era. Lo que estorbaba era el parecido entre las líneas. Cuando en lugar de otras personas añadimos siete líneas sobre la lluvia, la sopa y los trenes, el 90% de las respuestas siguieron siendo correctas.

GPT-2 es muy débil, y los modelos de hoy muy probablemente resolverían esta tarea sin errores. Pero los textos largos también estorbaron a modelos mucho más potentes. En 2023 Nelson Liu y sus colegas mostraron que los modelos encuentran peor un dato en medio de un contexto largo que al principio o al final.

## De qué se compone un contexto

| Parte | Qué hacer con ella |
|---|---|
| Instrucciones | escribirlas breves y ponerlas al principio |
| Ejemplos | suelen bastar dos o tres distintos |
| Documentos | solo los pasajes que sirven para la pregunta |
| Resultados de programas | dejar lo importante y tirar el resto |
| La conversación anterior | sustituir la parte vieja por un resumen |

Antes se pulía a mano una frase para una sola petición, y eso se llamaba ingeniería de prompts. Un [agente](/glossary/ai-agent/) envía decenas de peticiones seguidas, y cada vez su contexto lo arma un programa. Por eso ahora el trabajo consiste en fijar las reglas con las que ese programa elige qué mostrar.

## Cuatro técnicas

**Traer los datos cuando hacen falta.** No ponga de antemano todos los documentos. Dé al modelo una lista de archivos y una herramienta para leerlos, y que abra lo que necesite.

**Comprimir.** Cuando la conversación se ha hecho larga, pida al modelo que anote qué se ha decidido y qué falta, y continúe a partir de ese resumen.

**Anotar fuera.** El plan y las notas se guardan en un archivo. El modelo los vuelve a leer cuando hacen falta, y no ocupan lugar todo el tiempo.

**Dividir.** Una parte separada del trabajo, por ejemplo leer veinte artículos, se encarga a otro modelo con un contexto limpio, que devuelve solo la conclusión.

## Cómo comprobarlo

Antes de culpar al modelo, lea entero el texto que recibió. Imagine que se lo dan a una persona que no sabe nada de su tarea. Si esa persona tuviera que preguntar algo, al modelo le falta ese mismo dato. Si se perdiera entre los detalles, es probable que el modelo también se pierda.

Un comienzo que no cambia además ahorra dinero. Si las instrucciones van primero y no varían, el servicio las lee una vez para muchas peticiones, y eso se llama [caché de prompts](/glossary/prompt-caching/).
