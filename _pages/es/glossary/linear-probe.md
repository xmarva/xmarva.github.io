---
layout: term
permalink: /es/glossary/linear-probe/
term: linear-probe
title: "Sonda lineal"
aka: "Linear probe, probing"
seo_title: "Sonda lineal, qué está escrito en las capas de un modelo"
seo_description: "Cómo muestra un clasificador sencillo qué ha averiguado un modelo de lenguaje en cada capa, una prueba con GPT-2 y cómo saber si la sonda es de fiar."
answer: "Una sonda lineal es una forma de averiguar qué guarda una red neuronal en sus números. Se toman los números de una capa de la red y se entrena un clasificador, un programa muy sencillo que aprende con ejemplos a distinguir dos casos. Tiene que averiguar con esos números alguna propiedad, por ejemplo si el sujeto de una frase está en plural. Si acierta con ejemplos nuevos, esa propiedad se puede leer en esos números. La red no cambia."
draw:
  label: "Con qué frecuencia acierta una sonda en GPT-2. Antes de la primera capa, el 51%. Tras la capa 4, el 85%. Tras la capa 8, el 98%. Tras la capa 12, el 100%."
  rows:
    - { name: "antes de la capa 1", width: 51, text: "51%", rest: true }
    - { name: "tras la capa 4", width: 85, text: "85%" }
    - { name: "tras la capa 8", width: 98, text: "98%" }
    - { name: "tras la capa 12", width: 100, text: "100%" }
  note: "El modelo de lenguaje GPT-2 leyó <em>The keys near the door</em>, «Las llaves junto a la puerta». Con los números de la última palabra, <em>door</em>, la sonda debe decir si el primer sustantivo era <em>key</em> («llave») o <em>keys</em> («llaves»). Hay dos respuestas, así que un 50% equivale a responder al azar."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Una sonda que encuentra un tablero de ajedrez dentro de un modelo"
sources:
  - "Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644). arXiv."
  - "Hewitt, J., & Liang, P. (2019). [Designing and interpreting probes with control tasks](https://arxiv.org/abs/1909.03368). EMNLP."
  - "Gurnee, W., & Tegmark, M. (2023). [Language models represent space and time](https://arxiv.org/abs/2310.02207). arXiv."
  - "Karvonen, A. (2024). [Emergent world models and latent variable estimation in chess-playing language models](https://arxiv.org/abs/2403.15498). arXiv."
near: [logit-lens, residual-connection, embedding, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-linear-probe.png
og_image_alt: "Sonda lineal, qué está escrito en las capas de un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

Una red neuronal procesa un texto por pasos, llamados capas. Después de cada una, cada palabra se describe con un vector, una lista de números. En GPT-2 cada vector tiene 768 números, y a simple vista no se ve qué significan.

La sonda tiene sus propios pesos, números que aprende, uno para cada número del vector. Multiplica los números por ellos, lo suma todo y convierte la suma en una probabilidad.

$$p = \sigma(w \cdot h + b)$$

Aquí $$p$$ es la probabilidad de que la respuesta sea sí, por ejemplo de que el sustantivo esté en plural, $$h$$ es el vector, $$w$$ son los pesos de la sonda, $$b$$ es un número más que ha aprendido, y la función $$\sigma$$ convierte cualquier número en una probabilidad entre 0 y 1.

Un clasificador así se llama lineal, porque solo sabe multiplicar y sumar. Se hace a propósito. Un clasificador complicado podría deducir la respuesta por su cuenta, y queremos saber si la red ya lo ha hecho.

## Una prueba con GPT-2

Tomemos el comienzo de una frase, *The keys near the door*, «Las llaves junto a la puerta». Después vendrá un verbo, *is* o *are*, y depende del primer sustantivo, *key* o *keys*. La última palabra, *door*, no dice nada de esto. GPT-2 tiene que traer la información desde el principio.

Tomamos el vector de la última palabra cada dos capas y entrenamos una sonda para que diga si el primer sustantivo estaba en plural. Los sustantivos de las frases de prueba son distintos de los que vio al entrenarse.

```python
import itertools
import random
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
nouns = """key door book cat dog picture letter car tree lamp student teacher window
ship road bird table shirt song river garden phone cup king girl boy friend doctor
horse house wall farm bridge castle camera judge""".split()
random.seed(0)
random.shuffle(nouns)

def sentences(nouns, count):  # a text, and is its first noun plural
    rows = []
    for first, second in itertools.permutations(nouns, 2):
        for plural, other in itertools.product((0, 1), (0, 1)):
            link = random.choice(["near", "behind", "with", "from", "for", "beside"])
            rows.append((f"The {first}{'s' * plural} {link} the {second}{'s' * other}",
                         plural))
    return random.sample(rows, count)

def last_vectors(rows):  # the vector of the last word after every layer
    ids = tokenizer([text for text, _ in rows], return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    return [state[:, -1] for state in states]

train, test = sentences(nouns[:20], 900), sentences(nouns[20:], 300)
seen, unseen = last_vectors(train), last_vectors(test)
answers, right = [plural for _, plural in train], [plural for _, plural in test]
shuffled = random.sample(answers, len(answers))

for layer in range(0, 13, 2):
    mean, spread = seen[layer].mean(dim=0), seen[layer].std(dim=0) + 1e-5
    x, y = (seen[layer] - mean) / spread, (unseen[layer] - mean) / spread
    scores = [LogisticRegression(C=0.01, max_iter=300).fit(x, labels).score(y, right)
              for labels in (answers, shuffled)]
    print(f"layer {layer:2}  real {scores[0]:4.0%}  shuffled {scores[1]:4.0%}")
```

<pre class="gl-out" markdown="0"><code>layer  0  real  51%  shuffled  51%
layer  2  real  63%  shuffled  53%
layer  4  real  85%  shuffled  54%
layer  6  real  96%  shuffled  53%
layer  8  real  98%  shuffled  54%
layer 10  real 100%  shuffled  53%
layer 12  real 100%  shuffled  53%</code></pre>

La columna *real*, «respuestas verdaderas», muestra con qué frecuencia acierta la sonda. Antes de la primera capa (*layer 0*) responde al azar y acierta el 51% de las veces. Tras la capa 4 acierta en el 85% de los casos, tras la capa 10 se equivoca una vez en 300 frases, y tras la capa 12, ninguna. Es decir, en la primera mitad de sus capas GPT-2 hace llegar a la última palabra si había una llave o varias.

La columna *shuffled*, «respuestas mezcladas», es una comprobación. Otra sonda igual se entrenó con respuestas mezcladas al azar, de las que no se podía aprender nada. Obtiene entre el 51 y el 54%, como debe ser. Si hubiera obtenido mucho más, habría un error en el experimento.

## Qué se ha encontrado así

En 2023 Wes Gurnee y Max Tegmark estudiaron Llama 2. Con sus vectores para los nombres de lugares, personajes históricos y obras de arte, las sondas podían decir en qué parte del mapa está el lugar y a qué época pertenece la persona o la obra.

En 2024 Adam Karvonen entrenó un modelo de lenguaje con registros de partidas de ajedrez, es decir, con texto como *1.e4 e5 2.Nf3*. Con sus vectores una sonda podía decir qué pieza hay en cada casilla, con una precisión superior al 99%. Nadie le había mostrado un tablero al modelo. En nuestra [lección sobre GPT](/blog/2026/transformer-architectures-04-gpt/#11-where-is-the-board) puede repetir este experimento.

## Qué no demuestra

Una sonda muestra que la información está ahí. Si el modelo la usa es otra pregunta. Para averiguarlo, se cambia el vector de modo que la sonda dé la respuesta contraria y se mira si cambian las respuestas del propio modelo.

El resultado contrario también exige cuidado. Si la sonda no encuentra nada, la información puede estar ahí de todos modos, escrita de una forma más complicada.

Además, una sonda puede aprenderse los ejemplos de memoria. En 2019 John Hewitt y Percy Liang propusieron una comprobación. Se da a la sonda una segunda tarea en la que cada palabra tiene una respuesta al azar. Si también la hace bien, es que simplemente memoriza palabras, y su éxito en la primera tarea dice poco sobre el modelo.

Otra forma de mirar dentro de un modelo es la [lente de logits](/glossary/logit-lens/). No hace falta entrenarla, y muestra qué palabra diría el modelo después de cada capa.
