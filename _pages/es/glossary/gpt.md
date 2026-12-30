---
layout: term
permalink: /es/glossary/gpt/
term: gpt
title: "GPT"
aka: "Generative pre-trained transformer"
seo_title: "GPT, qué significan las siglas y cómo funciona el modelo"
seo_description: "Qué significa GPT, cómo adivina la palabra siguiente, cómo crecieron los modelos de GPT-1 a GPT-3 y en qué se distingue ChatGPT. Con ejemplos y código."
answer: "GPT es una familia de modelos de lenguaje de OpenAI. Las siglas corresponden a generative pre-trained transformer. Generative, «generativo», quiere decir que el modelo escribe textos. Pre-trained, «preentrenado», que primero aprendió de una enorme cantidad de textos, antes de entrenarse para una tarea concreta. El transformer es el tipo de red neuronal en el que se basa. Un GPT hace una sola cosa. Adivina la palabra siguiente, o un trozo de ella, la añade al texto y vuelve a adivinar."
draw:
  label: "Cómo continúa GPT-2 \"She poured the coffee into a\". Cup 9%, glass 8%, small 8%, bowl 6%."
  rows:
    - { name: "cup (taza)", width: 9, text: "9%" }
    - { name: "glass (vaso)", width: 8, text: "8%", rest: true }
    - { name: "small (pequeño)", width: 8, text: "8%", rest: true }
    - { name: "bowl (cuenco)", width: 6, text: "6%", rest: true }
    - { name: "las demás palabras", width: 68, text: "68%", rest: true }
  note: "Las cuatro continuaciones más probables de <em>She poured the coffee into a</em>, «Sirvió el café en…», según GPT-2. El 68% restante se reparte entre miles de otras palabras."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 escrito en PyTorch, y un GPT que juega al ajedrez"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Llama, la misma idea con piezas más nuevas"
sources:
  - "Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "OpenAI (2023). [GPT-4 technical report](https://arxiv.org/abs/2303.08774). arXiv."
  - "OpenAI (2022). [Aligning language models to follow instructions](https://openai.com/index/instruction-following/). OpenAI blog."
near: [decoder, bert, pretraining, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gpt.png
og_image_alt: "GPT, qué significan las siglas y cómo funciona el modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Adivinar la palabra siguiente

GPT trabaja con [tokens](/glossary/token/), es decir, palabras y trozos de palabras. Para cualquier texto da una probabilidad a cada token de su vocabulario, la lista de tokens que conoce. GPT-2 tiene 50 257. Tomemos tres frases sin terminar y veamos los cuatro tokens más probables para cada una.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

for text in ("She poured the coffee into a", "Once upon a", "2, 4, 6, 8,"):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, -1].softmax(dim=-1)
    top = chances.topk(4)
    guesses = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*top)]
    print(text, "|", ", ".join(guesses))
```

<pre class="gl-out" markdown="0"><code>She poured the coffee into a |  cup 9%,  glass 8%,  small 8%,  bowl 6%
Once upon a |  time 18%,  certain 8%,  moment 3%,  visit 3%
2, 4, 6, 8, |  9 41%,  10 19%,  11 9%,  12 8%</code></pre>

Después de la barra hay cuatro continuaciones, cada una con su probabilidad. Por ejemplo, «9 41%» significa que el número 9 recibe un 41%.

Después de *She poured the coffee into a*, «Sirvió el café en…», son posibles muchas palabras, así que incluso la mejor, *cup*, «taza», recibe solo un 9%. *Once upon a* es el comienzo de los cuentos en inglés, «Érase una vez», y el modelo lo continúa con *time*.

La tercera línea es la más reveladora. Después de 2, 4, 6, 8 una persona diría 10, y GPT-2 pone en primer lugar el 9. Continúa la línea como seguían líneas parecidas en los textos que había leído, y en ellos lo más frecuente después del 8 es probablemente el 9.

Para escribir un texto entero, el modelo toma uno de los tokens probables, lo añade y repite el cálculo. Los modelos que trabajan así se llaman [decodificadores](/glossary/decoder/).

## Por qué basta con una sola tarea

Para adivinar bien la palabra siguiente hay que saber mucho. «La capital de Japón es…» exige un dato, «Las llaves del armario…» exige gramática («están», porque son varias), y el final de una novela policíaca exige entender la trama. Un modelo que aprende a adivinar mejor adquiere todo esto por el camino.

En 2020 los autores de GPT-3 mostraron algo más. El modelo puede hacer una tarea nueva después de ver unos pocos ejemplos en la petición, el texto que recibe, sin ningún cambio en sus pesos, los números que ha aprendido. En su ejemplo la petición tiene varias líneas como `sea otter => loutre de mer` (la nutria marina en inglés y en francés) y termina en `cheese =>`, «queso». Por los ejemplos queda claro que debe seguir una palabra francesa, *fromage*. Esto se llama [aprendizaje en contexto](/glossary/in-context-learning/).

## Cómo creció

| Modelo | Año | Pesos | Lee de una vez |
|---|---|---|---|
| GPT-1 | 2018 | 117 millones | 512 tokens |
| GPT-2 | 2019 | hasta 1560 millones | 1024 tokens |
| GPT-3 | 2020 | 175 000 millones | 2048 tokens |
| GPT-4 | 2023 | no se publicó | 8192 o 32 768 tokens |

El número de pesos se puede calcular. Para ello hay que saber cuántas capas, es decir, pasos de procesamiento, tiene el modelo, qué longitud tienen sus vectores, las listas de números que describen los tokens, cuántos tokens hay en su vocabulario y cuántos lee de una vez.

```python
def weights(layers, width, vocabulary, context):
    # attention, the feed-forward network and LayerNorm
    layer = 12 * width**2 + 13 * width
    return layers * layer + (vocabulary + context) * width + 2 * width

for name, layers, width, context in (("GPT-2 small", 12, 768, 1024),
                                     ("GPT-2 XL", 48, 1600, 1024),
                                     ("GPT-3", 96, 12288, 2048)):
    print(f"{name:12} {weights(layers, width, 50257, context):15,}")
```

<pre class="gl-out" markdown="0"><code>GPT-2 small      124,439,808
GPT-2 XL       1,557,611,200
GPT-3        174,604,259,328</code></pre>

En el programa `width` es la longitud de un vector. Casi todos los pesos de una capa están en seis tablas, que juntas tienen 12 veces `width` al cuadrado. Para GPT-3 el programa da 174 600 millones, que su artículo redondea a 175 000.

OpenAI no ha publicado el tamaño de GPT-4 ni el de los modelos posteriores de ChatGPT. Su informe sobre GPT-4 dice que no contiene más detalles sobre la arquitectura, «incluido el tamaño del modelo». Una excepción es gpt-oss, dos modelos de 2025 que cualquiera puede descargar, con 117 000 y 21 000 millones de pesos.

## GPT y ChatGPT

GPT-3 solo continuaba textos. OpenAI dio un ejemplo. Cuando le pedían explicar a un niño de seis años la llegada a la Luna, GPT-3 escribía más peticiones del mismo tipo, explicarle la gravedad y el Big Bang. Una lista de peticiones parecidas también es una continuación natural.

ChatGPT, publicado el 30 de noviembre de 2022, es un programa de conversación con un GPT dentro. El modelo se entrenó además con ejemplos de buenas respuestas y con las puntuaciones que las personas daban a las respuestas. Esto se llama [RLHF](/glossary/rlhf/), aprendizaje a partir de opiniones humanas. Sigue adivinando el token siguiente, solo que ahora la continuación más probable de una pregunta es una respuesta.

Llama, Qwen y DeepSeek, modelos de otras empresas, funcionan igual, pero con el nombre GPT se suele hablar de los modelos de OpenAI.
