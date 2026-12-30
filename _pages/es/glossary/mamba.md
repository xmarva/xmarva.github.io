---
layout: term
permalink: /es/glossary/mamba/
term: mamba
title: "Mamba"
aka: "Selective state space model, modelo de espacio de estados selectivo"
seo_title: "Mamba, un modelo de lenguaje con memoria de tamaño fijo"
seo_description: "Cómo lee Mamba un texto sin atención, por qué su memoria no crece, cómo elige qué recordar y qué hace peor que un transformer. Con ejemplos de código."
answer: "Mamba es un modelo de lenguaje que trabaja sin atención, el mecanismo con el que GPT y otros modelos parecidos miran atrás, a todas las palabras anteriores. Mamba guarda un resumen de lo leído, una lista de números de longitud fija, y lo actualiza después de cada palabra. Por eso un texto largo no ocupa más memoria que uno corto. A cambio, repite peor los detalles exactos. Albert Gu y Tri Dao lo publicaron en diciembre de 2023."
draw:
  label: "Memoria para un texto ya leído. Con atención, 37 megabytes tras 1000 tokens y 369 tras 10 000. Mamba necesita 1,5 megabytes en los dos casos."
  rows:
    - { name: "atención, 1000", width: 10, text: "37 MB", rest: true }
    - { name: "atención, 10 000", width: 100, text: "369 MB", rest: true }
    - { name: "Mamba, 1000", width: 1, text: "1,5 MB" }
    - { name: "Mamba, 10 000", width: 1, text: "1,5 MB" }
  note: "Cuánta memoria necesita un modelo para un texto de 1000 y de 10 000 tokens (palabras y trozos de palabras). «Atención» es un modelo del tamaño de GPT-2, y <em>Mamba</em> es el modelo más pequeño de esa familia."
lessons:
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba escrito en PyTorch, paso a paso"
  - url: /blog/2026/hybrid-attention/
    why: "Modelos que combinan capas parecidas a Mamba con atención"
sources:
  - "Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv."
  - "Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). ICML."
  - "Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv."
  - "Mistral AI (2024). [Codestral Mamba](https://mistral.ai/news/codestral-mamba). Mistral blog."
near: [state-space-model, hybrid-attention, kv-cache, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mamba.png
og_image_alt: "Mamba, un modelo de lenguaje con memoria de tamaño fijo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un resumen en lugar de mirar atrás

Un modelo de lenguaje escribe un texto token a token, es decir, por palabras y trozos de palabras. Procesa el texto por pasos, llamados capas. Un [transformer](/glossary/transformer/), el tipo de red neuronal en el que se basa GPT, guarda en cada capa dos listas de números por cada token leído, y las recorre todas para cada token nuevo. Ese almacén se llama [caché KV](/glossary/kv-cache/). Cuanto más largo es el texto, más memoria y más trabajo hacen falta.

Mamba tiene en cada capa un estado, una lista de números de longitud fija. Lee un token, cambia el estado y pasa al siguiente.

```python
from transformers import AutoConfig

mamba = AutoConfig.from_pretrained("state-spaces/mamba-130m-hf")
gpt2 = AutoConfig.from_pretrained("gpt2")

# in every layer 1,536 rows, each of 16 numbers of state and the last 4 inputs
state = mamba.num_hidden_layers * mamba.intermediate_size * (
    mamba.state_size + mamba.conv_kernel)
# for every layer and token: a key and a value of 768 numbers each
per_token = gpt2.n_layer * 2 * gpt2.n_embd

for tokens in (10, 100, 1000, 10_000, 100_000):
    print(f"{tokens:7,} tokens   attention {tokens * per_token * 2 / 1e6:7.1f} MB",
          f"  Mamba {state * 2 / 1e6:.1f} MB")  # 2 bytes for a number
```

<pre class="gl-out" markdown="0"><code>     10 tokens   attention     0.4 MB   Mamba 1.5 MB
    100 tokens   attention     3.7 MB   Mamba 1.5 MB
  1,000 tokens   attention    36.9 MB   Mamba 1.5 MB
 10,000 tokens   attention   368.6 MB   Mamba 1.5 MB
100,000 tokens   attention  3686.4 MB   Mamba 1.5 MB</code></pre>

El programa toma de la configuración los tamaños de dos modelos, GPT-2 con 124 millones de pesos, es decir, números aprendidos, y el Mamba más pequeño con 130 millones, y calcula la memoria. El estado de Mamba son 1536 filas de 20 números en cada una de las 24 capas, 737 280 números de 2 bytes, y de ahí salen 1,5 MB. GPT-2 lee como máximo 1024 tokens, así que para textos más largos la columna *attention*, «atención», muestra lo que necesitaría un modelo de su tamaño.

## Cómo elige qué recordar

Mamba es un [modelo de espacio de estados](/glossary/state-space-model/). En los modelos anteriores de este tipo el estado se actualizaba igual después de cada token, y una palabra importante se olvidaba tan rápido como una sin importancia. En Mamba cada token tiene su propio paso, que dice qué parte del estado se sustituye.

$$h_t = e^{-\Delta_t}\, h_{t-1} + (1 - e^{-\Delta_t})\, x_t$$

Es una fórmula simplificada, en la que el token y el estado son un número cada uno. Aquí $$h_t$$ es el estado después del token número $$t$$, $$x_t$$ es el número nuevo y $$\Delta_t$$ es el paso. El factor $$e^{-\Delta_t}$$ está entre 0 y 1 y muestra qué parte del estado anterior se conserva. Con un paso cercano a cero el estado queda como estaba. Con un paso grande el número nuevo ocupa su lugar.

```python
import math

inputs = [0, 7, 0.4, -0.3, 0.5, 3, -0.2, 0.1, 0.4]
important = [abs(x) > 1 for x in inputs]

def read(steps):
    state = 0
    for x, step in zip(inputs, steps):
        keep = math.exp(-step)  # the part of the state that survives
        state = keep * state + (1 - keep) * x
        yield round(state, 1)

print("input    ", *(f"{x:5}" for x in inputs))
print("same step", *(f"{x:5}" for x in read([0.5] * len(inputs))))
print("selective", *(f"{x:5}" for x in read([5 if i else 0.01 for i in important])))
```

<pre class="gl-out" markdown="0"><code>input         0     7   0.4  -0.3   0.5     3  -0.2   0.1   0.4
same step   0.0   2.8   1.8   1.0   0.8   1.7   0.9   0.6   0.5
selective   0.0   7.0   6.9   6.8   6.8   3.0   3.0   3.0   2.9</code></pre>

En la entrada (*input*) importan el 7 y el 3, y lo demás es ruido. En la segunda línea (*same step*) el paso es igual para todos los números. El 7 entra en el estado solo en parte, que pasa a ser 2,8, y tres números más tarde el estado ha bajado a 0,8. En la tercera línea (*selective*) el paso es grande para los números importantes y minúsculo para el ruido. El estado conserva el 7 casi sin cambios hasta que llega el 3.

Los números importantes los marcamos nosotros, con la regla «mayor que 1». Mamba aprende de los textos qué paso dar a cada token. Por eso se lo llama selectivo.

## Qué hace peor

Un resumen de tamaño fijo no puede guardarlo todo. En 2024 Samy Jelassi y sus colegas dieron a los modelos una guía telefónica en la petición, el texto que recibe el modelo, y preguntaron por uno de los números. Cuando la guía era bastante larga, un transformer con 410 millones de pesos lo hacía mejor que un Mamba con 2800 millones.

En cambio, se le da bien continuar un texto largo y coherente. En nuestra [lección](/blog/2026/transformer-architectures-10-mamba/) dimos al Mamba más pequeño fragmentos de libros cuatro veces más largos que los textos de su entrenamiento. El error al predecir el token siguiente es un número, y cuanto menor es, mejor. Al final de los fragmentos Mamba tenía 3,16, y cerca del principio, 3,05, casi lo mismo. En Pythia-160m, un transformer de tamaño parecido, el error subió de 3,22 a 7,65.

## Dónde se usa

Según sus autores, Mamba genera cinco veces más tokens por segundo que los transformers de tamaño parecido. Mistral publicó Codestral Mamba, un modelo que escribe código.

Es más frecuente combinar los dos diseños. En Jamba, de AI21, hay una capa con atención por cada siete capas de Mamba. Las capas de Mamba leen textos largos con poco gasto, y la atención encuentra en ellos los detalles exactos. Estos modelos se llaman [híbridos](/glossary/hybrid-attention/).
