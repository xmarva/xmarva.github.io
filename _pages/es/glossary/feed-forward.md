---
layout: term
permalink: /es/glossary/feed-forward/
term: feed-forward
title: "Red feed-forward"
aka: "Feed-forward network, FFN, MLP"
seo_title: "Red feed-forward en un transformer y qué guarda dentro"
seo_description: "Qué hace la red feed-forward después de la atención, cuántos pesos del modelo guarda y a qué responde una de sus neuronas en GPT-2, con código."
answer: "Una red feed-forward es la parte de un transformer que procesa los tokens de uno en uno. Un token es una palabra o un trozo de palabra, y el transformer es el diseño en el que se basan GPT y otros modelos de lenguaje. Primero el mecanismo de atención reúne información de los demás tokens y después la red feed-forward procesa lo reunido. En GPT-2 guarda dos tercios de los pesos de cada capa, es decir, de los números que el modelo ha aprendido."
draw:
  label: "Los pesos de GPT-2. Las redes feed-forward guardan 56,7 millones, la atención 28,3 millones y todo lo demás 39,4 millones."
  rows:
    - { name: "Redes feed-forward", width: 100, text: "56,7 millones" }
    - { name: "Atención", width: 50, text: "28,3 millones", rest: true }
    - { name: "Todo lo demás", width: 70, text: "39,4 millones", rest: true }
  note: "Dónde están los números aprendidos (los pesos) de la versión más pequeña de GPT-2, un modelo de lenguaje de OpenAI. La mayor parte está en las redes feed-forward. «Todo lo demás» es sobre todo la tabla que convierte cada token en una lista de números."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Cómo escribir una red feed-forward y ponerla en un transformer"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Qué cambia si la red de 2017 se sustituye por SwiGLU"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). [Locating and editing factual associations in GPT](https://arxiv.org/abs/2202.05262). NeurIPS."
  - "Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). arXiv."
near: [swiglu, activation-functions, self-attention, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-feed-forward.png
og_image_alt: "Red feed-forward en un transformer y qué guarda dentro"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## En qué lugar del modelo está

Un modelo de lenguaje convierte cada token en una lista de números, un vector. Un transformer es una pila de capas, y cada capa cambia esos vectores en dos pasos.

El primer paso es la [atención](/glossary/self-attention/), en la que los tokens toman información unos de otros. En «en el parque había un banco», el vector de «banco» toma algo del vector de «parque», y el modelo entiende que se trata de un asiento.

El segundo paso es la red feed-forward. Toma los vectores de uno en uno y no ve a los vecinos. La misma red, con los mismos pesos, procesa todos los tokens del texto. *Feed-forward* significa «hacia adelante», porque los números solo avanzan, de la entrada a la salida, sin volver atrás. En español también se llama red prealimentada.

## Qué ocurre dentro

Un vector de GPT-2 tiene 768 números. La primera tabla de pesos los convierte en 3072, cuatro veces más. Cada número nuevo es la suma de los 768 anteriores, cada uno multiplicado por su propio peso. Después todos pasan por una [función de activación](/glossary/activation-functions/), una curva que deja pasar los números positivos grandes y frena los negativos. La segunda tabla vuelve a dejarlos en 768.

$$\text{FFN}(x) = f(x W_1 + b_1)\, W_2 + b_2$$

Aquí $$x$$ es el vector del token, $$W_1$$ y $$W_2$$ son las dos tablas y $$f$$ es la función de activación. Las letras $$b_1$$ y $$b_2$$ son otras dos listas de números aprendidos, que simplemente se suman.

La curva del medio es necesaria. Dos tablas seguidas, sin nada entre ellas, hacen el mismo trabajo que una sola. Multiplicar por una tabla y luego por otra es lo mismo que multiplicar una vez por su producto.

Contemos cuántos pesos ocupan estas redes en GPT-2.

```python
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")

def count(parts):
    return sum(p.numel() for part in parts for p in part.parameters())

layers = gpt2.transformer.h
parts = {"feed-forward networks": [layer.mlp for layer in layers],
         "attention": [layer.attn for layer in layers],
         "the whole model": [gpt2]}
for name, part in parts.items():
    print(f"{name:21} {count(part):>11,}")
```

<pre class="gl-out" markdown="0"><code>feed-forward networks  56,669,184
attention              28,348,416
the whole model       124,439,808</code></pre>

Las redes feed-forward de las doce capas guardan 56,7 millones de pesos de un total de 124 millones, el doble que la atención (*attention*) y casi la mitad de todo el modelo.

## Qué hace una neurona

Cada uno de los 3072 números del medio se llama neurona. Cuando ese número se hace grande, se dice que la neurona responde. La primera tabla decide a qué texto responde. La segunda decide qué añade entonces al vector.

En 2021 Mor Geva y sus colegas mostraron que esto funciona como una memoria hecha de pares. La primera tabla reconoce un patrón en el texto y la segunda hace más probables ciertas palabras siguientes.

Esta es una neurona de GPT-2. El programa cuenta las capas y las neuronas desde cero, así que la capa 10 es la undécima de doce.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER, NEURON = 10, 391
mlp = gpt2.transformer.h[LAYER].mlp

# the words this neuron makes more likely
words = gpt2.lm_head.weight - gpt2.lm_head.weight.mean(0)
best = (words @ mlp.c_proj.weight[NEURON]).topk(7).indices
print("suggests", [tokenizer.decode(i).strip() for i in best])

# how strongly it answers to the end of a sentence
answers = []
mlp.act.register_forward_hook(
    lambda module, given, out: answers.append(out[0, -1, NEURON].item()))
for text in ["She lives with her parents and", "He wrote to his mother and",
             "The engine has two valves and", "She bought bread and"]:
    gpt2(**tokenizer(text, return_tensors="pt"))
    print(f"{answers[-1]:5.2f}", text)
```

<pre class="gl-out gl-told" markdown="0"><code>suggests ['relatives', 'brother', 'cousins', 'siblings', 'family', 'cousin', 'nephew']
 2.30 She lives with her parents and
 1.88 He wrote to his mother and
-0.11 The engine has two valves and
-0.13 She bought bread and</code></pre>

En la primera línea están las palabras que esta neurona hace más probables: parientes, hermano, primos, hermanos, familia, primo, sobrino. Las siete son de la familia.

Debajo hay cuatro frases sin terminar y la respuesta de la neurona tras la última palabra de cada una. Si la frase habla de los padres (*parents*) o de la madre (*mother*), la respuesta es de alrededor de 2. Si habla de un motor (*engine*) o de pan (*bread*), es casi cero.

Elegimos esta neurona porque es fácil de entender. Muchas otras responden a varias cosas sin relación entre sí, y no hay un nombre corto que les sirva.

## Aquí también se guardan datos

En 2022 Kevin Meng y sus colegas buscaron dónde guarda un modelo el dato que necesita para terminar la frase «La Space Needle está en la ciudad de…» (es una torre de Seattle). El papel principal lo tenían las redes feed-forward de las capas intermedias.

Después cambiaron los pesos de una de esas redes, y el modelo empezó a responder que la Space Needle está en París.

## Cómo es en distintos modelos

| Modelo | Números en un vector | Dentro de la red | Cómo está hecha la red |
|---|---|---|---|
| GPT-2 | 768 | 3072 | dos tablas y la curva [GELU](/glossary/gelu/) |
| BERT | 768 | 3072 | dos tablas y la curva GELU |
| Llama 2 7B | 4096 | 11 008 | [SwiGLU](/glossary/swiglu/), tres tablas |
| Qwen3 0.6B | 1024 | 3072 | SwiGLU, tres tablas |

Algunos modelos grandes tienen muchas redes feed-forward en una capa y envían cada token solo a unas pocas. Esto se llama [mezcla de expertos](/blog/2026/mixture-of-experts/).
