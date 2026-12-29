---
layout: term
permalink: /es/glossary/softmax/
term: softmax
title: Softmax y temperatura
aka: Softmax, temperature, top-p
seo_title: Softmax y temperatura, cómo elige palabras un modelo
seo_description: "Qué hace softmax, qué cambia la temperatura y en qué se distingue top-p. La fórmula, código en PyTorch y las probabilidades reales de GPT-2, que puede calentar."
answer: Un modelo de lenguaje da un puntaje a cada token, una palabra o un trozo de palabra, que puede venir después. Softmax convierte esos puntajes en probabilidades que suman uno. La temperatura es un número entre el que se dividen antes los puntajes. Con una temperatura baja el modelo repite siempre lo mismo, y cuanto más alta es, más extravagante es lo que elige.
play:
  other: otros 50 250
  temperature: Temperatura
  drawn: Ocho palabras que sacó a esta temperatura
  again: Otras ocho
  half: Tokens que reúnen el 90% de la probabilidad
  note: Las probabilidades y las palabras son reales, las dio la GPT-2 de 124 millones de parámetros. La frase está en inglés porque de otros idiomas casi no aprendió nada. Un token puede ser un pedazo de palabra, así que con una temperatura alta empieza a escribir disparates.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La temperatura y top-p en un modelo traductor hecho desde cero"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 escribe, y la temperatura cambia lo que escribe"
sources:
  - "Bridle, J. S. (1989). [Training stochastic model recognition algorithms as networks can lead to maximum mutual information estimation of parameters](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). NeurIPS."
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
near: [greedy-decoding, nucleus-sampling, perplexity, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-softmax.png
og_image_alt: Softmax y temperatura, cómo elige palabras un modelo
last_modified_at: 2026-12-29
---

{% include glossary/softmax.liquid %}

## La fórmula

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}$$

Aquí $$p_j$$ es la probabilidad del token número $$j$$, $$z_j$$ es su puntaje y $$\tau$$, la temperatura. La suma recorre todos los tokens $$k$$ del vocabulario. Con $$\tau = 1$$ las probabilidades quedan como las aprendió el modelo. Cuando $$\tau \to 0$$, todo se lo lleva el token con el puntaje más alto, y eso es la decodificación voraz. Cuanto más alta la temperatura, más se parecen entre sí todas las probabilidades. La salida de abajo muestra las cuatro palabras más probables después de «Every morning I drink a cup of» con tres temperaturas.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = tokenizer("Every morning I drink a cup of", return_tensors="pt")
with torch.no_grad():
    scores = model(**prompt).logits[0, -1]

for temperature in (0.5, 1.0, 1.5):
    chances = torch.softmax(scores / temperature, dim=0)
    best = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*chances.topk(4))]
    print(temperature, *best)
```

<pre class="gl-out" markdown="0"><code>0.5 coffee 84% tea 15% water 1% milk 0%
1.0 coffee 47% tea 19% water 5% milk 2%
1.5 coffee 9% tea 5% water 2% milk 1%</code></pre>

## En qué se distingue top-p

La temperatura cambia todas las probabilidades a la vez, y top-p corta la cola, es decir, la larga lista de tokens poco probables. Se toman los tokens en orden, desde el más probable, hasta que juntos reúnen, digamos, el 90%, y se elige solo entre ellos. Después de la frase «Every morning I drink a cup of» hacen falta 149 tokens con temperatura 1 y ya 15 397 con temperatura 2.

| | Temperatura | Top-p |
|---|---|---|
| Qué hace | acerca o separa todas las probabilidades | descarta los tokens poco probables |
| Cuándo no cambia nada | en 1 | en 1 |
| Cuando está cerca de cero | queda un solo token | queda un solo token |

El peligro de la cola es que es larga. Cada token de ella es casi imposible, pero son decenas de miles, y juntos pesan bastante. Basta uno para desviar una frase entera.

## De dónde viene el nombre

La fórmula es mucho más vieja que las redes neuronales. En el siglo XIX, Ludwig Boltzmann describió con ella cómo se reparten la energía las partículas de un gas, y allí la temperatura es una de verdad. El nombre de softmax se lo puso John Bridle en 1989. Soft significa «suave». El máximo común se lo da todo al ganador, y el suave les deja algo a los demás.
