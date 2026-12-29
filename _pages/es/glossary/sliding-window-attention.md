---
layout: term
permalink: /es/glossary/sliding-window-attention/
term: sliding-window-attention
title: "Ventana deslizante"
aka: "Sliding-window attention, atención local"
seo_title: "Sliding-window attention, cómo funciona la ventana deslizante"
seo_description: "Cómo funciona la atención cuando cada token ve solo los últimos miles. Hasta dónde ve el modelo, qué hacen Mistral, Gemma 3 y gpt-oss, y código en Python."
answer: "Una ventana deslizante limita la atención del modelo. Cada token (una palabra o un trozo de palabra) mira solo a los que están justo antes, por ejemplo los últimos cuatro mil. Así la memoria deja de crecer con el texto. Lo que se dijo antes le llega al modelo solo de forma indirecta, a través de las palabras intermedias."
draw:
  label: "Nueve palabras y una ventana de cuatro. Cada palabra se ve a sí misma y a las tres anteriores."
  cells:
    - { name: "ella", cells: ["+", "-", "-", "-", "-", "-", "-", "-", "-"] }
    - { name: "dejó", cells: ["+", "+", "-", "-", "-", "-", "-", "-", "-"] }
    - { name: "la", cells: ["+", "+", "+", "-", "-", "-", "-", "-", "-"] }
    - { name: "llave", cells: ["+", "+", "+", "+", "-", "-", "-", "-", "-"] }
    - { name: "debajo", cells: ["-", "+", "+", "+", "+", "-", "-", "-", "-"] }
    - { name: "de", cells: ["-", "-", "+", "+", "+", "+", "-", "-", "-"] }
    - { name: "una", cells: ["-", "-", "-", "+", "+", "+", "+", "-", "-"] }
    - { name: "maceta", cells: ["-", "-", "-", "-", "+", "+", "+", "+", "-"] }
    - { name: "roja", cells: ["-", "-", "-", "-", "-", "+", "+", "+", "+"] }
  note: "Una ventana de cuatro palabras. Cada fila es una palabra de la frase, y las columnas son las mismas palabras en el mismo orden. Las celdas llenas muestran lo que ve la palabra, es decir, ella misma y las tres anteriores. La última palabra, <em>roja</em>, ya no ve <em>ella</em> ni <em>llave</em>."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Una caché con ventana en PyTorch y la prueba con Qwen3-0.6B"
  - url: /blog/2026/hybrid-attention/
    why: "Modelos en los que solo algunas capas ven todo el texto"
sources:
  - "Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825). arXiv."
  - "Beltagy, I., Peters, M. E., & Cohan, A. (2020). [Longformer: the long-document transformer](https://arxiv.org/abs/2004.05150). arXiv."
  - "Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). arXiv."
  - "OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv."
near: [attention-sink, kv-cache, hybrid-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-sliding-window-attention.png
og_image_alt: "Sliding-window attention, cómo funciona la ventana deslizante"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Hasta dónde puede ver el modelo

En cada capa del modelo, una palabra reúne información sobre las palabras que ve. Eso es la [atención](/glossary/self-attention/). En la primera capa, una palabra ve solo su ventana. Pero las palabras que ve ya han reunido información de sus propias ventanas. Por eso en la segunda capa también le llega lo que estaba un poco más atrás, y con cada capa esa distancia aumenta.

```python
import torch

def reach(window, layers, length=40):
    i = torch.arange(length)
    sees = (i[None] <= i[:, None]) & (i[None] > i[:, None] - window)
    seen = torch.eye(length, dtype=torch.bool)
    for _ in range(layers):
        seen = (sees.float() @ seen.float()) > 0        # through the neighbours of neighbours
    return seen[-1].sum().item()

for layers in (1, 2, 4, 8):
    print(layers, "layers:", reach(window=5, layers=layers), "tokens")
```

<pre class="gl-out" markdown="0"><code>1 layers: 5 tokens
2 layers: 9 tokens
4 layers: 17 tokens
8 layers: 33 tokens</code></pre>

Aquí la ventana es de cinco palabras, y cada capa siguiente añade cuatro. El modelo de lenguaje Mistral 7B tiene una ventana de 4096 tokens y 32 capas, así que en la última capa una palabra todavía puede recibir la influencia de algo que está a 131 000 tokens. Pero esa influencia pasa por unos treinta intermediarios, como un rumor contado muchas veces. El sentido general suele conservarse, y un nombre o un número exacto puede perderse.

## Una memoria de tamaño constante

El modelo guarda información de cada palabra leída, y ese almacén se llama [caché KV](/glossary/kv-cache/). Con una ventana, las palabras que quedaron fuera ya no hacen falta. Por eso la palabra nueva se escribe en el lugar de la más antigua, y la caché no crece.

```python
window, slots = 4, [None] * 4
for i, word in enumerate("she put the key under the red flower pot".split()):
    slots[i % window] = word
    print(slots)
```

<pre class="gl-out" markdown="0"><code>['she', None, None, None]
['she', 'put', None, None]
['she', 'put', 'the', None]
['she', 'put', 'the', 'key']
['under', 'put', 'the', 'key']
['under', 'the', 'the', 'key']
['under', 'the', 'red', 'key']
['under', 'the', 'red', 'flower']
['pot', 'the', 'red', 'flower']</code></pre>

Aquí la ventana es de cuatro palabras, y hay cuatro lugares. Cada línea muestra qué hay en ellos después de leer la palabra siguiente. Las palabras y los lugares se cuentan desde cero. La palabra número $$i$$ va al lugar $$i \bmod 4$$, que es el resto de dividir $$i$$ entre cuatro. En la memoria las palabras no siguen el orden de la frase, y eso no causa problemas, porque [junto con cada palabra se guarda también su posición en el texto](/blog/2026/transformers-from-scratch-05-llama/#8-rotary-position-embeddings).

En un texto de 32 000 tokens, la caché de Mistral 7B es ocho veces menor de lo que sería sin ventana.

## Qué modelos la usan

| Modelo | Ventana | En qué capas |
|---|---|---|
| Mistral 7B | 4096 tokens | en todas |
| Gemma 3 | 1024 tokens | en cinco de cada seis; la sexta ve todo el texto |
| gpt-oss, de OpenAI | 128 tokens | en una de cada dos; las demás ven todo el texto |

En muchos modelos solo una parte de las capas tiene ventana. Las capas con ventana siguen las palabras más cercanas, y eso cuesta poco. Las demás ven todo el texto y pueden encontrar lo que se dijo mucho antes. Los autores de Gemma 3 escriben que la calidad casi no se resintió.

## Qué pasa si se le pone una ventana a un modelo ya entrenado

En la [lección sobre los modelos de lenguaje modernos](/blog/2026/transformer-architectures-06-modern/) tomamos el pequeño modelo de lenguaje Qwen3-0.6B, que se entrenó sin ventana, y le permitimos ver solo los últimos 512 tokens. Mientras el texto era más corto, nada cambió. Después del token 512, el error de sus predicciones aproximadamente se duplicó.

La causa estaba en los primeros tokens del texto. Una palabra siempre reparte toda su atención, aunque no haya palabras adecuadas. Durante el entrenamiento el modelo se acostumbra a dar la atención sobrante a los primeros tokens, y con la ventana ya no los ve. Cuando permitimos que el modelo viera siempre los cuatro primeros tokens, el error volvió casi a su nivel anterior. En la página sobre el [sumidero de atención](/glossary/attention-sink/) se explica por qué ocurre.
