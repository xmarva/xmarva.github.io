---
layout: term
permalink: /es/glossary/cross-attention/
term: cross-attention
title: Atención cruzada
aka: Cross-attention, la atención del decodificador al codificador
seo_title: Qué es la atención cruzada (cross-attention)
seo_description: "Qué es la atención cruzada, de dónde salen consultas, claves y valores y en qué se distingue de la autoatención. Con fórmula y código en PyTorch."
answer: La atención cruzada une dos secuencias, por ejemplo una traducción y su original. Cada palabra nueva de una traducción puede mirar todo el original y tomar lo que necesita. Para eso la atención calcula tres vectores. La consulta dice qué busca la palabra y sale del texto que el modelo escribe. La clave ayuda a encontrar una palabra y el valor guarda lo que esta entrega; ambos salen del texto que el modelo lee.
play:
  writing: El texto ruso, que el modelo escribe
  reading: El texto inglés, que el modelo lee
  note: Elija un trozo ruso y verá a qué trozo inglés mira con más atención. Los pesos son del pequeño traductor del curso, entrenado con medio millón de pares de frases. Nadie le dijo qué palabra corresponde a cuál. Se muestra la segunda de las tres capas del decodificador, la parte del modelo que escribe. En cada capa trabajan a la vez cuatro atenciones, llamadas cabezas, y los pesos son la media de las cuatro.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La atención cruzada en código, comparada con la de PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El modelo del que sale la imagen de esta página"
sources:
  - "Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). ICLR."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [self-attention, multi-head-attention, causal-mask, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-cross-attention.png
og_image_alt: Qué es la atención cruzada (cross-attention)
last_modified_at: 2026-12-29
---

{% include glossary/cross-attention.liquid %}

## La fórmula

Sea $$X$$ la matriz con los vectores del texto que el modelo escribe y $$M$$ la de los vectores del original, que da el codificador, la parte del modelo que lee. Las dos tienen una fila por token. Las matrices aprendidas $$W_Q$$, $$W_K$$ y $$W_V$$ los convierten en [consultas, claves y valores](/glossary/query-key-value/), y $$d_k$$ es la longitud de una clave. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas.

$$\operatorname{softmax}\!\left(\frac{(XW_Q)(MW_K)^\top}{\sqrt{d_k}}\right) MW_V$$

La [softmax](/glossary/softmax/) se calcula por filas, de modo que los pesos que un token nuevo da a los tokens del original suman uno. Ponga $$X$$ en lugar de $$M$$ y la misma fórmula da la [autoatención](/glossary/self-attention/), en la que las palabras miran su propio texto.

## En PyTorch

```python
import torch
from torch import nn

english = torch.randn(1, 9, 256)  # the text being read: 9 tokens
russian = torch.randn(1, 12, 256)  # the text being written: 12 tokens

attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
out, weights = attention(query=russian, key=english, value=english)

print(out.shape)  # one new vector for every Russian token
print(weights.shape)  # how much each of them took from each English token
```

<pre class="gl-out" markdown="0"><code>torch.Size([1, 12, 256])
torch.Size([1, 12, 9])</code></pre>

## En qué se distingue de la autoatención

| | Atención cruzada | Autoatención |
|---|---|---|
| Consultas | del texto que se escribe | del propio texto |
| Claves y valores | del texto que se lee | del mismo texto |
| Matriz de pesos | 12 × 9 en el ejemplo de arriba | 12 × 12, siempre cuadrada |
| [Máscara causal](/glossary/causal-mask/) | no hace falta, el original ya está entero | hace falta en un decodificador |
| Mientras el modelo escribe | claves y valores se calculan una vez | con cada token se añaden una clave y un valor |

## Dónde se usa

- [T5](/blog/2026/transformer-architectures-05-t5/) lee una pregunta junto con el esquema de una base de datos y escribe la consulta en SQL. En cada capa de su decodificador, la atención cruzada va justo después de la autoatención.
- [Whisper](/blog/2026/transformer-architectures-14-whisper/) escribe texto mirando 1500 vectores de sonido. La pequeña whisper-tiny tiene seis [cabezas de atención](/glossary/multi-head-attention/) que miran justo el punto de la grabación donde suena la palabra. Por ellas se sabe en qué segundo se dijo.
- GPT y Llama no la tienen. La pregunta y la respuesta están allí en una sola secuencia, y basta con la autoatención.
