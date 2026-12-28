---
layout: term
permalink: /es/glossary/cross-attention/
term: cross-attention
title: Atención cruzada
aka: Cross-attention, la atención del decodificador al codificador
seo_title: Qué es la atención cruzada (cross-attention)
seo_description: "Qué es la atención cruzada, de dónde salen consultas, claves y valores y en qué se distingue de la autoatención. Con la fórmula, código en PyTorch y una imagen para probar."
answer: La atención cruzada une dos secuencias, por ejemplo una traducción y su original. Las consultas vienen de la que el modelo escribe, y las claves y los valores, de la que lee, así que cada palabra nueva puede consultar el original entero.
play:
  writing: El texto ruso, que el modelo escribe
  reading: El texto inglés, que el modelo lee
  note: Elija un trozo ruso y verá a qué trozo inglés mira con más atención. Los pesos son del pequeño traductor del curso, entrenado con medio millón de pares de frases. Nadie le dijo qué palabra corresponde a cuál. Se muestra la segunda de las tres capas del decodificador, con la media de sus cuatro cabezas.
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
last_modified_at: 2026-12-28
---

{% include glossary/cross-attention.liquid %}

## La fórmula

Sea $$X$$ la matriz con los vectores del texto que el modelo escribe y $$M$$ la salida del codificador, con una fila por token.

$$\operatorname{softmax}\!\left(\frac{(XW_Q)(MW_K)^\top}{\sqrt{d_k}}\right) MW_V$$

La softmax se calcula por filas, de modo que cada token nuevo reparte exactamente una unidad de atención entre los tokens del original. Ponga $$X$$ en lugar de $$M$$ y la misma fórmula da la autoatención.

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
| Máscara causal | no hace falta, el original ya está entero | hace falta en un decodificador |
| Mientras el modelo escribe | claves y valores se calculan una vez | se añade uno más de cada con cada token |

## Dónde se usa

- [T5](/blog/2026/transformer-architectures-05-t5/) lee una pregunta junto con el esquema de una base de datos y escribe la consulta en SQL. En cada capa de su decodificador, la atención cruzada va justo después de la autoatención.
- [Whisper](/blog/2026/transformer-architectures-14-whisper/) escribe texto mirando 1500 vectores de sonido. En la pequeña whisper-tiny, seis cabezas siguen el habla tan de cerca que indican el momento de cada palabra.
- GPT y Llama no la tienen. La pregunta y la respuesta están allí en una sola secuencia, y basta con la autoatención.
