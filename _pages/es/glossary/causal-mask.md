---
layout: term
permalink: /es/glossary/causal-mask/
term: causal-mask
title: Máscara causal
aka: Causal mask, look-ahead mask, en PyTorch el argumento tgt_mask
seo_title: La máscara causal y tgt_mask en PyTorch
seo_description: "Cómo definir tgt_mask en nn.Transformer: forma, 0 y −∞ o True y False, y una prueba de que el futuro no se filtra. Con código y una imagen para probar."
answer: La máscara causal le oculta a cada palabra todo lo que está a su derecha. Durante el entrenamiento el modelo recibe todo el texto a la vez, y sin la máscara espiaría la palabra que tiene que predecir. Con ella ve solo lo que está antes.
play:
  words: [Ella, dijo, que, estaba, agotada, hoy]
  hides: bool, nn.Transformer
  shows: bool, F.scaled_dot_product_attention
  says: "El modelo leyó «{seen}» y predice lo que sigue. Sigue «{next}»."
  note: Cada fila es de la palabra de la izquierda, y las columnas muestran a cuáles puede mirar. Pase a otra fila. Los botones escriben la misma máscara de tres maneras. En la segunda, True oculta una palabra; en la tercera, la deja ver.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Las máscaras y el decodificador entero en código, comparados con PyTorch"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Un modelo que se apoya por completo en esta máscara"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "PyTorch. [torch.nn.Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)."
near: [self-attention, multi-head-attention, cross-attention, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-causal-mask.png
og_image_alt: La máscara causal y tgt_mask en PyTorch
last_modified_at: 2026-12-29
---

{% include glossary/causal-mask.liquid %}

## El código

```python
import torch
from torch import nn

T = 5
mask = nn.Transformer.generate_square_subsequent_mask(T)
print(mask)

layer = nn.TransformerDecoderLayer(d_model=256, nhead=4, batch_first=True)
target, memory = torch.randn(2, T, 256), torch.randn(2, 9, 256)
print(layer(target, memory, tgt_mask=mask).shape)
```

<pre class="gl-out" markdown="0"><code>tensor([[0., -inf, -inf, -inf, -inf],
        [0., 0., -inf, -inf, -inf],
        [0., 0., 0., -inf, -inf],
        [0., 0., 0., 0., -inf],
        [0., 0., 0., 0., 0.]])
torch.Size([2, 5, 256])</code></pre>

`generate_square_subsequent_mask(T)` construye un cuadrado en el que 0 permite mirar y −∞ lo prohíbe. Esos números se suman a las puntuaciones de la [atención](/glossary/self-attention/), que dicen cuánto importa una palabra para otra. Después [softmax](/glossary/softmax/) convierte las puntuaciones en pesos, y donde había −∞ el peso queda exactamente en cero. La última línea de la salida es el tamaño de lo que devuelve la capa, dos frases de cinco palabras con 256 números por palabra.

## Qué recibe nn.Transformer

| Argumento | Forma | Qué oculta |
|---|---|---|
| `tgt_mask` | (T, T) o (N·heads, T, T) | el futuro del texto que se escribe |
| `memory_mask` | (T, S) | una parte del original, casi nunca hace falta |
| `tgt_key_padding_mask` | (N, T) | el relleno al final de las frases cortas |

T es la longitud del texto que el modelo escribe; S, la del texto que ha leído, por ejemplo el original de una traducción (en el código, `memory`); N, el número de frases del lote, es decir, del grupo que se procesa de una vez, y heads, el número de [cabezas de atención](/glossary/multi-head-attention/). Una máscara de tipo float se suma a las puntuaciones, por eso contiene 0 y −∞. En una máscara de tipo bool, True prohíbe.

## Dónde True oculta y dónde muestra

En `nn.Transformer` y `nn.MultiheadAttention`, True oculta la palabra. En `F.scaled_dot_product_attention`, el mismo True la deja pasar. Si se confunden, PyTorch no avisa, y el modelo aprende en silencio de lo que no debía ver.

```python
import torch
import torch.nn.functional as F
from torch import nn

T = 5
forbidden = torch.ones(T, T, dtype=torch.bool).triu(1)  # True above the diagonal
minus_inf = nn.Transformer.generate_square_subsequent_mask(T)
x = torch.randn(1, T, 256)

attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
a = attention(x, x, x, attn_mask=minus_inf)[0]
b = attention(x, x, x, attn_mask=forbidden)[0]  # here True hides
print(torch.allclose(a, b, atol=1e-6))

c = F.scaled_dot_product_attention(x, x, x, attn_mask=~forbidden)  # here True shows
d = F.scaled_dot_product_attention(x, x, x, is_causal=True)
print(torch.allclose(c, d, atol=1e-6))
```

<pre class="gl-out" markdown="0"><code>True
True</code></pre>

El primer True significa que en `nn.MultiheadAttention` una máscara de −∞ y una máscara donde True oculta dieron la misma respuesta. El segundo, que en `F.scaled_dot_product_attention` la máscara invertida funcionó igual que `is_causal=True`, la que viene incorporada.

## Una prueba de que el futuro no se filtra

Cambie la última palabra y mire si cambiaron las salidas de las anteriores. Con la máscara tienen que quedar iguales.

```python
import torch
from torch import nn

T = 5
mask = nn.Transformer.generate_square_subsequent_mask(T)
layer = nn.TransformerDecoderLayer(256, 4, batch_first=True).eval()
target, memory = torch.randn(1, T, 256), torch.randn(1, 9, 256)

changed = target.clone()
changed[0, -1] = torch.randn(256)  # another last word

for name, m in (("with the mask", mask), ("without it", None)):
    before, after = layer(target, memory, tgt_mask=m), layer(changed, memory, tgt_mask=m)
    print(name, torch.allclose(before[:, :-1], after[:, :-1], atol=1e-5))
```

<pre class="gl-out" markdown="0"><code>with the mask True
without it False</code></pre>

## Lo que suele salir mal

- **Una máscara de unos y ceros de tipo float.** El uno simplemente se suma a la puntuación, y el futuro queda a la vista. Use −∞ o el tipo bool.
- **Solo `tgt_is_causal=True`.** Es una pista que acelera el cálculo. Sin la propia `tgt_mask`, PyTorch responde con un RuntimeError.
- **Una máscara de cuatro dimensiones.** El módulo no acepta (N, heads, T, T). Hay que unir las dos primeras en una.
- **Una `tgt_mask` float junto a una `tgt_key_padding_mask` bool.** Funciona, pero con una advertencia. Haga que las dos sean bool.
