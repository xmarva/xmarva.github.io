---
layout: term
permalink: /es/glossary/multi-head-attention/
term: multi-head-attention
title: Atención multicabeza
aka: Multi-head attention, varias atenciones en paralelo
seo_title: Qué es la atención multicabeza (multi-head attention)
seo_description: "Para qué necesita un transformer varias cabezas y qué hace cada una en un traductor entrenado. La fórmula, código en PyTorch y la comparación con la autoatención."
answer: La atención multicabeza son varias atenciones que trabajan en paralelo, y cada una mira el texto a su manera. Se reparten el vector de cada palabra en partes iguales, así que cuatro cabezas pesan lo mismo que una grande.
play:
  heads: Las doce cabezas de un codificador
  name: "Capa {layer}, cabeza {head}"
  says: "El token «{a}» mira a «{b}», con un peso de {n}."
  kinds:
    - Casi siempre mira al token anterior.
    - Casi siempre mira al token siguiente.
    - Descubrió de quién se habla y lleva she al último trozo de researcher.
    - Manda muchos tokens al punto final.
    - Mira hacia adelante y une she con exhausted.
    - El mapa no dice a qué se dedica.
  note: Es el codificador del pequeño traductor del curso, tres capas de cuatro cabezas. En cada mapa, la fila es el token que mira y la columna, el token al que mira. Elija una cabeza y después un token. Nadie repartió las tareas, las cabezas se las quedaron solas.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Las cabezas en código, comparadas con las de PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El traductor cuyas cabezas se ven en esta página"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). [Analyzing multi-head self-attention: specialized heads do the heavy lifting, the rest can be pruned](https://arxiv.org/abs/1905.09418). ACL."
  - "Michel, P., Levy, O., & Neubig, G. (2019). [Are sixteen heads really better than one?](https://arxiv.org/abs/1905.10650) NeurIPS."
near: [self-attention, cross-attention, grouped-query-attention, causal-mask]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-multi-head-attention.png
og_image_alt: Qué es la atención multicabeza (multi-head attention)
last_modified_at: 2026-12-28
---

{% include glossary/multi-head-attention.liquid %}

## La fórmula

$$\operatorname{head}_i = \operatorname{softmax}\!\left(\frac{(XW^Q_i)(XW^K_i)^\top}{\sqrt{d_k}}\right) XW^V_i$$

$$\operatorname{MultiHead}(X) = [\operatorname{head}_1; \dots; \operatorname{head}_h]\, W^O$$

Supongamos que el vector de una palabra tiene 256 números y que hay cuatro cabezas. Cada una trabaja entonces con 64. Las cuatro respuestas se ponen una detrás de otra, y la matriz $$W^O$$ las mezcla en un solo vector.

## En PyTorch

```python
import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def split(self, x):  # (batch, tokens, d) -> (batch, heads, tokens, d / heads)
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x, memory=None, mask=None):
        memory = x if memory is None else memory  # another text makes it cross-attention
        q, k, v = self.split(self.q(x)), self.split(self.k(memory)), self.split(self.v(memory))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(h.transpose(1, 2).flatten(2))  # the heads side by side again


for heads in (1, 4, 8):
    attention = MultiHeadAttention(256, heads)
    weights = sum(p.numel() for p in attention.parameters())
    print(heads, attention(torch.randn(1, 9, 256)).shape, weights)
```

<pre class="gl-out" markdown="0"><code>1 torch.Size([1, 9, 256]) 263168
4 torch.Size([1, 9, 256]) 263168
8 torch.Size([1, 9, 256]) 263168</code></pre>

La forma y el número de pesos son los mismos con cualquier número de cabezas. Solo cambia en cuántas partes se corta el vector.

## Autoatención, atención cruzada y multicabeza

La autoatención y la atención cruzada se distinguen por el origen de las claves y los valores. Cualquiera de las dos puede ser multicabeza, con tantas cabezas como se quiera.

| | Consultas | Claves y valores |
|---|---|---|
| Autoatención | del propio texto | del mismo texto |
| Autoatención con máscara | del texto que se escribe | del mismo texto, solo a la izquierda |
| Atención cruzada | del texto que se escribe | del texto que se lee |

El transformer de 2017 tiene las tres, con ocho cabezas cada una. La red feed-forward que viene después de la atención no tiene cabezas y trabaja cada token entero.

## Cuántas cabezas hacen falta de verdad

- Elena Voita y sus colegas quitaron 38 de las 48 cabezas del codificador de un traductor del inglés al ruso y perdieron apenas 0,15 BLEU. Las que más resistieron tenían tareas a las que se les puede poner nombre, como vigilar la palabra vecina.
- Paul Michel, Omer Levy y Graham Neubig apagaron cabezas en modelos ya entrenados y vieron que en algunas capas basta con una.
