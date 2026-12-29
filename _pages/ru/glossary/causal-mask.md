---
layout: term
permalink: /ru/glossary/causal-mask/
term: causal-mask
title: Каузальная маска
aka: Causal mask, look-ahead mask, в PyTorch аргумент tgt_mask
seo_title: Каузальная маска и tgt_mask в PyTorch
seo_description: "Как задать tgt_mask в nn.Transformer: форма, 0 и −∞ или True и False, проверка, что модель не видит следующих слов. С рабочим кодом и живой картинкой."
answer: Каузальная маска закрывает от каждого слова всё, что стоит правее него. При обучении модель получает весь текст сразу и без маски подглядывала бы в слово, которое должна угадать. С маской она видит только то, что стоит раньше.
play:
  words: [Она, "сказала,", что, очень, устала, сегодня]
  hides: bool, nn.Transformer
  shows: bool, F.scaled_dot_product_attention
  says: "Модель прочла «{seen}» и угадывает, что дальше. Дальше «{next}»."
  note: Строка принадлежит слову слева, столбцы показывают, на кого ему можно смотреть. Наведите на другую строку. Кнопки записывают ту же маску тремя способами. Во втором True закрывает слово, в третьем открывает.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Маски и весь декодер в коде, сверенные с PyTorch"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Модель, которая целиком держится на этой маске"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "PyTorch. [torch.nn.Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)."
near: [self-attention, multi-head-attention, cross-attention, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-causal-mask.png
og_image_alt: Каузальная маска и tgt_mask в PyTorch
last_modified_at: 2026-12-29
---

{% include glossary/causal-mask.liquid %}

## Готовый код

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

`generate_square_subsequent_mask(T)` строит квадрат, в котором 0 разрешает смотреть, а −∞ запрещает. Числа из него прибавляют к оценкам [внимания](/glossary/self-attention/), которые говорят, насколько одно слово важно для другого. Потом [softmax](/glossary/softmax/) превращает оценки в веса, и там, где стояла −∞, вес выходит ровно нулевым. Последняя строка вывода — размер того, что вернул слой, это два предложения по пять слов и 256 чисел на каждое слово.

## Что принимает nn.Transformer

| Аргумент | Форма | Что закрывает |
|---|---|---|
| `tgt_mask` | (T, T) или (N·heads, T, T) | будущее в тексте, который пишется |
| `memory_mask` | (T, S) | часть оригинала, нужна редко |
| `tgt_key_padding_mask` | (N, T) | пустые места в конце коротких предложений |

Здесь T — длина текста, который модель пишет, S — длина текста, который она прочла, например оригинала при переводе (в коде это `memory`), N — число предложений в батче, то есть в пачке, которую обрабатывают за один раз, heads — число [голов внимания](/glossary/multi-head-attention/). Маску из чисел с плавающей точкой прибавляют, поэтому в ней стоят 0 и −∞. В логической маске True запрещает.

## Где True прячет, а где показывает

В `nn.Transformer` и `nn.MultiheadAttention` True закрывает слово. В `F.scaled_dot_product_attention` тот же True его открывает. Об ошибке PyTorch не скажет, модель просто станет учиться на том, чего видеть не должна.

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

Первое True значит, что в `nn.MultiheadAttention` маска из −∞ и маска, где True закрывает, дали один и тот же ответ. Второе значит, что в `F.scaled_dot_product_attention` перевёрнутая маска сработала так же, как встроенная `is_causal=True`.

## Проверка, что модель не видит следующих слов

Замените последнее слово и посмотрите, изменились ли выходы у предыдущих. Под маской они обязаны остаться прежними.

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

## Что обычно идёт не так

- **Маска из единиц и нулей типа float.** Единица всего лишь прибавится к оценке, и будущее останется на виду. Нужны −∞ или тип bool.
- **Один `tgt_is_causal=True`.** Это подсказка, которая ускоряет расчёт. Без самой `tgt_mask` PyTorch ответит RuntimeError.
- **Маска из четырёх измерений.** Формы (N, heads, T, T) модуль не примет, первые два измерения надо слить в одно.
- **`tgt_mask` типа float рядом с `tgt_key_padding_mask` типа bool.** Работает, но с предупреждением. Сделайте обе типа bool.
