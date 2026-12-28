---
layout: term
permalink: /ru/glossary/multi-head-attention/
term: multi-head-attention
title: Многоголовое внимание
aka: Multi-head attention
seo_title: Многоголовое внимание (multi-head attention)
seo_description: "Зачем трансформеру несколько голов и чем занята каждая из них в обученном переводчике. Формула, код на PyTorch и сравнение с самовниманием и перекрёстным."
answer: Многоголовое внимание — это несколько вниманий, которые работают рядом и смотрят на текст каждое по-своему. Вектор слова делят между ними поровну, поэтому четыре головы весят столько же, сколько одна большая.
play:
  heads: Двенадцать голов энкодера
  name: "Слой {layer}, голова {head}"
  says: "Токен «{a}» смотрит на «{b}», вес {n}."
  kinds:
    - Почти всегда глядит на предыдущий токен.
    - Чаще всего глядит на следующий токен.
    - Нашла, о ком речь, и ведёт she к последнему кусочку слова researcher.
    - Многие токены отправляет к точке в конце предложения.
    - Глядит вперёд и связывает she с exhausted.
    - Чем она занята, по карте не скажешь.
  note: Это энкодер маленького переводчика из курса, три слоя по четыре головы. На картах строка принадлежит тому, кто смотрит, столбец тому, на кого. Выберите голову, а потом токен. Обязанностей никто не распределял, головы разобрали их сами.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Головы в коде, сверенные с PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Переводчик, чьи головы показаны на этой странице"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). [Analyzing multi-head self-attention: specialized heads do the heavy lifting, the rest can be pruned](https://arxiv.org/abs/1905.09418). ACL."
  - "Michel, P., Levy, O., & Neubig, G. (2019). [Are sixteen heads really better than one?](https://arxiv.org/abs/1905.10650) NeurIPS."
near: [self-attention, cross-attention, grouped-query-attention, causal-mask]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-multi-head-attention.png
og_image_alt: Многоголовое внимание (multi-head attention)
last_modified_at: 2026-12-28
---

{% include glossary/multi-head-attention.liquid %}

## Формула

$$\operatorname{head}_i = \operatorname{softmax}\!\left(\frac{(XW^Q_i)(XW^K_i)^\top}{\sqrt{d_k}}\right) XW^V_i$$

$$\operatorname{MultiHead}(X) = [\operatorname{head}_1; \dots; \operatorname{head}_h]\, W^O$$

Пусть вектор слова состоит из 256 чисел, а голов четыре. Тогда каждая голова работает с 64 числами. Четыре ответа ставят друг за другом, и матрица $$W^O$$ перемешивает их в один вектор.

## На PyTorch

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

Сколько голов ни возьми, форма ответа и число весов остаются прежними. Меняется только то, на сколько частей разрезан вектор.

## Самовнимание, перекрёстное и многоголовое

Самовнимание и перекрёстное различаются тем, откуда берут ключи и значения. Многоголовым бывает и то и другое, голов может быть сколько угодно.

| | Запросы | Ключи и значения |
|---|---|---|
| Самовнимание | из самого текста | из него же |
| Самовнимание с маской | из текста, который пишется | из него же, но только слева |
| Перекрёстное внимание | из текста, который пишется | из текста, который читается |

В трансформере 2017 года есть все три, и у каждого по восемь голов. У полносвязной сети, которая стоит после внимания, голов нет, она обрабатывает каждый токен целиком.

## Сколько голов на самом деле нужно

- Елена Войта с коллегами убрали у англо-русского переводчика 38 голов энкодера из 48, и качество просело всего на 0,15 BLEU. Дольше всех продержались те, чью работу можно назвать, например голова, которая следит за соседним словом.
- Пол Мишель, Омер Леви и Грэм Ньюбиг выключали головы у обученных моделей и увидели, что в некоторых слоях хватает и одной.
