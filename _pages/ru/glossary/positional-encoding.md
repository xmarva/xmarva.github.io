---
layout: term
permalink: /ru/glossary/positional-encoding/
term: positional-encoding
title: Позиционное кодирование
aka: Positional encoding, синусоидальное кодирование позиций
seo_title: Позиционное кодирование, зачем и синус, и косинус
seo_description: "Как трансформер узнаёт порядок слов. Формула с синусом и косинусом, почему одного синуса мало, проверка на PyTorch и чем синусы заменили в BERT и Llama."
answer: Позиционное кодирование сообщает трансформеру, на каком месте стоит слово. Внимание само по себе порядка не замечает, поэтому к вектору каждого слова прибавляют ещё один, собранный из синусов и косинусов его номера.
play:
  both: Синус и косинус
  sine: Один синус
  table: Позиции идут слева направо, сверху синусы, под ними косинусы
  alike: Сходство выбранной позиции с остальными
  position: Позиция
  place: Позиция
  says_both: "Сходство позиции {p} с самой собой {own}, с соседней {next}. Двигайте ползунок, числа не изменятся."
  says_sine: "Сходство позиции {p} с самой собой {own}, с соседней {next}. Сдвиньте ползунок, и числа станут другими."
  says_zero: В самом начале все синусы равны нулю. Нулевая позиция не похожа ни на кого, даже на себя.
  note: Сходство здесь то же, каким пользуется внимание, скалярное произведение двух векторов. Чисел в векторе 256, как у переводчика из курса. На картинке быстрая половина волн, остальные на таком отрезке почти не меняются.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Порядок слов в коде и в картинках"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Как синусы уступили место RoPE"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv."
near: [rope, embedding, self-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-positional-encoding.png
og_image_alt: Позиционное кодирование, зачем и синус, и косинус
last_modified_at: 2026-12-28
---

{% include glossary/positional-encoding.liquid %}

## Формула

$$PE_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right) \qquad PE_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$$

Здесь $$p$$ — номер слова, $$i$$ — номер пары, $$d$$ — длина вектора. Первая пара проходит радиан за слово, последняя почти стоит на месте. Вместе они работают как стрелки часов. Секундная различает соседей, часовая помнит, далеко ли от начала.

## Почему одного синуса мало

Синус и косинус одной частоты задают точку на круге. Сдвиг на $$k$$ слов поворачивает её на один и тот же угол, где бы слово ни стояло:

$$\begin{pmatrix} \sin\omega(p+k) \\ \cos\omega(p+k) \end{pmatrix} = \begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{pmatrix} \begin{pmatrix} \sin\omega p \\ \cos\omega p \end{pmatrix}$$

В матрице нет $$p$$, и «тремя словами раньше» значит одно и то же в начале и в конце текста. На этом и строили расчёт авторы трансформера.

С одним синусом фокус не удаётся. Чтобы сдвинуть $$\sin\omega p$$ на $$k$$, нужен $$\cos\omega p$$, а его выбросили.

## Проверка на PyTorch

Слева номер позиции, в скобках её сходство с собой и с позициями через 1, 2, 5 и 10 слов.

```python
import torch


def encoding(positions, d=256):
    p = torch.arange(positions)[:, None]
    speed = 10000 ** (-torch.arange(0, d, 2) / d)  # from one radian a step to almost none
    return torch.stack((torch.sin(p * speed), torch.cos(p * speed)), -1).flatten(1)


def compare(pe, steps=(0, 1, 2, 5, 10)):  # each position with those a few steps ahead
    for p in (0, 3, 30):
        print(p, [round((pe[p] @ pe[p + k]).item(), 1) for k in steps])


pe = encoding(100)
compare(pe)
compare(pe[:, 0::2])  # sines only
```

<pre class="gl-out" markdown="0"><code>0 [128.0, 124.4, 115.5, 94.6, 86.5]
3 [128.0, 124.4, 115.5, 94.6, 86.5]
30 [128.0, 124.4, 115.5, 94.6, 86.5]
0 [0.0, 0.0, 0.0, 0.0, 0.0]
3 [16.9, 15.3, 11.7, 4.8, 3.1]
30 [32.9, 30.9, 26.4, 16.9, 13.1]</code></pre>

С синусом и косинусом все строки одинаковы. С одним синусом каждая позиция меряет расстояние своей линейкой, а у нулевой линейки нет вовсе.

## Чем пользуются теперь

| | Что делает | Где |
|---|---|---|
| Синусы и косинусы | прибавляются к вектору слова | трансформер 2017 года, энкодер Whisper |
| Выученные векторы | прибавляются к вектору слова, по одному на место | BERT, GPT-2 |
| Относительный сдвиг | прибавляется к оценкам внимания | T5 |
| RoPE | поворачивает запросы и ключи | Llama |

Выученные векторы авторы трансформера тоже пробовали и разницы почти не нашли. Синусы они оставили в надежде, что модель справится и с текстом длиннее тех, на которых училась.
