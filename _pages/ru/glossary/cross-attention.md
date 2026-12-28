---
layout: term
permalink: /ru/glossary/cross-attention/
term: cross-attention
title: Перекрёстное внимание
aka: Cross-attention, внимание декодера к энкодеру
seo_title: Перекрёстное внимание (cross-attention) в трансформере
seo_description: "Что такое cross-attention, откуда берутся запросы, ключи и значения и чем оно отличается от самовнимания. С формулой, кодом на PyTorch и живой картинкой."
answer: Перекрёстное внимание связывает две последовательности, например перевод и оригинал. Запросы приходят из той, которую модель пишет, а ключи и значения из той, которую она читает, поэтому каждое новое слово может справиться с оригиналом целиком.
play:
  writing: Русский текст, модель его пишет
  reading: Английский текст, модель его читает
  note: Выберите русский кусочек, и станет видно, на какой английский он смотрит пристальнее всего. Веса взяты у маленького переводчика из курса, который учился на полумиллионе пар предложений. Какое слово чему соответствует, ему никто не подсказывал. Показан второй слой декодера из трёх, среднее по четырём головам.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Перекрёстное внимание в коде, сверенное с PyTorch"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Модель, у которой взята картинка с этой страницы"
sources:
  - "Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). ICLR."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [self-attention, multi-head-attention, causal-mask, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-cross-attention.png
og_image_alt: Перекрёстное внимание (cross-attention) в трансформере
last_modified_at: 2026-12-28
---

{% include glossary/cross-attention.liquid %}

## Формула

Пусть $$X$$ — векторы текста, который модель пишет, а $$M$$ — выход энкодера, по строке на токен.

$$\operatorname{softmax}\!\left(\frac{(XW_Q)(MW_K)^\top}{\sqrt{d_k}}\right) MW_V$$

Softmax берётся по строке, так что каждый новый токен раздаёт токенам оригинала ровно единицу внимания. Подставьте вместо $$M$$ тот же $$X$$, и получится самовнимание.

## На PyTorch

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

## Чем оно отличается от самовнимания

| | Перекрёстное внимание | Самовнимание |
|---|---|---|
| Запросы | из текста, который пишется | из самого текста |
| Ключи и значения | из текста, который читается | из него же |
| Матрица весов | 12 × 9 в примере выше | 12 × 12, всегда квадрат |
| Каузальная маска | не нужна, оригинал уже весь на месте | нужна в декодере |
| Пока модель пишет | ключи и значения считаются один раз | с каждым токеном прибавляется ещё по одному |

## Где работает

- [T5](/blog/2026/transformer-architectures-05-t5/) читает вопрос вместе со схемой базы данных и пишет запрос на SQL. В каждом слое его декодера перекрёстное внимание стоит сразу после самовнимания.
- [Whisper](/blog/2026/transformer-architectures-14-whisper/) пишет текст, глядя на 1500 векторов звука. У маленькой whisper-tiny шесть голов следят за речью так внимательно, что по ним узнают время каждого слова.
- В GPT и Llama его нет. Вопрос и ответ лежат там в одной последовательности, и хватает самовнимания.
