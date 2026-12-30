---
layout: term
permalink: /ru/glossary/scaled-dot-product/
term: scaled-dot-product
title: "Масштабированное скалярное произведение"
aka: "Scaled dot-product attention, деление на √d"
seo_title: "Scaled dot-product attention, зачем делить на √d"
seo_description: "Зачем внимание делит оценки на корень из d. Что делает softmax без деления, проверка на числах, формула и функция scaled_dot_product_attention в PyTorch."
answer: "Скалярное произведение показывает, насколько два вектора подходят друг другу. Чем больше в векторах чисел, тем больше получается результат, а при больших значениях функция softmax, которая делит внимание между словами, отдаёт почти всё одному слову. Поэтому во внимании результат делят на корень из d, где d — количество чисел в векторе."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Внимание, написанное с нуля, и такая же проверка для пяти длин вектора"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Как вычисляют внимание для очень длинных текстов"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020). [Query-key normalization for transformers](https://arxiv.org/abs/2010.04245). Findings of EMNLP."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). Documentation."
near: [softmax, query-key-value, self-attention, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-scaled-dot-product.png
og_image_alt: "Scaled dot-product attention, зачем делить на √d"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/scaled-dot-product.liquid %}

## Почему оценки растут

Внимание сравнивает [запрос одного слова с ключами других](/glossary/query-key-value/). Для этого берут скалярное произведение, то есть попарно перемножают числа двух векторов и складывают результаты. Эту сумму называют оценкой. Чем она больше, тем сильнее одно слово смотрит на другое.

Чем больше в векторах чисел, тем больше слагаемых и тем дальше от нуля может уйти сумма. Представьте пьяного, который у каждого фонаря наугад делает шаг влево или вправо. Через 64 шага он окажется примерно в восьми шагах от начала, через 1024 — примерно в тридцати двух. Расстояние растёт как корень из числа шагов. Сумма случайных слагаемых ведёт себя так же, отсюда и корень в формуле.

Проверим это на случайных запросах и ключах, в которых нет никакого смысла.

```python
import torch

torch.manual_seed(0)
for d in (4, 64, 1024):
    query, keys = torch.randn(2000, 1, d), torch.randn(2000, 16, d)
    scores = (query @ keys.transpose(1, 2)).squeeze(1)      # 2,000 queries, 16 keys each
    top = lambda s: s.softmax(-1).max(-1).values.mean().item()
    print(f"d={d}: spread {scores.std():.1f}, top weight {top(scores):.2f}, "
          f"after division {top(scores / d ** 0.5):.2f}")
```

<pre class="gl-out" markdown="0"><code>d=4: spread 2.0, top weight 0.43, after division 0.24
d=64: spread 8.0, top weight 0.84, after division 0.25
d=1024: spread 32.0, top weight 0.96, after division 0.25</code></pre>

Для каждой длины `d` программа печатает разброс оценок (spread), то есть насколько далеко от нуля они обычно уходят, долю лучшего из шестнадцати ключей (top weight) и его же долю после деления на √d (after division). Разброс вышел 2, 8 и 32, то есть ровно √d. Ключи случайные, и мы ждали бы, что внимание разделится между ними более или менее поровну. Но при 1024 числах softmax отдаёт одному из них 96 %.

После деления самый подходящий ключ получает около четверти. Поровну каждому досталось бы 6 %, но программа всякий раз берёт лучший ключ из шестнадцати, и его доля выше средней. Важно, что теперь она не растёт вместе с количеством чисел.

## Чем это мешает обучению

[Softmax](/glossary/softmax/) превращает оценки в доли. Он возводит число *e* в степень, равную оценке, и делит результат на сумму всех таких степеней. Если одна оценка больше другой на десять, её доля больше в 22 тысячи раз. Поэтому одна доля оказывается почти равна единице, а остальные почти нулю.

Модель учится, понемногу меняя свои числа в ту сторону, где ошибка меньше. Когда одна доля почти равна единице, небольшие изменения оценок почти не влияют на результат, и модель не может понять, какая сторона лучше.

Возьмём случайные оценки с таким же разбросом, как у векторов из 1024 чисел, и посмотрим, как доля одного слова откликается на их изменения.

```python
import torch

torch.manual_seed(0)
for name, scale in (("raw", 1), ("divided", 1024 ** 0.5)):
    scores = torch.randn(1000, 16) * 1024 ** 0.5 / scale
    scores.requires_grad_()
    scores.softmax(-1)[:, 0].sum().backward()
    print(name, f"{scores.grad.abs().mean():.5f}")
```

<pre class="gl-out" markdown="0"><code>raw 0.00030
divided 0.00698</code></pre>

Эти два числа — средняя величина градиента, то есть того, как сильно результат откликается на небольшие изменения оценок. Первое (raw) получено без деления, второе (divided) с делением. С делением оно в 23 раза больше, и модели есть на чём учиться.

## Формула

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

$$Q$$, $$K$$ и $$V$$ — это запросы, ключи и значения всех слов, собранные в таблицы, а $$d_k$$ — сколько чисел в одном запросе. Произведение $$QK^\top$$ — это таблица оценок для всех пар слов. Значок ⊤ означает, что строки таблицы сделали столбцами.

В первом трансформере каждая [голова](/glossary/multi-head-attention/) работала с запросами из 64 чисел, поэтому оценки делили на 8.

## В PyTorch

Функция `F.scaled_dot_product_attention(q, k, v)` выполняет весь расчёт вместе с делением. Она же выбирает быстрый способ вычисления, например [FlashAttention](/glossary/flash-attention/). Если вы уже поделили запросы сами, передайте `scale=1`, иначе PyTorch поделит их ещё раз.

## Когда корня не хватает

Расчёт с корнем предполагает, что числа в векторах разбросаны вокруг нуля примерно на единицу. Во время обучения они могут вырасти, и тогда оценки снова становятся слишком большими.

Так вышло в Google с моделями для картинок, у которых было около 8 миллиардов параметров. Через несколько тысяч шагов обучения их ошибка внезапно резко выросла. Помогло выравнивать запросы и ключи ещё до умножения, чтобы числа в них всегда были примерно одной величины. После этого удалось обучить и модель на 22 миллиарда параметров. Этот приём называется QK-norm, им пользуются и языковые модели Qwen3 и Gemma 3.
