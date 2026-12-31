---
layout: term
permalink: /ru/glossary/flash-attention/
term: flash-attention
title: "FlashAttention"
aka: "flash_attention_2, внимание, которое бережёт память"
seo_title: "FlashAttention, как он работает и как его включить"
seo_description: "Как FlashAttention вычисляет внимание по частям и не хранит всю таблицу, почему так быстрее и как его включить в PyTorch и transformers."
answer: "FlashAttention — это способ вычислять обычное внимание быстрее и с меньшим расходом памяти. Внимание ставит оценку каждой паре слов, и у длинного текста таблица этих оценок может не поместиться в память. FlashAttention считает её небольшими частями, каждую сразу пускает в дело и нигде не хранит таблицу целиком. Ответ получается таким же, как при обычном вычислении."
draw:
  label: "Таблица оценок внимания, разделённая на части. Десять частей на диагонали и под ней вычисляют по очереди, шесть над ней пропускают."
  cells:
    - { cells: ["+1", "-", "-", "-"] }
    - { cells: ["+2", "+3", "-", "-"] }
    - { cells: ["+4", "+5", "+6", "-"] }
    - { cells: ["+7", "+8", "+9", "+10"] }
  note: "Таблица оценок внимания, разделённая на части. Числа показывают, в каком порядке вычисляют части. В памяти всегда лежит только одна из них. Пустые части относятся к словам, которые стоят в тексте позже. Когда модель пишет, этих слов ещё нет, поэтому такие части пропускают."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Вычисление внимания по частям на PyTorch с проверкой"
  - url: /blog/2025/inference-optimization/
    why: "На что уходят время и память, когда отвечает языковая модель"
sources:
  - "Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). [FlashAttention: fast and memory-efficient exact attention with IO-awareness](https://arxiv.org/abs/2205.14135). NeurIPS."
  - "Dao, T. (2023). [FlashAttention-2: faster attention with better parallelism and work partitioning](https://arxiv.org/abs/2307.08691). arXiv."
  - "Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). [FlashAttention-3: fast and accurate attention with asynchrony and low-precision](https://arxiv.org/abs/2407.08608). NeurIPS."
  - "Zadouri, T., Hoehnerbach, M., Shah, J., Liu, T., Thakkar, V., & Dao, T. (2026). [FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling](https://arxiv.org/abs/2603.05451). arXiv."
  - "Rabe, M. N., & Staats, C. (2021). [Self-attention does not need O(n²) memory](https://arxiv.org/abs/2112.05682). arXiv."
near: [scaled-dot-product, linear-attention, kv-cache, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-flash-attention.png
og_image_alt: "FlashAttention, как он работает и как его включить"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Сколько места занимает таблица внимания

Текст стал вдвое длиннее, а таблица внимания выросла вчетверо. Так выходит потому, что внимание сравнивает каждый токен (слово или кусочек слова) с каждым. У любого токена есть [запрос, ключ и значение](/glossary/query-key-value/), и на пересечении запроса одного с ключом другого в таблице стоит оценка.

В одном слое модели к тому же работает несколько [голов](/glossary/multi-head-attention/) внимания, и у каждой своя таблица. Посчитаем их общий размер для слоя с 32 головами.

```python
for tokens in (2_048, 8_192, 32_768, 131_072):
    scores = tokens ** 2 * 2 * 32 / 1e9        # two bytes a number, 32 heads, one layer
    result = tokens * 4096 * 2 / 1e9           # what the layer hands on
    print(f"{tokens:,} tokens: {scores:,.1f} GB of scores, {result:.2f} GB of result")
```

<pre class="gl-out" markdown="0"><code>2,048 tokens: 0.3 GB of scores, 0.02 GB of result
8,192 tokens: 4.3 GB of scores, 0.07 GB of result
32,768 tokens: 68.7 GB of scores, 0.27 GB of result
131,072 tokens: 1,099.5 GB of scores, 1.07 GB of result</code></pre>

В каждой строке стоят длина текста, размер всех оценок (*scores*) и размер результата, который слой передаёт дальше (*result*). При 131 072 токенах оценки заняли бы больше тысячи гигабайт, а результат занимает около одного. При этом каждая оценка нужна лишь на мгновение. Её превращают в долю, умножают на неё значение токена и больше к ней не возвращаются.

## Почему по частям быстрее

У видеокарты два вида памяти, вроде кладовки и рабочего стола. Большая вмещает десятки гигабайт, но работает медленно, и карте часто приходится её ждать. Маленькая находится прямо на чипе, под рукой. Она примерно в десять раз быстрее, но места в ней совсем мало.

FlashAttention делит таблицу на такие части, которые помещаются на стол. Он загружает в быструю память немного запросов и ключей, вычисляет одну часть таблицы, прибавляет полученное к результату и переходит к следующей. Вычислений столько же, сколько раньше, но в кладовку нужно ходить гораздо реже.

## Как считать softmax по частям

Осталась одна трудность. Оценки превращает в доли [softmax](/glossary/softmax/), а ему подавай сразу всю строку таблицы. Он возводит число *e* в степень, равную оценке, и делит результат на сумму таких степеней по всей строке. Чтобы степени не получились слишком большими, из всех оценок сначала вычитают самую большую. Выходит, заранее нужны и самая большая оценка, и сумма, а есть только кусок строки.

Поэтому FlashAttention помнит самую большую оценку и сумму для того, что уже прошёл. Если в следующей части встречается оценка больше прежних, он поправляет накопленное и продолжает.

```python
import math

def one_pass(scores, values):
    top, total, answer = -math.inf, 0.0, 0.0
    for score, value in zip(scores, values):
        new = max(top, score)
        shrink, weight = math.exp(top - new), math.exp(score - new)   # a new maximum rescales the past
        total = total * shrink + weight
        answer = answer * shrink + weight * value
        top = new
    return round(answer / total, 4)

def three_passes(scores, values):
    top = max(scores)
    total = sum(math.exp(score - top) for score in scores)
    return round(sum(math.exp(score - top) * value for score, value in zip(scores, values)) / total, 4)

scores = [3.0, 1.0, 4.0, 1.0, 5.0]
values = [10.0, 20.0, 30.0, 40.0, 50.0]
print(one_pass(scores, values))
print(three_passes(scores, values))
```

<pre class="gl-out" markdown="0"><code>41.2305
41.2305</code></pre>

Обе функции получают оценки пяти токенов и их значения и складывают значения в нужных долях. Функция `one_pass` проходит по токенам один раз и по дороге поправляет накопленное. Функция `three_passes` ищет сначала самую большую оценку, потом сумму, потом ответ, то есть проходит по ним трижды. Ответы получились одинаковыми.

## Сколько времени это экономит

Разница видна даже на обычном ноутбуке без видеокарты. В этом примере 8000 токенов и четыре головы.

```python
import time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
q, k, v = (torch.randn(1, 4, 8000, 64) for _ in range(3))        # four heads, 8,000 tokens

start = time.time()
scores = q @ k.transpose(-1, -2) / 64 ** 0.5
scores.masked_fill_(torch.ones(8000, 8000, dtype=torch.bool).triu(1), float("-inf"))
by_hand = scores.softmax(-1) @ v                                 # the whole matrix in memory
middle = time.time()
by_tiles = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"{middle - start:.1f} s by the formula, {time.time() - middle:.1f} s by tiles")
print("same answer:", torch.allclose(by_hand, by_tiles, atol=1e-5))
```

<pre class="gl-out" markdown="0"><code>1.4 s by the formula, 0.1 s by tiles
same answer: True</code></pre>

Первое число — сколько секунд заняло вычисление по формуле (*by the formula*), когда вся таблица лежит в памяти. Второе — время готовой функции PyTorch, которая считает по частям (*by tiles*). Ответы совпали (*same answer*), а времени во втором случае ушло примерно в десять раз меньше.

## Как включить FlashAttention

Скорее всего, он у вас уже работает. В PyTorch его выбирает функция `F.scaled_dot_product_attention`, если это позволяют видеокарта и формат чисел, а библиотека `transformers` вызывает эту функцию по умолчанию. Самые новые версии выходят отдельной библиотекой `flash-attn`. Чтобы ею пользоваться, установите её и загрузите модель с настройкой `attn_implementation="flash_attention_2"`.

Есть одно неудобство. Раз таблица нигде не хранится, посмотреть на неё нельзя. Если вы хотите увидеть, на какие слова смотрит модель, загрузите её с `attn_implementation="eager"`, а при вызове передайте `output_attentions=True`. Она будет работать медленнее, зато вернёт доли внимания.

## Версии FlashAttention

| Версия | Год | Что нового |
|---|---|---|
| 1 | 2022 | вычисление по частям, на GPT-2 до 7,6 раза быстрее, чем внимание в PyTorch того времени |
| 2 | 2023 | работа лучше распределена между частями чипа, примерно вдвое быстрее первой |
| 3 | 2024 | сделана для видеокарт NVIDIA H100, в полтора-два раза быстрее второй |
| 4 | 2026 | сделана для видеокарт NVIDIA поколения Blackwell |

Самих вычислений ни одна версия не убавила. Для вдвое более длинного текста их по-прежнему нужно вчетверо больше. Если дело в этом, могут помочь [линейное внимание](/glossary/linear-attention/) или [скользящее окно](/glossary/sliding-window-attention/).
