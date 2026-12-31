---
layout: term
permalink: /ru/glossary/linear-attention/
term: linear-attention
title: "Линейное внимание"
aka: "Linear attention, линейные трансформеры"
seo_title: "Linear attention, как работает линейное внимание"
seo_description: "Как перестановка скобок делает внимание в сотни раз дешевле, почему у него память постоянного размера и сколько фактов в неё влезает. Формулы, код и замер."
answer: "Линейное внимание — это способ читать текст, при котором языковая модель складывает всё прочитанное в одну таблицу постоянного размера. На каждое новое слово уходит одно и то же время, поэтому время на весь текст растёт пропорционально его длине, то есть линейно. Но место в таблице ограничено, и когда сведений слишком много, модель начинает их путать."
lessons:
  - url: /blog/2026/hybrid-attention/
    why: "От линейного внимания до Qwen3-Next и Kimi Linear, с опытами"
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, ещё один слой с памятью постоянного размера"
sources:
  - "Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). ICML."
  - "Schlag, I., Irie, K., & Schmidhuber, J. (2021). [Linear transformers are secretly fast weight programmers](https://arxiv.org/abs/2102.11174). ICML."
  - "Yang, S., Kautz, J., & Hatamizadeh, A. (2025). [Gated delta networks: improving Mamba2 with delta rule](https://arxiv.org/abs/2412.06464). ICLR."
  - "Choromanski, K., Likhosherstov, V., Dohan, D., et al. (2021). [Rethinking attention with Performers](https://arxiv.org/abs/2009.14794). ICLR."
near: [hybrid-attention, mamba, softmax, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-linear-attention.png
og_image_alt: "Linear attention, как работает линейное внимание"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/linear-attention.liquid %}

## Что даёт перестановка скобок

Ещё в школе объясняют, что в произведении скобки можно ставить как угодно, ответ не изменится. С таблицами чисел это тоже верно. А вот работы может оказаться в сотни раз больше или меньше.

$$(QK^\top)\,V = Q\,(K^\top V)$$

В таблицах $$Q$$, $$K$$ и $$V$$ записаны [запрос, ключ и значение](/glossary/query-key-value/) каждого слова, то есть что оно ищет, по чему его находят и что оно передаёт. Значок ⊤ означает, что строки таблицы сделали столбцами. Слева каждое слово сначала сравнивают с каждым, и для 16 000 слов получается таблица из 256 миллионов клеток. Справа начинают с маленькой таблицы, размер которой зависит только от того, сколько чисел в ключе и в значении. Если их по 64, выходит 4096 клеток при любой длине текста.

```python
import time
import torch

torch.manual_seed(0)
n, d = 16_000, 64
q, k, v = (torch.rand(n, d, dtype=torch.float64) for _ in range(3))    # features, all positive

start = time.time()
slow = (q @ k.T) @ v                           # a table of 16,000 × 16,000 first
middle = time.time()
fast = q @ (k.T @ v)                           # a table of 64 × 64 first
print(f"{middle - start:.2f} s and {time.time() - middle:.4f} s")
print("same answer:", torch.allclose(slow, fast))
```

<pre class="gl-out" markdown="0"><code>1.42 s and 0.0058 s
same answer: True</code></pre>

Первое число — время в секундах, когда скобки стоят, как в левой части формулы. Второе — когда они стоят, как в правой. Ответ одинаковый (*same answer*), а времени ушло примерно в 250 раз меньше.

В обычном [внимании](/glossary/self-attention/), с помощью которого каждое слово собирает сведения о других, этот фокус не проходит. Между $$QK^\top$$ и $$V$$ там стоит [softmax](/glossary/softmax/), который превращает оценки в доли, и скобки через него не перенести. В 2020 году Ангелос Катаропулос с коллегами заменили его простой функцией $$\phi$$, которая делает все числа положительными. Её применяют к запросам и к ключам по отдельности, поэтому скобки снова можно переставить.

## Память постоянного размера

Маленькую таблицу можно накапливать слово за словом. Назовём её $$S$$. Для каждого нового слова к ней прибавляют произведение его ключа и значения.

$$S_t = S_{t-1} + \phi(k_t)\,v_t^\top$$

Здесь $$k_t$$ и $$v_t$$ — ключ и значение слова номер $$t$$, а $$S_t$$ — таблица после этого слова. Чтобы найти что-то в этой памяти, запрос умножают на $$S$$. Хранить прошлые слова по отдельности не нужно, и целая книга занимает столько же места, сколько одна фраза.

Подвох в том, что места в таблице больше не становится. Это блокнот с единственной страницей, где новые записи делают поверх старых. Проверим, сколько пар из ключа и значения ещё можно различить.

```python
import torch
from torch.nn.functional import normalize

torch.manual_seed(0)
def recall(pairs, d=64, tries=20):
    right = 0
    for _ in range(tries):
        keys, values = (normalize(torch.randn(pairs, d), dim=1) for _ in range(2))
        memory = keys.T @ values                             # every pair in one 64 × 64 matrix
        answers = (keys @ memory) @ values.T                 # ask for each key again
        right += (answers.argmax(1) == torch.arange(pairs)).float().mean().item()
    return right / tries

for pairs in (16, 64, 256, 1024):
    print(pairs, f"{recall(pairs):.0%}")
```

<pre class="gl-out" markdown="0"><code>16 100%
64 100%
256 75%
1024 9%</code></pre>

В каждой строке стоят число пар и доля значений, которые вернулись верными. До 64 пар ошибок нет. При 256 неверен каждый четвёртый ответ, а при 1024 верны только 9 %. Обычное внимание нашло бы все, потому что хранит каждую пару отдельно. За это оно платит памятью, которая растёт вместе с текстом.

## Как освобождают место в таблице

Один способ — заменять старые записи. Перед тем как записать новое значение, слой смотрит, что уже хранится под этим ключом, и прибавляет только разницу, поэтому новое встаёт на место старого. Так работает DeltaNet, одна из разновидностей линейного внимания.

Другой способ — на каждом шаге немного ослаблять старые записи, чтобы новым досталось больше места. Gated DeltaNet делает и то и другое, он используется в языковой модели Qwen3-Next.

А можно не надеяться на одну таблицу и оставить в модели несколько слоёв обычного внимания, которые помнят всё точно. Это называется [гибридным вниманием](/glossary/hybrid-attention/).

## Чем оно отличается от похожих методов

[FlashAttention](/glossary/flash-attention/) тоже экономит память, но вычисляет обычное внимание и сравнивает каждое слово с каждым. [Скользящее окно](/glossary/sliding-window-attention/) точно помнит последние слова и совсем не видит более ранних. Линейное внимание хранит сведения обо всём тексте, но приблизительно. [Mamba](/glossary/mamba/) на него похожа, у неё тоже память постоянного размера, но устроена эта память по-другому.
