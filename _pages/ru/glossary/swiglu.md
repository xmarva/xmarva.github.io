---
layout: term
permalink: /ru/glossary/swiglu/
term: swiglu
title: "SwiGLU"
aka: "Swish-gated linear unit, GLU"
seo_title: "SwiGLU, полносвязная сеть в Llama и Qwen"
seo_description: "Чем SwiGLU отличается от обычной полносвязной сети, что делает её вентиль, почему в Llama 2 внутри неё списки из 11 008 чисел, и код на PyTorch."
answer: "SwiGLU — это способ построить полносвязную сеть, ту часть языковой модели, которая обрабатывает каждый токен (слово или кусочек слова) отдельно. Список чисел, который описывает токен, умножают сразу на две таблицы выученных чисел, весов. Результат первой пропускают через плавную кривую и называют вентилем. Его умножают на результат второй. Где вентиль около нуля, дальше почти ничего не проходит. Так устроены модели Llama, Qwen, Mistral и DeepSeek."
draw:
  label: "Четыре числа внутри SwiGLU. Вентиль 2, 0, 1, 0, содержимое 3, 5, минус 4, 6, их произведение 6, 0, минус 4, 0."
  cells:
    - { name: "вентиль", cells: ["+2", "-0", "+1", "-0"] }
    - { name: "содержимое", cells: ["-3", "-5", "-−4", "-6"] }
    - { name: "произведение", cells: ["+6", "-0", "+−4", "-0"] }
  note: "Четыре числа внутри SwiGLU, для примера круглые. Вентиль умножают на содержимое, число на число. Где вентиль равен нулю, дальше не проходит ничего, а где он больше единицы, число усиливается."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Что SwiGLU дала модели-переводчику из курса"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Qwen3 на PyTorch, где SwiGLU стоит в каждом слое"
sources:
  - "Shazeer, N. (2020). [GLU variants improve transformer](https://arxiv.org/abs/2002.05202). arXiv."
  - "Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2017). [Language modeling with gated convolutional networks](https://arxiv.org/abs/1612.08083). ICML."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [feed-forward, gelu, activation-functions, rmsnorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-swiglu.png
og_image_alt: "SwiGLU, полносвязная сеть в Llama и Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

В [полносвязной сети](/glossary/feed-forward/) первого трансформера, 2017 года, две таблицы весов. Первая делает из вектора токена, то есть из списка чисел, список подлиннее. Потом отрицательные числа заменяют нулями, и вторая таблица возвращает прежнюю длину. В SwiGLU таблиц три.

$$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\mathrm{gate}}) \odot x W_{\mathrm{up}}\big)\, W_{\mathrm{down}}$$

Здесь $$x$$ — вектор токена. Таблицы $$W_{\mathrm{gate}}$$ и $$W_{\mathrm{up}}$$ делают из него два длинных списка. Знак $$\odot$$ значит, что списки перемножают число за числом. Таблица $$W_{\mathrm{down}}$$ снова делает результат коротким.

SiLU — плавная кривая. Большие положительные числа проходят через неё почти без изменений, большие отрицательные становятся почти нулём. Другое её название — Swish, а GLU расшифровывается как *gated linear unit*, «линейный блок с вентилем». Так и получилось название SwiGLU.

## Почему в Llama 2 списки из 11 008 чисел

В обычной полносвязной сети внутренний список вчетверо длиннее вектора токена. Для вектора из 4096 чисел, как в Llama 2 7B, это 16 384 числа. В самой Llama 2 их 11 008. Посчитаем, сколько весов нужно в каждом случае.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def count(net):
    return sum(p.numel() for p in net.parameters())

ordinary = nn.Sequential(nn.Linear(4096, 16384, bias=False), nn.ReLU(),
                         nn.Linear(16384, 4096, bias=False))
print(f"two matrices, 16,384 inside {count(ordinary):,}")
print(f"SwiGLU, 16,384 inside       {count(SwiGLU(4096, 16384)):,}")
print(f"SwiGLU, 11,008 inside       {count(SwiGLU(4096, 11008)):,}")
```

<pre class="gl-out" markdown="0"><code>two matrices, 16,384 inside 134,217,728
SwiGLU, 16,384 inside       201,326,592
SwiGLU, 11,008 inside       135,266,304</code></pre>

В первой строке обычная сеть из двух таблиц (*two matrices*), в двух других SwiGLU.

Третья таблица той же ширины увеличила бы сеть в полтора раза. Поэтому длинные списки сокращают примерно до двух третей. Две трети от 16 384 — это 10 923, и в Llama 2 это число округлили вверх до 11 008, ближайшего, которое делится на 256. С такими числами процессоры работают быстрее. Весов тогда получается почти столько же, сколько в обычной сети.

## Что даёт умножение

Сеть с [ReLU](/glossary/relu/) умножает входные числа только на свои веса, складывает и заменяет отрицательные нулями. SwiGLU умеет ещё и умножать одно входное число на другое. Проверим это на маленькой задаче, где сеть должна научиться перемножать два числа от −1 до 1.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner, out):
        super().__init__()
        self.gate, self.up = nn.Linear(width, inner), nn.Linear(width, inner)
        self.down = nn.Linear(inner, out)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def train(net):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(3000):
        x = torch.rand(256, 2) * 2 - 1  # pairs of numbers from -1 to 1
        loss = ((net(x)[:, 0] - x[:, 0] * x[:, 1]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.rand(10_000, 2) * 2 - 1
    miss = (net(x)[:, 0] - x[:, 0] * x[:, 1]).abs().mean().item()
    weights = sum(p.numel() for p in net.parameters())
    return f"{weights} weights, off by {miss:.4f}"

for seed in (0, 1, 2):
    torch.manual_seed(seed)
    relu = nn.Sequential(nn.Linear(2, 12), nn.ReLU(), nn.Linear(12, 1))
    print("ReLU  ", train(relu))
    print("SwiGLU", train(SwiGLU(2, 7, 1)))
```

<pre class="gl-out" markdown="0"><code>ReLU   49 weights, off by 0.0249
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0234
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0220
SwiGLU 50 weights, off by 0.0019</code></pre>

В обеих сетях около 50 весов (*weights*), и каждую обучали три раза. Последнее число показывает, насколько ответ в среднем отличается от правильного. Во всех трёх случаях ошибка у SwiGLU больше чем в десять раз меньше, чем у сети с ReLU.

Мы выбрали задачу, которая подходит SwiGLU. По ней видно, что такой сети даётся легко. Становятся ли языковые модели лучше по той же причине, пока неизвестно.

## Помогает ли она языковым моделям?

В статье Ноама Шазира 2020 года в языковой модели сравниваются несколько вариантов полносвязной сети. Варианты с вентилем оказались лучше остальных. Почему так, в статье не объясняется. Автор в шутку приписывает успех «божественной благосклонности».

Через год Шаран Наранг с коллегами проверили десятки изменений трансформера в равных условиях. Большинство не дало ничего. SwiGLU оказалась среди немногих, которые помогли. На SuperGLUE, наборе заданий на понимание текста, оценка выросла с 71,66 до 76,00.

## Где она встречается

| Модель | Чисел в векторе | Внутри SwiGLU |
|---|---|---|
| Llama 2 7B | 4096 | 11 008 |
| Llama 3.1 8B | 4096 | 14 336 |
| Mistral 7B | 4096 | 14 336 |
| Qwen3 0.6B | 1024 | 3072 |
| DeepSeek-V3, первые три слоя | 7168 | 18 432 |

Две трети — не строгое правило. Llama 3.1 и Mistral берут список длиннее, 14 336 чисел, и весов в их сетях больше. В DeepSeek-V3 после третьего слоя стоит [смесь экспертов](/blog/2026/mixture-of-experts/), много небольших сетей SwiGLU, из которых для каждого токена выбирают несколько.

Такая же сеть, в которой вместо SiLU стоит [GELU](/glossary/gelu/), называется GEGLU. Её использует ModernBERT, новая версия модели BERT.
