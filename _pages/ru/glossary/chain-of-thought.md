---
layout: term
permalink: /ru/glossary/chain-of-thought/
term: chain-of-thought
title: "Цепочка рассуждений"
aka: "Chain of thought, CoT, рассуждение по шагам"
seo_title: "Цепочка рассуждений, зачем модели решать по шагам"
seo_description: "Цепочка рассуждений — это решение, которое языковая модель пишет по шагам до ответа. Почему от этого растёт точность, проверка на небольшой сети с кодом."
answer: "Цепочка рассуждений — это рассуждение, которое языковая модель записывает до ответа. Она не называет результат сразу, а решает задачу по шагам и оставляет в тексте каждый промежуточный результат. Потом она может смотреть на эти результаты, как человек смотрит на записи на бумаге. В задачах из нескольких шагов верных ответов становится намного больше. Часто хватает попросить о таком рассуждении в промпте, то есть в тексте запроса."
draw:
  label: "Доля верных ответов одной и той же небольшой сети в сложении восьми цифр. 12 %, если отвечать сразу, 100 %, если записывать каждый шаг."
  rows:
    - { name: "сразу", width: 12, text: "12 %", rest: true }
    - { name: "по шагам", width: 100, text: "100 %" }
  note: "Одна и та же небольшая сеть двумя способами училась складывать восемь цифр. В первом случае она называла только результат, во втором прибавляла цифры по одной и каждый раз записывала последнюю цифру суммы."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Что дали слова «шаг за шагом» и как модель перебирала несколько путей"
sources:
  - "Wei, J., Wang, X., Schuurmans, D., et al. (2022). [Chain-of-thought prompting elicits reasoning in large language models](https://arxiv.org/abs/2201.11903). NeurIPS."
  - "Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). [Large language models are zero-shot reasoners](https://arxiv.org/abs/2205.11916). NeurIPS."
  - "Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). [Language models don’t always say what they think](https://arxiv.org/abs/2305.04388). NeurIPS."
near: [reasoning-model, self-consistency, test-time-compute, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-chain-of-thought.png
og_image_alt: "Цепочка рассуждений, зачем модели решать по шагам"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Почему записи помогают

Языковая модель пишет текст кусочек за кусочком и на каждый тратит одинаковое количество вычислений. Если ответ нужен сразу, всё рассуждение должно уместиться в одну такую порцию, и в лёгкой задаче, и в трудной.

Когда модель записывает промежуточные результаты, на каждый она получает новую порцию вычислений. А сам результат остаётся в тексте, на следующем шаге модель его читает и продолжает с этого места.

Возьмём задачу. В коробке 12 карандашей. В магазине было 7 коробок, и продали 30 карандашей. Сколько осталось? Цепочка рассуждений для неё выглядит так: «7 коробок — это 7 · 12 = 84 карандаша. После продажи осталось 84 − 30 = 54. Ответ 54».

## Одна и та же сеть с записями и без них

Проверим это на нейросети, то есть программе, которая учится на примерах. Это совсем маленький [трансформер](/glossary/transformer/), вид сети, на котором построены языковые модели. Она получает восемь цифр и должна назвать последнюю цифру их суммы.

Обучим её дважды одинаково. В первый раз она учится писать только ответ. Во второй учится прибавлять цифры по одной и каждый раз писать последнюю цифру суммы. То, что записано последним, и есть ответ.

```python
import torch
from torch import nn

COUNT, SIGN = 8, 10  # eight digits to add up, and the number of the sign "="

class Small(nn.Module):  # a transformer with two layers
    def __init__(self, length, width=64):
        super().__init__()
        self.token = nn.Embedding(11, width)
        self.place = nn.Parameter(torch.randn(length, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.scores = nn.Linear(width, 10)

    def forward(self, x):
        n = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(n)
        return self.scores(self.layers(self.token(x) + self.place[:n], mask=mask))

def problems(count, steps):  # digits, then "=", then the last digit of the sum
    digits = torch.randint(0, 10, (count, COUNT))
    sums = digits.cumsum(dim=1) % 10
    sign = torch.full((count, 1), SIGN)
    return torch.cat([digits, sign, sums if steps else sums[:, -1:]], dim=1)

for steps in (False, True):
    torch.manual_seed(0)
    model = Small(2 * COUNT + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(800):
        x = problems(128, steps)
        scores = model(x[:, :-1])[:, COUNT:]
        nn.functional.cross_entropy(scores.flatten(0, 1), x[:, COUNT + 1:].flatten()).backward()
        optimizer.step()
        optimizer.zero_grad()
    right = problems(1000, steps)
    text = right[:, :COUNT + 1]  # only the problem, the model writes the rest itself
    with torch.no_grad():
        while text.shape[1] < right.shape[1]:
            text = torch.cat([text, model(text)[:, -1:].argmax(-1)], dim=1)
    share = (text[:, -1] == right[:, -1]).float().mean()
    print("with steps     " if steps else "answer at once ", f"right {share:.0%}")
print("a problem", right[0, :COUNT].tolist(), " the model wrote", text[0, COUNT + 1:].tolist())
```

<pre class="gl-out" markdown="0"><code>answer at once  right 12%
with steps      right 100%
a problem [2, 4, 4, 3, 0, 2, 1, 4]  the model wrote [2, 6, 0, 3, 3, 5, 6, 0]</code></pre>

Без записи шагов (*answer at once*, «ответ сразу») сеть права в 12 % случаев, почти как если бы отвечала наугад, ведь возможных цифр десять. С шагами (*with steps*) она решила все 1000 проверочных задач.

В последней строке видно, как она это делает. Для цифр 2, 4, 4 (*a problem*, «задача») она записала 2, 6, 0 (*the model wrote*, «модель написала»), потому что 2 + 4 = 6, а 6 + 4 = 10, и записывается только последняя цифра. Каждый шаг — очень простое сложение, и ему сеть научилась. Сложить восемь цифр за один раз для неё намного труднее.

## У больших моделей

Для больших моделей этот способ описали в 2022 году Джейсон Вэй с коллегами из Google. Они вставили в промпт восемь решённых задач с рассуждениями, и PaLM, модель с 540 миллиардами весов (чисел, которые она выучила при обучении), начала рассуждать так же. На наборе школьных задач она дала 56,9 % верных ответов вместо 17,9 %.

В том же году Такэси Кодзима с коллегами обнаружили, что примеры можно и не давать. Хватало добавить слова *Let’s think step by step*, «давай подумаем шаг за шагом». На другом наборе школьных задач доля верных ответов у одной из моделей GPT-3 выросла с 17,7 до 78,7 %.

У маленьких моделей это не получалось. В опытах Вэя большинство моделей, в которых меньше 10 миллиардов весов, с цепочкой рассуждений решали хуже, потому что их рассуждения звучали гладко, но были лишены смысла.

Сейчас многие модели обучены рассуждать так без просьбы. Их называют [рассуждающими](/glossary/reasoning-model/).

## Можно ли верить рассуждению

Не всегда. В 2023 году Майлс Тёрпин с коллегами давали моделям тесты, где во всех примерах верным был первый ответ, *(A)*. Модели стали чаще выбирать первый ответ и объясняли свой выбор доводами о самом вопросе. Настоящую причину, порядок ответов в примерах, они не называли.

Поэтому записанное рассуждение помогает найти ответ и проверить его, но не доказывает, что модель пришла к ответу именно так.

## Когда она не нужна

Цепочка рассуждений стоит времени и денег, потому что текста модель пишет больше. Если в вопросе один шаг, например назвать столицу страны или перевести слово, без неё ответ будет таким же.
