---
layout: term
permalink: /ru/glossary/chain-of-thought/
term: chain-of-thought
title: "Цепочка рассуждений"
aka: "Chain of thought, CoT, рассуждение по шагам"
seo_title: "Цепочка рассуждений, зачем модели решать по шагам"
seo_description: "Цепочка рассуждений — это решение, которое языковая модель пишет по шагам до ответа. Почему от этого растёт точность, проверка на небольшой сети с кодом."
answer: "Цепочка рассуждений — это решение по шагам, которое языковая модель записывает, прежде чем дать ответ. Каждый промежуточный результат остаётся в тексте, и дальше модель опирается на него, как человек на записи в тетради. В задачах из нескольких шагов верных ответов становится намного больше. Часто хватает прямо в запросе попросить модель решать по шагам."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/chain-of-thought.liquid %}

## Почему записи помогают

В коробке 12 карандашей. В магазине было 7 коробок, и 30 карандашей продали. Сколько осталось? Цепочка рассуждений выглядит так: «7 коробок — это 7 · 12 = 84 карандаша. После продажи осталось 84 − 30 = 54. Ответ 54».

Человек над трудной задачей просто посидит подольше. Языковая модель так не умеет. Она пишет текст кусочек за кусочком и на каждый тратит одинаковое количество вычислений, что в лёгкой задаче, что в трудной. Если потребовать ответ сразу, всё решение должно уместиться в одну такую порцию.

Поэтому подумать подольше для неё значит написать побольше. На каждый промежуточный результат она получает новую порцию вычислений, а сам результат остаётся в тексте. На следующем шаге модель его читает и продолжает с этого места.

## Одна и та же сеть с записями и без них

Проверим это на нейросети, то есть программе, которая учится на примерах. Наша совсем маленькая, но это [трансформер](/glossary/transformer/), как и языковые модели. Ей дают восемь цифр, а она должна назвать последнюю цифру их суммы.

Обучим её дважды, оба раза одинаково долго. В первый раз она учится писать только ответ. Во второй прибавляет цифры по одной и после каждой записывает последнюю цифру суммы, так что ответом будет то, что записано в конце.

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

Когда ответ нужен сразу (*answer at once*), сеть права в 12 % случаев. Возможных цифр всего десять, так что она почти гадает. С шагами (*with steps*) она решила все 1000 проверочных задач.

Как ей это удаётся, видно в последней строке. Задача (*a problem*) начинается с цифр 2, 4, 4, а модель написала (*the model wrote*) 2, 6, 0, потому что 2 + 4 = 6, а 6 + 4 = 10, и записывается только последняя цифра. Прибавить одну цифру просто, и этому сеть научилась. Сложить все восемь за один раз для неё намного труднее.

## Что вышло у больших моделей

Большую модель даже переучивать не пришлось. В 2022 году Джейсон Вэй с коллегами из Google вставили в промпт, то есть в текст запроса, восемь решённых задач с рассуждениями. PaLM, модель с 540 миллиардами весов (чисел, которые она выучила при обучении), начала рассуждать так же. На наборе школьных задач она дала 56,9 % верных ответов вместо 17,9 %.

В том же году Такэси Кодзима с коллегами обошлись и без примеров. Они добавляли к вопросу слова *Let’s think step by step*, «давай подумаем шаг за шагом». На другом наборе школьных задач доля верных ответов у одной из моделей GPT-3 выросла с 17,7 до 78,7 %.

С маленькими моделями этого не получалось. В опытах Вэя большинство моделей, в которых меньше 10 миллиардов весов, с цепочкой рассуждений решали хуже, потому что рассуждали гладко, но бессмысленно.

Сейчас многие модели и просить не нужно, их специально обучили рассуждать. Такие модели называют [рассуждающими](/glossary/reasoning-model/).

## Можно ли верить рассуждению?

Не всегда. В 2023 году Майлс Тёрпин с коллегами давали моделям тесты, где во всех примерах верным был первый ответ, *(A)*. Модели стали чаще выбирать первый ответ, а объясняли это доводами о самом вопросе. О настоящей причине, порядке ответов в примерах, они молчали.

Так что по записанному рассуждению удобно проверять ответ, но оно не доказывает, что модель пришла к нему именно так.

## Когда цепочка рассуждений не нужна

За каждое лишнее слово платят временем и деньгами. Если в вопросе один шаг, например назвать столицу страны или перевести слово, расписывать нечего, и без рассуждения ответ будет таким же.
