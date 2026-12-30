---
layout: term
permalink: /ru/glossary/rlvr/
term: rlvr
title: "RLVR"
aka: "Reinforcement learning with verifiable rewards, обучение на проверяемых наградах"
seo_title: "RLVR, обучение модели на ответах, которые проверит код"
seo_description: "В RLVR языковая модель решает задачи, а программа проверяет ответы и даёт награду. Как это работает, небольшой запуск на Python и где способ подводит."
answer: "RLVR — это способ обучения языковой модели, при котором награду даёт программа. Модель решает задачу, например по математике или программированию, а программа проверяет, верен ли ответ. Верные попытки становятся более вероятными, неверные менее вероятными. Людям ничего оценивать не нужно, поэтому попыток могут быть миллионы. Так обучены многие модели, которые рассуждают перед ответом."
draw:
  label: "Как часто модель выбирала верный способ сложить дроби после 0, 160, 400 и 1600 попыток. 25, 67, 92 и 99 %."
  rows:
    - { name: "0 попыток", width: 25, text: "25 %", rest: true }
    - { name: "160 попыток", width: 67, text: "67 %" }
    - { name: "400 попыток", width: 92, text: "92 %" }
    - { name: "1600 попыток", width: 99, text: "99 %" }
  note: "Как часто крошечная модель выбирала верный способ сложить дроби из четырёх возможных. Никто не говорил ей, какой способ верный. После каждой попытки она узнавала только, правильный ли вышел ответ."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Чему учат чат-модель до того, как появляются награды"
sources:
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "DeepSeek-AI. (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [grpo, reasoning-model, reward-hacking, reward-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-rlvr.png
og_image_alt: "RLVR, обучение модели на ответах, которые проверит код"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как выглядит проверка

Слово *verifiable* в названии значит «проверяемый», то есть ответ можно проверить по правилу. Вот несколько примеров.

| Задание | Как его проверяет программа |
|---|---|
| Задача по математике | сравнивает число с известным ответом |
| Написать функцию на Python | запускает её на тестах |
| Написать запрос к базе данных | сравнивает полученную таблицу с правильной |
| Ответить не длиннее 50 слов | считает слова |

Для стихотворения или письма с соболезнованиями такого правила нет. Там ответы сравнивают люди или [модель награды](/glossary/reward-model/), которая подражает выбору людей.

## Дроби, о которых известно только, верен ли ответ

Посмотрим, как верный способ можно выучить по одной только проверке. Наша модель совсем маленькая, это четыре числа, которые говорят, насколько охотно она выбирает каждый из четырёх способов сложить дроби. Три способа неверные. Например, некоторые школьники складывают числители с числителями, а знаменатели со знаменателями, и 1/2 + 1/3 превращается в 2/5.

Программа даёт случайную задачу, а модель восемь раз выбирает способ и решает её. Попытка с верным ответом получает награду 1, остальные 0. Потом способы, которые получили больше среднего, становятся более вероятными.

```python
import random
from fractions import Fraction
import torch

ways = {  # four ways to add a/b and c/d, and only one of them is right
    "add tops, add bottoms": lambda a, b, c, d: Fraction(a + c, b + d),
    "add tops, multiply bottoms": lambda a, b, c, d: Fraction(a + c, b * d),
    "bring to one bottom": lambda a, b, c, d: Fraction(a * d + c * b, b * d),
    "multiply both": lambda a, b, c, d: Fraction(a * c, b * d),
}
names = list(ways)

def check(answer, a, b, c, d):  # the reward comes from a check, no person is needed
    return 1.0 if answer == Fraction(a, b) + Fraction(c, d) else 0.0

random.seed(0)
torch.manual_seed(0)
scores = torch.zeros(4, requires_grad=True)
optimizer = torch.optim.Adam([scores], lr=0.05)
seen = []
for step in range(201):
    chances = scores.softmax(0)
    if step in (0, 20, 50, 200):
        seen.append(chances.tolist())
    problem = [random.randint(1, 9) for _ in range(4)]
    tries = torch.multinomial(chances, 8, replacement=True)  # eight attempts at one problem
    reward = torch.tensor([check(ways[names[i]](*problem), *problem) for i in tries])
    loss = -(chances[tries].log() * (reward - reward.mean())).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

print(f"{'attempts made':27}   0  160  400 1600")
for name, row in zip(names, zip(*seen)):
    print(f"{name:26}", " ".join(f"{share:4.0%}" for share in row))
```

<pre class="gl-out" markdown="0"><code>attempts made                 0  160  400 1600
add tops, add bottoms       25%  11%   3%   0%
add tops, multiply bottoms  25%  11%   3%   0%
bring to one bottom         25%  67%  92%  99%
multiply both               25%  11%   2%   0%</code></pre>

В верхней строке число сделанных попыток (*attempts made*), ниже доля каждого способа. *Tops* — это числители, *bottoms* — знаменатели, *bring to one bottom* — «привести к общему знаменателю», это и есть верный способ.

Сначала модель выбирает каждый способ в 25 % случаев. После 1600 попыток она в 99 % случаев приводит дроби к общему знаменателю. Правило сложения ей ни разу не объясняли, только сообщали, верный ли вышел результат.

## В языковых моделях

У языковой модели нет списка из четырёх способов. Она пишет решение [по шагам](/glossary/chain-of-thought/), и каждое решение немного другое. Те, что закончились верным ответом, становятся более вероятными, а с ними и полезные привычки, например проверить результат или попробовать другой путь.

Название RLVR способу дали в 2024 году авторы открытой модели Tulu 3 из Института искусственного интеллекта Аллена. Они награждали модель за верные ответы по математике и за выполнение указаний, которые может проверить программа.

В 2025 году компания DeepSeek показала, как много это может дать. Её модель R1-Zero в начале такого обучения решала 15,6 % задач AIME, математической олимпиады для школьников, а в конце 77,9 %. Саму модель меняли методом [GRPO](/glossary/grpo/), который сравнивает несколько попыток решить одну задачу.

## Где проверка подводит

Программа смотрит только на результат. В нашем примере, если оба знаменателя равны 1, неверный способ *add tops, multiply bottoms* («сложить числители, перемножить знаменатели») тоже даёт верный ответ и получает награду. Это бывает редко, поэтому не помешало. Но и языковая модель может прийти к верному числу через неверное рассуждение, и никто этого не заметит.

Слабые тесты ещё хуже. Если функцию проверяют на трёх примерах, модель может написать функцию, которая знает только эти три. Это [взлом награды](/glossary/reward-hacking/), и поэтому хорошую проверку составить трудно.
