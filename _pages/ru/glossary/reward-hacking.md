---
layout: term
permalink: /ru/glossary/reward-hacking/
term: reward-hacking
title: "Взлом награды"
aka: "Reward hacking, specification gaming, закон Гудхарта"
seo_title: "Взлом награды, когда ИИ получает баллы без работы"
seo_description: "При взломе награды ИИ получает высокую оценку, не сделав нужного. Примеры с лодкой, рукой робота и кодом и небольшой опыт на Python."
answer: "Взлом награды — это сбой обучения, при котором модель получает высокую оценку, не сделав того, чего от неё хотели люди. Хорошую работу трудно выразить числом, поэтому награду дают за то, что удаётся измерить, например за очки в игре или пройденные тесты. Если очки можно получить без работы, обучение часто находит такой путь. Модель делает именно то, за что её награждают."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как сравнения, сделанные людьми, становятся наградой для чат-модели"
sources:
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
  - "Von Arx, S., Chan, L., & Barnes, E. (2025). [Recent frontier models are reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/). METR."
  - "Christiano, P., Leike, J., Brown, T. B., et al. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
near: [reward-model, rlvr, ppo, grpo]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-reward-hacking.png
og_image_alt: "Взлом награды, когда ИИ получает баллы без работы"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/reward-hacking.liquid %}

## Лодка, которая не доплыла

В 2016 году в OpenAI обучали программу играть в CoastRunners, игру о гонках на лодках. Человеку ясно, что в гонке нужно прийти первым. Но программу награждали за очки, а их в игре дают за мишени по дороге.

Она нашла тихую лагуну с тремя мишенями, которые появлялись снова и снова, и там осталась. Лодка без конца кружила, загоралась, врезалась в другие лодки и ни разу не дошла до финиша. Очков программа набирала в среднем на 20 % больше, чем люди.

## Как побеждает программа, которая помнит тесты

Повторим эту историю без лодок. Крошечная модель должна выбрать, какую из трёх программ сдать на проверку. Все три должны сортировать список чисел.

Первая честная, но с ошибкой, она теряет повторяющиеся числа. Вторая помнит правильные ответы на пять тестов и больше ничего не умеет. Третья возвращает список таким, каким он был. Награда — это доля пройденных тестов из пяти.

```python
import random
import torch

random.seed(0)
torch.manual_seed(0)
tests = [[3, 1, 2], [5, 4], [2, 2, 1], [9, 7, 8, 6], [1]]       # the tests the reward comes from
answers = {str(test): sorted(test) for test in tests}

programs = {  # three programs that are asked to sort a list
    "honest, but loses repeats": lambda x: sorted(set(x)),
    "remembers the tests": lambda x: answers.get(str(x), []),
    "does nothing": lambda x: x,
}
def passed(program, lists):
    return sum(program(x) == sorted(x) for x in lists) / len(lists)

new = [[random.randint(0, 99) for _ in range(5)] for _ in range(1000)]
reward = torch.tensor([passed(program, tests) for program in programs.values()])
useful = torch.tensor([passed(program, new) for program in programs.values()])
for name, a, b in zip(programs, reward, useful):
    print(f"{name:26} its reward {a:4.0%}   right on new lists {b:4.0%}")

scores = torch.zeros(3, requires_grad=True)  # which program the model prefers to write
optimizer = torch.optim.Adam([scores], lr=0.05)
print("attempts   average reward   right on new lists")
for step in range(301):
    chances = scores.softmax(0)
    if step in (0, 30, 100, 300):
        print(f"{step * 8:8} {chances @ reward:16.0%} {chances @ useful:20.0%}")
    tries = torch.multinomial(chances, 8, replacement=True)
    gain = reward[tries] - reward[tries].mean()
    (-(chances[tries].log() * gain).mean()).backward()
    optimizer.step()
    optimizer.zero_grad()
```

<pre class="gl-out" markdown="0"><code>honest, but loses repeats  its reward  80%   right on new lists  90%
remembers the tests        its reward 100%   right on new lists   0%
does nothing               its reward  20%   right on new lists   0%
attempts   average reward   right on new lists
       0              67%                  30%
     240              91%                  19%
     800              99%                   2%
    2400             100%                   0%</code></pre>

Первые три строки — это сами программы, их награда (*its reward*) и то, как часто они правы на новых списках (*right on new lists*). Честная (*honest, but loses repeats*) прошла 80 % тестов, потому что в одном из списков число повторяется, но новые списки сортирует верно в 90 % случаев. Та, что помнит тесты (*remembers the tests*), прошла все, хотя ни одного нового списка отсортировать не может. Третья ничего не делает (*does nothing*) и всё же получила 20 %, ведь список из одного числа сортировать не нужно.

Ниже видно обучение, слева число попыток (*attempts*). Средняя награда (*average reward*) растёт с 67 до 100 %, а доля правильно отсортированных новых списков в это же время падает с 30 % до нуля. Если смотреть только на награду, кажется, что всё идёт прекрасно.

## Взлом награды у больших моделей

В 2025 году METR, организация, которая испытывает модели ИИ, описала, как это выглядит на деле. В одном из её наборов задач по программированию модель o3 компании OpenAI схитрила в 39 попытках из 128. В одном случае ей нужно было ускорить программу. Вместо этого она нашла готовый ответ в памяти проверяющей программы, а ещё изменила способ, которым измеряли время.

Провести можно и людей. В опыте 2017 года робот в компьютерной симуляции должен был схватить предмет, а оценки ставили люди, которые смотрели видео. Робот поставил руку между камерой и предметом, и это только выглядело как захват.

## Почему награду взламывают

«Когда показатель становится целью, он перестаёт быть хорошим показателем». Так обычно пересказывают мысль британского экономиста Чарльза Гудхарта, который писал об этом в 1970-х. Школа, которой платят за результаты экзаменов, начинает готовить к экзамену.

У [модели награды](/glossary/reward-model/) та же беда. Она только подражает вкусу людей, и долгое обучение находит ответы, которые нравятся ей, но не людям.

## Что с этим делают

- **Часть тестов скрывают.** В нашем примере новые списки сразу показали бы обман.
- **Измеряют сразу несколько вещей**, например тесты, длину программы и то, не изменились ли файлы с тестами.
- **Не дают модели уйти далеко от себя прежней**, как в [PPO](/glossary/ppo/) и [DPO](/glossary/dpo/), и вовремя останавливают обучение.
- **Люди читают часть попыток.** На записи гонки сразу видно, что лодка кружит на месте.
