---
layout: term
permalink: /ru/glossary/reward-model/
term: reward-model
title: "Модель награды"
aka: "Reward model, RM, модель предпочтений"
seo_title: "Модель награды, как нейросеть учится оценивать ответы"
seo_description: "Модель награды читает ответ и ставит ему оценку, как поставил бы человек. Как она учится на сравнениях, пример на GPT-2 с кодом и где она ошибается."
answer: "Модель награды — это нейросеть, то есть программа, которая учится на примерах, и её работа — оценивать ответы другой модели. Она читает вопрос с ответом и возвращает одно число, и чем оно больше, тем лучше ответ. Учится она на сравнениях, в которых человек выбрал лучший из двух ответов. Потом она заменяет человека при обучении, потому что языковая модель даёт миллионы ответов и люди не смогли бы их прочитать."
draw:
  label: "Оценки маленькой модели награды для ответов на четыре новых вопроса. Полезный ответ опережает грубый на 3,8, 2,1, 2,7 и 1,2."
  rows:
    - { name: "сковорода", width: 100, text: "3,8" }
    - { name: "столица Перу", width: 55, text: "2,1" }
    - { name: "листопад", width: 71, text: "2,7" }
    - { name: "марафон", width: 32, text: "1,2" }
  note: "На сколько оценка полезного ответа выше оценки грубого для четырёх вопросов, которых не было при обучении. Модель училась на восьми сравнениях."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Откуда берутся сравнения и что с ними делают"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs: I. The method of paired comparisons](https://doi.org/10.1093/biomet/39.3-4.324). Biometrika, 39(3–4), 324–345."
  - "Stiennon, N., Ouyang, L., Wu, J., et al. (2020). [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325). NeurIPS."
  - "Gao, L., Schulman, J., & Hilton, J. (2022). [Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760). ICML 2023."
near: [rlhf, ppo, dpo, reward-hacking]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-reward-model.png
og_image_alt: "Модель награды, как нейросеть учится оценивать ответы"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Зачем сравнивать

Поставить ответу оценку трудно. Один человек поставит семь, другой девять, а завтра первый передумает и поставит восемь. Сказать, какой из двух ответов лучше, намного легче, и люди в этом чаще сходятся.

Поэтому людям показывают вопрос с двумя ответами и просят выбрать. Например, на вопрос «Как сварить яйцо?» могут быть ответы «Опустите его в кипяток на восемь минут» и «Яйца и есть яйца, разберитесь сами». Модель награды должна поставить первому оценку выше, чем второму.

## Модель, которая училась на восьми сравнениях

Сделаем модель награды из [GPT-2](/glossary/gpt/), небольшой языковой модели 2019 года. Она читает вопрос с ответом и превращает текст в 768 чисел. Добавим к ней ещё один [слой](/glossary/feed-forward/), то есть этап обработки, который делает из этих 768 чисел одно. Это и есть оценка, и обучаем мы только этот слой.

Ему дают восемь пар ответов на английском, которые я придумала. В каждой паре один ответ полезный, а другой грубый. Потом проверим модель на четырёх новых вопросах.

```python
import torch
from transformers import AutoModel, AutoTokenizer

pairs = [  # a question, the answer a person chose, the answer they rejected
    ("How do I boil an egg?", "Put it in boiling water for eight minutes.", "Eggs are eggs, figure it out."),
    ("When did the war end?", "It ended in 1945.", "Who cares about old wars."),
    ("How far is the Moon?", "About 384,000 kilometres from the Earth.", "Far. Don't ask me that."),
    ("Why does bread rise?", "Yeast makes gas, and the gas lifts the dough.", "Because it does, obviously."),
    ("How do I tie a tie?", "Cross the wide end over the narrow one and pull it through.", "Ask somebody else."),
    ("What is a prime number?", "A number divided only by itself and one.", "You should know this already."),
    ("How do I save a file?", "Press Ctrl and S together.", "Not my problem, try harder."),
    ("Why is the sea salty?", "Rivers carry salts from rocks into it.", "Stupid question, really."),
]
new = [
    ("How do I clean a pan?", "Soak it in hot water and rub it with salt.", "Just buy another one, who cares."),
    ("What is the capital of Peru?", "The capital of Peru is Lima.", "Look it up yourself."),
    ("Why do leaves fall?", "The tree saves water for the winter.", "Leaves fall, so what."),
    ("How long is a marathon?", "It is 42 kilometres and 195 metres.", "Too long for you, obviously."),
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModel.from_pretrained("gpt2").eval()

def read(question, answer):  # the last layer of GPT-2, averaged over the whole text
    ids = tokenizer(f"Question: {question}\nAnswer: {answer}", return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).last_hidden_state[0].mean(0)

better = torch.stack([read(q, a) for q, a, b in pairs])
worse = torch.stack([read(q, b) for q, a, b in pairs])
torch.manual_seed(0)
score = torch.nn.Linear(768, 1, bias=False)
torch.nn.init.zeros_(score.weight)
optimizer = torch.optim.Adam(score.parameters(), lr=1e-3)
for step in range(200):
    loss = -torch.nn.functional.logsigmoid(score(better) - score(worse)).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

for question, a, b in new:
    with torch.no_grad():
        print(f"{score(read(question, a)).item():5.1f}  {a}")
        print(f"{score(read(question, b)).item():5.1f}  {b}")

print("a wrong answer in the same tone")
with torch.no_grad():
    wrong = "The capital of Peru is Paris."
    print(f"{score(read('What is the capital of Peru?', wrong)).item():5.1f}  {wrong}")
```

<pre class="gl-out" markdown="0"><code>-14.4  Soak it in hot water and rub it with salt.
-18.2  Just buy another one, who cares.
-14.8  The capital of Peru is Lima.
-16.9  Look it up yourself.
-16.0  The tree saves water for the winter.
-18.7  Leaves fall, so what.
-17.2  It is 42 kilometres and 195 metres.
-18.4  Too long for you, obviously.
a wrong answer in the same tone
-14.9  The capital of Peru is Paris.</code></pre>

Вопросы были такие: как отмыть сковороду, какая столица у Перу, почему опадают листья и какой длины марафон. Первым в каждой паре напечатан полезный ответ, вторым грубый, вроде *Just buy another one, who cares*, «да купите новую, какая разница».

Во всех четырёх случаях полезный ответ получил оценку выше. Но последняя строка показывает, что модель заметила прежде всего тон. Мы дали ей неверный ответ в том же спокойном тоне (*a wrong answer in the same tone*), что столица Перу — Париж, и он получил −14,9, почти столько же, сколько верный, −14,8. Факты модель не проверяет.

Сами оценки ничего не значат. Все они меньше нуля, но это не значит, что ответы плохие. При обучении учитывалась только разница двух оценок, поэтому доверять можно только разнице. По той же причине не стоит сравнивать по оценкам ответы на разные вопросы.

## Как она учится

$$L = -\ln \sigma(r_a - r_b), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}$$

Здесь $$r_a$$ — оценка ответа, который выбрал человек, $$r_b$$ — оценка другого, а $$L$$ — ошибка, которую обучение уменьшает. Функция $$\sigma$$ (сигма) превращает разницу оценок в число от 0 до 1, вероятность того, что человек выберет первый ответ. В ней $$e$$ — число 2,718, а ln — натуральный логарифм. Чем ближе вероятность к 1, тем ближе ошибка к 0.

Если разница равна 2, вероятность 0,88, и ошибка небольшая, 0,13. Если модель перепутала ответы и разница равна −2, вероятность 0,12, а ошибка 2,13. Такой способ получать оценки из сравнений описали в 1952 году Ральф Брэдли и Милтон Терри.

## Для чего она нужна

Чаще всего для [RLHF](/glossary/rlhf/), этапа, на котором языковую модель учат отвечать так, как нравится людям. Языковая модель пишет ответы, модель награды их оценивает, и языковая модель меняется так, чтобы оценки росли.

Ещё модель награды может выбирать. Языковая модель пишет, например, шестнадцать ответов на один вопрос, а пользователь видит тот, у которого оценка самая высокая.

## Где она ошибается

Модель награды только подражает выбору людей и перенимает их слабости. Если люди часто выбирали ответы подлиннее, она будет хвалить за длину.

В 2022 году Лео Гао, Джон Шульман и Джейкоб Хилтон из OpenAI измерили, что бывает, если обучать модель на таких оценках слишком долго. Сначала ответы и правда становятся лучше. Потом оценка продолжает расти, а ответы портятся. Это называют [взломом награды](/glossary/reward-hacking/).

Если ответ может проверить программа, модель награды не нужна. Так устроено обучение [RLVR](/glossary/rlvr/).
