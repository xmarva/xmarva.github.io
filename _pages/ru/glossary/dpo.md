---
layout: term
permalink: /ru/glossary/dpo/
term: dpo
title: "DPO"
aka: "Direct preference optimization, прямая оптимизация предпочтений"
seo_title: "DPO, как обучить языковую модель на парах ответов"
seo_description: "DPO учит языковую модель на парах ответов, в которых отмечен лучший. Чем этот способ отличается от RLHF, формула и запуск на GPT-2 с кодом."
answer: "DPO — это способ научить языковую модель отвечать так, как предпочитают люди. Ей дают пары готовых ответов на один вопрос, и в каждой паре человек отметил лучший. Обучение делает лучший ответ вероятнее, а худший менее вероятным. Более раннему способу, RLHF, для этого нужна ещё одна сеть, которая ставит ответам оценки, поэтому DPO проще и дешевле."
draw:
  label: "Ответы GPT-2 до DPO и после. До обучения They drink milk, после Milk."
  cells:
    - { name: "до", cells: ["-They drink milk."] }
    - { name: "после", cells: ["+Milk."] }
    - { name: "до", cells: ["-Grass is a colour that is used to…"] }
    - { name: "после", cells: ["+White."] }
  note: "Что маленькая языковая модель GPT-2 отвечала на вопросы «Что пьют коровы?» и «Какого цвета трава?» до обучения и после него. В шести парах ответов лучшим был отмечен короткий. До обучения она отвечала «они пьют молоко» и «трава — это цвет, которым…», после «молоко» и «белая». Модель научилась краткости, но новых фактов не узнала, ведь коровы пьют воду, а трава зелёная."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Все этапы обучения чат-модели, в том числе тот, где работает DPO"
sources:
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [rlhf, reward-model, ppo, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-dpo.png
og_image_alt: "DPO, как обучить языковую модель на парах ответов"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Как выглядят данные для DPO

Всё, что нужно для обучения, помещается в таблицу из трёх столбцов. В нашей программе строк в ней шесть, все на английском, и вот одна из них в переводе.

| Вопрос | Лучший ответ | Худший ответ |
|---|---|---|
| Какого цвета снег? | Белый. | Ну, этот вопрос задавали многие. |

Такие же пары собирают для [RLHF](/glossary/rlhf/), но путь там длиннее. Сначала на парах обучают [модель награды](/glossary/reward-model/), сеть, которая ставит ответам оценки. Потом языковая модель пишет ответы, получает оценки и меняется. DPO всё это пропускает и меняет языковую модель прямо на парах, а самой ей писать ничего не приходится.

## Шесть пар и GPT-2

Шести вопросов хватит, чтобы GPT-2, небольшая языковая модель 2019 года, заговорила иначе. Лучший ответ в каждой паре короткий, а худший длинный и пустой. Пройдём по всем парам двенадцать раз.

```python
import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = [  # the same question with a short answer, which was preferred, and a long one
    ("What colour is snow?", " White.", " Well, that is a question that many people have asked."),
    ("How many days are in a week?", " Seven.", " Well, there are many ways to think about a week."),
    ("What do bees make?", " Honey.", " Well, bees are insects and they do a lot of things."),
    ("What is the opposite of hot?", " Cold.", " Well, it depends on what you mean by the word."),
    ("What is frozen water called?", " Ice.", " Well, water is a very interesting thing."),
    ("How many legs does a dog have?", " Four.", " Well, dogs are animals that people love."),
]
new = ["What colour is grass?", "What do cows drink?", "What is the capital of France?"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
frozen = copy.deepcopy(model).requires_grad_(False)

def log_probability(net, question, answer):  # of the whole answer
    prompt = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    ids = torch.cat([prompt, tokenizer(answer, return_tensors="pt").input_ids], dim=1)
    logs = net(ids).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[0, 1:, None])[prompt.shape[1] - 1:].sum()

def write(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:]).split("\n")[0]

old = [(log_probability(frozen, q, a).item(), log_probability(frozen, q, b).item()) for q, a, b in pairs]
print("before")
for question in new:
    print("  ", question, repr(write(question)))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
for step in range(12):
    total = 0
    for (question, short, long), (old_short, old_long) in zip(pairs, old):
        short_grew = log_probability(model, question, short) - old_short
        long_grew = log_probability(model, question, long) - old_long
        loss = -torch.nn.functional.logsigmoid(0.1 * (short_grew - long_grew)) / len(pairs)
        loss.backward()
        total += loss.item()
    optimizer.step()
    optimizer.zero_grad()
    if step in (0, 11):
        print(f"step {step + 1:2}, loss {total:.3f}")
print("after")
for question in new:
    print("  ", question, repr(write(question)))
```

<pre class="gl-out gl-told" markdown="0"><code>before
   What colour is grass? ' Grass is a colour that is used to indicate the colour of'
   What do cows drink? ' They drink milk.'
   What is the capital of France? ' The capital of France is the capital of France.'
step  1, loss 0.693
step 12, loss 0.053
after
   What colour is grass? ' White.'
   What do cows drink? ' Milk.'
   What is the capital of France? ' The capital of France.'</code></pre>

До обучения (*before*) модель отвечала целыми фразами, иногда пустыми, например «столица Франции — это столица Франции». После (*after*) ответы стали короткими, хотя этих вопросов среди примеров не было.

Короче, но не умнее. Трава у неё белая (*White*), а коровы пьют молоко (*Milk*), хотя пьют они воду. На вопрос о столице Франции она написала только «столица Франции». Пары показали ей, какой стиль лучше, но ни о траве, ни о Париже в них ничего нет.

## Формула DPO

До начала обучения откладывают копию модели. Она не меняется, и дальше модель сравнивают с ней.

$$L = -\ln \sigma\big(\beta\,(g_a - g_b)\big)$$

Число $$g_a$$ показывает, насколько вероятнее, чем у копии, стал лучший ответ, а $$g_b$$ — то же для худшего.

Каждое из них — натуральный [логарифм](/glossary/logarithm/) новой вероятности, делённой на прежнюю. Если он равен нулю, ничего не изменилось, а если 1, ответ стал вероятнее примерно в 2,7 раза. Функция $$\sigma$$ (сигма) превращает любое число в число от 0 до 1. Из него получают ошибку $$L$$, которую обучение уменьшает.

Вначале модель и копия одинаковы, поэтому $$g_a - g_b = 0$$, $$\sigma(0) = 0{,}5$$, а ошибка равна 0,693. С этого числа начинается и наш вывод (*loss*, «ошибка»). На двенадцатом шаге (*step*) она равна 0,053, то есть модель предпочитает короткие ответы намного сильнее, чем копия.

Число $$\beta$$ (бета) задаёт, насколько близко к копии модель должна оставаться, обычно от 0,1 до 0,5. Чем оно меньше, тем дальше модель может уйти.

## Когда берут DPO

DPO предложили в 2023 году Рафаэль Рафаилов с коллегами из Стэнфорда. В их опытах он работал не хуже, чем RLHF с [PPO](/glossary/ppo/), а местами лучше, и настраивать его было намного проще. Его часто берут для открытых моделей, потому что он запускается как обычное обучение.

Но учится модель только на готовых ответах, поэтому своих новых ошибок не видит. Там, где ответ можно проверить, например в математике, чаще берут способы, при которых модель сама делает попытки, например [GRPO](/glossary/grpo/).
