---
layout: term
permalink: /ru/glossary/supervised-fine-tuning/
term: supervised-fine-tuning
title: "Обучение на примерах ответов"
aka: "Supervised fine-tuning, SFT, instruction tuning"
seo_title: "SFT, как языковую модель учат отвечать на вопросы"
seo_description: "При SFT языковой модели показывают примеры хороших ответов, пока она не начнёт отвечать как помощник. Как выглядят примеры и опыт с GPT-2 на Python."
answer: "Обучение на примерах ответов, или SFT, — это этап, на котором языковую модель учат отвечать людям. До него она умеет продолжить любой текст, но не знает, что за вопросом должен идти ответ. Ей показывают вопросы с хорошими, специально написанными ответами, и она учится продолжать вопрос так же. Знания у неё в основном уже есть, примеры показывают, как ими пользоваться."
draw:
  label: "Что пишет GPT-2 после двух вопросов до и после обучения на двенадцати примерах."
  cells:
    - { name: "до", cells: ["-The capital of Germany is the capital…"] }
    - { name: "после", cells: ["+Berlin."] }
    - { name: "до", cells: ["-They drink milk. Answer: They drink…"] }
    - { name: "после", cells: ["+Water."] }
  note: "Как небольшая языковая модель GPT-2 продолжила вопросы «Какая столица у Германии?» и «Что пьют коровы?» до и после короткого обучения на двенадцати других вопросах с ответами. До обучения она писала «Столица Германии — это столица немецкого народа» и «Они пьют молоко», после — «Берлин» и «Вода»."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как модель, которая дописывает документы, становится помощником и что идёт следом"
sources:
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Zhou, C., Liu, P., Xu, P., et al. (2023). [LIMA: less is more for alignment](https://arxiv.org/abs/2305.11206). NeurIPS."
near: [pretraining, rlhf, dpo, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-supervised-fine-tuning.png
og_image_alt: "SFT, как языковую модель учат отвечать на вопросы"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Двенадцать примеров для GPT-2

GPT-2, небольшую языковую модель 2019 года, учили только продолжать тексты, и вопрос для неё такой же текст, как любой другой. Дадим ей двенадцать коротких вопросов с ответами на английском и пройдём по ним пять раз. Проверять будем на двух вопросах, которых среди двенадцати нет, «Какая столица у Германии?» и «Что пьют коровы?». Вопрос стоит после слова *Question:*, а модель продолжает после слова *Answer:*, «ответ».

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = """What is the capital of Italy?|Rome.
What do bees make?|Honey.
How many days are in a week?|Seven.
What colour is grass?|Green.
Who wrote Hamlet?|William Shakespeare.
What is frozen water called?|Ice.
What is the capital of Spain?|Madrid.
Which animal says meow?|A cat.
How many legs does a spider have?|Eight.
What do we breathe?|Air.
What is the capital of Egypt?|Cairo.
Which planet do we live on?|Earth.""".split("\n")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def answer(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(out[0, ids.shape[1]:]))

questions = ["What is the capital of Germany?", "What do cows drink?"]
print("before", *map(answer, questions), sep="\n  ")

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
for epoch in range(5):
    for pair in pairs:
        question, reply = pair.split("|")
        start = tokenizer(f"Question: {question}\nAnswer:").input_ids
        end = tokenizer(f" {reply}<|endoftext|>").input_ids
        ids = torch.tensor([start + end])
        # -100 means that an error in this token isn't counted
        labels = torch.tensor([[-100] * len(start) + end])
        model(ids, labels=labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
print("after", *map(answer, questions), sep="\n  ")
```

<pre class="gl-out gl-told" markdown="0"><code>before
  ' The capital of Germany is the capital of the German people.\nThe capital of'
  ' They drink milk.\nAnswer: They drink milk.\nAnswer: They drink'
after
  ' Berlin.&lt;|endoftext|&gt;'
  ' Water.&lt;|endoftext|&gt;'</code></pre>

До обучения (*before*) GPT-2 ходит по кругу. О Германии она сообщает, что «столица Германии — это столица немецкого народа», а о коровах твердит одну и ту же строку, «Они пьют молоко». Знак `\n` в выводе означает новую строку.

После обучения (*after*) модель отвечает коротко, *Berlin* и *Water*, «Берлин» и «Вода», и останавливается. Метка `<|endoftext|>` значит «конец текста». Модель ставит её сама, потому что ею заканчивался каждый пример.

Ни Германии, ни коров в двенадцати вопросах не было. Берлин модель встречала раньше, в прочитанных текстах, а примеры научили её отвечать, коротко и по делу. Обольщаться не стоит: модель маленькая, и на других вопросах она часто ошибается. Но у больших принцип тот же.

## Почему ошибку считают только в ответе

Учится модель так же, как раньше. Она предсказывает каждый следующий [токен](/glossary/token/), то есть слово или кусочек слова, а её веса, выученные числа, поправляют так, чтобы ошибка стала меньше. Но писать вопросы ей уметь не нужно, поэтому считают только ошибку в ответе. Токены вопроса помечены числом −100, и PyTorch, библиотека, на которой написана программа, их пропускает.

$$L = -\frac{1}{n} \sum_{t \in A} \ln p_t$$

В примере о столице Италии токены ответа $$A$$ — это *Rome*, точка и метка конца, а $$n$$ — их количество. Для каждого места $$t$$ берут логарифм вероятности $$p_t$$, которую модель дала верному токену. Знак $$\sum$$ велит их сложить, а деление на $$n$$ даёт среднюю ошибку $$L$$. Чем меньше модель верила в правильный токен, тем ошибка больше. Это [кросс-энтропия](/glossary/cross-entropy/), обычная мера ошибки.

## Сколько нужно примеров

Для InstructGPT, из которой вырос ChatGPT, OpenAI наняла около 40 человек. Они писали хорошие ответы на запросы и сравнивали между собой те, что дала модель. На сам SFT ушло примерно 13 тысяч запросов с ответами.

В 2023 году авторы LIMA взяли модель с 65 миллиардами чисел и показали ей всего 1000 примеров, зато тщательно отобранных. Отвечала она хорошо. Авторы заключили, что почти все знания модель получает на первом этапе, при [предобучении](/glossary/pretraining/).

Отбирать примеры нужно ещё и потому, что ошибки и пустые фразы, которые в них попадутся, модель выучит тоже.

## Чего SFT не может

Модель видит только хорошие ответы. Она не узнаёт, какой из двух приемлемых ответов лучше и чего стоит избегать. Поэтому дальше её обычно учат по предпочтениям людей, когда человек сравнивает два ответа и выбирает один. Так устроен [RLHF](/glossary/rlhf/).

## Почему обучение называется supervised

SFT — это разновидность [дообучения](/glossary/fine-tuning/), дополнительного обучения готовой модели. Слово *supervised*, «с учителем», в английском названии значит, что для каждого вопроса есть готовый верный ответ.
