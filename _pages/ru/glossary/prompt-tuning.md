---
layout: term
permalink: /ru/glossary/prompt-tuning/
term: prompt-tuning
title: "Настройка промпта"
aka: "Prompt tuning, soft prompt, мягкий промпт"
seo_title: "Настройка промпта, запрос из выученных чисел"
seo_description: "При настройке промпта перед текстом ставят несколько выученных векторов, а модель не трогают. Как пять векторов учат GPT-2 называть столицы, с кодом."
answer: "Настройка промпта, или prompt tuning, — это способ научить языковую модель новой задаче, не меняя саму модель. Обычно мы объясняем задачу словами в промпте, то есть в тексте запроса. Здесь вместо слов ставят списки чисел, и обучение само их находит. Человеку они ничего не скажут, но модель реагирует на них, как на понятное задание. Обучить нужно всего несколько тысяч чисел."
draw:
  label: "Сколько из десяти новых столиц называет GPT-2. Без выученных векторов ни одной, с ними все десять."
  rows:
    - { name: "без векторов", width: 0, text: "0 из 10", rest: true }
    - { name: "с пятью векторами", width: 100, text: "10 из 10" }
  note: "Языковая модель GPT-2 получает название страны и двоеточие. Без выученных векторов она не понимает, чего от неё хотят. С пятью векторами, которые обучили на двенадцати других странах, она называет столицы десяти новых."
lessons:
  - url: /blog/2025/adapters/
    why: "Настройка промпта на Python и её место среди десяти способов"
sources:
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). ACL."
near: [embedding, lora, ia3, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-prompt-tuning.png
og_image_alt: "Настройка промпта, запрос из выученных чисел"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Векторы вместо слов

Языковая модель работает с [токенами](/glossary/token/), то есть словами и кусочками слов. В самом начале каждый токен заменяют вектором, списком чисел из большой таблицы. У GPT-2, небольшой языковой модели 2019 года, в каждом по 768 чисел.

Когда мы пишем запрос словами, мы можем выбирать только векторы из этой таблицы. Но модель не проверяет, откуда взялся вектор. Поэтому перед текстом можно поставить несколько своих векторов с любыми числами. Их называют мягким промптом, по-английски *soft prompt*.

Начать можно с любых чисел, в нашей программе это векторы пяти случайных токенов. Потом модели показывают примеры с ответами, считают ошибку, и поправки получают только эти векторы. Сама модель остаётся прежней.

## Пять векторов, которые спрашивают столицу

Дадим GPT-2 строку вроде *Germany:*, «Германия:», и посмотрим, что она напишет дальше. Поставим перед строкой пять векторов и обучим их на двенадцати странах с их столицами. Проверим на десяти других.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

known = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo",
         "Russia": "Moscow", "Cuba": "Havana", "Greece": "Athens", "Iraq": "Baghdad",
         "Peru": "Lima", "Ireland": "Dublin", "Austria": "Vienna", "Kenya": "Nairobi"}
new = ["Germany", "Spain", "Poland", "Iran", "Norway",
       "Portugal", "Syria", "Turkey", "Afghanistan", "Belgium"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval().requires_grad_(False)

def scores(prompt, country):  # the scores of the next token
    ids = tokenizer(f" {country}:", return_tensors="pt").input_ids
    vectors = torch.cat([prompt, gpt2.transformer.wte(ids)[0]])  # the prompt goes first
    return gpt2(inputs_embeds=vectors[None]).logits[0, -1]

def answers(prompt):
    return [tokenizer.decode(scores(prompt, country).argmax()) for country in new]

torch.manual_seed(0)
# five vectors to train, at first they are the vectors of five random tokens
start = gpt2.transformer.wte.weight[torch.randint(0, 50257, (5,))]
prompt = start.clone().requires_grad_()
optimizer = torch.optim.Adam([prompt], lr=0.03)
print("before", answers(prompt[:0]))
for epoch in range(20):
    for country, capital in known.items():
        right = torch.tensor(tokenizer.encode(f" {capital}")[:1])
        torch.nn.functional.cross_entropy(scores(prompt, country)[None], right).backward()
    optimizer.step()
    optimizer.zero_grad()
print("after ", answers(prompt))
print("numbers trained", prompt.numel())
```

<pre class="gl-out gl-told" markdown="0"><code>before ['\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n']
after  [' Berlin', ' Madrid', ' Warsaw', ' Tehran', ' Oslo', ' Lisbon', ' Damascus', ' Ankara', ' Kabul', ' Brussels']
numbers trained 3840</code></pre>

В строке *before*, «до», — первый токен, который модель пишет после каждой из десяти стран без этих векторов. Это всегда `\n`, новая строка. Модель не знает, чего от неё хотят.

В строке *after*, «после», — столицы всех десяти стран, хотя ни одной из них при обучении не было. Векторы не могли научить GPT-2 тому, где находится Осло. Она прочла об этом раньше, и пяти векторов хватило, чтобы сообщить ей, о чём мы спрашиваем.

Для этого обучили (*numbers trained*) 3840 чисел, пять векторов по 768. Своих чисел у модели 124 миллиона.

Задачу мы выбрали такую, которая GPT-2 по силам. Тому, чего модель совсем не знает, мягкий промпт её вряд ли научит.

## Сравнение с другими способами

Способ описали в 2021 году Брайан Лестер с коллегами из Google. В их работе он проигрывал обучению всей модели, пока модель была небольшой. С моделью в 11 миллиардов чисел результаты сравнялись.

В [нашем сравнении](/blog/2025/adapters/#the-same-task-ten-ways) на BERT, модели, которая читает тексты и в которой 110 миллионов чисел, настройка промпта оказалась последней. Верных ответов было 85,5 %, а при обучении всей модели 91,4 %.

| | Что обучают | Для чего годится |
|---|---|---|
| Промпт словами | ничего | попробовать, примеры не нужны |
| Настройка промпта | несколько векторов перед текстом | большие модели, много мелких задач |
| Prefix tuning | векторы перед каждым слоем | то же, но влияние сильнее |
| [LoRA](/glossary/lora/) | небольшие таблицы внутри модели | большинство задач |

[Prefix tuning](/blog/2025/adapters/#prompt-tuning-and-prefix-tuning) — похожий способ. Там выученные векторы добавляют на каждом слое, то есть на каждом этапе обработки.

## Что неудобно

Мягкий промпт нельзя прочесть. Если модель ведёт себя странно, посмотреть можно только на числа.

Подходит он лишь той модели, с которой его обучали. Для другой те же числа значат что-то иное.

Есть у него и преимущество. Одна копия модели может обслуживать сразу много задач, потому что каждый запрос просто приносит с собой свои несколько векторов.
