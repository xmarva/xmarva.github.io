---
layout: term
permalink: /ru/glossary/in-context-learning/
term: in-context-learning
title: "Обучение по примерам в запросе"
aka: "In-context learning, few-shot"
seo_title: "In-context learning, как модель учится прямо в запросе"
seo_description: "In-context learning — это когда языковая модель понимает задачу по примерам в запросе, без обучения. Проверка на GPT-2 с кодом и советы, как выбрать примеры."
answer: "Обучение по примерам в запросе — это способность языковой модели понять новую задачу по образцам, которые даны прямо в тексте запроса. Модель видит несколько пар «вопрос и ответ» и продолжает в том же духе. Заново её никто не обучает, и её веса, выученные раньше числа, не меняются. Поэтому, когда разговор заканчивается, усвоенное из примеров пропадает."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Как этому научились три модели GPT, одна за другой"
sources:
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "Min, S., Lyu, X., Holtzman, A., et al. (2022). [Rethinking the role of demonstrations: what makes in-context learning work?](https://arxiv.org/abs/2202.12837). EMNLP."
near: [gpt, pretraining, fine-tuning, chain-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-in-context-learning.png
og_image_alt: "In-context learning, как модель учится прямо в запросе"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/in-context-learning.liquid %}

## Задача без объяснения

Этот текст обрывается перед последним словом.

*Франция: Париж*<br>*Япония: Токио*<br>*Германия:*

О столицах здесь никто не сказал, но по двум примерам вы уже поняли, какое слово просится дальше. Языковая модель тоже напишет «Берлин», ведь её научили продолжать тексты, а у этого текста такое продолжение самое вероятное. По-английски это называют *in-context learning*, «обучение в контексте».

Запрос с несколькими примерами называют *few-shot*, с одним — *one-shot*, а совсем без примеров — [*zero-shot*](/glossary/zero-shot/).

## Сколько примеров нужно

Спросим о столицах двадцати стран GPT-2, небольшую языковую модель 2019 года. Сначала в запросе будет только страна с двоеточием, например *Germany:*, а потом перед ней встанут один, два, четыре и восемь примеров.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

shown = [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Cuba", "Havana"),
         ("Greece", "Athens"), ("Peru", "Lima"), ("Kenya", "Nairobi"), ("Austria", "Vienna")]
asked = [("Germany", "Berlin"), ("Spain", "Madrid"), ("Italy", "Rome"), ("Russia", "Moscow"),
         ("Poland", "Warsaw"), ("Iran", "Tehran"), ("Norway", "Oslo"), ("Portugal", "Lisbon"),
         ("Syria", "Damascus"), ("Turkey", "Ankara"), ("Iraq", "Baghdad"), ("Ireland", "Dublin"),
         ("Belgium", "Brussels"), ("Hungary", "Budapest"), ("Lebanon", "Beirut"),
         ("Afghanistan", "Kabul"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
         ("Finland", "Helsinki"), ("Venezuela", "Caracas")]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def next_token(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).logits[0, -1].argmax().item()

for count in (0, 1, 2, 4, 8):
    examples = "".join(f"{country}: {capital}\n" for country, capital in shown[:count])
    answers = [next_token(f"{examples}{country}:") for country, _ in asked]
    right = [a == tokenizer.encode(" " + capital)[0] for a, (_, capital) in zip(answers, asked)]
    print(f"examples in the prompt {count}   right {sum(right):2} of {len(asked)}")
wrong = [f"{country}:{tokenizer.decode(a)}" for a, r, (country, _) in zip(answers, right, asked) if not r]
print("mistakes with 8 examples", wrong)
```

<pre class="gl-out gl-told" markdown="0"><code>examples in the prompt 0   right  0 of 20
examples in the prompt 1   right 18 of 20
examples in the prompt 2   right 17 of 20
examples in the prompt 4   right 16 of 20
examples in the prompt 8   right 13 of 20
mistakes with 8 examples ['Germany: Frankfurt', 'Turkey: Istanbul', 'Belgium: Vienna', 'Hungary: Vienna', 'Lebanon: Vienna', 'Finland: Oslo', 'Venezuela: Santiago']</code></pre>

Слева число примеров в запросе (*examples in the prompt*), справа число верных ответов (*right*). Без примеров модель не назвала ни одной столицы. Она их знала, но не понимала, чего от неё хотят, ведь после *Germany:* может идти что угодно. Единственный пример, *France: Paris*, объяснил задачу, и верных ответов стало 18 из 20.

А вот от новых примеров стало хуже. Одна из причин видна в последней строке, где напечатаны ошибки (*mistakes*). Восьмым примером было *Austria: Vienna*, и Вена тут же стала столицей Бельгии, Венгрии и Ливана. Модель склонна повторять слова, которые только что были в тексте.

Большие модели так сбиваются реже, и им новые примеры обычно помогают. В статье о GPT-3 модель со 175 миллиардами весов верно складывала двузначные числа в 76,9 % случаев без примеров, в 99,6 % с одним и во всех случаях с несколькими.

## Что модель берёт из примеров

Можно подумать, что модель выводит из примеров правило. Тогда неверные примеры научили бы её чепухе. В 2022 году Сэвон Мин с коллегами это проверили. Они давали моделям тексты с пометками вроде «положительный» и «отрицательный» и перемешивали пометки, так что многие стали неверными. Точность почти не упала.

Значит, примеры прежде всего показывают, как должен выглядеть ответ, какие ответы вообще бывают и какой текст будет дальше. Сами знания модель получила раньше, при [предобучении](/glossary/pretraining/), и совсем новое правило усвоить по примерам ей гораздо труднее.

## Как выбирать примеры

- **Один формат.** Если в примерах «Страна: Столица», вопрос должен выглядеть так же.
- **Разные случаи**, в том числе трудные, например текст, для которого ответа нет.
- **Порядок.** Модель тянется к тому, что было в конце. Если в трёх последних примерах ответ «да», она чаще будет говорить «да». Попробуйте их переставить.
- **Число.** Начните с двух-трёх и добавляйте ещё, только если проверка на ваших данных показала, что это помогает.

Примеры занимают место в запросе, и платить за них приходится каждый раз. Если их сотни, лучше один раз [дообучить](/glossary/fine-tuning/) на них модель.
