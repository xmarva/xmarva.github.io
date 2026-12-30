---
layout: term
permalink: /ru/glossary/in-context-learning/
term: in-context-learning
title: "Обучение по примерам в запросе"
aka: "In-context learning, few-shot"
seo_title: "In-context learning, как модель учится прямо в запросе"
seo_description: "In-context learning — это когда языковая модель понимает задачу по примерам в запросе, без обучения. Проверка на GPT-2 с кодом и советы, как выбрать примеры."
answer: "Обучение по примерам в запросе, или in-context learning, — это способность языковой модели понять новую задачу по примерам, которые даны прямо в промпте, то есть в тексте запроса. Модель никто заново не обучает, и её веса, то есть числа, выученные раньше, не меняются. Она видит несколько пар «вопрос и ответ» и продолжает в том же духе. Когда разговор заканчивается, усвоенное из примеров пропадает."
draw:
  label: "Верные ответы GPT-2 о столицах 20 стран. Без примеров 0, с одним примером 18, с восемью 13."
  rows:
    - { name: "без примеров", width: 0, text: "0 из 20", rest: true }
    - { name: "1 пример", width: 90, text: "18 из 20" }
    - { name: "2 примера", width: 85, text: "17 из 20" }
    - { name: "8 примеров", width: 65, text: "13 из 20" }
  note: "Для скольких стран из 20 маленькая языковая модель GPT-2 назвала столицу. В первой строке в запросе было только название страны, в остальных перед ним стояли один, два или восемь примеров вроде <em>France: Paris</em>."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Как этому научились три модели GPT, одна за другой"
sources:
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "Min, S., Lyu, X., Holtzman, A., et al. (2022). [Rethinking the role of demonstrations: what makes in-context learning work?](https://arxiv.org/abs/2202.12837). EMNLP."
near: [gpt, pretraining, fine-tuning, chain-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-in-context-learning.png
og_image_alt: "In-context learning, как модель учится прямо в запросе"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Задача без объяснения

Посмотрите на такой текст.

*Франция: Париж*<br>*Япония: Токио*<br>*Германия:*

Вы поняли, что нужна столица Германии, хотя об этом никто не сказал. Двух примеров хватило. Языковая модель делает то же самое. Её научили продолжать тексты, и самое вероятное продолжение этого — «Берлин».

Если примеров нет, это называют *zero-shot*, если один — *one-shot*, если несколько — *few-shot*.

## Сколько примеров нужно

Спросим GPT-2, небольшую языковую модель 2019 года, о столицах двадцати стран. Сначала в запросе будет только *Germany:*, потом поставим перед этим один, два, четыре и восемь примеров.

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

С новыми примерами стало хуже, и одна из причин видна в последней строке, где напечатаны ошибки (*mistakes*). Восьмым примером было *Austria: Vienna*, и для Бельгии, Венгрии и Ливана модель повторила *Vienna*. Модель склонна повторять слова, которые только что были в тексте.

Большие модели так сбиваются реже, и им новые примеры обычно помогают. В статье о GPT-3 модель со 175 миллиардами весов верно складывала двузначные числа в 76,9 % случаев без примеров, в 99,6 % с одним и во всех случаях с несколькими.

## Что модель берёт из примеров

Можно подумать, что она выводит из них правило. В 2022 году Сэвон Мин с коллегами это проверили. Они давали моделям тексты с пометками, например «положительный» и «отрицательный», и перемешивали пометки, так что многие стали неверными. Точность почти не упала.

Значит, примеры прежде всего показывают, как должен выглядеть ответ, какие ответы вообще бывают и какой текст будет дальше. Сами знания модель получила раньше, при [предобучении](/glossary/pretraining/). Совсем новое правило усвоить по примерам ей гораздо труднее.

## Как выбирать примеры

- **Один формат.** Если в примерах «Страна: Столица», вопрос должен выглядеть так же.
- **Разные случаи**, в том числе трудные, например текст, для которого ответа нет.
- **Поменяйте порядок.** Модель тянется к тому, что было в конце. Если в трёх последних примерах ответ «да», она чаще будет говорить «да».
- **Начните с двух-трёх** и добавляйте ещё, только если проверка на ваших данных показала, что это помогает.

Примеры занимают место в запросе, и платить за них приходится каждый раз. Если их сотни, лучше один раз обучить на них модель, это называется [дообучением](/glossary/fine-tuning/).
