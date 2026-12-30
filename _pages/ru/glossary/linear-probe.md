---
layout: term
permalink: /ru/glossary/linear-probe/
term: linear-probe
title: "Линейный пробник"
aka: "Linear probe, probing, зондирование"
seo_title: "Линейный пробник, что записано в слоях модели"
seo_description: "Как простой классификатор показывает, что языковая модель успела понять к каждому слою, проверка на GPT-2 с кодом и как проверить, что пробнику можно верить."
answer: "Линейный пробник — это способ узнать, что нейросеть хранит в своих числах. Берут числа из выбранного слоя сети и учат очень простую программу, классификатор, определять по ним какое-нибудь свойство, например стоит ли подлежащее во множественном числе. Если на новых примерах он отвечает верно, значит, это свойство можно прочитать по этим числам. Сама сеть при этом не меняется."
draw:
  label: "Как часто пробник прав на GPT-2. До первого слоя 51 %, после слоя 4 — 85 %, после слоя 8 — 98 %, после слоя 12 — 100 %."
  rows:
    - { name: "до слоя 1", width: 51, text: "51 %", rest: true }
    - { name: "после слоя 4", width: 85, text: "85 %" }
    - { name: "после слоя 8", width: 98, text: "98 %" }
    - { name: "после слоя 12", width: 100, text: "100 %" }
  note: "Языковая модель GPT-2 прочитала <em>The keys near the door</em>, «Ключи возле двери». По числам последнего слова, <em>door</em>, пробник должен сказать, каким было первое существительное, <em>key</em> («ключ») или <em>keys</em> («ключи»). Ответов два, поэтому 50 % набрал бы и тот, кто отвечает наугад."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Пробник, который находит шахматную доску внутри языковой модели"
sources:
  - "Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644). arXiv."
  - "Hewitt, J., & Liang, P. (2019). [Designing and interpreting probes with control tasks](https://arxiv.org/abs/1909.03368). EMNLP."
  - "Gurnee, W., & Tegmark, M. (2023). [Language models represent space and time](https://arxiv.org/abs/2310.02207). arXiv."
  - "Karvonen, A. (2024). [Emergent world models and latent variable estimation in chess-playing language models](https://arxiv.org/abs/2403.15498). arXiv."
near: [logit-lens, residual-connection, embedding, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-linear-probe.png
og_image_alt: "Линейный пробник, что записано в слоях модели"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как он работает

Нейросеть обрабатывает текст шагами, их называют слоями. После каждого слоя любое слово описано вектором, списком чисел. В GPT-2 в каждом векторе 768 чисел, и на глаз не понять, что они значат.

У пробника свои веса, то есть выученные числа, по одному на каждое число вектора. Он умножает на них числа, складывает всё и превращает сумму в вероятность.

$$p = \sigma(w \cdot h + b)$$

Здесь $$p$$ — вероятность ответа «да», например «существительное во множественном числе», $$h$$ — вектор, $$w$$ — веса пробника, $$b$$ — ещё одно выученное им число, а функция $$\sigma$$ превращает любое число в вероятность от 0 до 1.

Такой классификатор называют линейным, потому что он умеет только умножать и складывать. Это сделано нарочно. Сложный классификатор мог бы сам додуматься до ответа, а мы хотим узнать, сделала ли это уже сеть.

## Проверка на GPT-2

Возьмём начало предложения *The keys near the door*, «Ключи возле двери». Дальше будет глагол, *is*, если ключ один, или *are*, если их несколько. Последнее слово, *door*, ничего об этом не говорит. GPT-2 должна донести эти сведения от начала.

Возьмём вектор последнего слова после каждого второго слоя и обучим пробник определять, стояло ли первое существительное во множественном числе. В проверочных предложениях другие существительные, при обучении он их не видел.

```python
import itertools
import random
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
nouns = """key door book cat dog picture letter car tree lamp student teacher window
ship road bird table shirt song river garden phone cup king girl boy friend doctor
horse house wall farm bridge castle camera judge""".split()
random.seed(0)
random.shuffle(nouns)

def sentences(nouns, count):  # a text, and is its first noun plural
    rows = []
    for first, second in itertools.permutations(nouns, 2):
        for plural, other in itertools.product((0, 1), (0, 1)):
            link = random.choice(["near", "behind", "with", "from", "for", "beside"])
            rows.append((f"The {first}{'s' * plural} {link} the {second}{'s' * other}",
                         plural))
    return random.sample(rows, count)

def last_vectors(rows):  # the vector of the last word after every layer
    ids = tokenizer([text for text, _ in rows], return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    return [state[:, -1] for state in states]

train, test = sentences(nouns[:20], 900), sentences(nouns[20:], 300)
seen, unseen = last_vectors(train), last_vectors(test)
answers, right = [plural for _, plural in train], [plural for _, plural in test]
shuffled = random.sample(answers, len(answers))

for layer in range(0, 13, 2):
    mean, spread = seen[layer].mean(dim=0), seen[layer].std(dim=0) + 1e-5
    x, y = (seen[layer] - mean) / spread, (unseen[layer] - mean) / spread
    scores = [LogisticRegression(C=0.01, max_iter=300).fit(x, labels).score(y, right)
              for labels in (answers, shuffled)]
    print(f"layer {layer:2}  real {scores[0]:4.0%}  shuffled {scores[1]:4.0%}")
```

<pre class="gl-out" markdown="0"><code>layer  0  real  51%  shuffled  51%
layer  2  real  63%  shuffled  53%
layer  4  real  85%  shuffled  54%
layer  6  real  96%  shuffled  53%
layer  8  real  98%  shuffled  54%
layer 10  real 100%  shuffled  53%
layer 12  real 100%  shuffled  53%</code></pre>

Столбец *real*, «настоящие», показывает, как часто пробник прав. До первого слоя (*layer 0*) он отвечает наугад, 51 %. После слоя 4 он прав в 85 % случаев, после слоя 10 ошибается один раз на 300 предложений, а после слоя 12 ни разу. Значит, в первой половине слоёв GPT-2 передаёт последнему слову сведения о том, был ключ один или их несколько.

Столбец *shuffled*, «перемешанные», — это проверка. Такой же пробник учили на ответах, которые случайно перемешали, и научиться по ним было нечему. Он набирает 51–54 %, как и должно быть. Если бы получилось намного больше, в опыте была бы ошибка.

## Что так нашли

В 2023 году Уэс Гёрни и Макс Тегмарк изучали Llama 2. По её векторам для названий мест, имён исторических лиц и названий произведений искусства пробники определяли, где место находится на карте и к какому времени относится человек или произведение.

В работе Адама Карвонена 2024 года языковую модель обучили на записях шахматных партий, то есть на тексте вроде *1.e4 e5 2.Nf3*. Пробник по её векторам определял, какая фигура стоит на каждой клетке, с точностью выше 99 %. Доску модели никто не показывал. Повторить этот опыт можно в нашем [уроке о GPT](/blog/2026/transformer-architectures-04-gpt/#11-where-is-the-board).

## Чего он не доказывает

Пробник показывает, что сведения в модели есть. Пользуется ли она ими — другой вопрос. Чтобы узнать это, вектор меняют так, чтобы пробник дал другой ответ, и смотрят, изменятся ли ответы самой модели.

С обратным результатом тоже нужна осторожность. Если пробник ничего не нашёл, сведения всё ещё могут там быть, просто записаны сложнее.

Ещё пробник может заучить примеры наизусть. В 2019 году Джон Хьюитт и Перси Лян предложили проверку. Пробнику дают вторую задачу, в которой у каждого слова случайный ответ. Если он хорошо справляется и с ней, значит, он просто запоминает слова, и его успех в первой задаче мало говорит о модели.

Другой способ заглянуть внутрь модели — [логит-линза](/glossary/logit-lens/). Её не нужно обучать, и она показывает, какое слово модель сказала бы после каждого слоя.
