---
layout: term
permalink: /ru/glossary/softmax/
term: softmax
title: Softmax и температура
aka: Softmax, temperature, top-p
seo_title: Softmax и температура, как языковая модель выбирает слово
seo_description: "Что делает softmax, на что влияет температура и чем от неё отличается top-p. Формула, код на PyTorch и настоящие вероятности GPT-2, которые можно подогреть."
answer: Языковая модель ставит оценку каждому токену, то есть слову или кусочку слова, который может идти следующим. Softmax превращает эти оценки в вероятности, которые в сумме дают единицу. Температура — это число, на которое оценки перед этим делят. При низкой температуре модель твердит одно и то же, а чем температура выше, тем причудливее её выбор.
play:
  other: остальные 50 250
  temperature: Температура
  drawn: Восемь слов, которые она выбрала при этой температуре
  again: Ещё восемь
  half: Сколько токенов вместе набирают 90 % вероятности
  note: Вероятности и слова настоящие, их дала GPT-2 на 124 млн параметров. Фраза английская, потому что GPT-2 почти не учили другим языкам. Токен бывает и обрывком слова, поэтому при высокой температуре модель начинает писать бессмыслицу.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Температура и top-p на модели-переводчике, которую собираем с нуля"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 пишет текст, и температура меняет его на глазах"
sources:
  - "Bridle, J. S. (1989). [Training stochastic model recognition algorithms as networks can lead to maximum mutual information estimation of parameters](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). NeurIPS."
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
near: [greedy-decoding, nucleus-sampling, perplexity, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-softmax.png
og_image_alt: Softmax и температура, как языковая модель выбирает слово
last_modified_at: 2026-12-29
---

{% include glossary/softmax.liquid %}

## Формула

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}$$

Здесь $$p_j$$ — вероятность токена номер $$j$$, $$z_j$$ — его оценка, а $$\tau$$ — температура. Сумма идёт по всем токенам $$k$$ из словаря. При $$\tau = 1$$ вероятности остаются такими, какими их выучила модель. При $$\tau \to 0$$ всё достаётся токену с самой высокой оценкой, и получается жадное декодирование. Чем температура выше, тем ближе друг к другу все шансы. Вывод ниже показывает четыре самых вероятных слова после «Every morning I drink a cup of» при трёх температурах.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = tokenizer("Every morning I drink a cup of", return_tensors="pt")
with torch.no_grad():
    scores = model(**prompt).logits[0, -1]

for temperature in (0.5, 1.0, 1.5):
    chances = torch.softmax(scores / temperature, dim=0)
    best = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*chances.topk(4))]
    print(temperature, *best)
```

<pre class="gl-out" markdown="0"><code>0.5 coffee 84% tea 15% water 1% milk 0%
1.0 coffee 47% tea 19% water 5% milk 2%
1.5 coffee 9% tea 5% water 2% milk 1%</code></pre>

## Чем отличается top-p

Температура перекраивает все вероятности сразу, а top-p отрезает хвост, то есть длинный список маловероятных токенов. Токены берут по порядку, от самого вероятного, пока вместе они не наберут, скажем, 90 %, и выбирают только среди них. При температуре 1 после фразы «Every morning I drink a cup of» таких токенов 149, при температуре 2 их уже 15 397.

| | Температура | Top-p |
|---|---|---|
| Что делает | сближает или разводит все вероятности | отбрасывает маловероятные токены |
| Когда ничего не меняет | при 1 | при 1 |
| Когда близка к нулю | остаётся один токен | остаётся один токен |

Хвост опасен тем, что он длинный. Каждый токен в нём почти невозможен, но их десятки тысяч, и вместе они набирают заметный вес. Одного такого токена хватит, чтобы увести в сторону всё предложение.

## Откуда взялось название

Формулу знали задолго до нейросетей. По ней в девятнадцатом веке Людвиг Больцман описал, как частицы газа делят между собой энергию, и температура там самая настоящая. Имя softmax ей дал Джон Брайдл в 1989 году. Soft значит «мягкий». Обычный максимум отдаёт победителю всё, а мягкий оставляет что-то и остальным.
