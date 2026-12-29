---
layout: term
permalink: /ru/glossary/nucleus-sampling/
term: nucleus-sampling
title: Сэмплирование top-p
aka: Top-p, nucleus sampling, ядерное сэмплирование
seo_title: Top-p, top-k и min-p, чем они отличаются
seo_description: "Что делает параметр top-p, почему с ним текст живее и чем он отличается от top-k и температуры. Настоящие вероятности GPT-2 и код в несколько строк."
answer: Top-p оставляет самые вероятные слова, пока их общая вероятность не наберёт p, а остальные выбрасывает. Из оставшихся модель тянет жребий. Когда она уверена, выбор сужается до одного слова, когда сомневается, раскрывается на сотни.
play:
  other: все прочие
  kept: Токенов осталось
  cut: Токенов отброшено
  note: Следующее слово по версии GPT-2, в словаре у неё 50 257 токенов. Вероятности оставшихся пересчитаны так, чтобы в сумме снова выходило 100 %. Сравните кофе и Гамлета при одном и том же p.
draw:
  label: "После To be, or not to top-p оставляет одно слово, а top-k пять. После Every morning I drink a cup of top-k отрезает на пятом, а top-p доходит до сто сорок девятого."
  hamlet: "To be, or not to…"
  cup: "…drink a cup of…"
  far: "до 149-го"
  note: "Двенадцать самых вероятных токенов GPT-2 после двух фраз. Top-k отсчитывает пять где угодно. Top-p берёт одно слово там, где всё ясно, и сто сорок девять там, где есть из чего выбрать."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Три способа выбирать слово на одной модели-переводчике, самое вероятное, top-k и top-p"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 с нуля и её разговоры при разных настройках"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
  - "Fan, A., Lewis, M., & Dauphin, Y. (2018). [Hierarchical neural story generation](https://arxiv.org/abs/1805.04833). ACL."
  - "Nguyen, M. N., Baker, A., Neo, C., Roush, A., et al. (2025). [Turning up the heat: min-p sampling for creative and coherent LLM outputs](https://arxiv.org/abs/2407.01082). ICLR."
near: [softmax, greedy-decoding, beam-search, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-nucleus-sampling.png
og_image_alt: Top-p, top-k и min-p, чем они отличаются
last_modified_at: 2026-12-29
---

{% include glossary/nucleus-sampling.liquid %}

## Зачем отрезать хвост

Модель никогда не говорит «нет». После «Every morning I drink a cup of» она раздаёт вероятность всем 50 257 токенам, включая скобку, обрывок чьей-то фамилии и имя политика. Длинный список таких маловероятных токенов называют хвостом. Каждому из них достаются крохи, но их десятки тысяч.

У GPT-2 на этой фразе 6,6 % вероятности лежит у токенов, каждый из которых тянет меньше чем на одну сотую процента. Раз в пятнадцать слов жребий вытащит что-нибудь оттуда. На странице текста такое случится раз двадцать, и модель собьётся с мысли, потому что собственные странности она потом честно продолжает.

## Как это считается

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def top_p(probs, p):
    probs, ids = probs.sort(descending=True)
    keep = probs.cumsum(0) - probs < p      # those before the pile reaches p
    return ids[keep], probs[keep] / probs[keep].sum()

for text in ("Every morning I drink a cup of", "To be, or not to"):
    logits = model(**tokenizer(text, return_tensors="pt")).logits[0, -1]
    for p in (0.5, 0.9, 0.95):
        ids, shares = top_p(logits.softmax(-1), p)
        best = tokenizer.decode(ids[0]).strip()
        print(f"{text}… p={p}: keeps {len(ids)}, “{best}” {shares[0]:.0%}")

story = "The old lighthouse keeper opened the door and"
prompt = tokenizer(story, return_tensors="pt")
for p in (1.0, 0.9, 0.5):
    torch.manual_seed(1)
    out = model.generate(**prompt, do_sample=True, top_k=0, top_p=p,
                         max_new_tokens=22, pad_token_id=50256)
    told = tokenizer.decode(out[0, prompt.input_ids.shape[1]:])
    print(f"p={p}", told.replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>Every morning I drink a cup of… p=0.5: keeps 2, “coffee” 71%
Every morning I drink a cup of… p=0.9: keeps 149, “coffee” 52%
Every morning I drink a cup of… p=0.95: keeps 566, “coffee” 49%
To be, or not to… p=0.5: keeps 1, “be” 100%
To be, or not to… p=0.9: keeps 1, “be” 100%
To be, or not to… p=0.95: keeps 1, “be” 100%
p=1.0 up came Sir Ben, principal London burglar. Even though he'd been teased, the young burglar so
p=0.9 up came Sir Ben, and Joseph Renaddal, with trembling fingers, and began to add his credentials to
p=0.5 gave a loud scream. "This is the lighthouse," the man said, as the lighthouse keeper put</code></pre>

Слова выстраивают от самого вероятного к наименее вероятному и складывают их вероятности, пока сумма не дойдёт до $$p$$. После «To be, or not to» хватает одного слова, потому что у *be* вероятность 96 %. В выводе у него 100 %, потому что вероятности оставшихся слов пересчитаны заново. После фразы про утреннюю чашку при $$p = 0{,}9$$ остаётся 149 вариантов.

Внизу три продолжения одной фразы, про смотрителя маяка, который открыл дверь. При 1,0 к нему поднимается сэр Бен, главный лондонский взломщик. При 0,9 сэр Бен приводит с собой Джозефа Ренаддала с дрожащими пальцами. При 0,5 страсти утихают: крик, а потом некто сообщает, что это маяк. Какой рассказ лучше, решать вам.

## Чем он отличается от соседей

{% include glossary/nucleus-sampling-cut.liquid %}

| Параметр | Что оставляет | Когда подводит |
|---|---|---|
| Температура | все слова, но меняет разрыв между их вероятностями | когда она высокая, маловероятные слова выпадают чаще |
| Top-k | ровно k самых вероятных слов | при k = 50 после «To be, or not to» оставляет 49 лишних слов |
| Top-p | столько, чтобы набрать p | при высокой температуре пускает слишком многих |
| Min-p | слова, чья вероятность не слишком меньше, чем у самого вероятного | параметр новый, есть не везде |

Крутить обычно советуют что-то одно, [температуру](/glossary/softmax/) или top-p. Если двигать обе ручки, трудно понять, какая из них испортила текст.

## Что ставить

- **Код, извлечение данных, ответы по документам.** Низкая температура, top-p можно не трогать.
- **Обычный разговор.** От 0,9 до 0,95.
- **Стихи и мозговой штурм.** Ближе к единице.

Некоторые [рассуждающие модели](/glossary/test-time-compute/#reasoning-models) эти параметры не принимают вовсе.

## Откуда он взялся

Ари Хольцман с коллегами из Вашингтонского университета заметили странную вещь. Если всегда брать самое вероятное, текст зацикливается и твердит одно и то же. Люди так не пишут, они то и дело выбирают слово, которого модель не ждала. Но и полный произвол даёт бред. Статья 2019 года называется «Любопытный случай вырождения нейросетевого текста», а top-p из неё за пару лет разошёлся почти по всем моделям.
