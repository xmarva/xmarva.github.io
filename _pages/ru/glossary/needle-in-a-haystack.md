---
layout: term
permalink: /ru/glossary/needle-in-a-haystack/
term: needle-in-a-haystack
title: "Иголка в стоге сена"
aka: "Needle in a haystack, NIAH"
seo_title: "Иголка в стоге сена, проверка ИИ на длинных текстах"
seo_description: "В тесте «иголка в стоге сена» одну фразу прячут в длинном тексте и спрашивают о ней модель. Что показывает этот тест и почему он слишком лёгкий, с кодом."
answer: "«Иголка в стоге сена» — это тест, который показывает, может ли языковая модель найти одну фразу в очень длинном тексте. В книгу вставляют постороннюю фразу, например «Анна поедет в Рим», и спрашивают модель, куда поедет Анна. Тест повторяют с книгами разной длины и ставят фразу в разные места. Так видно, сколько текста модель действительно учитывает. Если она прошла тест, это ещё не значит, что она хорошо понимает длинные документы."
draw:
  label: "Доля верных ответов GPT-2 в тексте из 800 токенов. Вопрос теми же словами 100 %, три похожие записки 69 %, вопрос другими словами 44 %."
  rows:
    - { name: "те же слова", width: 100, text: "100 %" }
    - { name: "три записки", width: 69, text: "69 %", rest: true }
    - { name: "другие слова", width: 44, text: "44 %", rest: true }
  note: "Маленькая модель GPT-2 ищет спрятанную фразу среди 800 токенов, то есть слов и кусочков слов. Когда вопрос повторяет её слова, модель находит её всегда. Если вопрос задан другими словами или в тексте три похожие записки о разных людях, верных ответов намного меньше."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Как Qwen3 ищет спрятанную фразу в целой книге"
sources:
  - "Kamradt, G. (2023). [Needle in a haystack, code and results](https://github.com/gkamradt/LLMTest_NeedleInAHaystack). GitHub."
  - "Hsieh, C.-P., Sun, S., Kriman, S., et al. (2024). [RULER: what’s the real context size of your long-context language models?](https://arxiv.org/abs/2404.06654). COLM."
near: [context-window, context-engineering, yarn, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-needle-in-a-haystack.png
og_image_alt: "Иголка в стоге сена, проверка ИИ на длинных текстах"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Зачем понадобился такой тест

Создатели моделей сообщают, что их [контекстное окно](/glossary/context-window/) вмещает сто тысяч или миллион токенов, то есть слов и кусочков слов. Столько текста можно положить в запрос. Но из этого не следует, что модель учтёт его весь.

В 2023 году разработчик Грег Камрадт спрятал фразу о сэндвиче в Сан-Франциско в длинном сборнике эссе и спросил о ней известные модели. Результаты нарисовали таблицей, где по одной стороне длина текста, а по другой место фразы. Модели находили её в коротких текстах, а в длинных пропускали, если она стояла в неудачном месте. С тех пор создатели моделей часто показывают такую таблицу.

## Небольшая проверка

Возьмём GPT-2, маленькую модель 2019 года, и спрячем записку о поездке в справочнике по языку Python. В записке сказано, что Анна поедет в один из восьми городов. Проверим тремя способами.

1. Вопрос повторяет слова записки, *Anna will go to…*, «Анна поедет в…».
2. Вопрос задан другими словами, *which city is Anna planning to visit?*, «какой город собирается посетить Анна?».
3. Записок три, об Анне, Петере и Марии, у каждого свой город, а вопрос снова об Анне.

```python
import torch
from pydoc_data.topics import topics                      # the manual that comes with Python, our hay
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
encode = lambda text: tokenizer(text).input_ids
hay = encode("\n".join(topics.values())[:60000])
cities = [" Paris", " London", " Berlin", " Rome", " Moscow", " Tokyo", " Boston", " Chicago"]
ids = torch.tensor([encode(c)[0] for c in cities])

def found(length, people, question):
    right = 0
    for t in range(32):
        text = hay[t * 200:][:length]
        notes = [encode(f"\n{name} will go to{cities[(t + 3 * i) % 8]}.\n") for i, name in enumerate(people)]
        places = [(t * 97 + i * length // len(people)) % length for i in range(len(people))]
        for place, note in sorted(zip(places, notes), reverse=True):        # hide the notes from the end to the start
            text = text[:place] + note + text[place:]
        with torch.no_grad():
            answer = model(torch.tensor([text + encode(question)])).logits[0, -1, ids].argmax().item()
        right += answer == t % 8                                            # we ask about the first person
    return right / 32

same, other = "\nAnna will go to", "\nQuestion: which city is Anna planning to visit? Answer:"
print("length of the text     same words   other words   three notes")
for length in (100, 800):
    print(f"{length:9} tokens {found(length, ['Anna'], same):13.0%}{found(length, ['Anna'], other):14.0%}"
          f"{found(length, ['Anna', 'Peter', 'Maria'], same):14.0%}")
```

<pre class="gl-out" markdown="0"><code>length of the text     same words   other words   three notes
      100 tokens          100%           94%           50%
      800 tokens          100%           44%           69%</code></pre>

Каждое число посчитано по 32 попыткам с разными местами записки. Ответом мы считаем тот из восьми городов, который модель ставит выше остальных, поэтому наугад она угадывала бы в 12–13 % случаев. В первом столбце длина текста (*length of the text*). С теми же словами (*same words*) модель находит иголку всегда, и среди 100 токенов, и среди 800. Ей достаточно найти такое же начало и списать продолжение.

С другими словами (*other words*) она справляется с коротким текстом в 94 % случаев, а с длинным только в 44 %. Среди трёх записок (*three notes*) она часто путает людей, верных ответов 50 и 69 %. В коротком тексте их меньше, возможно, потому что записки там стоят почти рядом. Если бы она наугад выбирала один из трёх городов, их было бы 33 %.

## Чего тест не показывает

Обычная иголка легка по двум причинам. Она не похожа на текст вокруг, и вопрос повторяет её слова. В жизни иначе. В договоре десять похожих пунктов, и об одном из них вы спрашиваете своими словами.

Поэтому появились тесты труднее. В RULER от NVIDIA прячут несколько иголок, добавляют ложные и дают задачи, где нужно соединить много мест текста. Авторы проверили 17 моделей. Почти все хорошо искали простую иголку, но в трудных задачах отвечали тем хуже, чем длиннее был текст.

В нашем уроке Qwen3-4B, модель, обученная на текстах до 32 тысяч токенов, нашла иголку во всех местах при длине до 48 тысяч. При 64 тысячах она находила её только ближе к концу.

## Как проверить на своём примере

Возьмите настоящий документ и вставьте в него пять-шесть фактов, похожих на остальные. Спросите о них своими словами, поставив каждый в начало, в середину и в конец. Если модель их пропускает, давайте ей меньше текста, только те части, которые относятся к вопросу. Так работает [RAG](/glossary/rag/), поиск перед ответом.
