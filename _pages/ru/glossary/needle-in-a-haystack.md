---
layout: term
permalink: /ru/glossary/needle-in-a-haystack/
term: needle-in-a-haystack
title: "Иголка в стоге сена"
aka: "Needle in a haystack, NIAH"
seo_title: "Иголка в стоге сена, проверка ИИ на длинных текстах"
seo_description: "В тесте «иголка в стоге сена» одну фразу прячут в длинном тексте и спрашивают о ней модель. Что показывает этот тест и почему он слишком лёгкий, с кодом."
answer: "«Иголка в стоге сена» — это тест, который показывает, может ли языковая модель найти одну фразу в очень длинном тексте. В книгу вставляют постороннюю фразу, например «Анна поедет в Рим», и спрашивают модель, куда поедет Анна. Меняя длину книги и место фразы, узнают, сколько текста модель действительно учитывает. Найти фразу легче, чем понять документ, поэтому пройденный тест обещает немного."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Как Qwen3 ищет спрятанную фразу в целой книге"
sources:
  - "Kamradt, G. (2023). [Needle in a haystack, code and results](https://github.com/gkamradt/LLMTest_NeedleInAHaystack). GitHub."
  - "Hsieh, C.-P., Sun, S., Kriman, S., et al. (2024). [RULER: what’s the real context size of your long-context language models?](https://arxiv.org/abs/2404.06654). COLM."
near: [context-window, context-engineering, yarn, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-needle-in-a-haystack.png
og_image_alt: "Иголка в стоге сена, проверка ИИ на длинных текстах"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/needle-in-a-haystack.liquid %}

## Зачем понадобился такой тест

Создатели моделей сообщают, что их [контекстное окно](/glossary/context-window/) вмещает сто тысяч или миллион токенов, то есть слов и кусочков слов. Столько текста можно положить в запрос. Учтёт ли модель его весь, по этому числу не видно.

В 2023 году разработчик Грег Камрадт это проверил. Он спрятал фразу о сэндвиче в Сан-Франциско в длинном сборнике эссе и спросил о ней известные модели. В коротких текстах они её находили, а в длинных пропускали, если она стояла в неудачном месте. Результаты нарисовали таблицей, где по одной стороне длина текста, а по другой место фразы, и с тех пор создатели моделей часто показывают такую таблицу сами.

## Найдёт ли иголку GPT-2

Возьмём GPT-2, маленькую модель 2019 года. Стогом будет справочник по языку Python, а иголкой записка о том, что Анна поедет в один из восьми городов. Спросим о ней тремя способами.

1. Вопрос повторяет слова записки, *Anna will go to…*, «Анна поедет в…».
2. Вопрос задан другими словами, *which city is Anna planning to visit?*, «какой город собирается посетить Анна?».
3. Записок три, об Анне, Петере и Марии, у каждого свой город, а вопрос снова об Анне.

Ответом считаем тот из восьми городов, который модель ставит выше остальных. Наугад она угадывала бы в 12–13 % случаев.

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

В первом столбце длина текста (*length of the text*), в остальных доля верных ответов по 32 попыткам с разными местами записки. С теми же словами (*same words*) модель находит иголку всегда, и среди 100 токенов, и среди 800. Понимать ей для этого ничего не нужно, хватает найти такое же начало и списать продолжение.

Когда слова другие (*other words*), списать не выходит. С коротким текстом модель ещё справляется в 94 % случаев, а с длинным только в 44 %.

Среди трёх записок (*three notes*) она часто путает людей, верных ответов 50 и 69 %. Если бы она наугад выбирала один из трёх городов, их было бы 33 %. В коротком тексте ошибок больше, возможно, потому что записки там стоят почти рядом.

## Чего тест не показывает

Обычную иголку найти легко, и причин две. Она не похожа на текст вокруг, и вопрос повторяет её слова. С настоящими документами труднее: в договоре десять похожих пунктов, и об одном из них вы спрашиваете своими словами.

Поэтому появились тесты построже. В RULER от NVIDIA прячут несколько иголок, добавляют ложные и дают задачи, где нужно соединить много мест текста. Авторы проверили 17 моделей. Простую иголку почти все искали хорошо, но в трудных задачах отвечали тем хуже, чем длиннее был текст.

Впрочем, на большой длине теряется и простая иголка. В нашем уроке Qwen3-4B, модель, обученная на текстах до 32 тысяч токенов, нашла её во всех местах при длине до 48 тысяч. При 64 тысячах получалось только ближе к концу.

## Как проверить на своём примере

Возьмите настоящий документ и вставьте в него пять-шесть фактов, похожих на остальные. Каждый поставьте по очереди в начало, в середину и в конец и спрашивайте о нём своими словами. Если модель что-то пропускает, кладите в запрос меньше текста, только те части, которые относятся к вопросу. Так работает [RAG](/glossary/rag/), поиск перед ответом.
