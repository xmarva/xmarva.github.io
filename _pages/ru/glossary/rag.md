---
layout: term
permalink: /ru/glossary/rag/
term: rag
title: RAG
aka: Retrieval-augmented generation, генерация с дополненным поиском
seo_title: RAG простыми словами, как нейросети дают подсмотреть
seo_description: "Что такое RAG, зачем документы режут на фрагменты и чем он отличается от дообучения. Настоящие ответы GPT-2 с подсказкой и без неё, код на Python."
answer: RAG сначала ищет нужный текст, потом кладёт его в запрос и только тогда просит модель ответить. Она отвечает по бумажке, как человек, которому разрешили пользоваться справочником.
play:
  asks: [Философ, Город, Урок]
  alone: По памяти
  found: С отрывком
  note: Пять самых вероятных следующих слов, их дала GPT-2 на 124 млн параметров. Отрывок положили перед фразой, и больше ничего не изменилось. Она считает слова по обрывкам, поэтому Searle у неё начинается с Sear.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Поиск по 64 183 статьям, от BM25 до нейросетей, которые понимают смысл"
sources:
  - "Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401). NeurIPS."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
near: [bm25, hnsw, reranking, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-rag.png
og_image_alt: RAG простыми словами, как нейросети дают подсмотреть
last_modified_at: 2026-12-28
---

{% include glossary/rag.liquid %}

## Как это работает

Память у модели закончилась вместе с обучением. Она не знает, что случилось потом, и не видела ваших документов. Переучивать её ради каждого нового файла дорого, а подложить нужную страницу перед вопросом стоит нескольких тысяч токенов.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

notes = [
    "The Chinese room argument was published by John Searle, a philosopher from Berkeley.",
    "Tit for Tat won Axelrod's tournament. It was the shortest program of all and came from Toronto.",
    "The search engine of lesson 3 reads 64,183 abstracts of papers about language.",
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def find(question):                       # the note that shares the most words with the question
    words = set(question.lower().split())
    return max(notes, key=lambda note: len(words & set(note.lower().split())))

def answer(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=2, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:])

question = "The Chinese room argument was invented by a philosopher named John"
print("from memory:", answer(question))
print("with a note:", answer(find(question) + "\n" + question))
```

<pre class="gl-out" markdown="0"><code>from memory: Stuart Mill
with a note: Searle</code></pre>

По памяти маленькая GPT-2 решила, что китайскую комнату придумал Джон Стюарт Милль. С запиской она называет Сёрла с вероятностью 98,9 %.

## Нарезка на фрагменты {#chunking}

Целую книгу в запрос не положишь, поэтому документы заранее режут на куски и ищут среди них. Слишком мелкий кусок теряет смысл, потому что «он» остался в одном, а его имя в другом. Слишком крупный тонет в лишнем. Обычно режут по абзацам или по нескольку сотен токенов, и соседние куски чуть заходят друг на друга.

## RAG или дообучение

| | RAG | Дообучение |
|---|---|---|
| Что меняется | запрос | веса модели |
| Новый документ | добавили в индекс, и готово | надо учить заново |
| Откуда ответ | можно показать страницу | источник не покажешь |
| Чему учит | фактам | манере, формату, навыку |

Если поиск принёс не ту страницу, модель уверенно ответит по ней. Поэтому сначала измеряют поиск, а уже потом сам ответ.
