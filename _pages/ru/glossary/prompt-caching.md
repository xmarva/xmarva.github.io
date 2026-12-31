---
layout: term
permalink: /ru/glossary/prompt-caching/
term: prompt-caching
title: Кэширование промпта
aka: Prompt caching, prefix caching, кэш префикса
seo_title: Prompt caching, почему повторный запрос вдесятеро дешевле
seo_description: "Как работает prompt caching, почему изменённая строчка в начале обнуляет всё и в каком порядке складывать запрос. Картинка со счётом и код."
answer: "Кэширование промпта — это способ не обрабатывать одинаковое начало запросов каждый раз заново. Прежде чем ответить, языковая модель обрабатывает весь промпт, то есть текст запроса. Если новый промпт начинается так же, как прежний, результат для общего начала берут из памяти, и это быстрее и дешевле. Но стоит изменить одну букву, и всё, что после неё, считают заново."
play:
  parts:
    - { name: Инструменты, about: 3000 токенов, tokens: 3000 }
    - { name: Инструкции, about: 2000 токенов, tokens: 2000 }
    - { name: Документы, about: 40 000 токенов, tokens: 40000 }
    - { name: Переписка, about: 5000 токенов, tokens: 5000 }
    - { name: Новый вопрос, about: 200 токенов, tokens: 200 }
  kept: из кэша
  changed: изменилось
  after: придётся обработать заново
  read: Из кэша
  anew: Заново
  price: Цена запроса, если без кэша она 100 %
  note: Нажмите на ту часть, которая изменилась. Цены взяты из API Claude, где чтение из кэша стоит 0,1 обычной цены, а запись 1,25.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Откуда берётся KV-кэш и сколько памяти он ест"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "KV-кэш строка за строкой, на настоящих моделях"
sources:
  - "Anthropic. [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Claude API documentation."
  - "vLLM. [Automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)."
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
near: [kv-cache, prefill, time-to-first-token, paged-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-prompt-caching.png
og_image_alt: Prompt caching, почему повторный запрос вдесятеро дешевле
last_modified_at: 2026-12-30
---

{% include glossary/prompt-caching.liquid %}

## Почему всё решает начало

Поправили одну букву, и кажется, что пересчитать нужно тоже одну. Но модель читает слева направо. Для каждого токена, то есть слова или кусочка слова, она вычисляет наборы чисел, которые называют [ключом и значением](/glossary/query-key-value/), и зависят они от этого токена и от всего текста до него. Поэтому сохранённые числа годятся, пока начало совпадает до последнего знака, а после изменённой буквы все они уже другие.

Во время одного ответа модель и так хранит эти числа в [KV-кэше](/glossary/kv-cache/). При кэшировании промпта их сохраняют и для следующих запросов.

## Когда кэш окупается

Записать начало в кэш дороже, чем один раз обработать его без кэша, в нашем примере в 1,25 раза. Чтение оттуда стоит десятую часть обычного. Посчитаем, сколько выйдет, если общее начало занимает 50 000 токенов, вопрос 200, а миллион токенов стоит 5 долларов.

```python
PRICE = 5.00                      # dollars per million input tokens, put your model's price here
WRITE, READ = 1.25, 0.10          # multipliers for writing to the cache and reading from it

def bill(prefix, question, requests, cached):
    if not cached:
        return requests * (prefix + question) * PRICE / 1e6
    return ((prefix * (WRITE + READ * (requests - 1))) + requests * question) * PRICE / 1e6

for requests in (1, 2, 10, 100):
    print(requests, f"${bill(50_000, 200, requests, False):.2f}", f"${bill(50_000, 200, requests, True):.2f}")
```

<pre class="gl-out" markdown="0"><code>1 $0.25 $0.31
2 $0.50 $0.34
10 $2.51 $0.55
100 $25.10 $2.89</code></pre>

В каждой строке число запросов, цена без кэша и цена с кэшем. Ради единственного запроса кэшировать невыгодно. Уже второй всё окупает, а сотня выходит почти в девять раз дешевле.

## В каком порядке складывать запрос

Раз правка портит всё, что стоит после неё, неизменное ставят вперёд.

1. Сначала то, что не меняется никогда: описания [инструментов](/glossary/tool-calling/), которые модель может вызвать, и инструкции.
2. Потом документы.
3. Потом переписку, которая только растёт.
4. В самом конце вопрос.

Чаще всего кэш губит дата в первой строчке. Завтра она сменится, и весь запрос придётся обрабатывать заново. То же случается, когда инструменты каждый раз идут в другом порядке.

## Где включить кэширование

| Где | Как включить | Сколько живёт |
|---|---|---|
| API Claude | пометить место в запросе или включить автоматически | 5 минут или час |
| vLLM, программа для запуска моделей на своём сервере | включено само | пока хватает памяти |
