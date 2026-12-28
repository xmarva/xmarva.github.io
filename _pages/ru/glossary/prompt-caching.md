---
layout: term
permalink: /ru/glossary/prompt-caching/
term: prompt-caching
title: Кэширование промпта
aka: Prompt caching, prefix caching, кэш префикса
seo_title: Prompt caching, почему повторный запрос вдесятеро дешевле
seo_description: "Как работает prompt caching, почему изменённая строчка в начале обнуляет всё и в каком порядке складывать запрос. Картинка со счётом и код."
answer: Если два запроса начинаются одинаково, общее начало можно посчитать один раз. Во второй раз его берут из памяти, и это быстрее и дешевле. Стоит изменить одну букву, и всё, что после неё, считают заново.
play:
  parts:
    - { name: Инструменты, about: 3000 токенов, tokens: 3000 }
    - { name: Инструкции, about: 2000 токенов, tokens: 2000 }
    - { name: Документы, about: 40 000 токенов, tokens: 40000 }
    - { name: Переписка, about: 5000 токенов, tokens: 5000 }
    - { name: Новый вопрос, about: 200 токенов, tokens: 200 }
  kept: из кэша
  changed: изменилось
  after: считать заново
  read: Из кэша
  anew: Заново
  price: От цены без кэша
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
last_modified_at: 2026-12-28
---

{% include glossary/prompt-caching.liquid %}

## Почему всё решает начало

Модель читает слева направо, и ключи со значениями каждого токена зависят только от того, что стояло до него. Значит, их можно сохранить и взять снова, пока начало совпадает до последнего знака. Это тот же KV-кэш, только он пережил один запрос и пригодился следующему.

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

Одна запись дороже обычного чтения, поэтому ради единственного запроса кэшировать невыгодно. Уже второй всё окупает, а сотня обходится почти в девять раз дешевле.

## Как складывать запрос

1. Сначала то, что не меняется никогда, инструменты и инструкции.
2. Потом документы.
3. Потом переписку, которая только растёт.
4. В самом конце вопрос.

Чаще всего кэш губит дата в первой строчке. С ней каждый запрос начинается по-новому, и сохранённое пропадает. То же случается, когда инструменты каждый раз идут в другом порядке.

## Где это есть

| Где | Как включить | Сколько живёт |
|---|---|---|
| API Claude | пометить место в запросе или включить автоматически | 5 минут или час |
| vLLM | включено само | пока хватает памяти |
