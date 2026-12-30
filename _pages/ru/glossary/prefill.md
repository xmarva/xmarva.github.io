---
layout: term
permalink: /ru/glossary/prefill/
term: prefill
title: "Prefill"
aka: "Обработка промпта, фаза prefill"
seo_title: "Prefill, что делает языковая модель до первого слова"
seo_description: "Prefill — это этап, когда языковая модель читает весь запрос, прежде чем писать. Почему это быстро и почему длинный запрос заставляет ждать, замеры на Python."
answer: "Prefill — это первый этап работы языковой модели над запросом. Модель читает весь промпт, то есть текст запроса, и сохраняет числа, которые понадобятся для ответа. Только после этого появляется первое слово. Все слова запроса обрабатываются одновременно, поэтому чтение идёт намного быстрее, чем письмо. Но чем длиннее запрос, тем дольше приходится ждать первого слова."
draw:
  label: "Время чтения 400 токенов. Все вместе 0,20 секунды, по одному 7,23 секунды."
  rows:
    - { name: "все вместе", width: 3, text: "0,20 с" }
    - { name: "по одному", width: 100, text: "7,23 с", rest: true }
  note: "Сколько времени небольшая языковая модель GPT-2 на обычном компьютере читала текст из 400 токенов, то есть слов и кусочков слов. Сначала все одновременно, потом один за другим."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Два этапа одного запроса и почему сервер обращается с ними по-разному"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., et al. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Zhong, Y., Liu, S., Chen, J., et al. (2024). [DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving](https://arxiv.org/abs/2401.09670). OSDI."
near: [kv-cache, time-to-first-token, speculative-decoding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-prefill.png
og_image_alt: "Prefill, что делает языковая модель до первого слова"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Два этапа одного ответа

Вы отправили языковой модели длинный документ и попросили кратко его пересказать. Сначала какое-то время ничего не происходит, а потом слова появляются одно за другим. Это два разных этапа.

На первом, prefill, модель читает документ. На втором, который называют декодированием, она пишет ответ [токен](/glossary/token/) за токеном. Токен — это слово или кусочек слова.

На втором этапе обработать токены вместе нельзя. Каждый новый зависит от предыдущего, а тот неизвестен, пока не написан. На первом этапе весь текст уже есть, поэтому ждать нечего.

## Сколько времени это экономит

Измерим. GPT-2, небольшая языковая модель 2019 года, читает кусок справочника языка Python, сначала целиком, а потом по одному токену, как при письме.

```python
import time
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = tokenizer("\n".join(topics.values())[:20000], return_tensors="pt").input_ids

def seconds(work):  # the best of two tries
    times = []
    for _ in range(2):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)

@torch.no_grad()
def together(ids):
    gpt2(ids, use_cache=True)

@torch.no_grad()
def one_by_one(ids):
    cache = None
    for i in range(ids.shape[1]):
        cache = gpt2(ids[:, i:i + 1], past_key_values=cache, use_cache=True).past_key_values

together(text[:, :50])  # to warm up
for length in (50, 150, 400):
    ids = text[:, :length]
    a, b = seconds(lambda: together(ids)), seconds(lambda: one_by_one(ids))
    print(f"{length:3} tokens   all together {a:5.2f} s   one by one {b:5.2f} s")
```

<pre class="gl-out" markdown="0"><code> 50 tokens   all together  0.06 s   one by one  0.85 s
150 tokens   all together  0.09 s   one by one  2.62 s
400 tokens   all together  0.20 s   one by one  7.23 s</code></pre>

В каждой строке длина текста (*tokens*), время чтения целиком (*all together*) и по одному (*one by one*) в секундах. Для 400 токенов разница в 36 раз. Вычисления в обоих случаях одни и те же. Но на множестве мелких порций процессор простаивает больше, чем на одной большой, а видеокарта рассчитана как раз на большие, и там разница обычно ещё сильнее.

Видно и то, что 400 токенов читаются дольше, чем 50. Для запроса длиной с книгу ожидание заметно даже на мощном сервере.

## Что остаётся после prefill

Для каждого токена запроса модель сохраняет по два списка чисел в каждом своём [слое](/glossary/feed-forward/), то есть этапе обработки. Их называют ключами и значениями, а само хранилище — [KV-кэшем](/glossary/kv-cache/). Когда модель пишет ответ, она смотрит на запрос через это хранилище и заново текст не читает.

Эти числа можно сохранять и между запросами. Если тысяча вопросов начинается с одной и той же инструкции, прочитать её достаточно один раз. Это называют кэшированием промпта, с ним повторяющийся текст стоит дешевле, а ответ начинается раньше.

## Зачем об этом знать

**Чтобы меньше ждать.** Время до первого слова состоит в основном из prefill и ожидания в очереди. Если ваш сервис отвечает медленно, посмотрите сначала на длину запроса.

**Чтобы понимать цену.** Токен запроса обычно дешевле токена ответа, потому что при чтении оборудование загружено лучше.

**Чтобы настроить сервер.** Пока модель читает чей-то длинный документ, ответы другим людям могут замирать. Поэтому длинные запросы режут на части и читают их между шагами письма или отдают эти два этапа разным компьютерам.

## Другое значение

Словом *prefill* называют и другую вещь, когда разработчик сам пишет начало ответа за модель. Например, если ответ начат с фигурной скобки, модель, скорее всего, продолжит в формате JSON, обычном способе записывать данные для программ.
