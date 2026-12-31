---
layout: term
permalink: /ru/glossary/prefill/
term: prefill
title: "Prefill"
aka: "Обработка промпта, фаза prefill"
seo_title: "Prefill, что делает языковая модель до первого слова"
seo_description: "Prefill — это этап, когда языковая модель читает весь запрос, прежде чем писать. Почему это быстро и почему длинный запрос заставляет ждать, замеры на Python."
answer: "Prefill — это этап, на котором языковая модель читает запрос, прежде чем написать первое слово. Читает она все слова сразу, а пишет по одному, поэтому чтение идёт намного быстрее письма. Прочитанное она сохраняет в виде чисел и к самому запросу больше не возвращается. Чем длиннее запрос, тем дольше вы ждёте первого слова."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Два этапа одного запроса и почему сервер обращается с ними по-разному"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., et al. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Zhong, Y., Liu, S., Chen, J., et al. (2024). [DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving](https://arxiv.org/abs/2401.09670). OSDI."
near: [kv-cache, time-to-first-token, speculative-decoding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-prefill.png
og_image_alt: "Prefill, что делает языковая модель до первого слова"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/prefill.liquid %}

## Почему первое слово приходится ждать

Вы приложили к вопросу длинный документ, отправили и смотрите на пустой экран. Потом появляется первое слово, и дальше текст бежит почти без пауз.

Пауза в начале и есть prefill. Модель читает ваш документ, и пока она его не дочитала, писать ей не о чем. После этого начинается второй этап, декодирование, и ответ появляется [токен](/glossary/token/) за токеном, то есть по слову или по кусочку слова.

Весь запрос уже лежит перед моделью, поэтому его слова можно обработать одновременно. С ответом так не выйдет: каждое следующее слово зависит от предыдущего, а того ещё нет.

## Насколько чтение быстрее письма

Проверим на GPT-2, небольшой языковой модели 2019 года. Она прочтёт кусок справочника по Python двумя способами, целиком и по одному токену, как при письме.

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

В строках длина текста в токенах (*tokens*) и время в секундах: целиком (*all together*) и по одному (*one by one*). На 400 токенах разница в 36 раз, хотя вычисления в обоих случаях одни и те же. Одна большая порция занимает процессор целиком, а на сотнях мелких он больше простаивает. Видеокарты рассчитаны как раз на большие порции, и у них разрыв обычно ещё шире.

И всё же 400 токенов читаются дольше, чем 50, а запрос длиной с книгу заставит подождать даже мощный сервер.

## Что остаётся после prefill

Для каждого токена запроса каждый слой [трансформера](/glossary/transformer/) записывает два списка чисел, ключ и значение. Вместе эти записи называются [KV-кэшем](/glossary/kv-cache/), и пока модель пишет ответ, она заглядывает только в них.

Записи можно не выбрасывать. Если тысяча вопросов начинается с одной и той же инструкции, её достаточно прочитать один раз, а потом брать готовые числа. Это [кэширование промпта](/glossary/prompt-caching/): повторяющееся начало стоит дешевле, и ответ приходит раньше.

## Зачем об этом знать

**Если сервис долго молчит.** Время до первого слова складывается в основном из prefill и очереди. Начните с длины запроса.

**Если вы считаете расходы.** Токен запроса обычно дешевле токена ответа, потому что при чтении оборудование загружено полнее.

**Если вы настраиваете сервер.** Пока модель читает чей-то длинный документ, у остальных ответы могут замереть на полуслове. Поэтому длинные запросы режут на части и читают их между шагами письма или отдают чтение и письмо разным компьютерам.

## Другое значение

Разработчики называют *prefill* и начало ответа, которое они пишут за модель. Откройте ответ фигурной скобкой, и модель, скорее всего, продолжит в формате JSON, обычном способе записывать данные для программ.
