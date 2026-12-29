---
layout: term
permalink: /ru/glossary/kv-cache/
term: kv-cache
title: KV-кэш
aka: KV cache, кэш ключей и значений
seo_title: KV-кэш в языковых моделях, как он работает и сколько весит
seo_description: "Что такое KV-кэш и почему без него модель пишет вчетверо медленнее. Формула памяти, замер на GPT-2, приёмы, которые его уменьшают, и картинка по шагам."
answer: KV-кэш хранит ключи и значения уже прочитанных токенов, то есть слов и кусочков слов. Ключ и значение — это два вектора, которые внимание вычисляет для каждого токена, чтобы следующие могли брать у него нужное. Поэтому на каждом шаге модель считает один новый токен, а всё прежнее берёт из памяти. Расплачивается она за это видеопамятью.
play:
  words: [Жила, была, одна, модель, и, много, писала, "…"]
  without: Без кэша
  with: С кэшем
  step: Шаг
  counted: Посчитано токенов
  kept: Лежит в памяти
  long: На ответ в 1000 токенов
  note: Каждая строка — один шаг письма. Фиолетовые клетки модель считает, серые достаёт из памяти.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Память, скорость и всё, что придумали вокруг кэша"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "Как кэш уменьшают вчетверо и ещё сильнее"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Levskaya, A., Heek, J., Xiao, K., Agrawal, S., & Dean, J. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv."
near: [causal-mask, grouped-query-attention, latent-attention, prefill]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-kv-cache.png
og_image_alt: KV-кэш в языковых моделях, как он работает и сколько весит
last_modified_at: 2026-12-29
---

{% include glossary/kv-cache.liquid %}

## Сколько времени он экономит

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Once upon a time", return_tensors="pt")

answers = []
for cache in (True, False):
    start = time.time()
    answers.append(model.generate(**prompt, max_new_tokens=400, min_new_tokens=400,
                                  do_sample=False, use_cache=cache, pad_token_id=50256))
    print(f"use_cache={cache}: {time.time() - start:.1f} s")
print("same text:", torch.equal(*answers))
```

<pre class="gl-out" markdown="0"><code>use_cache=True: 9.4 s
use_cache=False: 39.7 s
same text: True</code></pre>

Ответ вышел тем же до последнего токена, только вчетверо быстрее. На видеокарте T4 модель Qwen2.5 на полтора миллиарда параметров пишет 1024 токена за 38 секунд с кэшем и за 160 без него. Чем длиннее ответ, тем больше разрыв.

## Сколько он весит

$$\text{байт на токен} = 2 \cdot L \cdot H_{kv} \cdot d_{\text{head}} \cdot b$$

Двойка здесь за ключи и значения, $$L$$ — число слоёв, $$H_{kv}$$ — число [голов внимания](/glossary/multi-head-attention/), у которых есть свои [ключи и значения](/glossary/query-key-value/), $$d_{\text{head}}$$ — сколько чисел в одном таком ключе или значении, $$b$$ — байты на одно число. У Llama 3.1 70B выходит $$2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327\,680$$ байт, то есть 320 КиБ на каждый токен. Разговор на 128 тысяч токенов займёт 40 ГиБ, половину памяти видеокарты H100. Другие модели можно посчитать в [калькуляторе KV-кэша](/tools/kv-cache-calculator/).

## Как его уменьшают

| Приём | В чём он состоит |
|---|---|
| [Внимание с группами запросов](/glossary/grouped-query-attention/), GQA | несколько голов делят общие ключи и значения |
| [Латентное внимание](/glossary/latent-attention/), MLA | на токен хранится один сжатый вектор, ключи и значения получают из него |
| [Скользящее окно](/glossary/sliding-window-attention/) | дальние токены забываются |
| Квантование | на каждое число уходит меньше байт |

## Почему прошлое не нужно пересчитывать

Всё держится на [каузальной маске](/glossary/causal-mask/). Ранний токен не видит поздних, поэтому его ключ и значение не зависят от того, что напишут дальше. В BERT, модели, которая читает текст сразу в обе стороны, каждый токен смотрит на все остальные, и там этот приём не сработает: новое слово изменило бы и всё прежнее.
