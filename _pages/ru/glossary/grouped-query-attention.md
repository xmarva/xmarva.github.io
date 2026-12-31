---
layout: term
permalink: /ru/glossary/grouped-query-attention/
term: grouped-query-attention
title: "Внимание с группами запросов"
aka: "Grouped-query attention, GQA, и его крайний случай, multi-query attention (MQA)"
seo_title: "Grouped-query attention (GQA), сколько памяти он экономит"
seo_description: "Как несколько голов внимания пользуются общими ключами и значениями, сколько гигабайт это экономит в Llama 3.1 и почему готовую модель нельзя просто переделать."
answer: "Внимание с группами запросов — это внимание, в котором несколько голов пользуются общими записями о тексте. Голова — это один из параллельных взглядов модели на текст, и обычно каждая хранит о прочитанных словах свои записи, ключи и значения. С общими записями модели нужно в несколько раз меньше памяти, когда она пишет, а качество почти не меняется."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Внимание с группами запросов в коде и что выбрали десять современных моделей"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "Сколько памяти занимает KV-кэш и как его уменьшают"
sources:
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
near: [kv-cache, latent-attention, multi-head-attention, sliding-window-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-grouped-query-attention.png
og_image_alt: "Grouped-query attention (GQA), сколько памяти он экономит"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/grouped-query-attention.liquid %}

## Зачем головам общий каталог

В архиве работают 64 исследователя, и у каждого свой каталог одних и тех же коробок. Каталоги занимают больше места, чем сами коробки. Выдайте один каталог на восьмерых, и места понадобится в восемь раз меньше, а вопросы у каждого останутся свои.

Исследователи здесь — это [головы внимания](/glossary/multi-head-attention/), каталог — [ключи и значения](/glossary/query-key-value/), то есть записи о том, как найти слово и что оно передаёт. Вопросы называются запросами, и у каждой головы они по-прежнему свои. Головы, которые ходят в один каталог, составляют группу, отсюда и название.

Каталоги прочитанного текста модель держит в памяти, в [KV-кэше](/glossary/kv-cache/). Посчитаем, насколько он худеет в настоящих моделях.

```python
import json
from huggingface_hub import hf_hub_download

def gigabytes(model, tokens=128_000):
    c = json.load(open(hf_hub_download(model, "config.json")))
    heads, shared = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    size = c.get("head_dim") or c["hidden_size"] // heads
    cache = lambda kv: 2 * c["num_hidden_layers"] * kv * size * 2 * tokens / 1e9   # 2 bytes a number
    return heads, shared, round(cache(shared), 1), round(cache(heads), 1)

for model in ("unsloth/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-70B", "Qwen/Qwen3-0.6B"):
    print(model.split("/")[1], *gigabytes(model))
```

<pre class="gl-out" markdown="0"><code>Meta-Llama-3.1-8B 32 8 16.8 67.1
Meta-Llama-3.1-70B 64 8 41.9 335.5
Qwen3-0.6B 16 8 14.7 29.4</code></pre>

В каждой строке стоят название модели, число голов, число наборов ключей и значений, размер кэша в гигабайтах на 128 000 токенов (слов или кусочков слов) и размер, который был бы у него с отдельным набором на каждую голову. У модели на 70 миллиардов параметров выходит 42 ГБ вместо 336. И это память на один-единственный разговор.

## Почему модель ещё и быстрее пишет

Ради каждого нового токена модель заново читает весь кэш. Вычислений в этот момент мало, поэтому видеокарта большую часть времени ждёт, пока данные придут из памяти. Чем меньше кэш, тем короче ожидание и тем быстрее появляется ответ.

## Группы запросов в PyTorch

```python
import torch
import torch.nn.functional as F

q = torch.randn(1, 8, 5, 16)              # eight heads with questions
k = torch.randn(1, 2, 5, 16)              # two sets of keys for all of them
v = torch.randn(1, 2, 5, 16)

group = q.shape[1] // k.shape[1]          # four heads read one set
ours = F.scaled_dot_product_attention(q, k.repeat_interleave(group, dim=1),
                                      v.repeat_interleave(group, dim=1), is_causal=True)
theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print(ours.shape, torch.allclose(ours, theirs, atol=1e-6))
```

<pre class="gl-out" markdown="0"><code>torch.Size([1, 8, 5, 16]) True</code></pre>

Здесь восемь голов и два набора ключей и значений. В первом вычислении каждый набор копируют для четырёх голов, которые им пользуются, а второе, с `enable_gqa=True`, справляется без копий. `True` в конце вывода означает, что результаты совпали. Перед ним стоит размер результата: один текст, восемь голов, пять токенов и по шестнадцать чисел на каждый.

## Почему не один набор на всех

С этого и начали. В 2019 году Ноам Шазир оставил один набор на все головы и назвал это multi-query attention, или MQA. Кэш стал самым маленьким из возможных, но качество немного снизилось. В 2023 году Джошуа Эйнсли с коллегами из Google попробовали середину и сравнили три варианта языковой модели T5.

| Наборов ключей и значений | Средняя оценка | Секунд на пример |
|---|---|---|
| по одному на голову | 47,2 | 1,51 |
| восемь | 47,1 | 0,28 |
| один на всех | 46,6 | 0,24 |

Оценка здесь — среднее по нескольким задачам, среди которых пересказ, перевод и ответы на вопросы, и чем она выше, тем лучше. С восемью наборами модель по скорости стоит рядом с третьей строкой, а по качеству рядом с первой. Поэтому в большинстве открытых языковых моделей теперь выбирают что-то среднее.

## Можно ли переделать готовую модель?

Просто слить каталоги не выйдет. В [уроке о современных языковых моделях](/blog/2026/transformer-architectures-06-modern/) мы взяли готовую GPT-2, разбили её головы на пары и заменили ключи и значения каждой пары их средним. Модель почти перестала понимать текст. Её [перплексия](/glossary/perplexity/), то есть мера того, насколько плохо модель предсказывает текст, выросла с 33 до 728. Головы в паре ищут разное, и среднее их ключей не подходит ни одной.

Эйнсли с коллегами тоже начинали с усреднения, но потом продолжали обучать модель, потратив ещё 5 % от исходного объёма вычислений, и качество вернулось. Создатели Llama 3, Mistral и Qwen поступают проще и с самого начала обучают модели с группами.
