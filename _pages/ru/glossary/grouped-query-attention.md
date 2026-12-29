---
layout: term
permalink: /ru/glossary/grouped-query-attention/
term: grouped-query-attention
title: "Внимание с группами запросов"
aka: "Grouped-query attention, GQA, и его крайний случай, multi-query attention (MQA)"
seo_title: "Grouped-query attention (GQA), сколько памяти он экономит"
seo_description: "Как несколько голов внимания пользуются общими ключами и значениями, сколько гигабайт это экономит в Llama 3.1 и почему готовую модель нельзя просто переделать."
answer: "Внимание в языковой модели состоит из нескольких голов, и обычно у каждой головы свои ключи и значения. Во внимании с группами запросов несколько голов пользуются одним общим набором. Поэтому модели нужно в несколько раз меньше памяти, когда она пишет, а качество почти не меняется."
draw:
  label: "KV-кэш Llama 3.1 70B на 128 000 токенов. 336 ГБ, если у каждой головы свой набор, 42 ГБ с восемью наборами, как в настоящей модели, и 5 ГБ с одним."
  rows:
    - { name: "64 набора", width: 100, text: "336 ГБ" }
    - { name: "8 наборов", width: 12.5, text: "42 ГБ" }
    - { name: "1 набор", width: 1.6, text: "5 ГБ" }
  note: "Ключи и значения всего прочитанного модель хранит в памяти, которая называется KV-кэшем. Полоски показывают, сколько её нужно Llama 3.1 70B на один разговор в 128 000 токенов. В настоящей модели 64 головы и восемь наборов ключей и значений. Две другие полоски показывают, сколько понадобилось бы с отдельным набором на каждую голову и с одним на всех."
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
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Архив, в котором слишком много каталогов

Представьте архив, где работают 64 исследователя и у каждого свой каталог одних и тех же коробок. Каталоги занимают больше места, чем сами коробки. Если каждые восемь человек станут пользоваться одним каталогом, места понадобится в восемь раз меньше, а вопросы у каждого останутся свои.

Исследователи здесь — это [головы внимания](/glossary/multi-head-attention/), каталог — [ключи и значения](/glossary/query-key-value/), а вопросы — запросы. Запросы у каждой головы по-прежнему свои. Запросы голов, которые пользуются одним набором ключей и значений, составляют группу, отсюда и название.

Вот сколько памяти это экономит в настоящих моделях.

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

В каждой строке стоят название модели, число голов, число наборов ключей и значений, размер кэша на 128 000 токенов в гигабайтах и размер, который был бы у него с отдельным набором на каждую голову. У модели на 70 миллиардов параметров выходит 42 ГБ вместо 336. И это память на один-единственный разговор.

## Почему модель ещё и быстрее пишет

Ради каждого нового токена модель заново читает весь [KV-кэш](/glossary/kv-cache/). Вычислений в этот момент мало, поэтому видеокарта большую часть времени ждёт, пока данные придут из памяти. Чем меньше кэш, тем короче ожидание и тем быстрее модель пишет.

## В PyTorch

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

Здесь восемь голов и два набора ключей и значений. В первом вычислении каждый набор копируют для четырёх голов, которые им пользуются. Второе, с `enable_gqa=True`, обходится без копий. В выводе сначала стоит размер результата. Это один текст, восемь голов, пять токенов и по шестнадцать чисел на каждый. `True` в конце означает, что результаты совпали.

## Почему не один набор на всех

С этого и начали. В 2019 году Ноам Шазир оставил один набор на все головы и назвал это multi-query attention, или MQA. Кэш стал самым маленьким из возможных, но качество немного снизилось. В 2023 году Джошуа Эйнсли с коллегами из Google сравнили три варианта языковой модели T5.

| Наборов ключей и значений | Средняя оценка | Секунд на пример |
|---|---|---|
| по одному на голову | 47,2 | 1,51 |
| восемь | 47,1 | 0,28 |
| один на всех | 46,6 | 0,24 |

Оценка здесь — среднее по нескольким задачам, среди которых пересказ, перевод и ответы на вопросы, и чем она выше, тем лучше. С восемью наборами модель почти такая же быстрая, как с одним, а качество у неё почти такое же, как с отдельным набором на каждую голову. Поэтому в большинстве открытых языковых моделей теперь выбирают что-то среднее.

## Можно ли переделать готовую модель

В [уроке о современных языковых моделях](/blog/2026/transformer-architectures-06-modern/) мы взяли готовую GPT-2, разбили её головы на пары и заменили ключи и значения каждой пары их средним. Модель почти перестала понимать текст. Её [перплексия](/glossary/perplexity/), то есть мера того, насколько плохо модель предсказывает текст, выросла с 33 до 728. Головы в паре ищут разное, и среднее их ключей не подходит ни одной.

Эйнсли с коллегами тоже начинали с усреднения, но потом продолжали обучать модель, потратив ещё 5 % от исходного объёма вычислений, и качество вернулось. Создатели Llama 3, Mistral и Qwen поступают проще и с самого начала обучают модели с группами.
