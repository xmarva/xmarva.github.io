---
layout: term
permalink: /ru/glossary/gpt/
term: gpt
title: "GPT"
aka: "Generative pre-trained transformer"
seo_title: "GPT, что значат эти буквы и как работает модель"
seo_description: "Как расшифровывается GPT, как она угадывает следующее слово, как модели росли от GPT-1 до GPT-3 и чем ChatGPT отличается от GPT. С примерами и кодом."
answer: "GPT — это семейство языковых моделей компании OpenAI, на них работает и ChatGPT. Такая модель угадывает следующее слово или кусочек слова, добавляет его к тексту и угадывает снова. Название расшифровывается как generative pre-trained transformer, «порождающий предобученный трансформер». Модель порождает тексты, заранее обучена на множестве чужих, а трансформером называют вид нейросети, на котором она построена."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2, написанная на PyTorch, и GPT, которая играет в шахматы"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Llama, та же идея с более новыми частями"
sources:
  - "Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "OpenAI (2023). [GPT-4 technical report](https://arxiv.org/abs/2303.08774). arXiv."
  - "OpenAI (2022). [Aligning language models to follow instructions](https://openai.com/index/instruction-following/). OpenAI blog."
near: [decoder, bert, pretraining, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gpt.png
og_image_alt: "GPT, что значат эти буквы и как работает модель"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/gpt.liquid %}

## Как GPT угадывает следующее слово

Текст для неё состоит из [токенов](/glossary/token/), слов и кусочков слов. Все известные ей токены собраны в словаре, у GPT-2 их 50 257, и для любого текста модель даёт каждому из них вероятность. Начнём три фразы и посмотрим, какие четыре продолжения она считает самыми вероятными.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

for text in ("She poured the coffee into a", "Once upon a", "2, 4, 6, 8,"):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, -1].softmax(dim=-1)
    top = chances.topk(4)
    guesses = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*top)]
    print(text, "|", ", ".join(guesses))
```

<pre class="gl-out" markdown="0"><code>She poured the coffee into a |  cup 9%,  glass 8%,  small 8%,  bowl 6%
Once upon a |  time 18%,  certain 8%,  moment 3%,  visit 3%
2, 4, 6, 8, |  9 41%,  10 19%,  11 9%,  12 8%</code></pre>

После черты стоят четыре варианта, и за каждым его вероятность. Скажем, «9 41%» значит, что число 9 получает 41 %.

Фразу *She poured the coffee into a*, «Она налила кофе в…», можно закончить по-разному. Поэтому даже лучшее слово, *cup*, «чашка», получает всего 9 %. *Once upon a* — это начало английских сказок, «жили-были», и модель продолжает его словом *time*.

В третьей строке после 2, 4, 6, 8 человек сказал бы 10, а у GPT-2 на первом месте 9. Она продолжает строку так, как продолжались похожие строки в прочитанных ею текстах, а там после 8, видимо, чаще всего идёт 9.

Чтобы написать целый текст, модель берёт один из вероятных токенов, дописывает его и начинает сначала. Модели, которые работают так, называют [декодерами](/glossary/decoder/).

## Почему хватает одной задачи

Чтобы хорошо угадывать следующее слово, нужно многое знать. «Столица Японии — …» требует факта, «Ключи от шкафа…» — грамматики («лежат», потому что ключей несколько), а детектив не закончить, если не уследил за сюжетом. Модель, которая учится угадывать лучше, попутно усваивает всё это. Отсюда и «предобученный» в названии. Сначала модель учат на множестве любых текстов и только потом приспосабливают к конкретным задачам.

В 2020 году авторы GPT-3 показали, что новую задачу ей можно объяснить и без обучения, несколькими примерами прямо в запросе, тексте, который ей дают. Веса модели, то есть выученные числа, при этом не меняются. В примере авторов запрос состоит из строк вроде `sea otter => loutre de mer` (морская выдра по-английски и по-французски) и заканчивается на `cheese =>`, «сыр». По примерам ясно, что дальше должно стоять французское слово, *fromage*. Это называется [обучением в контексте](/glossary/in-context-learning/).

## Как росли модели GPT

| Модель | Год | Весов | Читает за раз |
|---|---|---|---|
| GPT-1 | 2018 | 117 миллионов | 512 токенов |
| GPT-2 | 2019 | до 1,56 миллиарда | 1024 токена |
| GPT-3 | 2020 | 175 миллиардов | 2048 токенов |
| GPT-4 | 2023 | не раскрыто | 8192 или 32 768 токенов |

Число весов можно вычислить самим. Для этого нужно знать, сколько в модели слоёв, то есть шагов обработки, и какой длины её векторы, списки чисел, которыми описаны токены. Ещё понадобится, сколько токенов в словаре и сколько их модель читает за раз.

```python
def weights(layers, width, vocabulary, context):
    # attention, the feed-forward network and LayerNorm
    layer = 12 * width**2 + 13 * width
    return layers * layer + (vocabulary + context) * width + 2 * width

for name, layers, width, context in (("GPT-2 small", 12, 768, 1024),
                                     ("GPT-2 XL", 48, 1600, 1024),
                                     ("GPT-3", 96, 12288, 2048)):
    print(f"{name:12} {weights(layers, width, 50257, context):15,}")
```

<pre class="gl-out" markdown="0"><code>GPT-2 small      124,439,808
GPT-2 XL       1,557,611,200
GPT-3        174,604,259,328</code></pre>

Длина вектора в программе называется `width`. Почти все веса слоя лежат в шести таблицах, вместе в них 12 раз по `width` в квадрате. Для GPT-3 выходит 174,6 миллиарда, в статье о ней это число округлили до 175.

С GPT-4 такой расчёт не выйдет. Размеры этой и следующих моделей, на которых работает ChatGPT, OpenAI не раскрывает. В отчёте о GPT-4 сказано, что подробностей об архитектуре в нём нет, «включая размер модели». Исключение — gpt-oss, две модели 2025 года, которые может скачать любой, в них 117 и 21 миллиард весов.

## Чем ChatGPT отличается от GPT

GPT-3 только продолжала тексты. В примере OpenAI её просят объяснить шестилетнему ребёнку высадку на Луну, а она пишет ещё несколько таких же просьб, объяснить ему гравитацию и Большой взрыв. Упрекнуть её не в чем, список похожих просьб — тоже естественное продолжение.

ChatGPT, программу для разговора, внутри которой работает GPT, опубликовали 30 ноября 2022 года. Модель для неё дополнительно обучили на примерах хороших ответов и на оценках, которые ответам ставили люди. Это называется [RLHF](/glossary/rlhf/), обучением на отзывах людей. Модель по-прежнему угадывает следующий токен, просто теперь самое вероятное продолжение вопроса — это ответ.

Llama, Qwen и DeepSeek, модели других компаний, работают так же, но название GPT обычно относится к моделям OpenAI.
