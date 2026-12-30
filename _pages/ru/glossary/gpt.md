---
layout: term
permalink: /ru/glossary/gpt/
term: gpt
title: "GPT"
aka: "Generative pre-trained transformer"
seo_title: "GPT, что значат эти буквы и как работает модель"
seo_description: "Как расшифровывается GPT, как она угадывает следующее слово, как модели росли от GPT-1 до GPT-3 и чем ChatGPT отличается от GPT. С примерами и кодом."
answer: "GPT — это семейство языковых моделей компании OpenAI. Буквы расшифровываются как generative pre-trained transformer. Generative, «порождающий», значит, что модель пишет тексты. Pre-trained, «предобученный», — что сначала она училась на огромном количестве текстов, и только потом её приспосабливали к конкретным задачам. Transformer, трансформер, — это вид нейросети, на котором она построена. Делает GPT одно. Она угадывает следующее слово или кусочек слова, добавляет его к тексту и угадывает снова."
draw:
  label: "Как GPT-2 продолжает «She poured the coffee into a». Cup 9 %, glass 8 %, small 8 %, bowl 6 %."
  rows:
    - { name: "cup (чашка)", width: 9, text: "9 %" }
    - { name: "glass (стакан)", width: 8, text: "8 %", rest: true }
    - { name: "small (маленький)", width: 8, text: "8 %", rest: true }
    - { name: "bowl (миска)", width: 6, text: "6 %", rest: true }
    - { name: "все другие слова", width: 68, text: "68 %", rest: true }
  note: "Четыре самых вероятных продолжения фразы <em>She poured the coffee into a</em>, «Она налила кофе в…», по мнению GPT-2. Остальные 68 % распределены между тысячами других слов."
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
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Угадать следующее слово

GPT работает с [токенами](/glossary/token/), то есть словами и кусочками слов. Для любого текста она даёт вероятность каждому токену из своего словаря, списка всех известных ей токенов. У GPT-2 их 50 257. Возьмём три начатые фразы и посмотрим на четыре самых вероятных токена для каждой.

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

После черты стоят четыре варианта, и за каждым его вероятность. Скажем, «9 41%» значит, что число 9 получает 41 %.

После *She poured the coffee into a*, «Она налила кофе в…», возможны многие слова, поэтому даже лучшее, *cup*, «чашка», получает всего 9 %. *Once upon a* — это начало английских сказок, «жили-были», и модель продолжает его словом *time*.

Третья строка самая показательная. После 2, 4, 6, 8 человек сказал бы 10, а у GPT-2 на первом месте 9. Она продолжает строку так, как продолжались похожие строки в прочитанных ею текстах, а там после 8, видимо, чаще всего идёт 9.

Чтобы написать целый текст, модель берёт один из вероятных токенов, добавляет его и повторяет вычисление. Модели, которые работают так, называют [декодерами](/glossary/decoder/).

## Почему хватает одной задачи

Чтобы хорошо угадывать следующее слово, нужно многое знать. Для «Столица Японии — …» нужен факт, для «Ключи от шкафа…» нужна грамматика («лежат», потому что ключей несколько), а для конца детектива — понимание сюжета. Модель, которая учится угадывать лучше, попутно усваивает всё это.

В 2020 году авторы GPT-3 показали ещё кое-что. Модель справляется с новой задачей, если увидит несколько примеров в запросе, тексте, который ей дают, и её веса, то есть выученные числа, при этом не меняются. В их примере запрос состоит из нескольких строк вроде `sea otter => loutre de mer` (морская выдра по-английски и по-французски) и заканчивается на `cheese =>`, «сыр». По примерам ясно, что дальше должно стоять французское слово, *fromage*. Это называется [обучением в контексте](/glossary/in-context-learning/).

## Как она росла

| Модель | Год | Весов | Читает за раз |
|---|---|---|---|
| GPT-1 | 2018 | 117 миллионов | 512 токенов |
| GPT-2 | 2019 | до 1,56 миллиарда | 1024 токена |
| GPT-3 | 2020 | 175 миллиардов | 2048 токенов |
| GPT-4 | 2023 | не раскрыто | 8192 или 32 768 токенов |

Число весов можно вычислить. Для этого нужно знать, сколько в модели слоёв, то есть шагов обработки, какой длины её векторы, списки чисел, которыми описаны токены, сколько токенов в словаре и сколько их она читает за раз.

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

В программе `width` — это длина вектора. Почти все веса слоя лежат в шести таблицах, вместе в них 12 раз по `width` в квадрате. Для GPT-3 программа даёт 174,6 миллиарда, в статье о ней это число округлили до 175.

Размеры GPT-4 и следующих моделей, на которых работает ChatGPT, OpenAI не раскрывает. В отчёте о GPT-4 сказано, что подробностей об архитектуре в нём нет, «включая размер модели». Исключение — gpt-oss, две модели 2025 года, которые может скачать любой, в них 117 и 21 миллиард весов.

## GPT и ChatGPT

GPT-3 только продолжала тексты. В примере OpenAI её просят объяснить шестилетнему ребёнку высадку на Луну, а она пишет ещё несколько таких же просьб, объяснить ему гравитацию и Большой взрыв. Список похожих просьб — это тоже естественное продолжение.

ChatGPT, которую опубликовали 30 ноября 2022 года, — это программа для разговора, внутри которой работает GPT. Модель дополнительно обучили на примерах хороших ответов и на оценках, которые ответам ставили люди. Это называется [RLHF](/glossary/rlhf/), обучением на отзывах людей. Она по-прежнему угадывает следующий токен, просто теперь самое вероятное продолжение вопроса — это ответ.

Llama, Qwen и DeepSeek, модели других компаний, работают так же, но название GPT обычно относится к моделям OpenAI.
