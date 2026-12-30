---
layout: term
permalink: /ru/glossary/decoder/
term: decoder
title: "Декодер"
aka: "Decoder, декодировщик"
seo_title: "Декодер в трансформере, как модель пишет текст"
seo_description: "Как декодер пишет текст токен за токеном, почему он не заглядывает вперёд, как работает вместе с энкодером и почему GPT хватает одного декодера. С кодом."
answer: "Декодер — это нейросеть, которая пишет текст кусочек за кусочком. На каждом шаге она берёт всё, что уже написано, оценивает вероятность каждого возможного продолжения, выбирает одно и добавляет к тексту. Потом делает то же самое с текстом, который стал длиннее. Языковые модели GPT, Llama и Qwen — это декодеры."
draw:
  label: "Предложение «Кот спит дома». Слово «Кот» видит только себя, «спит» видит «Кот» и «спит», «дома» видит все три слова."
  cells:
    - { name: "Кот", cells: ["+Кот", "-спит", "-дома"] }
    - { name: "спит", cells: ["+Кот", "+спит", "-дома"] }
    - { name: "дома", cells: ["+Кот", "+спит", "+дома"] }
  note: "Что видит каждое слово предложения «Кот спит дома» внутри декодера. Строка — это одно слово, закрашены те слова, у которых оно может взять сведения. Это само слово и те, что стоят раньше. Следующие слова скрыты, ведь когда модель пишет, их ещё нет."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Как устроен декодер в нынешних языковых моделях"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "Декодер, который по вопросу пишет запрос к базе данных"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Raffel, C., Shazeer, N., Roberts, A., et al. (2020). [Exploring the limits of transfer learning with a unified text-to-text transformer](https://arxiv.org/abs/1910.10683). JMLR."
  - "Wang, T., Roberts, A., Hesslow, D., et al. (2022). [What language model architecture and pretraining objective work best for zero-shot generalization?](https://arxiv.org/abs/2204.05832) ICML."
near: [encoder, causal-mask, cross-attention, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-decoder.png
og_image_alt: "Декодер в трансформере, как модель пишет текст"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Один токен за шаг

Декодер работает с [токенами](/glossary/token/), то есть словами и кусочками слов. Здесь GPT-2 продолжает список дней недели, «понедельник, вторник, среда». На каждом шаге программа берёт токен с самой высокой оценкой и добавляет его к тексту.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("Monday, Tuesday, Wednesday,", return_tensors="pt").input_ids

for step in range(8):
    with torch.no_grad():
        scores = gpt2(ids).logits[0, -1]  # one for every token it knows
    best = scores.argmax()
    # the answer becomes a part of the input
    ids = torch.cat([ids, best.view(1, 1)], dim=1)
    print(step + 1, tokenizer.decode(ids[0]))
```

<pre class="gl-out" markdown="0"><code>1 Monday, Tuesday, Wednesday, Thursday
2 Monday, Tuesday, Wednesday, Thursday,
3 Monday, Tuesday, Wednesday, Thursday, Friday
4 Monday, Tuesday, Wednesday, Thursday, Friday,
5 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday
6 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,
7 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday
8 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday,</code></pre>

Каждая строка — это один шаг, и каждый шаг добавляет один токен. Запятая тоже токен, поэтому на четыре дня ушло восемь шагов.

Настоящие программы делают ещё две вещи. Они хранят промежуточные результаты, чтобы не вычислять весь текст заново на каждом шаге, это называется [KV-кэшем](/glossary/kv-cache/). И часто они выбирают один из вероятных токенов случайно, чтобы тексты были разнообразнее. Один из способов — [выборка из ядра](/glossary/nucleus-sampling/), при ней случайно выбирают только среди самых вероятных токенов.

## Почему он не заглядывает вперёд

При обучении модель получает готовые тексты и в каждом месте должна угадать следующий токен. Правильный ответ стоит тут же, на одно место дальше, поэтому его нужно скрыть. Этим занимается [каузальная маска](/glossary/causal-mask/), она запрещает токену брать сведения у следующих.

В каждом месте текста своё упражнение, поэтому текст из тысячи токенов даёт их сразу почти тысячу.

## Декодер, который переводит

Трансформер — это вид нейросети, на котором построены нынешние языковые модели. В первом из них, 2017 года, декодер работал вместе с [энкодером](/glossary/encoder/). Энкодер читал английское предложение. Декодер писал перевод и на каждом шаге смотрел ещё и на векторы энкодера, списки чисел, которые описывают английские слова. Это называется [перекрёстным вниманием](/glossary/cross-attention/).

Проверим, на какие слова смотрит модель-переводчик, когда переводит на русский *The black cat sleeps on the roof*, «Чёрный кот спит на крыше».

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"  # translates from English into Russian
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name, attn_implementation="eager")

inputs = tokenizer("The black cat sleeps on the roof.", return_tensors="pt")
with torch.no_grad():
    answer = model.generate(**inputs, num_beams=1)
    out = model(**inputs, decoder_input_ids=answer[:, :-1], output_attentions=True)

english = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
russian = tokenizer.convert_ids_to_tokens(answer[0, 1:])
# attention in the last layer, the mean over its heads
looks = out.cross_attentions[-1][0].mean(dim=0)
for token, row in zip(russian, looks):
    if token.startswith("▁"):  # the first piece of a word
        best = row.argmax()
        print(f"{token[1:]:5} looks at {english[best].strip('▁'):6} {row[best]:.0%}")
```

<pre class="gl-out" markdown="0"><code>Черн  looks at black  66%
к     looks at cat    41%
с     looks at sleep  63%
на    looks at &lt;/s&gt;   55%
крыш  looks at roof   57%</code></pre>

Слева начала русских слов, потому что модель режет слова на части. «Черн» — это начало слова «Чёрный», «к» — «кот», «с» — «спит», «крыш» — «крыше». *Looks at* значит «смотрит на». На каждом шаге модель распределяет внимание между всеми английскими токенами, в сумме это 100 %. Справа токен, которому досталось больше всего, и его доля.

*Black* — это «чёрный», *cat* — «кот», *sleep* — «спать», *roof* — «крыша», и модель каждый раз смотрит на нужное слово. Только для короткого «на» она смотрит в основном на `</s>`, отметку конца предложения. Никто не говорил модели, какое слово какому соответствует. Она выучила это по переводам.

## Почему GPT хватает одного декодера

GPT не нужна отдельная часть для чтения. Вопрос и ответ для неё — это один текст, и модель просто продолжает его.

| | Энкодер | Декодер | Оба вместе |
|---|---|---|---|
| Что видит | весь текст | текст, который уже написан | весь исходный текст и то, что уже написал сам |
| Что выдаёт | вектор для каждого токена | следующий токен | новый текст по исходному |
| Примеры | BERT, ModernBERT | GPT, Llama, Qwen | T5, Whisper, модели-переводчики |

В 2022 году Томас Ван с коллегами сравнили эти варианты на задачах, которым модели не учили. Пока модели учились только на обычных текстах, лучше всех справлялись декодеры. После дополнительного обучения на множестве разных задач лучшими стали модели с энкодером, в которых каждое слово вопроса видит весь вопрос.
