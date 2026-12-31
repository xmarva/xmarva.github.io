---
layout: term
permalink: /ru/glossary/decoder/
term: decoder
title: "Декодер"
aka: "Decoder, декодировщик"
seo_title: "Декодер в трансформере, как модель пишет текст"
seo_description: "Как декодер пишет текст токен за токеном, почему он не заглядывает вперёд, как работает вместе с энкодером и почему GPT хватает одного декодера. С кодом."
answer: "Декодер — это нейросеть, которая пишет текст кусочек за кусочком. На каждом шаге она берёт всё, что уже написано, оценивает каждое возможное продолжение, выбирает одно и дописывает его. Следующий шаг начинается с текста, который стал чуть длиннее. Языковые модели GPT, Llama и Qwen — это декодеры."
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
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Один токен за шаг

Дадим GPT-2 начало списка, «понедельник, вторник, среда», и пусть продолжает. Пишет она [токенами](/glossary/token/), то есть словами и кусочками слов. На каждом шаге программа берёт токен с самой высокой оценкой и добавляет его к тексту.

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

Каждая строка — один шаг и один новый токен. Запятая тоже токен, поэтому на четыре дня ушло восемь шагов. Дописанное сразу становится частью текста, и следующий токен модель выбирает уже с его учётом.

Настоящие программы делают ещё две вещи. Чтобы не обрабатывать на каждом шаге весь текст заново, они хранят промежуточные результаты в [KV-кэше](/glossary/kv-cache/). А чтобы тексты были разнообразнее, они часто выбирают один из вероятных токенов случайно. Например, при [выборке из ядра](/glossary/nucleus-sampling/) в розыгрыше участвуют только самые вероятные.

## Почему он не заглядывает вперёд

Когда модель пишет, подсматривать ей негде, следующих слов ещё нет. При обучении они есть. Модель получает готовые тексты и в каждом месте должна угадать следующий токен, а правильный ответ стоит тут же, на одно место дальше. Поэтому его закрывает [каузальная маска](/glossary/causal-mask/), она запрещает токену брать сведения у следующих. Каждое место в тексте — отдельное упражнение, поэтому тысяча токенов даёт их сразу почти тысячу.

## Декодер, который переводит

В трансформере 2017 года, нейросети, от которой пошли GPT и Llama, декодер работал вместе с [энкодером](/glossary/encoder/). Энкодер читал английское предложение и описывал каждое слово вектором, списком чисел. Декодер писал перевод и на каждом шаге смотрел ещё и на эти векторы. Это называется [перекрёстным вниманием](/glossary/cross-attention/).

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

Слева начала русских слов, потому что модель режет слова на части: «Черн» от «Чёрный», «к» от «кот», «с» от «спит», «крыш» от «крыше». Внимание модель на каждом шаге делит между всеми английскими токенами, в сумме это 100 %. Справа токен, на который она смотрит (*looks at*) больше всего, и его доля.

Четыре раза из пяти это нужное слово, и только для короткого «на» модель смотрит в основном на `</s>`, отметку конца предложения. Словаря ей никто не давал, она выучила соответствия по переводам.

## Почему GPT хватает одного декодера

Отдельная часть для чтения GPT не нужна. Вопрос и ответ для неё — это один текст, и она просто продолжает его.

| | Энкодер | Декодер | Оба вместе |
|---|---|---|---|
| Что видит | весь текст | текст, который уже написан | весь исходный текст и уже написанная часть нового |
| Что выдаёт | вектор для каждого токена | следующий токен | новый текст по исходному |
| Примеры | BERT, ModernBERT | GPT, Llama, Qwen | T5, Whisper, модели-переводчики |

Какой вариант лучше, зависит от обучения. В 2022 году Томас Ван с коллегами сравнили их на задачах, которым модели не учили. Пока модели учились только на обычных текстах, лучше всех справлялись декодеры. После дополнительного обучения на множестве разных задач вперёд вышли модели с энкодером, в которых каждое слово вопроса видит весь вопрос.
