---
layout: term
permalink: /ru/glossary/encoder/
term: encoder
title: "Энкодер"
aka: "Encoder, кодировщик"
seo_title: "Энкодер в трансформере, как модель читает текст"
seo_description: "Что энкодер делает с текстом, чем он отличается от декодера, почему он учитывает слова с обеих сторон и где он применяется. С примерами кода."
answer: "Энкодер — это нейросеть, которая читает весь текст сразу и превращает каждое слово в список чисел. Список зависит от всех остальных слов, поэтому лук на грядке и лук со стрелами получают разные числа. Сам энкодер ничего не пишет. По его числам потом переводят текст, ищут похожие или определяют тему."
draw:
  label: "Слова «The bank was robbed». Для слова bank энкодер учитывает все четыре слова, декодер только The и bank."
  cells:
    - { name: "энкодер", cells: ["+The", "+bank", "+was", "+robbed"] }
    - { name: "декодер", cells: ["+The", "+bank", "-was", "-robbed"] }
  note: "Предложение <em>The bank was robbed</em>, «Банк ограбили». Закрашены слова, от которых зависят числа для слова <em>bank</em>. У энкодера это все четыре слова. Декодер, сеть, которая пишет текст, учитывает только само слово и то, что стоит перед ним."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Энкодер BERT, написанный на PyTorch"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "Энкодер и декодер, которые превращают вопросы в запросы к базе данных"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
near: [decoder, bert, cross-attention, self-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-encoder.png
og_image_alt: "Энкодер в трансформере, как модель читает текст"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Как слово узнаёт, что оно значит

По-английски *bank* — это и банк с деньгами, и берег реки. Который из двух, видно только по соседям, поэтому энкодер даёт каждому слову расспросить всех остальных.

Сначала текст режут на [токены](/glossary/token/), то есть слова и кусочки слов, и каждый превращают в вектор, список чисел. Пока что у *bank* один и тот же вектор в любом тексте. Потом векторы проходят через слои, одинаково устроенные шаги обработки, и в каждом работает [внимание](/glossary/self-attention/), механизм, с помощью которого слово берёт сведения у других. Вектор от этого меняется. После последнего слоя он описывает слово именно в этом тексте.

Проверим на двух предложениях, *The bank was robbed at night* («Банк ограбили ночью») и *The bank was covered with grass* («Берег зарос травой»). Сравним в них векторы слова *bank* у энкодера модели-переводчика и у GPT-2, языковой модели, которая читает текст только слева направо.

```python
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

def vector(name, model, text, word):
    tokenizer = AutoTokenizer.from_pretrained(name)
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        last = model(ids, output_hidden_states=True).hidden_states[-1]
    tokens = [tokenizer.decode([i]).strip() for i in ids[0].tolist()]
    return last[0, tokens.index(word)]

translator = "Helsinki-NLP/opus-mt-en-ru"
encoder = AutoModelForSeq2SeqLM.from_pretrained(translator).get_encoder().eval()
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
first, second = "The bank was robbed at night", "The bank was covered with grass"
for title, name, model in (("encoder", translator, encoder), ("GPT-2", "gpt2", gpt2)):
    a, b = (vector(name, model, text, "bank") for text in (first, second))
    print(f"{title:8} similarity {torch.cosine_similarity(a, b, dim=0):.3f}")
```

<pre class="gl-out" markdown="0"><code>encoder  similarity 0.959
GPT-2    similarity 1.000</code></pre>

Сходство (*similarity*) равно 1, когда векторы одинаковы, и тем меньше, чем сильнее они различаются. У GPT-2 вышла единица. Предложения расходятся только после слова *bank*, а того, что дальше, GPT-2 не видит, когда вычисляет его вектор. Энкодер видит, и сходство у него 0,959. Разница небольшая, но ограбление и трава в вектор всё-таки попали.

## Энкодер вместе с декодером

Трансформер, вид нейросети, на котором построены нынешние языковые модели, появился в 2017 году как переводчик из двух частей. Энкодер читал предложение, а [декодер](/glossary/decoder/) писал перевод слово за словом и на каждом шаге пользовался векторами энкодера. Многие модели-переводчики и сейчас устроены так. Посмотрим, что в одной из них первая часть передаёт второй.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()

inputs = tokenizer("The cat sleeps on the warm roof.", return_tensors="pt")
notes = model.get_encoder()(**inputs)  # the encoder runs once
print(tokenizer.convert_ids_to_tokens(inputs.input_ids[0]))
print(notes.last_hidden_state.shape)

# from here on the decoder works only with the encoder's vectors
answer = model.generate(encoder_outputs=notes, attention_mask=inputs.attention_mask)
print(tokenizer.decode(answer[0], skip_special_tokens=True))
```

<pre class="gl-out gl-told" markdown="0"><code>['▁The', '▁cat', '▁sleep', 's', '▁on', '▁the', '▁warm', '▁roof', '.', '&lt;/s&gt;']
torch.Size([1, 10, 512])
Кошка спит на теплой крыше.</code></pre>

В первой строке токены. Знак `▁` отмечает начало слова, а `</s>` — конец текста. Во второй размер того, что выдал энкодер: одно предложение, десять токенов и по 512 чисел на каждый.

Энкодер сработал один раз. Декодер получил от него только эти числа и по ним написал перевод, он в третьей строке.

## Энкодер без декодера

Часто хватает самих векторов, и декодер не нужен. [BERT](/glossary/bert/), которую Google опубликовала в 2018 году, — это один энкодер. Через год Google написала, что BERT помогает её поиску понимать каждый десятый запрос на английском в США.

| Задача | Что делают с векторами | Пример |
|---|---|---|
| Поиск по смыслу | векторы текста объединяют в один и сравнивают с вектором вопроса | модели для [эмбеддингов](/glossary/embedding/), векторов, по которым сравнивают смысл |
| Метка для текста | небольшая сеть превращает векторы в метку, например «спам» | BERT |
| Метка для каждого слова | каждый вектор получает метку, например «имя» или «город» | BERT |

## Чего энкодер не умеет

Спрашивать его бесполезно. Он научился описывать текст, который уже есть, а чтобы ответить словами, нужен декодер.

Зато он маленький и быстрый. В обычной версии BERT 110 миллионов весов, то есть выученных чисел, а в больших языковых моделях их многие миллиарды. Правда, и текст ему дают недлинный: BERT читает за раз до 512 токенов, а ModernBERT, энкодер 2024 года, до 8192.
