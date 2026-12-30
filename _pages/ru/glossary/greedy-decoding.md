---
layout: term
permalink: /ru/glossary/greedy-decoding/
term: greedy-decoding
title: "Жадное декодирование"
aka: "Greedy decoding, жадный поиск"
seo_title: "Жадное декодирование, всегда самое вероятное слово"
seo_description: "Жадное декодирование на каждом шаге берёт самое вероятное слово. Чем это удобно, почему текст зацикливается и теряет лучшие фразы, с кодом на GPT-2."
answer: "Жадное декодирование — это самый простой способ получить текст от языковой модели. На каждом шаге модель даёт вероятность каждому возможному продолжению, и берётся самое вероятное. Потом выбор уже не меняют. Поэтому на один и тот же вопрос ответ почти всегда одинаковый, и это удобно, когда результат нужно повторить, например в расчётах. В длинных текстах такой способ часто зацикливается и повторяет одну фразу."
draw:
  label: "Два продолжения фразы She put the letter in. Жадный способ находит the mail с вероятностью 3,3 %, а у front of 5,4 %."
  rows:
    - { name: "the mail", width: 62, text: "3,3 %", rest: true }
    - { name: "front of", width: 100, text: "5,4 %" }
  note: "Два продолжения фразы <em>She put the letter in</em> («она положила письмо…») и их вероятности для модели GPT-2. Жадный способ выбирает <em>the mail</em> («в почту»), хотя <em>front of</em> («перед») целиком вероятнее."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Жадный способ рядом с поиском, который держит несколько вариантов"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR 2020."
near: [beam-search, nucleus-sampling, softmax, speculative-decoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-greedy-decoding.png
og_image_alt: "Жадное декодирование, всегда самое вероятное слово"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как это работает

Языковая модель пишет текст кусочек за кусочком. Эти кусочки называют [токенами](/glossary/token/), каждый из них — слово или часть слова. Перед каждым шагом модель даёт вероятность всем токенам, которые знает. GPT-2, небольшая языковая модель 2019 года, знает их около 50 тысяч.

Жадный способ берёт токен с самой большой вероятностью, добавляет его к тексту и переходит к следующему шагу. Жадным его называют потому, что на каждом шаге он берёт лучшее из того, что видит сейчас, и не думает о том, что будет дальше.

## Где теряется лучшая фраза

Проверим, ведёт ли самое вероятное первое слово к самой вероятной фразе. Возьмём начало предложения, посмотрим на жадную пару токенов и сравним её с лучшей парой, которую найдём перебором трёхсот самых вероятных первых токенов.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def chances(texts):  # the probabilities of the next token
    with torch.no_grad():
        return gpt2(texts).logits[:, -1].softmax(-1)

for start in ("The nicest thing about the house is", "She put the letter in",
              "In the morning he went to", "The dog ran after"):
    ids = tokenizer(start, return_tensors="pt").input_ids
    first = chances(ids)[0]
    values, tokens = first.topk(300)                    # 300 likeliest first tokens
    texts = torch.cat([ids.repeat(300, 1), tokens[:, None]], dim=1)
    second, following = chances(texts).max(-1)          # the best second one for each
    both = values * second
    best = both.argmax()
    pair = lambda i: tokenizer.decode([tokens[i], following[i]])
    print(f"{start} ...")
    print(f"   greedy {pair(0)!r:18} {values[0]:.1%} x {second[0]:.1%} = {both[0]:.2%}")
    print(f"   best   {pair(best)!r:18} {values[best]:.1%} x {second[best]:.1%} = {both[best]:.2%}")
```

<pre class="gl-out" markdown="0"><code>The nicest thing about the house is ...
   greedy ' that it'         30.3% x 33.3% = 10.10%
   best   ' that it'         30.3% x 33.3% = 10.10%
She put the letter in ...
   greedy ' the mail'        18.0% x 18.6% = 3.34%
   best   ' front of'        5.4% x 99.5% = 5.41%
In the morning he went to ...
   greedy ' the house'       24.2% x 3.2% = 0.79%
   best   ' bed and'         7.7% x 24.3% = 1.86%
The dog ran after ...
   greedy ' the dog'         29.5% x 14.0% = 4.12%
   best   ' him,'            16.1% x 32.0% = 5.14%</code></pre>

Вероятность пары — это произведение двух чисел, вероятности первого токена и вероятности второго после него. Во фразе *She put the letter in* («она положила письмо…») жадный способ (*greedy*) берёт *the*, у которого 18,0 %. После него может идти много разных слов, и у самого вероятного, *mail* («почта»), только 18,6 %. Пара получает 3,34 %.

Слово *front* на первом шаге выглядело хуже, 5,4 %. Зато после него почти всегда идёт *of*, 99,5 %, вместе они значат «перед», и пара получает 5,41 %. Программа перемножает числа до того, как округлить их для печати. Это лучшая пара (*best*). Жадный способ её не найдёт, потому что уже выбрал *the*, а назад он не возвращается.

В двух последних предложениях, «утром он пошёл…» и «собака побежала за…», жадный способ тоже упустил лучшую пару. В первом, «самое приятное в этом доме…», оба способа дали одну и ту же. Значит, жадный выбор не всегда ошибается, он просто ничего не гарантирует.

Чтобы такое случалось реже, можно держать сразу несколько вариантов. Это называется [лучевым поиском](/glossary/beam-search/).

## Повторы

Вторая беда видна в длинных текстах. Здесь GPT-2 дважды продолжает фразу «Старик открыл дверь и…», сначала жадно (*greedy*), а потом выбирая каждый токен случайно (*random*) среди самых вероятных, тех, на которые вместе приходится 90 % вероятности.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("The old man opened the door and", return_tensors="pt").input_ids

for name, choice in (("greedy", dict(do_sample=False)),
                     ("random", dict(do_sample=True, top_p=0.9))):
    torch.manual_seed(1)
    out = gpt2.generate(ids, max_new_tokens=60, pad_token_id=50256, **choice)
    print(name, "|", " ".join(tokenizer.decode(out[0]).split()))
```

<pre class="gl-out gl-told" markdown="0"><code>greedy | The old man opened the door and saw the man in the black suit and the man in the white suit. He said, "I am the man who has been sent to you. I am the man who has been sent to you by the Lord. I am the man who has been sent to you by the Lord. I am
random | The old man opened the door and said, "Come in, you little old man, I am afraid we are going to be in trouble at the moment." I laughed and said, "Surely you are kidding me. You don't really want us to be in trouble, do you?" He said, "No,</code></pre>

Жадный текст застрял на фразе *I am the man who has been sent to you by the Lord*, «я человек, посланный к вам Господом». Каждый повтор делает эту фразу для модели ещё вероятнее, потому что она уже есть в тексте, и выхода отсюда нет. Случайный текст тоже не слишком осмысленный, но он не повторяет одну и ту же фразу.

В 2019 году Ари Хольцман с коллегами показали, что человеческие тексты устроены не так. Люди часто выбирают слова, которые не были самыми вероятными, а текст из одних самых вероятных слов звучит скучно и повторяется. Они предложили выбирать случайно среди вероятных слов, и это называют [nucleus sampling](/glossary/nucleus-sampling/).

## Когда его выбирать

| Задача | Что взять |
|---|---|
| Достать дату или сумму из документа | жадный способ |
| Разложить письма по темам | жадный способ |
| Написать код или решить задачу с одной попытки | жадный способ или низкая температура |
| Рассказ, письмо, разговор | случайный выбор |

В настройках языковых моделей жадный способ обычно включают, поставив [температуру](/glossary/softmax/) на ноль. Это число задаёт, сколько оставлено случаю. Даже тогда ответы большого сервиса иногда немного различаются, потому что числа там складываются в разном порядке, и из-за округления суммы выходят чуть разными.
