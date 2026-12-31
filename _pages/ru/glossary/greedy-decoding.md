---
layout: term
permalink: /ru/glossary/greedy-decoding/
term: greedy-decoding
title: "Жадное декодирование"
aka: "Greedy decoding, жадный поиск"
seo_title: "Жадное декодирование, всегда самое вероятное слово"
seo_description: "Жадное декодирование на каждом шаге берёт самое вероятное слово. Чем это удобно, почему текст зацикливается и теряет лучшие фразы, с кодом на GPT-2."
answer: "Жадное декодирование — это способ писать текст, при котором языковая модель каждый раз берёт самое вероятное следующее слово. Выбранное слово уже не меняют, даже если оно завело фразу не туда. Ответ на один и тот же вопрос почти всегда выходит одинаковым, и это удобно, когда результат нужно повторить. Но в длинных текстах модель при таком выборе часто застревает на одной фразе."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Жадный способ рядом с поиском, который держит несколько вариантов"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR 2020."
near: [beam-search, nucleus-sampling, softmax, speculative-decoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-greedy-decoding.png
og_image_alt: "Жадное декодирование, всегда самое вероятное слово"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/greedy-decoding.liquid %}

## Почему выбор называют жадным

Языковая модель пишет текст [токенами](/glossary/token/), словами и кусочками слов. Перед каждым шагом она даёт вероятность всем токенам, которые знает, и у GPT-2, небольшой модели 2019 года, их около 50 тысяч. Один из них нужно выбрать.

Проще всего взять самый вероятный, дописать его к тексту и повторить. Жадным такой выбор называют потому, что он хватает лучшее из того, что видит сейчас, и не думает о том, что будет дальше.

## Где теряется лучшая фраза

А дальше самое вероятное первое слово может завести в неудачную фразу. Проверим это на четырёх началах предложений. Для каждого найдём жадную пару токенов и сравним её с лучшей, перебрав триста самых вероятных первых токенов.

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

Вероятность пары — это вероятность первого токена, умноженная на вероятность второго после него. Возьмём фразу с картинки, *She put the letter in* («она положила письмо…»). Жадный выбор (*greedy*) берёт *the*, у которого 18,0 %. Но после *the* может идти много разных слов, и даже самому вероятному, *mail* («почта»), достаётся только 18,6 %. Пара получает 3,34 %.

Слово *front* на первом шаге выглядело хуже, 5,4 %. Зато после него почти всегда, в 99,5 % случаев, идёт *of*, и вместе они значат «перед». Эта пара получает 5,41 % (программа округляет числа уже после умножения), и она лучшая (*best*). Жадный выбор её не найдёт, потому что *the* уже выбрано, а назад он не возвращается.

В двух последних предложениях, «утром он пошёл…» и «собака побежала за…», он тоже упустил лучшую пару, а в первом, «самое приятное в этом доме…», попал точно в неё. Так что жадный выбор ошибается не всегда, но и лучшей фразы не гарантирует. Чтобы ошибок было меньше, ведут сразу несколько вариантов, и такой приём называют [лучевым поиском](/glossary/beam-search/).

## Почему текст зацикливается

Вторая беда видна в длинных текстах. Здесь GPT-2 дважды продолжает фразу «Старик открыл дверь и…». Сначала она пишет жадно (*greedy*), а потом выбирает каждый токен случайно (*random*) среди самых вероятных.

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

Жадный текст застрял на фразе *I am the man who has been sent to you by the Lord*, «я человек, посланный к вам Господом». С каждым повтором она кажется модели ещё вероятнее, потому что уже есть в тексте, и выхода отсюда нет. Случайный текст тоже не слишком осмысленный, но он хотя бы идёт вперёд.

В 2019 году Ари Хольцман с коллегами сравнили такие тексты с человеческими. Текст из одних самых вероятных слов оказался скучным и полным повторов, а люди часто берут слово, которое самым вероятным не было. Поэтому авторы предложили выбирать случайно, но только среди вероятных слов. Такой выбор называют [сэмплированием top-p](/glossary/nucleus-sampling/), или nucleus sampling.

## Когда жадный выбор уместен

Он хорош, когда верный ответ один, и мешает, когда хороших ответов много.

| Задача | Что взять |
|---|---|
| Достать дату или сумму из документа | жадный выбор |
| Разложить письма по темам | жадный выбор |
| Написать код или решить задачу с одной попытки | жадный выбор или низкая температура |
| Рассказ, письмо, разговор | случайный выбор |

В настройках жадный выбор обычно включают, поставив на ноль [температуру](/glossary/softmax/), число, которое задаёт, сколько оставлено случаю. Даже тогда ответы большого сервиса иногда немного различаются. Числа там складываются в разном порядке, и из-за округления суммы выходят чуть разными.
