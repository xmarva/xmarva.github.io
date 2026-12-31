---
layout: term
permalink: /ru/glossary/beam-search/
term: beam-search
title: Лучевой поиск
aka: Beam search, поиск по лучу
seo_title: Лучевой поиск, чем beam search лучше жадного выбора
seo_description: "Как работает beam search, зачем вести несколько вариантов сразу и почему чат-боты им не пользуются. Пять шагов GPT-2, кандидат за кандидатом, и код."
answer: "Лучевой поиск — это приём, с которым языковая модель ведёт сразу несколько вариантов фразы и в конце выбирает самый вероятный. На каждом шаге она продолжает их все и оставляет несколько лучших. Слово, которое сперва казалось хуже других, успевает показать, куда оно ведёт. Приём хорош в переводе и расшифровке речи, а в свободном разговоре даёт скучный текст."
play:
  widths: [Один луч, Два, Три]
  step: Шаг
  note: Все кандидаты, которых GPT-2 взвесила на этом шаге. Справа вероятность всей фразы целиком, цветом отмечены те, кто идёт дальше. Луч — это одна из фраз, которые модель ведёт одновременно. Если луч один, она каждый раз просто берёт самое вероятное слово, и это называют жадным выбором.
draw:
  label: "Две дороги после Nobody knows what. Жадная идёт через the hell is going и набирает 0,028 %, вторая через 's going to happen и набирает 0,46 %."
  whole: "вся фраза"
  note: "Число у каждой линии — вероятность следующего токена. На развилке <em lang=en>the</em> лишь немного вероятнее, чем <em lang=en>’s</em>, и жадный поиск выбирает его. Другая ветка приводит к куда более вероятной фразе."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Жадный выбор, лучи и поправка на длину в модели-переводчике из курса"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Что лучи дают распознаванию речи"
sources:
  - "Lowerre, B. T. (1976). *The Harpy speech recognition system* [Doctoral dissertation, Carnegie Mellon University]."
  - "Stahlberg, F., & Byrne, B. (2019). [On NMT search errors and model errors: cat got your tongue?](https://arxiv.org/abs/1908.10090) EMNLP."
  - "Koehn, P., & Knowles, R. (2017). [Six challenges for neural machine translation](https://arxiv.org/abs/1706.03872). First Workshop on Neural Machine Translation."
  - "Wu, Y., Schuster, M., Chen, Z., Le, Q. V., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
near: [greedy-decoding, nucleus-sampling, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-beam-search.png
og_image_alt: Лучевой поиск, чем beam search лучше жадного выбора
last_modified_at: 2026-12-30
---

{% include glossary/beam-search.liquid %}

## Зачем вести две фразы сразу

GPT-2 должна продолжить «Nobody knows», «никто не знает». Если на каждом шаге брать самое вероятное слово, первым идёт *what*, за ним *the*, потом *hell*, и через пять слов выходит «Nobody knows what the hell is going», «никто не знает, какого чёрта тут…». Это жадный выбор.

А теперь дадим модели второй луч, то есть разрешим вести две фразы сразу. Она придержит запасной вариант с *’s*, на вид похуже, и доберётся до «Nobody knows what’s going to happen», «никто не знает, что будет». Вероятность этой фразы выше в шестнадцать раз.

{% include glossary/beam-search-tree.liquid %}

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Nobody knows", return_tensors="pt").input_ids

def chance(ids):               # the product of the chances of the new words
    logs = model(ids[None]).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[1:, None])[prompt.shape[1] - 1:].sum().exp()

def search(beams, n):
    return model.generate(prompt, num_beams=beams, do_sample=False,
                          max_new_tokens=n, pad_token_id=50256)[0]

for beams in (1, 2, 3):
    ids = search(beams, 5)
    print(beams, tokenizer.decode(ids), f"{chance(ids):.3%}")

for beams in (1, 5):
    ids = search(beams, 40)
    print(beams, tokenizer.decode(ids).replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>1 Nobody knows what the hell is going 0.028%
2 Nobody knows what's going to happen 0.463%
3 Nobody knows what's going to happen 0.463%
1 Nobody knows what the hell is going on. "I'm not going to tell you what I'm going to do. I'm not going to tell you what I'm going to do. I'm
5 Nobody knows what's going to happen next, but it's going to be interesting to see what happens next," he said. "It's going to be interesting to see what happens next."</code></pre>

Каждая строка начинается с числа лучей, а первые три кончаются вероятностью фразы. Жадная фраза проиграла, хотя каждое её слово было на своём шаге самым вероятным. Так бывает и в шахматах, где лучший на вид первый ход не всегда ведёт к лучшей партии.

## Почему не перебрать все фразы

Пять слов из словаря в 50 257 токенов, слов и кусочков слов, дают $$3 \cdot 10^{23}$$ вариантов, и проверить их все нельзя. Лучевой поиск и не обещает найти лучший, он только смотрит шире, чем жадный выбор.

Когда фразы готовы, их нужно сравнить. Каждое новое слово только уменьшает вероятность, и без поправки побеждали бы самые короткие ответы. Поэтому в оценку фразы вводят поправку на длину.

$$\text{оценка}(y) = \frac{1}{\lvert y \rvert^{\alpha}} \sum_{t} \log p(y_t \mid y_{<t}, x)$$

Каждому токену $$y_t$$ готовой фразы $$y$$ модель даёт вероятность $$p$$, когда видит исходный текст $$x$$ и всё, что стоит раньше, $$y_{<t}$$. Складывают логарифмы вероятностей, потому что произведение сотни малых чисел компьютер округлит до нуля. Поправка стоит перед суммой, это деление на длину $$\lvert y \rvert$$ в степени $$\alpha$$. Число $$\alpha$$ подбирают, и чем оно больше, тем легче выиграть длинной фразе.

## Сколько лучей брать

| Лучей | Что получится |
|---|---|
| 1 | жадный выбор, быстро |
| 4 или 5 | обычная настройка для перевода и распознавания речи |
| 50 и больше | часто хуже, чем пять |

Последняя строка похожа на ошибку, но всё верно. Феликс Штальберг и Билл Бирн в 2019 году довели поиск до конца и нашли для каждого предложения самый вероятный перевод из всех возможных. Больше чем в половине случаев им оказалась пустая строка, и в подзаголовке статьи авторы спросили у модели, не проглотила ли она язык. Выходит, неполный поиск спасает модель от её собственных предпочтений.

## Почему в чат-ботах нет лучевого поиска

Вернёмся к двум последним строчкам вывода, где модель писала дольше. Жадный выбор зациклился через пару фраз. Пять лучей нашли другой текст, но и он ходит по кругу. В свободном разговоре самое вероятное продолжение обычно и самое скучное, а интересный ответ бывает не один. Поэтому чат-боты выбирают следующее слово наугад из самых вероятных, чаще всего [с top-p](/glossary/nucleus-sampling/).

Лучи хороши там, где правильный ответ почти единственный: перевод, расшифровка речи, подпись к картинке. Но и там они дороги. С пятью лучами модель пишет пять текстов сразу, и для каждого нужен свой [KV-кэш](/glossary/kv-cache/), память о прочитанном.

## Где придумали лучевой поиск

Лучи пришли из распознавания речи. В 1976 году Брюс Лоуэрр защитил в Университете Карнеги — Меллона диссертацию о системе Harpy, которая понимала около тысячи слов. Перебирать все возможные фразы машина не успевала, и он велел ей вести только несколько самых вероятных.
