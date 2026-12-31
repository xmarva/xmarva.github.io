---
layout: term
permalink: /ru/glossary/surprisal/
term: surprisal
title: "Неожиданность"
aka: "Surprisal, собственная информация, неожиданность в битах"
seo_title: "Неожиданность в битах, как измерить удивление"
seo_description: "Неожиданность показывает в битах, насколько трудно было предвидеть событие. Формула, хлеб с носками у модели GPT-2 и связь со временем чтения."
answer: "Неожиданность — это число, которое показывает, насколько трудно было предвидеть событие. У неизбежного она близка к нулю, а чем событие реже, тем она больше. Обычно её измеряют в битах: у орла при броске монеты один бит, у события, которое бывает один раз из тысячи, примерно десять. Число зависит от того, кто делает прогноз: новость для приезжего бывает обычным делом для местных."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Почему Фристон считает, что живое избегает неожиданностей"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Kutas, M., & Hillyard, S. A. (1980). [Reading senseless sentences: brain potentials reflect semantic incongruity](https://doi.org/10.1126/science.7350657). Science, 207, 203–205."
  - "Smith, N. J., & Levy, R. (2013). [The effect of word predictability on reading time is logarithmic](https://doi.org/10.1016/j.cognition.2013.02.013). Cognition, 128(3), 302–319."
near: [cross-entropy, perplexity, free-energy-principle, brier-score]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-surprisal.png
og_image_alt: "Неожиданность в битах, как измерить удивление"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/surprisal.liquid %}

## Как перевести вероятность в биты

Орёл на монете — это один бит неожиданности. Два орла подряд вдвое менее вероятны, и это уже два бита. Каждый раз, когда вероятность $$p$$ уменьшается вдвое, к неожиданности $$S$$ прибавляется один бит.

$$S = -\log_2 p$$

| Событие | Вероятность | Неожиданность |
|---|---|---|
| завтра взойдёт солнце | почти 1 | почти 0 |
| на монете выпал орёл | 1/2 | 1 бит |
| на кубике выпала шестёрка | 1/6 | 2,6 бита |
| десять орлов подряд | 1/1024 | 10 бит |

Логарифм нужен для того, чтобы неожиданности складывались. Вероятности независимых событий пришлось бы перемножать, а биты просто складывают, и десять монет дают десять бит.

Клод Шеннон положил это в основу теории информации в 1948 году. Чем неожиданнее сообщение, тем больше бит нужно, чтобы его передать, а то, что известно заранее, можно и не передавать.

## Хлеб с носками

В 1980 году Марта Кутас и Стивен Хильярд давали людям фразы со странным концом, «Он намазал тёплый хлеб носками». Примерно через 0,4 секунды после странного слова в электрической активности мозга появлялась большая волна. Теперь её называют N400.

Дадим похожую фразу, чуть подлиннее, языковой модели GPT-2 и будем менять последнее слово.

```python
import math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def bits(text):                                              # the surprise of every word in bits
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logp = model(ids).logits.log_softmax(-1)
    words = []
    for i in range(1, ids.shape[1]):
        piece, s = tokenizer.decode(ids[0, i]), -logp[0, i - 1, ids[0, i]].item() / math.log(2)
        if piece.startswith(" "): words.append([piece.strip(), s])
        else: words[-1][0] += piece; words[-1][1] += s       # a word of several pieces, the surprise adds up
    return words

for last in ("butter", "honey", "socks"):
    word, s = bits(f"It was his first day at work. In the kitchen he spread the warm bread with {last}")[-1]
    print(f"{word:8} {s:5.1f} bits   one time in {2 ** s:,.0f}")
```

<pre class="gl-out" markdown="0"><code>butter     4.3 bits   one time in 20
honey      9.7 bits   one time in 822
socks     13.9 bits   one time in 15,014</code></pre>

Слово *butter*, «масло», даёт 4,3 бита, модель написала бы его примерно один раз из 20 (*one time in 20*). У *honey*, «мёда», 9,7, а у *socks*, «носков», 13,9, один раз из пятнадцати тысяч. Модель никогда не видела ни хлеба, ни носков, и всё, что она о них знает, взято из текстов, на которых её обучили.

## Где считают неожиданность

**В исследованиях чтения.** На неожиданных словах люди задерживаются дольше. В 2013 году Натаниэль Смит и Роджер Леви показали, что каждый лишний бит прибавляет примерно одинаковое время. Поэтому по битам языковой модели можно предсказать, где взгляд читателя замедлится.

**В обучении языковых моделей.** Средняя неожиданность следующего слова — это та самая [ошибка](/glossary/cross-entropy/), которую при обучении уменьшают. Если перевести её обратно из бит в число вариантов, получится [перплексия](/glossary/perplexity/).

**В теориях мозга.** Согласно [принципу свободной энергии](/glossary/free-energy-principle/), живое старается оставаться в состояниях, которые для него ожидаемы. Для рыбы это значит быть в воде.

## Чем неожиданность отличается от удивления

Биты считают редкость, а удивляемся мы не всему редкому. У любого набора из 13 карт неожиданность большая, около 39 бит, но раздача никого не удивляет, ведь ничего определённого мы не ждали. По одной из гипотез, для чувства важно, пришлось ли нам менять своё представление о мире.

О важности и правдивости биты тоже ничего не говорят. Случайный набор букв для модели большая неожиданность, а смысла в нём нет.
