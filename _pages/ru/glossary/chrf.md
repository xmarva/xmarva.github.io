---
layout: term
permalink: /ru/glossary/chrf/
term: chrf
title: "chrF"
aka: "chrF++, метрика chrF"
seo_title: "chrF, оценка перевода, которая считает буквы"
seo_description: "chrF оценивает машинный перевод по кусочкам слов, общим с переводом человека. Почему это подходит для русского языка, формула и пример на Python."
answer: "chrF — это оценка машинного перевода, которая сравнивает его с переводом человека по буквам. Программа режет оба текста на кусочки от одной до шести букв и считает, сколько из них общих. Если у верного слова неверное окончание, chrF снимет немного, а подсчёт по целым словам засчитает полный промах. Поэтому её берут для русского, немецкого, финского и других языков, где слова сильно меняются."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "chrF и BLEU, посчитанные вручную на русских словах с разными окончаниями"
sources:
  - "Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT."
near: [bleu, comet, f1, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-chrf.png
og_image_alt: "chrF, оценка перевода, которая считает буквы"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/chrf.liquid %}

## Зачем считать буквы

У английского существительного форм мало, *cat* и *cats*. У русского их до двенадцати, а в финском счёт идёт на сотни. Если модель выбрала верное слово, но промахнулась с окончанием, [BLEU](/glossary/bleu/), которая считает целыми словами, увидит просто другое слово.

В 2015 году Майя Попович предложила считать мельче, кусочками по одной, две, три и так до шести букв. У слов «сказал» и «сказала» большая часть кусочков общая, поэтому chrF считает их почти одинаковыми.

## Формула

Совпадения проверяют с двух сторон. Доля $$P$$ показывает, сколько кусочков перевода есть в эталоне, то есть в переводе человека, и падает, если в переводе появилось лишнее. Доля $$R$$ показывает, сколько кусочков эталона есть в переводе, и падает, если что-то пропущено.

$$\text{chrF} = \frac{(1 + \beta^2)\, P \, R}{\beta^2 P + R}$$

Какая из долей важнее, решает $$\beta$$. Обычно она равна 2, и пропуск обходится дороже лишнего. Результат умножают на 100.

## Три перевода на немецкий

Эталон — *der Arzt untersuchte die Kinder*, «врач осмотрел детей».

```python
from collections import Counter

def share(translation, reference, longest):
    precision = recall = 0
    for n in range(1, longest + 1):
        a = Counter(tuple(translation[i:i + n]) for i in range(len(translation) - n + 1))
        b = Counter(tuple(reference[i:i + n]) for i in range(len(reference) - n + 1))
        same = sum((a & b).values())
        precision += same / max(1, sum(a.values())) / longest
        recall += same / max(1, sum(b.values())) / longest
    return 100 * 5 * precision * recall / max(1e-9, 4 * precision + recall)      # recall counts twice as much

reference = "der Arzt untersuchte die Kinder"
for text in ("der Arzt untersucht die Kinder", "der Arzt untersuchte ein Kind", "der Zug hat Verspätung"):
    letters = share(text.replace(" ", ""), reference.replace(" ", ""), 6)
    words = share(text.split(), reference.split(), 2)
    print(f"by characters {letters:4.0f}   by words {words:4.0f}   {text}")
```

<pre class="gl-out" markdown="0"><code>by characters   86   by words   65   der Arzt untersucht die Kinder
by characters   72   by words   55   der Arzt untersuchte ein Kind
by characters   14   by words   10   der Zug hat Verspätung</code></pre>

Первым стоит балл по буквам (*by characters*), вторым балл по той же формуле, но для отдельных слов и пар соседних слов (*by words*).

В первом переводе не хватает одной буквы, и «осмотрел» превратилось в «осматривает». По буквам у него 86 баллов, а по словам 65, потому что не совпало одно слово из пяти и вместе с ним пары, в которые оно входит.

Второй, «врач осмотрел ребёнка», получил по буквам 72. Третий сообщает, что поезд опаздывает, и всё равно набирает 14, ведь слово *der* и некоторые буквы совпали случайно. Поэтому chrF, равная 14, не значит, что текст верен на 14 %.

## Чего chrF не видит

Потерянное «не» — это всего две буквы. Смысл меняется на обратный, а баллов снимают немного. В нашем уроке предложения, из которых убрали «не», получили в среднем 84, а верные переводы другими словами только 67.

С людьми chrF всё-таки согласна чаще, чем BLEU. В четвёртом уроке нашего курса мы сравнили оценки 15 систем перевода с оценками профессиональных переводчиков. Из 15 систем выходит 105 пар. В 89 из них chrF назвала лучшей ту же систему, что и люди, BLEU в 82, а нейросеть [COMET](/glossary/comet/) в 93.

Вариант chrF++ учитывает, кроме букв, целые слова и пары соседних слов. Обе оценки считает программа sacreBLEU, и лучше пользоваться ею, чтобы числа можно было сравнить с чужими.
