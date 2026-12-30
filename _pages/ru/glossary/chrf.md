---
layout: term
permalink: /ru/glossary/chrf/
term: chrf
title: "chrF"
aka: "chrF++, метрика chrF"
seo_title: "chrF, оценка перевода, которая считает буквы"
seo_description: "chrF оценивает машинный перевод по кусочкам слов, общим с переводом человека. Почему это подходит для русского языка, формула и пример на Python."
answer: "chrF — это оценка машинного перевода, которая сравнивает его с переводом человека по буквам. Программа берёт все кусочки длиной от одной до шести букв и смотрит, сколько из них есть в обоих текстах. Если у верного слова неверное окончание, chrF снимет немного, а подсчёт по словам сочтёт это полным промахом. Поэтому её используют для языков, где слова сильно меняются, например для русского, немецкого, финского или турецкого."
draw:
  label: "Оценка немецкой фразы с одним неверным окончанием. По буквам 86, по словам 65."
  rows:
    - { name: "по буквам", width: 86, text: "86" }
    - { name: "по словам", width: 65, text: "65", rest: true }
  note: "Немецкая фраза, где у глагола не хватает одной буквы. Подсчёт по буквам даёт ей 86 баллов из 100, а подсчёт по целым словам 65."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "chrF и BLEU, посчитанные вручную на русских словах с разными окончаниями"
sources:
  - "Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT."
near: [bleu, comet, f1, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-chrf.png
og_image_alt: "chrF, оценка перевода, которая считает буквы"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Зачем считать буквы

В английском у слова мало форм, *cat* и *cats*. У русского существительного их до двенадцати, а в финском счёт идёт на сотни. Если модель выбрала верное слово, но ошиблась в окончании, подсчёт по целым словам видит два разных слова. Так работает [BLEU](/glossary/bleu/).

chrF предложила Майя Попович в 2015 году. Текст режут на кусочки по одной, две, три и так до шести букв. У слов «сказал» и «сказала» почти все кусочки общие, поэтому они считаются почти одинаковыми.

## Формула

$$\text{chrF} = \frac{(1 + \beta^2)\, P \, R}{\beta^2 P + R}$$

$$P$$ — доля кусочков перевода, которые есть и в эталоне, то есть в переводе человека. $$R$$ — доля кусочков эталона, которые есть в переводе. Если в переводе что-то пропущено, $$R$$ падает. Буква $$\beta$$ задаёт, что важнее, обычно она равна 2, и пропуски обходятся дороже лишнего. Результат умножают на 100.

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

В выводе сначала балл по буквам (*by characters*), потом балл по той же формуле, но для отдельных слов и пар соседних слов (*by words*).

В первом переводе не хватает одной буквы, и «осмотрел» превратилось в «осматривает». По буквам у него 86 баллов, а по словам 65, потому что не совпало одно слово из пяти, а с ним и пары, в которые оно входит.

Второй говорит «врач осмотрел ребёнка». По буквам у него 72. Третий, «поезд опаздывает», по смыслу не имеет с эталоном ничего общего, но всё равно получает 14 баллов, ведь некоторые буквы и слово *der* совпали случайно. Поэтому chrF, равная 14, не значит, что текст верен на 14 %.

## Чего chrF не видит

Смысла chrF не понимает. Потерянное «не» меняет его на обратный, а баллов снимут немного. В нашем уроке предложения, из которых убрали «не», получили в среднем 84, а верные переводы другими словами только 67.

В четвёртом уроке нашего курса мы сравнили оценки 15 систем перевода с оценками профессиональных переводчиков. chrF расставила так же, как люди, 89 пар из 105, BLEU 82, а [COMET](/glossary/comet/), то есть нейросеть, 93.

Вариант chrF++ учитывает, кроме букв, ещё целые слова и пары соседних слов. Обе оценки умеет считать программа sacreBLEU, и лучше пользоваться ею, чтобы числа можно было сравнить с чужими.
