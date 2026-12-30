---
layout: term
permalink: /ru/glossary/word-error-rate/
term: word-error-rate
title: "Доля ошибочных слов"
aka: "Word error rate, WER"
seo_title: "WER, доля ошибочных слов в распознавании речи"
seo_description: "WER — доля слов, в которых ошиблась программа распознавания речи. Как её считают, почему она бывает больше 100 %, где она обманывает, пример на Python."
answer: "Доля ошибочных слов, WER, показывает, насколько хорошо программа превратила речь в текст. Её текст сравнивают с тем, что было сказано на самом деле, считают заменённые, потерянные и лишние слова и делят их число на число сказанных слов. Если WER равна 5 %, на сто слов приходится в среднем пять ошибок. Чем она ниже, тем лучше. Все ошибки весят одинаково, поэтому потерянное «не» стоит столько же, сколько потерянное «ну»."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Ошибки Whisper, посчитанные на настоящих записях на двух языках"
sources:
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [mel-spectrogram, bleu, recall, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-word-error-rate.png
og_image_alt: "WER, доля ошибочных слов в распознавании речи"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/word-error-rate.liquid %}

## Как считают WER

Ошибки бывают трёх видов. Слово заменили другим, потеряли или добавили.

$$\text{WER} = \frac{S + D + I}{N}$$

$$S$$ — сколько слов заменено (*substitutions*), $$D$$ — сколько потеряно (*deletions*), $$I$$ — сколько добавлено (*insertions*), а $$N$$ — сколько слов было сказано на самом деле.

Сначала два текста выравнивают так, чтобы ошибок получилось как можно меньше. Допустим, потерялось самое первое слово. Если сравнивать слова просто по номерам, всё дальше окажется сдвинутым и будет считаться ошибкой. При лучшем выравнивании ошибка одна.

Если ошибок больше, чем было сказано слов, WER выше 100 %. Так бывает, когда программа выдумывает текст в тишине.

## Пять расшифровок

```python
def compare(said, heard):
    a, b = said.split(), heard.split()
    cost = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i][j] = min(cost[i - 1][j] + 1,                             # a word was lost
                             cost[i][j - 1] + 1,                             # a word was added
                             cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]))    # the same word or another one
    return cost[-1][-1], len(a)

pairs = [("take two tablets after dinner", "take two tablets after dinner"),
         ("take two tablets after dinner", "take ten tablets after dinner"),
         ("take two tablets after dinner", "take two tablets after the dinner please"),
         ("do not take it with milk", "do take it with milk"),
         ("I will come at 8 o'clock", "i'll come at eight o'clock")]
for said, heard in pairs:
    errors, words = compare(said, heard)
    print(f"{errors} errors in {words} words   WER {errors / words:4.0%}   {heard}")
```

<pre class="gl-out" markdown="0"><code>0 errors in 5 words   WER   0%   take two tablets after dinner
1 errors in 5 words   WER  20%   take ten tablets after dinner
2 errors in 5 words   WER  40%   take two tablets after the dinner please
1 errors in 6 words   WER  17%   do take it with milk
3 errors in 6 words   WER  50%   i'll come at eight o'clock</code></pre>

Функция заполняет таблицу, в каждой клетке которой записано, за сколько ошибок начало одного текста можно превратить в начало другого. Ответ стоит в последней клетке.

Первая строка — верная расшифровка, «принимайте две таблетки после ужина». Во второй программа услышала *ten*, «десять», вместо *two*, «две». Это одна ошибка, 20 %. В четвёртой она потеряла *not*, «не», и запрет запивать лекарство молоком превратился в совет, а доля всего 17 %. В третьей смысл сохранился, только добавились два слова, и доля 40 %. WER не знает, какие слова важны.

В последней строке всё услышано верно, отличается только запись, *I’ll* и *I will* («я приду»), *eight* и *8*. По подсчёту это три ошибки на шесть слов.

## Приведите тексты к одному виду

Перед подсчётом оба текста записывают одинаково, маленькими буквами, без знаков препинания, числа цифрами, а сокращения вроде *I’ll* полностью. Это называют нормализацией. В нашем курсе мы проверяли Whisper, программу распознавания речи от OpenAI. Самая маленькая её модель получила на одной фразе 100 %, потому что верный текст был набран заглавными буквами, а после нормализации вышло 7 %.

Поэтому, сравнивая числа из двух статей, смотрите, как готовили тексты.

## Какая доля считается хорошей

Зависит от записи. Когда по-английски чётко читают вслух в тишине, лучшие программы сейчас ошибаются в 1–2 % слов. На разговоре нескольких людей, на шумной улице или на редком языке бывает 20 % и больше.

В нашем курсе мы проверили Whisper четырёх размеров на 200 английских и 200 русских записях. Самая маленькая модель сделала 6,7 % ошибок на английском и 35,3 % на русском, а большая, large-v3-turbo, — 2,0 и 3,8 %.

Для китайского и японского, где между словами нет пробелов, ошибки считают по знакам. Эту меру называют CER, от *character error rate*, «доля ошибочных знаков». Если важны определённые слова, например имена, дозы или суммы, считайте ошибки в них отдельно.
