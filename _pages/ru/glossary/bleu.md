---
layout: term
permalink: /ru/glossary/bleu/
term: bleu
title: "BLEU"
aka: "BLEU score, метрика BLEU"
seo_title: "BLEU, как переводу ставят оценку, считая слова"
seo_description: "BLEU сравнивает машинный перевод с человеческим по общим цепочкам слов. Как считается оценка, что означают баллы, чего она не видит, пример на Python."
answer: "BLEU — это оценка машинного перевода от 0 до 100, которую считают по совпавшим словам. Программа берёт перевод, сделанный человеком, и смотрит, сколько в двух текстах общих слов и общих цепочек из двух, трёх и четырёх слов подряд. Чем больше совпало, тем выше балл. Смысла она не понимает, поэтому хороший перевод другими словами получает мало."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "BLEU, написанная с нуля и сверенная со стандартной программой"
sources:
  - "Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). [BLEU: a method for automatic evaluation of machine translation](https://aclanthology.org/P02-1040/). ACL."
  - "Kocmi, T., Federmann, C., Grundkiewicz, R., et al. (2021). [To ship or not to ship: an extensive evaluation of automatic metrics for machine translation](https://aclanthology.org/2021.wmt-1.57/). WMT."
near: [chrf, comet, paired-bootstrap, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-bleu.png
og_image_alt: "BLEU, как переводу ставят оценку, считая слова"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/bleu.liquid %}

## Как считают BLEU

У программы два текста: перевод, который нужно оценить, и эталон, то есть перевод того же самого, сделанный человеком. Она ищет в них совпадения, сначала по одному слову, потом цепочками.

1. Берут все слова перевода и считают, какая доля из них есть в эталоне. Повторы засчитывают не чаще, чем слово встречается там.
2. То же делают с парами соседних слов, потом с тройками и четвёрками.
3. Четыре доли соединяют в одно число.
4. Если перевод короче эталона, оценку снижают. Иначе было бы выгодно переводить только лёгкие слова.

$$\text{BLEU} = 100 \cdot B \cdot \sqrt[4]{p_1\, p_2\, p_3\, p_4}$$

Доля совпавших слов обозначена $$p_1$$, доля совпавших пар $$p_2$$, и так до четвёрок. Доли перемножают, а корень четвёртой степени возвращает произведение к масштабу одной из них. Множитель $$B$$ и есть штраф за короткий перевод, при достаточной длине он равен 1.

## Четыре перевода одной фразы

Эталон в примере — *the doctor asked the patient to come back on friday morning*, «врач попросил пациента прийти снова в пятницу утром».

```python
import math
from collections import Counter

def runs(words, n):                                       # all runs of n words
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

def bleu(translation, reference):
    t, r = translation.lower().split(), reference.lower().split()
    shares = []
    for n in (1, 2, 3, 4):
        mine, theirs = runs(t, n), runs(r, n)
        shares.append(sum((mine & theirs).values()) / max(1, sum(mine.values())))
    short = min(1, math.exp(1 - len(r) / len(t)))         # a penalty if the translation is too short
    score = short * math.prod(shares) ** 0.25
    return 100 * score, " ".join(f"{s:4.0%}" for s in shares)

reference = "the doctor asked the patient to come back on friday morning"
for text in ("the doctor asked the patient to come back on friday morning",
             "the doctor asked the patient to come back on monday morning",
             "the physician told the patient to return on friday morning",
             "on friday morning the doctor asked the patient to come back"):
    score, shares = bleu(text, reference)
    print(f"BLEU {score:5.1f}   runs of 1–4: {shares}   {text}")
```

<pre class="gl-out gl-told" markdown="0"><code>BLEU 100.0   runs of 1–4: 100% 100% 100% 100%   the doctor asked the patient to come back on friday morning
BLEU  80.7   runs of 1–4:  91%  80%  78%  75%   the doctor asked the patient to come back on monday morning
BLEU   0.0   runs of 1–4:  70%  44%  25%   0%   the physician told the patient to return on friday morning
BLEU  81.3   runs of 1–4: 100%  90%  78%  62%   on friday morning the doctor asked the patient to come back</code></pre>

После балла в каждой строке стоят четыре доли, для одиночных слов, пар, троек и четвёрок (*runs of 1–4*). Первый перевод совпал с эталоном дословно, отсюда 100.

Во втором пятница превратилась в понедельник (*monday*). Из одиннадцати слов отличается одно, поэтому балл высокий, 80,7, хотя пациент придёт не в тот день.

Третий перевод говорит почти то же, что эталон, но по-своему: врач в нём *physician* вместо *doctor*, «сказал» (*told*) вместо «попросил» (*asked*), «вернуться» (*return*) вместо *come back*. Общих цепочек из четырёх слов не осталось, последняя доля равна нулю, а с ней и всё произведение. Готовые программы для одного предложения заменяют такой ноль небольшим числом, и у них этот перевод получил бы около 25.

В четвёртом слова только переставили, «в пятницу утром врач попросил…». Смысл прежний, а балл 81,3, почти как за ошибку с днём.

## Как читать баллы BLEU

По одному предложению BLEU говорит мало, и пример это показал. Её придумали для сотен и тысяч предложений сразу: сначала складывают совпадения по всему набору, потом считают одну оценку. Делается это быстро, и результат каждый раз один и тот же, поэтому с 2002 года по BLEU сравнивают системы перевода.

Сравнивать их можно только на одних текстах, с одними эталонами и одним способом делить текст на слова. Иначе балл 35 в одной статье и 35 в другой могут означать разное качество. Чтобы все считали одинаково, есть стандартная программа sacreBLEU.

Ста баллов ждать не стоит. Их обычно не получает и второй переводчик-человек, потому что одну мысль можно выразить по-разному.

## Чем заменить BLEU

В 2021 году Том Коцми с коллегами взяли тысячи пар систем перевода и проверили, какие метрики, то есть автоматические оценки, согласны с людьми. BLEU соглашалась хуже других, и авторы советуют ею больше не пользоваться.

| Что нужно | Что взять |
|---|---|
| сравнить системы по смыслу | [COMET](/glossary/comet/) |
| оценить перевод на язык, где у слов много окончаний | [chrF](/glossary/chrf/) |
| сравнить со старыми статьями | BLEU из sacreBLEU |
