---
layout: term
permalink: /ru/glossary/bleu/
term: bleu
title: "BLEU"
aka: "BLEU score, метрика BLEU"
seo_title: "BLEU, как переводу ставят оценку, считая слова"
seo_description: "BLEU сравнивает машинный перевод с человеческим по общим цепочкам слов. Как считается оценка, что означают баллы, чего она не видит, пример на Python."
answer: "BLEU — это оценка машинного перевода от 0 до 100. Программа сравнивает перевод с тем, который сделал человек, и считает, сколько в них общих слов и общих цепочек из двух, трёх и четырёх слов подряд. Чем их больше, тем выше балл. BLEU считается быстро и каждый раз даёт один результат, поэтому с 2002 года по ней сравнивают системы перевода. Смысла она не понимает, и хороший перевод другими словами получает мало баллов."
draw:
  label: "BLEU трёх переводов одной фразы. Те же слова 100, понедельник вместо пятницы 81, другие слова с тем же смыслом 0."
  rows:
    - { name: "те же слова", width: 100, text: "100" }
    - { name: "не тот день", width: 81, text: "81" }
    - { name: "синонимы", width: 0, text: "0", rest: true }
  note: "Оценки трёх переводов одной фразы о враче. Во втором перепутан день недели, и у него 81 балл. В третьем смысл верный, но часть слов другая, и у него 0."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "BLEU, написанная с нуля и сверенная со стандартной программой"
sources:
  - "Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). [BLEU: a method for automatic evaluation of machine translation](https://aclanthology.org/P02-1040/). ACL."
  - "Kocmi, T., Federmann, C., Grundkiewicz, R., et al. (2021). [To ship or not to ship: an extensive evaluation of automatic metrics for machine translation](https://aclanthology.org/2021.wmt-1.57/). WMT."
near: [chrf, comet, paired-bootstrap, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-bleu.png
og_image_alt: "BLEU, как переводу ставят оценку, считая слова"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как считают BLEU

Есть два текста, перевод, который мы проверяем, и эталон, то есть перевод, сделанный человеком.

1. Берут все слова перевода по одному и считают, какая доля из них есть в эталоне. Повторы засчитывают не чаще, чем слово встречается в эталоне.
2. То же делают с цепочками из двух слов, стоящих рядом, потом из трёх и из четырёх.
3. Четыре доли соединяют в одно число.
4. Если перевод короче эталона, оценку снижают. Иначе было бы выгодно переводить только лёгкие слова.

$$\text{BLEU} = 100 \cdot B \cdot \sqrt[4]{p_1\, p_2\, p_3\, p_4}$$

Здесь $$p_1$$ — доля совпавших слов, $$p_2$$ — доля совпавших пар, и так до четвёрок. Четыре доли перемножают, а корень четвёртой степени возвращает произведение к масштабу одной доли. $$B$$ — штраф за короткий перевод, при достаточной длине он равен 1. Если хотя бы одна доля равна нулю, по этой формуле и вся оценка равна нулю. Готовые программы для одного предложения заменяют ноль небольшим числом, поэтому балл у них выше. Третий перевод из примера ниже получил бы около 25.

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

Четыре процента в каждой строке — это доли для цепочек из одного, двух, трёх и четырёх слов (*runs of 1–4*).

Первый текст совпал с эталоном, 100 баллов. Во втором пятница превратилась в понедельник (*monday*). Пациент придёт не в тот день, но отличается только одно слово из одиннадцати, поэтому баллов 80,7.

В третьем тексте смысл почти тот же, но вместо *doctor* стоит *physician*, тоже «врач», вместо *asked*, «попросил», — *told*, «сказал», а вместо *come back* — *return*, «вернуться». Но в нём нет ни одной цепочки из четырёх слов, которая есть и в эталоне. Последняя доля равна нулю, и оценка тоже. В четвёртом смысл тот же, только слова переставили («в пятницу утром врач попросил…»), а балл почти такой же, как за ошибку с днём, 81,3.

## Как читать баллы BLEU

BLEU придумали для целого набора предложений, для сотен или тысяч сразу. Сначала складывают совпадения всех предложений, а оценку считают после этого. По одному предложению она говорит мало, пример это показал.

Сравнивать две системы можно только на одних и тех же текстах, с одними эталонами и одним способом делить текст на слова. Для этого есть стандартная программа sacreBLEU. Балл 35 в одной статье и 35 в другой могут означать разное качество.

Ста баллов ждать тоже не стоит. Их обычно не получает и второй переводчик-человек, потому что одну мысль можно выразить по-разному.

## Что использовать

В 2021 году Том Коцми с коллегами сравнили метрики с оценками людей на тысячах пар систем перевода. BLEU соглашалась с людьми хуже других, и авторы советуют ею больше не пользоваться.

| Что нужно | Что взять |
|---|---|
| сравнить системы по смыслу | [COMET](/glossary/comet/) |
| оценить перевод на язык, где у слов много окончаний | [chrF](/glossary/chrf/) |
| сравнить со старыми статьями | BLEU из sacreBLEU |
