---
layout: term
permalink: /ru/glossary/masked-language-modelling/
term: masked-language-modelling
title: "Обучение на скрытых словах"
aka: "Masked language modelling, MLM, маскированное языковое моделирование"
seo_title: "Обучение на скрытых словах, как учили BERT"
seo_description: "При обучении на скрытых словах часть слов прячут, и модель восстанавливает их по обеим сторонам. Почему это подходит BERT и не подходит чат-ботам. С кодом."
answer: "Обучение на скрытых словах — это способ учить языковую модель на тексте с пропусками. Часть слов прячут, и модель восстанавливает их по словам с обеих сторон, а верный ответ известен из самого текста. Так обучали BERT, модель, которая читает тексты и помогает их искать и сортировать. Чат-ботов учат иначе, ведь у того, кто пишет, слов справа ещё нет."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT заполняет пропуски, с вероятностью каждого ответа"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "Что новая версия BERT сохранила от этого способа, а что изменила"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
  - "Taylor, W. L. (1953). [“Cloze procedure”: a new tool for measuring readability](https://doi.org/10.1177/107769905303000401). Journalism Quarterly, 30(4), 415–433."
near: [bert, pretraining, causal-mask, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-masked-language-modelling.png
og_image_alt: "Обучение на скрытых словах, как учили BERT"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/masked-language-modelling.liquid %}

## Упражнение из учебника языка

«Она взяла ___, потому что на улице шёл дождь». Скорее всего, вы уже вставили зонт, хотя после слов «она взяла» могло идти почти что угодно. Подсказал конец предложения.

Тем, кто учит язык, такие упражнения дают давно. В 1953 году Уилсон Тейлор предложил измерять, насколько понятен текст, по тому, как читатели восстанавливают в нём пропущенные слова. Он назвал это клоуз-процедурой, и авторы BERT вспомнили его название, когда описывали свой способ.

## Помогает ли слово справа

Это можно проверить и без нейросети, хватит программы, которая умеет только считать слова. Она читает 70 тысяч слов английского справочника языка Python (*words to learn from*) и запоминает, какие слова стояли после каждого слова, после каждой пары слов и между каждыми двумя. Потом она заполняет пропуски в той части справочника, которую не видела. Если такая пара соседей ей раньше не попадалась, она смотрит только на слово перед пропуском.

```python
import re
from collections import Counter, defaultdict
from pydoc_data.topics import topics  # the manual that comes with Python

words = re.findall(r"[a-z]+", " ".join(topics.values()).lower())
seen, new = words[:-10_000], words[-10_000:]
print(f"{len(seen):,} words to learn from")

before = defaultdict(Counter)    # what comes after this word
two = defaultdict(Counter)       # what comes after these two
between = defaultdict(Counter)   # what stands between these two
for first, left, word, right in zip(seen, seen[1:], seen[2:], seen[3:]):
    before[left][word] += 1
    two[first, left][word] += 1
    between[left, right][word] += 1

hits = Counter()
for first, left, word, right in zip(new, new[1:], new[2:], new[3:]):
    simple = before[left].most_common(1)
    for name, found in (("one word before the gap", simple),
                        ("two words before the gap", two[first, left].most_common(1)),
                        ("one word on each side", between[left, right].most_common(1))):
        best = found or simple   # an unknown pair, so go by the word before
        hits[name] += bool(best) and best[0][0] == word
for name, count in hits.items():
    print(f"{name:25} {count / len(new):.0%} right")
```

<pre class="gl-out" markdown="0"><code>70,153 words to learn from
one word before the gap   14% right
two words before the gap  17% right
one word on each side     21% right</code></pre>

По одному слову перед пропуском (*one word before the gap*) программа права (*right*) в 14 % случаев, по двум (*two words before*) в 17 %. Если дать ей по слову с каждой стороны (*one word on each side*), выходит 21 %. В двух последних случаях она знает по два слова, но сосед справа помогает больше, чем ещё одно слово слева. Ради этого способ и придумали.

## Как прячут слова в BERT

BERT работает с [токенами](/glossary/token/), то есть словами и кусочками слов. В каждом тексте наугад выбирают 15 % из них, и ошибку модели считают только по ним. Измеряет её [кросс-энтропия](/glossary/cross-entropy/): чем меньшую вероятность модель дала скрытому слову, тем ошибка больше.

Проще всего было бы заменить все выбранные токены меткой `[MASK]`. Но тогда модель привыкла бы к текстам, где полно меток, а в настоящих текстах их нет. Поэтому меткой заменяют только 80 % выбранных. Ещё 10 % заменяют случайным токеном, а последние 10 % оставляют как есть, но угадывать модель должна и их.

## Почему чат-ботов учат иначе

Модели, которая пишет текст, справа смотреть не на что, там ещё пусто. Поэтому GPT и другие модели, которые отвечают на вопросы, учатся предсказывать следующее слово по предыдущим. Всё, что стоит дальше, от них закрывает [каузальная маска](/glossary/causal-mask/).

У такого способа есть и своё преимущество. В BERT упражнением за один раз становятся только 15 % слов текста, а в GPT каждое слово.

| | Скрытые слова | Следующее слово |
|---|---|---|
| Что видно | обе стороны от пропуска | только то, что раньше |
| Упражнений из текста в 100 токенов | около 15 | около 99 |
| Для чего годится | читать, искать, сортировать | писать |
| Пример | BERT | GPT |

«Маска» в этих двух способах значит разное. При обучении на скрытых словах слово убирают из текста, а каузальная маска оставляет текст целым и запрещает смотреть вперёд.

## Где такие модели работают сейчас

Их берут туда, где нужно много читать и ничего не нужно писать, потому что они небольшие и быстрые. Они превращают тексты в списки чисел для [поиска](/glossary/embedding/), сортируют письма и отзывы, находят в документах имена и даты.

Способ пригодился и за пределами языка. Модели ESM компании Meta восстанавливают скрытые части белков, и это помогает предсказывать их свойства.
