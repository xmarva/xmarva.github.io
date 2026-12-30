---
layout: term
permalink: /ru/glossary/masked-language-modelling/
term: masked-language-modelling
title: "Обучение на скрытых словах"
aka: "Masked language modelling, MLM, маскированное языковое моделирование"
seo_title: "Обучение на скрытых словах, как учили BERT"
seo_description: "При обучении на скрытых словах часть слов прячут, и модель восстанавливает их по обеим сторонам. Почему это подходит BERT и не подходит чат-ботам. С кодом."
answer: "Обучение на скрытых словах — это способ учить языковую модель, при котором часть слов в тексте прячут, а модель должна их восстановить. Ей можно смотреть на слова по обе стороны от пропуска. Ответы есть в самом тексте, поэтому годится любой текст без подготовки. Так обучали BERT, модель, которая читает тексты и помогает их искать и сортировать."
draw:
  label: "Как часто удаётся восстановить скрытое слово. 14 % по одному слову перед ним, 17 % по двум словам перед ним, 21 % по одному слову с каждой стороны."
  rows:
    - { name: "одно слово до", width: 67, text: "14 %", rest: true }
    - { name: "два слова до", width: 81, text: "17 %", rest: true }
    - { name: "с двух сторон", width: 100, text: "21 %" }
  note: "Как часто простая программа восстанавливает скрытое слово в справочнике языка Python. Сначала она видит одно слово перед пропуском, потом два слова перед ним, потом по одному слову с каждой стороны."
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
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Упражнение из учебника языка

Людям такие упражнения дают давно. В 1953 году Уилсон Тейлор предложил измерять, насколько понятен текст, по тому, как читатели восстанавливают в нём пропущенные слова. Он назвал это клоуз-процедурой. Авторы BERT вспомнили это название, когда описывали свой способ.

Попробуйте сами на предложении «Она взяла ___, потому что на улице шёл дождь». После слов «она взяла» может идти почти что угодно, а конец предложения подсказывает, что это зонт.

## Помогают ли обе стороны

Проверим это очень простой программой. Нейросети в ней нет, она только подсчитывает слова. Она читает 70 тысяч слов английского справочника языка Python (*words to learn from*) и запоминает, какое слово после какого стояло и какое между какими двумя. Потом она восстанавливает слова в той части справочника, которую не видела. Если такой пары соседей она раньше не встречала, она смотрит только на слово перед пропуском.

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

Если известно одно слово перед пропуском (*one word before the gap*), она права (*right*) в 14 % случаев, а если два (*two words before*), то в 17 %. Если известно по одному слову с каждой стороны (*one word on each side*), то в 21 %. В двух последних случаях она знает по два слова, но слово после пропуска помогает больше. Ради этого способ и придумали.

## Как это сделано в BERT

BERT работает с [токенами](/glossary/token/), то есть словами и кусочками слов. В каждом тексте наугад выбирают 15 % из них, и ошибку модели считают только по ним.

Большую часть выбранных, 80 %, заменяют меткой `[MASK]`. Ещё 10 % заменяют случайным токеном, а последние 10 % оставляют как есть. Если бы ставили одни метки, модель привыкла бы к текстам, где полно `[MASK]`, а в настоящих текстах их нет.

Ошибка — это [кросс-энтропия](/glossary/cross-entropy/). Чем меньшую вероятность модель дала скрытому слову, тем она больше.

## Почему чат-ботов учат иначе

Модели, которая пишет текст, справа смотреть не на что, следующих слов ещё нет. Поэтому GPT и другие модели, которые отвечают на вопросы, учатся предсказывать следующее слово по предыдущим. Остальное от них скрывает [каузальная маска](/glossary/causal-mask/).

У предсказания следующего слова есть и своё преимущество. В BERT упражнением за один раз становятся только 15 % слов текста, а в GPT каждое слово.

| | Скрытые слова | Следующее слово |
|---|---|---|
| Что видно | обе стороны от пропуска | только то, что раньше |
| Упражнений из текста в 100 токенов | около 15 | около 99 |
| Для чего годится | читать, искать, сортировать | писать |
| Пример | BERT | GPT |

Слово «маска» значит здесь две разные вещи. При обучении на скрытых словах слово убирают из текста, а каузальная маска запрещает смотреть вперёд.

## Где его используют сейчас

Обученные так модели превращают тексты в списки чисел для [поиска](/glossary/embedding/), сортируют письма и отзывы, находят в документах имена и даты. Они небольшие, быстрые и хорошо работают там, где ничего не нужно писать. Способ пригодился и за пределами языка. Модели ESM компании Meta восстанавливают скрытые части белков, и это помогает предсказывать их свойства.
