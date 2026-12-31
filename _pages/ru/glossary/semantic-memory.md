---
layout: term
permalink: /ru/glossary/semantic-memory/
term: semantic-memory
title: "Семантическая память"
aka: "Semantic memory, знания о мире"
seo_title: "Семантическая память, как мозг хранит знания о мире"
seo_description: "Семантическая память хранит, что значат слова и что такое вещи. Дерево знаний на Python, человек, который забыл, что такое овцы, и карта слов в мозге."
answer: "Семантическая память — это память о том, что значат слова, что такое вещи и как устроен мир. Вы знаете, что канарейка поёт, но не помните, когда об этом узнали. Память о событиях, наоборот, хранит место и день. Знания распределены по коре мозга, и близкие по смыслу понятия лежат рядом."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Что общего у памяти мозга с памятью нейросети"
sources:
  - "Collins, A. M., & Quillian, M. R. (1969). [Retrieval time from semantic memory](https://doi.org/10.1016/S0022-5371(69)80069-1). Journal of Verbal Learning and Verbal Behavior, 8(2), 240–247."
  - "Vargha-Khadem, F., Gadian, D. G., Watkins, K. E., et al. (1997). [Differential effects of early hippocampal pathology on episodic and semantic memory](https://doi.org/10.1126/science.277.5324.376). Science, 277(5324), 376–380."
  - "Patterson, K., Nestor, P. J., & Rogers, T. T. (2007). [Where do you know what you know? The representation of semantic knowledge in the human brain](https://doi.org/10.1038/nrn2277). Nature Reviews Neuroscience, 8(12), 976–987."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., et al. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532(7600), 453–458."
near: [episodic-memory, embedding, encoding-model, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-semantic-memory.png
og_image_alt: "Семантическая память, как мозг хранит знания о мире"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/semantic-memory.liquid %}

## Знаете, но не помните, откуда

Столица Японии — Токио. День, когда вы это услышали впервые, вряд ли вспомнится.

Бывает, что память о событиях пострадала, а знания почти не задеты. В 1997 году Фаране Варга-Хадем описала троих молодых людей, у которых в детстве был повреждён [гиппокамп](/glossary/hippocampus/). Они не могли сказать, что было утром, и с трудом находили дорогу. Но ходили в обычную школу, научились читать и писать, а факты усваивали почти так же, как другие дети.

## Дерево знаний

Факты надо как-то разложить по порядку, и в 1969 году Аллан Коллинз и Росс Квиллиан предложили дерево. Канарейка в нём стоит под птицей, а птица под животным. Что птицы летают, не нужно записывать для каждой, достаточно одного раза, у птицы.

```python
is_a = {"canary": "bird", "bird": "animal"}
facts = {"canary": {"sings", "is yellow"}, "bird": {"has wings", "can fly"}, "animal": {"breathes", "eats"}}

def steps(thing, fact):
    """How many links one has to climb to find the fact."""
    n = 0
    while fact not in facts[thing]:
        thing, n = is_a[thing], n + 1
    return n

for fact in ("sings", "can fly", "breathes"):
    print(f"A canary {fact:9s} steps up the tree: {steps('canary', fact)}")
```

<pre class="gl-out" markdown="0"><code>A canary sings     steps up the tree: 0
A canary can fly   steps up the tree: 1
A canary breathes  steps up the tree: 2</code></pre>

Что канарейка (*a canary*) поёт (*sings*), записано прямо у неё, и шагов вверх по дереву (*steps up the tree*) ноль. Что летает (*can fly*), записано на шаг выше, у птицы, а что дышит (*breathes*), ещё выше, у животного. Людей просили как можно быстрее ответить, верны ли такие фразы. С каждым шагом вверх ответ занимал чуть больше времени, разница была меньше десятой доли секунды.

Позже выяснилось, что одного дерева мало. С тем, что малиновка — птица, люди соглашаются быстрее, чем с тем, что пингвин — птица, хотя от обоих до птицы один шаг. Типичные примеры мы помним лучше. Поэтому теперь учёные говорят о сети, где связи бывают разной силы.

## Когда знания уходят

При семантической деменции эта память понемногу пропадает. Один такой больной ехал с женой по сельской дороге, по которой они ездили редко, и напоминал ей, где свернуть. А потом показал на овец в поле и спросил: «Что это такое?»

Сначала исчезают редкие понятия, затем различия между обычными. Пациент может назвать лошадью и зебру, и козу, а позже сказать просто «животное».

## Слова на коре мозга

Где именно в мозге лежат понятия, в 2016 году искали Александр Хут и лаборатория Джека Галланта. Люди часами слушали рассказы в сканере, а учёные выясняли, на какие слова откликается каждый маленький участок коры. Получилась карта, где в одном месте живут числа, в другом слова о людях, в третьем слова о местах. У разных людей такие карты похожи.

Построить её помогли векторы, то есть списки чисел, которые у близких по смыслу слов тоже близки. Их называют [эмбеддингами](/glossary/embedding/). Похожим образом хранят знания языковые модели, хотя специально по смыслу их никто не раскладывал.
