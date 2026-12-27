---
layout: page
title: о блоге
permalink: /ru/about/
seo_title: О блоге
full_title: О блоге Models of Mind
seo_description: "Models of Mind спрашивает, как люди и машины видят, решают и понимают. Модели, написанные с нуля, открытый код и три бесплатных курса."
# the questions of _pages/about.md in the same order; their posts are taken from there
questions:
  - Правда ли, что разум и есть компьютер?
  - Почему быть нами вообще на что-то похоже?
  - Может ли машине прийти в голову новая мысль?
  - Можно ли решать, ничего не чувствуя?
  - Разумно ли быть добрым?
  - Когда толпа ставит на будущее, часто ли она права?
---

{% assign english = site.pages | where: 'url', '/about/' | first %}

<div class="about" markdown="1">

# О блоге Models of Mind

Слова «модель разума» можно понять двояко. У психологов это теория о том, как человек видит, помнит и решает. В машинном обучении это сеть, которая читает, смотрит и слушает и которую до конца не понимает никто, даже те, кто её построил. Блог посвящён и тому и другому, потому что одно уже начало объяснять другое.

Языковые модели [предсказывают работу речевых зон мозга](/blog/2026/brain-and-ai-models/) точнее, чем всё, что нейробиологи построили вручную. Чтобы повторить поведение одного [нейрона коры](/blog/2026/cognitive-science-02-biological-neuron/), пусть и смоделированного, нужна сеть из семи слоёв. А модель, которую спросили о [тесно стоящих буквах](/blog/2026/cognitive-science-05-attention-binding/), приписывает одной цвет другой, и точно так же ошибаются люди, если буквы мелькнули на долю секунды.

Кто из тех, кто занимается ИИ, не надеется втайне решить проблему сознания? Я тоже надеюсь. А пока пишу модели с нуля, ставлю опыты и [выкладываю код](https://github.com/mlsamurai/articles). Трансформер сверяю с опубликованными весами, теорию с доводами обеих сторон, обещания [торговых ботов](/blog/2026/ai-crypto-trading/) с ценами за шесть лет. Если данные [сначала провели меня саму](/blog/2026/polymarket-accuracy/#the-volume-trap-why-big-markets-seem-to-underprice-longshots), в статье сказано, как именно.

## Вопросы, к которым я возвращаюсь

<ul class="about-questions">
{% for q in english.questions %}{% assign ru_url = q.url | prepend: '/ru' %}{% assign text = site.ru | where: 'url', ru_url | first %}<li><a href="{{ q.url | relative_url }}"><span class="about-picture">{% include cover_img.liquid src=text.thumbnail plate=true lazy=true %}</span>{{ page.questions[forloop.index0] }}</a></li>
{% endfor %}</ul>

Если хочется пройти всё по порядку, начните с [бесплатных курсов](/teaching/). Два из них о трансформерах, третий о когнитивной науке, и к каждому уроку есть ноутбук, который можно запустить самому.

Меня зовут [Ева Королева](https://evakoroleva.com/ru/), я инженер машинного обучения и когнитивист. В [Koroleva Lab](https://korolevalab.com/) делаю программы с ИИ для торговли и кибербезопасности.

</div>
