---
layout: term
permalink: /ru/glossary/theory-of-mind/
term: theory-of-mind
title: "Модель психического"
aka: "Theory of mind, теория разума, ментализация"
seo_title: "Модель психического, как мы понимаем мысли других"
seo_description: "Модель психического — это умение понять, что другой человек может ошибаться. Тест про Салли и Энн, дети, мозг и языковые модели."
answer: "Модель психического — это способность понимать, что у других людей есть свои мысли, желания и знания и что они могут отличаться от наших и от правды. Благодаря ей мы понимаем намёки, обман и шутки. Самый простой тест на неё большинство детей проходит в четыре-пять лет."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Как появилась идея ума как компьютера и чего она не объясняет"
sources:
  - "Premack, D., & Woodruff, G. (1978). [Does the chimpanzee have a theory of mind?](https://doi.org/10.1017/S0140525X00076512) Behavioral and Brain Sciences, 1(4), 515–526."
  - "Wimmer, H., & Perner, J. (1983). [Beliefs about beliefs: representation and constraining function of wrong beliefs in young children's understanding of deception](https://doi.org/10.1016/0010-0277(83)90004-5). Cognition, 13(1), 103–128."
  - "Baron-Cohen, S., Leslie, A. M., & Frith, U. (1985). [Does the autistic child have a \"theory of mind\"?](https://doi.org/10.1016/0010-0277(85)90022-8). Cognition, 21(1), 37–46."
  - "Saxe, R., & Kanwisher, N. (2003). [People thinking about thinking people. The role of the temporo-parietal junction in \"theory of mind\"](https://doi.org/10.1016/S1053-8119(03)00230-1). NeuroImage, 19(4), 1835–1842."
  - "Kosinski, M. (2024). [Evaluating large language models in theory of mind tasks](https://doi.org/10.1073/pnas.2405460121). PNAS, 121(45), e2405460121."
  - "Strachan, J. W. A., Albergo, D., Borghini, G., et al. (2024). [Testing theory of mind in large language models and humans](https://doi.org/10.1038/s41562-024-01882-z). Nature Human Behaviour, 8(7), 1285–1295."
  - "Milton, D. E. M. (2012). [On the ontological status of autism: the ‘double empathy problem’](https://doi.org/10.1080/09687599.2012.710008). Disability & Society, 27(6), 883–887."
near: [mirror-neurons, episodic-memory, executive-function, prisoners-dilemma]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-theory-of-mind.png
og_image_alt: "Модель психического, как мы понимаем мысли других"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/theory-of-mind.liquid %}

## Салли и Энн

Салли кладёт шарик в корзину и уходит гулять. Пока её нет, Энн перекладывает его в коробку. Салли возвращается и хочет поиграть. Где она станет искать шарик?

Для взрослого тут и вопроса нет. Она посмотрит в корзину, ведь она не знает, что шарик переложили. Трёхлетний ребёнок обычно показывает на коробку. Он знает, где шарик, и ему кажется, что это знают все.

Первый такой тест придумали в 1983 году Хайнц Виммер и Йозеф Пернер, в нём мальчик Макси искал свою шоколадку. Дети начинают справляться с ним примерно в четыре-пять лет, причём в очень разных странах.

## Что нужно держать в уме

Чтобы ответить верно, нужно хранить сразу две картины. Одна — это мир, какой он есть. Другая — мир, каким его видит Салли, и меняет её только то, что Салли видела сама.

```python
class Person:
    def __init__(self, name):
        self.name, self.believes = name, {}

    def see(self, thing, place):
        self.believes[thing] = place

sally, anne = Person("Sally"), Person("Anne")
world = {}

def move(thing, place, witnesses):
    world[thing] = place
    for person in witnesses:                                    # only those who are in the room learn about it
        person.see(thing, place)

move("marble", "basket", [sally, anne])
move("marble", "box", [anne])                                   # Sally has gone for a walk

print("the marble is in the", world["marble"])
print("Anne will look in the", anne.believes["marble"])
print("Sally will look in the", sally.believes["marble"])
```

<pre class="gl-out" markdown="0"><code>the marble is in the box
Anne will look in the box
Sally will look in the basket</code></pre>

*The marble is in the box* — шарик в коробке, *Anne will look in the box* — Энн станет искать в коробке, *Sally will look in the basket* — Салли станет искать в корзине. В этой программе у каждого человека отдельный список того, что он думает. Когда шарик перекладывают, об этом узнают только те, кто в комнате. Поэтому список Салли устарел.

Мы делаем это постоянно. Не пересказываем фильм другу, который сидел рядом. Прячем подарок. Понимаем, что «хорошая погодка» под дождём сказано в шутку, ведь собеседник видит тот же дождь и знает, что мы его видим.

## Где это в мозге

Ребекка Сакс и Нэнси Канвишер давали людям в томографе читать короткие истории. В одних было важно, что думает герой, в других — как он выглядит. Участок над ухом и чуть позади него, где сходятся височная и теменная доли, на мысли отвечал гораздо сильнее.

В 1985 году группа Саймона Барона-Коэна обнаружила, что многие аутичные дети отвечают на вопрос о Салли неверно. Долго говорили, что у аутичных людей модели психического нет. Сегодня это считают слишком грубым. Многие из них такие тесты проходят, да и остальные плохо понимают аутичных людей, так что трудность взаимная.

## Есть ли она у языковых моделей?

В 2024 году Михал Косинский дал языковым моделям 40 новых задач такого типа. Ранние модели не решили ни одной. Версия GPT-4 лета 2023 года решила 75 %, примерно столько же, сколько шестилетние дети.

Что это значит, спорят. Модель прочла огромное количество историй, где кто-то ошибается, и могла уловить их общий рисунок. В другом большом исследовании того же года модели справлялись с ложными убеждениями и намёками, но хуже замечали, что кто-то сказал бестактность. Так что верный ответ про Салли — хороший знак, но как модель к нему пришла, он не говорит.

Сам термин родился из вопроса о животных. В 1978 году Дэвид Премак и Гай Вудрафф спросили, есть ли модель психического у шимпанзе. Об этом спорят до сих пор.
