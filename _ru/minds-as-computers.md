---
layout: post
lang: ru
permalink: /ru/blog/2025/minds-as-computers/
title: "Компьютер ли наш разум?"
date: 2025-04-01 15:00:00
last_updated: 2026-11-02
description: "По вычислительной теории разум — это программа, которая работает на мозге. Доводы за и против, от «Китайской комнаты» до языковых моделей"
seo_title: "Компьютер ли наш разум? Вычислительная теория разума"
tags: [cognitive-science, philosophy-of-mind, symbolic-systems, language-of-thought]
categories: [cognitive-science, philosophy]
featured: false
thumbnail: /assets/posts/minds-as-computers/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/minds-as-computers/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Есть теория, по которой да, компьютер. Она называется вычислительной теорией разума: думать — значит вычислять, и разум связан с мозгом так же, как программа с компьютером.

Самое известное возражение придумал философ Джон Сёрл, оно называется «Китайская комната». Сёрл доказал меньше, чем хотел. Но одно он показал точно: по ответам системы нельзя узнать, понимает ли она их. Сегодня это важно, потому что языковые модели уже проходят тест Тьюринга.

Языковые модели учатся только на текстах, но внутри одной из них названия цветов расположены похоже на сами цвета. А трансформер после обучения сочетает слова по незнакомой грамматике не хуже людей, хотя Джерри Фодор и Зенон Пылишин сомневались, что нейросети на это способны.

</aside>

Компьютер ли наш разум? Давайте сначала наоборот: сойдёт ли компьютер за человека? В 1950 году Алан Тьюринг предсказал, что лет через пятьдесят компьютеры станут «играть в имитацию так хорошо, что средний судья после пяти минут расспросов будет угадывать верно с вероятностью не больше 70 %»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Turing, A. M. (1950). Computing machinery and intelligence. Mind, 59(236), 433–460.">1</a>]</sup>.

Со сроком он ошибся на четверть века, с кем не бывает. Зато машины справились даже лучше: Тьюрингу хватило бы, чтобы судью обманули в 30 % случаев. В 2025 году Кэмерон Джонс и Бенджамин Берген провели эту игру так, как он её описал: судья пять минут переписывается сразу с человеком и с машиной, а потом говорит, кто из них кто.

GPT-4.5 попросили изображать «молодого интроверта, который разбирается в интернет-культуре и говорит на сленге», и судьи приняли её за человека в 73 % случаев. Настоящего человека, который переписывался с ними в той же игре, они узнали только в 27 % случаев<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Jones, C. R., &amp; Bergen, B. K. (2025). Large language models pass the Turing test. arXiv:2503.23674.">2</a>]</sup>. Обидно, наверное.

Для сравнения взяли и ELIZA, программу Джозефа Вейценбаума 1966 года. Она просто превращает ваши фразы в вопросы, вот и весь интеллект. И всё равно в 23 % случаев её приняли за человека<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Weizenbaum, J. (1966). ELIZA: a computer program for the study of natural language communication between man and machine. Communications of the ACM, 9(1), 36–45.">3</a>]</sup>.

Ну хорошо, тест машина проходит. И что, она теперь думает? Смотря что называть мышлением. Последние восемьдесят лет самый влиятельный ответ такой: думать — значит вычислять, и разум связан с мозгом так же, как программа с компьютером.

Это и есть *вычислительная теория разума*. С неё началась когнитивная наука, и спорят с ней ровно столько же.

Главное возражение такое. Компьютер работает с символами и смотрит только на их форму. Может ли он при этом понимать, что они значат?

## Нейроны и логика
{: id="logic-in-the-nervous-system"}

В 1943 году, когда компьютеров почти не было, нейрофизиолог Уоррен Мак-Каллок и логик Уолтер Питтс напечатали статью «Логическое исчисление идей, относящихся к нервной активности»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5, 115–133.">4</a>]</sup>.

Они сильно упростили нейрон. В их модели он складывает входные сигналы с разными весами и срабатывает, если сумма достигла порога.

Из таких элементов можно сделать И, ИЛИ и НЕ, а с их помощью записать любую логическую функцию:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/mcculloch-pitts-light.png" width="760" alt="Три элемента Мак-Каллока и Питтса вычисляют И, ИЛИ и НЕ. Каждый складывает свои взвешенные входы и срабатывает, если сумма достигает порога. Веса 1 и 1 при пороге 2 дают И, при пороге 1 дают ИЛИ; вес −1 при пороге 0 даёт НЕ. Таблицы истинности получены запуском самих элементов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/mcculloch-pitts-dark.png" width="760" alt="Три элемента Мак-Каллока и Питтса вычисляют И, ИЛИ и НЕ. Каждый складывает свои взвешенные входы и срабатывает, если сумма достигает порога. Веса 1 и 1 при пороге 2 дают И, при пороге 1 дают ИЛИ; вес −1 при пороге 0 даёт НЕ. Таблицы истинности получены запуском самих элементов" loading="lazy">

На живой нейрон это почти не похоже, и авторы прекрасно это знали. Им было важно другое. Если нейроны вычисляют логические функции, то мозг можно считать логической машиной, а мысль — вычислением, которое она выполняет.

За семь лет до этого Тьюринг описал универсальную машину. Она может выполнить любое вычисление, если его удалось записать в виде правил<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Turing, A. M. (1936). On computable numbers, with an application to the Entscheidungsproblem. Proceedings of the London Mathematical Society, s2-42(1), 230–265.">5</a>]</sup>. Из этих двух статей и появилась идея, с которой началась когнитивная наука: мозг работает как компьютер, а разум — это то, что он вычисляет.

## Задача про волка, козу и капусту
{: id="symbols-and-search"}

Точнее всех эту идею сформулировали Аллен Ньюэлл и Герберт Саймон. Ещё в 1956 году их программа Logic Theorist доказывала теоремы из *Principia Mathematica*. А через двадцать лет, в лекции по случаю премии Тьюринга, они предложили гипотезу, которую можно проверить на опыте<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Newell, A., &amp; Simon, H. A. (1976). Computer science as empirical inquiry: symbols and search. Communications of the ACM, 19(3), 113–126.">6</a>]</sup>:

<blockquote class="pull" markdown="1">
Физическая символьная система располагает необходимыми и достаточными средствами для разумного действия в самом общем смысле.

<cite>Аллен Ньюэлл и Герберт Саймон, 1976</cite>
</blockquote>

*Физическая символьная система* — это машина, которая хранит символы, составляет из них выражения и умеет эти выражения менять. «Необходимые» значит, что всё разумное, и человек тоже, устроено как такая система. «Достаточные» значит, что большая и правильно устроенная система этого вида будет разумной.

Посмотрим, как это выглядит на практике. Возьмём задачу из сборника «Задачи для изощрения ума юношей», который почти наверняка составил Алкуин Йоркский около 800 года ([MacTutor](https://mathshistory.st-andrews.ac.uk/HistTopics/Alcuin_book/)).

Человеку надо перевезти через реку волка, козу и капусту, но в лодку вместе с ним помещается только кто-то один. Если оставить их без присмотра, волк съест козу, а коза съест капусту. Ну, вы помните.

Программа записывает каждую расстановку по берегам как отдельное выражение. Ещё у неё есть правило, по которому одна расстановка превращается в другую. Решить задачу — значит найти путь от первой расстановки к последней:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/river-light.png" width="760" alt="Задача о волке, козе и капусте решается поиском пути. Показаны 10 безопасных расстановок человека, волка, козы и капусты из 16 возможных и переправы между ними. Поиск в ширину добирается до другого берега за 7 переправ двумя путями, которые отличаются только одним: в первом раньше перевозят волка, во втором капусту" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/river-dark.png" width="760" alt="Задача о волке, козе и капусте решается поиском пути. Показаны 10 безопасных расстановок человека, волка, козы и капусты из 16 возможных и переправы между ними. Поиск в ширину добирается до другого берега за 7 переправ двумя путями, которые отличаются только одним: в первом раньше перевозят волка, во втором капусту" loading="lazy">

По Ньюэллу и Саймону, человек решает такую задачу точно так же, просто здесь каждый шаг записан подробно.

## На каком языке мы думаем
{: id="a-language-of-thought"}

Философ Джерри Фодор применил эту гипотезу к обычной психологии<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Fodor, J. A. (1975). The Language of Thought. Crowell; Harvard University Press.">7</a>]</sup>. Мы объясняем поступки убеждениями и желаниями: она взяла зонт, потому что думала, что пойдёт дождь, и не хотела промокнуть.

Фодор считал, что такие объяснения работают, потому что они верны буквально. Убеждения и желания — это настоящие состояния мозга, и устроены они как предложения на внутреннем языке. Этот язык он назвал *языком мысли*.

Хорошо, но как мысль о дожде заставляет нас взять зонт? Ответ Фодор нашёл в логике.

Программа, которая проверяет доказательства, не понимает формул и смотрит только на их форму. Но правила подобраны так, что из верных утверждений всегда получаются верные.

Если разум работает так же, то одни мысли вызывают другие благодаря своей форме, а смысл при этом сохраняется.

Вот простой пример из учебника Хосе Луиса Бермудеса *Cognitive Science*<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Bermúdez, J. L. (2014). Cognitive Science: An Introduction to the Science of the Mind (2nd ed.). Cambridge University Press.">8</a>]</sup>. Пусть $$Ga$$ означает, что Джорджина высокая, а $$Fa$$ означает, что она рыжая.

Одно правило соединяет два предложения знаком $$\wedge$$ («и»). Другое позволяет перейти от «Джорджина высокая и рыжая» к «кто-то высокий и рыжий». Что именно означают $$G$$, $$F$$ и $$a$$, для этих правил не важно:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/derivation-light.png" width="760" alt="Правила вывода следуют форме, а истина при этом сохраняется. Из Ga и Fa правило конъюнкции даёт (Ga ∧ Fa), а введение квантора существования даёт ∃x (Gx ∧ Fx). Из 16 способов приписать G и F двум людям посылки истинны в 4, и заключение истинно в каждом из них. Некорректное правило, по которому из ∃x (Gx ∧ Fx) следует Gb, подводит в 2 мирах" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/derivation-dark.png" width="760" alt="Правила вывода следуют форме, а истина при этом сохраняется. Из Ga и Fa правило конъюнкции даёт (Ga ∧ Fa), а введение квантора существования даёт ∃x (Gx ∧ Fx). Из 16 способов приписать G и F двум людям посылки истинны в 4, и заключение истинно в каждом из них. Некорректное правило, по которому из ∃x (Gx ∧ Fx) следует Gb, подводит в 2 мирах" loading="lazy">

Справа на рисунке проверка: в каком бы случае мы ни применили эти правила, из правды никогда не получится неправда.

А вот плохое правило: если кто-то высокий и рыжий, значит, высокий именно второй человек, b. Да с чего бы?

Позже Фодор и Зенон Пылишин использовали эту идею в споре с нейронными сетями, которые тогда становились популярными<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Fodor, J. A., &amp; Pylyshyn, Z. W. (1988). Connectionism and cognitive architecture: a critical analysis. Cognition, 28(1–2), 3–71.">9</a>]</sup>. Они говорили, что мышление *систематично*: «не бывает людей, которые понимают предложение „Джон любит девушку“ и не понимают предложения „девушка любит Джона“». Если мы думаем на языке с правилами, то так и должно быть.

А как быть с сетью, которая просто запоминает связи? Либо внутри неё возникает такой же язык, и тогда сеть только выполняет его правила, либо систематичной она не будет. Вывод они сделали резкий: «разум по своему общему устройству не может быть коннекционистской сетью», то есть сетью из нейронов и связей между ними.

## Что значит «разум — это компьютер»
{: id="the-same-question-at-three-levels"}

Вообще-то эту фразу можно понять тремя способами, и в спорах их вечно путают. Различать их предложил Дэвид Марр, исследователь зрения<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Marr, D. (1982). Vision. W. H. Freeman.">10</a>]</sup>.

Первый уровень Марр назвал *вычислительной теорией*. Он отвечает на вопрос, что вычисляется и зачем. Кассовый аппарат складывает, потому что итог не должен зависеть от того, в каком порядке вы выложите покупки.

Второй уровень, *представление и алгоритм*, отвечает на вопрос, как это делается, например в десятичных числах или в двоичных.

Третий, *реализация*, описывает, что выполняет работу физически: транзисторы или нейроны.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/marr-light.png" width="760" alt="Три уровня объяснения по Марру для кассы и для задачи о переправе. Вычислительная теория: касса складывает, потому что сумма не должна зависеть от порядка и группировки, а через реку надо переправляться так, чтобы опасная пара не осталась наедине. Представление и алгоритм: десятичные цифры с переносом; расстановки по берегам и поиск в ширину. Реализация: шестерни или транзисторы; Python на ноутбуке или нейроны ребёнка" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/marr-dark.png" width="760" alt="Три уровня объяснения по Марру для кассы и для задачи о переправе. Вычислительная теория: касса складывает, потому что сумма не должна зависеть от порядка и группировки, а через реку надо переправляться так, чтобы опасная пара не осталась наедине. Представление и алгоритм: десятичные цифры с переносом; расстановки по берегам и поиск в ширину. Реализация: шестерни или транзисторы; Python на ноутбуке или нейроны ребёнка" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Частая ошибка</p>

Вычислительная теория разума говорит только о первых двух уровнях. Нейроны не похожи на транзисторы, но ей это не противоречит. Поэтому фраза «но ведь мозг не фон-неймановский компьютер» ничего не опровергает. Да никто всерьёз и не говорил, что он фон-неймановский.
</div>

## Китайская комната
{: id="the-chinese-room"}

В 1980 году Джон Сёрл предложил мысленный эксперимент<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Searle, J. R. (1980). Minds, brains, and programs. Behavioral and Brain Sciences, 3(3), 417–457.">11</a>]</sup>. Представьте, что вас заперли в комнате с китайскими иероглифами и книгой правил на английском языке.

Вам передают вопросы на китайском. Вы находите в книге такие же знаки, читаете, какие нужно отправить в ответ, и отправляете.

Ответы такие хорошие, что китайцы уверены: внутри кто-то знает их язык. А вы по-китайски вообще ни слова.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/chinese-room-light.png" width="760" alt="Человек в «Китайской комнате» отвечает по-китайски, не зная языка. Через щель приходит вопрос 你会说中文吗？ («Вы говорите по-китайски?»). Человек находит такие же знаки в своде правил, написанном по-английски, и отправляет обратно те, что велит книга: 会，说得很流利。 («Да, свободно»). Снаружи кажется, что комната понимает китайский" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/chinese-room-dark.png" width="760" alt="Человек в «Китайской комнате» отвечает по-китайски, не зная языка. Через щель приходит вопрос 你会说中文吗？ («Вы говорите по-китайски?»). Человек находит такие же знаки в своде правил, написанном по-английски, и отправляет обратно те, что велит книга: 会，说得很流利。 («Да, свободно»). Снаружи кажется, что комната понимает китайский" loading="lazy">

Комната выполняет программу для понимания китайского, но никто в ней китайского не понимает. Отсюда Сёрл делает вывод, что для понимания недостаточно выполнять программу.

Он не возражал против того, чтобы моделировать разум на компьютере. Он спорил с тем, что назвал *сильным ИИ*, то есть с идеей, что компьютер с подходящей программой действительно обладает разумом.

В той же статье Сёрл собрал возражения и ответил на каждое.

*Китайский понимаете не вы, а вся система, то есть вы вместе с книгой и бумагой.* Тогда выучите книгу наизусть, отвечает Сёрл, и ищите знаки в уме. Теперь вся система у вас в голове, а китайского вы по-прежнему не понимаете.

*Поместите программу в робота с камерами и руками, и её символы будут связаны с вещами.* Но от камер человеку в комнате приходят такие же непонятные символы, и моторам он тоже отправляет символы. Китайский он от этого не выучит.

*Пусть программа повторяет работу нейронов человека, который говорит по-китайски.* Сёрл предлагает представить вместо нейронов водопроводные трубы с вентилями, которые крутит тот же человек. Он по-китайски по-прежнему не понимает. Трубы тоже.

Позже Сёрл придумал похожий пример для нейронных сетей, «китайский спортзал». В нём много людей, которые говорят только по-английски, и каждый выполняет работу одного элемента сети. И опять никто не понимает китайского<sup class="cite">[<a href="#ref-13" id="cite-12" data-ref="13" aria-label="Источник 13: Searle, J. R. (1990). Is the brain&#x27;s mind a computer program? Scientific American, 262(1), 26–31.">13</a>]</sup>.

Спорят об этом до сих пор. Пол и Патриция Чёрчленд отвечают, что в случае с большими системами интуиция часто ошибается. Если махать магнитом в тёмной комнате, появятся электромагнитные волны, но слишком медленные, чтобы их увидеть. Вы скажете, что свет никак не связан с электромагнетизмом, и будете неправы<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Churchland, P. M., &amp; Churchland, P. S. (1990). Could a machine think? Scientific American, 262(1), 32–37.">12</a>]</sup>.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Сёрл доказал меньше, чем хотел, но и это важно: по одному поведению нельзя узнать, понимает ли система. Ещё в 1980 году он писал, что «могут существовать две „системы“, которые обе проходят тест Тьюринга, но понимает лишь одна из них».
</div>

## Откуда у слов берётся смысл
{: id="where-do-symbols-get-their-meaning"}

Представьте, что вы учите китайский по словарю, где одни китайские слова объясняются другими китайскими словами. Ищете одно слово, а там ещё пять непонятных. И так без конца.

Стеван Харнад назвал это *проблемой заземления символов*<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Harnad, S. (1990). The symbol grounding problem. Physica D, 42(1–3), 335–346.">14</a>]</sup>: как символы связаны с вещами в мире, а не только друг с другом? Сам он считал, что хотя бы часть символов должна опираться на восприятие.

Языковые модели тоже учатся только на текстах, как будто у них есть лишь такой словарь, просто огромный. По Харнаду, связи с миром у их слов быть не должно.

Эмили Бендер и Александр Коллер объясняют то же самое на примере осьминога. Он подключился к телеграфному кабелю между двумя островами и научился отвечать за одного из собеседников. Всё идёт прекрасно, пока осьминога не попросят помочь отбиться от медведя<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Bender, E. M., &amp; Koller, A. (2020). Climbing towards NLU: on meaning, form, and understanding in the age of data. ACL.">15</a>]</sup>. По одной только форме слов, считают авторы, их смысл не выучить.

Но кое-что о мире из слов узнать всё-таки можно, и вы можете проверить это сами. Возьмём пятьдесят английских названий цветов и цвета, которые люди под ними понимают. Их можно узнать из интернет-опроса, где за 222 500 сеансов цвета назвали больше пяти миллионов раз<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Munroe, R. (2010). Color survey results; the names and colours: rgb.txt, public domain.">16</a>]</sup>.

Расположим цвета в CIELAB. Это пространство, где расстояние между двумя цветами показывает, насколько разными они кажутся глазу.

Потом возьмём Qwen2.5-1.5B, модель, которая никогда не видела цвета, и дадим ей каждое название в составе предложения. Осталось сравнить расстояния между её внутренними состояниями с расстояниями между цветами:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/color-map-light.png" width="760" alt="Пятьдесят названий цветов расставлены дважды, по самим цветам и по состояниям модели. Слева цвета в пространстве CIELAB, справа скрытые состояния Qwen2.5-1.5B-Instruct в слое 12, подогнанные к CIELAB поворотом и изменением масштаба. Синие, фиолетовые и красные остались среди своих; согласие двух наборов расстояний, ρ Спирмена, равно 0,38" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/color-map-dark.png" width="760" alt="Пятьдесят названий цветов расставлены дважды, по самим цветам и по состояниям модели. Слева цвета в пространстве CIELAB, справа скрытые состояния Qwen2.5-1.5B-Instruct в слое 12, подогнанные к CIELAB поворотом и изменением масштаба. Синие, фиолетовые и красные остались среди своих; согласие двух наборов расстояний, ρ Спирмена, равно 0,38" loading="lazy">

Совпадает не идеально, но совпадает же. Синие оттенки оказались рядом с синими, красные рядом с красными и розовыми, а teal, цвет морской волны, попал между зелёным и синим.

<p class="takeaway" markdown="1">Ранговая корреляция между расстояниями у модели и расстояниями между цветами равна 0,38. Для проверки мы 2000 раз случайно перемешали слова и ни разу не получили ничего близкого.</p>

Так получается не в одном слое, а во многих, начиная с шестого:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/color-layers-light.png" width="760" alt="Сходство с расположением цветов есть в слоях с шестого, а в последнем становится слабее. Показано согласие расстояний у модели с расстояниями в CIELAB по слоям. На эмбеддинге ρ Спирмена около 0,1, с шестого слоя держится примерно между 0,3 и 0,4, на последнем падает до 0,18; у перемешанных слов 99 % значений ниже 0,07" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/color-layers-dark.png" width="760" alt="Сходство с расположением цветов есть в слоях с шестого, а в последнем становится слабее. Показано согласие расстояний у модели с расстояниями в CIELAB по слоям. На эмбеддинге ρ Спирмена около 0,1, с шестого слоя держится примерно между 0,3 и 0,4, на последнем падает до 0,18; у перемешанных слов 99 % значений ниже 0,07" loading="lazy">

[Abdou и др. (2021)](https://aclanthology.org/2021.conll-1.9/) нашли такое же соответствие у нескольких языковых моделей. Оно небольшое, но значимое. А когда GPT-4 по одним названиям оценивает, насколько похожи два цвета, её ответы близки к ответам людей (корреляция r = 0,79)<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Marjieh, R., et al. (2024). Large language models predict human sensory judgments across six modalities. Scientific Reports, 14, 21445.">17</a>]</sup>.

Так что со словарём сравнивать не совсем честно. Тексты-то писали люди, и писали они о мире. В том числе о том, что цвет морской волны находится между зелёным и синим.

То же самое видно у людей, слепых от рождения. Если спросить их, насколько похожи названия разных цветов, их ответы напоминают цветовое пространство зрячих<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Источник 18: Saysani, A., Corballis, M. C., &amp; Corballis, P. M. (2018). Colour envisioned: concepts of colour in the blind and sighted. Visual Cognition, 26(5), 382–392.">18</a>]</sup>. И зачем нужны цвета, они понимают так же, как зрячие, потому что научились этому, «живя среди людей, которые говорят о цвете»<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Источник 19: Kim, J. S., Aheimer, B., Montané Manrara, V., &amp; Bedny, M. (2021). Shared understanding of color among sighted and blind adults. PNAS, 118(33), e2020192118.">19</a>]</sup>.

Сёрла это, конечно, не опровергает. Модель может знать, какие цвета похожи, и ничего при этом не чувствовать. Но мне теперь интереснее другое: сколько смысла можно узнать из одних слов, а для чего нужен собственный опыт.

## Что показали нейронные сети
{: id="networks-systematicity-and-language-models"}

Утверждение Фодора и Пылишина со временем удалось проверить на опыте. В 2018 году Бренден Лейк и Марко Барони составили SCAN, набор команд вроде «прыгни дважды и иди налево», и обучили сети переводить их в последовательность действий<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Источник 20: Lake, B., &amp; Baroni, M. (2018). Generalization without systematicity. ICML.">20</a>]</sup>.

Когда команды для проверки выбрали случайно, лучшая сеть верно выполнила 99,8 % из них.

Потом задачу усложнили: при обучении команда «прыгни» встречалась только отдельно, а на проверке её нужно было сочетать с другими словами. И лучшая сеть справилась с 1,2 % команд. Да, неловко вышло. Фодор был бы доволен.

Через пять лет те же авторы обучили обычный трансформер на множестве маленьких задач. В каждой была своя выдуманная грамматика, и слова нужно было сочетать по её правилам. На новой задаче он отвечал верно так же часто, как люди, или чаще<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Источник 21: Lake, B. M., &amp; Baroni, M. (2023). Human-like systematic generalization through a meta-learning neural network. Nature, 623, 115–121.">21</a>]</sup>.

Систематичность не закладывали в него заранее, она появилась после обучения. Правда, авторы сами пишут, что с более длинными ответами и новыми построениями фраз он пока не справляется.

А вот ещё история. Трансформер обучили на записях ходов в настольной игре «Отелло» и ни разу не показали ему доску.

Но положение фишек всё равно можно найти внутри модели и даже изменить. Если переставить там фишку, модель выберет другие ходы, как будто и на доске фишки стоят иначе<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Источник 22: Li, K., et al. (2023). Emergent world representations: exploring a sequence model trained on a synthetic task. ICLR.">22</a>]</sup>.

Найти положение фишек помогает линейный пробник, то есть одна матрица, которую обучили читать состояния модели. Если делить фишки не на чёрные и белые, а на свои и чужие, она определяет их с точностью 99,6 %<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Источник 23: Nanda, N., Lee, A., &amp; Wattenberg, M. (2023). Emergent linear representations in world models of self-supervised sequence models. BlackboxNLP.">23</a>]</sup>.

Да, «Отелло» — простая игра, и о связи слов с миром этот опыт ничего не говорит. Но он показывает, что такая сеть создаёт внутри себя структуру и пользуется ею в вычислениях. Это ближе к требованиям Фодора, чем ожидали обе стороны спора.

## Чем мозг отличается от компьютера
{: id="what-the-metaphor-leaves-out"}

У вычислительной теории всегда были критики, которые считали, что она упускает важное. Хьюберт Дрейфус с 1970-х годов доказывал, что многие человеческие навыки связаны с телом и записать их в виде правил нельзя<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Источник 24: Dreyfus, H. L. (1972). What Computers Can&#x27;t Do. Harper &amp; Row.">24</a>]</sup>. Франсиско Варела, Эван Томпсон и Элеонора Рош тоже считали главным тело и его действия, их подход называется энактивизмом<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Источник 25: Varela, F. J., Thompson, E., &amp; Rosch, E. (1991). The Embodied Mind. MIT Press.">25</a>]</sup>.

А теории *предсказывающей обработки* говорят, что мозг предсказывает собственные ощущения и учится на ошибках<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Источник 26: Clark, A. (2013). Whatever next? Predictive brains, situated agents, and the future of cognitive science. Behavioral and Brain Sciences, 36(3), 181–204.">26</a>, <a href="#ref-27" id="cite-27" data-ref="27" aria-label="Источник 27: Friston, K. (2010). The free-energy principle: a unified brain theory? Nature Reviews Neuroscience, 11(2), 127–138.">27</a>]</sup>.

Но большинство этих теорий на первых двух уровнях Марра всё равно вычислительные. Они спорят о том, что именно вычисляет разум, и не сомневаются, что он вообще занят вычислением.

А вот физически мозг действительно сильно отличается от компьютера. В нём около 86 млрд нейронов<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Источник 28: Azevedo, F. A. C., et al. (2009). Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain. Journal of Comparative Neurology, 513(5), 532–541.">28</a>]</sup>. Он весит около 2 % тела, а кислорода забирает около 20 %<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Источник 29: Raichle, M. E., &amp; Gusnard, D. A. (2002). Appraising the brain&#x27;s energy budget. PNAS, 99(16), 10237–10239.">29</a>]</sup>. Это примерно 20 ватт, «сущая мелочь, если учесть, что компьютеру, на котором печатается эта статья, нужно 80 Вт», как писал физик Виджай Баласубраманьян<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Источник 30: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">30</a>]</sup>.

Ну и вернёмся к тесту Тьюринга. Судьи, которые приняли GPT-4.5 за человека, видели только ответы, а отвечала она так, как ответил бы человек.

Тьюринг предложил эту игру, потому что вопрос «Могут ли машины мыслить?» казался ему «слишком бессмысленным, чтобы его обсуждать», а судить тогда можно было только по поведению.

Через семьдесят пять лет мы можем посмотреть, что происходит внутри модели, и найти там доску «Отелло» или расположение цветов. Понимает ли она хоть что-нибудь? Пока не знаем. Но теперь это хотя бы можно изучать.

## Источники
{: id="references"}

1. {:#ref-1} Turing, A. M. (1950). [Computing machinery and intelligence](https://doi.org/10.1093/mind/LIX.236.433). *Mind*, 59(236), 433–460. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Jones, C. R., & Bergen, B. K. (2025). [Large language models pass the Turing test](https://arxiv.org/abs/2503.23674). arXiv:2503.23674. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Weizenbaum, J. (1966). [ELIZA: a computer program for the study of natural language communication between man and machine](https://doi.org/10.1145/365153.365168). *Communications of the ACM*, 9(1), 36–45. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics*, 5, 115–133. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Turing, A. M. (1936). [On computable numbers, with an application to the Entscheidungsproblem](https://doi.org/10.1112/plms/s2-42.1.230). *Proceedings of the London Mathematical Society*, s2-42(1), 230–265. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Newell, A., & Simon, H. A. (1976). [Computer science as empirical inquiry: symbols and search](https://doi.org/10.1145/360018.360022). *Communications of the ACM*, 19(3), 113–126. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Fodor, J. A. (1975). [*The Language of Thought*](https://archive.org/details/languageofthough0000fodo). Crowell; Harvard University Press. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Bermúdez, J. L. (2014). [*Cognitive Science: An Introduction to the Science of the Mind*](https://archive.org/details/cognitivescience0000berm) (2-е изд.). Cambridge University Press. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Fodor, J. A., & Pylyshyn, Z. W. (1988). [Connectionism and cognitive architecture: a critical analysis](https://doi.org/10.1016/0010-0277%2888%2990031-5). *Cognition*, 28(1–2), 3–71. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Marr, D. (1982). [*Vision*](https://archive.org/details/vision00davi). W. H. Freeman. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Churchland, P. M., & Churchland, P. S. (1990). [Could a machine think?](https://doi.org/10.1038/scientificamerican0190-32) *Scientific American*, 262(1), 32–37. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Searle, J. R. (1990). [Is the brain's mind a computer program?](https://doi.org/10.1038/scientificamerican0190-26) *Scientific American*, 262(1), 26–31. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). *Physica D*, 42(1–3), 335–346. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Bender, E. M., & Koller, A. (2020). [Climbing towards NLU: on meaning, form, and understanding in the age of data](https://aclanthology.org/2020.acl-main.463/). *ACL*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Munroe, R. (2010). [Color survey results](https://blog.xkcd.com/2010/05/03/color-survey-results/); названия и цвета: [rgb.txt](https://xkcd.com/color/rgb.txt), общественное достояние. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Marjieh, R., et al. (2024). [Large language models predict human sensory judgments across six modalities](https://doi.org/10.1038/s41598-024-72071-1). *Scientific Reports*, 14, 21445. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Saysani, A., Corballis, M. C., & Corballis, P. M. (2018). [Colour envisioned: concepts of colour in the blind and sighted](https://doi.org/10.1080/13506285.2018.1465148). *Visual Cognition*, 26(5), 382–392. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Kim, J. S., Aheimer, B., Montané Manrara, V., & Bedny, M. (2021). [Shared understanding of color among sighted and blind adults](https://doi.org/10.1073/pnas.2020192118). *PNAS*, 118(33), e2020192118. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Lake, B., & Baroni, M. (2018). [Generalization without systematicity](https://proceedings.mlr.press/v80/lake18a.html). *ICML*. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Lake, B. M., & Baroni, M. (2023). [Human-like systematic generalization through a meta-learning neural network](https://doi.org/10.1038/s41586-023-06668-3). *Nature*, 623, 115–121. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Li, K., et al. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382). *ICLR*. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Nanda, N., Lee, A., & Wattenberg, M. (2023). [Emergent linear representations in world models of self-supervised sequence models](https://aclanthology.org/2023.blackboxnlp-1.2/). *BlackboxNLP*. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Dreyfus, H. L. (1972). [*What Computers Can't Do*](https://archive.org/details/whatcomputerscan00dreyrich). Harper & Row. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Varela, F. J., Thompson, E., & Rosch, E. (1991). [*The Embodied Mind*](https://archive.org/details/embodiedmindcogn0000vare). MIT Press. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Clark, A. (2013). [Whatever next? Predictive brains, situated agents, and the future of cognitive science](https://doi.org/10.1017/S0140525X12000477). *Behavioral and Brain Sciences*, 36(3), 181–204. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience*, 11(2), 127–138. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Azevedo, F. A. C., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology*, 513(5), 532–541. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
29. {:#ref-29} Raichle, M. E., & Gusnard, D. A. (2002). [Appraising the brain's energy budget](https://doi.org/10.1073/pnas.172399499). *PNAS*, 99(16), 10237–10239. <a class="ref-back" href="#cite-29" aria-label="Вернуться к тексту">&#8617;</a>
30. {:#ref-30} Balasubramanian, V. (2021). [Brain power](https://doi.org/10.1073/pnas.2107022118). *PNAS*, 118(32), e2107022118. <a class="ref-back" href="#cite-30" aria-label="Вернуться к тексту">&#8617;</a>
31. {:#ref-31} Abdou, M., et al. (2021). [Can language models encode perceptual structure without grounding? A case study in color](https://aclanthology.org/2021.conll-1.9/). *CoNLL*.
32. {:#ref-32} Stanford Encyclopedia of Philosophy: [The Computational Theory of Mind](https://plato.stanford.edu/entries/computational-mind/), [The Chinese Room Argument](https://plato.stanford.edu/entries/chinese-room/), [The Language of Thought Hypothesis](https://plato.stanford.edu/entries/language-thought/), [Connectionism](https://plato.stanford.edu/entries/connectionism/).
{: .tfs-refs}

Измерение цвета в Qwen2.5-1.5B и рисунки лежат в папке [articles/minds_as_computers](https://github.com/mlsamurai/articles/tree/main/minds_as_computers).

{% endraw %}
