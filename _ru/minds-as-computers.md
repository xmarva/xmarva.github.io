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

На вопрос из заголовка вычислительная теория разума отвечает «да». Мыслить, по ней, значит вычислять, а разум относится к мозгу так же, как программа к машине, на которой она работает.

Самое известное возражение, «Китайская комната» Джона Сёрла, доказывает меньше, чем думал сам Сёрл, но одно оно показывает хорошо: по поведению не решить, понимает ли система хоть что-нибудь. Теперь, когда машина проходит тест Тьюринга, это пригодилось.

Языковые модели учатся на одних текстах, и всё же во внутренних состояниях одной из них нашлась часть геометрии цвета. А трансформер после тренировки сочетает слова по незнакомой грамматике не хуже людей, хотя Фодор и Пылишин сомневались, что нейронной сети такое под силу.

</aside>

Вопрос, не компьютер ли наш разум, удобно сначала перевернуть: сойдёт ли компьютер за человека? В 1950 году Алан Тьюринг ответил предсказанием, да ещё и с числами. Лет через пятьдесят, писал он, компьютеры станут «играть в имитацию так хорошо, что средний судья после пяти минут расспросов будет угадывать верно с вероятностью не больше 70 %»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Turing, A. M. (1950). Computing machinery and intelligence. Mind, 59(236), 433–460.">1</a>]</sup>.

Машины опоздали на четверть века, но норму перевыполнили: по Тьюрингу, хватило бы обмануть судью в 30 % случаев. В 2025 году Кэмерон Джонс и Бенджамин Берген провели игру Тьюринга так, как он её описал: судья пять минут переписывается сразу с двумя собеседниками, человеком и машиной, и должен сказать, кто из них кто.

Когда GPT-4.5 велели изображать «молодого интроверта, который разбирается в интернет-культуре и говорит на сленге», за человека её приняли в 73 % случаев. Настоящего человека в партиях с ней судьи угадывали только в 27 %<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Jones, C. R., &amp; Bergen, B. K. (2025). Large language models pass the Turing test. arXiv:2503.23674.">2</a>]</sup>.

Для контроля взяли и ELIZA, программу Джозефа Вейценбаума 1966 года, которая переделывает ваши фразы в вопросы. За человека её приняли в 23 % случаев. Неплохо для программы, которой под шестьдесят<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Weizenbaum, J. (1966). ELIZA: a computer program for the study of natural language communication between man and machine. Communications of the ACM, 9(1), 36–45.">3</a>]</sup>.

Итак, тест машина проходит. Мыслит ли она? Зависит от того, что считать мышлением. Самый влиятельный ответ последних восьмидесяти лет таков: мыслить — значит вычислять, и разум для мозга то же, что программа для машины.

Это и есть *вычислительная теория разума*. С неё началась когнитивная наука, и нападать на неё стали с первых дней. Нас займёт главный упрёк: может ли система, которая перекладывает символы, глядя только на их форму, хоть что-нибудь при этом иметь в виду?

## Логика в нервной системе
{: id="logic-in-the-nervous-system"}

В 1943 году, когда компьютеров ещё, считай, не было, нейрофизиолог Уоррен Мак-Каллок и логик Уолтер Питтс напечатали статью «Логическое исчисление идей, относящихся к нервной активности»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5, 115–133.">4</a>]</sup>.

Нейрон они упростили до элемента, который складывает взвешенные входы и срабатывает, если сумма дотянула до порога. Трёх таких элементов хватает на И, ИЛИ и НЕ, а из них собирается любая булева функция:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/mcculloch-pitts-light.png" width="760" alt="Три элемента Мак-Каллока и Питтса вычисляют И, ИЛИ и НЕ. Каждый складывает свои взвешенные входы и срабатывает, если сумма достигает порога. Веса 1 и 1 при пороге 2 дают И, при пороге 1 дают ИЛИ; вес −1 при пороге 0 даёт НЕ. Таблицы истинности получены запуском самих элементов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/mcculloch-pitts-dark.png" width="760" alt="Три элемента Мак-Каллока и Питтса вычисляют И, ИЛИ и НЕ. Каждый складывает свои взвешенные входы и срабатывает, если сумма достигает порога. Веса 1 и 1 при пороге 2 дают И, при пороге 1 дают ИЛИ; вес −1 при пороге 0 даёт НЕ. Таблицы истинности получены запуском самих элементов" loading="lazy">

С живым нейроном эта модель расходится почти во всех биологических подробностях, и авторы это знали. Их занимало другое. Если нейроны вычисляют логические функции, то мозг — своего рода логическая машина, а мысль может оказаться вычислением, которое на ней идёт.

За семь лет до того Тьюринг описал универсальную машину, способную выполнить любое вычисление, какое удаётся записать в виде правил<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Turing, A. M. (1936). On computable numbers, with an application to the Entscheidungsproblem. Proceedings of the London Mathematical Society, s2-42(1), 230–265.">5</a>]</sup>. Сложите две статьи, и получится ставка, с которой началась когнитивная наука: в мозге работает компьютер, а разум — то, что этот компьютер вычисляет.

## Волк, коза, капуста и теория разума
{: id="symbols-and-search"}

Отчётливее всех эту ставку сформулировали Аллен Ньюэлл и Герберт Саймон. Их программа Logic Theorist ещё в 1956 году доказывала теоремы из *Principia Mathematica*, а двадцать лет спустя, в лекции по случаю премии Тьюринга, они предложили гипотезу, которую можно проверить опытом<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Newell, A., &amp; Simon, H. A. (1976). Computer science as empirical inquiry: symbols and search. Communications of the ACM, 19(3), 113–126.">6</a>]</sup>:

<blockquote class="pull" markdown="1">
Физическая символьная система располагает необходимыми и достаточными средствами для разумного действия в самом общем смысле.

<cite>Аллен Ньюэлл и Герберт Саймон, 1976</cite>
</blockquote>

*Физической символьной системой* они называют машину, которая хранит символы, соединяет их в выражения и умеет эти выражения создавать, копировать, изменять и уничтожать. Слово «необходимые» означает, что всё разумное и есть такая система, люди в том числе. Слово «достаточные» означает, что такая система, если она довольно велика и подходящим образом устроена, была бы разумна.

Как обработка символов выглядит на деле? Возьмём задачу из сборника «Задач для изощрения ума юношей», который почти наверняка составил Алкуин Йоркский около 800 года ([MacTutor](https://mathshistory.st-andrews.ac.uk/HistTopics/Alcuin_book/)).

Человеку надо переправить через реку волка, козу и капусту, а лодка берёт только его самого и одного пассажира. Оставь эту компанию без присмотра, и волк съест козу, а коза съест капусту.

Для символьной системы задача состоит из выражений, по одному на каждую расстановку по берегам, и правила, которое превращает одну расстановку в другую. Решить её — значит найти путь:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/river-light.png" width="760" alt="Задача о волке, козе и капусте решается поиском пути. Показаны 10 безопасных расстановок человека, волка, козы и капусты из 16 возможных и переправы между ними. Поиск в ширину добирается до другого берега за 7 переправ двумя путями, которые отличаются только одним: в первом раньше перевозят волка, во втором капусту" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/river-dark.png" width="760" alt="Задача о волке, козе и капусте решается поиском пути. Показаны 10 безопасных расстановок человека, волка, козы и капусты из 16 возможных и переправы между ними. Поиск в ширину добирается до другого берега за 7 переправ двумя путями, которые отличаются только одним: в первом раньше перевозят волка, во втором капусту" loading="lazy">

По Ньюэллу и Саймону, перед нами описание того самого, что вы делали в детстве, решая эту задачу, только с другой степенью подробности.

## На каком языке мы думаем
{: id="a-language-of-thought"}

Философ Джерри Фодор сделал из гипотезы теорию разума, каким его знает психология<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Fodor, J. A. (1975). The Language of Thought. Crowell; Harvard University Press.">7</a>]</sup>. Поступки мы объясняем убеждениями и желаниями: она взяла зонт, потому что думала, что пойдёт дождь, и не хотела промокнуть.

Такие объяснения работают, доказывал Фодор, потому что верны буквально. Убеждения и желания — действительные состояния мозга, и устроены они как предложения некоего внутреннего языка, *языка мысли*.

Труднее объяснить, как содержание убеждения, то есть то, о чём оно, может толкнуть руку к зонту. Ответ Фодор взял у логики. Программа, которая проверяет доказательства, в формулах ничего не понимает и смотрит только на их форму. Но логики подобрали правила так, что из истинных посылок всегда выходит истинное заключение. Если разум устроен так же, то одни мысли вызывают другие благодаря своей форме и при этом не расходятся со своим смыслом.

Вот та же мысль в миниатюре, на примере из учебника Хосе Луиса Бермудеса *Cognitive Science*<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Bermúdez, J. L. (2014). Cognitive Science: An Introduction to the Science of the Mind (2nd ed.). Cambridge University Press.">8</a>]</sup>. Пусть $$Ga$$ означает, что Джорджина высокая, а $$Fa$$ — что она рыжая.

Одно правило соединяет два предложения знаком $$\wedge$$ («и»), другое разрешает перейти от «Джорджина высокая и рыжая» к «кто-то высокий и рыжий». Что означают $$G$$, $$F$$ или $$a$$, правилам безразлично:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/derivation-light.png" width="760" alt="Правила вывода следуют форме, а истина при этом сохраняется. Из Ga и Fa правило конъюнкции даёт (Ga ∧ Fa), а введение квантора существования даёт ∃x (Gx ∧ Fx). Из 16 способов приписать G и F двум людям посылки истинны в 4, и заключение истинно в каждом из них. Некорректное правило, по которому из ∃x (Gx ∧ Fx) следует Gb, подводит в 2 мирах" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/derivation-dark.png" width="760" alt="Правила вывода следуют форме, а истина при этом сохраняется. Из Ga и Fa правило конъюнкции даёт (Ga ∧ Fa), а введение квантора существования даёт ∃x (Gx ∧ Fx). Из 16 способов приписать G и F двум людям посылки истинны в 4, и заключение истинно в каждом из них. Некорректное правило, по которому из ∃x (Gx ∧ Fx) следует Gb, подводит в 2 мирах" loading="lazy">

Справа на рисунке проверка. Каким бы ни был мир, правила ни разу не приводят от истины ко лжи. А плохое правило, скажем такое, по которому из слов «кто-то высок и рыж» следует, что высок именно второй человек, b, в каком-нибудь мире подведёт.

Позже Фодор и Зенон Пылишин обратили эту мысль против соперника, который тогда набирал силу, против нейронных сетей<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Fodor, J. A., &amp; Pylyshyn, Z. W. (1988). Connectionism and cognitive architecture: a critical analysis. Cognition, 28(1–2), 3–71.">9</a>]</sup>. Мысль, говорили они, *систематична*: «не бывает людей, которые понимают предложение „Джон любит девушку“ и не понимают предложения „девушка любит Джона“». Язык, который собирает фразы из частей по правилам, объясняет это сам собой, без добавочных допущений.

А сеть, которая заучивает ассоциации? Она либо воспроизводит внутри себя такой язык, и тогда она всего лишь его аппаратура, либо систематичной не бывает. Приговор вышел резкий: «разум по своему общему устройству не может быть коннекционистской сетью», то есть сетью из нейронов и связей между ними.

## Три смысла одной фразы
{: id="the-same-question-at-three-levels"}

Слова «разум — это компьютер» могут означать три разные вещи, и спорщики не всегда замечают, что говорят о разном. Развёл их Дэвид Марр, исследователь зрения<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Marr, D. (1982). Vision. W. H. Freeman.">10</a>]</sup>.

На уровне *вычислительной теории* говорят, что вычисляется и зачем. Кассовый аппарат складывает, потому что итог не должен зависеть от того, в каком порядке вы выложите покупки. На уровне *представления и алгоритма* говорят, как это делается: десятичными цифрами с переносом или двоичными. На уровне *реализации* говорят, что выполняет работу физически: шестерни, транзисторы, нейроны.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/marr-light.png" width="760" alt="Три уровня объяснения по Марру для кассы и для задачи о переправе. Вычислительная теория: касса складывает, потому что сумма не должна зависеть от порядка и группировки, а через реку надо переправляться так, чтобы опасная пара не осталась наедине. Представление и алгоритм: десятичные цифры с переносом; расстановки по берегам и поиск в ширину. Реализация: шестерни или транзисторы; Python на ноутбуке или нейроны ребёнка" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/marr-dark.png" width="760" alt="Три уровня объяснения по Марру для кассы и для задачи о переправе. Вычислительная теория: касса складывает, потому что сумма не должна зависеть от порядка и группировки, а через реку надо переправляться так, чтобы опасная пара не осталась наедине. Представление и алгоритм: десятичные цифры с переносом; расстановки по берегам и поиск в ширину. Реализация: шестерни или транзисторы; Python на ноутбуке или нейроны ребёнка" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Вычислительная теория разума говорит о первых двух уровнях. Нейроны нисколько не похожи на транзисторы, но ей это не мешает. Поэтому и слова «но ведь мозг не фон-неймановский компьютер» ничего не опровергают: никто всерьёз и не утверждал, что фон-неймановский.
</div>

## Китайская комната
{: id="the-chinese-room"}

В 1980 году Джон Сёрл предложил вообразить, что вы заперты в комнате с коробками китайских иероглифов и со сводом правил на английском языке<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Searle, J. R. (1980). Minds, brains, and programs. Behavioral and Brain Sciences, 3(3), 417–457.">11</a>]</sup>. В щель вам просовывают вопросы на китайском. Вы отыскиваете в книге такие же по виду знаки, читаете, какие отправить обратно, и отправляете. Ответы так хороши, что обманывают самих китайцев. А вы по-китайски не понимаете ни слова.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/chinese-room-light.png" width="760" alt="Человек в «Китайской комнате» отвечает по-китайски, не зная языка. Через щель приходит вопрос 你会说中文吗？ («Вы говорите по-китайски?»). Человек находит такие же знаки в своде правил, написанном по-английски, и отправляет обратно те, что велит книга: 会，说得很流利。 («Да, свободно»). Снаружи кажется, что комната понимает китайский" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/chinese-room-dark.png" width="760" alt="Человек в «Китайской комнате» отвечает по-китайски, не зная языка. Через щель приходит вопрос 你会说中文吗？ («Вы говорите по-китайски?»). Человек находит такие же знаки в своде правил, написанном по-английски, и отправляет обратно те, что велит книга: 会，说得很流利。 («Да, свободно»). Снаружи кажется, что комната понимает китайский" loading="lazy">

Комната, говорит Сёрл, выполняет программу понимания китайского, и ничто в ней китайского не понимает. Значит, чтобы понимать, выполнять программу недостаточно. Моделировать разум на компьютере Сёрл никому не мешал. Спорил он с тем, что назвал *сильным ИИ*: будто бы компьютер с подходящей программой в буквальном смысле обладает разумом.

Возражения он собрал в той же статье и на каждое ответил.

*Китайский понимаете не вы, а вся система, вы вместе с книгой и бумагой.* Тогда выучите книгу наизусть, говорит Сёрл, и ищите знаки в уме. Теперь вся система умещается в вас, а вы по-прежнему ничего не понимаете.

*Поместите программу в робота с камерами и руками, и её символы свяжутся с вещами.* К человеку в комнате теперь приходят ещё и символы от камер, а сам он отправляет символы моторам. Всё те же закорючки.

*Пусть программа воспроизводит разряды нейронов человека, говорящего по-китайски.* Воспроизведите их водопроводными трубами с вентилями, которые крутит тот же человек. Трубы по-китайски тоже не понимают.

Позже, уже для нейронных сетей, Сёрл заменил комнату «китайским спортзалом», где полно людей, говорящих только по-английски, и каждый делает то, что делает один элемент сети. Китайского по-прежнему не понимает никто<sup class="cite">[<a href="#ref-13" id="cite-12" data-ref="13" aria-label="Источник 13: Searle, J. R. (1990). Is the brain&#x27;s mind a computer program? Scientific American, 262(1), 26–31.">13</a>]</sup>.

Спорят об этом до сих пор. Пол и Патриция Чёрчленд отвечают, что для больших систем интуиция плохой советчик. Человек, который машет магнитом в тёмной комнате, порождает электромагнитные волны, но слишком медленные, чтобы он их увидел. Он заключил бы, что свет к электромагнетизму отношения не имеет, и ошибся бы<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Churchland, P. M., &amp; Churchland, P. S. (1990). Could a machine think? Scientific American, 262(1), 32–37.">12</a>]</sup>.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Бесспорно Сёрл доказал меньше, чем заключил, но и это важно: по одному поведению вопроса не решить. Ещё в 1980 году он допускал, что «могут существовать две „системы“, которые обе проходят тест Тьюринга, но понимает лишь одна из них».
</div>

## Откуда символы берут смысл?
{: id="where-do-symbols-get-their-meaning"}

Представьте, что вы учите китайский по толковому китайско-китайскому словарю. Каждое слово объясняется там другими словами, те третьими, и вы вечно ходите по кругу, ни разу ни до чего не дотронувшись. Стеван Харнад назвал это *проблемой заземления символов*<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Harnad, S. (1990). The symbol grounding problem. Physica D, 42(1–3), 335–346.">14</a>]</sup>: как символам удаётся относиться к вещам в мире, а не только друг к другу? Сам он отвечал, что часть символов должна опираться на восприятие.

Языковые модели — та же словарная карусель, только выстроенная с размахом. Учатся они на одних текстах, и, по Харнаду, никакого заземлённого смысла у них быть не должно.

У Эмили Бендер и Александра Коллера тот же довод разыгрывает осьминог. Он подключается к телеграфному кабелю между двумя островами и выучивается безупречно подражать одному из собеседников. Обман держится, пока осьминога не попросят помочь отбиться от медведя<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Bender, E. M., &amp; Koller, A. (2020). Climbing towards NLU: on meaning, form, and understanding in the age of data. ACL.">15</a>]</sup>. По одной только форме, доказывают авторы, смысла не выучишь.

Но кое-что о мире в форме всё-таки есть, и вы можете проверить это сами. Возьмём пятьдесят английских названий цветов и к каждому тот цвет, который люди под ним понимают. Узнать его можно из интернет-опроса, где за 222 500 сеансов цвета назвали больше пяти миллионов раз<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Munroe, R. (2010). Color survey results; the names and colours: rgb.txt, public domain.">16</a>]</sup>.

Расположим цвета в CIELAB, пространстве, построенном так, чтобы равным расстояниям отвечали одинаковые на глаз различия. Потом возьмём Qwen2.5-1.5B, модель, которая ни разу не видела цвета, и дадим ей каждое название в составе предложения. Остаётся сравнить расстояния между её внутренними состояниями с расстояниями между цветами:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/color-map-light.png" width="760" alt="Пятьдесят названий цветов расставлены дважды, по самим цветам и по состояниям модели. Слева цвета в пространстве CIELAB, справа скрытые состояния Qwen2.5-1.5B-Instruct в слое 12, подогнанные к CIELAB поворотом и изменением масштаба. Синие, фиолетовые и красные остались среди своих; согласие двух наборов расстояний, ρ Спирмена, равно 0,38" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/color-map-dark.png" width="760" alt="Пятьдесят названий цветов расставлены дважды, по самим цветам и по состояниям модели. Слева цвета в пространстве CIELAB, справа скрытые состояния Qwen2.5-1.5B-Instruct в слое 12, подогнанные к CIELAB поворотом и изменением масштаба. Синие, фиолетовые и красные остались среди своих; согласие двух наборов расстояний, ρ Спирмена, равно 0,38" loading="lazy">

Геометрия далека от совершенства, но она есть. Синие держатся рядом с синими, красные рядом с красными и розовыми, а teal, цвет морской волны, устроился между зелёным и синим.

<p class="takeaway" markdown="1">Ранговая корреляция между расстояниями у модели и расстояниями между цветами равна 0,38, и ни одна из 2000 случайных перестановок слов к ней даже не приблизилась.</p>

И дело тут не в одном удачном слое:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/ru/color-layers-light.png" width="760" alt="Геометрия цвета проступает к шестому слою и слабеет на последнем. Показано согласие расстояний у модели с расстояниями в CIELAB по слоям. На эмбеддинге ρ Спирмена около 0,1, с шестого слоя держится примерно между 0,3 и 0,4, на последнем падает до 0,18; у перемешанных слов 99 % значений ниже 0,07" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/ru/color-layers-dark.png" width="760" alt="Геометрия цвета проступает к шестому слою и слабеет на последнем. Показано согласие расстояний у модели с расстояниями в CIELAB по слоям. На эмбеддинге ρ Спирмена около 0,1, с шестого слоя держится примерно между 0,3 и 0,4, на последнем падает до 0,18; у перемешанных слов 99 % значений ниже 0,07" loading="lazy">

[Abdou и др. (2021)](https://aclanthology.org/2021.conll-1.9/) нашли такое же соответствие, скромное, но значимое, у нескольких языковых моделей. А когда GPT-4 по одним названиям судит, насколько похожи два цвета, её ответы согласуются с человеческими (корреляция r = 0,79)<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Marjieh, R., et al. (2024). Large language models predict human sensory judgments across six modalities. Scientific Reports, 14, 21445.">17</a>]</sup>.

Сравнение со словарём, выходит, обманчиво. Тексты писали люди, и писали о мире: о густо-синем небе, о цвете морской волны, который лежит между зелёным и синим.

Слепые от рождения показывают то же самое с другой стороны. Если спросить их, насколько похожи слова, обозначающие цвета, из ответов сложится карта, напоминающая цветовое пространство зрячих<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Источник 18: Saysani, A., Corballis, M. C., &amp; Corballis, P. M. (2018). Colour envisioned: concepts of colour in the blind and sighted. Visual Cognition, 26(5), 382–392.">18</a>]</sup>. И зачем нужны цвета, они понимают так же, как зрячие, потому что научились этому, «живя среди людей, которые говорят о цвете»<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Источник 19: Kim, J. S., Aheimer, B., Montané Manrara, V., &amp; Bedny, M. (2021). Shared understanding of color among sighted and blind adults. PNAS, 118(33), e2020192118.">19</a>]</sup>.

Сёрлу всё это не ответ. Геометрия названий ещё не переживание красного, и первое может быть у системы без второго. Но спрашивать теперь интереснее о другом: сколько смысла берётся из одних символов и за какой его частью придётся идти в мир.

## Что сети ответили Фодору
{: id="networks-systematicity-and-language-models"}

Вызов, который Фодор и Пылишин бросили нейронным сетям, со временем удалось проверить опытом. В 2018 году Бренден Лейк и Марко Барони составили SCAN, набор команд вроде «прыгни дважды и иди налево», и обучили сети переводить их в последовательности действий<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Источник 20: Lake, B., &amp; Baroni, M. (2018). Generalization without systematicity. ICML.">20</a>]</sup>.

Когда команды для проверки отобрали случайно, лучшая сеть верно выполнила 99,8 % из них. Потом условия ужесточили: команда «прыгни» встречалась при обучении только сама по себе, а на проверке её надо было сочетать с остальной грамматикой. Лучшая сеть справилась с 1,2 %. Фодор был бы доволен.

Пять лет спустя те же авторы обучили обычный трансформер на потоке маленьких задач, в каждой из которых надо было сочетать слова по своей, выдуманной грамматике. На новой задаче он давал алгебраически верный ответ так же часто, как люди, или чаще<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Источник 21: Lake, B. M., &amp; Baroni, M. (2023). Human-like systematic generalization through a meta-learning neural network. Nature, 623, 115–121.">21</a>]</sup>. Систематичность в него никто не закладывал, он приобрёл её упражнением. Правда, куда более длинные ответы и новые построения фраз по-прежнему ставят его в тупик, и авторы сами об этом пишут.

Другой трансформер учили на голых записях ходов в настольной игре «Отелло» и ни разу не показали ему доску. Доску он выстроил сам, внутри себя, и её можно прочесть и даже исправить. Стоит переставить на ней фишку, и следующие ходы модели меняются так, словно фишки на столе стоят иначе<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Источник 22: Li, K., et al. (2023). Emergent world representations: exploring a sequence model trained on a synthetic task. ICLR.">22</a>]</sup>.

Если читать эту доску как «мои фишки и фишки соперника», а «чёрных» и «белых» забыть, её с точностью 99,6 % восстанавливает простой линейный пробник, то есть одна матрица, обученная читать состояния модели<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Источник 23: Nanda, N., Lee, A., &amp; Wattenberg, M. (2023). Emergent linear representations in world models of self-supervised sequence models. BlackboxNLP.">23</a>]</sup>.

Мирок «Отелло» игрушечный, и о связи с чем-либо за пределами текста этот опыт молчит. Но видно, что такая сеть строит состояния со структурой и вычисляет с их помощью. Это ближе к требованиям Фодора, чем ожидала любая из сторон.

## О чём метафора молчит
{: id="what-the-metaphor-leaves-out"}

У вычислительной теории всегда хватало критиков, считавших, что она смотрит не туда. Хьюберт Дрейфус с 1970-х годов доказывал, что человеческое мастерство держится на навыке, который живёт в теле и в явные правила не укладывается<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Источник 24: Dreyfus, H. L. (1972). What Computers Can&#x27;t Do. Harper &amp; Row.">24</a>]</sup>. Энактивизм Франсиско Варелы, Эвана Томпсона и Элеоноры Рош поставил в центр тело и его деятельность<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Источник 25: Varela, F. J., Thompson, E., &amp; Rosch, E. (1991). The Embodied Mind. MIT Press.">25</a>]</sup>. Теории *предсказывающей обработки* описывают мозг как иерархию, которая предсказывает собственные ощущения и учится на ошибках<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Источник 26: Clark, A. (2013). Whatever next? Predictive brains, situated agents, and the future of cognitive science. Behavioral and Brain Sciences, 36(3), 181–204.">26</a>, <a href="#ref-27" id="cite-27" data-ref="27" aria-label="Источник 27: Friston, K. (2010). The free-energy principle: a unified brain theory? Nature Reviews Neuroscience, 11(2), 127–138.">27</a>]</sup>.

Однако большинство этих теорий на первых двух уровнях Марра остаются вычислительными. Они спорят о том, что именно вычисляется и в каком виде, а в том, что разум вообще занят вычислением, не сомневаются.

Вот аппаратура у нас и правда особенная. В мозге человека около 86 млрд нейронов<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Источник 28: Azevedo, F. A. C., et al. (2009). Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain. Journal of Comparative Neurology, 513(5), 532–541.">28</a>]</sup>. Весит он около 2 % тела, а кислорода забирает около 20 %<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Источник 29: Raichle, M. E., &amp; Gusnard, D. A. (2002). Appraising the brain&#x27;s energy budget. PNAS, 99(16), 10237–10239.">29</a>]</sup>. Это примерно 20 ватт, «сущая мелочь, если учесть, что компьютеру, на котором печатается эта статья, нужно 80 Вт», как выразился физик Виджай Баласубраманьян<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Источник 30: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">30</a>]</sup>.

Вернёмся теперь к тесту. Судьи, которые предпочли GPT-4.5 человеку, видели одни только ответы, а ответы были такие, какие написал бы человек.

Тьюринг предложил игру потому, что вопрос «Могут ли машины мыслить?» казался ему «слишком бессмысленным, чтобы его обсуждать», а судить тогда можно было только по поведению. Семьдесят пять лет спустя мы можем открыть модель, прочесть в ней доску «Отелло» или геометрию цвета и кусочек за кусочком выяснять, сколько там разума.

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
