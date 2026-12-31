---
layout: post
lang: ru
permalink: /ru/blog/2025/creative-ai/
title: "Способен ли ИИ на творчество?"
date: 2025-01-10 15:00:00
last_updated: 2026-11-02
description: "Языковая модель легко придумывает новое, а отбирать из этого стоящее приходится другим. Как рождаются мысли у людей и у машин, от хода AlphaGo до тестов GPT-4"
tags: [ai, neuroscience, creativity]
categories: [cognitive-science, machine-learning]
featured: true
pin_order: 1
thumbnail: /assets/posts/creative-ai/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/creative-ai/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Чтобы придумать новое, надо набрать много вариантов и выбрать из них стоящий. Варианты языковая модель придумывает сама, потому что каждое следующее слово берёт с долей случайности. А выбирает за неё кто-то другой.

Человек тоже собирает новое из старого, причём той же системой мозга, которая хранит воспоминания. Но так можно придумать не всё. Цвет olo, который в 2025 году увидели пять человек, до них не видел никто, и показать его удалось только лазером.

Чат-бот находит верёвке или свече необычные применения лучше среднего человека, хотя лучшие из людей ему не уступают. Рассказы с его подсказками кажутся читателям оригинальнее. Но и друг на друга они похожи сильнее.

</aside>

10 марта 2016 года в Сеуле Ли Седоль играл в го с программой AlphaGo, это была вторая партия матча. На 37-м ходу AlphaGo поставила чёрный камень на пятую линию, наискосок от белого. Профессионалов от таких ходов отучают.

Один из комментаторов хмыкнул: «Я подумал, что это ошибка». А вот чемпиону Европы Фань Хуэю, который несколькими месяцами раньше сам проиграл AlphaGo, понравилось: «Это не человеческий ход. Я ни разу не видел, чтобы человек так пошёл. … Как красиво»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Metz, C. (2016). The sadness and beauty of watching Google&#x27;s AI play Go. Wired.">1</a>]</sup>.

Ли Седоль думал над ответом почти пятнадцать минут. По оценке самой AlphaGo, человек сыграл бы так в одном случае из десяти тысяч<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Hassabis, D. (2016). What we learned in Seoul with AlphaGo. Google.">2</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/move37-light.png" width="760" alt="Тот самый 37-й ход во второй партии AlphaGo и Ли Седоля. Чёрный камень AlphaGo стоит на P10, на пятой линии, наискосок от белого на Q11; по оценке самой программы, человек пошёл бы так в одном случае из 10 000" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/move37-dark.png" width="760" alt="Тот самый 37-й ход во второй партии AlphaGo и Ли Седоля. Чёрный камень AlphaGo стоит на P10, на пятой линии, наискосок от белого на Q11; по оценке самой программы, человек пошёл бы так в одном случае из 10 000" loading="lazy">

Потом он рассказывал: «Я думал, что AlphaGo опирается на расчёт вероятностей и что это всего лишь машина. Но увидел этот ход и передумал. AlphaGo, несомненно, способна на творчество»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: DeepMind. AlphaGo. Google DeepMind research page.">3</a>]</sup>.

«Всего лишь машина» говорили, когда и компьютеров ещё не было. В 1843 году Ада Лавлейс писала об Аналитической машине Чарльза Бэббиджа<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Lovelace, A. A. (1843). Notes on the Sketch of the Analytical Engine by L. F. Menabrea. Scientific Memoirs, 3.">4</a>]</sup>:

<blockquote class="pull" markdown="1">
Аналитическая машина нисколько не притязает на то, чтобы создать что-нибудь своё. Она исполнит всё, что мы сумеем ей приказать.

<cite>Ада Лавлейс, 1843</cite>
</blockquote>

Через сто с лишним лет Алан Тьюринг спросил, а чем, собственно, лучше люди: «Кто может поручиться, что его собственная „оригинальная работа“ не выросла попросту из семени, которое заронили в него учителя…»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Turing, A. M. (1950). Computing machinery and intelligence. Mind, 59(236), 433–460.">5</a>]</sup>.

Вопрос хороший, с людей и начнём. Откуда новая мысль берётся у нас и много ли в ней старого? После этого и с машиной станет проще.

## Что считать творчеством
{: id="what-counts-as-creative"}

Психологи называют мысль творческой, если она новая и полезная<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Runco, M. A., &amp; Jaeger, G. J. (2012). The standard definition of creativity. Creativity Research Journal, 24(1), 92–96.">6</a>]</sup>. Случайный набор букв новый, но толку от него нет. Верно решённый пример полезен, но нового в нём ничего. Философ Маргарет Боден, которая писала о творчестве и ИИ с 1980-х годов, добавила третье условие: мысль должна удивлять<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Boden, M. A. (2007). Creativity in a nutshell. Think, 5(15), 83–96; from The Creative Mind (2nd ed., 2004).">7</a>]</sup>.

Новой она может быть для всех или только для вас. Если девочка сама додумалась, что наибольшего простого числа не бывает, она совершила открытие. И неважно, что Евклид опередил её на двадцать с лишним веков.

А видов творчества у Боден три:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/boden-light.png" width="760" alt="Три вида творчества по Маргарет Боден. Комбинаторное соединяет две знакомые идеи, далёкие друг от друга. Исследовательское держится правил и находит то, чего никто не находил. Преобразующее меняет одно из правил, и становятся возможны идеи, которых прежде быть не могло" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/boden-dark.png" width="760" alt="Три вида творчества по Маргарет Боден. Комбинаторное соединяет две знакомые идеи, далёкие друг от друга. Исследовательское держится правил и находит то, чего никто не находил. Преобразующее меняет одно из правил, и становятся возможны идеи, которых прежде быть не могло" loading="lazy">

*Комбинаторное* творчество соединяет то, что рядом обычно не стоит, как в метафоре или каламбуре. *Исследовательское* остаётся внутри правил, но находит там то, чего ещё никто не нашёл. *Преобразующее* меняет сами правила, и тогда «становятся возможны мысли, которые прежде… были в буквальном смысле немыслимы».

Ход 37 был исследовательским. Правил го никто не менял, пойти так можно было всегда. Просто профессионалы поколениями учились так не ходить.

## Зачем воображению память
{: id="memory-is-the-raw-material"}

Когда человек что-то выдумывает, он пользуется воспоминаниями. В 2007 году это проверил Демис Хассабис. Тогда он был нейробиологом, а позже стал одним из основателей DeepMind, той самой, где сделали AlphaGo.

У пятерых его пациентов был повреждён гиппокамп, без него не складываются новые воспоминания. Хассабис попросил их вообразить сцену, которой с ними не было<sup class="cite">[<a href="#ref-9" id="cite-8" data-ref="9" aria-label="Источник 9: Hassabis, D., Kumaran, D., Vann, S. D., &amp; Maguire, E. A. (2007). Patients with hippocampal amnesia cannot imagine new experiences. PNAS, 104(5), 1726–1731.">9</a>]</sup>.

Одного попросили представить, что он лежит на пляже. Он отвечал: «Увидеть-то я толком ничего не могу, разве что небо. Слышу, как кричат чайки, как шумит море… а вижу одну только синеву…»

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/hassabis-light.png" width="760" alt="Люди с повреждённым гиппокампом воображают сцены беднее, и детали у них не складываются в целое. Пять пациентов против десяти здоровых людей: богатство сцены 27,54 против 45,06, пространственная связность 0,10 против 3,68, качество по собственной оценке 3,88 против 7,13" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/hassabis-dark.png" width="760" alt="Люди с повреждённым гиппокампом воображают сцены беднее, и детали у них не складываются в целое. Пять пациентов против десяти здоровых людей: богатство сцены 27,54 против 45,06, пространственная связность 0,10 против 3,68, качество по собственной оценке 3,88 против 7,13" loading="lazy">

Подробностей у пациентов набиралось мало, и в цельную картину они не складывались. Похоже, воображение разбирает пережитое на части и собирает из них то, чего не было<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Schacter, D. L., &amp; Addis, D. R. (2007). The cognitive neuroscience of constructive memory. Philosophical Transactions of the Royal Society B, 362, 773–786.">8</a>]</sup>.

С этим поспорили. Один из пяти пациентов справился не хуже здоровых. А Ларри Сквайр с коллегами взяли другую методику и нашли людей с повреждённым гиппокампом, которые представляли себе будущее нормально<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Squire, L. R., et al. (2010). Role of the hippocampus in remembering the past and imagining the future. PNAS, 107(44), 19044–19048.">10</a>]</sup>. Позже нарушение всё-таки подтвердилось на больных, у которых пострадал один только гиппокамп<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Race, E., Keane, M. M., &amp; Verfaellie, M. (2011). Medial temporal lobe damage causes deficits in episodic memory and episodic future thinking not attributable to deficits in narrative construction. Journal of Neuroscience, 31(28), 10262–10269.">11</a>]</sup>.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Данные противоречивы, но скорее говорят о том, что новые сцены собирает та же система мозга, которая хранит пережитое.
</div>

У здоровых людей видно то же самое. Мелисса Элламил с коллегами просили испытуемых рисовать в томографе обложки книг и по очереди то придумывать, то оценивать придуманное. Пока люди придумывали, активнее всего была система памяти вместе с гиппокампом. А когда оценивали, работали другие сети<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Ellamil, M., Dobson, C., Beeman, M., &amp; Christoff, K. (2012). Evaluative and generative modes of thought during the creative process. NeuroImage, 59(2), 1783–1794.">12</a>]</sup>.

## Чего нельзя вообразить
{: id="where-recombination-runs-out"}

Попробуйте вообразить цвет, которого никогда не видели. Ну как?

Слепые от рождения не видели ни одного. Но понимают они цвет почти так же, как зрячие: реже скажут, что банан жёлтый, зато знают, для чего цвета нужны и как соотносятся между собой. Узнали они это из разговоров. «Чтобы понимать цвет, достаточно жить среди людей, которые о нём говорят»<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Kim, J. S., Aheimer, B., Montané Manrara, V., &amp; Bedny, M. (2021). Shared understanding of color among sighted and blind adults. PNAS, 118(33), e2020192118.">13</a>]</sup>. А вот увидеть его разговоры не помогут.

В апреле 2025 года вышла статья о пяти людях, которым показали цвет, какого до них не видел никто. Группа из Беркли научилась направлять крошечные дозы лазерного света в отдельные колбочки, клетки сетчатки, которые различают цвет.

Попробовали возбудить одни M-колбочки, самые чувствительные к зелёному. Обычный свет так не умеет: вместе с ними он всегда возбуждает и L-колбочки.

Участники увидели «сине-зелёный небывалой насыщенности»<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Fong, J., et al. (2025). Novel color via stimulation of individual photoreceptors at population scale. Science Advances, 11(16), eadu1052.">14</a>]</sup>, и авторы назвали его olo. Сам оттенок не новый, но такой насыщенности обычный свет не даёт. Чтобы подобрать к olo пару из обычного света, приходилось подмешивать к нему белый.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/olo-light.png" width="760" alt="Цвет olo лежит далеко за пределами всего, что может дать обычный свет. На диаграмме Маклеода и Бойнтона цвета такого света заполняют область внутри спектральной кривой, где l меняется примерно от 0,52 до 0,97; сигнал от одних только M-колбочек попадает в точку l = 0" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/olo-dark.png" width="760" alt="Цвет olo лежит далеко за пределами всего, что может дать обычный свет. На диаграмме Маклеода и Бойнтона цвета такого света заполняют область внутри спектральной кривой, где l меняется примерно от 0,52 до 0,97; сигнал от одних только M-колбочек попадает в точку l = 0" loading="lazy">

Сколько ни переставляй знакомые цвета, olo из них не получится. Понадобился лазер.

У генераторов картинок то же самое. Сочетать выученные понятия они умеют<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Ramesh, A., et al. (2021). Zero-shot text-to-image generation. ICML.">15</a>]</sup>, но хорошо рисуют только то, что видели часто. Чтобы рисовать что-то ещё немного лучше, модели каждый раз нужно «экспоненциально больше данных» об этом<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Udandarao, V., et al. (2024). No &quot;zero-shot&quot; without exponential data: pretraining concept frequency determines multimodal model performance. arXiv:2404.04125.">16</a>]</sup>. Зато отдельный новый предмет ей можно просто показать, хватает 3–5 изображений<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Gal, R., et al. (2022). An image is worth one word: personalizing text-to-image generation using textual inversion. arXiv:2208.01618.">17</a>]</sup>. Но показать должен кто-то другой.

## Придумать мало, надо ещё выбрать
{: id="generate-then-select"}

В 1960 году психолог Дональд Кэмпбелл предположил, что творческая мысль работает как эволюция: вариантов возникает много, вслепую, а остаются немногие<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Источник 18: Campbell, D. T. (1960). Blind variation and selective retention in creative thought as in other knowledge processes. Psychological Review, 67(6), 380–400.">18</a>]</sup>. Противники возражают, что идеи развиваются совсем иначе<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Источник 19: Gabora, L. (2011). An analysis of the blind variation and selective retention theory of creativity. Creativity Research Journal, 23(2), 155–165.">19</a>]</sup>, и за полвека стороны так и не договорились<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Источник 20: Simonton, D. K. (2013). Creative thought as blind variation and selective retention: why creativity is inversely related to sightedness. Journal of Theoretical and Philosophical Psychology, 33(4), 253–266.">20</a>]</sup>. Но главное в теории осталось: придумывать варианты и выбирать из них — две разные работы.

В мозге этим, похоже, заняты разные сети, и обычно они друг другу мешают. *Сеть пассивного режима* активна, когда мы вспоминаем и мечтаем. *Сеть исполнительного контроля* помнит о цели и следит, приближаемся ли мы к ней. *Сеть значимости* определяет, какая из них сейчас нужна. Но в творческой работе все три обычно действуют вместе<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Источник 21: Beaty, R. E., Benedek, M., Silvia, P. J., &amp; Schacter, D. L. (2016). Creative cognition and brain network dynamics. Trends in Cognitive Sciences, 20(2), 87–95.">21</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/networks-light.png" width="760" alt="Три сети мозга, которые в творческом мышлении работают вместе. Левое полушарие показано с наружной и с внутренней стороны, выделены три из семи сетей Йео: сеть пассивного режима на медиальной префронтальной и задней поясной коре, угловой извилине и боковой части височной доли; сеть исполнительного контроля на латеральной префронтальной и теменной коре; сеть значимости на островке и передней поясной коре" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/networks-dark.png" width="760" alt="Три сети мозга, которые в творческом мышлении работают вместе. Левое полушарие показано с наружной и с внутренней стороны, выделены три из семи сетей Йео: сеть пассивного режима на медиальной префронтальной и задней поясной коре, угловой извилине и боковой части височной доли; сеть исполнительного контроля на латеральной префронтальной и теменной коре; сеть значимости на островке и передней поясной коре" loading="lazy">

По связям между этими сетями статистическая модель даже предсказывала, насколько оригинально мыслит человек, которого в её данных не было. Корреляция с действительностью вышла 0,30<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Источник 22: Beaty, R. E., et al. (2018). Robust prediction of individual creative ability from brain functional connectivity. PNAS, 115(5), 1087–1092.">22</a>]</sup>. Нанимать художников по томограмме рано.

Часто советуют отключить внутреннего критика. Ссылаются при этом на шестерых джазовых пианистов. Когда они импровизировали в томографе, активность областей, которые следят за поведением, действительно снижалась<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Источник 23: Limb, C. J., &amp; Braun, A. R. (2008). Neural substrates of spontaneous musical performance: an fMRI study of jazz improvisation. PLoS ONE, 3(2), e1679.">23</a>]</sup>. Но дальнейшие исследования показали, что это зависит и от задачи, и от мастерства<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Источник 24: Pinho, A. L., Ullén, F., Castelo-Branco, M., Fransson, P., &amp; de Manzano, Ö. (2016). Addressing a paradox: dual strategies for creative performance in introspective and extrospective networks. Cerebral Cortex, 26(7), 3052–3063.">24</a>]</sup>.

У машин те же две работы. Сети AlphaGo, обученные на партиях сильных игроков и на игре с самими собой, предлагали ходы. А какой из них сделать, решал поиск по возможным продолжениям<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Источник 25: Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. Nature, 529, 484–489.">25</a>]</sup>. Так появился и ход 37: по оценке сетей, человек почти никогда бы так не пошёл, а по расчётам поиска, пойти стоило.

Языковая модель умеет только первое. Каждый следующий токен, то есть слово или его кусок, она выбирает с долей случайности, а насколько часто берёт маловероятные, задаёт температура. Я попросила небольшую модель продолжить английскую фразу «Кирпич годится не только для стен, он может послужить и…», по восемь раз при каждой из трёх температур:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/variation-light.png" width="760" alt="Чем выше температура, тем разнообразнее ответы и тем больше среди них бессмыслицы. На рисунке по восемь продолжений одной фразы о кирпиче при каждой из трёх температур. При 0,3 всего три разных первых слова и средний логарифм вероятности −1,0 на токен, модель раз за разом предлагает украсить комнату или стену. При 1,0 восемь разных первых слов и −2,2 на токен. При 1,8 их тоже восемь, но уже −8,7 на токен, и большинство текстов бессвязны" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/variation-dark.png" width="760" alt="Чем выше температура, тем разнообразнее ответы и тем больше среди них бессмыслицы. На рисунке по восемь продолжений одной фразы о кирпиче при каждой из трёх температур. При 0,3 всего три разных первых слова и средний логарифм вероятности −1,0 на токен, модель раз за разом предлагает украсить комнату или стену. При 1,0 восемь разных первых слов и −2,2 на токен. При 1,8 их тоже восемь, но уже −8,7 на токен, и большинство текстов бессвязны" loading="lazy">

При низкой температуре модель повторяет одно и то же: украшение для комнаты, украшение для стены, снова украшение для комнаты. При средней даёт восемь разных и вполне связных ответов, от скамеечки для ног до унитаза. Из кирпича, да. При высокой их тоже восемь, но большинство уже без всякого смысла.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Писать совсем уж бессмыслицу модель отучилась ещё при обучении, поэтому при умеренной температуре варианты связны. А вот какой из них лучший, решает кто-то ещё: человек, поиск, который пробует разные продолжения, или модель вознаграждения, обученная на людских предпочтениях.
</div>

## Творчество по пятибалльной шкале
{: id="measuring-machine-creativity"}

Чтобы проверить, умеет ли человек придумывать, психологи спрашивают, на что ещё сгодится знакомая вещь, например верёвка или свеча. Это тест на необычные применения (Alternate Uses Task). В 2023 году Мика Койвисто и Симоне Грассини раздали его 256 людям и трём чат-ботам, причём каждый чат-бот прошёл тест одиннадцать раз. Шестеро судей оценили все идеи по пятибалльной шкале, не зная, какие придумала машина<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Источник 26: Koivisto, M., &amp; Grassini, S. (2023). Best humans still outperform artificial intelligence in a creative divergent thinking task. Scientific Reports, 13, 13601. Data: OSF.">26</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/aut-light.png" width="760" alt="Средний человек уступает чат-ботам, но лучшие из людей придумывают не хуже. Каждая точка соответствует человеку или сеансу чат-бота, слева средняя оценка всех его идей, справа оценка лучшей; оценивали шестеро судей. Средняя оценка у людей 2,47, у Copy.Ai 2,67, у ChatGPT-3.5 2,70, у ChatGPT-4 3,35; у людей есть оценки от самых низких почти до самых высоких" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/aut-dark.png" width="760" alt="Средний человек уступает чат-ботам, но лучшие из людей придумывают не хуже. Каждая точка соответствует человеку или сеансу чат-бота, слева средняя оценка всех его идей, справа оценка лучшей; оценивали шестеро судей. Средняя оценка у людей 2,47, у Copy.Ai 2,67, у ChatGPT-3.5 2,70, у ChatGPT-4 3,35; у людей есть оценки от самых низких почти до самых высоких" loading="lazy">

<p class="takeaway" markdown="1">Средняя оценка 256 людей ниже, чем у любого из чат-ботов, и только 7 человек набрали в среднем больше, чем ChatGPT-4. Зато лучшая идея лучшего из людей получила оценку выше, чем всё, что чат-боты придумали в 31 сеансе из 33.</p>

Откуда чат-боты берут идеи, такой тест не говорит. Авторы осторожно пишут: «Не исключено, что они просто извлекают то, что уже есть в их базе данных».

А если сочинять *вместе* с машиной? Анил Доши и Оливер Хаузер попросили 293 человека написать по короткому рассказу. Одни писали сами, другим сюжеты подсказывала GPT-4. Потом 600 читателей поставили рассказам оценки<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Источник 27: Doshi, A. R., &amp; Hauser, O. P. (2024). Generative AI enhances individual creativity but reduces the collective diversity of novel content. Science Advances, 10, eadn5290.">27</a>]</sup>:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/ru/doshi-light.png" width="760" alt="С подсказками GPT-4 рассказы становятся лучше, но сильнее похожи друг на друга. С одной подсказкой новизна выросла на 5,4 %, а когда их было до пяти, на 8,1 %; пригодность выросла на 3,7 % и 9,0 %, сходство рассказов на 10,7 % и 8,9 % от размаха, какой был без ИИ" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/ru/doshi-dark.png" width="760" alt="С подсказками GPT-4 рассказы становятся лучше, но сильнее похожи друг на друга. С одной подсказкой новизна выросла на 5,4 %, а когда их было до пяти, на 8,1 %; пригодность выросла на 3,7 % и 9,0 %, сходство рассказов на 10,7 % и 8,9 % от размаха, какой был без ИИ" loading="lazy">

Больше всех выиграли авторы, которые без помощи сочиняли слабее прочих. Каждый рассказ по отдельности стал лучше, а читать их подряд стало скучнее.

С самими моделями бывает и хуже. Если учить их на том, что написали прежние модели, первыми пропадают редкие случаи<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Источник 28: Shumailov, I., et al. (2024). AI models collapse when trained on recursively generated data. Nature, 631, 755–759.">28</a>]</sup>. Помогает всё время добавлять настоящие данные<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Источник 29: Gerstgrasser, M., et al. (2024). Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data. arXiv:2404.01413.">29</a>]</sup>, а их опять должен дать кто-то другой.

## Нужно ли для творчества тело
{: id="bodies-and-words"}

Машинам часто говорят: у вас нет тела, а значит, и опыта, из которого берутся человеческие мысли. Но из слов можно узнать о мире больше, чем кажется. Слепые узнали, как устроен цвет, из разговоров.

GPT-4 получает одни названия цветов. И всё же, если расспросить её, какие из них похожи, складывается цветовой круг. С суждениями людей её ответы согласуются с корреляцией r = 0,79<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Источник 30: Marjieh, R., et al. (2024). Large language models predict human sensory judgments across six modalities. Scientific Reports, 14, 21445.">30</a>]</sup>. В [другой статье](/blog/2025/minds-as-computers/) я измерила, насколько похоже цвета расположены внутри небольшой открытой модели.

Рассказать словами можно и про olo, только увидеть его по рассказу нельзя. И люди, и модели собирают новое из старого. Но с человеком то и дело случается такое, о чём не написано ни в одном тексте.

## Кто автор, если рисовал ИИ
{: id="who-does-the-selecting"}

В 2022 году Джейсон Аллен победил на ярмарке штата Колорадо в разделе цифрового искусства. Картину он сделал в Midjourney. На неё ушло около 80 часов, Аллен перебрал больше 900 изображений<sup class="cite">[<a href="#ref-31" id="cite-31" data-ref="31" aria-label="Источник 31: Smithsonian, 2022. smithsonianmag.com.">31</a>]</sup> и не меньше 624 раз переделывал промпты.

Бюро авторского права США всё равно отказалось зарегистрировать картину в том виде, в каком её подали: доля искусственного интеллекта в ней оказалась «больше чем ничтожной»<sup class="cite">[<a href="#ref-32" id="cite-32" data-ref="32" aria-label="Источник 32: U.S. Copyright Office Review Board (2023). Théâtre D&#x27;opéra Spatial.">32</a>]</sup>. В 2025 году апелляционный суд, разбирая другое дело, подтвердил, что произведение должен «изначально создать человек». Пользоваться ИИ ему при этом не запрещено<sup class="cite">[<a href="#ref-33" id="cite-33" data-ref="33" aria-label="Источник 33: Thaler v. Perlmutter, No. 23-5233 (D.C. Cir. 2025); certiorari denied, No. 25-449 (2026).">33</a>]</sup>. А в марте 2026 года Верховный суд отказался рассматривать это дело.

Девятьсот раз отказаться и один раз оставить — тоже работа, и от неё в картине многое зависит. Но авторством закон её пока не считает.

## После 37-го хода
{: id="after-move-37"}

Через три дня после 37-го хода, в четвёртой партии, Ли Седоль сам удивил машину. На 78-м ходу он поставил камень между камнями чёрных, и такому ходу AlphaGo тоже давала один шанс из десяти тысяч<sup class="cite">[<a href="#ref-2" id="cite-34" data-ref="2" aria-label="Источник 2: Hassabis, D. (2016). What we learned in Seoul with AlphaGo. Google.">2</a>]</sup>. Комментаторы назвали его божественным. Потом его разобрали, и вышло, что ход вообще-то не работает. Но AlphaGo ответила неверно, и Ли выиграл, единственный раз за матч.

А потом изменились сами игроки. Минкю Шин с коллегами разобрали 5,8 млн ходов, которые профессионалы сделали с 1950 по 2021 год. Первые 66 лет новых ходов не становилось ни больше, ни меньше. Когда появились программы сильнее человека, их стало больше, и с ними люди стали играть лучше<sup class="cite">[<a href="#ref-34" id="cite-35" data-ref="34" aria-label="Источник 34: Shin, M., Kim, J., van Opheusden, B., &amp; Griffiths, T. L. (2023). Superhuman artificial intelligence can improve human decision-making by increasing novelty. PNAS, 120(12), e2214840120.">34</a>]</sup>.

Списывают у машины? Авторы считают, что не только. Игроки начали пробовать то, чего раньше не пробовали.

Так способен ли ИИ на творчество? Соединить далёкое он умеет, это видно по тестам с верёвкой и свечой. Найти внутри правил то, чего никто не нашёл, тоже умеет, это видно по ходу 37. А преобразующего творчества, при котором меняются сами правила, ни в одном из этих опытов не было.

Выбирать он способен там, где есть счёт: в го всегда видно, кто выиграл, и поиск этим пользовался. У рассказа счёта нет, есть вкусы людей, и даже модель вознаграждения учится на них. Поэтому выбирать придётся вам.

## Источники
{: id="references"}

1. {:#ref-1} Metz, C. (2016). [The sadness and beauty of watching Google's AI play Go](https://www.wired.com/2016/03/sadness-beauty-watching-googles-ai-play-go/). *Wired*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Hassabis, D. (2016). [What we learned in Seoul with AlphaGo](https://blog.google/technology/ai/what-we-learned-in-seoul-with-alphago/). Google. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} DeepMind. [AlphaGo](https://deepmind.google/research/breakthroughs/alphago/). Страница исследований Google DeepMind. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Lovelace, A. A. (1843). [Notes on the Sketch of the Analytical Engine by L. F. Menabrea](https://www.fourmilab.ch/babbage/sketch.html). *Scientific Memoirs*, 3. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Turing, A. M. (1950). [Computing machinery and intelligence](https://doi.org/10.1093/mind/LIX.236.433). *Mind*, 59(236), 433–460. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Runco, M. A., & Jaeger, G. J. (2012). [The standard definition of creativity](https://doi.org/10.1080/10400419.2012.650092). *Creativity Research Journal*, 24(1), 92–96. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Boden, M. A. (2007). [Creativity in a nutshell](https://doi.org/10.1017/S147717560000230X). *Think*, 5(15), 83–96; из книги *The Creative Mind* (2-е изд., 2004). <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Schacter, D. L., & Addis, D. R. (2007). [The cognitive neuroscience of constructive memory](https://doi.org/10.1098/rstb.2007.2087). *Philosophical Transactions of the Royal Society B*, 362, 773–786. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Hassabis, D., Kumaran, D., Vann, S. D., & Maguire, E. A. (2007). [Patients with hippocampal amnesia cannot imagine new experiences](https://doi.org/10.1073/pnas.0610561104). *PNAS*, 104(5), 1726–1731. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Squire, L. R., et al. (2010). [Role of the hippocampus in remembering the past and imagining the future](https://doi.org/10.1073/pnas.1014391107). *PNAS*, 107(44), 19044–19048. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Race, E., Keane, M. M., & Verfaellie, M. (2011). [Medial temporal lobe damage causes deficits in episodic memory and episodic future thinking not attributable to deficits in narrative construction](https://doi.org/10.1523/JNEUROSCI.1145-11.2011). *Journal of Neuroscience*, 31(28), 10262–10269. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Ellamil, M., Dobson, C., Beeman, M., & Christoff, K. (2012). [Evaluative and generative modes of thought during the creative process](https://doi.org/10.1016/j.neuroimage.2011.08.008). *NeuroImage*, 59(2), 1783–1794. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Kim, J. S., Aheimer, B., Montané Manrara, V., & Bedny, M. (2021). [Shared understanding of color among sighted and blind adults](https://doi.org/10.1073/pnas.2020192118). *PNAS*, 118(33), e2020192118. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Fong, J., et al. (2025). [Novel color via stimulation of individual photoreceptors at population scale](https://doi.org/10.1126/sciadv.adu1052). *Science Advances*, 11(16), eadu1052. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Ramesh, A., et al. (2021). [Zero-shot text-to-image generation](https://arxiv.org/abs/2102.12092). *ICML*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Udandarao, V., et al. (2024). [No "zero-shot" without exponential data: pretraining concept frequency determines multimodal model performance](https://arxiv.org/abs/2404.04125). arXiv:2404.04125. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Gal, R., et al. (2022). [An image is worth one word: personalizing text-to-image generation using textual inversion](https://arxiv.org/abs/2208.01618). arXiv:2208.01618. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Campbell, D. T. (1960). [Blind variation and selective retention in creative thought as in other knowledge processes](https://doi.org/10.1037/h0040373). *Psychological Review*, 67(6), 380–400. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Gabora, L. (2011). [An analysis of the blind variation and selective retention theory of creativity](https://doi.org/10.1080/10400419.2011.571187). *Creativity Research Journal*, 23(2), 155–165. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Simonton, D. K. (2013). [Creative thought as blind variation and selective retention: why creativity is inversely related to sightedness](https://doi.org/10.1037/a0030705). *Journal of Theoretical and Philosophical Psychology*, 33(4), 253–266. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Beaty, R. E., Benedek, M., Silvia, P. J., & Schacter, D. L. (2016). [Creative cognition and brain network dynamics](https://doi.org/10.1016/j.tics.2015.10.004). *Trends in Cognitive Sciences*, 20(2), 87–95. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Beaty, R. E., et al. (2018). [Robust prediction of individual creative ability from brain functional connectivity](https://doi.org/10.1073/pnas.1713532115). *PNAS*, 115(5), 1087–1092. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Limb, C. J., & Braun, A. R. (2008). [Neural substrates of spontaneous musical performance: an fMRI study of jazz improvisation](https://doi.org/10.1371/journal.pone.0001679). *PLoS ONE*, 3(2), e1679. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Pinho, A. L., Ullén, F., Castelo-Branco, M., Fransson, P., & de Manzano, Ö. (2016). [Addressing a paradox: dual strategies for creative performance in introspective and extrospective networks](https://doi.org/10.1093/cercor/bhv130). *Cerebral Cortex*, 26(7), 3052–3063. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Silver, D., et al. (2016). [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961). *Nature*, 529, 484–489. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Koivisto, M., & Grassini, S. (2023). [Best humans still outperform artificial intelligence in a creative divergent thinking task](https://doi.org/10.1038/s41598-023-40858-3). *Scientific Reports*, 13, 13601. Данные: [OSF](https://osf.io/qdz3n/). <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Doshi, A. R., & Hauser, O. P. (2024). [Generative AI enhances individual creativity but reduces the collective diversity of novel content](https://doi.org/10.1126/sciadv.adn5290). *Science Advances*, 10, eadn5290. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Shumailov, I., et al. (2024). [AI models collapse when trained on recursively generated data](https://doi.org/10.1038/s41586-024-07566-y). *Nature*, 631, 755–759. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
29. {:#ref-29} Gerstgrasser, M., et al. (2024). [Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data](https://arxiv.org/abs/2404.01413). arXiv:2404.01413. <a class="ref-back" href="#cite-29" aria-label="Вернуться к тексту">&#8617;</a>
30. {:#ref-30} Marjieh, R., et al. (2024). [Large language models predict human sensory judgments across six modalities](https://doi.org/10.1038/s41598-024-72071-1). *Scientific Reports*, 14, 21445. <a class="ref-back" href="#cite-30" aria-label="Вернуться к тексту">&#8617;</a>
31. {:#ref-31} Smithsonian, 2022. [smithsonianmag.com](https://www.smithsonianmag.com/smart-news/artificial-intelligence-art-wins-colorado-state-fair-180980703/). <a class="ref-back" href="#cite-31" aria-label="Вернуться к тексту">&#8617;</a>
32. {:#ref-32} U.S. Copyright Office Review Board (2023). [Théâtre D'opéra Spatial](https://www.copyright.gov/rulings-filings/review-board/docs/Theatre-Dopera-Spatial.pdf). <a class="ref-back" href="#cite-32" aria-label="Вернуться к тексту">&#8617;</a>
33. {:#ref-33} Thaler v. Perlmutter, No. 23-5233 ([D.C. Cir. 2025](https://media.cadc.uscourts.gov/opinions/docs/2025/03/23-5233.pdf)); Верховный суд отказался рассматривать дело, No. 25-449 ([2026](https://www.supremecourt.gov/docket/docketfiles/html/public/25-449.html)). <a class="ref-back" href="#cite-33" aria-label="Вернуться к тексту">&#8617;</a>
34. {:#ref-34} Shin, M., Kim, J., van Opheusden, B., & Griffiths, T. L. (2023). [Superhuman artificial intelligence can improve human decision-making by increasing novelty](https://doi.org/10.1073/pnas.2214840120). *PNAS*, 120(12), e2214840120. <a class="ref-back" href="#cite-35" aria-label="Вернуться к тексту">&#8617;</a>
{: .tfs-refs}

Рисунки, опыт с температурой и данные для графиков лежат в папке [articles/creative_ai](https://github.com/mlsamurai/articles/tree/main/creative_ai).

{% endraw %}
