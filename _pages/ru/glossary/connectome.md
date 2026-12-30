---
layout: term
permalink: /ru/glossary/connectome/
term: connectome
title: "Коннектом"
aka: "Connectome, карта связей мозга"
seo_title: "Коннектом, карта всех связей между клетками мозга"
seo_description: "Коннектом — это полная карта связей между нервными клетками. Червь с 302 клетками, муха со 139 255, крупинка коры человека и то, чего на такой карте нет."
answer: "Коннектом — это карта всех связей нервной системы, что-то вроде электрической схемы. На ней видно, какая клетка с какой соединена и сколькими контактами. Полные карты сделаны для крошечного червя и для мухи дрозофилы. Для человека есть карта кусочка размером с крупинку и грубая карта больших пучков между областями."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Чем соединены нервные клетки и что идёт по этим связям"
sources:
  - "White, J. G., Southgate, E., Thomson, J. N., & Brenner, S. (1986). [The structure of the nervous system of the nematode Caenorhabditis elegans](https://doi.org/10.1098/rstb.1986.0056). Philosophical Transactions of the Royal Society B, 314(1165), 1–340."
  - "Dorkenwald, S., Matsliah, A., Sterling, A. R., et al. (2024). [Neuronal wiring diagram of an adult brain](https://doi.org/10.1038/s41586-024-07558-y). Nature, 634(8032), 124–138."
  - "Shapson-Coe, A., Januszewski, M., Berger, D. R., et al. (2024). [A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution](https://doi.org/10.1126/science.adk4858). Science, 384(6696), eadk4858."
  - "Shiu, P. K., Sterne, G. R., Spiller, N., et al. (2024). [A Drosophila computational brain model reveals sensorimotor processing](https://doi.org/10.1038/s41586-024-07763-9). Nature, 634(8032), 210–219."
near: [neuron, synapse, cerebral-cortex, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-connectome.png
og_image_alt: "Коннектом, карта всех связей между клетками мозга"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/connectome.liquid %}

## Карта червя, на которую ушло пятнадцать лет

В 1986 году Джон Уайт, Сидней Бреннер и их коллеги опубликовали работу на 340 страниц. В ней была вся нервная система червя длиной в миллиметр, все 302 нейрона и около 7000 контактов. Червя разрезали на тысячи тонких слоёв, сфотографировали и проследили каждое волокно вручную, цветными ручками.

В 2024 году команда из сотен людей закончила карту мозга дрозофилы. В ней 139 255 нейронов и 50 миллионов контактов. Обводили программы, а учёные и добровольцы исправляли ошибки. Вручную на это ушли бы тысячи лет.

## Крупинка коры человека

В том же году вышла карта одного кубического миллиметра коры человека, удалённого во время операции. В нём оказалось 57 тысяч клеток и 150 миллионов контактов. Снимки заняли 1,4 петабайта, то есть 1,4 миллиона гигабайт.

Сколько занял бы весь мозг?

```python
piece = 1.4                                         # petabytes for one cubic millimetre of the human cortex
brain = 1_200_000                                   # cubic millimetres in a human brain
total = piece * brain
print(f"the whole brain: {total / 1e6:.1f} million petabytes")
print(f"that is {total * 1000 / 20 / 1e6:.0f} million hard drives of 20 terabytes")
print(f"the worm has {302:,} nerve cells, the fly {139_255:,}, a human {86_000_000_000:,}")
print(f"a human has {86e9 / 139_255:,.0f} times more than the fly")
```

<pre class="gl-out" markdown="0"><code>the whole brain: 1.7 million petabytes
that is 84 million hard drives of 20 terabytes
the worm has 302 nerve cells, the fly 139,255, a human 86,000,000,000
a human has 617,572 times more than the fly</code></pre>

*The whole brain* — весь мозг в миллионах петабайт, *hard drives* — жёсткие диски, *worm, fly, human* — число нервных клеток у червя, мухи и человека. Значит, для данных одного человека понадобилось бы 84 миллиона больших дисков. Поэтому учёные собираются сначала сделать карту целого мозга мыши.

О коннектоме человека говорят и в другом смысле. С помощью МРТ у живого человека можно увидеть толстые пучки волокон между областями. Это карта автострад, на которой нет улиц и домов.

## Что можно узнать по карте

В мозге мухи нашли кольцо клеток, которое работает как компас. В программе с теми же связями активность действительно движется по кольцу, когда муха поворачивается. Другая группа взяла карту целого мозга мухи, дала всем клеткам одно и то же простое правило и включила те из них, что чувствуют сладкое. Вслед за ними включились клетки, которые высовывают хоботок, как у настоящей мухи.

## Почему это не копия разума

Карта червя существует сорок лет, и всё же никто не может полностью предсказать, что червь сделает.

Карта говорит, кто с кем соединён. Она почти не говорит, насколько силён контакт прямо сейчас, какие вещества плавают вокруг и как клетка меняется с опытом. Точно так же мало знать архитектуру нейросети. Без её весов нельзя сказать, что она ответит.
