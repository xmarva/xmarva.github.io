---
layout: term
permalink: /ru/glossary/cerebellum/
term: cerebellum
title: "Мозжечок"
aka: "Cerebellum"
seo_title: "Мозжечок, как мозг учится на собственных промахах"
seo_description: "В мозжечке большая часть нейронов мозга, и он делает движения точными. Опыт с очками-призмами на Python, щекотка и женщина, которая жила без мозжечка."
answer: "Мозжечок — часть мозга на затылке, под корой. Он сравнивает то, что вы хотели сделать, с тем, что вышло, и немного поправляет следующее движение. Благодаря ему движения становятся плавными и точными. В нём около четырёх пятых всех нейронов мозга."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Чем живая нервная клетка отличается от искусственной"
sources:
  - "Martin, T. A., Keating, J. G., Goodkin, H. P., et al. (1996). [Throwing while looking through prisms. I. Focal olivocerebellar lesions impair adaptation](https://doi.org/10.1093/brain/119.4.1183). Brain, 119 ( Pt 4), 1183–1198."
  - "Marr, D. (1969). [A theory of cerebellar cortex](https://doi.org/10.1113/jphysiol.1969.sp008820). Journal of Physiology, 202(2), 437–470."
  - "Blakemore, S. J., Wolpert, D. M., & Frith, C. D. (1998). [Central cancellation of self-produced tickle sensation](https://doi.org/10.1038/2870). Nature Neuroscience, 1(7), 635–640."
  - "Yu, F., Jiang, Q. J., Sun, X. Y., & Zhang, R. W. (2015). [A new case of complete primary cerebellar agenesis: clinical and imaging findings in a living patient](https://doi.org/10.1093/brain/awu239). Brain, 138(Pt 6), e353."
  - "Schmahmann, J. D., & Sherman, J. C. (1998). [The cerebellar cognitive affective syndrome](https://doi.org/10.1093/brain/121.4.561). Brain, 121 ( Pt 4), 561–579."
near: [motor-cortex, procedural-memory, predictive-coding, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-cerebellum.png
og_image_alt: "Мозжечок, как мозг учится на собственных промахах"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/cerebellum.liquid %}

## Четыре пятых всех нейронов

Мозжечок весит около 150 граммов, десятую часть мозга. Но в нём 69 миллиардов нейронов из 86. Большинство из них — крошечные клетки-зёрна, самые маленькие в мозге.

Долго считалось, что мозжечок занят только движениями и равновесием. Если он повреждён, человек идёт нетвёрдо и промахивается мимо чашки, когда тянется за ней.

## Очки, которые сдвигают мир

Наденьте очки с призмами, которые сдвигают всё в сторону, и бросьте мяч в цель. Первый бросок уйдёт мимо. Через один-два десятка бросков вы будете попадать. Снимите очки, и вы снова промахнётесь, но уже в другую сторону. Ничего особенного вы при этом не замечаете. Мозг сам поправил прицел.

В 1996 году группа Тома Тача повторила это с людьми, у которых повреждён мозжечок. Многие из них промахивались всё время, пока были в очках. А когда очки снимали, они сразу попадали, потому что отменять было нечего.

```python
def throws(learning):
    """Where a ball lands, in centimetres from the target; the glasses shift everything by 30."""
    correction, landed = 0, []
    for shift, times in ((0, 3), (30, 15), (0, 15)):    # without glasses, with glasses, without again
        for _ in range(times):
            miss = shift + correction
            landed.append(round(miss))
            correction -= learning * miss               # the next throw is corrected by a share of the miss
    return landed

for name, learning in (("healthy cerebellum", 0.25), ("damaged cerebellum", 0.0)):
    t = throws(learning)
    print(name)
    print("  glasses on: ", *t[3:18])
    print("  glasses off:", *t[18:])
```

<pre class="gl-out" markdown="0"><code>healthy cerebellum
  glasses on:  30 22 17 13 9 7 5 4 3 2 2 1 1 1 1
  glasses off: -30 -22 -17 -12 -9 -7 -5 -4 -3 -2 -2 -1 -1 -1 -1
damaged cerebellum
  glasses on:  30 30 30 30 30 30 30 30 30 30 30 30 30 30 30
  glasses off: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</code></pre>

*Healthy cerebellum* — здоровый мозжечок, *damaged* — повреждённый, *glasses on* — в очках, *glasses off* — без очков. Каждое число — на сколько сантиметров бросок ушёл от цели. Здоровый мозжечок поправляет прицел на четверть каждого промаха. С повреждённым ничего не поправляется. У настоящих людей разброс больше, но картина та же.

## Учитель внутри головы

В 1969 году Дэвид Марр предположил, как это может работать. Каждая крупная клетка мозжечка, клетка Пуркинье, получает сигналы примерно от 200 тысяч волокон. Одно особое волокно приходит к ней из другого места и сообщает о промахе. После его сигнала меняются те контакты, которые только что были активны.

Это похоже на обучение с учителем. Есть вход, выход и ошибка, и веса меняются так, чтобы ошибка стала меньше. Точно ли всё устроено именно так, учёные спорят до сих пор.

## Почему нельзя пощекотать себя

Мозжечок ещё и предсказывает, что вы почувствуете от собственного движения. В 1998 году Сара-Джейн Блейкмор с коллегами щекотали людям ладонь кусочком поролона прямо в сканере. Когда человек двигал поролон сам, было не так щекотно, и активность подсказывала, что мозжечок предсказал касание заранее. То, что предсказано, ощущается слабее.

## Жизнь без мозжечка

В 2014 году врачи в Китае обследовали женщину 24 лет, которая жаловалась на головокружение. На месте мозжечка была жидкость. Ходить она научилась поздно и ходила нетвёрдо, говорила немного нечётко, но была замужем и растила ребёнка. Если части мозга нет с рождения, другие части могут взять на себя долю её работы.

Мозжечок помогает не только двигаться. Людям с его повреждением часто труднее планировать, подбирать слова и управлять своими эмоциями.
