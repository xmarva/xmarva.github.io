---
layout: post
lang: ru
permalink: /ru/blog/2026/cognitive-science-05-attention-binding/
title: "Как люди и нейросети путают цвета и формы"
date: 2026-12-25 09:05:00
description: "Проблема связывания у людей и у моделей зрения и языка. Зрительный поиск, иллюзорные сочетания, рабочая память, ошибки подмены и Qwen3-VL на Python"
tags: [cognitive-science, attention, visual-search, binding-problem, working-memory, vision-language-models, illusory-conjunctions, guided-search]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/05/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/05/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Вычислительная когнитивная наука</strong> · урок 5 из 21 · <a href="/teaching/computational-cognitive-science/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-05-attention-and-binding">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c05_attention_binding.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">код на GitHub</a></p>

Чтобы перепутать, что какого цвета и какой формы, не обязательно быть человеком. В 2024 году Деклан Кэмпбелл, Тейлор Уэбб и их коллеги усадили GPT-4o, Claude 3.5 Sonnet и Gemini Ultra 1.5 за классический тест из психологии внимания, на котором давно ловят людей.

Найдите зелёную букву L среди красных L и зелёных T. Пока букв на экране было пять, модели отвечали верно примерно в девяти случаях из десяти, а чем больше их становилось, тем хуже шло дело.

Зато единственный зелёный круг среди красных они находили безошибочно и при пятидесяти. Считали эти же модели почти безупречно до пяти, а дальше плохо. Описывая же картинку, чаще всего путались там, где одни и те же формы и цвета встречались у разных предметов<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., &amp; Webb, T. W. (2024). Understanding the limits of vision language models through the lens of the binding problem. Advances in Neural Information Processing Systems, 37, 113436–113460.">1</a>]</sup>.

Энн Трейсман узнала бы каждую из этих ошибок. В начале 1980-х она на десятую или пятую долю секунды показывала людям ряды цветных букв. И люди, случалось, перекрашивали букву в цвет, которого у неё не было: он принадлежал другой букве того же ряда.

В увиденном они не сомневались и «очень удивлялись, узнав, сколько ошибок сочетания наделали» ([Treisman & Schmidt, 1982](https://doi.org/10.1016/0010-0285(82)90006-8)).

Саму Трейсман удивить было труднее: такие ошибки предсказывала её теория, опубликованная двумя годами раньше. Мозг, по этой теории, регистрирует цвета, формы и ориентации параллельно и порознь, а связывает их воедино только внимание, которое навещает предметы по одному. В когнитивной науке мало найдётся идей влиятельнее.

Кэмпбелл с коллегами пришли к выводу, что модели зрения и языка (vision language models, VLM) ошибаются там же, где и люди, которым на такой обход не хватило времени.

Для машины, обученной на миллиардах картинок, утверждение сильное. Тем приятнее, что его можно как следует проверить.

В этом уроке мы сверим его с четырьмя наборами данных о людях, и в каждом известно время. Первый — зрительный поиск, измеренный с точностью до миллисекунды у людей, которые могли смотреть сколько угодно. Во втором люди считали точки, вспыхивавшие на 40–640 мс, в третьем смотрели на цветные буквы Трейсман, мелькнувшие на 150 мс. В четвёртом они видели цвета от 100 мс до 2 с, а потом держали их в памяти.

По другую сторону стоит открытая модель Qwen3-VL-4B, у которой можно прочитать веса внимания, и пять её родственниц, от 2 до 9 млрд параметров.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Qwen3-VL-4B ищет так же, как человек, которому некогда осмотреть экран.

Красную полоску среди зелёных она находит без единой ошибки, сколько бы зелёных ни было. А красную вертикальную среди красных горизонтальных и зелёных вертикальных теряет тем чаще, чем полнее экран. Вдоль той же кривой слабеет поиск у людей, если взять их времена реакции и оборвать ответы на 575 мс. Стоит нескольким буквам попасть в один токен изображения, и на вопрос о цвете одной буквы модель называет цвет другой, а цвет, которого на экране нет, куда реже. Это и есть иллюзорные сочетания, которые Энн Трейсман нашла у людей.

Если цель выдаёт один признак, внимания ей достаётся от модели в 44 раза больше, чем отвлекающей фигуре, а если нужны два признака сразу, всего в 2,5 раза. Можно показывать фигуры по одной, как обходит их человеческое внимание. Тогда модель ищет безупречно, но расплачивается за каждую фигуру отдельным проходом.

<div class="stats">
<div class="stat"><span class="stat-value">575 мс</span><span class="stat-label">при таком сроке на ответ люди ищут красную вертикальную полоску почти так же, как Qwen3-VL-4B, от 3 до 18 фигур на экране</span></div>
<div class="stat"><span class="stat-value">38 %</span><span class="stat-label">вероятности модель отдаёт цветам двух других букв, если три буквы стоят через 12 пикселей, и всего 0,1 %, если через 48; у людей после вспышки на 150 мс таких ответов 26 %</span></div>
<div class="stat"><span class="stat-value">0,79 → 3,64</span><span class="stat-label">так растёт чувствительность модели d′ в поиске по сочетанию признаков среди 48 фигур, если вместо одного взгляда на весь экран дать ей по взгляду на каждую фигуру</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/05/ru/hero-light.png" width="760" alt="Иллюзорные сочетания у людей и у Qwen3-VL-4B. Слева строка из цифры, трёх цветных букв и ещё одной цифры, 7 H X T 4, которая вспыхивала на 150 мс. На вопрос о цвете буквы X 200 человек в 51 % случаев назвали её собственный цвет, в 26 % цвет другой буквы и в 23 % цвет, которого на экране не было. Справа похожая строка, 5 S X O 2, которую показали Qwen3-VL-4B, расставив буквы через 12 пикселей, так что на один токен изображения размером 32 на 32 пикселя приходятся два или три знака. Модель называет собственный цвет буквы X в 52 % случаев, цвет другой буквы в 38 %, отсутствующий цвет в 11 %, а когда буквы стоят через 48 пикселей, верный цвет она называет в 98,9 % случаев" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/05/ru/hero-dark.png" width="760" alt="Иллюзорные сочетания у людей и у Qwen3-VL-4B. Слева строка из цифры, трёх цветных букв и ещё одной цифры, 7 H X T 4, которая вспыхивала на 150 мс. На вопрос о цвете буквы X 200 человек в 51 % случаев назвали её собственный цвет, в 26 % цвет другой буквы и в 23 % цвет, которого на экране не было. Справа похожая строка, 5 S X O 2, которую показали Qwen3-VL-4B, расставив буквы через 12 пикселей, так что на один токен изображения размером 32 на 32 пикселя приходятся два или три знака. Модель называет собственный цвет буквы X в 52 % случаев, цвет другой буквы в 38 %, отсутствующий цвет в 11 %, а когда буквы стоят через 48 пикселей, верный цвет она называет в 98,9 % случаев" loading="lazy">

**Что мы сделаем**

1. Измерим зрительный поиск у 29 человек, всего 116 000 показов, и увидим, когда за находку приходится платить временем.
2. Построим управляемый поиск, главную модель того, как внимание обходит экран, и подгоним её под этих людей.
3. Поставим людям срок и посмотрим, на что похож их поиск, когда время вышло.
4. Дадим те же картинки открытой модели зрения и языка и проследим, куда направлено её внимание.
5. Сосчитаем точки вместе с людьми, которые видели их от 40 до 640 мс, и вместе с моделью.
6. Покажем на миг цветные буквы, как Энн Трейсман, и сосчитаем иллюзорные сочетания у людей и у модели.
7. Подгоним модель смеси для рабочей памяти и найдём ошибки подмены, то есть сбои связывания в памяти.
8. Подарим модели прожектор внимания и узнаем, во что он обходится и что даёт.
9. Проведём через те же проверки шесть моделей, от Qwen3-VL-2B до Qwen3.5-9B.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU T4 x2*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Данные о людях ноутбук скачает из первоисточников сам, это примерно 75 МБ. Модели весят куда больше: 9 ГБ у Qwen3-VL-4B и около 65 ГБ у всех шести, зато каждая модель после использования удаляется. На двух T4 всё вместе занимает минут 55, а на одной две самые большие модели пропускаются.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import gc
import math
import time
import urllib.request
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import i0e
from scipy.stats import norm
import torch
from huggingface_hub import scan_cache_dir

warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
DATA = WORK_DIR / "c05"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=600) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4 x 2</code></pre>

## 1. Одно слово, два внимания
{: id="1-two-meanings-of-attention"}

«Каждый знает, что такое внимание», — написал в 1890 году Уильям Джеймс и на всякий случай тут же объяснил: ум «ясно и живо овладевает одним из нескольких предметов или ходов мысли, которые кажутся возможными одновременно»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: James, W. (1890). The Principles of Psychology, Vol. 1, Chapter XI, Attention. Henry Holt.">2</a>]</sup>.

Главное здесь слово *одним*. Для психолога внимание похоже на узкое горлышко. Мир предлагает больше, чем ум способен обработать за раз, и внимание решает, что пройдёт и в каком порядке.

Машинное обучение позаимствовало это слово в 2014 году. Дмитрий Бахданау, Кёнхён Чо и Йошуа Бенжио позволили сети-переводчику оглядываться на слова исходного предложения и взвешивать их, и это взвешивание назвали вниманием<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Bahdanau, D., Cho, K., &amp; Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ICLR 2015.">3</a>]</sup>.

Три года спустя на нём построили трансформер<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; Polosukhin, I. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.">4</a>]</sup>. Такое внимание вычисляет взвешенное среднее.

Каждый токен выставляет оценку каждому другому, оценки превращаются в веса с суммой, равной единице, и токен вбирает в себя всех сразу, от кого-то много, от остальных понемногу. Десятки голов в десятках слоёв делают это бок о бок. Никакого узкого горлышка, и никто не ждёт своей очереди.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/05/ru/two-attentions-light.png" width="760" alt="У психологов внимание обходит предметы по очереди, у трансформера охватывает все токены сразу. Слева шесть предметов на экране и прожектор внимания, который переходит от одного к другому и навещает их по порядку, первый, второй, третий; признаки внутри прожектора связываются в один предмет. Справа один токен трансформера смотрит сразу на шесть токенов, и толщина линий показывает веса внимания, 0,41, 0,22, 0,14, 0,10, 0,08 и 0,05, в сумме единица; в Qwen3-VL-4B так работают бок о бок 32 головы в каждом из 36 слоёв" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/05/ru/two-attentions-dark.png" width="760" alt="У психологов внимание обходит предметы по очереди, у трансформера охватывает все токены сразу. Слева шесть предметов на экране и прожектор внимания, который переходит от одного к другому и навещает их по порядку, первый, второй, третий; признаки внутри прожектора связываются в один предмет. Справа один токен трансформера смотрит сразу на шесть токенов, и толщина линий показывает веса внимания, 0,41, 0,22, 0,14, 0,10, 0,08 и 0,05, в сумме единица; в Qwen3-VL-4B так работают бок о бок 32 головы в каждом из 36 слоёв" loading="lazy">

Сводит два эти внимания вместе одна старая задача мозга. Зрение рано раскладывает увиденное на признаки: одни клетки следят за цветом, другие за ориентацией, третьи за движением, и располагаются они отчасти в разных местах.

Покажите человеку красную вертикальную полоску рядом с зелёной горизонтальной, и откликнутся клетки красного, зелёного, вертикального и горизонтального. Какой цвет у какой полоски, из этого списка не узнать. Это и называют проблемой связывания ([Treisman, 1996](https://doi.org/10.1016/S0959-4388(96)80070-5)), и нейросетям она досталась тоже.

Кристоф фон дер Мальсбург любил пример из отчёта Фрэнка Розенблатта 1961 года. В сети есть четыре нейрона: один для треугольника, один для квадрата, один для «вверху» и один для «внизу».

Пусть включились все четыре. Тогда «неясно, треугольник или квадрат находится наверху» ([von der Malsburg, 1999](https://doi.org/10.1016/S0896-6273(00)80825-9)). У Розенблатта имелось и лекарство, и называлось оно избирательным вниманием.

Энн Трейсман поручила связывание вниманию. По её теории интеграции признаков, сами признаки регистрируются параллельно по всему полю зрения, каждый на своей карте, а внимание, переходя с места на место, склеивает найденные там признаки в предмет ([Treisman & Gelade, 1980](https://doi.org/10.1016/0010-0285(80)90005-5)). Там, где внимание не побывало, признаки плавают сами по себе, и ум может соединить их неверно.

Первая половина этого устройства у VLM есть, и даже с избытком. Её зрительный энкодер превращает в вектор каждый патч, то есть кусочек картинки, причём все патчи сразу. Умеет ли она хоть как-то разбираться с предметами по одному, мы и выясним в этом уроке.

## 2. Во что обходится красная полоска
{: id="2-visual-search-in-people"}

Свою теорию Трейсман проверяла зрительным поиском. Вы ищете цель среди дистракторов, то есть отвлекающих фигур, и как можно быстрее жмёте одну клавишу, если цель есть, и другую, если её нет.

Если цель отличается от всего остального одним признаком, как красная полоска среди зелёных, она сама бросается в глаза. Карты признаков находят её параллельно, и время ответа почти не зависит от числа дистракторов.

Хуже, когда цель задана сочетанием признаков: скажем, она красная *и* вертикальная, а вокруг красные горизонтальные и зелёные вертикальные полоски. Ни одна карта в одиночку её не найдёт. Вниманию приходится обходить фигуры, и каждая лишняя стоит времени.

Трейсман и Джелад нашли эту цену, а вместе с ней и кое-что поточнее: когда цели на экране не было, каждая фигура обходилась примерно вдвое дороже, чем когда она была. Так и должно быть, если проверять фигуры одну за другой и останавливаться на цели. Когда цель есть, проверить придётся в среднем половину фигур, когда её нет, все.

Джереми Вольф, Эван Палмер и Тодд Горовиц провели три классических поиска примерно по 4000 показов на человека. Этого хватило, чтобы кроме среднего увидеть всё распределение времени реакции<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Wolfe, J. M., Palmer, E. M., &amp; Horowitz, T. S. (2010). Reaction time distributions constrain models of visual search. Vision Research, 50(14), 1304–1311. Data: Wolfe lab data sets.">5</a>]</sup>.

В первом поиске, по одному признаку, красная вертикальная полоска прячется среди зелёных вертикальных. Во втором, по сочетанию признаков, та же полоска стоит среди красных горизонтальных и зелёных вертикальных. В третьем, по взаимному расположению, надо найти двойку среди пятёрок. Начерчены они как на электронных часах, из одних и тех же чёрточек, только расставленных по-разному.

Картинка оставалась на экране до самого ответа. Данные лаборатория выложила для всех желающих и просит только указывать, откуда они взяты, поэтому ноутбук скачивает их прямо с её страницы. Времена реакции короче 200 мс и длиннее 4 с (для цифр 8 с) мы, как и авторы, отбросим.

```python
WOLFE = "https://search.bwh.harvard.edu/new/data_sets/"
FILES = {
    "feature": "FeatureSearch4000trials.csv",
    "conjunction": "Full%20Data%20Sets%20to%20Post/ConjunctionSearch4000trials.csv",
    "spatial": "Full%20Data%20Sets%20to%20Post/2_vs_5_4000trials.csv",
}
parts = []
for task, name in FILES.items():
    raw = pd.read_csv(fetch(WOLFE + name, task + ".csv"), encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    if "BlockReport" in raw:  # the feature file keeps its practice trials
        raw = raw[raw["BlockReport"] == "experiment"]
    part = pd.DataFrame(
        {
            "task": task,
            "person": task + "-" + raw.iloc[:, 0].astype(str),
            "set size": raw["setsize"],
            "present": raw["message"].isin(["HIT", "MISS"]),
            "said yes": raw["message"].isin(["HIT", "FA"]),
            "rt": raw["RT"] if "RT" in raw else raw["RT(ms)"],
        }
    )
    parts.append(part)
search = pd.concat(parts, ignore_index=True)
search["correct"] = search["present"] == search["said yes"]
longest = np.where(search["task"] == "spatial", 8000, 4000)  # Wolfe's own cut-offs
search = search[(search["rt"] >= 200) & (search["rt"] <= longest)]
print(f"{search['person'].nunique()} people, {len(search):,} trials")
display(table(search.groupby("task")["person"].nunique().rename("people").reset_index()))
search.head()
```

<pre class="tfs-printed" markdown="0"><code>29 people, 115,696 trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>task</th>
      <th>person</th>
      <th>set size</th>
      <th>present</th>
      <th>said yes</th>
      <th>rt</th>
      <th>correct</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>18</td>
      <td>True</td>
      <td>True</td>
      <td>388</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>3</td>
      <td>False</td>
      <td>False</td>
      <td>713</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>True</td>
      <td>True</td>
      <td>405</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>True</td>
      <td>True</td>
      <td>326</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>feature</td>
      <td>feature-mp</td>
      <td>6</td>
      <td>False</td>
      <td>False</td>
      <td>351</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div></div>

```python
correct_rt = (
    search[search["correct"]]
    .groupby(["task", "present", "set size", "person"])["rt"]
    .mean()
    .groupby(["task", "present", "set size"])
    .mean()
)
SIZES = [3, 6, 12, 18]
TASKS = ["feature", "conjunction", "spatial"]
TASK_NAMES = {
    "feature": "Feature search\nred among green",
    "conjunction": "Conjunction search\nred vertical among red horizontal\n"
    "and green vertical",
    "spatial": "Spatial configuration search\na 2 among 5s",
}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
slopes = []
for ax, task in zip(axes, TASKS):
    for present, style in [(True, "o-"), (False, "s--")]:
        rts = correct_rt[task, present].reindex(SIZES)
        slope = np.polyfit(SIZES, rts.values, 1)[0]
        slopes.append([task, "present" if present else "absent", round(slope, 1)])
        which = "target present" if present else "target absent"
        label = f"{which}, {slope:.0f} ms per item"
        ax.plot(SIZES, rts.values, style, color=COLORS["dec"], label=label)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
    ax.legend(fontsize=7, loc="upper left")
axes[0].set_ylabel("mean correct reaction time, ms")
plt.tight_layout()
plt.show()
slopes = pd.DataFrame(slopes, columns=["task", "target", "ms per item"])
slopes = slopes.pivot(index="task", columns="target", values="ms per item")
table(slopes.loc[TASKS].reset_index())
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-01.png" alt="Лишняя фигура на экране почти ничего не стоит в одном поиске и дорого обходится в другом. Слева направо растёт число фигур, от 3 до 18, снизу вверх среднее время верного ответа; сплошная линия относится к показам с целью, пунктир к показам без неё. При поиске по одному признаку линии лежат ровно, при поиске по сочетанию полого поднимаются, а при поиске двойки среди пятёрок доходят без цели до двух с лишним секунд" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">absent</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">present</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.10</td></tr></tbody></table></div>

Красная полоска бросается в глаза: лишняя фигура стоит около 1 мс, то есть ничего. В поиске по сочетанию за неё берут 9 мс, когда цель есть, и 26 мс, когда её нет.

С двойкой среди пятёрок цены уже кусаются, 43 и 95 мс за цифру. Прежде чем сказать «нет», человек разглядывает восемнадцать цифр заметно дольше двух секунд. В обоих трудных поисках линия без цели круче линии с целью по меньшей мере вдвое, в 2,8 раза для сочетания и в 2,2 раза для цифр. От поиска, который останавливается на цели, ждут отношения два к одному, и здесь оно примерно такое или больше.

Поиск по сочетанию у Вольфа идёт гораздо быстрее, чем в первых опытах Трейсман, и случай это обычный. Собрав наклоны из множества исследований, Вольф увидел непрерывный ряд от ровных до крутых. Никакого промежутка между «параллельными» поисками и «последовательными» в нём не нашлось<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Wolfe, J. M. (1998). What can 1 million trials tell us about visual search? Psychological Science, 9(1), 33–39.">6</a>]</sup>.

Красная вертикальная полоска относится к лёгким сочетаниям, потому что подталкивать внимание к цели могут и цвет, и ориентация. Каким образом, разберёмся в следующем разделе.

```python
errors = 1 - search.groupby(["task", "present", "set size"])["correct"].mean()
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for task, colour in zip(TASKS, [COLORS["data"], COLORS["dec"], COLORS["att"]]):
    axes[0].plot(SIZES, errors[task, True].values * 100, "o-", color=colour, label=task)
    false_alarms = errors[task, False].values * 100
    axes[0].plot(SIZES, false_alarms, "s--", color=colour, alpha=0.6)
axes[0].set_xlabel("items on the screen")
axes[0].set_ylabel("errors, %")
axes[0].set_xticks(SIZES)
axes[0].set_title("Misses (solid) and false alarms (dashed)", fontsize=10)
axes[0].legend(fontsize=8)
conj = search[search["correct"] & search["present"] & (search["task"] == "conjunction")]
for size, alpha in zip(SIZES, [1, 0.75, 0.5, 0.3]):
    axes[1].hist(
        conj.loc[conj["set size"] == size, "rt"],
        bins=np.arange(200, 2000, 40),
        histtype="step",
        density=True,
        color=COLORS["dec"],
        alpha=alpha,
        lw=1.6,
        label=f"{size} items",
    )
axes[1].set_xlabel("reaction time, ms")
axes[1].set_ylabel("density")
axes[1].set_title("Conjunction search, target present", fontsize=10)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-02.png" alt="Чем больше фигур, тем чаще люди проглядывают цель и тем дольше ищут. Слева доля ошибок при разном числе фигур, сплошные линии показывают пропуски цели, пунктир ложные тревоги. Справа распределения времени реакции в поиске по сочетанию признаков для 3, 6, 12 и 18 фигур: чем фигур больше, тем длиннее правый хвост" loading="lazy">

То же видно и по ошибкам. В трудных поисках пропусков становится больше вместе с числом фигур, от 2 % до 5 % для сочетания и от 2 % до 9 % для цифр, а ложные тревоги остаются редкими. Уж если люди ошибаются, то проглядывают цель, которая есть, и почти никогда не видят ту, которой нет.

Справа видно, как с каждым прибавлением фигур расплывается распределение времени реакции в поиске по сочетанию. Правый хвост у него вытягивается, потому что порой поиск добирается до цели поздно.

## 3. Управляемый поиск с нуля
{: id="3-guided-search-from-scratch"}

С такими данными у теории интеграции признаков вышла неприятность. Если бы внимание выбирало фигуры наугад, поиск по сочетанию обходился бы так же дорого, как любой другой последовательный поиск, а он часто стоит намного меньше.

Вольф, Кайл Кейв и Сьюзан Франзел предположили, что параллельная ступень умеет не только замечать цели, которые сами бросаются в глаза. Из признаков, взвешенных по тому, что вы ищете, она составляет карту приоритетов, и внимание обходит фигуры в порядке приоритета<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Wolfe, J. M., Cave, K. R., &amp; Franzel, S. L. (1989). Guided search: an alternative to the feature integration model for visual search. Journal of Experimental Psychology: Human Perception and Performance, 15(3), 419–433.">7</a>]</sup>.

Когда вы ищете красную вертикальную полоску, надбавку получает всё красное и всё вертикальное. Цели достаются обе надбавки, поэтому внимание обычно навещает её рано. Карта, правда, шумит, и потому подсказка не безошибочна. Называется эта модель управляемым поиском (Guided Search), и дожила она уже до шестой версии<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Wolfe, J. M. (2021). Guided Search 6.0: an updated model of visual search. Psychonomic Bulletin &amp; Review, 28(4), 1060–1092.">8</a>]</sup>.

Построим её из двух половин. Параллельная работает с пикселями картинки, похожей на картинки Вольфа. Нарисуем её в размере 448 × 448 пикселей, в том самом, в каком она потом достанется модели зрения и языка. Последовательная половина работает с фигурами, и её мы подгоним под людей.

```python
def search_display(task, n, present, rng, size=448, grid=8):
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    step = size / grid
    centres = []
    for k in rng.choice(grid * grid, n, replace=False):
        row, col = divmod(int(k), grid)
        x = (col + 0.5) * step + rng.uniform(-8, 8)
        y = (row + 0.5) * step + rng.uniform(-8, 8)
        centres.append((x, y))
    for i, (x, y) in enumerate(centres):
        target = present and i == 0
        if task == "feature":
            draw_bar(draw, x, y, "red" if target else "green", vertical=True)
        elif task == "conjunction":
            if target:
                draw_bar(draw, x, y, "red", vertical=True)
            elif i % 2 == 0:
                draw_bar(draw, x, y, "red", vertical=False)
            else:
                draw_bar(draw, x, y, "green", vertical=True)
        else:
            draw_digit(draw, x, y, "2" if target else "5")
    return image, centres


BAR_COLOURS = {"red": (215, 35, 35), "green": (35, 155, 60)}
SEGMENTS = {  # a seven-segment digit on a 1 x 2 box
    "top": (0, 0, 1, 0),
    "upper left": (0, 0, 0, 1),
    "upper right": (1, 0, 1, 1),
    "middle": (0, 1, 1, 1),
    "lower left": (0, 1, 0, 2),
    "lower right": (1, 1, 1, 2),
    "bottom": (0, 2, 1, 2),
}
DIGITS = {
    "2": ["top", "upper right", "middle", "lower left", "bottom"],
    "5": ["top", "upper left", "middle", "lower right", "bottom"],
}


def draw_bar(draw, x, y, colour, vertical, long=30, short=9):
    w, h = (short, long) if vertical else (long, short)
    draw.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], fill=BAR_COLOURS[colour])


def draw_digit(draw, x, y, digit, scale=13):
    for name in DIGITS[digit]:
        x0, y0, x1, y1 = SEGMENTS[name]
        start = (x + (x0 - 0.5) * scale, y + (y0 - 1) * scale)
        end = (x + (x1 - 0.5) * scale, y + (y1 - 1) * scale)
        draw.line([start, end], fill=(25, 25, 25), width=4)


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
examples = {}
for ax, task in zip(axes, TASKS):
    image, centres = search_display(task, 18, True, rng)
    examples[task] = (image, centres)
    ax.imshow(image)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-03.png" alt="Три картинки для зрительного поиска, по 18 фигур на каждой. Слева красная вертикальная полоска среди зелёных, посередине красная вертикальная среди красных горизонтальных и зелёных вертикальных, справа двойка среди пятёрок" loading="lazy">

Параллельная ступень раскладывает картинку на карты признаков, как на схемах Трейсман: карту красного, карту зелёного, карту вертикального и карту горизонтального. Для цвета хватает порога на значения пикселей.

Ориентацию находит морфологическое размыкание, которое оставляет от фигуры только те части, где умещается длинный тонкий щуп: вертикальный щуп проходит вдоль вертикальных полосок, а в горизонтальных ему тесно.

Каждая карта вычисляется сразу для всей картинки и ничего не знает об остальных. Затем пиксели собираются в фигуры, и каждой фигуре достаётся её доля на каждой карте.

```python
def feature_maps(image):
    pixels = np.asarray(image).astype(float)
    red = (pixels[..., 0] > 150) & (pixels[..., 1] < 100)
    green = (pixels[..., 1] > 120) & (pixels[..., 0] < 100)
    ink = red | green
    # a bar survives an opening with a long thin structure only along its own direction
    vertical = ndimage.binary_opening(ink, structure=np.ones((21, 1)))
    horizontal = ndimage.binary_opening(ink, structure=np.ones((1, 21)))
    return {"red": red, "green": green, "vertical": vertical, "horizontal": horizontal}


def items_of(image):
    maps = feature_maps(image)
    labels, count = ndimage.label(maps["red"] | maps["green"])
    rows = []
    for k in range(1, count + 1):
        pixels = labels == k
        ys, xs = np.nonzero(pixels)
        row = {"x": xs.mean(), "y": ys.mean()}
        for name, m in maps.items():
            row[name] = m[pixels].mean()
        rows.append(row)
    return pd.DataFrame(rows)


image, centres = examples["conjunction"]
items = items_of(image)
print(len(items), "items found in the picture")
items.round(2).head()
```

<pre class="tfs-printed" markdown="0"><code>18 items found in the picture</code></pre>

<div class="tfs-table-wrap"><div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>x</th>
      <th>y</th>
      <th>red</th>
      <th>green</th>
      <th>vertical</th>
      <th>horizontal</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>366.5</td>
      <td>24.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>422.5</td>
      <td>27.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>143.0</td>
      <td>26.5</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>366.5</td>
      <td>84.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>306.5</td>
      <td>89.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div></div>

```python
maps = feature_maps(image)
fig, axes = plt.subplots(1, 6, figsize=(12, 2.4))
axes[0].imshow(image)
axes[0].set_title("the display", fontsize=9)
for ax, name in zip(axes[1:], ["red", "green", "vertical", "horizontal"]):
    ax.imshow(maps[name], cmap="Greys")
    ax.set_title(f"{name} map", fontsize=9)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
priority = ndimage.gaussian_filter(
    maps["red"].astype(float) + maps["vertical"].astype(float), 6
)
axes[5].imshow(priority, cmap="magma")
axes[5].set_title("priority, red + vertical", fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-04.png" alt="Карты признаков и карта приоритетов для одной картинки. Слева направо сама картинка, карты красного, зелёного, вертикального и горизонтального и карта приоритетов, то есть сумма красного и вертикального, где ярче всего светится цель" loading="lazy">

По отдельности карты в таком поиске не помощницы. На карте красного загораются цель и все красные горизонтальные полоски, на карте вертикального цель и все зелёные вертикальные.

Сложим две карты, которые важны наблюдателю: цель получит 2, каждый дистрактор 1, и на карте приоритетов цель засветится. В настоящем мозге карты шумят, и от шума зависит, сколько останется от этого преимущества. Кроме этой величины, последовательной ступени ничего знать и не нужно.

Последовательная ступень даёт каждой фигуре приоритет. Цели достаётся подсказка `guidance` плюс шум, каждому дистрактору один только шум, а измеряется подсказка в стандартных отклонениях шума.

Внимание обходит фигуры от высшего приоритета к низшему. Если приоритет цели выше порога `threshold`, поиск её находит, и число посещений равно её месту в этом ряду.

До фигур ниже порога дело не доходит, поэтому поиск, в котором цели нет, заканчивается на последней фигуре выше порога. Если ниже порога оказалась сама цель, поиск кончается там же, а цель считается пропущенной. Каждое посещение занимает одно и то же время, а к нему прибавляется базовое, одно для ответа «да» и другое для ответа «нет».

Прежде чем что-нибудь подгонять, проверим то, что можно посчитать в уме. Без подсказки и порога цель среди n фигур с равной вероятностью займёт любое место от 1 до n, и посещений понадобится в среднем (n + 1)/2, а если цели нет, то все n. Каждая лишняя фигура добавляет полпосещения, когда цель есть, и целое, когда её нет: те самые два к одному, что нашли Трейсман и Джелад. Для трёх фигур получается два посещения и три.

```python
def visit_counts(guidance, threshold, n, trials, rng):
    noise = rng.normal(size=(trials, n))
    target = noise.copy()
    target[:, 0] += guidance  # item 0 is the target
    above = target > threshold
    found = above[:, 0]
    rank = 1 + (target[:, 1:] > target[:, :1]).sum(axis=1)
    present = np.where(found, rank, np.maximum(above.sum(axis=1), 1))
    absent = np.maximum((noise > threshold).sum(axis=1), 1)
    return present, absent, found


rng = np.random.default_rng(SEED)
present, absent, found = visit_counts(0, -np.inf, 3, 100_000, rng)
print("no guidance, three items, every item checked when the target is absent")
print(f"  target present: {present.mean():.2f} items visited on average")
print(f"  target absent:  {absent.mean():.2f}")
```

<pre class="tfs-printed" markdown="0"><code>no guidance, three items, every item checked when the target is absent
  target present: 2.00 items visited on average
  target absent:  3.00</code></pre>

Симуляция с этим согласна, можно и подгонять. У каждого поиска пять чисел: подсказка, порог, время одного посещения и два базовых времени. Подобрать их нужно так, чтобы среднее время верных ответов при каждом числе фигур и доля пропусков совпали с тем, что показали люди.

Каждый вариант мы оцениваем на одних и тех же случайных числах, поэтому оценка меняется достаточно плавно. По ней спускается симплекс-метод Нелдера–Мида, оптимизатор, которому не нужны градиенты.

В поиске по одному признаку и по сочетанию полоски одни и те же, поэтому проверка полоски, на которую внимание уже попало, должна занимать одинаковое время. Сначала подгоним поиск по сочетанию, а потом передадим его время посещения поиску по одному признаку.

```python
observed = {}
for task in TASKS:
    rows = search[search["task"] == task]
    miss = 1 - rows[rows["present"]].groupby("set size")["correct"].mean()
    observed[task] = (correct_rt[task], miss)


def predict(params, task, trials=4000):
    guidance, threshold, per_item, base_yes, base_no = params
    rows = []
    for n in SIZES:
        rng = np.random.default_rng(n)
        present, absent, found = visit_counts(guidance, threshold, n, trials, rng)
        rows.append(
            {
                "set size": n,
                "present": base_yes + per_item * present[found].mean(),
                "absent": base_no + per_item * absent.mean(),
                "misses": 1 - found.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("set size")


def misfit(params, task):
    rts, miss = observed[task]
    pred = predict(params, task)
    error_yes = (pred["present"] - rts[True]) / 20  # 20 ms of reaction time
    error_no = (pred["absent"] - rts[False]) / 20
    error_miss = (pred["misses"] - miss) / 0.01  # weigh as much as 1% of misses
    return (error_yes**2 + error_no**2 + error_miss**2).sum()


def fit(task, bounds):
    best = None
    for guidance in [0.5, 1.5, 3.0]:
        for threshold in [-1.0, 0.0, 1.0]:
            per_item = min(max(50, bounds[2][0]), bounds[2][1])
            start = [guidance, threshold, per_item, 450, 500]
            options = {"maxiter": 3000, "xatol": 1e-3, "fatol": 1e-3}
            result = minimize(
                misfit,
                start,
                args=(task,),
                method="Nelder-Mead",
                bounds=bounds,
                options=options,
            )
            if best is None or result.fun < best.fun:
                best = result
    return best.x


# guidance, threshold, ms per visit, base times for yes and no; time can't run backwards
BOUNDS = [(0, 10), (-4, 4), (0, 300), (200, 1000), (200, 1000)]
fits = {"conjunction": fit("conjunction", BOUNDS), "spatial": fit("spatial", BOUNDS)}
# the same bars in both searches take the same time to check once attention is on them
same_visit = fits["conjunction"][2]
fits["feature"] = fit("feature", BOUNDS[:2] + [(same_visit, same_visit)] + BOUNDS[3:])
for task in TASKS:
    guidance, threshold, per_item, base_yes, base_no = fits[task]
    print(
        f"{task}: guidance {guidance:.2f}, threshold {threshold:.2f}, "
        f"{per_item:.1f} ms per item, base {base_yes:.0f} / {base_no:.0f} ms"
    )
```

<pre class="tfs-printed" markdown="0"><code>feature: guidance 4.45, threshold 2.48, 29.1 ms per item, base 402 / 445 ms
conjunction: guidance 0.59, threshold -1.26, 29.1 ms per item, base 463 / 480 ms
spatial: guidance 0.11, threshold -1.62, 99.1 ms per item, base 507 / 603 ms</code></pre>

```python
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, task in zip(axes, TASKS):
    pred = predict(fits[task], task)
    rts, miss = observed[task]
    ax.plot(SIZES, rts[True].values, "o", color=COLORS["dec"], label="people, present")
    ax.plot(SIZES, rts[False].values, "s", color=COLORS["dec"], label="people, absent")
    ax.plot(SIZES, pred["present"], "-", color=COLORS["att"], label="Guided Search")
    ax.plot(SIZES, pred["absent"], "--", color=COLORS["att"])
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
axes[0].set_ylabel("mean correct reaction time, ms")
axes[0].legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.show()
comparison = []
for task in TASKS:
    pred = predict(fits[task], task)
    rts, miss = observed[task]
    for n in SIZES:
        model_miss = pred.loc[n, "misses"]
        comparison.append([task, n, round(100 * miss[n], 1), round(100 * model_miss, 1)])
comparison = pd.DataFrame(comparison, columns=["task", "set size", "misses, %", "model, %"])
comparison = comparison.pivot(
    index="task", columns="set size", values=["misses, %", "model, %"]
)
table(comparison.loc[TASKS].reset_index())
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-05.png" alt="Управляемый поиск, подогнанный под людей, почти не промахивается. Круги и квадраты показывают среднее время верных ответов людей с целью на экране и без неё, фиолетовые линии показывают модель; во всех трёх поисках линии проходят через точки или рядом с ними" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">(&#x27;task&#x27;, &#x27;&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 3)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 6)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 12)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;misses, %&#x27;, 18)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 3)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 6)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 12)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model, %&#x27;, 18)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.80</td></tr></tbody></table></div>

Один и тот же механизм описал все три поиска, понадобились только три подсказки разной силы. Красная полоска среди зелёных возвышается над остальными на 4,5 единицы шума, почти всегда получает первое же посещение, и число фигур перестаёт что-либо значить.

Красной вертикальной полоске достаётся 0,59 единицы подсказки. Этого хватает, чтобы опередить случайный порядок, но мало, чтобы прийти первой, а каждое посещение занимает 29 мс.

Двойка среди пятёрок не получает почти ничего, 0,11, потому что признаки у двоек и пятёрок одни и те же и отличаются эти цифры только расположением чёрточек. На посещение уходит 99 мс: столько нужно, чтобы отличить двойку от пятёрки, когда вы уже на неё смотрите.

Для сравнения, Трейсман и Джелад вывели из своих наклонов около 60 мс на фигуру, а в Guided Search 6 внимание выбирает новую фигуру «примерно 20 раз в секунду»<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Wolfe, J. M. (2021). Guided Search 6.0: an updated model of visual search. Psychonomic Bulletin &amp; Review, 28(4), 1060–1092.">8</a>]</sup>.

На пропусках видно, что в таком виде управляемый поиск слишком прост. По его расчёту доля пропусков при любом числе фигур держится между 2 % и 4 %, а у людей она растёт вместе с числом фигур.

В Guided Search 6 со временем копится сигнал «пора бросать», и поиск прекращается, когда этот сигнал доходит до порога. Сам порог растёт с числом фигур и сдвигается после каждой ошибки. Наш порог неподвижен и ничего такого не умеет. А так выглядит один обход экрана с подогнанными подсказкой и шумом.

```python
guidance = fits["conjunction"][0]
rng = np.random.default_rng(3)
image, centres = search_display("conjunction", 24, True, rng)
items = items_of(image)
signal = items["red"] + items["vertical"]  # the target scores 2, every distractor 1
noisy = signal + rng.normal(scale=1 / guidance, size=len(items))
order = np.argsort(-noisy.values)
target = int(np.argmax(signal.values))
visited = []
for k in order:
    visited.append(k)
    if k == target:
        break
path = items.loc[visited, ["x", "y"]].values
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.imshow(image)
ax.plot(path[:, 0], path[:, 1], "-", color=COLORS["att"], lw=1.2, alpha=0.7)
for step, (x, y) in enumerate(path):
    ax.text(x + 9, y - 9, str(step + 1), fontsize=9, color=COLORS["att"], fontweight="bold")
ax.set_title(f"Attention reaches the target on visit {len(visited)}", fontsize=10)
ax.set_xticks([])
ax.set_yticks([])
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-06.png" alt="Внимание добирается до цели лишь с шестого раза. Фиолетовая линия соединяет посещённые фигуры по порядку, от 1 до 6, и последней в этом ряду стоит красная вертикальная полоска" loading="lazy">

## 4. Поиск наперегонки с часами
{: id="4-search-against-the-clock"}

Наблюдатели Вольфа могли смотреть сколько угодно и за трудный поиск расплачивались временем. Иллюзорные сочетания Трейсман, до которых мы дойдём в разделе 8, появляются, когда времени нет: картинка вспыхивает на долю секунды, и её тут же закрывает маска, посторонний узор.

Те же времена реакции покажут, как выглядит поиск в спешке, если принять одно допущение. Пусть каждый человек обязан ответить к назначенному сроку, а там, где он ответил бы позже, всё решает подброшенная монета.

Тогда попаданием считается либо «да», сказанное вовремя, либо удачная догадка, и точно так же складывается ложная тревога. Из того и другого получается чувствительность d′, расстояние между показами с целью и без неё в единицах шума. При d′, равной 0, человек гадает, а 3 соответствует примерно семи ошибкам на сотню у наблюдателя, который не склоняется ни к «да», ни к «нет».

Живой человек, зная о сроке, и искать стал бы иначе, и этого наша арифметика не учитывает. Зато она показывает, что делают с тем же самым поиском одни только часы.

```python
def rates_by(deadline, rows):
    present = rows[rows["present"]]
    absent = rows[~rows["present"]]
    late_p = present["rt"] > deadline
    late_a = absent["rt"] > deadline
    # an answer that would come after the deadline becomes a coin toss
    hit = (present["said yes"] & ~late_p).mean() + 0.5 * late_p.mean()
    false_alarm = (absent["said yes"] & ~late_a).mean() + 0.5 * late_a.mean()
    return hit, false_alarm


def d_prime(hit, false_alarm, floor=0.005):
    hit = min(max(hit, floor), 1 - floor)
    false_alarm = min(max(false_alarm, floor), 1 - floor)
    return norm.ppf(hit) - norm.ppf(false_alarm)


DEADLINES = [400, 500, 700, 1000, 1500]
against_clock = []
for task in TASKS:
    for n in SIZES:
        rows = search[(search["task"] == task) & (search["set size"] == n)]
        for deadline in DEADLINES:
            hit, false_alarm = rates_by(deadline, rows)
            against_clock.append([task, n, deadline, d_prime(hit, false_alarm)])
against_clock = pd.DataFrame(against_clock, columns=["task", "set size", "deadline", "d'"])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, task in zip(axes, TASKS):
    rows = against_clock[against_clock["task"] == task]
    for deadline, alpha in zip(DEADLINES, [0.25, 0.4, 0.6, 0.8, 1.0]):
        line = rows[rows["deadline"] == deadline]
        label = f"{deadline} ms"
        ax.plot(SIZES, line["d'"], "o-", color=COLORS["dec"], alpha=alpha, label=label)
    ax.set_title(TASK_NAMES[task], fontsize=9)
    ax.set_xlabel("items on the screen")
    ax.set_xticks(SIZES)
axes[0].set_ylabel("sensitivity d′")
axes[0].legend(fontsize=7, title="answer by", title_fontsize=7)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-07.png" alt="В спешке страдает поиск по сочетанию, а поиск по одному признаку почти не замечает лишних фигур. Слева направо растёт число фигур, снизу вверх чувствительность d′; пять линий соответствуют срокам от 400 до 1500 мс, чем темнее, тем дольше. В поиске по одному признаку линии ровные, в двух других поисках они падают" loading="lazy">

Когда времени в обрез, поиск берёт плату уже ошибками. У поиска по одному признаку линия остаётся ровной при любом сроке: за 500 мс люди справляются с восемнадцатью фигурами так же хорошо, как с тремя.

Поиск по сочетанию теряет точность с каждой добавленной фигурой, и чем короче срок, тем большую её долю: при 700 мс d′ опускается с 3,0 на трёх фигурах до 1,4 на восемнадцати.

Поиск по взаимному расположению просто разваливается. Зрение, которому не оставили времени на последовательное внимание, сохраняет поиск по одному признаку и теряет поиск по сочетанию, когда фигур на экране прибавляется.

С этой меркой мы и подойдём к VLM. Когда от неё, как у нас, ждут одного слова, «да» или «нет», она отвечает за один проход, и задержаться на трудной картинке подольше ей нечем. Если у неё есть только параллельная половина зрения, искать она должна как человек, которого торопят.

## 5. Как ищет модель зрения и языка
{: id="5-a-vision-language-model-searches"}

Настал черёд машины, а картинки останутся прежними. Открытое семейство моделей зрения и языка Qwen3-VL фирма Alibaba выпустила осенью 2025 года, в размерах от 2 до 235 млрд параметров<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Bai, S., Cai, Y., Chen, R., et al. (2025). Qwen3-VL technical report. arXiv:2511.21631.">9</a>]</sup>.

Модель на 4 млрд параметров, обученная выполнять инструкции, в 16-битных числах помещается на бесплатную T4 и отвечает на вопрос о картинке за долю секунды. Мы загрузим её с простым кодом внимания (в библиотеке он зовётся eager), чтобы в следующем разделе она могла отдать нам свои веса внимания.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

VLM = "Qwen/Qwen3-VL-4B-Instruct"  # Apache-2.0; in float16 it fits one T4
if device == "cuda":
    processor = AutoProcessor.from_pretrained(VLM)
    processor.tokenizer.padding_side = (
        "left"  # in a batch, every prompt ends at the last position
    )
    vlm = AutoModelForImageTextToText.from_pretrained(
        VLM, dtype=torch.float16, device_map="cuda", attn_implementation="eager"
    ).eval()
    text_config = vlm.config.text_config
    print(
        f"{VLM}: {sum(p.numel() for p in vlm.parameters()) / 1e9:.1f} billion parameters, "
        f"{text_config.num_hidden_layers} layers of {text_config.num_attention_heads} heads"
    )
else:
    print("the vision language model needs a GPU; the people's half runs without one")
```

<pre class="tfs-printed" markdown="0"><code>Qwen/Qwen3-VL-4B-Instruct: 4.4 billion parameters, 36 layers of 32 heads</code></pre>

```python
def conversation(image, question):
    content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


def prompts(images, questions):
    conversations = [conversation(im, q) for im, q in zip(images, questions)]
    options = {}
    if (
        "enable_thinking" in processor.chat_template
    ):  # Qwen3.5 thinks aloud unless told not to
        options["enable_thinking"] = False
    return processor.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True},
        **options,
    ).to(vlm.device)


SEARCH_QUESTIONS = {
    "feature": "Is there a red bar in this image? Answer yes or no.",
    "conjunction": "Is there a red vertical bar in this image? Answer yes or no.",
    "spatial": "Is there a digit 2 in this image? Answer yes or no.",
}
if device == "cuda":
    image, centres = examples["conjunction"]
    inputs = prompts([image], [SEARCH_QUESTIONS["conjunction"]])
    ids = inputs["input_ids"][0]
    image_tokens = (ids == vlm.config.image_token_id).sum().item()
    print(
        "patches of 16 x 16 pixels:",
        inputs["image_grid_thw"][0].tolist(),
        "(frames, rows, columns)",
    )
    print("image tokens after merging 2 x 2 patches:", image_tokens)
    print("tokens in the whole prompt:", len(ids))
    text = processor.tokenizer.decode(ids)
    print(text.replace("<|image_pad|>" * image_tokens, f"<|image_pad|> x {image_tokens}"))
```

<pre class="tfs-printed" markdown="0"><code>patches of 16 x 16 pixels: [1, 28, 28] (frames, rows, columns)
image tokens after merging 2 x 2 patches: 196
tokens in the whole prompt: 221
&lt;|im_start|&gt;user
&lt;|vision_start|&gt;&lt;|image_pad|&gt; x 196&lt;|vision_end|&gt;Is there a red vertical bar in this image? Answer yes or no.&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant</code></pre>

```python
def first_token(word):
    return processor.tokenizer(word, add_special_tokens=False).input_ids[0]


@torch.no_grad()
def next_token_logprobs(images, questions):
    inputs = prompts(images, questions)
    logits = vlm(**inputs).logits[:, -1].float()
    return torch.log_softmax(logits, dim=-1)


if device == "cuda":
    logprobs = next_token_logprobs([image], [SEARCH_QUESTIONS["conjunction"]])[0]
    top = torch.topk(logprobs, 5)
    for lp, k in zip(top.values, top.indices):
        print(f"{processor.tokenizer.decode([k])!r:10} {lp.exp().item():.3f}")
    YES = [first_token("Yes"), first_token("yes")]
    NO = [first_token("No"), first_token("no")]
```

<pre class="tfs-printed" markdown="0"><code>&#x27;yes&#x27;      0.630
&#x27;Yes&#x27;      0.370
&#x27; yes&#x27;     0.000
&#x27;YES&#x27;      0.000
&#x27; Yes&#x27;     0.000</code></pre>

```python
def yes_margins(images, question, batch=16):
    margins = []
    for i in range(0, len(images), batch):
        chunk = images[i : i + batch]
        logprobs = next_token_logprobs(chunk, [question] * len(chunk))
        yes = torch.logsumexp(logprobs[:, YES], dim=1)
        no = torch.logsumexp(logprobs[:, NO], dim=1)
        margins.extend((yes - no).tolist())
    return np.array(margins)


def auc(present, absent):
    # how often a target-present display gets a higher yes margin than a target-absent one
    above = (present[:, None] > absent[None, :]).mean()
    ties = (present[:, None] == absent[None, :]).mean()
    return above + 0.5 * ties


def d_prime_from_auc(area, floor=0.005):
    return math.sqrt(2) * norm.ppf(min(max(area, floor), 1 - floor))


if device == "cuda":
    rng = np.random.default_rng(SEED)
    check = [search_display("conjunction", 12, k % 2 == 0, rng)[0] for k in range(8)]
    one_by_one = np.array(
        [yes_margins([im], SEARCH_QUESTIONS["conjunction"])[0] for im in check]
    )
    batched = yes_margins(check, SEARCH_QUESTIONS["conjunction"])
    print("one at a time:", one_by_one.round(2))
    print("in one batch: ", batched.round(2))
```

<pre class="tfs-printed" markdown="0"><code>one at a time: [ 20.11  10.96 -10.37  15.77  -3.07  -7.97  19.56   0.73]
in one batch:  [ 20.14  11.24 -10.53  15.71  -3.16  -8.07  19.68   0.7 ]</code></pre>

```python
MODEL_SIZES = [3, 6, 12, 18, 24, 36, 48]
REPEATS = 4 if SMOKE else 40
if device == "cuda":
    rng = np.random.default_rng(SEED)
    start = time.time()
    rows = []
    for task in TASKS:
        for n in MODEL_SIZES:
            present = [search_display(task, n, True, rng)[0] for _ in range(REPEATS)]
            absent = [search_display(task, n, False, rng)[0] for _ in range(REPEATS)]
            yes_p = yes_margins(present, SEARCH_QUESTIONS[task])
            yes_a = yes_margins(absent, SEARCH_QUESTIONS[task])
            area = auc(yes_p, yes_a)
            hits, false_alarms = (yes_p > 0).mean(), (yes_a > 0).mean()
            rows.append([task, n, area, d_prime_from_auc(area), hits, false_alarms])
    model_search = pd.DataFrame(
        rows, columns=["task", "set size", "AUC", "d'", "hits", "false alarms"]
    )
    shown = len(TASKS) * len(MODEL_SIZES) * 2 * REPEATS
    print(f"{shown} displays in {time.time() - start:.0f} s")
    display(
        table(
            model_search.pivot(index="task", columns="set size", values="AUC")
            .loc[TASKS]
            .round(2)
            .reset_index()
        )
    )
```

<pre class="tfs-printed" markdown="0"><code>1680 displays in 339 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">task</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">6</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">18</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">24</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">36</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">48</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feature</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conjunction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">spatial</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td></tr></tbody></table></div>

```python
def people_d_prime(task, deadline):
    curve = []
    for n in SIZES:
        rows = search[(search["task"] == task) & (search["set size"] == n)]
        curve.append(d_prime(*rates_by(deadline, rows)))
    return np.array(curve)


FINE = range(300, 2001, 25)
if device == "cuda":
    matches = {}
    for task in TASKS:
        model_curve = model_search[model_search["task"] == task].set_index("set size")["d'"]
        model_curve = model_curve.loc[SIZES].values
        errors = [((people_d_prime(task, d) - model_curve) ** 2).mean() for d in FINE]
        matches[task] = list(FINE)[int(np.argmin(errors))]
        if model_search[model_search["task"] == task]["AUC"].min() > 0.99:
            print(f"{task}: the model is at ceiling at every set size")
        else:
            closest = matches[task]
            print(
                f"{task}: the model's d′ at 3 to 18 items is closest to people "
                f"answering by {closest} ms"
            )
```

<pre class="tfs-printed" markdown="0"><code>feature: the model is at ceiling at every set size
conjunction: the model&#x27;s d′ at 3 to 18 items is closest to people answering by 575 ms
spatial: the model&#x27;s d′ at 3 to 18 items is closest to people answering by 1150 ms</code></pre>

```python
if device == "cuda":
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        rows = model_search[model_search["task"] == task]
        ax.plot(
            rows["set size"], rows["d'"], "o-", color=COLORS["enc"], label=VLM.split("/")[1]
        )
        deadline = matches[task]
        if model_search[model_search["task"] == task]["AUC"].min() <= 0.99:
            label = f"people, answer by {deadline} ms"
            curve = people_d_prime(task, deadline)
            ax.plot(SIZES, curve, "s--", color=COLORS["dec"], label=label)
        ax.plot(
            SIZES,
            people_d_prime(task, 4000),
            "s:",
            color=COLORS["dec"],
            alpha=0.5,
            label="people, no deadline",
        )
        ax.set_title(TASK_NAMES[task], fontsize=9)
        ax.set_xlabel("items on the screen")
        ax.set_xticks(MODEL_SIZES)
    axes[0].set_ylabel("sensitivity d′")
    for ax in axes:
        ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-08.png" alt="По сочетанию признаков Qwen3-VL-4B ищет так же, как люди, которым дали на ответ 575 мс. Слева направо растёт число фигур, снизу вверх чувствительность d′. Бирюзовая линия модели при поиске по одному признаку лежит ровно, а в двух других поисках падает рядом с красным пунктиром людей со сроком 575 и 1150 мс и уходит намного ниже точек тех, кого никто не торопил" loading="lazy">

Красную полоску среди зелёных модель находит без единой ошибки при любом числе фигур, от 3 до 48. AUC, то есть вероятность, что картинка с целью получит более уверенное «да», чем картинка без цели, равна при этом 1,00.

(Мы ограничили d′ значением 3,64, которое соответствует AUC 0,995, чтобы безупречный результат не превратился в бесконечность.)

Поиск по сочетанию начинается почти так же хорошо, с 0,98 на трёх фигурах, к двенадцати падает до 0,65 и дальше держится между 0,60 и 0,72, ближе к подброшенной монете, чем к человеку. Двойка среди пятёрок идёт тем же путём, от 1,00 на трёх цифрах до 0,59 на восемнадцати.

Поставим рядом людей, которых торопят часы, и кривые сойдутся. От 3 до 18 фигур поиск модели по сочетанию больше всего похож на поиск людей, оборванный через 575 мс после появления картинки, а её поиск двойки на поиск людей, оборванный через 1150 мс. При поиске по одному признаку верные ответы людей у Вольфа занимали в среднем от 420 до 480 мс. Выходит, 575 мс хватает на параллельную ступень зрения и почти ни на что после неё.

Модель ищет так, как искал бы человек, который картинку увидел, а осмотреть её не успел.

## 6. Куда смотрит модель
{: id="6-where-the-model-looks"}

Внимание трансформера оставляет след, который можно прочитать. На последней позиции промпта, где модель вот-вот скажет «да» или «нет», каждая голова каждого слоя распределяет своё внимание по 196 токенам изображения.

Если бы это внимание работало как прожектор Трейсман, оно остановилось бы на цели. Карта приоритетов управляемого поиска повела бы себя иначе: цель, заданную одним признаком, она выделила бы сильно, а ту, что задана двумя, слабо.

Каждый токен изображения накрывает 32 × 32 пикселя картинки, и каждая полоска сидит в одном из них. Поэтому слой за слоем можно сравнить, сколько внимания достаётся токену цели и сколько токену среднего дистрактора. Возьмём по 30 картинок с 24 фигурами для каждого поиска. Простой код внимания возвращает веса всех 36 слоёв сразу.

```python
TOKEN = 32  # pixels per image token: 16-pixel patches merged two by two


def token_of(x, y, columns):
    return int(y // TOKEN) * columns + int(x // TOKEN)


@torch.no_grad()
def attention_to_image(image, question):
    inputs = prompts([image], [question])
    outputs = vlm(**inputs, output_attentions=True)
    where = (inputs["input_ids"][0] == vlm.config.image_token_id).nonzero()[:, 0]
    columns = inputs["image_grid_thw"][0, 2].item() // 2
    # for every layer: how the last position spreads its attention over the image tokens
    per_layer = torch.stack(
        [a[0, :, -1, where].float().mean(0) for a in outputs.attentions]
    )
    return per_layer.cpu().numpy(), columns


if device == "cuda":
    rng = np.random.default_rng(SEED + 1)
    looks = []
    trials = 3 if SMOKE else 30
    for task in ["feature", "conjunction"]:
        for _ in range(trials):
            image, centres = search_display(task, 24, True, rng)
            per_layer, columns = attention_to_image(image, SEARCH_QUESTIONS[task])
            target = token_of(*centres[0], columns)
            others = [token_of(x, y, columns) for x, y in centres[1:]]
            # attention on the target's token and on the average distractor's token
            looks.append(
                {
                    "task": task,
                    "target": per_layer[:, target],
                    "target xy": centres[0],
                    "other": per_layer[:, others].mean(axis=1),
                    "map": per_layer,
                    "image": image,
                }
            )
    layers = len(looks[0]["target"])
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for task, colour in [("feature", COLORS["data"]), ("conjunction", COLORS["att"])]:
        target = np.mean([look["target"] for look in looks if look["task"] == task], axis=0)
        other = np.mean([look["other"] for look in looks if look["task"] == task], axis=0)
        ax.plot(
            range(1, layers + 1),
            np.log2(target / other),
            "o-",
            color=colour,
            ms=3,
            label=task,
        )
    ax.axhline(0, color=COLORS["line"], lw=0.8)
    ax.set_xlabel("layer of the language model")
    ax.set_ylabel("log2 of target / distractor attention")
    ax.set_title(
        "How much more the answer looks at the target than at a distractor", fontsize=10
    )
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-09.png" alt="Цель с одним признаком забирает внимание модели, цель с сочетанием почти теряется в толпе. Слева направо идут слои языковой модели, снизу вверх растёт двоичный логарифм того, во сколько раз больше внимания получает цель, чем дистрактор. Охристая линия поиска по одному признаку взлетает на слое 24, фиолетовая линия поиска по сочетанию держится около нуля и поднимается чуть выше единицы только на слоях 24 и 25" loading="lazy">

```python
if device == "cuda":
    target = np.mean(
        [look["target"] for look in looks if look["task"] == "feature"], axis=0
    )
    other = np.mean([look["other"] for look in looks if look["task"] == "feature"], axis=0)
    best_layer = int(np.argmax(target / other))  # where the feature target stands out most
    feature_ratio = target[best_layer] / other[best_layer]
    print(
        f"layer {best_layer + 1}: the feature target gets {feature_ratio:.0f} times the "
        "attention of an average distractor"
    )
    conj_target = np.mean(
        [lk["target"] for lk in looks if lk["task"] == "conjunction"], axis=0
    )
    conj_other = np.mean(
        [lk["other"] for lk in looks if lk["task"] == "conjunction"], axis=0
    )
    ratio = conj_target[best_layer] / conj_other[best_layer]
    print(f"           the conjunction target gets {ratio:.1f} times")
```

<pre class="tfs-printed" markdown="0"><code>layer 24: the feature target gets 44 times the attention of an average distractor
           the conjunction target gets 2.5 times</code></pre>

```python
def around_target(look, layer, reach=3):
    # the attention on the tokens around the target, the target in the middle
    grid = look["map"][layer].reshape(-1, columns)
    x, y = look["target xy"]
    row, col = int(y // TOKEN), int(x // TOKEN)
    patch = np.full((2 * reach + 1, 2 * reach + 1), np.nan)
    for dr in range(-reach, reach + 1):
        for dc in range(-reach, reach + 1):
            if 0 <= row + dr < grid.shape[0] and 0 <= col + dc < grid.shape[1]:
                patch[dr + reach, dc + reach] = grid[row + dr, col + dc]
    return patch / np.nanmean(grid)  # 1 is the average image token


if device == "cuda":
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
    for k, task in enumerate(["feature", "conjunction"]):
        group = [look for look in looks if look["task"] == task]
        # a typical display: the one whose target gets the median share at this layer
        shares = [look["target"][best_layer] / look["other"][best_layer] for look in group]
        look = group[int(np.argsort(shares)[len(shares) // 2])]
        grid = look["map"][best_layer].reshape(-1, columns)
        heat = np.kron(grid / grid.max(), np.ones((TOKEN, TOKEN)))  # one square per token
        glow = np.zeros(heat.shape + (4,))
        glow[..., :3] = matplotlib.colors.to_rgb(COLORS["att"])
        glow[..., 3] = 0.85 * heat  # the more attention, the less transparent
        axes[k].imshow(look["image"])
        axes[k].imshow(glow)
        x, y = look["target xy"]
        axes[k].add_patch(plt.Circle((x, y), 24, fill=False, color=COLORS["dec"], lw=1.5))
        axes[k].set_title(f"a typical {task} display", fontsize=9)
        average = np.nanmean([around_target(look, best_layer) for look in group], axis=0)
        shown = axes[k + 2].imshow(average, cmap="magma", vmin=0, vmax=8)
        middle = average.shape[0] // 2
        box = plt.Rectangle(
            (middle - 0.5, middle - 0.5), 1, 1, fill=False, color=COLORS["dec"], lw=1.5
        )
        axes[k + 2].add_patch(box)
        axes[k + 2].set_title(f"{task}, around the target", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(shown, ax=list(axes[2:]), shrink=0.9, label="× an average token")
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-10.png" alt="Куда смотрит модель, когда отвечает «да» или «нет». Слева две картинки, для поиска по одному признаку и для поиска по сочетанию; цель обведена, а чем гуще фиолетовый цвет токена, тем больше внимания он получил. Справа внимание вокруг цели, усреднённое по всем картинкам: у цели с одним признаком в середине яркое пятно, у цели с сочетанием его нет" loading="lazy">

В первых слоях ответ почти не отличает цель от дистракторов ни в одном из поисков. В поиске по одному признаку предпочтение нарастает примерно со слоя 16 и достигает вершины на слое 24 из 36, где красной полоске достаётся в 44 раза больше внимания, чем средней зелёной.

В поиске по сочетанию цель на том же слое получает в 2,5 раза больше внимания, чем средний дистрактор, а почти на всех остальных ещё меньше. Нагляднее всего это видно на токенах вокруг цели, если усреднить их по всем 30 картинкам: у цели с одним признаком середина горит, у цели с сочетанием не видно ничего особенного.

На отдельных картинках всё выглядит неряшливее. Немалая часть внимания уходит на несколько токенов пустого фона, которые служат трансформерам черновиком. У зрительных трансформеров такие токены описали Тимоте Дарсе с коллегами<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Darcet, T., Oquab, M., Mairal, J., &amp; Bojanowski, P. (2024). Vision transformers need registers. ICLR 2024.">10</a>]</sup>. Но для поиска важно только то, как остаток делится между полосками.

Всё это напоминает параллельную ступень управляемого поиска, и порядок тот же самый. Единственный признак, который выделяет цель, даёт ей большой отрыв. Сочетание, каждая половина которого есть и у дистракторов, даёт маленький, совсем как 4,5 и 0,59 единицы шума, подогнанные под людей.

А дальше пути расходятся. Люди, получив слабую карту приоритетов, обходят фигуры и проверяют их по одной. Модель, от которой ждут единственного «да» или «нет», ничего не обходит, и маленький отрыв превращается в слабый ответ.

## 7. Сколько здесь точек
{: id="7-how-many-dots"}

В 1871 году экономист Уильям Стэнли Джевонс рассказал, как 1027 раз бросал в коробку горсть чёрных бобов, мельком взглядывал на них и называл число. С тремя и четырьмя бобами он не ошибся ни разу, с пятью ошибался в 5 % случаев, а дальше ошибок становилось всё больше<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Jevons, W. S. (1871). The power of numerical discrimination. Nature, 3(67), 281–282.">11</a>]</sup>.

Почти восемьдесят лет спустя Э. Л. Кауфман с коллегами дали этому лёгкому счёту имя *субитизация* (subitizing), от латинского *subitus*, «внезапный»<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Kaufman, E. L., Lord, M. W., Reese, T. W., &amp; Volkmann, J. (1949). The discrimination of visual number. American Journal of Psychology, 62(4), 498–525.">12</a>]</sup>. Примерно до четырёх предметов люди схватывают с одного взгляда. Большие количества они прикидывают, и чем их больше, тем сильнее ошибаются.

Счёт славится и как слабое место VLM: у Кэмпбелла с коллегами точность моделей рушилась, когда предметов становилось больше пяти. А сколько успевают сосчитать люди, измерили с часами в руках Сэмюэл Шейетт и Стивен Пиантадоси.

На экране вспыхивало от 1 до 15 точек, на 40, 80, 160, 320 или 640 мс, и их тут же закрывал шум. Люди печатали, сколько точек увидели<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Источник 13: Cheyette, S. J., &amp; Piantadosi, S. T. (2020). A unified account of numerosity perception. Nature Human Behaviour, 4(12), 1265–1272. Data: OSF.">13</a>]</sup>.

Эти данные лежат на OSF без лицензии, поэтому ноутбук скачивает их и показывает только сводки. В файле по строке на каждую точку, а мы оставим по строке на показ.

```python
columns = ["uniqueid", "cond", "trial_id", "exp_dur", "n_shown", "n_guess"]
path = fetch("https://osf.io/download/2r96z/", "numerosity.csv")
dots = pd.read_csv(path, usecols=columns)
trials = dots.drop_duplicates(["uniqueid", "trial_id"])  # the file has one row per dot
timed = trials[trials["cond"] == "DURATION"]
exposures = sorted(int(t) for t in timed["exp_dur"].unique())
people = timed["uniqueid"].nunique()
print(f"{people} people, {len(timed):,} trials, exposures {exposures} ms")
exact = timed["n_guess"] == timed["n_shown"]
people_count = exact.groupby([timed["exp_dur"], timed["n_shown"]]).mean().unstack("exp_dur")
EXPOSURES = list(people_count.columns)
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for exposure, alpha in zip(EXPOSURES, [0.25, 0.4, 0.6, 0.8, 1.0]):
    ax.plot(
        people_count.index,
        people_count[exposure] * 100,
        "o-",
        color=COLORS["dec"],
        alpha=alpha,
        label=f"{exposure} ms",
    )
ax.set_xlabel("dots shown")
ax.set_ylabel("exact answers, %")
ax.set_xticks(range(1, 16))
ax.legend(fontsize=8, title="dots visible for", title_fontsize=8)
ax.set_title("People count small sets at a glance and estimate the rest", fontsize=10)
plt.show()
table((people_count * 100).round(0).astype(int).reset_index())
```

<pre class="tfs-printed" markdown="0"><code>379 people, 52,995 trials, exposures [40, 80, 160, 320, 640] ms</code></pre>

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-11.png" alt="До четырёх точек люди почти не ошибаются, если дать им посмотреть подольше. Слева направо растёт число показанных точек, от 1 до 15, снизу вверх доля точных ответов; пять линий соответствуют показам от 40 до 640 мс, чем темнее, тем дольше. После четырёх точек точность быстро падает" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">n_shown</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">40</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">80</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">160</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">320</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">640</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr></tbody></table></div>

За 640 мс люди считают от одной до четырёх точек почти без ошибок, верно в 94–97 % случаев. Пять точек верно называют в 84 % случаев, шесть в 68 %, а начиная с одиннадцати точный ответ становится удачной прикидкой и выпадает в 11–19 % случаев.

Сократите показ, и лёгкий счёт съёжится сверху. За 320 мс четыре точки верно называют ещё в 87 % случаев, за 160 мс три точки в 90 %, за 80 мс две точки в 86 %. За 40 мс люди не всегда управляются даже с одной: верно лишь в 68 % случаев.

Шейетт и Пиантадоси делают отсюда вывод, что диапазон субитизации «гибко откликается на то, сколько информации доступно зрению».

Модель получает то же задание: точки на сером фоне, от 1 до 15, и вопрос «Сколько точек на этой картинке?».

Кэмпбелл с коллегами заметили, что их моделям легче считать, когда у каждого предмета свой цвет. Поэтому мы рисуем точки дважды, все тёмные и в восьми цветах, по 20 картинок каждого вида на каждое число, и читаем короткие ответы модели.

```python
# the eight colours of the letter study in section 8: tab10 without grey and olive
PALETTE = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "cyan": "#17becf",
}


def dot_display(n, rng, coloured=False):
    image = Image.new("RGB", (448, 448), (128, 128, 128))
    draw = ImageDraw.Draw(image)
    step = 448 / 8
    for k in rng.choice(64, n, replace=False):
        row, col = divmod(int(k), 8)
        x = (col + 0.5) * step + rng.uniform(-12, 12)
        y = (row + 0.5) * step + rng.uniform(-12, 12)
        r = rng.uniform(7, 13)
        colour = list(PALETTE.values())[rng.integers(8)] if coloured else (26, 26, 26)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    return image


@torch.no_grad()
def short_answers(images, question, batch=16, tokens=4):
    answers = []
    for i in range(0, len(images), batch):
        chunk = images[i : i + batch]
        inputs = prompts(chunk, [question] * len(chunk))
        out = vlm.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1] :]
        answers.extend(processor.tokenizer.batch_decode(new, skip_special_tokens=True))
    return answers


def as_number(answer):
    digits = "".join(ch for ch in answer if ch.isdigit())
    return int(digits) if digits else -1


COUNT_QUESTION = "How many dots are in this image? Answer with a number."
if device == "cuda":
    rng = np.random.default_rng(SEED + 2)
    rows = []
    repeats = 2 if SMOKE else 20
    for coloured in [False, True]:
        for n in range(1, 16):
            images = [dot_display(n, rng, coloured) for _ in range(repeats)]
            for answer in short_answers(images, COUNT_QUESTION):
                rows.append([coloured, n, as_number(answer)])
    model_count = pd.DataFrame(rows, columns=["coloured", "dots", "answer"])
    model_exact = (
        (model_count["answer"] == model_count["dots"])
        .groupby([model_count["coloured"], model_count["dots"]])
        .mean()
        .unstack("coloured")
    )
    errors = []
    for exposure in EXPOSURES:
        errors.append(((people_count[exposure] - model_exact[False]) ** 2).mean())
    closest = EXPOSURES[int(np.argmin(errors))]
    print(
        f"the model's exact answers are closest to people who saw the dots for {closest} ms"
    )
```

<pre class="tfs-printed" markdown="0"><code>the model&#x27;s exact answers are closest to people who saw the dots for 640 ms</code></pre>

```python
if device == "cuda":
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, coloured in zip(axes, [False, True]):
        for exposure, alpha in zip(EXPOSURES, [0.2, 0.3, 0.45, 0.6, 0.8]):
            ax.plot(
                people_count.index,
                people_count[exposure] * 100,
                "-",
                color=COLORS["dec"],
                alpha=alpha,
                lw=1.2,
            )
        ax.plot(
            model_exact.index,
            model_exact[coloured] * 100,
            "o-",
            color=COLORS["enc"],
            label=VLM.split("/")[1],
        )
        ax.plot([], [], "-", color=COLORS["dec"], label="people, 40 to 640 ms")
        ax.set_xlabel("dots shown")
        ax.set_xticks(range(1, 16))
        ax.set_title("dark dots" if not coloured else "dots in eight colours", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("exact answers, %")
    plt.tight_layout()
    plt.show()
    for coloured, label in [(False, "dark"), (True, "coloured")]:
        group = model_count[model_count["coloured"] == coloured]
        for low, high in [(1, 6), (7, 15)]:
            rows = group[(group["dots"] >= low) & (group["dots"] <= high)]
            exact = (rows["answer"] == rows["dots"]).mean()
            print(f"{low} to {high} {label} dots: {exact:.0%} exact")
    dark = model_count[~model_count["coloured"]]
    for n in [9, 11, 12, 13, 14]:
        common = dark[dark["dots"] == n]["answer"].value_counts().head(3).to_dict()
        print(f"{n} dark dots, the model's most common answers: {common}")
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-12.png" alt="До шести точек модель считает лучше людей, а дальше прикидывает, и у неё есть любимые числа. Слева тёмные точки, справа точки восьми цветов; слева направо растёт число показанных точек, снизу вверх доля точных ответов. Бирюзовая линия модели до шести точек держится у самого верха, на одиннадцати падает до нуля, а на десяти и пятнадцати подскакивает; тонкие красные линии показывают людей при показах от 40 до 640 мс" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>1 to 6 dark dots: 99% exact
7 to 15 dark dots: 44% exact
1 to 6 coloured dots: 98% exact
7 to 15 coloured dots: 59% exact
9 dark dots, the model&#x27;s most common answers: {8: 10, 9: 7, 10: 3}
11 dark dots, the model&#x27;s most common answers: {10: 17, 12: 2, 13: 1}
12 dark dots, the model&#x27;s most common answers: {13: 11, 12: 4, 14: 3}
13 dark dots, the model&#x27;s most common answers: {14: 13, 13: 4, 15: 2}
14 dark dots, the model&#x27;s most common answers: {15: 12, 14: 6, 16: 1}</code></pre>

До шести точек модель почти безупречна: 99 % точных ответов для тёмных точек и 98 % для цветных, лучше, чем у людей при любой длине показа. После шести она прикидывает, причём с пристрастием к определённым числам.

Одиннадцать точек она в 17 случаях из 20 называет десятью, к двенадцати, тринадцати и четырнадцати обычно прибавляет одну лишнюю, а десять и пятнадцать называет верно куда чаще, чем соседние числа.

Цвет помогает, как и у Кэмпбелла с коллегами: на картинках с 7–15 точками точных ответов 44 %, если точки тёмные, и 59 %, если цветные.

По доле точных ответов модель больше всего похожа на людей, которые видели точки 640 мс, а дольше их в этом исследовании не показывали. Но ошибается она по-своему. Её прикидки притягивает к круглым числам, а у людей они просто расплываются с ростом количества.

## 8. Буквы в чужих цветах
{: id="8-illusory-conjunctions"}

Энн Трейсман и Хилари Шмидт показывали людям на миг ряд цветных букв между двумя чёрными цифрами и первым делом просили назвать цифры ([Treisman & Schmidt, 1982](https://doi.org/10.1016/0010-0285(82)90006-8)).

Цифры удерживали внимание, вспышка была короткой, и потом, перечисляя буквы, люди часто отдавали букве цвет соседки. Такие ошибки Трейсман и Шмидт назвали иллюзорными сочетаниями: признаки увидены, но соединены неверно.

Через сорок лет Лукас Гуншера с коллегами провели тот же опыт по интернету с 200 мужчинами. Изучали они, между прочим, психопатию (психопатические черты оказались ни при чём), а данные выложили на OSF под лицензией CC BY 4.0<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Gunschera, L. J., Verschuere, B., Murphy, R. A., Temple-McCune, A., Dutton, K., &amp; Fox, E. (2023). No impaired integration in psychopathy: evidence from an illusory conjunction paradigm. Personality Disorders: Theory, Research, and Treatment, 14(5), 479–489. Data: OSF, CC BY 4.0.">14</a>]</sup>.

Сначала на 250 мс появлялся крестик, на котором надо задержать взгляд, потом на 150 мс строка вроде 7 H X T 4. В ней три буквы трёх из восьми цветов: одна искомая, X или N, остальные из набора H, S, T и O. Люди печатали обе цифры, а потом щёлкали по цвету искомой буквы.

```python
path = fetch("https://osf.io/download/vs8qw/", "conjunctions.csv")
raw = pd.read_csv(path, low_memory=False)
flashes = raw[raw["blockcode"].astype(str).str.startswith("ICT")]
flashes = flashes[flashes["trialcode"] == "colorResponse"]
# the response buttons follow the order of PALETTE
button = flashes["colorResponse"].str.replace("shape", "").astype(int)
answer = button.map(lambda k: list(PALETTE.values())[k - 1])
others = (answer == flashes["d1_color"]) | (answer == flashes["d2_color"])
people_letters = pd.DataFrame(
    {
        "person": flashes["subject"],
        "right colour": answer == flashes["t_color"],
        "another letter's colour": others,
        "a colour not on the screen": (answer != flashes["t_color"]) & ~others,
    }
)
print(
    f"{people_letters['person'].nunique()} people, {len(people_letters):,} flashes of "
    f"{flashes['targetDuration'].iloc[0]} ms"
)
digits_right = (flashes["digitResponse"] == flashes["correctdigit"]).mean()
print(f"both digits right on {digits_right:.0%} of trials")
table(
    people_letters.drop(columns="person")
    .mean()
    .mul(100)
    .round(1)
    .rename("% of answers")
    .reset_index()
    .rename(columns={"index": "answer"})
)
```

<pre class="tfs-printed" markdown="0"><code>200 people, 20,000 flashes of 150 ms
both digits right on 90% of trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">% of answers</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">right colour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">another letter&#x27;s colour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a colour not on the screen</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.80</td></tr></tbody></table></div>

```python
def mixture_from_rates(right, others, absent, colours, distractors):
    # right, others, absent: shares of answers; the model: knows (a), swaps (b), guesses (g)
    per_colour_guess = absent / (colours - 1 - distractors)
    guess = per_colour_guess * colours
    swap = others - distractors * per_colour_guess
    know = right - per_colour_guess
    return know, swap, guess


people_shares = people_letters.drop(columns="person").mean()
people_other = people_shares["another letter's colour"]
errors = people_other + people_shares["a colour not on the screen"]
print(
    f"of the wrong answers, {people_other / errors:.0%} are another letter's colour; "
    f"a blind guess would give {2 / 7:.0%}"
)
know, swap, guess = mixture_from_rates(*people_shares.values, colours=8, distractors=2)
print(
    f"people after 150 ms: know the colour {know:.1%}, take another letter's {swap:.1%}, "
    f"guess {guess:.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>of the wrong answers, 54% are another letter&#x27;s colour; a blind guess would give 29%
people after 150 ms: know the colour 46.3%, take another letter&#x27;s 17.3%, guess 36.5%</code></pre>

Ошибаются люди в половине случаев. Слепая догадка попадала бы в цвет одной из двух других букв 2 раза из 7, то есть в 29 % ошибок, а здесь цвет другой буквы назван в 54 % ошибок.

Сколько здесь ответов каждого рода, подскажет дискретная версия модели смеси, которую Пол Бейс с коллегами подгоняли под память на цвета (раздел 9). Подгонять её не придётся, она решается прямо по формулам. С вероятностью $$\alpha$$ человек знает цвет, с вероятностью $$\beta$$ берёт цвет другой буквы, с вероятностью $$\gamma$$ гадает среди всех восьми.

Тогда верный цвет выпадает с вероятностью $$\alpha+\gamma/8$$, цвет каждой из двух других букв с вероятностью $$\beta/2+\gamma/8$$, а каждый отсутствующий цвет с вероятностью $$\gamma/8$$. Из этих трёх уравнений находятся все три доли.

После 150 мс люди знают цвет в 46 % случаев, в 17 % отдают искомой букве цвет другой, а в остальных гадают.

Теперь тот же опыт пройдёт машина. Мы рисуем строки, какие видели участники Гуншеры, на таком же светло-сером фоне и в тех же восьми цветах, задаём вопрос «Какого цвета буква X?» и перечисляем названия всех восьми.

Первый токен ответа даёт вероятность каждого названия. Поэтому на каждой строке видно, насколько модель склоняется к каждому из восьми цветов, и усредняем мы эти вероятности.

Меняться будут две вещи, которые у Гуншеры были постоянными. Букв станет 3, 5 или 7, а расстояние между соседними будет от 48 пикселей до 12, причём, чтобы уместиться, буквы уменьшаются. Ширина токена изображения 32 пикселя, поэтому, если буквы стоят теснее, в один токен попадают две или три.

```python
from matplotlib import font_manager
from PIL import ImageFont

FONT = font_manager.findfont("DejaVu Sans:bold")
TARGETS, OTHER_LETTERS = ["X", "N"], list("HSTOKL")


def letter_string(n, spacing, rng):
    target = TARGETS[rng.integers(2)]
    letters = [target] + list(rng.choice(OTHER_LETTERS, n - 1, replace=False))
    order = rng.permutation(n)
    letters = [letters[i] for i in order]
    colours = list(rng.choice(list(PALETTE), n, replace=False))
    digits = [str(d) for d in rng.integers(1, 10, 2)]
    image = Image.new("RGB", (448, 224), "#fafaf9")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, int(round(spacing * 1.15)))
    marks = [(digits[0], "#000000")]
    marks += [(letter, PALETTE[c]) for letter, c in zip(letters, colours)]
    marks += [(digits[1], "#000000")]
    x = 224 - spacing * (len(marks) - 1) / 2
    for mark, colour in marks:
        draw.text((x, 112), mark, fill=colour, font=font, anchor="mm")
        x += spacing
    where = letters.index(target)
    rest = [c for i, c in enumerate(colours) if i != where]
    return image, target, colours[where], rest


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 3, figsize=(10, 1.9))
for ax, (n, spacing) in zip(axes, [(3, 48), (5, 24), (7, 16)]):
    image, target, colour, rest = letter_string(n, spacing, rng)
    ax.imshow(image)
    ax.set_title(f"{n} letters, {spacing} px apart; {target} is {colour}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-13.png" alt="Три строки, похожие на те, что видели люди. В первой 3 буквы через 48 пикселей, во второй 5 букв через 24, в третьей 7 букв через 16; по краям стоят чёрные цифры, и чем теснее буквы, тем они мельче" loading="lazy">

```python
NAMES = list(PALETTE)
ANSWER_COLOURS = "Answer with one word: " + ", ".join(NAMES[:-1]) + " or " + NAMES[-1] + "."
if device == "cuda":
    COLOUR_TOKENS = [first_token(name) for name in NAMES]
    print("first tokens:", [processor.tokenizer.decode([t]) for t in COLOUR_TOKENS])
    assert len(set(COLOUR_TOKENS)) == len(NAMES)  # each colour starts with its own token


def colour_probabilities(images, questions, batch=16):
    out = []
    for i in range(0, len(images), batch):
        logprobs = next_token_logprobs(images[i : i + batch], questions[i : i + batch])
        out.append(torch.softmax(logprobs[:, COLOUR_TOKENS], dim=1).cpu().numpy())
    return np.concatenate(out)


def answer_shares(probabilities, right, rest):
    # the model's probability for the right colour, the other items' colours and the rest
    shares = []
    for p, colour, others in zip(probabilities, right, rest):
        k = NAMES.index(colour)
        on_screen = [NAMES.index(c) for c in others]
        shares.append([p[k], p[on_screen].sum(), 1 - p[k] - p[on_screen].sum()])
    return np.array(shares).mean(axis=0)


SPACINGS = [12, 16, 24, 32, 48]
if device == "cuda":
    rng = np.random.default_rng(SEED + 3)
    rows = []
    repeats = 4 if SMOKE else 40
    for n in [3, 5, 7]:
        for spacing in SPACINGS:
            if (n + 2) * spacing > 440:
                continue  # the string wouldn't fit the picture
            strings = [letter_string(n, spacing, rng) for _ in range(repeats)]
            questions = [
                f"What colour is the letter {s[1]}? {ANSWER_COLOURS}" for s in strings
            ]
            p = colour_probabilities([s[0] for s in strings], questions)
            right, others, absent = answer_shares(
                p, [s[2] for s in strings], [s[3] for s in strings]
            )
            rows.append([n, spacing, right, others, absent])
    columns = [
        "letters",
        "spacing",
        "right colour",
        "another letter's",
        "not on the screen",
    ]
    model_letters = pd.DataFrame(rows, columns=columns)
    display(table(model_letters.round(3)))
```

<pre class="tfs-printed" markdown="0"><code>first tokens: [&#x27;blue&#x27;, &#x27;orange&#x27;, &#x27;green&#x27;, &#x27;red&#x27;, &#x27;purple&#x27;, &#x27;brown&#x27;, &#x27;pink&#x27;, &#x27;cyan&#x27;]</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">letters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spacing</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">right colour</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">another letter&#x27;s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">not on the screen</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for n, alpha in zip([3, 5, 7], [0.45, 0.7, 1.0]):
        rows = model_letters[model_letters["letters"] == n]
        ax.plot(
            rows["spacing"],
            rows["another letter's"] * 100,
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{VLM.split('/')[1]}, {n} letters",
        )
    ax.axhline(
        people_other * 100,
        color=COLORS["dec"],
        ls="--",
        lw=1.2,
        label="people, 3 letters flashed for 150 ms",
    )
    ax.axvline(TOKEN, color=COLORS["line"], lw=0.8)
    ax.text(
        TOKEN + 0.6,
        ax.get_ylim()[1] * 0.92,
        "one image token",
        fontsize=8,
        color=COLORS["muted"],
    )
    ax.set_xlabel("distance between neighbouring letters, pixels")
    ax.set_ylabel("answers with another letter's colour, %")
    ax.set_xticks(SPACINGS)
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-14.png" alt="Чем теснее стоят буквы, тем чаще модель называет чужой цвет. Слева направо растёт расстояние между соседними буквами, снизу вверх доля таких ответов; три бирюзовые линии для 3, 5 и 7 букв падают до нуля к 48 пикселям. Вертикальная черта отмечает ширину токена изображения, 32 пикселя, красный пунктир показывает людей после вспышки на 150 мс" loading="lazy">

Когда буквы стоят через 48 пикселей, по одной на токен, модель верно называет цвет искомой буквы в 99 % случаев или чаще, сколько бы букв ни было. Сдвиньте их, и она начнёт вести себя как испытуемые Трейсман.

Через 12 пикселей на один токен приходятся две или три буквы. Если всего букв три, модель отдаёт 38 % вероятности цветам двух других букв и 11 % пяти цветам, которых на экране нет. На каждый из двух чужих цветов приходится 19 %, на каждый отсутствующий 2 %, и на ровный разброс слепой догадки это нисколько не похоже. Перед нами иллюзорные сочетания.

Чем больше букв, тем больше доля чужих цветов, 59 % при пяти буквах и 71 % при семи. Правда, при семи буквах из восьми цветов на экране нет только одного, и эта строка мало говорит о том, откуда берутся ошибки.

Все кривые круто падают примерно до расстояния, при котором на букву приходится по токену, и дальше держатся около нуля. Буквы, стоящие через 12 пикселей, всего 14 пикселей в высоту, и какая-то часть ошибок, возможно, случается оттого, что модель вообще не нашла X.

Люди ошибаются так же и по родственной причине. Ашер Коэн и Ричард Иври показывали на миг две цветные буквы вне фокуса внимания и находили иллюзорные сочетания, «только если буквы разделяло меньше 1 градуса». В фокусе внимания расстояние ничего не меняло<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: Cohen, A., &amp; Ivry, R. (1989). Illusory conjunctions inside and outside the focus of attention. Journal of Experimental Psychology: Human Perception and Performance, 15(4), 650–663.">15</a>]</sup>.

Объяснили они это тем, что вне внимания признаки регистрируются лишь с приблизительным указанием места. У VLM роль приблизительного места достаётся токену изображения. Две буквы в одном токене становятся одним вектором, смесью двух цветов и двух форм, и разнять их дальше в этой модели уже нечему.

То же можно спросить и о фигурах, причём в другом формате Трейсман, со свободным отчётом, где нужно назвать всё, что есть на экране. Фигур у нас восемь видов и восемь цветов. Крупные стоят на сетке 4 × 4, мелкие на сетке 8 × 8.

```python
SHAPE_NAMES = [
    "circle",
    "square",
    "triangle",
    "star",
    "diamond",
    "hexagon",
    "cross",
    "heart",
]


def polygon(cx, cy, r, points, start=-math.pi / 2, inner=None):
    corners = []
    steps = points * 2 if inner else points
    for k in range(steps):
        a = start + 2 * math.pi * k / steps
        radius = inner * r if inner and k % 2 else r
        corners.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return corners


def draw_shape(draw, x, y, kind, colour, r):
    if kind == "circle":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    elif kind == "square":
        draw.rectangle(
            [x - 0.85 * r, y - 0.85 * r, x + 0.85 * r, y + 0.85 * r], fill=colour
        )
    elif kind == "triangle":
        draw.polygon(polygon(x, y + 0.2 * r, 1.1 * r, 3), fill=colour)
    elif kind == "star":
        draw.polygon(polygon(x, y, 1.1 * r, 5, inner=0.45), fill=colour)
    elif kind == "diamond":
        draw.polygon(
            [(x, y - r), (x + 0.75 * r, y), (x, y + r), (x - 0.75 * r, y)], fill=colour
        )
    elif kind == "hexagon":
        draw.polygon(polygon(x, y, r, 6, start=0), fill=colour)
    elif kind == "cross":
        t = 0.38 * r
        draw.rectangle([x - r, y - t, x + r, y + t], fill=colour)
        draw.rectangle([x - t, y - r, x + t, y + r], fill=colour)
    else:  # a heart: two circles and a triangle
        a = 0.55 * r
        draw.ellipse([x - 2 * a, y - 1.6 * a, x, y + 0.4 * a], fill=colour)
        draw.ellipse([x, y - 1.6 * a, x + 2 * a, y + 0.4 * a], fill=colour)
        draw.polygon(
            [(x - 1.95 * a, y - 0.3 * a), (x + 1.95 * a, y - 0.3 * a), (x, y + 1.9 * a)],
            fill=colour,
        )


def scene(objects, rng, grid, r):
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    step = 448 / grid
    for (colour, kind), k in zip(
        objects, rng.choice(grid * grid, len(objects), replace=False)
    ):
        row, col = divmod(int(k), grid)
        x = (col + 0.5) * step + rng.uniform(-(step / 2 - r - 3), step / 2 - r - 3)
        y = (row + 0.5) * step + rng.uniform(-(step / 2 - r - 3), step / 2 - r - 3)
        draw_shape(draw, x, y, kind, PALETTE[colour], r)
    return image


rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
for ax, (grid, r) in zip(axes, [(4, 22), (8, 11)]):
    objects = list(
        zip(rng.choice(NAMES, 6, replace=False), rng.choice(SHAPE_NAMES, 6, replace=False))
    )
    ax.imshow(scene(objects, rng, grid, r))
    ax.set_title(
        "large, on a 4 x 4 grid" if grid == 4 else "small, on an 8 x 8 grid", fontsize=10
    )
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-15.png" alt="Шесть крупных фигур и шесть мелких. Слева на сетке 4 × 4 шестиугольник, сердце, треугольник, крест, звезда и ромб, справа на сетке 8 × 8 шестиугольник, круг, звезда, сердце, крест и квадрат, и на каждой картинке все они разного цвета" loading="lazy">

Для отчёта на каждой картинке 4, 6 или 8 крупных фигур, разбросанных по всему полю, а цвета и формы взяты наугад, так что у нескольких предметов часто общий цвет или общая форма. В таких условиях модели Кэмпбелла ошибались больше всего.

Модель перечисляет фигуры, и каждую мы относим к одному из трёх разрядов. Бывает верный ответ. Бывает иллюзорное сочетание, когда и цвет, и форма на картинке были, но у разных предметов. И бывает ошибка в признаке, когда такого цвета или такой формы на картинке не было вовсе.

Случайный неверный ответ иногда по совпадению тоже окажется сочетанием, поэтому для каждой картинки мы посчитаем, как часто такое бывает.

```python
DESCRIBE = (
    "List every shape in the image, one per line, as its colour and its shape, for example "
    "'red circle'. Colours: "
    + ", ".join(NAMES)
    + ". Shapes: "
    + ", ".join(SHAPE_NAMES)
    + "."
)


def read_list(answer):
    found = []
    for line in answer.lower().splitlines():
        colour = [c for c in NAMES if c in line]
        kind = [k for k in SHAPE_NAMES if k in line]
        if len(colour) == 1 and len(kind) == 1:
            found.append((colour[0], kind[0]))
    return found


def chance_conjunction(objects):
    # if a wrong answer were a random colour and shape, how often would it be a conjunction?
    colours = {c for c, k in objects}
    kinds = {k for c, k in objects}
    wrong = len(NAMES) * len(SHAPE_NAMES) - len(set(objects))
    conjunctions = len(colours) * len(kinds) - len(set(objects))
    return conjunctions / wrong


def classify(reported, objects):
    colours = {c for c, k in objects}
    kinds = {k for c, k in objects}
    if reported in objects:
        return "right"
    if reported[0] in colours and reported[1] in kinds:
        return "illusory conjunction"  # both features were there, on different objects
    return "feature error"  # a colour or a shape that wasn't there at all


if device == "cuda":
    rng = np.random.default_rng(SEED + 4)
    rows = []
    repeats = 2 if SMOKE else 24
    for n in [4, 6, 8]:
        scenes = []
        for _ in range(repeats):
            # colours and shapes repeat, so objects share features
            colours = rng.choice(NAMES, n)
            kinds = rng.choice(SHAPE_NAMES, n)
            objects = list(zip(colours, kinds))
            scenes.append((scene(objects, rng, 4, 22), objects))
        answers = short_answers([s[0] for s in scenes], DESCRIBE, batch=8, tokens=12 * n)
        for (_, objects), answer in zip(scenes, answers):
            for reported in read_list(answer):
                rows.append([n, classify(reported, objects), chance_conjunction(objects)])
    reports = pd.DataFrame(rows, columns=["objects", "report", "chance"])
    shares = pd.crosstab(reports["objects"], reports["report"], normalize="index") * 100
    display(table(shares.round(1).reset_index()))
    wrong = reports[reports["report"] != "right"]
    for n, group in wrong.groupby("objects"):
        observed = (group["report"] == "illusory conjunction").mean()
        print(
            f"{n} objects: {observed:.0%} of wrong reports are illusory conjunctions, "
            f"{group['chance'].mean():.0%} if errors were random"
        )
    print("one description:", answers[-1].replace("\n", "; "))
    print("what was there:  ", "; ".join(f"{c} {k}" for c, k in scenes[-1][1]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">objects</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feature error</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">illusory conjunction</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">right</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">92.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.90</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>4 objects: 14% of wrong reports are illusory conjunctions, 8% if errors were random
6 objects: 24% of wrong reports are illusory conjunctions, 28% if errors were random
8 objects: 54% of wrong reports are illusory conjunctions, 39% if errors were random
one description: cyan heart; brown triangle; blue square; orange star; red circle; orange cross
what was there:   blue square; brown hexagon; red circle; red cross; orange cross; cyan heart; orange star; brown diamond</code></pre>

Свободный отчёт о крупных фигурах модели удаётся: из того, что она перечислила, верно 93 % при четырёх фигурах и 86 % при восьми. Ошибки по мере заполнения картинки не только множатся, но и меняются.

При четырёх и шести фигурах это большей частью ошибки в признаке, когда модель называет цвет или форму, которых перед ней нет. Иллюзорных сочетаний примерно столько, сколько дали бы случайные промахи: 14 % ошибок против 8 % при четырёх фигурах, где ошибок вообще мало, и 24 % против 28 % при шести. При восьми фигурах иллюзорные сочетания составляют уже 54 % ошибок, а случай дал бы 39 %.

Испытуемые Трейсман и Шмидт справлялись хуже. В их четвёртом опыте четыре цветные фигуры между двумя цифрами вспыхивали примерно на 200 мс. Иллюзорными сочетаниями оказались 18 % ответов, а в 6 % назывался признак, которого на экране не было.

Модель смотрит на крупные, отдельно стоящие фигуры столько, сколько длится один проход, и связывает их признаки лучше, чем люди за пятую долю секунды. Сбиваться она начинает, только когда предметов много и признаки у них общие, а эти условия и Кэмпбелл с коллегами нашли самыми трудными.

## 9. Рабочая память тоже путает
{: id="9-swap-errors-in-working-memory"}

Связать признаки мало, связанное нужно ещё и удержать в памяти. Стивен Лак и Эдвард Фогель показывали людям несколько цветных квадратов на десятую долю секунды, а после короткой паузы спрашивали, изменилось ли что-нибудь.

Люди удерживали около четырёх предметов, и четыре предмета с четырьмя признаками каждый запоминались не хуже четырёх цветов<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Luck, S. J., &amp; Vogel, E. K. (1997). The capacity of visual working memory for features and conjunctions. Nature, 390(6657), 279–281.">16</a>]</sup>. Значит, до какого-то предела предметы хранятся целиком, уже связанными.

Что происходит за этим пределом, Пол Бейс, Ракел Каталау и Масуд Хусейн рассмотрели более тонкой меркой. Люди видели от одного до шести цветных квадратов, потом одно из мест отмечали, и нужно было указать его цвет на цветовом круге. Такой ответ непрерывен, и по нему видно, насколько человек промахнулся<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Bays, P. M., Catalao, R. F. G., &amp; Husain, M. (2009). The precision of visual working memory is set by allocation of a shared resource. Journal of Vision, 9(10):7, 1–11. Data: OSF.">17</a>]</sup>.

Ошибиться можно тремя способами. Цвет может запомниться неточно, и тогда ответ ляжет рядом с верным. Человек может вполне точно назвать цвет *другого* квадрата, и это ошибка подмены (swap error): в памяти потерялась связь цвета с местом. Или же ответ просто взят наугад.

Бейс с коллегами разделили эти три случая с помощью модели смеси. После управляемого поиска это вторая главная модель урока:

$$\begin{aligned} p(\hat\theta) \;=\; {} & \alpha\,\phi_\kappa(\hat\theta-\theta) \\ & +\; \beta\,\frac{1}{m}\sum_{j=1}^{m}\phi_\kappa(\hat\theta-\varphi_j) \\ & +\; \gamma\,\frac{1}{2\pi}. \end{aligned}$$

Здесь $$\hat\theta$$ — названный цвет, записанный углом на цветовом круге, $$\theta$$ — верный цвет отмеченного квадрата, а $$\varphi_1,\dots,\varphi_m$$ — цвета остальных $$m$$ квадратов. Буквой $$\phi_\kappa$$ обозначено распределение фон Мизеса, круговая родня нормального, с центром в нуле и точностью $$\kappa$$. С вероятностью $$\alpha$$ человек называет верный цвет с некоторым шумом, с вероятностью $$\beta$$ с тем же шумом называет один из остальных, а с вероятностью $$\gamma$$ случайный; $$\alpha+\beta+\gamma=1$$.

Подгоняет эту модель за несколько строк EM-алгоритм (expectation–maximisation). На шаге E он выясняет, какая доля вероятности каждого ответа приходит от каждой из трёх составляющих. Если ответ лёг рядом с цветом другого квадрата, это, скорее всего, подмена, а если вдали от всех цветов, то, скорее всего, догадка.

На шаге M эти вклады усредняются по всем ответам, и средние становятся новыми долями. Точность $$\kappa$$ подбирается так, чтобы средний косинус у распределения фон Мизеса был тот же, что у взвешенных ошибок. Прежде чем доверить этому алгоритму людей, дадим ему искусственные ответы, про которые мы заранее знаем, как они получены.

```python
def von_mises(x, kappa):
    # exp(kappa * cos x) / (2 pi I0(kappa)), written so that large kappa doesn't overflow
    return np.exp(kappa * (np.cos(x) - 1)) / (2 * np.pi * i0e(kappa))


def kappa_from(r):
    # the inverse of the mean resultant length of a von Mises distribution (Fisher, 1993)
    if r < 0.53:
        return 2 * r + r**3 + 5 * r**5 / 6
    if r < 0.85:
        return -0.4 + 1.39 * r + 0.43 / (1 - r)
    return 1 / (r**3 - 4 * r**2 + 3 * r)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def fit_mixture(error, swap_error, steps=300):
    # error: response minus target; swap_error: response minus each non-target, trials x m
    m = swap_error.shape[1]
    know, swap, guess, kappa = 0.8, (0.1 if m else 0.0), 0.1, 5.0
    for _ in range(steps):
        # E step: how much each trial looks like each kind of answer
        like_know = know * von_mises(error, kappa)
        like_swap = swap / max(m, 1) * von_mises(swap_error, kappa)
        like_guess = guess / (2 * np.pi)
        total = like_know + like_swap.sum(axis=1) + like_guess
        w_know = like_know / total
        w_swap = like_swap / total[:, None]
        w_guess = like_guess / total
        # M step: the shares, and the precision from the answers that remembered something
        know, swap, guess = w_know.mean(), w_swap.sum(axis=1).mean(), w_guess.mean()
        aligned = (w_know * np.cos(error)).sum() + (w_swap * np.cos(swap_error)).sum()
        kappa = kappa_from(aligned / (w_know.sum() + w_swap.sum()))
    return know, swap, guess, kappa
```

```python
def simulate_reports(n_trials, items, know, swap, kappa, rng):
    colours = rng.uniform(-np.pi, np.pi, size=(n_trials, items))  # column 0 is the target
    kind = rng.choice(3, size=n_trials, p=[know, swap, 1 - know - swap])
    centre = colours[:, 0].copy()
    swapped = kind == 1
    centre[swapped] = colours[swapped, rng.integers(1, items, swapped.sum())]
    response = wrap(centre + rng.vonmises(0, kappa, n_trials))
    response[kind == 2] = rng.uniform(-np.pi, np.pi, (kind == 2).sum())
    return colours, response


rng = np.random.default_rng(SEED)
colours, response = simulate_reports(3000, 4, know=0.6, swap=0.25, kappa=8, rng=rng)
error = wrap(response - colours[:, 0])
swap_error = wrap(response[:, None] - colours[:, 1:])
recovered = fit_mixture(error, swap_error)
print("true:      know 0.60, swap 0.25, guess 0.15, kappa 8.0")
print("recovered: know {:.2f}, swap {:.2f}, guess {:.2f}, kappa {:.1f}".format(*recovered))
```

<pre class="tfs-printed" markdown="0"><code>true:      know 0.60, swap 0.25, guess 0.15, kappa 8.0
recovered: know 0.59, swap 0.25, guess 0.16, kappa 8.5</code></pre>

```python
bays = loadmat(fetch("https://osf.io/download/dfhys/", "bays2009.mat"), squeeze_me=True)
memory = pd.DataFrame(
    {
        "person": bays["subject"],
        "items": bays["n_items"],
        "shown for": bays["delay"],  # the field holds how long the colours were visible
    }
)
error = wrap(bays["response"] - bays["target"])
swap_error = wrap(bays["response"][:, None] - np.atleast_2d(bays["nontarget"]))
squares = sorted(int(n) for n in memory["items"].unique())
durations = sorted(int(t) for t in memory["shown for"].unique())
print(
    f"{memory['person'].nunique()} people, {len(memory):,} trials, {squares} squares, "
    f"shown for {durations} ms"
)
rows = []
for (person, items), group in memory.groupby(["person", "items"]):
    k = group.index.values
    shares = fit_mixture(error[k], swap_error[k, : items - 1])
    rows.append([person, items, *shares])
columns = ["person", "items", "know", "swap", "guess", "kappa"]
people_memory = pd.DataFrame(rows, columns=columns)
by_items = people_memory.groupby("items")[["know", "swap", "guess", "kappa"]].mean()
table(by_items.round(3).reset_index())
```

<pre class="tfs-printed" markdown="0"><code>12 people, 7,271 trials, [1, 2, 4, 6] squares, shown for [100, 500, 2000] ms</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">kappa</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.04</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.83</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
bottom = np.zeros(len(by_items))
labels = {"know": "remembered", "swap": "another square's colour", "guess": "a guess"}
part_colours = {"know": COLORS["dec"], "swap": COLORS["att"], "guess": COLORS["line"]}
for part, colour in part_colours.items():
    axes[0].bar(
        by_items.index.astype(str),
        by_items[part],
        bottom=bottom,
        color=colour,
        label=labels[part],
    )
    bottom += by_items[part].values
axes[0].set_xlabel("coloured squares to remember")
axes[0].set_ylabel("share of answers")
axes[0].set_ylim(0, 1.32)
axes[0].legend(fontsize=8, loc="upper center", ncol=3)
for items, alpha in zip([2, 4, 6], [0.4, 0.7, 1.0]):
    k = memory.index[memory["items"] == items]
    bins = np.linspace(-np.pi, np.pi, 37)
    axes[1].hist(
        error[k],
        bins=bins,
        density=True,
        histtype="step",
        color=COLORS["dec"],
        alpha=alpha,
        lw=1.6,
        label=f"{items} squares",
    )
axes[1].set_xlabel("reported colour minus true colour, radians")
axes[1].set_ylabel("density")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-16.png" alt="Чем больше квадратов надо запомнить, тем чаще люди путают, какой цвет где был. Слева столбцы для 1, 2, 4 и 6 квадратов разделены на три доли: цвет вспомнили верно, назвали цвет другого квадрата, ответили наугад. Справа распределение ошибки в радианах для 2, 4 и 6 квадратов; чем их больше, тем ниже пик" loading="lazy">

Один квадрат люди запоминают почти идеально, с $$\kappa$$ около 19, и подменить его цвет нечем, других-то квадратов нет. С каждым новым квадратом память становится менее точной, а подмены чаще: 3 % ответов при двух квадратах, 10 % при четырёх, 27 % при шести.

При шести больше четверти всех ответов называют цвет, который запомнился хорошо, но приписан чужому квадрату.

Бейс с коллегами меняли и то, сколько времени квадраты оставались на экране, и обнаружили, что от более долгого взгляда убывают главным образом случайные догадки. Соберём вместе ответы всех людей при четырёх и шести квадратах и посмотрим, что время делает с каждым видом ответов.

```python
rows = []
for (items, shown), group in memory[memory["items"] >= 4].groupby(["items", "shown for"]):
    k = group.index.values
    know, swap, guess, kappa = fit_mixture(error[k], swap_error[k, : items - 1])
    rows.append([items, shown, know, swap, guess])
by_duration = pd.DataFrame(
    rows, columns=["items", "shown for, ms", "know", "swap", "guess"]
)
table(by_duration.round(3))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shown for, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr></tbody></table></div>

Долгий взгляд наполняет память новыми цветами: при четырёх квадратах доля догадок падает с 28 % после 100 мс до 9 % после 2 с. Подмен меньше не становится.

Смотрел человек десятую долю секунды или целых две, подмены при четырёх квадратах занимают от 7 % до 11 % ответов, а при шести от 27 % до 32 %. За лишнее время он успевает вобрать больше цветов, но, удерживая несколько сразу, всё равно забывает, какой чей.

Модели помнить картинку не приходится: та остаётся в контексте, и каждый слой может взглянуть на неё заново.

Поэтому честнее спрашивать её о восприятии: «Какого цвета звезда?» На картинке будет от одной до шести фигур разного вида и цвета, крупных или мелких. Каждая сидит в своей клетке сетки, и делить токен им не приходится. Та же формула, что и для букв, даёт те же три доли.

```python
if device == "cuda":
    rng = np.random.default_rng(SEED + 5)
    rows = []
    repeats = 4 if SMOKE else 40
    for grid, r in [(4, 22), (8, 11)]:
        for n in [1, 2, 4, 6]:
            images, questions, right, rest = [], [], [], []
            for _ in range(repeats):
                colours = list(rng.choice(NAMES, n, replace=False))
                kinds = list(rng.choice(SHAPE_NAMES, n, replace=False))
                images.append(scene(list(zip(colours, kinds)), rng, grid, r))
                questions.append(f"What colour is the {kinds[0]}? {ANSWER_COLOURS}")
                right.append(colours[0])
                rest.append(colours[1:])
            p = colour_probabilities(images, questions)
            shares = answer_shares(p, right, rest)
            know, swap_share, guess = mixture_from_rates(*shares, 8, n - 1)
            # a share can't be negative; a little below zero is noise
            swap_share = max(swap_share, 0)
            rows.append(
                [
                    "large" if grid == 4 else "small",
                    n,
                    know,
                    swap_share,
                    guess,
                ]
            )
    model_swaps = pd.DataFrame(rows, columns=["layout", "items", "know", "swap", "guess"])
    display(table(model_swaps.round(3)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layout</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">know</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">swap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">guess</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(
        by_items.index,
        by_items["swap"] * 100,
        "s--",
        color=COLORS["dec"],
        label="people, remembering coloured squares",
    )
    for layout, alpha in [("large", 0.5), ("small", 1.0)]:
        rows = model_swaps[model_swaps["layout"] == layout]
        ax.plot(
            rows["items"],
            rows["swap"] * 100,
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{VLM.split('/')[1]}, {layout} shapes",
        )
    ax.set_xlabel("items")
    ax.set_ylabel("swap errors, % of answers")
    ax.set_xticks([1, 2, 4, 6])
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-17.png" alt="Люди путают цвета в памяти куда чаще, чем модель на картинке. Слева направо растёт число предметов, снизу вверх доля подмен среди ответов. Красная линия людей, запоминавших цветные квадраты, при шести предметах поднимается выше 25 %, а бирюзовые линии Qwen3-VL-4B для крупных и мелких фигур остаются ниже 10 %" loading="lazy">

Модель верно отвечает на 92–100 % этих вопросов, какими бы ни были фигуры и сколько бы их ни было. Доля подмен не поднимается выше 7 %, тогда как у людей с шестью цветами в памяти она равна 27 %.

Отдельные предметы в отдельных токенах её не затрудняют, по крайней мере пока их не больше шести. Ошибки связывания приходят из двух мест, которые мы уже видели. Либо в один токен набилось слишком много признаков, либо предмет нужно найти по их сочетанию, а проход для этого всего один.

## 10. Прожектор для модели
{: id="10-a-spotlight-for-the-model"}

Если модели недостаёт последовательной ступени, её можно приделать снаружи. Разрежем картинку на окна, зададим о каждом окне один и тот же вопрос в отдельном проходе и ответим «да», если хоть об одном окне модель сказала «да». Окон будет сначала четыре, потом шестнадцать, а под конец каждой фигуре достанется отдельный взгляд, как бывает, когда фигуры обходит внимание человека.

Чем меньше фигур попадает в один взгляд, тем меньше признаков спорит друг с другом внутри одного прохода. Платить приходится числом проходов, а оно растёт вместе с числом фигур, точно так же, как время поиска у людей.

Инженеры пришли к той же уловке. Изади с коллегами расчертили картинки тремя горизонтальными линиями и велели GPT-4o просматривать их строка за строкой. Точность счёта на их искусственных сценах поднялась с 12 % до 39 %<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Источник 18: Izadi, A., Banayeeanzade, M. A., Askari, F., Rahimiakbar, A., Vahedi, M. M., Hasani, H., &amp; Soleymani Baghshah, M. (2025). Visual structures helps visual reasoning: addressing the binding problem in VLMs. Advances in Neural Information Processing Systems, 38.">18</a>]</sup>.

Модели o3 и o4-mini от OpenAI обрезают, приближают и поворачивают картинки прямо посреди рассуждения<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Источник 19: OpenAI (2025). Thinking with images. Blog post, 16 April 2025.">19</a>]</sup>. Мы обойдёмся самым простым вариантом этого приёма на картинках с сочетанием признаков. Окно остаётся на своём месте на пустом холсте полного размера, а отдельная фигура получает самую маленькую картинку, какую принимает модель, со стороной 256 пикселей.

```python
def windows(image, k):
    # the k x k windows of a display, each pasted back in place on an empty canvas
    step = image.width // k
    out = []
    for i in range(k):
        for j in range(k):
            box = (j * step, i * step, (j + 1) * step, (i + 1) * step)
            canvas = Image.new("RGB", image.size, "white")
            canvas.paste(image.crop(box), box[:2])
            out.append(canvas)
    return out


def item_windows(image, centres, cell=56):
    # one look per item: its cell of the display, alone on a small empty canvas
    looks = []
    for x, y in centres:
        col, row = int(x // cell), int(y // cell)
        canvas = Image.new("RGB", (256, 256), "white")  # the model's smallest picture
        piece = image.crop((col * cell, row * cell, (col + 1) * cell, (row + 1) * cell))
        canvas.paste(piece, (100, 100))
        looks.append(canvas)
    return looks


rng = np.random.default_rng(SEED)
image, centres = search_display("conjunction", 36, True, rng)
fig, axes = plt.subplots(1, 6, figsize=(12, 2.3))
axes[0].imshow(image)
axes[0].set_title("the whole display", fontsize=9)
x, y = centres[0]  # the target
shown = []
for k in [2, 4]:
    step = 448 // k
    with_target = int(y // step) * k + int(x // step)
    shown += [(k, with_target), (k, (with_target + k + 1) % (k * k))]
for ax, (k, part) in zip(axes[1:], shown):
    ax.imshow(windows(image, k)[part])
    ax.set_title(f"window {part + 1} of {k * k}", fontsize=9)
axes[5].imshow(item_windows(image, centres[:1])[0])
axes[5].set_title("one item, 256 px", fontsize=9)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-18.png" alt="Одна картинка целиком, по окнам и по одной фигуре. Слева весь экран, дальше окна 2 и 1 из четырёх, окна 7 и 12 из шестнадцати и отдельная фигура на картинке со стороной 256 пикселей" loading="lazy">

```python
def scan(displays, how):
    # yes if any look says yes: the margin of the most convincing look
    best = []
    for image, centres in displays:
        looks = item_windows(image, centres) if how == "items" else windows(image, how)
        best.append(yes_margins(looks, SEARCH_QUESTIONS["conjunction"]).max())
    return np.array(best)


GRIDS = [1, 2, 4]
if device == "cuda":
    rng = np.random.default_rng(SEED + 6)
    repeats = 3 if SMOKE else 24
    rows = []
    for n in [24, 48]:
        present = [search_display("conjunction", n, True, rng) for _ in range(repeats)]
        absent = [search_display("conjunction", n, False, rng) for _ in range(repeats)]
        for how in GRIDS + ["items"]:
            area = auc(scan(present, how), scan(absent, how))
            looks = n if how == "items" else how * how
            rows.append(
                [
                    n,
                    looks,
                    "one item per look" if how == "items" else f"{how} x {how}",
                    area,
                    d_prime_from_auc(area),
                ]
            )
    spotlight = pd.DataFrame(rows, columns=["items", "looks", "windows", "AUC", "d'"])
    display(table(spotlight.round(2)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">items</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">looks</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">windows</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d&#x27;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 x 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 x 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 x 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one item per look</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 x 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.79</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 x 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 x 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">one item per look</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td></tr></tbody></table></div>

```python
if device == "cuda":
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for n, alpha in [(24, 0.55), (48, 1.0)]:
        rows = spotlight[spotlight["items"] == n]
        ax.plot(
            rows["looks"],
            rows["d'"],
            "o-",
            color=COLORS["enc"],
            alpha=alpha,
            label=f"{n} items",
        )
    ax.axhline(
        people_d_prime("conjunction", 4000)[-1],
        color=COLORS["dec"],
        ls=":",
        label="people with 18 items, no deadline",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 24, 48])
    ax.set_xticklabels(["1", "4", "16", "24", "48"])
    ax.set_xlabel("looks per display, one forward pass each")
    ax.set_ylabel("sensitivity d′, conjunction search")
    ax.legend(fontsize=8)
    plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-19.png" alt="Если показывать фигуры по одной, поиск по сочетанию становится безупречным. Слева направо растёт число взглядов на картинку, от 1 до 48, снизу вверх чувствительность d′ в поиске по сочетанию признаков. При четырёх взглядах линии для 24 и 48 фигур ещё не поднимаются, а при отдельном взгляде на каждую фигуру доходят до потолка нашей мерки; пунктир вверху показывает людей, которых никто не торопил" loading="lazy">

Четыре окна не дают ничего. В каждом остаётся в среднем по 6 или 12 фигур, так что в каждом идёт свой поиск по сочетанию, и самое убедительное «да» из четырёх так же ненадёжно, как «да» для всей картинки.

С шестнадцатью окнами, где оказывается не больше четырёх фигур, d′ поднимается с 0,83 до 2,51 при 24 фигурах и с 0,79 до 1,69 при 48. С отдельным взглядом на каждую фигуру поиск становится настолько точным, насколько позволяет мерка, и AUC равна 1,00 в обоих случаях.

Роскошь эта обходится в 24 или 48 проходов на картинку там, где раньше хватало одного. Есть на ней цель или нет, цена одна, потому что все взгляды делаются до ответа.

Если бы обход останавливался на первом убедительном «да», при цели на экране он стоил бы вдвое меньше, как у наблюдателей Трейсман и Джелада. Веса модели всё это время остаются прежними, меняется только то, как ей показывают картинку.

## 11. Помогает ли размер
{: id="11-six-models-of-two-families"}

Может быть, всё это беда маленьких моделей? Проведём через те же проверки Qwen3-VL с 2, 4 и 8 млрд параметров и Qwen3.5, вышедшую в феврале 2026 года с 2, 4 и 9 млрд<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Источник 20: Qwen Team (2026). Qwen3.5: towards native multimodal agents. Blog post, February 2026.">20</a>]</sup>.

Qwen3.5 с самого начала училась на картинках и тексте вместе, а в трёх слоях из каждых четырёх внимание с softmax у неё заменено линейной рекуррентностью, Gated DeltaNet. Поэтому картинку она обрабатывает иначе, чем Qwen3-VL, и эта разница может оказаться важнее размера.

Моделям 8B и 9B в числах float16 нужны две T4, поэтому запускаются они в Kaggle, а на единственной видеокарте цикл их пропускает.

Каждой модели достанется по 32 картинки на условие в трёх поисках с 3, 12, 24 и 48 фигурами и по 10 картинок для счёта на каждое число от 1 до 15. Картинки новые, поэтому числа для 4B здесь немного расходятся с числами из разделов 5 и 7.

```python
# the lesson's model comes first and is measured while it's still loaded
FAMILY = [
    ("Qwen/Qwen3-VL-4B-Instruct", 1),
    ("Qwen/Qwen3-VL-2B-Instruct", 1),
    ("Qwen/Qwen3-VL-8B-Instruct", 2),  # 17 GB in float16: two T4s, as on Kaggle
    ("Qwen/Qwen3.5-2B", 1),
    ("Qwen/Qwen3.5-4B", 1),
    ("Qwen/Qwen3.5-9B", 2),
]
FAMILY_SIZES = [3, 12, 24, 48]


def load_vlm(name, gpus):
    loaded = AutoProcessor.from_pretrained(name)
    loaded.tokenizer.padding_side = "left"
    placement = "cuda" if gpus == 1 else "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=torch.float16, device_map=placement
    ).eval()
    return loaded, model


def forget(name):
    # the weights of six models don't fit the disk together
    cache = scan_cache_dir()
    for repo in cache.repos:
        if repo.repo_id == name:
            hashes = [revision.commit_hash for revision in repo.revisions]
            cache.delete_revisions(*hashes).execute()


def measure(rng, repeats):
    row = {}
    for task in TASKS:
        for n in FAMILY_SIZES:
            present = [search_display(task, n, True, rng)[0] for _ in range(repeats)]
            absent = [search_display(task, n, False, rng)[0] for _ in range(repeats)]
            question = SEARCH_QUESTIONS[task]
            area = auc(yes_margins(present, question), yes_margins(absent, question))
            row[(task, n)] = d_prime_from_auc(area)
    counts, answers = [], {}
    for n in range(1, 16):
        images = [dot_display(n, rng) for _ in range(repeats // 3)]
        answers[n] = short_answers(images, COUNT_QUESTION)
        counts += [as_number(a) == n for a in answers[n]]
    row["counting"] = np.mean(counts)
    row["answers to 12 dots"] = answers[12]
    return row
```

```python
if device == "cuda":
    gpus = torch.cuda.device_count()
    family = {}
    repeats = 3 if SMOKE else 32
    for name, needs in FAMILY:
        if needs > gpus:
            print(f"{name}: needs {needs} GPUs, skipped")
            continue
        start = time.time()
        if name != VLM:  # the lesson's model is still loaded
            del vlm
            gc.collect()
            torch.cuda.empty_cache()
            processor, vlm = load_vlm(name, needs)
        YES = [first_token("Yes"), first_token("yes")]
        NO = [first_token("No"), first_token("no")]
        family[name.split("/")[1]] = measure(np.random.default_rng(SEED + 7), repeats)
        if name != VLM:
            forget(name)
        print(f"{name}: {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>Qwen/Qwen3-VL-4B-Instruct: 191 s
Qwen/Qwen3-VL-2B-Instruct: 139 s
Qwen/Qwen3-VL-8B-Instruct: 412 s
Qwen/Qwen3.5-2B: 161 s
Qwen/Qwen3.5-4B: 286 s
Qwen/Qwen3.5-9B: 483 s</code></pre>

```python
if device == "cuda":
    rows = []
    for name, row in family.items():
        rows.append(
            [name]
            + [row[("conjunction", n)] for n in FAMILY_SIZES]
            + [row[("feature", 48)], row[("spatial", 48)], row["counting"] * 100]
        )
    columns = (
        ["model"]
        + [f"conjunction, {n}" for n in FAMILY_SIZES]
        + ["feature, 48", "2 among 5s, 48", "counting 1-15, % exact"]
    )
    display(table(pd.DataFrame(rows, columns=columns).round(2)))
    for name, row in family.items():
        print(
            f"{name}, answers to 12 dots:", [a.strip() for a in row["answers to 12 dots"]]
        )
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for name, row in family.items():
        colour = COLORS["enc"] if name.startswith("Qwen3-VL") else COLORS["att"]
        size = float(name.split("-")[-2 if name.startswith("Qwen3-VL") else -1].rstrip("B"))
        alpha = {2: 0.4, 4: 0.7}.get(int(size), 1.0)  # paler for smaller models
        style = "o-" if name.startswith("Qwen3-VL") else "s--"
        curve = [row[("conjunction", n)] for n in FAMILY_SIZES]
        ax.plot(FAMILY_SIZES, curve, style, color=colour, alpha=alpha, label=name)
    ax.plot(SIZES, people_d_prime("conjunction", 4000), "k:", label="people, no deadline")
    ax.set_xlabel("items on the screen")
    ax.set_ylabel("sensitivity d′, conjunction search")
    ax.set_xticks(FAMILY_SIZES)
    ax.legend(fontsize=7)
    plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 12</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 24</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">conjunction, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feature, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2 among 5s, 48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">counting 1-15, % exact</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-4B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-2B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-VL-8B-Instruct</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-2B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-4B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.63</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3.5-9B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.33</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>Qwen3-VL-4B-Instruct, answers to 12 dots: [&#x27;14&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;13&#x27;, &#x27;10&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;10&#x27;]
Qwen3-VL-2B-Instruct, answers to 12 dots: [&#x27;10&#x27;, &#x27;9&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;9&#x27;, &#x27;9&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;9&#x27;]
Qwen3-VL-8B-Instruct, answers to 12 dots: [&#x27;13&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;11&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;]
Qwen3.5-2B, answers to 12 dots: [&#x27;13&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;, &#x27;10&#x27;]
Qwen3.5-4B, answers to 12 dots: [&#x27;12&#x27;, &#x27;12&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;12&#x27;, &#x27;11&#x27;]
Qwen3.5-9B, answers to 12 dots: [&#x27;12&#x27;, &#x27;13&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;14&#x27;, &#x27;13&#x27;, &#x27;12&#x27;, &#x27;12&#x27;]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/05/ru/output-20.png" alt="Когда экран заполняется, сочетание признаков теряют все шесть моделей. Слева направо растёт число фигур, от 3 до 48, снизу вверх чувствительность d′. Бирюзовые линии показывают Qwen3-VL, фиолетовый пунктир Qwen3.5. Qwen3.5-4B и Qwen3.5-9B остаются намного выше прочих; чёрный пунктир вверху показывает людей, которых никто не торопил" loading="lazy">

Красную полоску среди зелёных при 48 фигурах безупречно находят все шесть моделей. И все шесть теряют сочетание, когда экран заполняется.

Поначалу размер помогает: с тремя фигурами Qwen3-VL-8B и две старшие Qwen3.5 упираются в потолок нашей мерки, Qwen3-VL-4B доходит до 2,1, а модели 2B примерно до 1.

При 48 фигурах семейство Qwen3-VL близко к угадыванию при любом размере, d′ от 0,10 до 0,68, и 8B тут не исключение. Две старшие Qwen3.5 держатся лучше, 1,63 у 4B и 1,93 у 9B, а их младшая сестра 2B гадает. До людей, у которых есть время смотреть, далеко и старшим.

Откуда взялась разница, этот опыт сказать не может. Дело может быть в слоях с линейным вниманием, в совместном обучении картинкам и тексту с самого начала или в том, что данных было больше и были они другими.

Двойка среди пятёрок делит семейство иначе. Людям этот поиск даётся труднее двух других. Qwen3-VL-8B находит двойку среди 48 цифр почти безупречно, с d′ 3,30, а все остальные модели гадают или недалеко ушли от угадывания.

Можно предположить, что по надписям на картинках 8B выучила двойку как единый признак. Но почему этого не сделали остальные, которых тоже учили на таких надписях, наш опыт не объясняет.

У Qwen3-VL счёт с размером улучшается, с 45 % точных ответов до 79 %. У Qwen3.5 размер не помогает: самая большая, 9B, считает хуже всех шести, 41 %.

## Что этот урок добавляет к карте ума
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Мы проверяли утверждение, что модели зрения и языка ошибаются в связывании так же, как люди, которым некогда разглядывать предметы по одному<sup class="cite">[<a href="#ref-1" id="cite-22" data-ref="1" aria-label="Источник 1: Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., &amp; Webb, T. W. (2024). Understanding the limits of vision language models through the lens of the binding problem. Advances in Neural Information Processing Systems, 37, 113436–113460.">1</a>]</sup>. У людей признаки предмета связываются, только когда его навестит внимание ([Treisman & Gelade, 1980](https://doi.org/10.1016/0010-0285(80)90005-5)).

Сначала доводы в его пользу, и доводы сильные.

Цель, которая отличается одним признаком, Qwen3-VL-4B находит среди 48 фигур без единой ошибки. Поиск по сочетанию у неё с ростом числа фигур разваливается, причём вдоль той же кривой, что и поиск людей, оборванный на 575 мс. Когда буквы теснятся в её токенах изображения, она приписывает букве цвет другой буквы намного чаще, чем цвет, которого на экране нет, и это те самые иллюзорные сочетания, что нашла Трейсман. Токен здесь заменяет то приблизительное место, которое Коэн и Иври обнаружили у букв вне внимания.

Внутри модели внимание ведёт себя как параллельная половина управляемого поиска: цель, которую выдаёт один признак, получает его в 44 раза больше, чем дистрактор, а цель, которую выдают только два признака вместе, всего в 2,5 раза.

А если добавить снаружи последовательную ступень, по взгляду на каждую фигуру, поиск по сочетанию становится настолько хорошим, насколько позволяет мерка. Цена известна, один проход на фигуру.

Доводы против показывают, где сходство кончается. Пока предметы стоят порознь, у модели есть силы в запасе. Если фигур не больше шести, цвет названной она определяет верно в 92 % случаев или чаще, и подмен у неё самое большее 7 %. У людей их 27 %, но приходят они из памяти, которая модели вовсе не нужна.

До шести точек она считает почти безошибочно, лучше людей при любой длине показа, а дальше прикидывает, и у прикидок свои любимые числа. За один проход она не умеет ни найти предмет по сочетанию признаков, ни разнять два предмета, попавших в один токен.

Есть у этого семейства и таланты, каких у людей не бывает: Qwen3-VL-8B с одного взгляда находит двойку среди 48 цифр, а людям каждая цифра в таком поиске стоит от 43 до 95 мс.

Две старшие Qwen3.5 отодвигают провал к экранам побольше, и 9B при 48 фигурах удерживает d′ 1,93. Qwen3-VL-8B там так же близка к угадыванию, как и 2B, и ни одна модель не ищет так, как человек, у которого есть время смотреть.

Сегодняшний ИИ получает здесь отметку *отчасти*. У шести моделей Qwen, которые мы проверили, есть параллельная половина внимания, и признаки предмета, которому достался отдельный токен, они связывают. Последовательной половины, прожектора, который обходит предметы по одному, у них нет, если её не пристроит инженер: обрезкой и приближением, линиями, вдоль которых надо смотреть, или слотами, каждый из которых держит один предмет<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Источник 21: Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., &amp; Kipf, T. (2020). Object-centric learning with slot attention. Advances in Neural Information Processing Systems, 33, 11525–11538.">21</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Для философов</p>

Трейсман и Шмидт просили испытуемых сообщать только о том, в чём те вполне уверены. Иллюзорные сочетания назывались с той же уверенностью, что и верные ответы: «по крайней мере некоторые ошибки сочетания люди осознанно и уверенно переживают как физические предметы, которые они увидели». Фиолетовую букву X, которой на экране никогда не было, человек на мгновение увидел.

За проблемой связывания стоит и старый вопрос о сознательном опыте: почему сцена предстаёт перед нами красными квадратами и зелёными кругами и никогда не предстаёт краснотой и квадратностью порознь. У людей признаки, до которых внимание не дошло, могут соединиться неверно и всё равно переживаться как предмет. Модель тоже соединяет их неверно, когда две буквы делят токен, и сообщает о результате теми же простыми словами, какими ответила бы верно. Переживает ли она при этом хоть что-нибудь, мы спросим в уроке 20. Но уже сейчас видно, что складный рассказ о предмете ни у людей, ни у моделей не доказывает, что признаки его связаны верно.
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/05/ru/mind-map-light.png" width="760" alt="Карта ума после пятого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены пять: «язык в коре», «восприятие как вывод», «вентральный путь» и «внимание и связывание» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/05/ru/mind-map-dark.png" width="760" alt="Карта ума после пятого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены пять: «язык в коре», «восприятие как вывод», «вентральный путь» и «внимание и связывание» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">

Следующий урок тоже о зрении. Мы спросим, какого поведения ждут от предметов младенцы и модели, обученные на видео, и займёмся интуитивной физикой и базовыми знаниями (core knowledge) у людей и у V-JEPA.

## Источники
{: id="references"}

1. {:#ref-1} Campbell, D., Rane, S., Giallanza, T., De Sabbata, C. N., Ghods, K., Joshi, A., Ku, A., Frankland, S. M., Griffiths, T. L., Cohen, J. D., & Webb, T. W. (2024). [Understanding the limits of vision language models through the lens of the binding problem](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cdcc6d47c1627350014a3076112ab824-Abstract-Conference.html). *Advances in Neural Information Processing Systems*, 37, 113436–113460. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} James, W. (1890). [The Principles of Psychology](https://psychclassics.yorku.ca/James/Principles/prin11.htm), Т. 1, глава XI, «Внимание». Henry Holt. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). *ICLR 2015*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Wolfe, J. M., Palmer, E. M., & Horowitz, T. S. (2010). [Reaction time distributions constrain models of visual search](https://doi.org/10.1016/j.visres.2009.11.002). *Vision Research*, 50(14), 1304–1311. Данные: [Wolfe lab data sets](https://search.bwh.harvard.edu/new/data_set_files.html). <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Wolfe, J. M. (1998). [What can 1 million trials tell us about visual search?](https://doi.org/10.1111/1467-9280.00006) *Psychological Science*, 9(1), 33–39. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Wolfe, J. M., Cave, K. R., & Franzel, S. L. (1989). [Guided search: an alternative to the feature integration model for visual search](https://doi.org/10.1037/0096-1523.15.3.419). *Journal of Experimental Psychology: Human Perception and Performance*, 15(3), 419–433. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Wolfe, J. M. (2021). [Guided Search 6.0: an updated model of visual search](https://doi.org/10.3758/s13423-020-01859-9). *Psychonomic Bulletin & Review*, 28(4), 1060–1092. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Bai, S., Cai, Y., Chen, R., et al. (2025). [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631). arXiv:2511.21631. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). [Vision transformers need registers](https://arxiv.org/abs/2309.16588). *ICLR 2024*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Jevons, W. S. (1871). [The power of numerical discrimination](https://doi.org/10.1038/003281a0). *Nature*, 3(67), 281–282. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Kaufman, E. L., Lord, M. W., Reese, T. W., & Volkmann, J. (1949). [The discrimination of visual number](https://doi.org/10.2307/1418556). *American Journal of Psychology*, 62(4), 498–525. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Cheyette, S. J., & Piantadosi, S. T. (2020). [A unified account of numerosity perception](https://doi.org/10.1038/s41562-020-00946-0). *Nature Human Behaviour*, 4(12), 1265–1272. Данные: [OSF](https://osf.io/svcy5/). <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Gunschera, L. J., Verschuere, B., Murphy, R. A., Temple-McCune, A., Dutton, K., & Fox, E. (2023). [No impaired integration in psychopathy: evidence from an illusory conjunction paradigm](https://doi.org/10.1037/per0000619). *Personality Disorders: Theory, Research, and Treatment*, 14(5), 479–489. Данные: [OSF](https://osf.io/fydg3/), CC BY 4.0. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Cohen, A., & Ivry, R. (1989). [Illusory conjunctions inside and outside the focus of attention](https://doi.org/10.1037/0096-1523.15.4.650). *Journal of Experimental Psychology: Human Perception and Performance*, 15(4), 650–663. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Luck, S. J., & Vogel, E. K. (1997). [The capacity of visual working memory for features and conjunctions](https://doi.org/10.1038/36846). *Nature*, 390(6657), 279–281. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). [The precision of visual working memory is set by allocation of a shared resource](https://doi.org/10.1167/9.10.7). *Journal of Vision*, 9(10):7, 1–11. Данные: [OSF](https://osf.io/c2yx5/). <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Izadi, A., Banayeeanzade, M. A., Askari, F., Rahimiakbar, A., Vahedi, M. M., Hasani, H., & Soleymani Baghshah, M. (2025). [Visual structures helps visual reasoning: addressing the binding problem in VLMs](https://arxiv.org/abs/2506.22146). *Advances in Neural Information Processing Systems*, 38. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} OpenAI (2025). [Thinking with images](https://openai.com/index/thinking-with-images/). Запись в блоге, 16 апреля 2025 года. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Qwen Team (2026). [Qwen3.5: towards native multimodal agents](https://qwen.ai/blog?id=qwen3.5). Запись в блоге, февраль 2026 года. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., & Kipf, T. (2020). [Object-centric learning with slot attention](https://arxiv.org/abs/2006.15055). *Advances in Neural Information Processing Systems*, 33, 11525–11538. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Treisman, A., & Schmidt, H. (1982). [Illusory conjunctions in the perception of objects](https://doi.org/10.1016/0010-0285(82)90006-8). *Cognitive Psychology*, 14(1), 107–141.
23. {:#ref-23} Treisman, A. (1996). [The binding problem](https://doi.org/10.1016/S0959-4388(96)80070-5). *Current Opinion in Neurobiology*, 6(2), 171–178.
24. {:#ref-24} von der Malsburg, C. (1999). [The what and why of binding: the modeler's perspective](https://doi.org/10.1016/S0896-6273(00)80825-9). *Neuron*, 24(1), 95–104.
25. {:#ref-25} Treisman, A. M., & Gelade, G. (1980). [A feature-integration theory of attention](https://doi.org/10.1016/0010-0285(80)90005-5). *Cognitive Psychology*, 12(1), 97–136.
26. {:#ref-26} Fisher, N. I. (1993). [Statistical Analysis of Circular Data](https://doi.org/10.1017/CBO9780511564345). Cambridge University Press.
{: .tfs-refs}

{% endraw %}
