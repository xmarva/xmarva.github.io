---
layout: post
lang: ru
permalink: /ru/blog/2026/cognitive-science-03-bayesian-brain/
title: "Восприятие как байесовский вывод, от иллюзий до галлюцинаций"
date: 2026-12-23 09:03:00
description: "Байесовский мозг на Python: откуда берутся оптические иллюзии, почему платье видят по-разному и как сеть с предсказывающим кодированием галлюцинирует."
tags: [cognitive-science, bayesian-brain, perception, optical-illusions, predictive-coding, hallucinations, psychophysics, vision-language-models]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/03/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/03/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Вычислительная когнитивная наука</strong> · урок 3 из 21 · <a href="/teaching/computational-cognitive-science/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-03-the-bayesian-brain">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c03_bayesian_brain.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">код на GitHub</a></p>

26 февраля 2015 года фотография полосатого платья расколола интернет. Одни видели его бело-золотым, другие сине-чёрным, и каждая сторона искренне не понимала другую. Пиксели при этом у всех были одни и те же.

Роза Лафер-Соуза, Кэтрин Херманн и Бевил Конвей спросили 1401 человека, что они видят, и 57 % назвали платье сине-чёрным, 30 % бело-золотым, а 11 % сине-коричневым<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Lafer-Sousa, R., Hermann, K. L., &amp; Conway, B. R. (2015). Striking individual differences in color perception uncovered by &#x27;the dress&#x27; photograph. Current Biology, 25(13), R545–R546. Data: rlaferso/-TheDress, MIT.">1</a>]</sup>. Сама фотография есть [в Википедии](https://en.wikipedia.org/wiki/The_dress). Она принадлежит Сесилии Блисдейл, поэтому урок только ссылается на неё, а работать мы будем с данными опроса.

Объясняется раскол просто. Снимок сообщает цвет света, отражённого платьем, а это цвет ткани, умноженный на цвет света, который на неё падает. О том, каким был этот свет, по снимку почти не догадаться.

Чтобы увидеть саму ткань, мозгу нужно убрать из снимка освещение, то есть поделить на него, а для этого угадать, каким оно было. Решит он, что платье висит в тени и на него падает голубоватый дневной свет, и оно станет бело-золотым. Предположит тёплую комнатную лампу, и оно станет сине-чёрным.

Герман фон Гельмгольц ещё в 1860-х описывал восприятие именно так, как *«бессознательные умозаключения»* о причинах того, что попадает в глаз. Сегодня у этой мысли есть имя, **байесовский мозг**, и формула: мы видим то, чего ожидали, с поправкой на то, что сообщили органы чувств, и каждый из двух источников весит тем больше, чем он надёжнее.

Оптические иллюзии возникают там, где хорошие ожидания встречаются с необычной картинкой. А галлюцинации, если верить одному хорошо подкреплённому объяснению, случаются, когда ожидания побеждают слишком легко.

В этом уроке мы проверим эту мысль на шести наборах настоящих данных о людях, от опроса о платье до ответов 447 человек, которым слышались тоны, хотя никто их не включал, и построим сеть, которой по заказу мерещатся цифры.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Восприятие складывает то, чего мозг ожидает, с тем, что сообщают чувства, и каждому источнику даёт вес по его надёжности. Стоит намекнуть на освещение, и девять человек из десяти видят платье в тех цветах, которые из этого освещения следуют. Если картинка лишь мелькнула, оценки сползают к ожидаемому среднему. А по суждениям о скорости можно восстановить априорное распределение, в котором медленное движение вероятнее быстрого.

С ориентацией линий простая модель не справляется, пока априорное распределение не начнёт определять ещё и то, как глаз измеряет наклон. Люди, которые ждут звука, слышат его в тишине, а сеть с предсказывающим кодированием, написанная с нуля, начинает видеть цифры в шуме, когда её ожидания становятся слишком сильными. У модели зрения и языка нашлись собственные иллюзии, непохожие на наши.

<div class="stats">
<div class="stat"><span class="stat-value">88,5 %</span><span class="stat-label">людей видят платье бело-золотым, когда по сцене понятно, что свет холодный, а на исходной фотографии таких 35 %</span></div>
<div class="stat"><span class="stat-value">+0,92</span><span class="stat-label">корреляция человеческих ошибок в ориентации линий с предсказаниями байесовского наблюдателя, который кодирует экономно, а у простого наблюдателя она равна −0,90</span></div>
<div class="stat"><span class="stat-value">14,6 %</span><span class="stat-label">показов без звука закончились тем, что человек услышал тон, которого приучился ждать; участников было 447</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/ru/hero-light.png" width="760" alt="Восприятие как взвешенная догадка. На обоих графиках фиолетовым проведено априорное распределение, то есть то, чего мозг ждёт, ещё не взглянув, охристым правдоподобие, то есть то, что сообщают чувства, а малиновым их произведение, апостериорное распределение, то есть то, что человек видит. Слева данные слабые, охристая кривая широкая, и увиденное ложится рядом с ожиданием. Справа данные чёткие, и увиденное следует за чувствами. Вес каждого источника определяется его точностью, то есть единицей, делённой на дисперсию" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/ru/hero-dark.png" width="760" alt="Восприятие как взвешенная догадка. На обоих графиках фиолетовым проведено априорное распределение, то есть то, чего мозг ждёт, ещё не взглянув, охристым правдоподобие, то есть то, что сообщают чувства, а малиновым их произведение, апостериорное распределение, то есть то, что человек видит. Слева данные слабые, охристая кривая широкая, и увиденное ложится рядом с ожиданием. Справа данные чёткие, и увиденное следует за чувствами. Вес каждого источника определяется его точностью, то есть единицей, делённой на дисперсию" loading="lazy">

**Что мы сделаем**

1. Заново разберём опрос о платье: какие цвета люди подбирали, какое освещение предполагали и как намёк на освещение меняет увиденное.
2. Подгоним байесовского наблюдателя почти к 72 000 оценок числа точек и увидим, где он справляется, а где подводит.
3. По суждениям о скорости, которые собрали Стокер и Симончелли, восстановим априорное распределение мозга, в котором медленное движение вероятнее быстрого.
4. Сложим два чувства так, как их складывают люди в опыте Эрнста и Бэнкса.
5. Измерим, как часто встречаются на фотографиях разные ориентации, и выясним, почему простой байесовский наблюдатель предсказывает человеческие ошибки с точностью до наоборот.
6. Предложим одни и те же оптические иллюзии людям и модели зрения и языка.
7. Посчитаем тоны, которые 447 человек услышали, когда никто их не включал, и построим сеть с предсказывающим кодированием, которая видит цифры в шуме, если ожидания у неё достаточно сильные.

**Что понадобится**: видеокарта для двух последних пунктов. В Kaggle она включается в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Все данные ноутбук скачивает из первоисточников, это около 300 МБ, и ещё около 5 ГБ весит модель зрения и языка с Hugging Face Hub. На T4 весь прогон занимает минут 12.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики курса и плашки с токенами и знает, где запущен ноутбук, в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import gzip
import importlib.util
import subprocess
import sys
import time
import urllib.request
import warnings

for package, spec in [
    ("pyreadr", "pyreadr"),
    ("openpyxl", "openpyxl"),
    ("pyllusion", "pyllusion==1.2"),
]:
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])

import PIL.Image

PIL.Image.ANTIALIAS = (
    PIL.Image.LANCZOS
)  # Pyllusion 1.2, the version of the human study, predates Pillow 10
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyllusion
import pyreadr
import torch
import torch.nn.functional as F
from IPython.display import display
from PIL import Image
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

warnings.filterwarnings(
    "ignore", module="openpyxl"
)  # the dress spreadsheets have harmless extensions
warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c03"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Видеть значит делать выводы
{: id="1-seeing-is-inference"}

Правило Гельмгольца умещается в одну фразу из его «Руководства по физиологической оптике»: мы всегда видим *«такие предметы… какие должны были бы находиться перед нами, чтобы вызвать то же впечатление в нервном аппарате при обычном, нормальном употреблении глаз»*.

Один из его опытов занимает две секунды. Закройте один глаз и легонько нажмите через веко на наружный уголок другого. Вы увидите пятно света *«в направлении переносицы»*, с противоположной от пальца стороны ([Helmholtz, 1925](https://archive.org/details/helmholtzstreati0003jame), с. 2–3).

Давление возбуждает рецепторы на краю сетчатки, а в обычных условиях свет попадает на них только с противоположной стороны поля зрения, поэтому туда мозг его и помещает. Иллюзия оказывается правильным ответом на привычный вопрос.

Правило Байеса превращает эту мысль в арифметику. Обозначим через $$s$$ то, что происходит в мире (высоту бруска, скорость машины, цвет платья), а через $$m$$ то, что донесли чувства. Мозгу нужно узнать $$p(s \mid m)$$, то есть насколько вероятно каждое состояние мира при таком измерении:

$$p(s \mid m) \;\propto\; p(m \mid s)\,p(s).$$

**Правдоподобие** $$p(m \mid s)$$ говорит, как чувства откликаются на каждый возможный мир, вместе со всем их шумом. **Априорное распределение** $$p(s)$$ говорит, насколько часто каждый из этих миров встречается. Их произведение называется **апостериорным распределением**, и именно о нём сообщает восприятие. Когда оба распределения гауссовы, причём у априорного центр $$\mu_p$$ и разброс $$\sigma_p$$, а у измерения $$m$$ шум $$\sigma_m$$, апостериорное среднее оказывается взвешенным средним измерения и ожидания:

$$\hat s = w\,m + (1 - w)\,\mu_p, \qquad w = \frac{1/\sigma_m^2}{1/\sigma_m^2 + 1/\sigma_p^2}.$$

Вклад каждого источника пропорционален его **точности**, то есть единице, делённой на дисперсию. Чёткие данные побеждают, расплывчатые уступают ожиданию. Каждый опыт в этом уроке проверяет, так ли распределяются веса.

```python
for name, sigma_m in [("weak evidence", 2.4), ("strong evidence", 0.6)]:
    mu_p, sigma_p, m = 0.0, 1.0, 3.0  # the prior expects 0, the senses report 3
    w = (1 / sigma_m**2) / (1 / sigma_m**2 + 1 / sigma_p**2)
    print(f"{name:16} weight on the senses {w:.2f}, percept {w * m + (1 - w) * mu_p:.2f}")
```

<pre class="tfs-printed" markdown="0"><code>weak evidence    weight on the senses 0.15, percept 0.44
strong evidence  weight on the senses 0.74, percept 2.21</code></pre>

## 2. Платье в числах
{: id="2-the-dress-in-numbers"}

Лафер-Соуза и Конвей выложили исходные ответы своего опроса под лицензией MIT. Мы возьмём ответы 1074 человек, которых они набрали в интернете через Amazon Mechanical Turk.

Каждый описал платье своими словами, подобрал в палитре цвета четырёх участков снимка, глядя на сам снимок, и оценил свет, который падает на платье, по шкале от 1 (холодный) до 5 (тёплый).

Ещё им показали две переделанные версии фотографии, где платье помещено в сцену, освещённую холодным, голубоватым светом или тёплым, желтоватым.

```python
DRESS = "https://raw.githubusercontent.com/rlaferso/-TheDress/master/RAW%20DATA/"
orders = [("TURK_MAIN_DATA_orderA.xlsx", "all data"), ("TURK_MAIN_DATA_orderB.xlsx", "all")]
dress = pd.concat(
    [pd.read_excel(fetch(DRESS + name, name), sheet_name=sheet) for name, sheet in orders],
    ignore_index=True,
)
PERCEPTS = {1: "blue/black", 2: "white/gold", 3: "blue/brown", 4: "other"}
dress["percept"] = dress["NEUTRAL_ASSIGNMENT"].map(PERCEPTS)
shares = dress["percept"].value_counts()
table(pd.DataFrame({"people": shares, "share, %": (100 * shares / len(dress)).round(1)}))
light = dress.groupby("percept")["Answer.lightTempDress_N"].agg(["mean", "count"]).round(2)
table(
    light.rename(
        columns={"mean": "light on the dress, 1 cool to 5 warm", "count": "people"}
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">light on the dress, 1 cool to 5 warm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">593</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">121</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">338</td></tr></tbody></table></div>

В этой выборке 55 % видели платье сине-чёрным, 31 % бело-золотым, а 11 % сине-коричневым, почти как во всём исследовании. Уже по оценкам освещения две большие группы расходятся.

Те, кто видел платье бело-золотым, считали свет на нём холоднее, 2,33 по пятибалльной шкале против 2,87 у тех, кто видел его сине-чёрным. На этих двух числах и держится байесовское толкование: предположите голубоватый свет, уберите из картинки синеву, и ткань станет бело-золотой.

За кем останется большинство, зависит от того, кого спросить. Среди 13 417 читателей, ответивших на онлайн-опрос Паскаля Валлиша, бело-золотым платье видели 56–59 %, а лучше всего ответ предсказывало то, считал ли человек, что платье находится в тени, то есть освещено голубоватым светом неба<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Wallisch, P. (2017). Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain. Journal of Vision, 17(4), 5.">2</a>]</sup>.

Что именно видела каждая группа, показывают подобранные цвета. Каждый человек подбирал цвета к четырём участкам, и для двух больших групп мы возьмём медианный цвет каждого участка.

```python
def hex_to_rgb(code):
    code = str(code).strip().lstrip("#")
    if len(code) != 6:
        return [np.nan] * 3
    try:
        return [int(code[i : i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return [np.nan] * 3


fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
swatches = {}
for ax, group in zip(axes, ["blue/black", "white/gold"]):
    rows = dress[dress["percept"] == group]
    swatch = np.zeros((1, 4, 3))
    for k, region in enumerate("BCAD"):
        rgb = np.array(
            [hex_to_rgb(c) for c in rows[f"Answer.pickedColorName{region}_N"]], float
        )
        swatch[0, k] = np.nanmedian(rgb, 0) / 255
    swatches[group] = swatch[0]
    ax.imshow(swatch, aspect="auto")
    ax.set_xticks(range(4), ["body", "body", "lace", "lace"])
    ax.set_yticks([])
    ax.set_title(f"matched by people who saw {group}")
    ax.grid(False)
plt.tight_layout()
plt.show()
ratio = swatches["white/gold"] / swatches["blue/black"]  # red, green, blue
print("white/gold matches divided by blue/black ones, red green blue:")
print(f"  body {ratio[:2].mean(0).round(2)}, lace {ratio[2:].mean(0).round(2)}")
```

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-01.png" alt="Цвета, которые две группы людей подобрали к одной и той же фотографии. Слева выбор тех, кто видел платье сине-чёрным: синяя ткань и тёмное, почти чёрное кружево. Справа выбор тех, кто видел его бело-золотым: бледная сиреневатая ткань и охристое кружево" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>white/gold matches divided by blue/black ones, red green blue:
  body [1.79 1.55 1.1 ], lace [2.2  1.89 1.22]</code></pre>

Глядя на одни и те же пиксели, две группы выбрали разные цвета. Те, кто видел платье сине-чёрным, подобрали к ткани насыщенный синий, а к кружеву тёмно-коричневый. Те, кто видел его бело-золотым, выбрали для ткани бледный, чуть сиреневый белый, а для кружева охру.

Если поделить цвета второй группы на цвета первой, канал за каналом, бело-золотые окажутся светлее во всех каналах, но в синем разница меньше всего, словно из картинки убрали синеватый налёт.

Если увиденное зависит от догадки об освещении, намёк на освещение должен его сдвинуть. Ради этого и сделаны две переделанные фотографии. Свободные описания исследователи разобрали по группам только для исходного снимка, поэтому для всех трёх мы разберём их сами, простым правилом по ключевым словам, но сначала сверим это правило с разметкой исследователей.

```python
def classify(text):
    text = str(text).lower()
    white_gold = "white" in text or "gold" in text
    blue_black = "blue" in text and ("black" in text or "brown" in text)
    if white_gold and not blue_black:
        return "white/gold"
    if blue_black and not white_gold:
        return "blue/black"
    return "other"


def described(version):
    words = (
        dress[f"Answer.description1_{version}"].astype(str)
        + " "
        + dress[f"Answer.description2_{version}"].astype(str)
    )
    return words.map(classify)


both = dress["percept"].isin(["blue/black", "white/gold"])
agree = (described("N")[both] == dress.loc[both, "percept"]).mean()
print(
    f"the keyword rule agrees with the researchers on {agree:.1%} "
    "of the original descriptions"
)
table(
    pd.DataFrame(
        {
            version: described(code).value_counts(normalize=True).mul(100).round(1)
            for version, code in [
                ("original photo", "N"),
                ("cool light in the scene", "B"),
                ("warm light in the scene", "Y"),
            ]
        }
    ).T
)
```

<pre class="tfs-printed" markdown="0"><code>the keyword rule agrees with the researchers on 98.6% of the original descriptions</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">blue/black</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">other</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">white/gold</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.40</td></tr></tbody></table></div>

Правило согласно с исследователями в 98,6 % описаний исходного снимка, и этого довольно, чтобы применить его к переделанным. А там всё решает свет. Когда он в сцене холодный, 88,5 % тех же людей видят платье бело-золотым, а когда тёплый, 88,6 % видят его сине-чёрным.

Само платье от версии к версии не менялось, менялись только сведения о свете, а с ними и объём работы, которая ложится на ожидания. Исходный снимок таких сведений не даёт, каждый гадает, исходя из собственных ожиданий, и толпа раскалывается.

<div class="callout" markdown="1">
<p class="callout-label">Для психологов</p>

Правило по ключевым словам грубое. Описание считается бело-золотым, если в нём есть *white* или *gold* и нет *blue* вместе с *black* или *brown*. На исходном снимке правило сошлось с авторами в 98,6 % случаев, и эта проверка говорит, что здесь его достаточно. Для вопроса потоньше свободные ответы пришлось бы размечать вручную, как авторы и сделали.
</div>

## 3. Чем слабее данные, тем больше весит ожидание
{: id="3-weak-evidence-leans-on-the-prior"}

О том, что нас тянет к ожидаемому, психологи знают давно. Ещё в 1910 году Гарри Холлингворт заметил, что суждения о *«времени, весе, силе, яркости, размахе движения, длине, площади, величине углов все обнаруживают одну и ту же склонность тяготеть к средней величине»*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Hollingworth, H. L. (1910). The central tendency of judgment. Journal of Philosophy, Psychology and Scientific Methods, 7(17), 461–469.">3</a>]</sup>.

Столетие спустя Мехрдад Джазайери и Майкл Шадлен показали, что байесовский наблюдатель объясняет эту тягу в оценках промежутков времени, причём сразу и систематическую ошибку, и разброс ответов<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Jazayeri, M., &amp; Shadlen, M. N. (2010). Temporal context calibrates interval timing. Nature Neuroscience, 13(8), 1020–1026.">4</a>]</sup>.

У байесовской гипотезы есть количественное следствие: чем хуже данные, тем больше должно весить ожидание. Ян Сян, Томас Гребер, Бенджамин Энке и Сэмюэл Гершман проверили это на 300 участниках, каждый из которых 240 раз оценивал, сколько точек на экране<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Xiang, Y., Graeber, T., Enke, B., &amp; Gershman, S. J. (2021). Confidence and central tendency in perceptual judgment. Attention, Perception, &amp; Psychophysics, 83(7), 3024–3034.">5</a>]</sup>.

Априорное распределение в этот опыт встроено. У каждого блока из 40 показов было своё среднее число точек, от 30 до 50, и участникам называли его в начале блока, а картинки внутри блока отклонялись от этого среднего в пределах ±15.

Каждая картинка держалась на экране либо 100 мс, либо 2000 мс, вперемежку и в случайном порядке. Данные лежат в Confidence Database под лицензией CC0<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). The Confidence Database. Nature Human Behaviour, 4, 317–325. Data: OSF s46pr, CC0.">6</a>]</sup>.

```python
dots = pd.read_csv(fetch("https://osf.io/download/u6vbe/", "data_Xiang_2021.csv"))
dots = dots[
    (dots["Response"] >= 0) & (dots["Response"] <= 150)
].copy()  # a few typed answers are impossible
dots["offset"] = (
    dots["Stimulus"] - dots["AveStim"]
)  # how far the array was from the block's announced mean
dots["answer"] = dots["Response"] - dots["AveStim"]
print(f"{dots['Subj_idx'].nunique()} people, {len(dots):,} estimates")
SIGMA_PRIOR = dots["offset"].std()  # the spread of the arrays around the announced mean
print(f"prior spread {SIGMA_PRIOR:.2f} dots")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for duration, colour in [(100, COLORS["data"]), (2000, COLORS["dec"])]:
    g = dots[dots["Duration"] == duration]
    means = g.groupby("offset")["answer"].mean()
    slope, intercept = np.polyfit(g["offset"], g["answer"], 1)
    ax.plot(means.index, means.values, "o", color=colour, ms=4)
    ax.plot(
        [-15, 15],
        [intercept - 15 * slope, intercept + 15 * slope],
        color=colour,
        label=f"{duration} ms on screen, slope {slope:.2f}",
    )
ax.plot([-15, 15], [-15, 15], color=COLORS["line"], ls="--", label="perfect estimates")
ax.axhline(0, color=COLORS["att"], lw=0.8)
ax.set_xlabel("dots shown, relative to the block's mean")
ax.set_ylabel("dots reported, relative to the mean")
ax.legend()
ax.set_title("Short glimpses are pulled harder towards the mean")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>300 people, 71,384 estimates
prior spread 8.94 dots</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-02.png" alt="После короткого взгляда ответы сильнее тянет к среднему. По горизонтали отложено, насколько число точек на экране отличалось от среднего в блоке, а по вертикали отложено, насколько отличался от него ответ. Охристая линия для 100 мс идёт с наклоном 0,53, малиновая для 2000 мс с наклоном 0,74, а пунктир показывает безошибочные ответы" loading="lazy">

Обе линии положе диагонали, значит, ответы тянет к объявленному среднему, и после 100 мс тянет намного сильнее: наклон там 0,53, а после двух секунд 0,74.

При наклоне 0,53 каждые 10 лишних точек на экране прибавляют к ответу лишь около 5. К тому же в середине графика обе линии проходят немного ниже нуля. Люди занижают число точек, и с одного взгляда сильнее.

Правилом «чем короче взгляд, тем сильнее тянет» предсказания байесовского наблюдателя не исчерпываются. Наклон и есть вес $$w$$, а $$w$$ определяет шум измерения, $$\sigma_m = \sigma_p\sqrt{(1-w)/w}$$.

Этот шум, в свою очередь, определяет, насколько ответы должны разбрасываться вокруг линии: $$w\,\sigma_m$$. Значит, можно подогнать $$w$$ для каждого человека и для обеих длительностей, а потом сравнить разброс, который отсюда следует, с тем, что вышел на деле.

```python
rows = []
for (person, duration), g in dots.groupby(["Subj_idx", "Duration"]):
    w, c = np.polyfit(g["offset"], g["answer"], 1)
    residual = g["answer"] - (w * g["offset"] + c)
    rows.append({"person": person, "duration": duration, "w": w, "scatter": residual.std()})
fits = pd.DataFrame(rows)
fits = fits[
    (fits["w"] > 0.02) & (fits["w"] < 1)
].copy()  # weights outside (0, 1) have no Bayesian reading
fits["noise"] = SIGMA_PRIOR * np.sqrt((1 - fits["w"]) / fits["w"])
fits["predicted scatter"] = fits["w"] * fits["noise"]
table(
    fits.groupby("duration")[["w", "noise", "predicted scatter", "scatter"]]
    .median()
    .round(2)
)
paired = fits.pivot(index="person", columns="duration", values="w").dropna()
print(
    f"{(paired[100] < paired[2000]).mean():.0%} of {len(paired)} people "
    "lean harder on the mean at 100 ms"
)
for duration, g in fits.groupby("duration"):
    rho = spearmanr(g["w"], g["scatter"]).correlation
    print(
        f"{duration} ms: correlation between a person's weight and their scatter {rho:+.2f}"
    )
```

<pre class="tfs-printed" markdown="0"><code>93% of 274 people lean harder on the mean at 100 ms
100 ms: correlation between a person&#x27;s weight and their scatter +0.11
2000 ms: correlation between a person&#x27;s weight and their scatter +0.19</code></pre>

Направление эффекта сохраняется и у отдельных людей. Из 274 участников, у которых подгонка годится для обеих длительностей, 93 % после короткого взгляда сильнее опираются на среднее. С арифметикой дела обстоят хуже.

При 100 мс из медианного веса 0,52 следуют шум измерения 8,7 точки и разброс вокруг линии 4,4 точки, а настоящий разброс равен 6,3. При 2000 мс теория обещает 4,0, данные же дают 5,6. Люди шумят сильнее, чем предсказывает их тяга к среднему, и так оно и было бы, если бы часть шума добавлялась уже после вывода, пока человек набирает число.

Проверка на отдельных людях проваливается начисто. Чем сильнее шумит байесовский наблюдатель, тем больше он должен опираться на среднее, поэтому вес чувств и разброс должны быть связаны отрицательно, по крайней мере у тех, кто доверяет глазам больше, чем ожиданию, а после двух секунд таких большинство. Связь же в обоих случаях вышла слабая и положительная, +0,11 и +0,19.

Наблюдатель хорошо описывает среднего человека и почти не помогает узнать, кто опирается на ожидание больше других. Сян с коллегами нашли в тех же данных примету получше: уверенность, о которой участников спрашивали после каждого ответа, менялась вместе с тем, насколько сильно их тянуло к среднему.

## 4. Ожидание медленного движения
{: id="4-a-prior-for-slow-motion"}

Со скоростью случай чище. Здесь ожиданий никто не объявляет, так что взяться им неоткуда, кроме целой жизни, проведённой среди движущихся вещей.

В 2002 году Яир Вайс, Ээро Симончелли и Эдвард Адельсон предположили, что для зрительной системы *«медленные движения вероятнее быстрых»*, и показали, что одно это допущение объясняет длинный список иллюзий движения<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Weiss, Y., Simoncelli, E. P., &amp; Adelson, E. H. (2002). Motion illusions as optimal percepts. Nature Neuroscience, 5(6), 598–604.">7</a>]</sup>.

Самое известное его следствие такое: бледный узор с низким контрастом кажется медленнее яркого, хотя движутся они с одной скоростью. Данные слабее, и больше веса достаётся ожиданию, что всё движется медленно. Ровно это Питер Томпсон измерил ещё в 1982 году, правда, только для медленных движений ([Thompson, 1982](https://doi.org/10.1016/0042-6989(82)90153-5)).

Алан Стокер и Ээро Симончелли прошли то же рассуждение в обратную сторону и по поведению людей измерили само априорное распределение<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Stocker, A. A., &amp; Simoncelli, E. P. (2006). Noise characteristics and prior expectations in human visual speed perception. Nature Neuroscience, 9(4), 578–585.">8</a>]</sup>. Пять человек смотрели на два плывущих бок о бок узора разного контраста, эталонный и проверочный, и говорили, какой движется быстрее, всего 24 480 раз.

Исходные ответы лаборатория Стокера выложила на GitHub вместе с более поздней статьёй<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Zhang, L.-Q., &amp; Stocker, A. A. (2022). Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT. Journal of Neuroscience, 42(14), 2951–2962. Data: cpc-lab-stocker/SpeedPrior2021.">9</a>]</sup>. Лицензии у репозитория нет, поэтому ноутбук скачивает файлы и держит их при себе.

```python
STOCKER = "https://raw.githubusercontent.com/cpc-lab-stocker/Speed_Prior_2021/main"
SPEED = STOCKER + "/behavior/NN2006/"


def speed_trials(subject):
    mat = loadmat(fetch(SPEED + f"SUB{subject}.mat", f"speed_SUB{subject}.mat"))
    m = np.asarray(mat[[k for k in mat if not k.startswith("__")][0]], float)
    m = m if m.shape[0] == 11 else m.T
    t = pd.DataFrame(
        {"v_ref": m[0], "c_ref": m[1], "v_test": m[2], "c_test": m[3], "faster": m[8]}
    )
    return t[(t["v_ref"] > 0) & (t["v_test"] > 0) & np.isfinite(t).all(1)].reset_index(
        drop=True
    )


SUBJECTS = [
    1,
    2,
    4,
    5,
]  # subject 3 ran only two contrasts and is left out, as in Zhang and Stocker
speed = {s: speed_trials(s) for s in SUBJECTS}
print({s: len(t) for s, t in speed.items()}, "trials")
t = speed[1]
near = t[(t["c_ref"] == 0.5) & (np.abs(np.log(t["v_test"] / t["v_ref"])) < 0.15)]
table(
    near.groupby("c_test")["faster"]
    .mean()
    .rename("share 'test looked faster'")
    .to_frame()
    .round(3)
)
```

<pre class="tfs-printed" markdown="0"><code>{1: 5760, 2: 5759, 4: 5760, 5: 6240} trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share &#x27;test looked faster&#x27;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td></tr></tbody></table></div>

Эффект виден ещё до всякой модели. Возьмём первого участника, эталон с контрастом 0,5 и проверочный узор примерно той же скорости. При самом низком контрасте проверочный узор казался ему быстрее в 39 % случаев, при самом высоком в 51 %. Бледный узор выглядит медленнее.

Модель наблюдателя работает с логарифмом скорости, потому что в нём шум зрительной системы примерно постоянен. Узор с контрастом $$c$$ даёт шумное измерение с разбросом $$\sigma(c)$$, и чем ниже контраст, тем больше шум. Вблизи эталонной скорости логарифм априорного распределения похож на прямую с наклоном $$a$$, и если мозг ждёт медленного движения, то $$a < 0$$. Тогда каждая апостериорная оценка сдвигается на $$a\,\sigma(c)^2$$, и чем шумнее узор, тем сильнее она сползает к медленному. Вероятность, что проверочный узор покажется быстрее, равна

$$P(\text{быстрее}) = \Phi\!\left(\frac{\log v_t - \log v_r + a\,(\sigma_t^2 - \sigma_r^2)}{\sqrt{\sigma_t^2 + \sigma_r^2}}\right).$$

Для каждого человека методом максимального правдоподобия подберём свой уровень шума для каждого контраста и свой наклон априорного распределения для каждой эталонной скорости, а потом проинтегрируем наклоны и получим само распределение.

```python
def fit_speed(t):
    refs, contrasts = np.unique(t["v_ref"]), np.unique(np.r_[t["c_ref"], t["c_test"]])
    i_ref = np.searchsorted(refs, t["v_ref"])
    i_cr, i_ct = (
        np.searchsorted(contrasts, t["c_ref"]),
        np.searchsorted(contrasts, t["c_test"]),
    )
    shift = np.log(t["v_test"].to_numpy()) - np.log(t["v_ref"].to_numpy())
    faster = t["faster"].to_numpy()

    def nll(p):
        sigma, slope = np.exp(p[: len(contrasts)]), p[len(contrasts) :]
        st, sr = sigma[i_ct], sigma[i_cr]
        prob = norm.cdf((shift + slope[i_ref] * (st**2 - sr**2)) / np.sqrt(st**2 + sr**2))
        prob = np.clip(prob, 1e-4, 1 - 1e-4)
        return -(faster * np.log(prob) + (1 - faster) * np.log(1 - prob)).sum()

    start = np.r_[np.full(len(contrasts), np.log(0.3)), np.full(len(refs), -1.0)]
    p = minimize(nll, start, method="L-BFGS-B").x
    return refs, contrasts, np.exp(p[: len(contrasts)]), p[len(contrasts) :]


speed_fits = {s: fit_speed(t) for s, t in speed.items()}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for s, (refs, contrasts, sigma, slope) in speed_fits.items():
    axes[0].plot(contrasts, sigma, "o-", label=f"person {s}")
    log_v = np.log(refs)
    log_prior = np.concatenate(
        [[0], np.cumsum(np.diff(log_v) * (slope[1:] + slope[:-1]) / 2)]
    )
    axes[1].plot(refs, log_prior - log_prior.max(), "o-", label=f"person {s}")
axes[0].set_xscale("log")
axes[0].set_xlabel("contrast")
axes[0].set_ylabel("noise in log speed")
axes[0].set_title("Fainter patterns give noisier measurements")
axes[1].set_xscale("log")
axes[1].set_xlabel("speed, degrees per second")
axes[1].set_ylabel("log prior, relative")
axes[1].set_title("The prior recovered from the judgments")
axes[1].legend()
plt.tight_layout()
plt.show()
table(
    pd.DataFrame(
        {
            f"person {s}": pd.Series(slope, index=refs)
            for s, (refs, _, _, slope) in speed_fits.items()
        }
    )
    .rename_axis("reference speed")
    .round(2)
)
```

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-03.png" alt="Чем бледнее узор, тем больше шума в измерении. Слева показан шум в логарифме скорости у четырёх участников, и с ростом контраста он падает. Справа показан логарифм априорного распределения, восстановленный по их суждениям, и с ростом скорости он тоже убывает" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-6.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-9.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-7.33</td></tr></tbody></table></div>

У всех четверых подобранный шум в целом падает с ростом контраста, то есть бледный узор измеряется менее точно. Наклоны априорного распределения почти на всех скоростях отрицательны, поэтому и само восстановленное распределение с ростом скорости убывает. Зрительная система ждёт медленного движения.

У троих из четырёх наклон круче всего на самых малых скоростях, а дальше становится положе. Хвосты у такого распределения тяжелее гауссовых, о чём и сообщали Стокер с Симончелли. У участника под номером пять оно почти до самого конца падает всё круче.

Так учебники и объясняют, чем опасен туман: контраст низкий, движение кажется медленнее, и водители прибавляют скорость, сами того не замечая<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Snowden, R. J., Stimpson, N., &amp; Ruddle, R. A. (1998). Speed perception fogs up as visibility drops. Nature, 392, 450.">10</a>]</sup>. Дорога оказалась интереснее учебника.

Паоло Претто с коллегами посадили водителей за тренажёр и получили хрестоматийный эффект лишь при условии, что контраст падал одинаково на любом расстоянии, как бывает за запотевшим лобовым стеклом. Тогда водители ехали со скоростью 101 км/ч, а в ясную погоду 85.

В тумане, похожем на настоящий, где контраст падает с расстоянием, мир казался быстрее, и водители сбрасывали скорость до 71 км/ч<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Pretto, P., Bresciani, J.-P., Rainer, G., &amp; Bülthoff, H. H. (2012). Foggy perception slows us down. eLife, 1, e00031.">11</a>]</sup>. Ожидание в обоих случаях было одно и то же, изменилось лишь то, в каком виде пришли данные.

## 5. Два чувства, одна оценка
{: id="5-two-senses-one-estimate"}

Так же взвешиваются между собой и разные чувства. В 2002 году Марк Эрнст и Мартин Бэнкс попросили людей оценить высоту выступающего бруска, который они видели на стереоэкране и ощупывали большим и указательным пальцами с помощью роботов, создававших ощущение твёрдого предмета<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Ernst, M. O., &amp; Banks, M. S. (2002). Humans integrate visual and haptic information in a statistically optimal fashion. Nature, 415, 429–433.">12</a>]</sup>.

Хитрость состояла в противоречии, которого никто не заметил: высота бруска на вид и на ощупь не совпадала, и расхождение доходило до 6 мм. А чтобы менять надёжность зрения, к изображению подмешивали шум глубины, от 0 % до 200 % от тех 3 см, на которые брусок выступал вперёд.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/ru/cue-light.png" width="760" alt="Как складываются зрение и осязание, по Эрнсту и Бэнксу (2002). Зрение сообщает высоту бруска с некоторым шумом, осязание с шумом посильнее, а мозг берёт их среднее, взвешенное по точности. Общая оценка лежит между ними, ближе к более надёжному чувству, и разброс у неё меньше, чем у каждого чувства в отдельности" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/ru/cue-dark.png" width="760" alt="Как складываются зрение и осязание, по Эрнсту и Бэнксу (2002). Зрение сообщает высоту бруска с некоторым шумом, осязание с шумом посильнее, а мозг берёт их среднее, взвешенное по точности. Общая оценка лежит между ними, ближе к более надёжному чувству, и разброс у неё меньше, чем у каждого чувства в отдельности" loading="lazy">

Исходных данных авторы не выложили, но в статье приведены пороги, то есть наименьшие различия, заметные человеку, и по ним можно вычислить то самое предсказание, которое проверял опыт. У осязания порог составлял около 0,085 высоты бруска, а она равнялась 55 мм. У зрения порог рос с 0,04 высоты без шума до 0,2 при шуме 200 %. Пороги пропорциональны шуму $$\sigma$$, поэтому веса следуют из них напрямую.

```python
height = 55.0
touch = 0.085 * height
vision = np.linspace(0.04, 0.2, 4) * height  # the four noise levels, 0% to 200%
weight_vision = (1 / vision**2) / (1 / vision**2 + 1 / touch**2)
combined = np.sqrt(1 / (1 / vision**2 + 1 / touch**2))
table(
    pd.DataFrame(
        {
            "visual noise, %": [0, 67, 133, 200],
            "vision, mm": vision.round(1),
            "touch, mm": round(touch, 1),
            "weight on vision": weight_vision.round(2),
            "both senses, mm": combined.round(1),
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">visual noise, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vision, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">touch, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">weight on vision</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">both senses, mm</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">133</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.30</td></tr></tbody></table></div>

Когда зрению ничто не мешает, оптимальный наблюдатель отдаёт ему 82 % веса. При шуме 200 % зрению достаётся лишь 15 %, и главным становится осязание.

Общая оценка всегда по меньшей мере так же точна, как лучшее из двух чувств, а выигрыш больше всего там, где чувства примерно равны. При шуме 67 % они вдвоём снижают порог примерно с 5 мм до 3,5. Именно такую картину Эрнст и Бэнкс и измерили.

Чем больше становилось шума, тем меньше веса участники отдавали зрению, а пороги для обоих чувств вместе оказались близки к этим предсказаниям. Участников было четверо, и ни один не заметил, что глаза и пальцы сообщают ему разное.

## 6. Ожидания, взятые из мира, и одна загвоздка
{: id="6-priors-from-the-world-and-a-twist"}

Откуда мозгу взять свои ожидания? Очевидный ответ: из статистики мира, в котором он живёт. Проверим его на ориентации линий.

На фотографиях, хоть городских, хоть лесных, вертикальных и горизонтальных краёв больше, чем наклонных. Ана Гиршик, Майкл Лэнди и Ээро Симончелли показали, что в суждениях людей об ориентации скрыто априорное распределение, которое совпадает со статистикой ориентаций на фотографиях<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Girshick, A. R., Landy, M. S., &amp; Simoncelli, E. P. (2011). Cardinal rules: visual orientation perception reflects knowledge of environmental statistics. Nature Neuroscience, 14(7), 926–932.">13</a>]</sup>.

Эту статистику мы можем измерить сами на 24 тестовых фотографиях Kodak. На странице, где они лежат, сказано, что компания разрешила пользоваться ими без ограничений.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    image = Image.open(
        fetch(f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", f"kodim{n:02d}.png")
    )
    kodak.append(np.asarray(image.convert("L"), float) / 255)
counts = np.zeros(180)
for image in kodak:
    smooth = ndimage.gaussian_filter(image, 1.0)
    gx, gy = ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0)
    strength = np.hypot(gx, gy)
    angle = (
        np.degrees(np.arctan2(gy, gx)) + 90
    ) % 180  # the edge runs perpendicular to the gradient
    strong = strength > np.quantile(strength, 0.9)
    counts += np.histogram(
        angle[strong], bins=180, range=(0, 180), weights=strength[strong]
    )[0]
prior = ndimage.gaussian_filter1d(counts / counts.sum(), 4, mode="wrap")
prior /= prior.sum()
theta = np.arange(180) + 0.5
cardinal = np.abs(((theta + 45) % 90) - 45) < 10
print(
    f"{prior[cardinal].sum():.1%} of edge energy within 10° of vertical or horizontal, "
    "against "
    f"{cardinal.mean():.1%} if all orientations were equal"
)
```

<pre class="tfs-printed" markdown="0"><code>43.3% of edge energy within 10° of vertical or horizontal, against 22.2% if all orientations were equal</code></pre>

Простой байесовский наблюдатель с таким априорным распределением и шумными измерениями должен подтягивать каждую ориентацию к ближайшей горизонтали или вертикали, как число точек подтягивалось к своему среднему. Данные о людях говорят другое.

Когда человек видит одну полоску и потом воспроизводит её ориентацию, ошибки уводят его *прочь* от вертикали и горизонтали<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Taylor, R., &amp; Bays, P. M. (2018). Efficient coding in visual working memory accounts for stimulus-specific variations in recall. Journal of Neuroscience, 38(32), 7132–7142. Data: OSF 2ghms, GPL-3.0.">14</a>]</sup>. Мы возьмём данные Бейса (2014), которые Тейлор и Бейс выложили под лицензией GPL-3.0: восемь человек и около 1800 показов с одной полоской.

```python
bars = pd.read_csv(fetch("https://osf.io/download/xsuhz/", "Bays_2014_data.csv"))
bars = bars[bars["n_items"] == 1].copy()
bars["orientation"] = (
    np.degrees(bars["target"]) / 2 % 180
)  # angles are stored doubled, in radians
bars["error"] = np.degrees(np.angle(np.exp(1j * bars["error"]))) / 2
bins = np.arange(0, 181, 10)
human_bias = bars.groupby(pd.cut(bars["orientation"], bins), observed=False)["error"].mean()
print(f"{len(bars):,} trials, error spread {bars['error'].std():.1f}°")


def von_mises(d, kappa):  # for a 180°-periodic variable, d in degrees
    return np.exp(kappa * np.cos(np.radians(2 * d)))


OFFSETS = np.linspace(-90, 90, 361)[:-1]  # measurement noise, integrated on a grid


def observer_bias(efficient, kappa):
    """Mean error at each orientation of a Bayesian observer with the photographs' prior.

    efficient=False: noise is the same at every orientation. efficient=True: the
    observer spends its precision where orientations are common (Wei & Stocker, 2015),
    measuring in a space where the prior is flat."""
    sensory = np.cumsum(prior) * 180 if efficient else theta
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    out = []
    for t in theta:
        measured = np.interp(t, theta, sensory) + OFFSETS
        posterior = von_mises(sensory[None, :] - measured[:, None], kappa) * prior[None, :]
        estimate = np.degrees(np.angle((posterior * np.exp(2j * np.radians(theta))).sum(1)))
        error = np.degrees(np.angle(np.exp(1j * np.radians(estimate - 2 * t)))) / 2
        out.append((weights * error).sum())
    return np.array(out)


def noise_sd(kappa):  # the spread of a measurement, in degrees of orientation
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    return np.sqrt((weights * OFFSETS**2).sum())


# no fitting to the biases: the noise is set to match the spread of people's errors
KAPPA = min(np.arange(2, 20.5, 0.5), key=lambda k: abs(noise_sd(k) - bars["error"].std()))
print(
    f"measurement noise {noise_sd(KAPPA):.1f}° (kappa {KAPPA:g}), "
    f"people's errors spread {bars['error'].std():.1f}°"
)
plain, efficient = observer_bias(False, KAPPA), observer_bias(True, KAPPA)
centres = (bins[:-1] + bins[1:]) / 2
for name, model in [("plain observer", plain), ("efficient coding", efficient)]:
    predicted = np.interp(centres, theta, model)
    r = np.corrcoef(predicted, human_bias.values)[0, 1]
    slope = np.polyfit(predicted, human_bias.values, 1)[0]
    print(
        f"{name:17} correlation with people's biases {r:+.2f}, people = {slope:.2f} × model"
    )
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(theta, prior * 180, color=COLORS["att"])
axes[0].axhline(1, color=COLORS["line"], ls="--")
axes[0].set_xlabel("orientation, degrees (0 and 180 horizontal, 90 vertical)")
axes[0].set_ylabel("density relative to uniform")
axes[0].set_title("Edge orientations in 24 photographs")
centres = (bins[:-1] + bins[1:]) / 2
axes[1].plot(
    centres, human_bias.values, "o", color=COLORS["dec"], label="people (Bays, 2014)"
)
axes[1].plot(theta, plain, color=COLORS["muted"], ls="--", label="plain Bayesian observer")
axes[1].plot(
    theta, efficient, color=COLORS["enc"], label="efficient coding, the same prior"
)
axes[1].axhline(0, color=COLORS["line"], lw=0.8)
axes[1].set_xlabel("orientation shown, degrees")
axes[1].set_ylabel("mean error, degrees")
axes[1].set_title("Errors push away from vertical and horizontal")
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>1,798 trials, error spread 10.2°
measurement noise 10.2° (kappa 8.5), people&#x27;s errors spread 10.2°
plain observer    correlation with people&#x27;s biases -0.90, people = -1.44 × model
efficient coding  correlation with people&#x27;s biases +0.92, people = 1.11 × model</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-04.png" alt="Ориентации краёв на фотографиях и ошибки людей. Слева показано, насколько часто встречается каждая ориентация на 24 снимках, и пики стоят у горизонтали и вертикали. Справа показана средняя ошибка для каждой ориентации: точки, полученные от людей, ложатся вдоль бирюзовой кривой наблюдателя с экономным кодированием, а пунктир простого байесовского наблюдателя повторяет её вверх ногами" loading="lazy">

На этих фотографиях 43,3 % энергии краёв приходится на ориентации в пределах 10° от вертикали или горизонтали, а при одинаковой частоте всех ориентаций было бы 22 %. Самые частые края горизонтальные.

Простой байесовский наблюдатель делает то, что велит ему арифметика, и подтягивает каждую ориентацию к ближайшей горизонтали или вертикали. Сразу за горизонталью его ошибки отрицательны, перед самой вертикалью положительны. Люди ошибаются в обратную сторону.

Полоску, наклонённую на 15° от горизонтали, участники отклоняют от неё ещё примерно на 6°, а ту, что на 5° не дошла до вертикали, отводят назад ещё примерно на 4°. Корреляция между предсказаниями простого наблюдателя и систематическими ошибками людей равна −0,90.

Наивный читатель тут же объявил бы байесовский мозг опровергнутым. Но Сюэсинь Вэй и Алан Стокер показали в 2015 году, что он уцелеет, если априорное распределение определяет и сами измерения<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Wei, X.-X., &amp; Stocker, A. A. (2015). A Bayesian observer model constrained by efficient coding can explain &#x27;anti-Bayesian&#x27; percepts. Nature Neuroscience, 18(10), 1509–1517.">15</a>]</sup>.

Зрительная система, которая видит много вертикальных и горизонтальных краёв, отводит этим ориентациям больше нейронов и измеряет их тоньше. Этот принцип называется **экономным кодированием** (efficient coding, говорят и «эффективное кодирование»).

Шум тогда становится неравномерным. Рядом с горизонталью или вертикалью правдоподобие круто обрывается в её сторону и полого тянется в противоположную, поэтому апостериорное распределение отталкивается от пика априорного.

Дайте наблюдателю такое кодирование, оставьте ему то же априорное распределение с тех же фотографий, а уровень шума возьмите из одного только разброса человеческих ошибок, и его систематические ошибки сменят знак. Их корреляция с человеческими равна +0,92, и величина тоже выходит почти верной: у людей они в 1,11 раза больше, чем у модели.

<div class="callout" markdown="1">
<p class="callout-label">Для инженеров</p>

Априорное распределение нужно этому наблюдателю дважды: сначала, когда он измеряет, и потом, когда расшифровывает измеренное. Модель, которая усваивает статистику входа и в энкодере, и в декодере, может делать ошибки, на вид «антибайесовские», а по сути оптимальные.
</div>

## 7. Оптические иллюзии у людей и у машины
{: id="7-optical-illusions-in-people-and-in-a-machine"}

В ту же схему укладываются и классические оптические иллюзии. В иллюзии Понцо две равные линии лежат между сходящимися рельсами, и верхняя кажется длиннее. Ведь сходящиеся линии обычно означают глубину, а предмет, который стоит дальше и даёт такое же изображение, должен быть больше. Ожидание, взятое из геометрии мира и превосходное в коридоре, на плоской странице подводит.

Доминик Маковски с коллегами превратили десять таких иллюзий в игру<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., &amp; Chen, S. H. A. (2023). A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates. Scientific Reports, 13, 6594. Data: RealityBending/IllusionGameValidation.">16</a>]</sup>. Их библиотека Pyllusion для Python рисует любую из этих иллюзий с какой угодно силой, помогающую или сбивающую с толку, и с какой угодно настоящей разницей между фигурами<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., &amp; Chen, S. H. A. (2021). A parametric framework to generate visual illusions using Python. Perception, 50(11), 950–965.">17</a>]</sup>.

Люди как можно быстрее отвечали, какая линия длиннее или какой круг больше. Ответы 256 участников на каждую отдельную картинку лежат на GitHub без лицензии, поэтому ноутбук скачивает их и показывает только сводные числа.

```python
GAME = "https://raw.githubusercontent.com/RealityBending/IllusionGameValidation/main/data/"
game = pd.concat(
    [
        pd.read_csv(fetch(GAME + name, name))
        for name in ["study2_part1.csv", "study2_part2.csv"]
    ],
    ignore_index=True,
)
ILLUSIONS = ["Müller-Lyer", "Ponzo", "Ebbinghaus"]
game = game[game["Illusion_Type"].isin(ILLUSIONS)]
print(
    f"{game['Participant'].nunique()} people, {len(game):,} trials "
    f"on {len(ILLUSIONS)} illusions"
)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for name, colour in zip(ILLUSIONS, [COLORS["dec"], COLORS["data"], COLORS["att"]]):
    g = game[game["Illusion_Type"] == name]
    strength = g["Illusion_Strength"] / g["Illusion_Strength"].abs().max()
    errors = g.groupby(strength)["Error"].mean()
    ax.plot(errors.index, errors.values * 100, "o-", color=colour, label=name)
ax.axvline(0, color=COLORS["line"], lw=0.8)
ax.set_xlabel(
    "strength of the illusion (negative: it helps, positive: it misleads), scaled to ±1"
)
ax.set_ylabel("errors, %")
ax.set_title("People err more as the illusion misleads harder")
ax.legend()
plt.show()
extremes = game.assign(
    strength=game["Illusion_Strength"]
    / game.groupby("Illusion_Type")["Illusion_Strength"].transform(lambda v: v.abs().max())
)
table(
    extremes[extremes["strength"].isin([-1, 0, 1])]
    .pivot_table(index="Illusion_Type", columns="strength", values="Error")
    .mul(100)
    .round(1)
    .rename(columns={-1: "helps most", 0: "neutral", 1: "misleads most"})
)
```

<pre class="tfs-printed" markdown="0"><code>256 people, 98,088 trials on 3 illusions</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-05.png" alt="Чем сильнее обманывает иллюзия, тем чаще люди ошибаются. По горизонтали отложена сила иллюзии: слева от нуля она помогает, справа сбивает. По вертикали отложена доля ошибок. Слева все три линии держатся ниже 10 %, справа поднимаются, и на полной силе выше всех малиновая, иллюзия Мюллера-Лайера" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">helps most</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">neutral</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">misleads most</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.20</td></tr></tbody></table></div>

Когда контекст помогает, люди почти не ошибаются: на полной силе это случается в 3–5 % ответов. Когда он сбивает, доля ошибок растёт вместе с его силой и на полной силе доходит до 60 % на кругах Эббингауза, до 73 % на линиях Понцо и до 82 % на линиях Мюллера-Лайера, если усреднить по всем настоящим различиям.

Людей, которые верно судят о глубине и размере, обмануть можно, но обманываются они закономерно: чем настойчивее убеждает контекст, тем чаще они ему верят.

Есть ли такие же ожидания у машины, которая училась на миллиардах картинок? Те же изображения мы покажем Qwen2-VL-7B, открытой модели зрения и языка<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Источник 18: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv. Weights: Qwen/Qwen2-VL-7B-Instruct, Apache 2.0.">18</a>]</sup>, сжатой до 4 бит, чтобы она поместилась на T4.

О каждой картинке мы зададим тот же вопрос, на который отвечали люди, и посмотрим, насколько сильно модель склоняется к одному из двух ответов, то есть чему равна разность логитов у двух возможных первых слов. Возьмём четыре самых больших настоящих различия, при которых люди без иллюзии почти никогда не ошибались, и все пятнадцать значений силы.

```python
# the images the people saw: every strength, the four largest differences, both sides
FUNCS = {
    "Müller-Lyer": (pyllusion.MullerLyer, {}),
    "Ponzo": (pyllusion.Ponzo, {}),
    "Ebbinghaus": (pyllusion.Ebbinghaus, {"distance": 0.9}),
}  # Ebbinghaus as in the study's script
cells = game.groupby(
    ["Illusion_Type", "Illusion_Strength", "Illusion_Side", "Illusion_Difference"],
    as_index=False,
)["Error"].mean()
largest = cells.groupby("Illusion_Type")["Illusion_Difference"].transform(
    lambda d: d >= sorted(d.unique())[-4]
)
cells = cells[largest].reset_index(drop=True)
QUESTIONS = {
    "Müller-Lyer": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ponzo": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ebbinghaus": (
        "Which red circle is bigger, the left one or the right one? "
        "Answer with one word: left or right.",
        "left",
        "right",
    ),
}
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, name in zip(axes, ILLUSIONS):
    func, kwargs = FUNCS[name]
    ax.imshow(
        func(
            illusion_strength=cells.loc[
                cells["Illusion_Type"] == name, "Illusion_Strength"
            ].max(),
            difference=0,
            **kwargs,
        ).to_image(width=400, height=400)
    )
    ax.set_title(f"{name}, equal targets")
    ax.set_axis_off()
plt.tight_layout()
plt.show()

if device == "cuda":
    if importlib.util.find_spec("bitsandbytes") is None:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"]
        )
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2VLForConditionalGeneration,
    )

    VLM = "Qwen/Qwen2-VL-7B-Instruct"  # Apache-2.0; 4-bit weights fit a T4
    processor = AutoProcessor.from_pretrained(
        VLM, min_pixels=256 * 28 * 28, max_pixels=256 * 28 * 28
    )
    vlm = Qwen2VLForConditionalGeneration.from_pretrained(
        VLM,
        device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
    ).eval()

    @torch.no_grad()
    def leaning(image, question, first, second):
        """How much more the model wants to answer `first` than `second`, in logits."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        logits = vlm(**inputs).logits[0, -1].float()
        ids = [
            processor.tokenizer(w, add_special_tokens=False).input_ids[0]
            for w in (first, second)
        ]
        return (logits[ids[0]] - logits[ids[1]]).item()

    start = time.time()
    answers = []
    for row in cells.itertuples():
        func, kwargs = FUNCS[row.Illusion_Type]
        signed = (
            row.Illusion_Difference * row.Illusion_Side
        )  # > 0: the top line or the left circle is larger
        image = (
            func(illusion_strength=row.Illusion_Strength, difference=signed, **kwargs)
            .to_image(width=800, height=800)
            .convert("RGB")
        )
        answers.append(leaning(image, *QUESTIONS[row.Illusion_Type]))
    cells["leaning"] = answers
    print(f"{len(cells)} images in {time.time() - start:.0f} s")
    del vlm
    torch.cuda.empty_cache()
else:
    print("the vision language model needs a GPU; the rest of the lesson runs without one")
```

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-06.png" alt="Три иллюзии, в каждой из которых красные фигуры равны. Слева Мюллер-Лайер: две одинаковые линии, у верхней на концах наконечники стрел, у нижней оперение. В середине Понцо: две одинаковые линии между сходящимися чёрными. Справа Эббингауз: два одинаковых круга, один в кольце маленьких чёрных кругов, другой среди больших" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>192 images in 433 s</code></pre>

```python
if "leaning" in cells:
    cells["truth"] = np.sign(cells["Illusion_Difference"] * cells["Illusion_Side"])
    by_illusion = cells.groupby("Illusion_Type")["leaning"]
    print(
        "the model's mean leaning towards the first option:",
        by_illusion.mean().round(2).to_dict(),
    )
    # judge the model like a psychophysicist: subtract its response bias before scoring it
    cells["model correct"] = (
        np.sign(cells["leaning"] - by_illusion.transform("median")) == cells["truth"]
    )
    cells["people correct"] = 1 - cells["Error"]
    cells["context"] = np.select(
        [cells["Illusion_Strength"] < 0, cells["Illusion_Strength"] > 0],
        ["helps", "misleads"],
        "neutral",
    )
    compare = (
        cells[cells["context"] != "neutral"]
        .pivot_table(
            index="Illusion_Type",
            columns="context",
            values=["people correct", "model correct"],
        )
        .mul(100)
        .round(1)
    )
    display(table(compare))
    for name, g in cells.groupby("Illusion_Type"):
        rho = spearmanr(g["leaning"], g["truth"]).correlation
        print(
            f"{name:12} correlation of the model's leaning with the true answer {rho:+.2f}"
        )
```

<pre class="tfs-printed" markdown="0"><code>the model&#x27;s mean leaning towards the first option: {&#x27;Ebbinghaus&#x27;: 2.66, &#x27;Müller-Lyer&#x27;: 1.77, &#x27;Ponzo&#x27;: 1.41}</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;misleads&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;misleads&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">92.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.60</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>Ebbinghaus   correlation of the model&#x27;s leaning with the true answer +0.86
Müller-Lyer  correlation of the model&#x27;s leaning with the true answer +0.53
Ponzo        correlation of the model&#x27;s leaning with the true answer +0.09</code></pre>

Прежде чем сравнивать, скажем о двух вещах. Во-первых, у модели есть стойкая привычка называть тот ответ, который ей предложили первым. Что бы ни было на картинке, в среднем она склоняется к словам *top* («верхняя») и *left* («левый») на 1,4–2,7 логита.

Психофизик назвал бы это перекосом ответов (response bias) и вычел бы его, прежде чем ставить оценку. Так поступим и мы: будем смотреть, сильнее или слабее своей обычной, медианной склонности тянется модель к первому ответу.

Во-вторых, эта склонность всё-таки следует за истиной: на кругах Эббингауза тесно (корреляция +0,86), на линиях Мюллера-Лайера слабее (+0,53), а на линиях Понцо почти никак (+0,09).

При самых больших различиях люди правы в 97 % случаев, если контекст помогает, а если он сбивает, доля верных ответов падает и составляет от 61 % (Мюллер-Лайер) до 87 % (Эббингауз). Модель, у которой вычли её перекос, на кругах Эббингауза права в 93 % случаев, когда контекст помогает, и в 100 %, когда он сбивает. На линиях Мюллера-Лайера у неё выходит 39 % и 96 %, а на линиях Понцо 86 % и 11 %.

Контекст обманывает и модель, только иначе, чем людей. К иллюзии Эббингауза она невосприимчива. На иллюзию Мюллера-Лайера попадается задом наперёд: неверную линию выбирает главным образом тогда, когда стрелки на концах повёрнуты так, что людям они *помогают*.

А контекст Понцо, который при таких различиях обходится людям примерно в один ответ из семи, подчиняет себе ответы модели почти целиком, потому что самих линий она почти не разбирает. У модели есть собственные ожидания, и с человеческими они расходятся.

Недавний бенчмарк обнаружил тот же разрыв с другой стороны. Иллюзии подправили так, чтобы привычный ответ стал неверным, и пять больших моделей зрения и языка в 78 % случаев всё равно дали ответ, который знали из учебника<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Источник 19: Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). Vision language models are biased. arXiv.">19</a>]</sup>.

## 8. Слышать то, чего нет
{: id="8-hearing-what-isnt-there"}

В 2001 году Харальд Меркельбах и Винсент ван де Вен попросили 44 студента послушать белый шум и нажать кнопку, если они услышат *White Christmas* Бинга Кросби. Песня, сказали им, возможно, тихонько звучит под шумом. Она не прозвучала ни разу.

Кнопку хотя бы однажды нажали четырнадцать студентов, 32 % ([Merckelbach & van de Ven, 2001](https://doi.org/10.1016/S0005-7916(01)00029-5)). Сильное ожидание и слабые, шумные данные составляют, если верить байесовскому объяснению, готовый рецепт галлюцинации.

Альберт Пауэрс, Кристоф Матис и Филип Корлетт превратили рецепт в лабораторное задание<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Источник 20: Powers, A. R., Mathys, C., &amp; Corlett, P. R. (2017). Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors. Science, 357, 596–600.">20</a>]</sup>. Участники привыкают к тому, что вместе с шахматной доской на экране звучит тихий тон, громкость которого подстроена под их порог слышимости, а потом в части показов тон убирают.

Люди, которые слышат голоса в повседневной жизни, чаще сообщали о таких условно-рефлекторных галлюцинациях, каким бы ни был их диагноз. Мы возьмём большую онлайн-версию этого задания, которую Мартин, Фишер, Эккерт, Пауэрс и Штерцер выложили под лицензией CC BY 4.0: 447 человек, по 360 показов у каждого<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Источник 21: Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., &amp; Sterzer, P. (2026). Individual threat-relevance accelerates belief-updating in conditioned hallucinations. Scientific Reports, 16, 19557. Data: OSF srhqd, CC BY 4.0.">21</a>]</sup>.

```python
heard = pyreadr.read_r(
    fetch("https://osf.io/download/r2ytx/", "conditioned_hallucinations.rds")
)
heard = (
    list(heard.values())[0]
    .sort_values(["participant_id", "block_number", "trial_number"])
    .reset_index(drop=True)
)
heard["tone"] = (
    heard["quest_level"] > 0
)  # 0: no tone; 1, 2, 3: tones heard 25%, 50%, 75% of the time
print(f"{heard['participant_id'].nunique()} people, {len(heard):,} trials")
table(
    heard.groupby("quest_level")["response"]
    .mean()
    .rename("share answering 'yes, a tone'")
    .to_frame()
    .rename(index={0: "no tone", 1: "faint", 2: "medium", 3: "clear"})
    .round(3)
)
absent = heard[~heard["tone"]]
print(f"'yes' on trials without a tone: {absent['response'].mean():.1%}")
print(
    "confidence (1 to 5) in a 'yes' without a tone "
    f"{absent.loc[absent['response'] == 1, 'confidence'].mean():.2f}, with a tone "
    f"{heard.loc[heard['tone'] & (heard['response'] == 1), 'confidence'].mean():.2f}"
)
```

<pre class="tfs-printed" markdown="0"><code>447 people, 160,920 trials
&#x27;yes&#x27; on trials without a tone: 14.6%
confidence (1 to 5) in a &#x27;yes&#x27; without a tone 2.44, with a tone 3.32</code></pre>

На отчётливые тоны люди отвечают «да» в 86 % случаев, на самые тихие в 34 %. Но и там, где тона не было вовсе, они сказали «да» в 14,6 % показов. О фантомных тонах они сообщают с меньшей уверенностью, чем о настоящих, 2,44 против 3,32 по пятибалльной шкале, но всё-таки сообщают.

Из байесовского толкования следует, что фантомный тон вероятнее, когда человек только что слышал много тонов и ждёт следующего. Но одни люди вообще говорят «да» чаще других, и, чтобы не спутать одно с другим, мы сравним каждого с ним самим.

Для каждого показа без тона возьмём долю ответов «да» в предыдущих 15 показах того же человека, вычтем его собственное среднее и по этой разности рассортируем показы.

```python
heard["recent_yes"] = heard.groupby("participant_id", observed=True)["response"].transform(
    lambda r: r.astype(float).shift(1).rolling(15, min_periods=10).mean()
)
absent = heard[~heard["tone"]].dropna(subset=["recent_yes"]).copy()
absent["recent_vs_own"] = absent["recent_yes"] - absent.groupby(
    "participant_id", observed=True
)["recent_yes"].transform("mean")
absent["bin"] = pd.qcut(
    absent["recent_vs_own"], 5, labels=["much less", "less", "usual", "more", "much more"]
)
phantom = absent.groupby("bin", observed=True)["response"].mean() * 100
print(phantom.round(1).to_dict())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(phantom.index.astype(str), phantom.values, color=COLORS["dec"])
ax.set_xlabel("'yes' in the person's last 15 trials, compared with their own average")
ax.set_ylabel("'yes' on trials without a tone, %")
ax.set_title("Phantom tones follow recent experience")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;much less&#x27;: 11.1, &#x27;less&#x27;: 11.9, &#x27;usual&#x27;: 13.4, &#x27;more&#x27;: 15.6, &#x27;much more&#x27;: 21.0}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-07.png" alt="Фантомные тоны следуют за недавним опытом. По горизонтали отложена доля «да» в последних 15 показах по сравнению с собственным средним человека, от «намного меньше» до «намного больше», а по вертикали доля «да» в показах без тона. Столбцы растут слева направо, с 11,1 % до 21,0 %" loading="lazy">

Фантомные тоны следуют за недавним опытом. Если до этого человек слышал тоны намного реже обычного, он сообщал о несуществующем тоне в 11,1 % показов без звука, а если намного чаще, то в 21,0 %. Чем больше тонов человек слышал недавно, тем сильнее он ждёт следующего, и ожидание заполняет тишину.

<div class="callout" markdown="1">
<p class="callout-label">Для нейробиологов</p>

Мартин с коллегами подогнали к этим ответам иерархический гауссовский фильтр, модель из работы Пауэрса, и обнаружили, что в этой здоровой онлайн-выборке личностной тревожности и склонности к галлюцинациям сопутствовало *меньше* условно-рефлекторных галлюцинаций. Пауэрс с соавторами у людей, которые галлюцинируют ежедневно, нашли обратное. Сильными ожиданиями галлюцинации объясняют убедительно, но это лишь одно из объяснений: обзоры работ о психозе описывают и *ослабленные* ожидания на некоторых уровнях иерархии<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Источник 22: Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). The predictive coding account of psychosis. Biological Psychiatry, 84(9), 634–643.">22</a>, <a href="#ref-23" id="cite-23" data-ref="23" aria-label="Источник 23: Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., &amp; Powers, A. R. (2019). Hallucinations and strong priors. Trends in Cognitive Sciences, 23(2), 114–127.">23</a>]</sup>.
</div>

Сильные ожидания причастны и к одному частому и безобидному состоянию. Примерно у каждого пятого слабовидящего в возрасте от 40 лет бывает синдром Шарля Бонне: человек видит то, чего нет, нередко ярко и подробно, и знает, что этого нет<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Источник 24: Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., &amp; Singh, A. (2022). Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis. Annals of Eye Science, 7, 12.">24</a>]</sup>.

Если смотреть на зрение как на череду предсказаний, объяснение напрашивается: глаза сообщают мало, и собственным предсказаниям зрительной системы почти не перед кем отчитываться.

## 9. Сеть, которая галлюцинирует
{: id="9-a-network-that-hallucinates"}

Такому объяснению легче поверить, когда можно самому покрутить регулятор. В 1999 году Раджеш Рао и Дана Баллард предположили, что кора занимается **предсказывающим кодированием** (predictive coding): *«обратные связи от зрительной области более высокого порядка к области более низкого порядка несут предсказания активности нейронов нижнего уровня, тогда как прямые связи несут остаточные ошибки»*<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Источник 25: Rao, R. P. N., &amp; Ballard, D. H. (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. Nature Neuroscience, 2(1), 79–87.">25</a>]</sup>.

Восприятием в такой схеме служит состояние, в котором предсказания объясняют вход так хорошо, как только могут, а каждая ошибка предсказания получает вес по своей точности, совсем как два источника в разделе 1.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/ru/predictive-coding-light.png" width="760" alt="Сеть с предсказывающим кодированием из трёх уровней. Вверху стоит категория цифры, в середине скрытые причины, внизу пиксели. Каждый уровень посылает предсказание вниз, на соседний уровень, а вверх возвращается ошибка предсказания, то есть то, чего оно не объяснило. Равновесие задают две точности: насколько сеть доверяет входу и насколько собственному ожиданию. Если выкрутить точность ожидания вверх, сеть остановится на том, чего ждёт, что бы ни говорил вход" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/ru/predictive-coding-dark.png" width="760" alt="Сеть с предсказывающим кодированием из трёх уровней. Вверху стоит категория цифры, в середине скрытые причины, внизу пиксели. Каждый уровень посылает предсказание вниз, на соседний уровень, а вверх возвращается ошибка предсказания, то есть то, чего оно не объяснило. Равновесие задают две точности: насколько сеть доверяет входу и насколько собственному ожиданию. Если выкрутить точность ожидания вверх, сеть остановится на том, чего ждёт, что бы ни говорил вход" loading="lazy">

Построим такую сеть с нуля на рукописных цифрах. Уровней в ней три: сама цифра, 256 скрытых причин и 784 пикселя. Скрытые причины предсказывают пиксели через веса $$W_1$$, а цифра предсказывает скрытые причины через $$W_2$$. Восприятие минимизирует сумму квадратов ошибок предсказания, взвешенных по точности,

$$E = \frac{\pi_x}{2}\,\lVert x - W_1 \tanh(z)\rVert^2 + \frac{\pi_z}{2}\,\lVert z - W_2\,y\rVert^2$$

и делает это градиентными шагами по скрытым причинам $$z$$, а обучение понемногу подправляет веса, чтобы уменьшить ошибки, которые остались. Каждому обновлению нужны только ошибка и активность на двух концах связи, так что обратное распространение здесь ни к чему. Через $$\pi_x$$ обозначена точность чувств, через $$\pi_z$$ точность ожидания.

```python
def mnist(name, offset):
    raw = gzip.decompress(
        fetch(
            f"https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz", f"{name}.gz"
        ).read_bytes()
    )
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


images = mnist("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
labels = mnist("train-labels-idx1-ubyte", 8).long()
test_images = mnist("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
test_labels = mnist("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    images, labels = images[:6000], labels[:6000]
HIDDEN = 256
torch.manual_seed(SEED)
W1 = torch.randn(784, HIDDEN, device=device) * 0.01
b1 = torch.zeros(784, device=device)
W2 = torch.randn(HIDDEN, 10, device=device) * 0.01
b2 = torch.zeros(HIDDEN, device=device)


def settle(x, y, pi_x=1.0, pi_z=1.0, steps=40, rate=0.2, mask=None):
    """Perception: move the hidden causes z down the gradient of the prediction errors.

    The digit y is given; mask marks the pixels the network can see (1) or not (0)."""
    z = torch.zeros(len(x), HIDDEN, device=device)
    seen = 1.0 if mask is None else mask
    for _ in range(steps):
        error_x = (
            x - torch.tanh(z) @ W1.T - b1
        ) * seen  # what the prediction of the pixels missed
        error_z = z - (y @ W2.T + b2)  # how far the causes are from what the digit predicts
        z = z + rate / (pi_x + pi_z) * (
            pi_x * (error_x @ W1) * (1 - torch.tanh(z) ** 2) - pi_z * error_z
        )
    error_x = (x - torch.tanh(z) @ W1.T - b1) * seen
    error_z = z - (y @ W2.T + b2)
    energy = 0.5 * pi_x * (error_x**2).sum(1) + 0.5 * pi_z * (error_z**2).sum(1)
    return z, torch.tanh(z) @ W1.T + b1, error_x, error_z, energy


ONE_HOT = torch.eye(10, device=device)
start = time.time()
for _epoch in range(1 if SMOKE else 3):
    for batch in torch.randperm(len(images), device=device).split(256):
        x, y = images[batch], ONE_HOT[labels[batch]]
        z, _, error_x, error_z, _ = settle(x, y)
        W1 += 0.05 * error_x.T @ torch.tanh(z) / len(batch)  # local: error times activity
        b1 += 0.05 * error_x.mean(0)
        W2 += 0.05 * error_z.T @ y / len(batch)
        b2 += 0.05 * error_z.mean(0)
print(f"trained in {time.time() - start:.0f} s")


def perceive(x, pi_z=1.0, steps=200, mask=None):
    """Try every digit, settle, keep the one whose explanation leaves the least error."""
    n = len(x)
    xs, ys = x.repeat_interleave(10, 0), ONE_HOT.repeat(n, 1)
    masks = None if mask is None else mask.repeat_interleave(10, 0)
    _, seen, _, _, energy = settle(xs, ys, pi_z=pi_z, steps=steps, mask=masks)
    best = energy.view(n, 10).argmin(1)
    return best, seen.view(n, 10, 784)[torch.arange(n, device=device), best]


digit, _ = perceive(test_images[:2000])
print(
    "digits recognised by explaining them: "
    f"{(digit == test_labels[:2000]).float().mean():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>trained in 8 s
digits recognised by explaining them: 73.7%</code></pre>

После трёх проходов по 60 000 обучающих цифр, а на GPU это секунды, сеть узнаёт 73,7 % новых цифр, подыскивая каждой объяснение, при котором ошибки предсказания остаётся меньше всего. Классификатор, обученный обратным распространением, справляется куда лучше, верно отвечая почти в 99 % случаев, но нашу сеть классифицировать никто и не просил, её просили только объяснять.

Сначала посмотрим на полезную сторону сильных ожиданий. Спрячем нижнюю половину каждой цифры, назначим ей нулевую точность и дадим сети прийти в равновесие.

```python
shown = test_images[:10].clone()
mask = torch.ones_like(shown)
mask.view(-1, 28, 28)[:, 14:, :] = 0
digit, completed = perceive(shown * mask, mask=mask)
print(f"recognised from the top half: {(digit == test_labels[:10]).sum().item()} of 10")
fig, axes = plt.subplots(3, 10, figsize=(10, 3.3))
for j in range(10):
    for row, picture in enumerate([shown[j], (shown * mask)[j], completed[j]]):
        axes[row, j].imshow(picture.view(28, 28).clamp(0, 1).cpu(), cmap="gray")
        axes[row, j].set_axis_off()
for row, name in enumerate(["the digit", "what it sees", "what it perceives"]):
    axes[row, 0].set_title(name, loc="left", fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>recognised from the top half: 10 of 10</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-08.png" alt="Сеть дорисовывает скрытую половину цифры. В верхнем ряду десять цифр целиком, в среднем то, что досталось сети, то есть одни верхние половины, а в нижнем то, что она восприняла: недостающие половины появились, местами размытые" loading="lazy">

По одной верхней половине сеть узнаёт все десять цифр и дорисовывает недостающее, а там, где догадка ненадёжна, выходит размыто. У скрытых пикселей точность нулевая, и сеть заполняет их своим ожиданием, как и вы видите целую кошку, когда она сидит за забором.

Теперь другая сторона. Покажем сети гладкий случайный шум, пятна вроде тех, в которых люди видят лица и зверей, и будем шаг за шагом повышать точность её ожидания.

```python
rng = np.random.default_rng(SEED)
blotches = np.stack(
    [ndimage.gaussian_filter(rng.standard_normal((28, 28)), 2.0) for _ in range(300)]
)
blotches = (blotches - blotches.mean()) / blotches.std()
noise = (
    torch.from_numpy((0.13 + 0.35 * blotches).clip(0, 1).reshape(300, 784))
    .float()
    .to(device)
)
prototypes = torch.stack([torch.tanh(W2[:, c] + b2) @ W1.T + b1 for c in range(10)])


def similarity(a, b):
    return (
        F.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True), dim=1)
        .mean()
        .item()
    )


LEVELS = [0.03, 0.3, 1, 3, 10, 30]
dial, seen_at = [], {}
for pi_z in LEVELS:
    digit, seen = perceive(noise, pi_z=pi_z)
    seen_at[pi_z] = seen
    dial.append(
        {
            "precision of the expectation": pi_z,
            "like the input": similarity(seen, noise),
            "like a digit's prototype": similarity(seen, prototypes[digit]),
            "digits seen": np.bincount(digit.cpu().numpy(), minlength=10).tolist(),
        }
    )
dial = pd.DataFrame(dial)
display(table(dial.round(3)))

fig, axes = plt.subplots(len(LEVELS) + 1, 8, figsize=(8, 8.4))
for j in range(8):
    axes[0, j].imshow(noise[j].view(28, 28).cpu(), cmap="gray")
for r, pi_z in enumerate(LEVELS, 1):
    for j in range(8):
        axes[r, j].imshow(seen_at[pi_z][j].view(28, 28).clamp(0, 1).cpu(), cmap="gray")
    axes[r, 0].set_title(f"precision {pi_z:g}", loc="left", fontsize=9)
for ax in axes.ravel():
    ax.set_axis_off()
axes[0, 0].set_title("the noise", loc="left", fontsize=9)
fig.suptitle("The same noise, perceived with stronger and stronger expectations", y=1.0)
plt.tight_layout()
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">precision of the expectation</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like the input</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like a digit&#x27;s prototype</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">digits seen</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[41, 34, 27, 39, 24, 21, 32, 28, 23, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[34, 35, 27, 23, 17, 38, 32, 29, 34, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14, 64, 24, 12, 12, 70, 21, 34, 1, 48]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[10, 9, 36, 12, 35, 145, 9, 26, 4, 14]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 20, 34, 12, 42, 139, 8, 22, 4, 10]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 29, 35, 9, 49, 131, 9, 23, 2, 4]</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/cog/03/ru/output-09.png" alt="Один и тот же шум, воспринятый при всё более сильных ожиданиях. В верхнем ряду восемь картинок с размытыми пятнами, под ним шесть рядов того, что воспринимает сеть, пока точность ожидания растёт от 0,03 до 30. В нижнем ряду вместо пятен уже цифры 5, 7, 5, 5, 6, 7, 2 и 4" loading="lazy">

При низкой точности сеть воспринимает шум как шум: увиденное больше похоже на вход (сходство 0,56), чем на прототип какой-нибудь цифры (0,24).

Чем выше точность ожидания, тем меньше в увиденном остаётся от входа и тем больше в нём от прототипа, и при точности 30 сходство с прототипом цифры равно 0,98, а со входом всего 0,13.

Каждое пятно превращается в определённую цифру, причём разные пятна в разные: здесь получились 5, 7, 6, 2 и 4. На входе ничего не изменилось. Изменилось только равновесие между тем, чего сеть ждёт, и тем, что ей сообщают.

Это арифметика из раздела 1, пересаженная в сеть, и нечто похожее Чжаоян Пан с коллегами увидели в глубокой сети с предсказывающим кодированием: стоит прибавить вес обратной связи, и сеть видит края иллюзорного квадрата Канижи, а если связь отключить, квадрат исчезает<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Источник 26: Pang, Z., O&#x27;May, C. B., Choksi, B., &amp; VanRullen, R. (2021). Predictive coding feedback results in perceived illusory contours in a recurrent neural network. Neural Networks, 144, 164–175.">26</a>]</sup>.

Дэвид Райхерт, Пегги Серьес и Амос Сторки предложили тот же механизм для синдрома Шарля Бонне: порождающая модель, у которой угасает вход, сама прибавляет себе усиление и начинает производить образы<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Источник 27: Reichert, D. P., Seriès, P., &amp; Storkey, A. J. (2013). Charles Bonnet syndrome: evidence for a generative model in the cortex? PLoS Computational Biology, 9(7), e1003134.">27</a>]</sup>.

## Что этот урок добавляет к карте ума
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Мы проверяли утверждение, что восприятие и есть байесовский вывод. Мозг складывает то, чего ждёт, с тем, что сообщают чувства, и каждому источнику даёт вес по его надёжности, а иллюзии и галлюцинации получаются из того же сложения в крайних случаях.

Доводов в его пользу набралось много. Стоит намекнуть на освещение, и девять человек из десяти видят платье в тех цветах, которые из него следуют. Чем слабее данные, тем сильнее оценки опираются на ожидание, и так вышло у 93 % участников, к которым удалось подогнать модель.

По суждениям о скорости можно восстановить ожидание медленного движения, а зрение и осязание мозг взвешивает по их надёжности. Фантомные тоны следуют за тем, чего человек в последнее время ждал. И сеть, построенная на той же арифметике, дорисовывает скрытое от неё, а при слишком сильных ожиданиях галлюцинирует.

Доводы против вполне конкретны. Наблюдатель, который подходит среднему человеку, мало что говорит об отдельных людях: те, кто шумит сильнее, на ожидание сильнее не опираются. С ориентацией простой наблюдатель ошибается в обратную сторону, и спасает его только экономное кодирование.

Сильными ожиданиями галлюцинации объясняются хорошо, но это объяснение не единственное: обзоры находят при психозе и ослабленные ожидания. Байесовскую историю можно задним числом подогнать почти под любой результат, и слабости в этом столько же, сколько силы.

Поэтому в счёт идут те проверки, где числа получаются раньше всякой подгонки, как здесь с ошибками в ориентации, которые предсказаны по 24 фотографиям и разбросу человеческих ошибок.

Сегодняшний ИИ получает здесь отметку *отчасти*. Порождающие модели достраивают вход почти так же, как наша сеть, и их галлюцинации похожи на ожидания, которым дали слишком много веса. Но модель зрения и языка, которую мы проверили, сопоставляет картинку со своими ожиданиями совсем не по-человечески: одной иллюзии она не заметила, на другую попалась задом наперёд, а третья захлестнула её с головой.

<div class="callout" markdown="1">
<p class="callout-label">Для философов</p>

Гельмгольц назвал восприятие умозаключением, а правило Байеса сделало это умозаключение точным. И заодно неуютным: если увиденное отчасти состоит из ожиданий, двое могут смотреть на одну фотографию и оба видеть верно, просто ожидания у них разные. Платье это показало, а по его холодной и тёплой версиям видно, как одна-единственная подсказка об освещении может вернуть людей к согласию.
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/ru/mind-map-light.png" width="760" alt="Карта ума после третьего урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены три: «язык в коре» и «восприятие как вывод» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/ru/mind-map-dark.png" width="760" alt="Карта ума после третьего урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены три: «язык в коре» и «восприятие как вывод» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">

В следующем уроке мы пойдём за зрительным сигналом дальше в глубь мозга, к вентральному пути, который узнаёт предметы, и спросим, какая из сегодняшних моделей зрения похожа на него больше всех.

## Источники
{: id="references"}

1. {:#ref-1} Lafer-Sousa, R., Hermann, K. L., & Conway, B. R. (2015). [Striking individual differences in color perception uncovered by 'the dress' photograph](https://doi.org/10.1016/j.cub.2015.04.053). *Current Biology*, 25(13), R545–R546. Данные: [rlaferso/-TheDress](https://github.com/rlaferso/-TheDress), MIT. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Wallisch, P. (2017). [Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain](https://doi.org/10.1167/17.4.5). *Journal of Vision*, 17(4), 5. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Hollingworth, H. L. (1910). [The central tendency of judgment](https://doi.org/10.2307/2012819). *Journal of Philosophy, Psychology and Scientific Methods*, 7(17), 461–469. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Jazayeri, M., & Shadlen, M. N. (2010). [Temporal context calibrates interval timing](https://doi.org/10.1038/nn.2590). *Nature Neuroscience*, 13(8), 1020–1026. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Xiang, Y., Graeber, T., Enke, B., & Gershman, S. J. (2021). [Confidence and central tendency in perceptual judgment](https://doi.org/10.3758/s13414-021-02300-6). *Attention, Perception, & Psychophysics*, 83(7), 3024–3034. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). [The Confidence Database](https://doi.org/10.1038/s41562-019-0813-1). *Nature Human Behaviour*, 4, 317–325. Данные: [OSF s46pr](https://osf.io/s46pr/), CC0. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Weiss, Y., Simoncelli, E. P., & Adelson, E. H. (2002). [Motion illusions as optimal percepts](https://doi.org/10.1038/nn858). *Nature Neuroscience*, 5(6), 598–604. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Stocker, A. A., & Simoncelli, E. P. (2006). [Noise characteristics and prior expectations in human visual speed perception](https://doi.org/10.1038/nn1669). *Nature Neuroscience*, 9(4), 578–585. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Zhang, L.-Q., & Stocker, A. A. (2022). [Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT](https://doi.org/10.1523/JNEUROSCI.1920-21.2022). *Journal of Neuroscience*, 42(14), 2951–2962. Данные: [cpc-lab-stocker/Speed_Prior_2021](https://github.com/cpc-lab-stocker/Speed_Prior_2021). <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Snowden, R. J., Stimpson, N., & Ruddle, R. A. (1998). [Speed perception fogs up as visibility drops](https://doi.org/10.1038/33049). *Nature*, 392, 450. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Pretto, P., Bresciani, J.-P., Rainer, G., & Bülthoff, H. H. (2012). [Foggy perception slows us down](https://doi.org/10.7554/eLife.00031). *eLife*, 1, e00031. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Ernst, M. O., & Banks, M. S. (2002). [Humans integrate visual and haptic information in a statistically optimal fashion](https://doi.org/10.1038/415429a). *Nature*, 415, 429–433. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Girshick, A. R., Landy, M. S., & Simoncelli, E. P. (2011). [Cardinal rules: visual orientation perception reflects knowledge of environmental statistics](https://doi.org/10.1038/nn.2831). *Nature Neuroscience*, 14(7), 926–932. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Taylor, R., & Bays, P. M. (2018). [Efficient coding in visual working memory accounts for stimulus-specific variations in recall](https://doi.org/10.1523/JNEUROSCI.1018-18.2018). *Journal of Neuroscience*, 38(32), 7132–7142. Данные: [OSF 2ghms](https://osf.io/2ghms/), GPL-3.0. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Wei, X.-X., & Stocker, A. A. (2015). [A Bayesian observer model constrained by efficient coding can explain 'anti-Bayesian' percepts](https://doi.org/10.1038/nn.4105). *Nature Neuroscience*, 18(10), 1509–1517. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., & Chen, S. H. A. (2023). [A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates](https://doi.org/10.1038/s41598-023-33148-5). *Scientific Reports*, 13, 6594. Данные: [RealityBending/IllusionGameValidation](https://github.com/RealityBending/IllusionGameValidation). <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., & Chen, S. H. A. (2021). [A parametric framework to generate visual illusions using Python](https://doi.org/10.1177/03010066211057347). *Perception*, 50(11), 950–965. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. Веса: [Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct), Apache 2.0. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). [Vision language models are biased](https://arxiv.org/abs/2505.23941). *arXiv*. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Powers, A. R., Mathys, C., & Corlett, P. R. (2017). [Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors](https://doi.org/10.1126/science.aan3458). *Science*, 357, 596–600. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., & Sterzer, P. (2026). [Individual threat-relevance accelerates belief-updating in conditioned hallucinations](https://doi.org/10.1038/s41598-026-52299-9). *Scientific Reports*, 16, 19557. Данные: [OSF srhqd](https://osf.io/srhqd/), CC BY 4.0. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). [The predictive coding account of psychosis](https://doi.org/10.1016/j.biopsych.2018.05.015). *Biological Psychiatry*, 84(9), 634–643. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., & Powers, A. R. (2019). [Hallucinations and strong priors](https://doi.org/10.1016/j.tics.2018.12.001). *Trends in Cognitive Sciences*, 23(2), 114–127. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., & Singh, A. (2022). [Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis](https://doi.org/10.21037/aes-21-37). *Annals of Eye Science*, 7, 12. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Rao, R. P. N., & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580). *Nature Neuroscience*, 2(1), 79–87. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Pang, Z., O'May, C. B., Choksi, B., & VanRullen, R. (2021). [Predictive coding feedback results in perceived illusory contours in a recurrent neural network](https://doi.org/10.1016/j.neunet.2021.08.024). *Neural Networks*, 144, 164–175. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Reichert, D. P., Seriès, P., & Storkey, A. J. (2013). [Charles Bonnet syndrome: evidence for a generative model in the cortex?](https://doi.org/10.1371/journal.pcbi.1003134) *PLoS Computational Biology*, 9(7), e1003134. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Lafer-Sousa, R., & Conway, B. R. (2017). [#TheDress: categorical perception of an ambiguous color image](https://doi.org/10.1167/17.12.25). *Journal of Vision*, 17(12), 25.
29. {:#ref-29} von Helmholtz, H. (1925). [*Treatise on Physiological Optics*, vol. III](https://archive.org/details/helmholtzstreati0003jame), пер. J. P. C. Southall с 3-го немецкого издания (1910). Optical Society of America. Первое издание вышло в 1867 году.
30. {:#ref-30} Knill, D. C., & Pouget, A. (2004). [The Bayesian brain: the role of uncertainty in neural coding and computation](https://doi.org/10.1016/j.tins.2004.10.007). *Trends in Neurosciences*, 27(12), 712–719.
31. {:#ref-31} Kersten, D., Mamassian, P., & Yuille, A. (2004). [Object perception as Bayesian inference](https://doi.org/10.1146/annurev.psych.55.090902.142005). *Annual Review of Psychology*, 55, 271–304.
32. {:#ref-32} Thompson, P. (1982). [Perceived rate of movement depends on contrast](https://doi.org/10.1016/0042-6989(82)90153-5). *Vision Research*, 22(3), 377–380.
33. {:#ref-33} Bays, P. M. (2014). [Noise in neural populations accounts for errors in working memory](https://doi.org/10.1523/JNEUROSCI.3204-13.2014). *Journal of Neuroscience*, 34(10), 3632–3645.
34. {:#ref-34} Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of 'hallucinatory experiences' in undergraduate students](https://doi.org/10.1016/S0005-7916(01)00029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144.
35. {:#ref-35} Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience*, 11, 127–138.
36. {:#ref-36} LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791). *Proceedings of the IEEE*, 86(11), 2278–2324.
{: .tfs-refs}

{% endraw %}
