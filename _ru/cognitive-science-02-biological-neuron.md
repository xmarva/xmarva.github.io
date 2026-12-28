---
layout: post
lang: ru
permalink: /ru/blog/2026/cognitive-science-02-biological-neuron/
title: "Один живой нейрон стоит целой нейросети"
date: 2026-12-23 09:02:00
description: "Биологический нейрон рядом с искусственным, на Python. Клетка человека, сеть из семи слоёв вместо нейрона коры, случайная обратная связь и правило Хебба"
tags: [cognitive-science, neuroscience, neurons, dendrites, nmda, integrate-and-fire, temporal-convolutional-network, backpropagation, feedback-alignment, hebbian-learning, sparse-coding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/02/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/02/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Вычислительная когнитивная наука</strong> · урок 2 из 21 · <a href="/teaching/computational-cognitive-science/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-02-a-neuron-as-a-deep-network">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c02_biological_neuron.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">код на GitHub</a></p>

В 2021 году трое нейробиологов из Иерусалима, Давид Бениагуев, Идан Сегев и Майкл Лондон, попробовали заменить одну-единственную клетку мозга искусственной нейросетью. Клетка, правда, и сама жила в компьютере. Это была подробная модель пирамидного нейрона из коры крысы, построенная по множеству записей настоящих клеток.

Она получала спайки, короткие электрические импульсы, через 1278 синапсов и отвечала собственными спайками. Спрашивалось, какой величины должна быть сеть, чтобы миллисекунда за миллисекундой отвечать то же самое.

Понадобилось семь слоёв. Временна́я свёрточная сеть со 128 каналами в каждом слое воспроизвела спайки и потенциал клетки с точностью до миллисекунды. Тогда авторы отключили в дендритах, ветвистых отростках модельной клетки, всего один вид рецепторов, NMDA-рецепторы, и хватило сети с одним скрытым слоем<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

Любая искусственная сеть, с которой вы имели дело, от перцептрона до GPT, сложена главным образом из одинаковых деталей. Деталь нехитрая: входы умножаются на веса, складываются в одном месте, и сумма проходит через порог.

В 1943 году Уоррен Мак-Каллок и Уолтер Питтс предложили её как модель нервной клетки. Иерусалимский опыт говорит, что настоящая клетка трудится за целую стопку таких деталей, и указывает, какая её часть за это отвечает.

В этом уроке мы разберём оба нейрона на части. Сначала подгоним хрестоматийную модель к настоящей клетке человека и увидим, на чём она промахивается.

Потом заглянем внутрь клетки, посчитанной на компьютере, посмотрим, как в её ветвях вспыхивают NMDA-спайки, перенесём иерусалимскую сеть в PyTorch и измерим, что даёт ей глубина. После этого займёмся второй половиной аналогии, обучением.

Обратное распространение ошибки вручает каждому синапсу точную долю его вины. Проводки, которая могла бы эту долю доставить, в мозге пока никто не нашёл. Но два правила подешевле, случайная обратная связь и правило Хебба, всё-таки чему-то учат, и мы увидим, далеко ли можно уйти с каждым.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Искусственный нейрон складывает свои входы в одной точке, а нейрон коры вычисляет прямо в дендритах. Хрестоматийная модель «интегрировать и сработать» выдаёт спайки в 7–15 раз чаще настоящего нейрона человека, пока ей не добавят ток адаптации.

Чтобы миллисекунда за миллисекундой повторять пирамидную клетку коры, посчитанную на компьютере, нужна временна́я свёрточная сеть из семи слоёв: NMDA-рецепторы делают ветви клетки нелинейными. Без них почти так же хорошо справляется один скрытый слой.

Выполнить обратное распространение в том виде, в каком оно записано, мозг не может. Но сеть со случайной обратной связью учится почти так же хорошо, а правила Хебба сами отыскивают структуру в фотографиях.

<div class="stats">
<div class="stat"><span class="stat-value">0,9917</span><span class="stat-label">AUC сети из семи слоёв, которая миллисекунда за миллисекундой подменяет собой один нейрон коры</span></div>
<div class="stat"><span class="stat-value">5 слоёв</span><span class="stat-label">понадобилось, чтобы на клетке с NMDA-рецепторами ошибка стала такой, какую без них даёт один слой</span></div>
<div class="stat"><span class="stat-value">85,7 %</span><span class="stat-label">точность на Fashion-MNIST со случайной обратной связью, а у обратного распространения она 86,6 %</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/hero-light.png" width="760" alt="Один нейрон и глубокая сеть, которая его копирует. Слева пирамидная клетка пятого слоя коры, посчитанная на компьютере, и точками отмечен каждый третий из 639 сегментов её дендритов. Каждый сегмент получает один возбуждающий и один тормозный синапс, всего 1278 входов. Справа временная свёрточная сеть, которую Бениагуев, Сегев и Лондон научили повторять эту клетку: семь слоёв по 128 каналов смотрят на 153 миллисекунды назад и каждую миллисекунду предсказывают потенциал сомы и спайки" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/hero-dark.png" width="760" alt="Один нейрон и глубокая сеть, которая его копирует. Слева пирамидная клетка пятого слоя коры, посчитанная на компьютере, и точками отмечен каждый третий из 639 сегментов её дендритов. Каждый сегмент получает один возбуждающий и один тормозный синапс, всего 1278 входов. Справа временная свёрточная сеть, которую Бениагуев, Сегев и Лондон научили повторять эту клетку: семь слоёв по 128 каналов смотрят на 153 миллисекунды назад и каждую миллисекунду предсказывают потенциал сомы и спайки" loading="lazy">

**Что мы сделаем**

1. Скачаем из Allen Cell Types Database нейрон человека, его форму и его спайки, и с нуля подгоним к нему модель «интегрировать и сработать» с утечкой.
2. Откроем подробную симуляцию пирамидной клетки коры и посмотрим, как в её дендритах вспыхивают NMDA-спайки.
3. Подберём линейную модель дендритного дерева и проверим, далеко ли уйдёт взвешенная сумма входов.
4. Напишем на PyTorch временну́ю свёрточную сеть Бениагуева, Сегева и Лондона, загрузим в неё обученные авторами веса и получим ту же точность, что и в статье.
5. Сравним 174 сети, которые авторы обучили на клетках с NMDA-рецепторами и без них, и обучим две свои.
6. Обучим одну и ту же сеть обратным распространением, выравниванием по обратной связи и прямым выравниванием и увидим, как её прямые веса поворачиваются навстречу случайной обратной связи.
7. Поручим правилам Хебба найти главные компоненты фотографий, а разреженному кодированию — рецептивные поля, похожие на те, что есть в зрительной коре.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а данные симуляции к тамошнему ноутбуку уже подключены.

В Colab выберите *Runtime → Change runtime type → T4 GPU* и добавьте свой токен Kaggle API в секреты `KAGGLE_USERNAME` и `KAGGLE_KEY`. Нужные файлы ноутбук скачает сам: около 2,5 ГБ в сжатом виде, 6 ГБ на диске. На T4 весь урок считается минут 15.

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
import gzip
import json
import os
import pickle
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import h5py
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score, roc_curve

SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c02"
DATA.mkdir(parents=True, exist_ok=True)
for name in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:  # Colab and laptops: kagglehub reads these
    if env.secret(name):
        os.environ[name] = env.secret(name)
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Два нейрона, живой и придуманный
{: id="1-a-biological-neuron-and-an-artificial-neuron"}

Искусственный нейрон — это взвешенная сумма и порог. В 1943 году Мак-Каллок и Питтс описали его как логическую модель нервной клетки и обосновали это так: «поскольку нервная активность подчиняется принципу „всё или ничего“, нервные события и отношения между ними можно описать средствами логики высказываний»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5(4), 115–133.">2</a>]</sup>.

Учиться эти элементы не умели: одно из пяти допущений авторов гласило, что «строение сети со временем не меняется». В 1958 году Фрэнк Розенблатт сделал веса обучаемыми. Замените ещё жёсткий порог гладкой функцией, и получится тот самый элемент, которым заполнены все слои современных сетей.

Биологический нейрон — живая клетка, и притом довольно странная. Инженерам для этого урока хватит самого малого запаса анатомии. Входные сигналы нейрон получает через **синапсы**, точки контакта, где отросток другой клетки, её аксон, выделяет химический передатчик, медиатор.

Большинство синапсов сидит на **дендритах**, ветвистом дереве, которое растёт из тела клетки, **сомы**. Каждый входной сигнал слегка сдвигает напряжение на мембране, её *потенциал*: возбуждающий синапс толкает его вверх, а тормозный вниз.

Стоит потенциалу возле сомы перейти порог, и клетка выдаёт **потенциал действия**, он же спайк. Это импульс примерно в сотню милливольт и длиной около миллисекунды, который убегает по **аксону** к следующим клеткам. Спайк либо есть, либо его нет, поэтому все сведения заключены в том, когда спайки случаются и как часто.

Машинное обучение знает нейрон точечный, и дендриты в нём всего лишь провода: по ним входы стекаются в одну точку и там складываются. Настоящие дендриты куда деятельнее. Возбуждающие синапсы коры выделяют глутамат, а он открывает рецепторы двух видов.

**AMPA**-рецепторы пропускают ток сразу, при любом потенциале. У **NMDA**-рецептора в поре сидит ион магния, и место он освобождает, лишь когда мембрана вокруг уже деполяризована, то есть её потенциал поднялся ближе к нулю<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Jahr, C. E., &amp; Stevens, C. F. (1990). Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics. Journal of Neuroscience, 10(9), 3178–3182.">3</a>]</sup>.

NMDA-рецептор пропускает ток при двух условиях сразу: пришёл его собственный глутамат *и* мембрана по соседству уже возбуждена. По сути, два сигнала перемножаются в одной точке мембраны.

Когда на тонкой ветке бок о бок срабатывает достаточно синапсов, в ней загорается местный **NMDA-спайк**, плато длиной в десятки миллисекунд, и ему всё равно, отзовётся ли сома<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Schiller, J., Major, G., Koester, H. J., &amp; Schiller, Y. (2000). NMDA spikes in basal dendrites of cortical pyramidal neurons. Nature, 404, 285–289.">4</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/point-vs-cell-light.png" width="760" alt="Нейрон нейросети умещается в точку, а нейрон коры разросся в целое дерево. Слева элемент искусственных сетей со времён Мак-Каллока и Питтса: входы умножаются на веса, складываются в одном месте и проходят через порог. Справа пирамидная клетка пятого слоя коры, посчитанная на компьютере, с базальными дендритами возле тела клетки и длинным апикальным дендритом, который тянется вверх. Каждый из 639 сегментов её дендритов получает возбуждающие и тормозные синапсы, а NMDA-рецепторы делают нелинейными сами дендриты: по мере деполяризации магний покидает поры рецепторов и ток растёт, так что ветка может дать собственный, местный спайк" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/point-vs-cell-dark.png" width="760" alt="Нейрон нейросети умещается в точку, а нейрон коры разросся в целое дерево. Слева элемент искусственных сетей со времён Мак-Каллока и Питтса: входы умножаются на веса, складываются в одном месте и проходят через порог. Справа пирамидная клетка пятого слоя коры, посчитанная на компьютере, с базальными дендритами возле тела клетки и длинным апикальным дендритом, который тянется вверх. Каждый из 639 сегментов её дендритов получает возбуждающие и тормозные синапсы, а NMDA-рецепторы делают нелинейными сами дендриты: по мере деполяризации магний покидает поры рецепторов и ток растёт, так что ветка может дать собственный, местный спайк" loading="lazy">

<div class="callout" markdown="1">
<p class="callout-label">Для нейробиологов</p>

Вас в этом разделе ничто не удивит. Новое начнётся, когда мы измерим разрыв в единицах, которые признаёт инженер, и узнаем, скольких слоёв искусственных нейронов стоит одна клетка.
</div>

## 2. Клетка с операционного стола
{: id="2-a-human-neuron-recorded"}

Живые нейроны человека исследователям достаются от хирургов. Когда лечат эпилепсию или удаляют опухоль, иногда приходится вырезать здоровую кору, которая лежит на пути, и некоторые пациенты отдают её науке. В Алленовском институте мозга такую ткань режут на тонкие срезы и часами поддерживают в них жизнь.

К мембране одного нейрона плотно присасывают стеклянную пипетку, ступеньками подают через неё ток и 50 000 раз в секунду записывают потенциал. Потом клетку заполняют красителем, снимают и прослеживают все её отростки в трёх измерениях. Записи и форму выкладывают в открытую базу [Allen Cell Types Database](https://celltypes.brain-map.org).

Мы возьмём одну клетку, [образец 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210), пирамидный нейрон из пятого слоя средней височной извилины пациента 34 лет. Записи и форма вместе занимают 13 МБ, и база отдаёт их через API по номеру файла.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # servers drop a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                part.write_bytes(response.read())
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


ALLEN = "https://api.brain-map.org/api/v2"
CELL = 562381210
query = (
    f"{ALLEN}/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,"
    f"rma::criteria,%5Bspecimen__id$eq{CELL}%5D"
)
info = json.loads(urllib.request.urlopen(query, timeout=60).read())["msg"][0]
for key in [
    "donor__species",
    "donor__age",
    "structure__name",
    "structure__layer",
    "tag__dendrite_type",
    "tag__apical",
    "nr__reconstruction_type",
]:
    print(f"{key:24} {info[key]}")
nwb = fetch(f"{ALLEN}/well_known_file_download/{info['erwkf__id']}", DATA / "cell.nwb")
swc = fetch(f"{ALLEN}/well_known_file_download/{info['nrwkf__id']}", DATA / "cell.swc")
print(
    f"recordings {nwb.stat().st_size / 1e6:.1f} MB, shape {swc.stat().st_size / 1e6:.2f} MB"
)
```

<pre class="tfs-printed" markdown="0"><code>donor__species           Homo Sapiens
donor__age               34 yrs
structure__name          &quot;middle temporal gyrus&quot;
structure__layer         5
tag__dendrite_type       spiny
tag__apical              intact
nr__reconstruction_type  full
recordings 12.8 MB, shape 0.56 MB</code></pre>

Форма хранится в файле SWC, простом текстовом формате, которым нейроанатомы записывают прослеженные клетки. Каждой точке отведена строка, а в ней записано, к чему точка относится (сома, аксон, базальный или апикальный дендрит), каковы её координаты x, y и z в микрометрах, каков радиус и какой номер у родительской точки. По этим номерам строки связываются в дерево.

Когда ткань режут на срезы, каждому нейрону где-нибудь да достаётся, и хуже всего приходится аксону, который уходит далеко. Нашей клетке повезло: дендриты её прослежены полностью, а апикальный цел.

```python
shape = pd.read_csv(
    swc,
    sep=r"\s+",
    comment="#",
    header=None,
    names=["id", "kind", "x", "y", "z", "radius", "parent"],
)
KINDS = {1: "soma", 2: "axon", 3: "basal dendrite", 4: "apical dendrite"}
print(shape["kind"].map(KINDS).value_counts().to_dict())
xy = shape.set_index("id")[["x", "y"]]
links = shape[shape["parent"].isin(xy.index)]
segments = np.stack(
    [xy.loc[links["parent"]].to_numpy(), links[["x", "y"]].to_numpy()], axis=1
)
role = {2: COLORS["line"], 3: COLORS["att"], 4: COLORS["dec"]}
colours = [role.get(kind, COLORS["ink"]) for kind in links["kind"]]
widths = [0.5 if kind == 2 else 1.1 for kind in links["kind"]]
length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
for kind in [3, 4]:
    print(
        f"{KINDS[kind]:16} "
        f"{length[links['kind'].to_numpy() == kind].sum() / 1000:.1f} mm of cable"
    )

fig, ax = plt.subplots(figsize=(6, 7.2))
ax.add_collection(LineCollection(segments, colors=colours, linewidths=widths))
ax.autoscale()
# the tracing's y grows away from the brain's surface: flip it, apical dendrite up
ax.invert_yaxis()
ax.set_aspect("equal")
ax.set_axis_off()
for k, (label, colour) in enumerate(
    [
        ("apical dendrite", COLORS["dec"]),
        ("basal dendrites", COLORS["att"]),
        ("axon, as far as the slice kept it", COLORS["muted"]),
    ]
):
    ax.text(1.0, 0.12 - 0.045 * k, label, color=colour, transform=ax.transAxes, ha="right")
ax.set_title("A pyramidal neuron from a human temporal lobe")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;axon&#x27;: 6771, &#x27;apical dendrite&#x27;: 3514, &#x27;basal dendrite&#x27;: 1994, &#x27;soma&#x27;: 1}
basal dendrite   2.2 mm of cable
apical dendrite  3.9 mm of cable</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-01.png" alt="Пирамидный нейрон из височной доли человека. Малиновым нарисован апикальный дендрит, который длинным стволом уходит вверх, фиолетовым базальные дендриты вокруг сомы, серым та часть аксона, которая уцелела в срезе" loading="lazy">

Шесть миллиметров дендритов, 2,2 базальных и 3,9 апикальных, и всё это в одной клетке. Апикальный дендрит карабкается к поверхности коры, базальные расходятся вокруг сомы, а по всему хозяйству рассыпаны тысячи синапсов.

Записи лежат в файле NWB, а это контейнер HDF5 для нейрофизиологии. Каждая запись, по-английски **sweep**, хранит один опыт: какой ток подали и каким потенциалом клетка ответила.

Протоколам дали имена. Ступенька постоянного тока длиной в секунду зовётся *Long Square*, импульс на 3 мс *Short Square*, медленно растущий ток *Ramp*, а беспорядочно колеблющийся *Noise*.

```python
recording = h5py.File(nwb, "r")
stimuli = recording["stimulus/presentation"]


def text(value):
    value = value[()]
    return value.decode() if isinstance(value, bytes) else str(value)


sweeps = pd.DataFrame(
    [
        {
            "sweep": name,
            "stimulus": text(stimuli[name]["aibs_stimulus_name"]),
            "pA": round(float(stimuli[name]["aibs_stimulus_amplitude_pa"][()])),
        }
        for name in stimuli
    ]
)
print(sweeps["stimulus"].value_counts().to_dict())
RATE = float(
    recording["acquisition/timeseries"][sweeps["sweep"][0]]["starting_time"].attrs["rate"]
)
print(f"{RATE:,.0f} samples per second")


def sweep(name):
    """Voltage in mV and current in pA of one sweep: the step and the 200 ms before it."""
    voltage = (
        recording["acquisition/timeseries"][name]["data"][:] * 1000
    )  # volts to millivolts
    current = (
        recording["stimulus/presentation"][name]["data"][:] * 1e12
    )  # amperes to picoamperes
    t = np.arange(len(voltage)) / RATE
    on = np.nonzero((np.abs(current) > 1) & (t > 0.5))[
        0
    ]  # the test pulse at the start is skipped
    start, stop = on[0], on[-1] + 1
    return (
        voltage[start - int(0.2 * RATE) : stop],
        current[start - int(0.2 * RATE) : stop],
        int(0.2 * RATE),
    )


def spike_times(voltage, onset):
    """Times of upward crossings of 0 mV, in seconds from the start of the step."""
    above = voltage > 0
    return (np.nonzero(above[1:] & ~above[:-1])[0] - onset) / RATE


steps = []
for row in sweeps[sweeps["stimulus"] == "Long Square"].sort_values("pA").itertuples():
    v, i, onset = sweep(row.sweep)
    steps.append(
        {
            "sweep": row.sweep,
            "pA": row.pA,
            "v": v,
            "onset": onset,
            "spikes": spike_times(v, onset),
            "rest": np.median(v[:onset]),
        }
    )
table(
    pd.DataFrame(
        [
            {
                "sweep": s["sweep"],
                "current, pA": s["pA"],
                "spikes in 1 s": len(s["spikes"]),
                "rest, mV": round(s["rest"], 1),
            }
            for s in steps
        ]
    )
)
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;Short Square&#x27;: 25, &#x27;Long Square&#x27;: 17, &#x27;Ramp&#x27;: 3, &#x27;Noise 1&#x27;: 2, &#x27;Square - 0.5ms Subthreshold&#x27;: 2, &#x27;Noise 2&#x27;: 1, &#x27;Test&#x27;: 1}
50,000 samples per second</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">sweep</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes in 1 s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rest, mV</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-59.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.20</td></tr></tbody></table></div>

```python
shown = [s for s in steps if s["pA"] in (50, 110, 210)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, s, colour in zip(axes, shown, [COLORS["att"], COLORS["dec"], COLORS["data"]]):
    t = (np.arange(len(s["v"])) - s["onset"]) / RATE * 1000
    ax.plot(t, s["v"], color=colour, lw=0.7)
    ax.set_title(f"{s['pA']} pA, {len(s['spikes'])} spikes")
    ax.set_xlabel("ms from the start of the step")
axes[0].set_ylabel("mV")
fig.suptitle("The same cell under three steps of current", y=1.02)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-02.png" alt="Чем сильнее ток, тем чаще срабатывает клетка. При 50 пА потенциал поднимается и держится без единого спайка. При 110 пА за секунду выходит 11 спайков, и промежутки между ними растут. При 210 пА спайков 24, поначалу частых, потом пореже" loading="lazy">

Ниже 60 пА клетка только заряжается и держит заряд. При 110 пА она уже выдаёт спайки, и промежутки между ними растут до самого конца секунды.

При 210 пА первые два спайка разделяют 12 мс, а последние уже около 50 мс. Клетка сама себя притормаживает. Нейрофизиологи называют это **адаптацией частоты спайков**, и на ней-то хрестоматийная модель споткнётся в первый раз.

```python
spike = [s for s in steps if s["pA"] == 110][0]
dvdt = np.gradient(spike["v"], 1000 / RATE)  # mV per ms
before, after = int(0.003 * RATE), int(0.02 * RATE)
thresholds, troughs, peaks, widths = [], [], [], []
for t_spike in spike["spikes"]:
    j = int(t_spike * RATE) + spike["onset"]  # where the voltage crosses 0 mV on the way up
    rising = np.nonzero(dvdt[j - before : j] > 20)[0]
    thresholds.append(spike["v"][j - before + rising[0]])
    troughs.append(spike["v"][j : j + after].min())
    shape_of = spike["v"][j - before : j + before]
    half = thresholds[-1] + (shape_of.max() - thresholds[-1]) / 2
    peaks.append(shape_of.max())
    widths.append((shape_of > half).sum() / RATE * 1000)
print(f"peak {np.mean(peaks):+.0f} mV, width at half height {np.mean(widths):.1f} ms")
print(
    "threshold, where the voltage starts rising faster than 20 mV/ms: "
    f"{np.mean(thresholds):.1f} mV"
)
print(f"after each spike the voltage falls to {np.mean(troughs):.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code>peak +38 mV, width at half height 0.8 ms
threshold, where the voltage starts rising faster than 20 mV/ms: -34.7 mV
after each spike the voltage falls to -52.3 mV</code></pre>

## 3. Конденсатор с утечкой
{: id="3-the-leaky-integrate-and-fire-model"}

Простейшая модель, умеющая выдавать спайки, видит в мембране конденсатор с утечкой. Входной ток его заряжает, а утечка тянет потенциал обратно к покою с постоянной времени τ.

Когда потенциал доходит до порога θ, модель отмечает спайк и сбрасывает потенциал до $$u_\text{сброса}$$:

$$\tau \frac{du}{dt} = -(u - u_\text{покоя}) + R\,I(t), \qquad u \ge \theta \;\Rightarrow\; \text{спайк},\; u \leftarrow u_\text{сброса}.$$

Здесь $$R$$ — сопротивление мембраны: ток $$I$$, если держать его достаточно долго, сдвигает потенциал на $$R I$$. Конденсатор с утечкой придумал Луи Лапик, который в 1907 году ставил опыты на нерве лягушки. Ни спайка, ни сброса в его статье нет, их вместе с именем «интегрировать и сработать» (integrate-and-fire) приписали ему спустя десятилетия<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Brunel, N., &amp; van Rossum, M. C. W. (2007). Lapicque&#x27;s 1907 paper: from frogs to integrate-and-fire. Biological Cybernetics, 97, 337–339.">5</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/lif-light.png" width="760" alt="Нейрон с утечкой заряжается до порога, выдаёт спайк и начинает сначала. Пока идёт ступенька тока, потенциал поднимается к порогу по кривой зарядки, у порога модель выдаёт спайк, потенциал сбрасывается, и всё повторяется. За 160 миллисекунд получается четыре спайка" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/lif-dark.png" width="760" alt="Нейрон с утечкой заряжается до порога, выдаёт спайк и начинает сначала. Пока идёт ступенька тока, потенциал поднимается к порогу по кривой зарядки, у порога модель выдаёт спайк, потенциал сбрасывается, и всё повторяется. За 160 миллисекунд получается четыре спайка" loading="lazy">

Все параметры можно снять прямо с записей. Сопротивление находим по небольшим ступенькам, на которых спайков ещё нет, а постоянную τ по форме кривой, которую потенциал описывает при зарядке.

```python
quiet = [s for s in steps if len(s["spikes"]) == 0 and abs(s["pA"]) <= 50]
shift = [np.median(s["v"][-int(0.1 * RATE) :]) - s["rest"] for s in quiet]
R = np.polyfit([s["pA"] for s in quiet], shift, 1)[0]  # mV per pA, i.e. GΩ
small = [s for s in quiet if s["pA"] == -30][0]
t = np.arange(int(0.3 * RATE)) / RATE
charge = small["v"][small["onset"] : small["onset"] + len(t)] - small["rest"]
(amplitude, TAU), _ = curve_fit(
    lambda t, a, tau: a * (1 - np.exp(-t / tau)), t, charge, p0=[-5, 0.02]
)
REST = float(np.median([s["rest"] for s in steps]))
for s, d in zip(quiet, shift):
    print(f"{s['pA']:>4} pA moves the voltage by {d:+5.1f} mV")
print(f"R = {R * 1000:.0f} MΩ, τ = {TAU * 1000:.1f} ms, rest = {REST:.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code> -50 pA moves the voltage by -10.1 mV
 -30 pA moves the voltage by  -6.3 mV
  10 pA moves the voltage by  +3.4 mV
  50 pA moves the voltage by +14.8 mV
R = 250 MΩ, τ = 24.1 ms, rest = -60.4 mV</code></pre>

Впрочем, резистор из мембраны неважный. Если отбирать у клетки 30 пА, потенциал сдвигается на 6,3 мВ, а если добавлять 50 пА, то на 14,8 мВ. На каждый пикоампер выходит примерно на 40 % больше, потому что ионные каналы мембраны открываются и закрываются в зависимости от потенциала.

Прямая, проведённая через четыре ступеньки, даёт 250 МОм. Из кривой зарядки выходит τ = 24 мс: за это время мембрана проходит 63 % пути к новому потенциалу.

С порогом хитрее. Поставьте его туда, где начинаются настоящие спайки, около −35 мВ, и модели понадобится около 100 пА, чтобы сработать, намного больше тех 60 пА, которых хватает клетке.

Поэтому порог θ мы выведем из тока, при котором клетка начинает срабатывать. Этот ток называется **реобазой**, и $$\theta = u_\text{покоя} + R \cdot 60$$ пА. Сбрасывать потенциал будем туда, куда он проваливается после каждого спайка, и ещё 2 мс модель будет молчать: это её рефрактерный период.

```python
def simulate(
    current,
    b=0.0,
    tau_w=0.1,
    theta=None,
    reset=-52.0,
    seconds=1.0,
    dt=1e-4,
    refractory=0.002,
    record=False,
):
    """Leaky integrate-and-fire neurons under steps of current, many at once.

    The arguments broadcast together, and the spike trains come back as a flat list in
    the broadcast order. b adds an adaptation current: each spike raises w by b pA, w
    decays with time constant tau_w and is subtracted from the input; b = 0 is the
    plain model."""
    current, b, tau_w = np.broadcast_arrays(
        np.asarray(current, float), np.asarray(b, float), np.asarray(tau_w, float)
    )
    current, b, tau_w = current.ravel(), b.ravel(), tau_w.ravel()
    theta = REST + R * 60 if theta is None else theta
    u, w, last = (
        np.full(current.size, REST),
        np.zeros(current.size),
        np.full(current.size, -1.0),
    )
    spikes, trace = [[] for _ in range(current.size)], []
    for k in range(int(seconds / dt)):
        now = k * dt
        free = now - last >= refractory
        u = np.where(free, u + dt / TAU * (-(u - REST) + R * (current - w)), u)
        w = w - dt * w / tau_w
        fired = u >= theta
        for j in np.flatnonzero(fired):
            spikes[j].append(now)
        if record:
            trace.append(np.where(fired, 30.0, u))  # draw a spike as a line up to +30 mV
        u, w, last = np.where(fired, reset, u), w + fired * b, np.where(fired, now, last)
    return [np.array(s) for s in spikes], np.array(trace)


reset = float(
    np.median(
        [
            s["v"][int(t * RATE) + s["onset"] :][: int(0.02 * RATE)].min()
            for s in steps
            for t in s["spikes"]
        ]
    )
)
firing = [s for s in steps if s["pA"] >= 70]
currents = np.array([s["pA"] for s in firing])
plain, _ = simulate(currents, reset=reset)
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "leaky integrate-and-fire": [len(s) for s in plain],
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">leaky integrate-and-fire</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td></tr></tbody></table></div>

Простая модель частит при любом токе: при 70 пА у неё 31 спайк против 2 у клетки, при 210 пА 177 против 24. И ритм её никогда не меняется, хоть метроном по ней проверяй.

При 210 пА она от первого до последнего спайка срабатывает примерно каждые 6 мс, а у клетки промежутки растягиваются с 12 мс примерно до 50. Чтобы понять, откуда такая прыть, достаточно взглянуть на параметры.

После спайка потенциал модели сбрасывается до −52 мВ, всего на несколько милливольт ниже порога в −45 мВ. О том, что она только что сработала, модель начисто забывает, и потенциал тут же карабкается обратно.

У настоящих нейронов недостающая деталь спрятана в мембране. С каждым спайком в клетку входит кальций, он открывает калиевые каналы, и те некоторое время тянут потенциал вниз. Есть и другие калиевые каналы, которые медленно открываются от самой деполяризации.

Всё это можно передать одной дополнительной переменной. Каждый спайк прибавляет $$b$$ к току адаптации $$w$$, который затухает с постоянной времени $$\tau_w$$ и вычитается из входного тока:

$$\tau \frac{du}{dt} = -(u - u_\text{покоя}) + R\,(I - w), \qquad \tau_w \frac{dw}{dt} = -w, \qquad \text{при спайке } w \leftarrow w + b.$$

Алленовский институт подогнал ко многим клеткам из своей базы целое семейство таких моделей. Это обобщённые модели «интегрировать и сработать» с утечкой, где вместо $$w$$ работают токи, остающиеся после спайка<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Teeter, C., Iyer, R., Menon, V., et al. (2018). Generalized leaky integrate-and-fire models classify multiple neuron types. Nature Communications, 9, 709.">6</a>]</sup>.

Свои два числа мы подберём без затей, перебором: возьмём 31 значение $$b$$ и 6 значений $$\tau_w$$, прогоним все токи разом и оставим пару, у которой число спайков и промежутки между ними ближе всего к тому, что делает клетка.

```python
B = np.linspace(0, 60, 31)
TAU_W = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
grid, _ = simulate(
    currents[None, None, :], b=B[:, None, None], tau_w=TAU_W[None, :, None], reset=reset
)


def mismatch(model, cell):
    """Squared error of the spike count, plus the error of the shared log intervals."""
    error = (len(model) - len(cell)) ** 2
    n = min(len(model), len(cell)) - 1
    if n >= 2:
        error += 20 * np.mean((np.log(np.diff(model)[:n]) - np.log(np.diff(cell)[:n])) ** 2)
    return error


errors = np.array(
    [
        sum(
            mismatch(grid[g * len(currents) + k], firing[k]["spikes"])
            for k in range(len(currents))
        )
        for g in range(len(B) * len(TAU_W))
    ]
).reshape(len(B), len(TAU_W))
i, j = np.unravel_index(errors.argmin(), errors.shape)
b_best, tau_w_best = B[i], TAU_W[j]
adaptive, _ = simulate(currents, b=b_best, tau_w=tau_w_best, reset=reset)
print(f"best: b = {b_best:.0f} pA per spike, τ_w = {tau_w_best * 1000:.0f} ms")
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "plain model": [len(s) for s in plain],
            "with adaptation": [len(s) for s in adaptive],
        }
    )
)
```

<pre class="tfs-printed" markdown="0"><code>best: b = 36 pA per spike, τ_w = 200 ms</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">plain model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with adaptation</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(
    currents,
    [len(s["spikes"]) for s in firing],
    "o-",
    color=COLORS["dec"],
    label="the cell",
)
axes[0].plot(
    currents, [len(s) for s in plain], "o--", color=COLORS["muted"], label="plain model"
)
axes[0].plot(
    currents, [len(s) for s in adaptive], "o-", color=COLORS["enc"], label="with adaptation"
)
axes[0].set_xlabel("current, pA")
axes[0].set_ylabel("spikes in one second")
axes[0].set_yscale("log")
axes[0].legend()
axes[0].set_title("How fast each fires")
top = firing[-1]["spikes"]
axes[1].plot(
    np.arange(1, len(top)), np.diff(top) * 1000, "o-", color=COLORS["dec"], label="the cell"
)
axes[1].plot(
    np.arange(1, len(plain[-1])),
    np.diff(plain[-1]) * 1000,
    "--",
    color=COLORS["muted"],
    label="plain model",
)
axes[1].plot(
    np.arange(1, len(adaptive[-1])),
    np.diff(adaptive[-1]) * 1000,
    "o-",
    color=COLORS["enc"],
    label="with adaptation",
)
axes[1].set_xlim(0, len(top) + 1)
axes[1].set_xlabel("interval number")
axes[1].set_ylabel("ms between spikes")
axes[1].set_title(f"How the rhythm slows at {currents[-1]} pA")
axes[1].legend()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-03.png" alt="Простая модель частит, а модель с адаптацией идёт вслед за клеткой. Слева показано, сколько спайков за секунду вызывает каждый ток, шкала спайков логарифмическая. Справа промежутки между соседними спайками при 210 пА, от первого к последнему. Малиновая линия показывает клетку, серый пунктир простую модель, бирюзовая линия модель с адаптацией" loading="lazy">

```python
step = [s for s in firing if s["pA"] == 130][0]
_, trace = simulate(np.array([130.0]), b=b_best, tau_w=tau_w_best, reset=reset, record=True)
fig, ax = plt.subplots(figsize=(12, 3.4))
t = (np.arange(len(step["v"])) - step["onset"]) / RATE * 1000
ax.plot(t, step["v"], color=COLORS["dec"], lw=0.7, label="the cell")
ax.plot(
    np.arange(len(trace)) / 10,
    trace[:, 0],
    color=COLORS["enc"],
    lw=0.8,
    alpha=0.9,
    label="the model",
)
ax.set_xlim(-50, 1000)
ax.set_ylim(-68, 62)
ax.set_xlabel("ms from the start of the step")
ax.set_ylabel("mV")
ax.legend(loc="upper right", ncol=2)
ax.set_title("The adapting model and the cell under 130 pA")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-04.png" alt="При токе 130 пА модель с адаптацией держит темп клетки, но спайки их не совпадают. Малиновая линия показывает потенциал клетки, бирюзовая потенциал модели; расхождение от спайка к спайку растёт" loading="lazy">

Лучшей оказалась прибавка в 36 пА на каждый спайк, которая затухает с постоянной времени 200 мс. С ней модель при любом токе от 70 до 210 пА ошибается не больше чем на два спайка, и ритм её замедляется, как у клетки. Правда, с небольшим опозданием.

При 210 пА первые промежутки у модели равны 7, 8 и 12 мс, а у клетки 12, 30 и 37, и лишь потом у обеих выходит по сорок с лишним. На записи потенциала их спайки каждый раз расходятся ещё на десяток-другой миллисекунд, но темп обе держат примерно одинаковый.

<div class="callout" markdown="1">
<p class="callout-label">Для инженеров</p>

Ток адаптации — это рекуррентное состояние с постоянной времени 200 мс, огромной по сравнению со спайком. Как клетка ответит сейчас, зависит от того, сколько раз она сработала за последние несколько сотен миллисекунд. У точечного нейрона в сети прямого распространения такой памяти нет совсем.
</div>

Итак, модель с двумя переменными состояния верно передаёт спайки одной клетки человека, когда ток ступеньками подают прямо в сому. Экзамена мягче для модели нейрона не придумать. В мозге вход приходит тысячами крошечных импульсов, рассыпанных по миллиметру дендрита, и настоящая пропасть открывается там, где за них берутся сами дендриты.

## 4. Нейрон коры переезжает в компьютер
{: id="4-a-cortical-neuron-in-a-computer"}

Записать сразу все синапсы живого нейрона никто не умеет. Поэтому Бениагуев с коллегами взяли клетку, у которой известен каждый синапс. Живёт она, понятно, в симуляции.

Это модель пирамидной клетки пятого слоя соматосенсорной коры крысы, которую построил Этай Хэй<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Hay, E., Hill, S., Schürmann, F., Markram, H., &amp; Segev, I. (2011). Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties. PLoS Computational Biology, 7(7), e1002107.">7</a>]</sup>. Форма у неё взята с настоящего нейрона, дендриты поделены на 639 отсеков, в каждом по дюжине видов ионных каналов, и всё это настроено так, чтобы повторять записи из сомы и дендритов живых клеток.

Её уравнения решает симулятор NEURON, шагами в доли миллисекунды, почти так же, как Ходжкин и Хаксли решали свои для аксона кальмара.

Каждый из 639 сегментов дендритов получает один возбуждающий синапс, с AMPA- и NMDA-рецепторами, и один тормозный, итого 1278 входов. На входы подают случайные спайки, всего столько, сколько дали бы примерно 8000 возбуждающих синапсов с частотой 1 Гц и 2000 тормозных с частотой 4 Гц.

Раз в миллисекунду симуляция записывает, что делается в соме клетки, её потенциал и спайки. Десятки часов такой записи авторы выложили на Kaggle под лицензией CC BY-SA 4.0. Мы возьмём два тестовых файла, где всего 256 симуляций по шесть секунд, сеть, которую обучили авторы, и десять файлов для обучения.

Данные лежат в двух больших папках, и ноутбук читает из них только нужное. В Kaggle папки к нему уже подключены, а в других местах `kagglehub` скачивает отдельные файлы.

```python
TEST_SET = "selfishgene/single-neurons-as-deep-nets-nmda-test-data"
TRAIN_SET = "selfishgene/single-neurons-as-deep-nets-nmda-train-data"
TEST_FILES = [
    f"Data_test/sim__saved_InputSpikes_DVTs__{name}__128_simulationRuns"
    f"__6_secDuration__randomSeed_{seed}.p"
    for name, seed in [("561_outSpikes", 100520), ("596_outSpikes", 100511)]
]
TRAIN_FILES = [
    f"full_ergodic_train_batch_1/L5PC_sim__Output_spikes_{name}"
    f"_per100ms__simXsec_128x6_randseed_{seed}.p"
    for name, seed in [
        ("0722__Input_ranges_Exc_[0124,1128]_Inh_[0055,1287]", 600041),
        ("0729__Input_ranges_Exc_[0119,1138]_Inh_[0041,1296]", 800102),
        ("0732__Input_ranges_Exc_[0118,1157]_Inh_[0035,1293]", 500147),
        ("0740__Input_ranges_Exc_[0134,1145]_Inh_[0060,1285]", 500201),
        ("0741__Input_ranges_Exc_[0146,1184]_Inh_[0060,1352]", 400102),
        ("0748__Input_ranges_Exc_[0112,1126]_Inh_[0036,1288]", 800130),
        ("0769__Input_ranges_Exc_[0123,1149]_Inh_[0039,1301]", 1110116),
        ("0771__Input_ranges_Exc_[0121,1162]_Inh_[0047,1308]", 1110273),
        ("0774__Input_ranges_Exc_[0134,1156]_Inh_[0061,1303]", 700135),
        ("0775__Input_ranges_Exc_[0118,1098]_Inh_[0051,1220]", 1110308),
    ]
]
if SMOKE:
    TEST_FILES, TRAIN_FILES = TEST_FILES[1:], TRAIN_FILES[:1]


def dataset_file(handle, path):
    """A file of a Kaggle dataset: from the inputs on Kaggle, or downloaded once."""
    slug = handle.split("/")[1]
    for root in [Path("/kaggle/input") / slug, Path("/kaggle/input/datasets") / handle]:
        if (root / path).exists():
            return root / path
    local = Path(kagglehub.dataset_download(handle, path=path))
    with open(local, "rb") as f:
        zipped = f.read(4) == b"PK\x03\x04"
    if not zipped:
        return local
    unpacked = DATA / Path(path).name  # some files arrive still zipped: unpack them once
    if not unpacked.exists():
        with zipfile.ZipFile(local) as archive, archive.open(archive.namelist()[0]) as src:
            with open(unpacked, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return unpacked


N_SEG, T_SIM = 639, 6000  # dendritic segments; milliseconds in one simulation


def load_simulations(path, keep_dendrites=()):
    """Every simulation of a file: input spikes, output spikes, somatic voltage.

    Input spikes come as (channel, ms) lists. Channels 0-638 are the excitatory
    synapses of the segments, 639-1277 the inhibitory ones."""
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    sims = []
    for k, s in enumerate(data["Results"]["listOfSingleSimulationDicts"]):
        channel, ms = [], []
        for offset, key in [(0, "exInputSpikeTimes"), (N_SEG, "inhInputSpikeTimes")]:
            for segment, times in s[key].items():
                channel.append(np.full(len(times), offset + segment, np.int16))
                ms.append(np.asarray(times, float).astype(np.int16))
        spikes = np.zeros(T_SIM, np.float32)
        spikes[(np.asarray(s["outputSpikeTimes"], float) - 0.5).astype(int)] = (
            1  # spike times sit at x.5 ms
        )
        sim = {
            "channel": np.concatenate(channel),
            "ms": np.concatenate(ms),
            "spikes": spikes,
            "soma": s["somaVoltageLowRes"].astype(np.float32),
        }
        if k in keep_dendrites:
            sim["dendrites"] = s["dendriticVoltagesLowRes"].astype(np.float32)
        sims.append(sim)
    return sims


start = time.time()
test = []
for k, name in enumerate(TEST_FILES):
    sims = load_simulations(
        dataset_file(TEST_SET, name),
        keep_dendrites=(5,) if k == len(TEST_FILES) - 1 else (),
    )
    test += sims[:16] if SMOKE else sims
EXAMPLE = (
    len(test) - (16 if SMOKE else 128) + 5
)  # a simulation with a dozen output spikes, the one the pictures show
example = test[EXAMPLE]
print(
    f"{len(test)} test simulations, "
    f"{sum(s['spikes'].sum() for s in test):.0f} output spikes, "
    f"{np.mean([len(s['ms']) for s in test]):,.0f} input spikes per simulation, "
    f"{time.time() - start:.0f} s"
)
with open(dataset_file(TEST_SET, "Morphology/morphology_dict.pickle"), "rb") as f:
    morphology = pickle.load(f, encoding="latin1")
kind = np.array(morphology["all_segments_type"])
distance = np.array(morphology["all_segments_distance_from_soma"])
print({k: int((kind == k).sum()) for k in ["basal", "apical"]}, "segments")
```

<pre class="tfs-printed" markdown="0"><code>256 test simulations, 1157 output spikes, 81,418 input spikes per simulation, 24 s
{&#x27;basal&#x27;: 262, &#x27;apical&#x27;: 377} segments</code></pre>

```python
def dense(sims, start=0, length=T_SIM, device=device):
    """Input spikes of some simulations as a (batch, 1278, length) tensor of 0s and 1s."""
    b, c, t = [], [], []
    for i, s in enumerate(sims):
        keep = (s["ms"] >= start) & (s["ms"] < start + length)
        b.append(np.full(keep.sum(), i))
        c.append(s["channel"][keep].astype(np.int64))
        t.append(s["ms"][keep].astype(np.int64) - start)
    x = torch.zeros(len(sims), 2 * N_SEG, length, device=device)
    x[tuple(torch.from_numpy(np.concatenate(a)).to(device) for a in (b, c, t))] = 1
    return x


order = np.lexsort(
    (distance, kind == "apical")
)  # basal segments by distance from the soma, then apical
x = dense([example], 1000, 2000, "cpu")[0].numpy()
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
for offset, colour in [(0, COLORS["data"]), (N_SEG, COLORS["att"])]:
    rows, ms = np.nonzero(x[offset + order])
    axes[0].scatter(ms + 1000, rows + offset, s=0.4, color=colour, lw=0)
axes[0].set_ylim(2 * N_SEG, 0)
axes[0].set_yticks([N_SEG / 2, 1.5 * N_SEG], ["excitatory", "inhibitory"])
axes[0].set_title("Two seconds of input to 1,278 synapses, and the cell's answer")
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-05.png" alt="За две секунды клетка превращает сигналы 1278 синапсов в шесть спайков. Вверху что ни точка, то входящий спайк: охристые возбуждают клетку, фиолетовые тормозят. Внизу потенциал сомы с этими шестью спайками" loading="lazy">

Каждая точка — один пресинаптический спайк. Охристые возбуждают свой сегмент, фиолетовые тормозят. В каждой из двух полос сначала идут базальные сегменты, по расстоянию от сомы, а за ними апикальные.

Вход похож на шум, и с точки зрения статистики это и есть шум: спайки случайны, а их частота медленно плывёт на протяжении шести секунд. Из всего этого гвалта клетка выносит дюжину спайков.

В тестовых файлах есть ещё и потенциал внутри каждого из 639 сегментов, какого не записать ни в одном опыте. Ради такого зрелища симуляции и строят.

```python
dendrites = example["dendrites"]
voltage_map = LinearSegmentedColormap.from_list(
    "voltage", [COLORS["line"], COLORS["att"], COLORS["dec"], COLORS["data"]]
)
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
image = axes[0].imshow(
    dendrites[order, 1000:3000],
    aspect="auto",
    cmap=voltage_map,
    vmin=-80,
    vmax=0,
    extent=(1000, 3000, N_SEG, 0),
    interpolation="nearest",
)
basal = int((kind == "basal").sum())
axes[0].axhline(basal, color=COLORS["ink"], lw=0.6)
axes[0].set_yticks([basal / 2, basal + (N_SEG - basal) / 2], ["basal", "apical"])
axes[0].grid(False)
axes[0].set_title("Voltage in every segment of the dendrites")
fig.colorbar(image, ax=axes, label="mV", fraction=0.02, pad=0.01)
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-06.png" alt="Потенциал в каждом сегменте дендритов за те же две секунды. Вверху базальные сегменты, под чёрной чертой апикальные. Серым и фиолетовым показаны низкие потенциалы, малиновым и охрой высокие. Внизу потенциал сомы" loading="lazy">

Большую часть времени дендриты дремлют между −70 и −60 мВ, и картину заволакивает фиолетовая дымка. Сквозь неё прорываются события трёх родов.

Короткие яркие чёрточки, рассыпанные по тонким веткам в обеих полосах, и есть NMDA-спайки: одна ветка на десятки миллисекунд подскакивает примерно до −30 мВ, соседние остаются на месте, а сома почти ничего не замечает.

Тонкие вертикальные полосы через все сегменты сразу оставили собственные спайки клетки: от сомы они бегут назад в дендриты. А незадолго до 1270 мс в самых дальних апикальных ветках, у нижнего края картины, поднимается широкая волна и катится к соме. Когда она доходит, клетка выдаёт пачку из трёх спайков.

На самом дереве те же события видны лучше. В наборе данных есть координаты каждого сегмента, поэтому можно раскрасить клетку по потенциалу и посмотреть кадр за кадром, что происходит вокруг одного из её спайков.

```python
lines, which = [], []
basal_sections = 1 + max(sec for sec, _ in morphology["all_basal_segment_coords"])
section = np.array(morphology["all_segments_section_index"])
within = np.array(morphology["all_segments_segment_index_within_section_index"])
index_of = {
    (kind[k], section[k] - (basal_sections if kind[k] == "apical" else 0), within[k]): k
    for k in range(N_SEG)
}
for k_name, key in [
    ("basal", "all_basal_segment_coords"),
    ("apical", "all_apical_segment_coords"),
]:
    for (sec, seg), coords in morphology[key].items():
        if (k_name, sec, seg) in index_of:
            lines.append(np.c_[coords["x"], coords["y"]])
            which.append(index_of[(k_name, sec, seg)])
which = np.array(which)
peak = int(np.nonzero(example["spikes"])[0][len(np.nonzero(example["spikes"])[0]) // 2])
frames = [-40, -20, -10, -4, 0, 10, 30]
fig, axes = plt.subplots(1, len(frames), figsize=(13, 4.6))
for ax, lag in zip(axes, frames):
    tree = LineCollection(
        lines, cmap=voltage_map, norm=plt.Normalize(-80, 0), linewidths=1.2
    )
    tree.set_array(dendrites[which, peak + lag])
    ax.add_collection(tree)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{lag:+d} ms" if lag else "spike")
fig.suptitle(f"The cell around its spike at {peak} ms, coloured by voltage", y=0.98)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-07.png" alt="Один спайк в семи кадрах. Они показывают клетку за 40, 20, 10 и 4 миллисекунды до спайка, в момент спайка и через 10 и 30 миллисекунд после него. Сначала разгораются ветки наверху, в момент спайка вспыхивает область вокруг сомы, затем длинный ствол, а через 30 миллисекунд дерево почти остыло" loading="lazy">

За сорок миллисекунд до спайка дерево спокойно. За двадцать миллисекунд до него несколько веток апикального пучка, макушки этого дерева, уже подобрались к −20 мВ: их синапсы зажгли NMDA-спайки за целый миллиметр от сомы, и сома этого ещё не чувствует.

В миг спайка сильнее всего деполяризована область вокруг сомы, откуда потенциал действия хлынул обратно в базальные дендриты. Через десять миллисекунд длинный апикальный ствол ещё деполяризован, а через тридцать всё дерево снова спокойно.

Модель Хэя для того и строили, чтобы воспроизвести такой разговор между двумя концами клетки.

У настоящих нейронов пятого слоя его подслушали Мэттью Ларкум с коллегами. Если спайк, бегущий от сомы назад, и вход в апикальный пучок разделяет всего несколько миллисекунд, у верхушки ствола вспыхивает кальциевый спайк, а на выходе получается целая пачка обычных<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Larkum, M. E., Zhu, J. J., &amp; Sakmann, B. (1999). A new cellular mechanism for coupling inputs arriving at different cortical layers. Nature, 398, 338–341.">8</a>]</sup>.

Входу, который пришёл одновременно и сверху, и снизу, клетка отвечает по-особому, пачкой спайков, какой ни один из концов в одиночку не добьётся.

<div class="callout" markdown="1">
<p class="callout-label">Для психологов</p>

Уже одиночный нейрон кое-что решает: хватает ли нужных входов, сошлись ли они почти одновременно и туда ли пришли. Спайк в соме подводит итог голосованию, которое шло ветка за веткой.
</div>

## 5. Далеко ли уйдёт взвешенная сумма
{: id="5-how-far-a-weighted-sum-of-inputs-gets"}

Прежде чем хвататься за глубокую сеть, дадим честный шанс простейшей модели. Пассивный дендрит сглаживает каждый входящий спайк в маленький горбик потенциала, который за несколько миллисекунд вырастает и опадает.

Воспроизведём такой горбик: пропустим спайки каждого синапса через две затухающие экспоненты, быструю на 3 мс и медленную на 15 мс. Гребневая регрессия подберёт каждому отфильтрованному входу свой вес, всего 2556 весов и константу. Получится линейная модель дерева, точечный нейрон, чьи синапсы немного помнят своё прошлое.

Предсказывать она будет потенциал сомы, у которого спайки, как в статье, срезаны на уровне −55 мВ. Форма у спайка всякий раз одна и та же, а если вершины оставить, они захватят всю ошибку. О спайках тогда судим по самому предсказанному потенциалу: чем выше он поднялся, тем спайк вероятнее.

Оценок у каждой модели клетки отныне будет две. **Доля объяснённой дисперсии** потенциала показывает, какую часть его разброса уловило предсказание.

Для спайков мы считаем **AUC**, вероятность того, что случайная миллисекунда со спайком получит оценку выше, чем случайная миллисекунда без него. При угадывании она равна 0,5, а при безупречном предсказании 1.

Спайки случаются редко, примерно в одной миллисекунде из тысячи, поэтому посчитаем ещё и **долю спайков, пойманных при 0,1 % ложных тревог**. Порог здесь стоит так высоко, что из миллисекунд без спайка его переходит лишь одна на тысячу, и мы смотрим, сколько настоящих спайков окажется выше.

```python
CAP, OFFSET, IGNORE = (
    -55.0,
    -67.7,
    500,
)  # the voltage is capped at -55 mV and shifted; the first 500 ms are dropped
TAUS = [3.0, 15.0]
taps = torch.arange(100, dtype=torch.float32)
KERNELS = (
    torch.stack([torch.exp(-taps / tau) for tau in TAUS]).flip(1)[:, None].to(device)
)  # (2, 1, 100)


def smoothed(x):
    """(batch, 1278, T) -> (batch, 2556, T): each synapse through a fast and slow decay."""
    batch, channels, length = x.shape
    y = F.conv1d(F.pad(x.reshape(batch * channels, 1, length), (99, 0)), KERNELS)
    return (
        y.reshape(batch, channels, 2, length)
        .transpose(1, 2)
        .reshape(batch, 2 * channels, length)
    )


def target(sims):
    return np.stack([np.minimum(s["soma"], CAP) - OFFSET for s in sims])


S_TRUE = np.stack([s["spikes"] for s in test])[:, IGNORE:].ravel()
V_TRUE = target(test)[:, IGNORE:].ravel()


def score(spike_score, voltage):
    """Spikes: AUC, share caught at 0.1% false alarms. Voltage: explained variance."""
    spike_score, voltage = spike_score[:, IGNORE:].ravel(), voltage[:, IGNORE:].ravel()
    fpr, tpr, _ = roc_curve(S_TRUE, spike_score)
    return {
        "spikes AUC": round(float(roc_auc_score(S_TRUE, spike_score)), 4),
        "spikes caught at 0.1% false alarms": round(float(np.interp(0.001, fpr, tpr)), 3),
        "voltage explained": round(float(1 - np.var(V_TRUE - voltage) / np.var(V_TRUE)), 3),
    }
```

```python
train = []
start = time.time()
for name in TRAIN_FILES:
    train += load_simulations(dataset_file(TRAIN_SET, name))
print(
    f"{len(train)} training simulations, "
    f"{len(train) * T_SIM / 3.6e6:.1f} hours of the cell's life, "
    f"{time.time() - start:.0f} s"
)

fit_sims, check_sims = (train[:16], train[16:24]) if SMOKE else (train[:64], train[64:96])
n_features = 2 * 2 * N_SEG
xx = torch.zeros(n_features, n_features, dtype=torch.float64, device=device)
xy, x_sum = (
    torch.zeros(n_features, dtype=torch.float64, device=device),
    torch.zeros(n_features, dtype=torch.float64, device=device),
)
y_sum, y_sq, rows = 0.0, 0.0, 0
for k in range(0, len(fit_sims), 8):
    batch = fit_sims[k : k + 8]
    a = smoothed(dense(batch))[:, :, IGNORE::2].transpose(1, 2).reshape(-1, n_features)
    y = torch.from_numpy(target(batch)[:, IGNORE::2].ravel()).to(device)
    xx += (a.T @ a).double()
    xy += (a.T @ y).double()
    x_sum += a.sum(0).double()
    y_sum, rows = y_sum + y.sum().item(), rows + len(y)
mean_x, mean_y = x_sum / rows, y_sum / rows
cov = xx / rows - torch.outer(mean_x, mean_x)
cross = xy / rows - mean_x * mean_y
scale = cov.diagonal().clamp_min(1e-12).sqrt()
corr, cross_scaled = cov / torch.outer(scale, scale), cross / scale
eigval, eigvec = torch.linalg.eigh(corr)
projected = eigvec.T @ cross_scaled


@torch.no_grad()
def linear_predict(sims, weights, batch=8):
    out = []
    for k in range(0, len(sims), batch):
        a = smoothed(dense(sims[k : k + batch])).transpose(1, 2)
        out.append(((a - mean_x.float()) @ weights.float() + mean_y).cpu().numpy())
    return np.concatenate(out)


check_true = target(check_sims)[:, IGNORE:].ravel()
best = None
for penalty in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
    weights = (eigvec @ (projected / (eigval + penalty))) / scale
    v = linear_predict(check_sims, weights)[:, IGNORE:].ravel()
    explained = 1 - np.var(check_true - v) / np.var(check_true)
    print(f"penalty {penalty:g}: {explained:.3f} of held-out training voltage explained")
    if best is None or explained > best[0]:
        best = (explained, weights)
linear_weights = best[1]
linear_voltage = linear_predict(test, linear_weights)
results = {"linear model of the tree": score(linear_voltage, linear_voltage)}
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>1280 training simulations, 2.1 hours of the cell&#x27;s life, 80 s
penalty 0.001: 0.717 of held-out training voltage explained
penalty 0.01: 0.718 of held-out training voltage explained
penalty 0.1: 0.722 of held-out training voltage explained
penalty 1: 0.710 of held-out training voltage explained
penalty 10: 0.590 of held-out training voltage explained</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr></tbody></table></div>

С потенциалом взвешенная сумма справляется прилично и объясняет 73 % его дисперсии, а спайки ей не даются. AUC 0,94 звучит внушительно ровно до тех пор, пока не выяснится, что при одной ложной тревоге на тысячу миллисекунд без спайка модель ловит только 4 % спайков.

Почему так, видно по её кривой на следующем графике. Она послушно следует за медленными подъёмами и спадами потенциала и сплющивает все вершины, а спайки берутся из вершин.

## 6. Глубокая сеть вместо клетки
{: id="6-the-deep-network-that-stands-in-for-the-cell"}

Бениагуев с коллегами перебрали полносвязные и временны́е свёрточные сети самой разной глубины и ширины. Лучшей моделью полной клетки оказалась **временна́я свёрточная сеть** (temporal convolutional network, TCN), стопка одномерных свёрток по времени. Каждому её выходу позволено смотреть только в прошлое, как и настоящей клетке.

Первый слой через 128 фильтров смотрит на все 1278 синапсов за последние 45 мс, а каждый из шести следующих заглядывает на 19 мс назад по 128 каналам слоя под ним.

Вместе семь слоёв видят 153 мс входа. Верхний слой читают две выходные головы: одна предсказывает вероятность спайка в эту миллисекунду, другая потенциал сомы.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/tcn-light.png" width="760" alt="Семь слоёв свёрток видят 153 миллисекунды прошлого и ни одной миллисекунды будущего. Самый новый выход первого слоя зависит от последних 45 миллисекунд синаптического входа, каждый из шести слоёв над ним прибавляет ещё 18 миллисекунд, и верхний слой видит 153 миллисекунды. Такие свёртки называются каузальными" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/tcn-dark.png" width="760" alt="Семь слоёв свёрток видят 153 миллисекунды прошлого и ни одной миллисекунды будущего. Самый новый выход первого слоя зависит от последних 45 миллисекунд синаптического входа, каждый из шести слоёв над ним прибавляет ещё 18 миллисекунд, и верхний слой видит 153 миллисекунды. Такие свёртки называются каузальными" loading="lazy">

Авторы обучали сеть в Keras и опубликовали веса. Лицензии у их кода нет, поэтому саму сеть мы напишем на PyTorch заново, а веса перенесём. При переезде легко перепутать оси: Keras хранит ядро одномерной свёртки в порядке (время, вход, выход), PyTorch в порядке (выход, вход, время). А нормализация по батчу в их модели каждый раз стоит после ReLU.

```python
class TCN(nn.Module):
    """Causal temporal convolutional network over the 1,278 synaptic inputs.

    Returns spike logits and the somatic voltage, one per millisecond."""

    def __init__(self, depth=7, width=128, first=45, rest=19):
        super().__init__()
        self.sizes = [first] + [rest] * (depth - 1)
        channels = [2 * N_SEG] + [width] * depth
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels[i], channels[i + 1], k) for i, k in enumerate(self.sizes)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(width, eps=1e-3) for _ in self.sizes])
        self.spikes, self.soma = nn.Conv1d(width, 1, 1), nn.Conv1d(width, 1, 1)
        self.window = (
            sum(self.sizes) - len(self.sizes) + 1
        )  # how many ms of input one output sees

    def forward(self, x):
        for conv, norm, k in zip(self.convs, self.norms, self.sizes):
            x = norm(
                F.relu(conv(F.pad(x, (k - 1, 0))))
            )  # pad the past only: the output never sees the future
        return self.spikes(x)[:, 0], self.soma(x)[:, 0]


keras = h5py.File(dataset_file(TEST_SET, "Models/NMDA_TCN__DWT_7_128_153__model.h5"), "r")


def weight(layer, name):
    group = keras["model_weights"][layer]
    return torch.from_numpy(np.array(group[list(group)[0]][name]))


tcn = TCN(depth=7)
with torch.no_grad():
    for k in range(7):
        tcn.convs[k].weight.copy_(weight(f"layer_{k + 1}", "kernel:0").permute(2, 1, 0))
        tcn.convs[k].bias.copy_(weight(f"layer_{k + 1}", "bias:0"))
        for attr, name in [
            ("weight", "gamma:0"),
            ("bias", "beta:0"),
            ("running_mean", "moving_mean:0"),
            ("running_var", "moving_variance:0"),
        ]:
            getattr(tcn.norms[k], attr).copy_(weight(f"layer_{k + 1}_BN", name))
    for head, name in [(tcn.spikes, "spikes"), (tcn.soma, "somatic")]:
        head.weight.copy_(weight(name, "kernel:0").permute(2, 1, 0))
        head.bias.copy_(weight(name, "bias:0"))
tcn = tcn.to(device).eval()
print(
    f"{sum(p.numel() for p in tcn.parameters()):,} parameters, "
    f"{tcn.window} ms of input per output"
)


@torch.no_grad()
def predict(model, sims, batch=8):
    model.eval()
    spikes, voltage = [], []
    for k in range(0, len(sims), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(dense(sims[k : k + batch]))
        spikes.append(torch.sigmoid(s.float()).cpu().numpy())
        voltage.append(v.float().cpu().numpy())
    return np.concatenate(spikes), np.concatenate(voltage)


start = time.time()
tcn_spikes, tcn_voltage = predict(tcn, test)
seconds = time.time() - start
results["the authors' network, 7 layers"] = score(tcn_spikes, tcn_voltage)
print(f"{len(test) * T_SIM / 1000:,.0f} s of the cell's life predicted in {seconds:.1f} s")
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>9,232,002 parameters, 153 ms of input per output
1,536 s of the cell&#x27;s life predicted in 12.0 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr></tbody></table></div>

```python
k = EXAMPLE
span = slice(2000, 3500)
ms = np.arange(T_SIM)[span]
fig, axes = plt.subplots(
    2, 1, figsize=(12, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)
axes[0].plot(
    ms,
    target(test[k : k + 1])[0, span] + OFFSET,
    color=COLORS["dec"],
    lw=1.2,
    label="the simulated cell",
)
axes[0].plot(
    ms, tcn_voltage[k, span] + OFFSET, color=COLORS["enc"], lw=1, label="the network"
)
axes[0].plot(
    ms,
    linear_voltage[k, span] + OFFSET,
    color=COLORS["muted"],
    lw=0.8,
    ls="--",
    label="linear model",
)
axes[0].set_ylabel("mV, capped at −55")
axes[0].legend(loc="upper left", ncol=3)
axes[1].plot(ms, tcn_spikes[k, span], color=COLORS["enc"], lw=1)
for t_spike in np.nonzero(test[k]["spikes"][span])[0]:
    axes[1].axvline(ms[0] + t_spike, color=COLORS["dec"], lw=1, alpha=0.6)
axes[1].set_ylabel("spike probability")
axes[1].set_xlabel("ms")
axes[0].set_title("The network predicts the cell millisecond by millisecond")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-08.png" alt="Сеть повторяет клетку миллисекунда за миллисекундой. Вверху потенциал сомы, срезанный на −55 мВ: малиновая линия показывает клетку, бирюзовая сеть, серый пунктир линейную модель. Внизу вероятность спайка, которую предсказала сеть, а малиновые вертикали отмечают настоящие спайки" loading="lazy">

Пересадка удалась. На наших 256 тестовых симуляциях копия авторской сети на PyTorch получает AUC 0,9917 и объясняет 94,4 % дисперсии потенциала, а в препринте статьи стоят 0,9911 и 94,6 %. При 0,1 % ложных тревог она ловит 18 % спайков, вчетверо больше линейной модели.

На графике она взбирается на те вершины, которые линейная модель сплющила. Вероятность спайка у неё подскакивает там, где случились настоящие спайки, и ещё раз, под самый конец, понапрасну. К тому же она быстра: на 1536 секунд из жизни клетки у T4 уходит 12 секунд.

## 7. Кому понадобилась глубина
{: id="7-where-the-depth-comes-from"}

Сама по себе хорошая подгонка большой сети мало что доказывает: достаточно большую сеть можно подогнать к очень многому. Настоящий довод статьи держится на сравнении.

Авторы обучали сети разной глубины на двух вариантах одной клетки. Первый был полным, а во втором у возбуждающих синапсов оставили только AMPA-рецепторы. Лучшие результаты 174 таких сетей опубликованы вместе с данными.

Все AUC теснятся возле 1, поэтому на графике показано то, чего сетям до единицы не хватило, 1 − AUC, в логарифмическом масштабе.

```python
runs = pd.read_csv(dataset_file(TEST_SET, "Auxiliary/best_results_test_174_models.csv"))
runs = runs[runs["biophysical_model_type"].isin(["AMPA", "NMDA"])]
best_runs = runs.loc[
    runs.groupby(["biophysical_model_type", "NN_model_type", "NN_depth"])[
        "spikes AUC"
    ].idxmax()
]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
styles = {
    ("NMDA", "TCN"): (COLORS["dec"], "-"),
    ("NMDA", "FCN"): (COLORS["dec"], ":"),
    ("AMPA", "TCN"): (COLORS["att"], "-"),
    ("AMPA", "FCN"): (COLORS["att"], ":"),
}
for (cell, net), group in best_runs.groupby(["biophysical_model_type", "NN_model_type"]):
    colour, style = styles[(cell, net)]
    receptors = "with NMDA" if cell == "NMDA" else "AMPA only"
    label = f"{receptors}, {'temporal conv' if net == 'TCN' else 'fully connected'}"
    ax.plot(
        group["NN_depth"],
        1 - group["spikes AUC"],
        style,
        marker="o",
        color=colour,
        label=label,
    )
one_layer = (
    1
    - best_runs.query(
        "biophysical_model_type == 'AMPA' and NN_model_type == 'FCN' and NN_depth == 1"
    )["spikes AUC"].item()
)
ax.axhline(one_layer, color=COLORS["att"], lw=0.8, ls="--")
ax.text(
    2.6,
    one_layer * 0.97,
    "AMPA only, one hidden layer",
    color=COLORS["att"],
    va="top",
    fontsize=9,
)
ax.set_yscale("log")
ax.set_xlabel("layers")
ax.set_ylabel("1 − AUC of the spikes")
ax.legend()
ax.set_title("The cell with NMDA receptors needs depth")
plt.show()
table(
    best_runs.pivot_table(
        index="NN_depth",
        columns=["biophysical_model_type", "NN_model_type"],
        values="spikes AUC",
    ),
    digits=4,
)
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-09.png" alt="Клетке с NMDA-рецепторами нужна глубина. Слева направо растёт число слоёв, снизу вверх 1 − AUC спайков в логарифмическом масштабе. Малиновые линии показывают клетку с NMDA-рецепторами, фиолетовые клетку с одними AMPA-рецепторами, сплошные относятся к временным свёрточным сетям, точечные к полносвязным. Тонкий пунктир отмечает ошибку одного скрытого слоя на клетке без NMDA, и на клетке с NMDA сети впервые опускаются до неё при пяти слоях" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;TCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;TCN&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9802</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9946</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9884</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9873</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9899</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9876</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9902</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9945</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9961</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9956</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9898</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9926</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9964</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9924</td></tr></tbody></table></div>

С одними AMPA-рецепторами полносвязная сеть уже при одном скрытом слое доходит до AUC 0,9913, и новые слои добавляют мало. Верните NMDA-рецепторы на место, и у такой же однослойной сети ошибка вырастет больше чем вдвое (AUC 0,9802).

Чтобы спустить ошибку до уровня, который без NMDA-рецепторов даётся одному слою, нужно пять слоёв временно́й свёртки. И даже лучшая сеть для полной клетки, семислойная (0,9926), уступает двухслойной на клетке без NMDA. Выходит, глубина нужна ради того самого рецептора, который перемножает сигналы в дендритах.

Сети авторов учились сутками. У нас в запасе минуты, поэтому устроим честную гонку: одни и те же данные, одни и те же пять минут на T4 и две сети, в одной слой единственный, в другой их семь.

Обе начинают со случайных весов, видят одни и те же десять обучающих файлов, 2,1 часа из жизни клетки, и учатся с AdamW и косинусным расписанием скорости обучения. Функция потерь взята из статьи: бинарная перекрёстная энтропия на спайках плюс квадрат ошибки потенциала с весом 0,02.

```python
def train_tcn(model, sims, minutes, lr=3e-3, batch=64, length=500):
    """Train on random 500 ms windows of the training simulations for a fixed time."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    budget, start, steps, curve = minutes * 60, time.time(), 0, []
    model.train()
    while (elapsed := time.time() - start) < budget:
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * elapsed / budget))
        chosen = [sims[i] for i in np.random.randint(0, len(sims), batch)]
        t0 = np.random.randint(0, T_SIM - length)
        x = dense(chosen, t0, length)
        spikes = torch.from_numpy(
            np.stack([s["spikes"][t0 : t0 + length] for s in chosen])
        ).to(device)
        voltage = torch.from_numpy(target(chosen)[:, t0 : t0 + length]).to(device)
        w = (
            model.window
        )  # the first outputs of a window see zeros where the past should be: skip them
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(x)
        loss = F.binary_cross_entropy_with_logits(
            s.float()[:, w:], spikes[:, w:]
        ) + 0.02 * F.mse_loss(v.float()[:, w:], voltage[:, w:])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        steps += 1
        if steps % 25 == 0:
            curve.append((elapsed / 60, loss.item()))
    return steps, np.array(curve)


MINUTES = 0.2 if SMOKE else 5
curves = {}
for depth in [1, 7]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = TCN(depth=depth).to(device)
    steps, curves[depth] = train_tcn(model, train, MINUTES)
    results[f"trained here, {depth} layer{'s' if depth > 1 else ''}"] = score(
        *predict(model, test)
    )
    print(
        f"depth {depth}: {steps} steps, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )
    del model
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>depth 1: 3499 steps, 7,361,922 parameters
depth 7: 2690 steps, 9,232,002 parameters</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8360</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9507</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9180</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for depth, colour in [(1, COLORS["muted"]), (7, COLORS["enc"])]:
    c = curves[depth]
    if len(c) < 9:  # a smoke run trains for seconds only
        continue
    smooth = np.convolve(c[:, 1], np.ones(8) / 8, mode="valid")
    ax.plot(
        c[7:, 0], smooth, color=colour, label=f"{depth} layer{'s' if depth > 1 else ''}"
    )
ax.set_xlabel("minutes of training")
ax.set_ylabel("training loss")
ax.legend()
ax.set_title("Two networks race on the same minutes")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-10.png" alt="За одни и те же пять минут глубокая сеть уходит вперёд. Слева направо идут минуты обучения, снизу вверх растёт потеря на обучающих данных. Серая линия однослойной сети после второй минуты почти не опускается, бирюзовая линия семислойной продолжает идти вниз до самого конца" loading="lazy">

Гонку выигрывает глубина. Через пять минут семислойная сеть доходит до AUC 0,951 и ловит 12 % спайков при 0,1 % ложных тревог, а её потеря в конце всё ещё снижается. У однослойной она со второй минуты топчется на месте.

У однослойной сети 7,4 млн весов против 9,2 млн у глубокой. Потенциал она выучила лучше линейной модели (84 % против 73 %), но когда клетка сработает, так и не поняла: её AUC на спайках, 0,83, ниже, чем у линейной модели.

Сети из статьи учились сутками, и однослойные доходят на этой клетке до 0,98. Наша гонка показывает другое: насколько легче найти правила, по которым живёт клетка, если у сети есть глубина. На тех же данных и за то же время глубокая сеть проходит большую часть пути, а мелкая всё ещё ищет дорогу.

## 8. Чему научился первый слой
{: id="8-what-the-first-layer-learned"}

В первом слое авторской сети 128 фильтров, и каждый хранит узор по всем 1278 синапсам и последним 45 мс. Ответ фильтра высок, когда недавний вход похож на его узор.

Ниже показаны три фильтра из числа самых сильных, у каждого отдельно возбуждающая половина и тормозная. Строки соответствуют сегментам дендритов в том же порядке, что и на графике со спайками, а столбцы миллисекундам, отсчитанным в прошлое.

```python
kernel = (
    tcn.convs[0].weight.detach().float().cpu().numpy()
)  # (128 filters, 1278 synapses, 45 ms)
strength = np.abs(kernel).sum((1, 2))
print("the eight strongest filters:", np.argsort(-strength)[:8])
chosen = [89, 4, 66]  # three of them with the clearest structure
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
pattern_map = LinearSegmentedColormap.from_list(
    "weights", [COLORS["att"], COLORS["card"], COLORS["data"]]
)
for col, f in enumerate(chosen):
    limit = np.abs(kernel[f]).max()
    for row, (offset, label) in enumerate([(0, "excitatory"), (N_SEG, "inhibitory")]):
        ax = axes[row, col]
        ax.imshow(
            kernel[f, offset + order, ::-1],
            aspect="auto",
            cmap=pattern_map,
            vmin=-limit,
            vmax=limit,
            extent=(0, 45, N_SEG, 0),
            interpolation="nearest",
        )
        ax.axhline(basal, color=COLORS["ink"], lw=0.5)
        ax.grid(False)
        if col == 0:
            ax.set_ylabel(f"{label}\nbasal ↑  apical ↓")
        if row == 0:
            ax.set_title(f"filter {f}")
        if row == 1:
            ax.set_xlabel("ms into the past")
fig.suptitle("Three spatiotemporal templates of the first layer", y=1.0)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>the eight strongest filters: [  8 114  85  66   6   4  89 116]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-11.png" alt="Три пространственно-временных шаблона первого слоя. В столбцах фильтры 89, 4 и 66, вверху возбуждающие синапсы, внизу тормозные. Слева направо идут миллисекунды в прошлое, сверху вниз сегменты дендритов, над чертой базальные, под чертой апикальные. Охрой показаны положительные веса, фиолетовым отрицательные" loading="lazy">

Каждый шаблон охватывает всё дерево. Фильтр 89 засчитывает недавнее возбуждение с плюсом, а недавнее торможение с минусом. Насколько далеко назад он смотрит, зависит от того, где сидит синапс.

Возле сомы в счёт идут только последние несколько миллисекунд, а в дальнем конце апикального дендрита ещё важно то, что пришло 30 или 40 мс назад. Этого и следует ждать от длинного кабеля, который задерживает и размазывает всё, что попало в его дальний конец.

Фильтры 4 и 66 читают главным образом торможение, каждый со своими весами по дереву, а возбуждение почти не трогают. Так же авторы толкуют и весь первый слой: синаптическую интеграцию в ветвях дендритов «можно представить себе как сопоставление с набором пространственно-временных шаблонов»<sup class="cite">[<a href="#ref-1" id="cite-9" data-ref="1" aria-label="Источник 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

## 9. Как учиться без обратного распространения
{: id="9-learning-without-backpropagation"}

До сих пор все наши сети учились обратным распространением ошибки, на котором держатся и все современные. Для каждого веса этот алгоритм вычисляет, насколько изменилась бы ошибка, если бы изменился вес, и для этого отправляет ошибку по сети назад, слой за слоем. По дороге каждый слой умножает её на свои же прямые веса, только транспонированные.

Против этого последнего шага и возражает биология. Синапс в мозге передаёт сигнал в одну сторону, а нейрону, от которого сигнал пришёл, неоткуда узнать силу синапсов, которые его аксон образует дальше.

Чтобы в мозге работало обратное распространение, рядом с каждой прямой связью должна идти отдельная обратная, точно такой же силы, и это равенство нужно поддерживать всё время, пока обучение меняет обе. Стивен Гроссберг в 1987 году назвал это **проблемой переноса весов** (weight transport problem).

Двумя годами позже Фрэнсис Крик заметил, что обратное распространение, если понимать его буквально, требует, чтобы сведения шли по аксону назад<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Crick, F. (1989). The recent excitement about neural networks. Nature, 337, 129–132.">9</a>]</sup>, а такая ретроградная передача слишком медленна для этого дела. Да и взаимных связей от точки к точке, без которых обратному распространению не обойтись, в коре нет<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>.

В 2016 году Тимоти Лилликрап с коллегами испробовали самую грубую замену. Они отправляли ошибку назад через *постоянную случайную* матрицу $$B$$, поставленную на место $$W^\top$$, и саму $$B$$ никогда не обучали. Приём назвали **выравниванием по обратной связи** (feedback alignment), и он, как ни удивительно, сработал: на MNIST вышло 2,1 % ошибок на тестовых данных против 2,4 % у обратного распространения<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Lillicrap, T. P., Cownden, D., Tweed, D. B., &amp; Akerman, C. J. (2016). Random synaptic feedback weights support error backpropagation for deep learning. Nature Communications, 7, 13276.">11</a>]</sup>.

В том же году Арильд Нёкланн пошёл дальше и предложил **прямое выравнивание по обратной связи** (direct feedback alignment). Здесь ошибка с выхода идёт сразу в каждый скрытый слой через его собственную случайную матрицу, безо всякой цепочки от слоя к слою<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Nøkland, A. (2016). Direct feedback alignment provides learning in deep neural networks. NeurIPS 2016.">12</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/transport-light.png" width="760" alt="Три способа послать ошибку назад по сети с двумя скрытыми слоями. Обратное распространение спускает её через транспонированные прямые веса, а для этого обратный путь должен прямые веса знать. Выравнивание по обратной связи спускает её через постоянные случайные матрицы B. Прямое выравнивание отправляет ошибку выхода сразу в каждый скрытый слой через его собственную постоянную случайную матрицу, D1 или D2" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/transport-dark.png" width="760" alt="Три способа послать ошибку назад по сети с двумя скрытыми слоями. Обратное распространение спускает её через транспонированные прямые веса, а для этого обратный путь должен прямые веса знать. Выравнивание по обратной связи спускает её через постоянные случайные матрицы B. Прямое выравнивание отправляет ошибку выхода сразу в каждый скрытый слой через его собственную постоянную случайную матрицу, D1 или D2" loading="lazy">

Как случайная обратная связь может чему-то научить? Лилликрап отвечает геометрией. Годится любая обратная связь, лишь бы её сигнал отклонялся меньше чем на 90° от того, который прислало бы обратное распространение: тогда обновление весов в среднем всё равно ведёт под гору.

Поначалу сигнал случайной $$B$$ отклонён примерно на 90°. Но прямые веса учатся у этого сигнала и мало-помалу выстраиваются вдоль $$B$$, пока обратная связь не подойдёт к настоящему градиенту достаточно близко, чтобы от неё был толк.

Все четыре правила обучения мы напишем вручную, без автоматического дифференцирования. Сеть возьмём с двумя скрытыми слоями по 256 нейронов с tanh, а учить её будем на Fashion-MNIST, 70 000 маленьких фотографий одежды в десяти классах. Четвёртое правило контрольное. Оно обучает только выходной слой, а оба скрытых оставляет случайными, и по нему видно, много ли прибавляет их обучение.

```python
FASHION = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"


def idx_file(name, offset):
    """One of the four gzipped files of Fashion-MNIST: a short header, then bytes."""
    raw = gzip.decompress(fetch(f"{FASHION}/{name}.gz", DATA / f"{name}.gz").read_bytes())
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


x_train = idx_file("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_train = idx_file("train-labels-idx1-ubyte", 8).long()
x_test = idx_file("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_test = idx_file("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    x_train, y_train = x_train[:6000], y_train[:6000]
SIZES = [784, 256, 256, 10]


def angle(a, b):
    """The angle between two arrays, read as long vectors, in degrees."""
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


@torch.no_grad()
def learn(rule, epochs=20, lr=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    b = [torch.zeros(SIZES[i + 1], device=device) for i in range(3)]
    B = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    D = [
        (torch.randn(10, SIZES[i + 1], generator=g) / 10**0.5).to(device) for i in range(2)
    ]
    history = []
    for epoch in range(epochs):
        signal = []
        for k, batch in enumerate(torch.randperm(len(x_train), device=device).split(128)):
            h0 = x_train[batch]
            h1 = torch.tanh(h0 @ W[0].T + b[0])
            h2 = torch.tanh(h1 @ W[1].T + b[1])
            error = (
                torch.softmax(h2 @ W[2].T + b[2], 1) - F.one_hot(y_train[batch], 10).float()
            ) / len(batch)
            true_signal = (error @ W[2]) * (
                1 - h2**2
            )  # what backprop sends to the last hidden layer
            if rule == "backprop":
                d2 = true_signal
                d1 = (d2 @ W[1]) * (1 - h1**2)
            elif rule == "feedback alignment":
                d2 = (error @ B[2]) * (1 - h2**2)
                d1 = (d2 @ B[1]) * (1 - h1**2)
            elif rule == "direct feedback alignment":
                d2 = (error @ D[1]) * (1 - h2**2)
                d1 = (error @ D[0]) * (1 - h1**2)
            else:  # output layer only
                d2 = d1 = None
            if rule in ("feedback alignment", "direct feedback alignment") and k % 50 == 0:
                signal.append(angle(d2, true_signal))
            W[2] -= lr * error.T @ h2
            b[2] -= lr * error.sum(0)
            if d2 is not None:
                W[1] -= lr * d2.T @ h1
                b[1] -= lr * d2.sum(0)
                W[0] -= lr * d1.T @ h0
                b[0] -= lr * d1.sum(0)
        logits = (
            torch.tanh(torch.tanh(x_test @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]
        )
        feedback = {"feedback alignment": B[2], "direct feedback alignment": D[1]}.get(rule)
        history.append(
            {
                "epoch": epoch + 1,
                "accuracy": (logits.argmax(1) == y_test).float().mean().item(),
                "forward vs feedback, °": angle(W[2], feedback)
                if feedback is not None
                else np.nan,
                "signal vs backprop, °": np.mean(signal) if signal else np.nan,
            }
        )
    return pd.DataFrame(history)


RULES = ["backprop", "feedback alignment", "direct feedback alignment", "output layer only"]
histories = {rule: learn(rule, epochs=2 if SMOKE else 20) for rule in RULES}
final = pd.DataFrame({rule: h.iloc[-1] for rule, h in histories.items()}).T.drop(
    columns="epoch"
)
final["accuracy"] *= 100
table(final.rename(columns={"accuracy": "test accuracy, %"}), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">test accuracy, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">forward vs feedback, °</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">signal vs backprop, °</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
palette = dict(zip(RULES, [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["muted"]]))
for rule, h in histories.items():
    axes[0].plot(h["epoch"], h["accuracy"] * 100, color=palette[rule], label=rule)
    if rule in ("feedback alignment", "direct feedback alignment"):
        axes[1].plot(
            h["epoch"],
            h["forward vs feedback, °"],
            color=palette[rule],
            label=f"{rule}, weights",
        )
        axes[1].plot(
            h["epoch"],
            h["signal vs backprop, °"],
            color=palette[rule],
            ls="--",
            label=f"{rule}, teaching signal",
        )
for ax in axes:
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("test accuracy, %")
axes[0].legend()
axes[0].set_title("Four learning rules on Fashion-MNIST")
axes[1].axhline(90, color=COLORS["line"], lw=1)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("degrees")
axes[1].legend(fontsize=8)
axes[1].set_title("Random feedback and the forward weights align")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-12.png" alt="Случайная обратная связь учит сеть почти так же хорошо, как обратное распространение. Слева точность на тестовых данных по эпохам: бирюзовая линия показывает обратное распространение, фиолетовая выравнивание по обратной связи, охристая прямое выравнивание, серая обучение одного выходного слоя. Справа углы в градусах: сплошные линии показывают угол между прямыми весами и матрицей обратной связи, штриховые между обучающим сигналом и тем, который прислало бы обратное распространение, и все четыре угла уменьшаются" loading="lazy">

Три правила, которые обучают скрытые слои, через 20 эпох приходят почти к одному: у обратного распространения 86,6 %, у выравнивания по обратной связи 85,7 %, у прямого выравнивания 87,7 %. Если обучать только выходной слой поверх случайных скрытых, дело останавливается на 81,2 %, так что случайная обратная связь скрытые слои всё-таки чему-то учит.

Как ей это удаётся, видно по углам. Две случайные матрицы такого размера поначалу стоят друг к другу примерно под 90°. После первой эпохи прямые веса выходного слоя отклоняются от матрицы обратной связи на 71° при выравнивании по обратной связи и на 63° при прямом выравнивании, а после двадцатой уже только на 56° и 48°.

Вместе с ними поворачивает и обучающий сигнал, который приходит в последний скрытый слой. Под конец он отклоняется от сигнала обратного распространения на 52° и 47°, а для обучения довольно и того, чтобы угол был меньше 90°. Сеть гнёт собственные прямые веса до тех пор, пока постоянная случайная обратная связь не станет сносным приближением градиента.

У этого фокуса есть пределы. Через четыре года группа Лилликрапа вернулась к своей идее и предупредила, что «для обучения сетей поглубже случайных весов обратной связи может и не хватить».

Авторы предположили, что обратные связи могут менять активность нейронов, а разница в этой активности, посчитанная на месте, способна нести сигнал об ошибке, похожий на сигнал обратного распространения<sup class="cite">[<a href="#ref-10" id="cite-14" data-ref="10" aria-label="Источник 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>. Как кора раздаёт синапсам заслуги и вину, до сих пор неизвестно.

## 10. Правило Хебба находит узор без подсказок
{: id="10-hebbs-rule-finds-the-structure-of-the-input"}

Выравниванию по обратной связи всё ещё нужен сигнал об ошибке, и какой-то обратный путь должен его доставить. Самому старому правилу обучения в нейронауке не нужно ни того ни другого.

Дональд Хебб записал его в 1949 году: «Если аксон клетки A расположен достаточно близко, чтобы возбудить клетку B, и раз за разом или постоянно участвует в её срабатывании, то в одной из этих клеток или в обеих начинается некий процесс роста или меняется обмен веществ, и клетка A, одна из тех, что возбуждают B, делает это всё успешнее» (Hebb, 1949, с. 62).

Лозунг «клетки, которые вместе срабатывают, вместе и связываются» появился через 43 года, сначала у Зигрид Лёвель и Вольфа Зингера, потом у Карлы Шац<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Источник 13: Löwel, S., &amp; Singer, W. (1992). Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity. Science, 255, 209–212.">13</a>, <a href="#ref-14" id="cite-16" data-ref="14" aria-label="Источник 14: Shatz, C. J. (1992). The developing brain. Scientific American, 267(3), 60–67.">14</a>]</sup>. С тех пор правило нашли в синапсах опытным путём, и оказалось, что многое в нём решает время.

В культуре нейронов гиппокампа вход, который срабатывал не раньше чем примерно за 20 мс до спайка клетки, усиливался, а вход, который опаздывал и срабатывал в ближайшие 20 мс после спайка, слабел<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Источник 15: Bi, G., &amp; Poo, M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. Journal of Neuroscience, 18(24), 10464–10472.">15</a>]</sup>.

В самом простом виде, $$\Delta w = \eta\, x\, y$$ для входа $$x$$ и выхода $$y$$, правило растит веса без предела. Эркки Ойя добавил в него забывание, которое держит их в узде, и доказал, что одиночный линейный нейрон, обученный по этому правилу, находит первую главную компоненту своего входа<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Источник 16: Oja, E. (1982). Simplified neuron model as a principal component analyzer. Journal of Mathematical Biology, 15, 267–273.">16</a>]</sup>, то есть направление, вдоль которого вход меняется сильнее всего.

$$\Delta w = \eta\, y\,(x - y\,w), \qquad y = w^\top x.$$

Все величины здесь местные: синапсу нужны только его вход, выход клетки и собственный вес. Скормим нейрону кусочки 12×12 пикселей, вырезанные из 24 тестовых фотографий Kodak. На странице, откуда их скачивает ноутбук, сказано, что Kodak разрешила пользоваться ими без ограничений.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    path = fetch(
        f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", DATA / f"kodim{n:02d}.png"
    )
    kodak.append(np.asarray(Image.open(path).convert("L"), np.float32) / 255)
rng = np.random.default_rng(SEED)
P = 12


def patches(images, n=60000):
    rows = []
    for _ in range(n):
        image = images[rng.integers(len(images))]
        y, x = rng.integers(0, image.shape[0] - P), rng.integers(0, image.shape[1] - P)
        rows.append(image[y : y + P, x : x + P].ravel())
    return torch.from_numpy(np.stack(rows)).to(device)


raw = patches(kodak)
raw = raw - raw.mean(1, keepdim=True)  # each patch loses its mean brightness
raw = raw / raw.std()
components = torch.linalg.svd(raw, full_matrices=False)
share = (components.S**2 / (components.S**2).sum()).cpu().numpy()
print("variance share of the first eight components:", share[:8].round(3))

torch.manual_seed(SEED)
w = torch.randn(P * P, device=device)
w /= w.norm()
plane = components.Vh[:2]  # the first two principal components
track = []
for k in range(20000 if SMOKE else 120000):
    x = raw[k % len(raw)]
    y = x @ w
    w += 0.0002 / (1 + k / 20000) * y * (x - y * w)
    if k % 1000 == 0:
        unit = w / w.norm()
        track.append(
            (k, abs(float(plane[0] @ unit)), float((plane @ unit).norm()), float(w.norm()))
        )
track = np.array(track)
print(f"after {k + 1:,} patches the weights have length {track[-1, 3]:.3f}")
print(
    f"cosine with the first component {track[-1, 1]:.2f}, "
    f"with the plane of the first two {track[-1, 2]:.2f}"
)

fig, axes = plt.subplots(
    1, 4, figsize=(12, 3), gridspec_kw={"width_ratios": [2.4, 1, 1, 1]}
)
axes[0].plot(
    track[:, 0] / 1000,
    track[:, 2],
    color=COLORS["enc"],
    label="in the plane of components 1 and 2",
)
axes[0].plot(
    track[:, 0] / 1000, track[:, 1], color=COLORS["muted"], label="along component 1 alone"
)
axes[0].set_xlabel("thousands of patches")
axes[0].set_ylabel("cosine")
axes[0].set_ylim(0, 1.05)
axes[0].legend(loc="lower right", fontsize=8)
for ax, image, name in zip(
    axes[1:], [w, plane[0], plane[1]], ["Oja's neuron", "component 1", "component 2"]
):
    limit = image.abs().max().item()
    ax.imshow(
        image.reshape(P, P).cpu().numpy(),
        cmap="gray",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    ax.set_axis_off()
    ax.set_title(name)
fig.suptitle("One Hebbian neuron finds the first principal component", y=1.04)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>variance share of the first eight components: [0.177 0.157 0.064 0.057 0.042 0.033 0.031 0.023]
after 120,000 patches the weights have length 1.003
cosine with the first component 0.99, with the plane of the first two 1.00</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-13.png" alt="Один нейрон с правилом Хебба находит первую главную компоненту. Слева идут тысячи показанных кусочков и растёт косинус: бирюзовая линия показывает, насколько веса лежат в плоскости двух первых компонент, серая, насколько они направлены вдоль первой. Справа веса нейрона Ойи и две первые компоненты в виде картинок, и нейрон похож на негатив первой компоненты" loading="lazy">

За тысячу-другую кусочков веса нейрона ложатся в плоскость двух первых компонент, а тысячам к десяти указывают уже вдоль первой, хотя по дороге несколько раз вильнули.

После 120 000 кусочков длина вектора весов равна 1,003, хотя никакой нормировки в правиле нет, а косинус с первой главной компонентой равен 0,99. На картинке у нейрона та же компонента с обратным знаком, но для линейного нейрона это одно и то же направление.

Первая компонента — это плавный переход яркости от верхнего края кусочка к нижнему. Вторая, тот же переход, повёрнутый на 90°, почти так же сильна: 15,7 % дисперсии против 17,7 %. Обе борются за нейрон, и побеждает первая, потому что ей досталось чуть больше.

Нейрон Ойи находит только первую компоненту. Правило Теренса Сэнгера, предложенное в 1989 году, обучает сразу целый ряд таких нейронов, где каждый вычитает то, что уже объяснили стоящие перед ним, и ряд находит компоненты по порядку<sup class="cite">[<a href="#ref-17" id="cite-19" data-ref="17" aria-label="Источник 17: Sanger, T. D. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. Neural Networks, 2(6), 459–473.">17</a>]</sup>. Правило по-прежнему местное: нейрону нужны его вход, его выход и выходы предыдущих нейронов.

```python
K = 16
torch.manual_seed(SEED)
W_hebb = torch.randn(K, P * P, device=device) * 0.05
for k in range(6000):
    X = raw[torch.randint(0, len(raw), (128,), device=device)]
    Y = X @ W_hebb.T
    W_hebb += 0.02 / (1 + k / 1500) * (Y.T @ X - torch.tril(Y.T @ Y) @ W_hebb) / 128
match = (W_hebb * components.Vh[:K]).sum(1).abs() / W_hebb.norm(dim=1)
print("cosine of each neuron with its principal component:", match.cpu().numpy().round(2))
print("variance share of each component, %:", (share[:K] * 100).round(1))


def tiles(filters, columns, title, size=0.9):
    filters = filters.reshape(len(filters), P, P)
    rows = int(np.ceil(len(filters) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * size, rows * size + 0.6))
    for ax, f in zip(np.ravel(axes), filters):
        limit = np.abs(f).max()
        ax.imshow(f, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    for ax in np.ravel(axes):
        ax.set_axis_off()
    fig.suptitle(title, y=1.0)
    plt.show()


tiles(
    np.concatenate([W_hebb.cpu().numpy(), components.Vh[:K].cpu().numpy()]),
    K,
    "Sixteen Hebbian neurons above, the principal components below",
)
```

<pre class="tfs-printed" markdown="0"><code>cosine of each neuron with its principal component: [0.99 1.   0.99 0.99 1.   1.   0.99 0.99 1.   0.99 0.99 0.98 0.97 0.69
 0.68 1.  ]
variance share of each component, %: [17.7 15.7  6.4  5.7  4.2  3.3  3.1  2.3  2.2  2.1  2.   1.5  1.5  1.4
  1.3  1.3]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-14.png" alt="Шестнадцать нейронов с правилом Хебба почти точно повторяют главные компоненты. Вверху узоры, которые выучили нейроны, внизу главные компоненты тех же кусочков. Почти все пары совпадают, иногда с обратным знаком, и только четырнадцатая с пятнадцатой расходятся" loading="lazy">

Шестнадцать нейронов с шестнадцатью местными правилами воспроизводят первые шестнадцать главных компонент, и у четырнадцати из них косинус не ниже 0,97. Четырнадцатая и пятнадцатая компоненты почти равны по силе, 1,4 % и 1,3 % дисперсии, и два их нейрона поделили эту пару между собой, с косинусами 0,69 и 0,68.

Набор для естественных картинок обычный: сначала плавные переходы, потом полосы всё большей частоты, и каждая раскинулась на весь кусочек. Лучше, чем сеть Сэнгера, сжать вход линейным кодом нельзя, если мерить по наименьшим квадратам. Это и значит слово «оптимальное» в названии его статьи.

Нейроны первичной зрительной коры ничуть на них не похожи. Дэвид Хьюбел и Торстен Визель обнаружили у кошки, что типичная клетка там отвечает на край или полоску в одном месте и одной ориентации<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Источник 18: Hubel, D. H., &amp; Wiesel, T. N. (1959). Receptive fields of single neurones in the cat&#x27;s striate cortex. Journal of Physiology, 148, 574–591.">18</a>, <a href="#ref-19" id="cite-21" data-ref="19" aria-label="Источник 19: Hubel, D. H., &amp; Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat&#x27;s visual cortex. Journal of Physiology, 160, 106–154.">19</a>]</sup>.

В 1996 году Бруно Ольсхаузен и Дэвид Филд спросили себя, какая цель обучения породила бы такие клетки, и ответ уместился в одну фразу: описать каждый кусочек хорошо, заняв как можно меньше нейронов. Их алгоритм обучения «вырабатывает полное семейство рецептивных полей, локализованных, ориентированных и полосовых, похожих на те, что есть в первичной зрительной коре»<sup class="cite">[<a href="#ref-20" id="cite-22" data-ref="20" aria-label="Источник 20: Olshausen, B. A., &amp; Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. Nature, 381, 607–609.">20</a>]</sup>.

Цель эта называется разреженным кодом. Каждый кусочек $$x$$ записывают суммой элементов словаря, $$x \approx \Phi a$$, и за всякий ненулевой коэффициент $$a$$ приходится платить:

$$\min_{a}\; \tfrac12 \lVert x - \Phi a\rVert^2 + \lambda \lVert a\rVert_1 .$$

Шаги чередуются. Для каждого батча кусочков алгоритм ISTA находит разреженные коэффициенты: сначала градиентный шаг, потом все коэффициенты поджимаются к нулю. После этого мы немного сдвигаем словарь, чтобы восстановление стало точнее.

Сдвиг словаря равен остатку, умноженному на активность, так что и здесь перед нами произведение в духе Хебба. Вслед за авторами мы сначала отбеливаем фотографии, то есть выравниваем их спектр, чтобы медленные крупные перепады яркости перестали заслонять всё остальное.

```python
whitened = []
for image in kodak:
    fy, fx = np.meshgrid(
        np.fft.fftfreq(image.shape[0]), np.fft.fftfreq(image.shape[1]), indexing="ij"
    )
    f = np.sqrt(fx**2 + fy**2)
    flat = np.real(
        np.fft.ifft2(np.fft.fft2(image - image.mean()) * f * np.exp(-((f / 0.4) ** 4)))
    )
    whitened.append((flat / flat.std()).astype(np.float32))
white = patches(whitened)
ATOMS, LAMBDA = 144, 0.5
torch.manual_seed(SEED)
Phi = torch.randn(P * P, ATOMS, device=device)
Phi /= Phi.norm(dim=0, keepdim=True)
for k in range(200 if SMOKE else 2000):
    x = white[torch.randint(0, len(white), (256,), device=device)]
    a = torch.zeros(256, ATOMS, device=device)
    step = 1 / torch.linalg.matrix_norm(Phi, 2) ** 2
    for _ in range(60):  # ISTA: a gradient step, then shrink towards zero
        a = a - step * (a @ Phi.T - x) @ Phi
        a = torch.sign(a) * torch.clamp(a.abs() - LAMBDA * step, min=0)
    Phi += 0.2 / (1 + k / 1000) * (x - a @ Phi.T).T @ a / 256
    Phi /= Phi.norm(dim=0, keepdim=True)
active = (a.abs() > 1e-6).float().mean().item()
residual = ((x - a @ Phi.T).pow(2).sum() / x.pow(2).sum()).item()
print(
    f"{active:.0%} of the {ATOMS} coefficients active per patch, "
    f"{residual:.1%} of the patch left unexplained"
)
tiles(
    Phi.T.cpu().numpy(),
    18,
    "A sparse code for photographs, 144 learned elements",
    size=0.62,
)
```

<pre class="tfs-printed" markdown="0"><code>17% of the 144 coefficients active per patch, 7.8% of the patch left unexplained</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/ru/output-15.png" alt="Из фотографий получился словарь краёв и полосок, 144 выученных элемента. Почти на каждой плитке короткий край или полоска в своём месте и под своим углом, а на нескольких просто плавное пятно" loading="lazy">

При λ = 0,5 у обычного кусочка активны около 17 % из 144 коэффициентов, и восстановление оставляет необъяснёнными 8 % кусочка. Всё это делалось ради словаря, он и показан на картинке.

Почти каждый его элемент оказался коротким краем или полоской. Он занимает лишь часть кусочка, держится одной ориентации, с одной стороны светлый, с другой тёмный: это те самые локализованные, ориентированные, полосовые рецептивные поля из статьи.

О краях алгоритм ничего не знает. Они возникают из самих фотографий и из требования описывать каждую малым числом элементов. Несколько элементов так и остались плавными пятнами и несут медленные перепады, которые уцелели после отбеливания.

## 11. Двадцать ватт
{: id="11-twenty-watts"}

За разреженные коды говорит и довод, от которого мозгу не отмахнуться: спайки стоят энергии. Мозг человека составляет 2 % массы тела, а сжигает около 20 % его энергии, примерно 20 Вт<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Источник 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

Из энергии, которая уходит в коре на передачу сигналов, половину забирают постсинаптические рецепторы глутамата, 21 % потенциалы действия, а 20 % поддержание потенциала покоя<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Источник 22: Howarth, C., Gleeson, P., &amp; Attwell, D. (2012). Updated energy budgets for neural computation in the neocortex and cerebellum. Journal of Cerebral Blood Flow &amp; Metabolism, 32(7), 1222–1232.">22</a>]</sup>.

По оценке Питера Ленни, из-за такой цены одновременно «заметно активными» могут быть лишь немногие нейроны, «возможно, меньше 1 %»<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Источник 23: Lennie, P. (2003). The cost of cortical computation. Current Biology, 13(6), 493–497.">23</a>]</sup>. Плотный код, при котором большинство нейронов занято почти всё время, мозгу не по карману.

О масштабе можно судить по нашей замене для одного нейрона. Вот во что обходится её работа.

```python
macs_per_ms = sum(
    conv.in_channels * conv.out_channels * conv.kernel_size[0] for conv in tcn.convs
)
speed = len(test) * T_SIM / 1000 / seconds
cortex = 0.19 * 86.1e9  # neurons in the human cerebral cortex (Azevedo et al., 2009)
print(f"one neuron, one millisecond: {macs_per_ms / 1e6:.1f} million multiply-adds")
print(f"this GPU runs the network {speed:,.0f} times faster than the cell lives")
print(
    f"a cortex of {cortex / 1e9:.1f} billion such neurons: "
    f"{cortex * macs_per_ms * 1000 * 2:.1e} operations per second"
)
```

<pre class="tfs-printed" markdown="0"><code>one neuron, one millisecond: 9.2 million multiply-adds
this GPU runs the network 128 times faster than the cell lives
a cortex of 16.4 billion such neurons: 3.0e+20 operations per second</code></pre>

Миллисекунда жизни одного нейрона стоит сети 9,2 млн умножений со сложением, и T4 считает её в 128 раз быстрее, чем живёт клетка.

Теперь возьмём все 16 млрд нейронов коры человека и предположим, что каждый сложен так же, как эта клетка пятого слоя, и ничуть не сложнее. Счёт выйдет около 3 × 10²⁰ операций в секунду.

У T4 в паспорте стоит 65 трлн операций половинной точности в секунду, и это в самом лучшем случае. Значит, на кору понадобилось бы миллионов пять таких видеокарт, и потребляли бы они больше 300 мегаватт. Сама кора обходится примерно 3 ваттами из тех 20, которые тратит мозг<sup class="cite">[<a href="#ref-21" id="cite-26" data-ref="21" aria-label="Источник 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

Сравнение грубое в обе стороны. Есть модели нейрона куда дешевле нашей сети, и многие клетки коры проще пирамиды пятого слоя, зато настоящая кора во время работы ещё и учится.

И всё равно разрыв выходит примерно в восемь порядков. Отчасти дело в том, за что платит каждая сторона. GPU платит за каждое умножение со сложением в каждом элементе каждую миллисекунду.

Кора платит за спайки и за активные синапсы, а большинство своих нейронов держит в тишине. По оценке Ленни, одновременно заметно активны меньше 1 %, тогда как наш разреженный код для фотографий тратит на кусочек 17 % своих элементов. До мозговой бережливости ему ещё далеко.

## Что этот урок добавляет к карте ума
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Мы проверяли утверждение, что искусственные сети годятся в модели мозга сразу по двум статьям: их элементы похожи на нейроны, а правило обучения на то, как учится мозг.

Доводы против него занимают почти весь урок. У точечного нейрона нет дендритов, а клетка коры немалую часть вычислений ведёт в них: NMDA-спайки вспыхивают в отдельных ветках, апикальный пучок и сома замечают, что их входы совпали. А ток адаптации даёт клетке память о последних нескольких сотнях миллисекунд.

Чтобы скопировать одну клетку из симуляции, понадобилась сеть из семи слоёв, и глубина эта нужна ради NMDA-рецепторов. Обратному распространению, которым обучены все сети, заменявшие клетку, требуется зеркальный обратный путь, а его в коре нет.

Доводы в пользу утверждения тоже настоящие, но скромнее. Достаточно глубокая искусственная сеть оказалась превосходной моделью нейрона, потому пересадка и удалась.

Правила обучения, которые мозгу по силам, учат вещам вполне настоящим: на Fashion-MNIST случайная обратная связь разошлась с обратным распространением на один-два пункта, а правила Хебба нашли структуру фотографий. На глубоких сетях они пока отстают, о чём предупреждают и сами авторы.

Сегодняшний ИИ получает здесь отметку *нет*. Его сети собраны из элементов, которые намного проще нейрона, и обучены правилом, которое мозгу в буквальном виде не выполнить. Сходство, за которое нейронные сети получили своё имя, живёт на уровне сетей из элементов, а внутри одной клетки у них мало общего.

<div class="callout" markdown="1">
<p class="callout-label">Для философов</p>

Сеть из семи слоёв предсказывает клетку почти безупречно, а сама по себе объясняет мало: модель может воспроизвести систему и ничего не сказать о том, почему та ведёт себя так, а не иначе. Понимание в этой истории пришло из сравнения. Авторы убрали из клетки одну деталь, NMDA-рецепторы, и увидели, как рухнула потребность в глубине.
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/ru/mind-map-light.png" width="760" alt="Карта ума после второго урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены две: «язык в коре» с отметкой «отчасти» и «нейроны и обучение» с отметкой «нет»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/ru/mind-map-dark.png" width="760" alt="Карта ума после второго урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены две: «язык в коре» с отметкой «отчасти» и «нейроны и обучение» с отметкой «нет»" loading="lazy">

В следующем уроке мы перейдём от одной клетки к тому, что делает со своим входом вся кора. Когда мозг воспринимает мир, он соединяет показания органов чувств с тем, чего и так ожидает, и на зрительных иллюзиях эти ожидания видны за работой.

## Источники
{: id="references"}

1. {:#ref-1} Beniaguev, D., Segev, I., & London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). *Neuron*, 109(17), 2727–2739. Препринт: [bioRxiv 613141](https://doi.org/10.1101/613141). Данные: [NMDA test data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-test-data) и [NMDA train data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-train-data), CC BY-SA 4.0. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics*, 5(4), 115–133. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Jahr, C. E., & Stevens, C. F. (1990). [Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics](https://doi.org/10.1523/JNEUROSCI.10-09-03178.1990). *Journal of Neuroscience*, 10(9), 3178–3182. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Schiller, J., Major, G., Koester, H. J., & Schiller, Y. (2000). [NMDA spikes in basal dendrites of cortical pyramidal neurons](https://doi.org/10.1038/35005094). *Nature*, 404, 285–289. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque's 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Hay, E., Hill, S., Schürmann, F., Markram, H., & Segev, I. (2011). [Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties](https://doi.org/10.1371/journal.pcbi.1002107). *PLoS Computational Biology*, 7(7), e1002107. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Larkum, M. E., Zhu, J. J., & Sakmann, B. (1999). [A new cellular mechanism for coupling inputs arriving at different cortical layers](https://doi.org/10.1038/18686). *Nature*, 398, 338–341. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Crick, F. (1989). [The recent excitement about neural networks](https://doi.org/10.1038/337129a0). *Nature*, 337, 129–132. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., & Hinton, G. (2020). [Backpropagation and the brain](https://doi.org/10.1038/s41583-020-0277-3). *Nature Reviews Neuroscience*, 21, 335–346. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Lillicrap, T. P., Cownden, D., Tweed, D. B., & Akerman, C. J. (2016). [Random synaptic feedback weights support error backpropagation for deep learning](https://doi.org/10.1038/ncomms13276). *Nature Communications*, 7, 13276. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Nøkland, A. (2016). [Direct feedback alignment provides learning in deep neural networks](https://arxiv.org/abs/1609.01596). *NeurIPS 2016*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Löwel, S., & Singer, W. (1992). [Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity](https://doi.org/10.1126/science.1372754). *Science*, 255, 209–212. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Shatz, C. J. (1992). [The developing brain](https://doi.org/10.1038/scientificamerican0992-60). *Scientific American*, 267(3), 60–67. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Bi, G., & Poo, M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). *Journal of Neuroscience*, 18(24), 10464–10472. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Oja, E. (1982). [Simplified neuron model as a principal component analyzer](https://doi.org/10.1007/BF00275687). *Journal of Mathematical Biology*, 15, 267–273. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Sanger, T. D. (1989). [Optimal unsupervised learning in a single-layer linear feedforward neural network](https://doi.org/10.1016/0893-6080%2889%2990044-0). *Neural Networks*, 2(6), 459–473. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148, 574–591. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160, 106–154. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Olshausen, B. A., & Field, D. J. (1996). [Emergence of simple-cell receptive field properties by learning a sparse code for natural images](https://doi.org/10.1038/381607a0). *Nature*, 381, 607–609. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Balasubramanian, V. (2021). [Brain power](https://doi.org/10.1073/pnas.2107022118). *PNAS*, 118(32), e2107022118. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Howarth, C., Gleeson, P., & Attwell, D. (2012). [Updated energy budgets for neural computation in the neocortex and cerebellum](https://doi.org/10.1038/jcbfm.2012.35). *Journal of Cerebral Blood Flow & Metabolism*, 32(7), 1222–1232. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822%2803%2900135-0). *Current Biology*, 13(6), 493–497. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Allen Institute for Brain Science (2015). Allen Cell Types Database, human morphology and electrophysiology. [celltypes.brain-map.org](https://celltypes.brain-map.org/data). На рисунке [образец 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210). Изображения по этим данным: Allen Institute.
25. {:#ref-25} Berg, J., Sorensen, S. A., Ting, J. T., et al. (2021). [Human neocortical expansion involves glutamatergic neuron diversification](https://doi.org/10.1038/s41586-021-03813-8). *Nature*, 598, 151–158.
26. {:#ref-26} Rosenblatt, F. (1958). [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386–408.
27. {:#ref-27} Major, G., Larkum, M. E., & Schiller, J. (2013). [Active properties of neocortical pyramidal neuron dendrites](https://doi.org/10.1146/annurev-neuro-062111-150343). *Annual Review of Neuroscience*, 36, 1–24.
28. {:#ref-28} Lapicque, L. (1907). Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635.
29. {:#ref-29} Gerstner, W., Kistler, W. M., Naud, R., & Paninski, L. (2014). [*Neuronal Dynamics*](https://neuronaldynamics.epfl.ch/online/). Cambridge University Press.
30. {:#ref-30} Grossberg, S. (1987). [Competitive learning: from interactive activation to adaptive resonance](https://doi.org/10.1111/j.1551-6708.1987.tb00862.x). *Cognitive Science*, 11(1), 23–63.
31. {:#ref-31} Xiao, H., Rasul, K., & Vollgraf, R. (2017). [Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms](https://arxiv.org/abs/1708.07747). *arXiv*.
32. {:#ref-32} Hebb, D. O. (1949). *The Organization of Behavior: A Neuropsychological Theory*. Wiley.
33. {:#ref-33} Azevedo, F. A. C., Carvalho, L. R. B., Grinberg, L. T., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology*, 513(5), 532–541.
{: .tfs-refs}





Картинки и графики по симуляциям Бениагуева и соавторов (схема в начале урока, клетка в разделе 1, обложка и графики разделов 4–8) сделаны на основе их набора данных, открытого под лицензией CC BY-SA 4.0, и распространяются на тех же условиях, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

На графиках разделов 2 и 3 показаны данные Allen Cell Types Database, изображения принадлежат Allen Institute.

{% endraw %}
