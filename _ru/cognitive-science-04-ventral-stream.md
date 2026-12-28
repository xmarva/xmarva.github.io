---
layout: post
lang: ru
permalink: /ru/blog/2026/cognitive-science-04-ventral-stream/
title: "Видят ли нейросети мир так же, как мы?"
date: 2026-12-24 09:04:00
description: "Вентральный путь и модели зрения на Python. Кривые настройки, нейроны лиц, записи из коры макак, форма против текстуры и двадцать сетей от AlexNet до ViT-H"
tags: [cognitive-science, ventral-stream, inferior-temporal-cortex, vision-models, brain-score, representational-similarity-analysis, shape-bias, convolutional-networks, vision-transformers]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/04/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/04/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Вычислительная когнитивная наука</strong> · урок 4 из 21 · <a href="/teaching/computational-cognitive-science/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-04-the-ventral-stream">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c04_ventral_stream.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">код на GitHub</a></p>

Прежде чем спрашивать, как видит мир нейросеть, пришлось выяснить, как его видит кошка. В конце 1950-х Дэвид Хьюбел и Торстен Визель изо дня в день показывали пятнышки света клеткам кошачьей зрительной коры, а клетки по большей части хранили равнодушие.

Однажды, промучившись несколько часов с клеткой, которая не отзывалась ни на что, они вставляли в офтальмоскоп стеклянную пластинку с чёрным пятнышком, «и вдруг клетка застрочила из динамика, как пулемёт». Пятнышко было ни при чём.

Сработал край пластинки. Он отбрасывал «слабую, но резкую тень, прямую тёмную линию на светлом фоне. Она-то клетке и была нужна, да притом только в одном узком диапазоне ориентаций»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Hubel, D. H. (1981). Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account. Nobel Lecture, 8 December 1981.">1</a>]</sup>.

С этой клетки и с тысяч других, которые записали вслед за ней, началось представление о зрении как об иерархии. Хьюбелу и Визелю оно принесло Нобелевскую премию.

В 1980 году Кунихико Фукусима построил по этой схеме сеть и назвал её неокогнитроном. Слои «S-клеток» и «C-клеток» повторяли в ней простые и сложные клетки Хьюбела и Визеля<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Fukushima, K. (1980). Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. Biological Cybernetics, 36(4), 193–202.">2</a>]</sup>. Потомки неокогнитрона, свёрточные сети, в 2012 году выиграли конкурс по распознаванию картинок ImageNet, а ещё через два года вернули нейронауке долг.

Дэн Яминс, Джим Дикарло и их коллеги учили сети узнавать предметы и ни разу не показали им ни одного нейрона. А верхний слой лучшей из этих сетей предсказал у нейронов нижневисочной коры (IT) обезьяны 48,5 % объяснимой дисперсии. Так называют ту часть разброса ответов, которую нельзя списать на шум. Модели, которые нейробиологи построили нарочно для этой задачи, предсказывали почти вдвое меньше<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., &amp; DiCarlo, J. J. (2014). Performance-optimized hierarchical models predict neural responses in higher visual cortex. PNAS, 111(23), 8619–8624.">3</a>]</sup>.

И чем лучше сеть узнавала предметы, тем точнее она предсказывала нейроны: корреляция между одним и другим составила 0,87.

Это было похоже на закон природы, и под него завели целую таблицу рекордов, Brain-Score. Сети с тех пор всё улучшались, а закон взял и кончился. Где именно, видно уже в первой статье о Brain-Score. Пока сети верно называли с первой попытки (это и есть точность top-1) меньше 70 % картинок ImageNet, корреляция между их точностью и сходством с мозгом равнялась 0,92, а выше этого порога становилась незначимой<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). Brain-Score: which artificial neural network for object recognition is most brain-like? bioRxiv, 407007.">4</a>]</sup>.

Через пять лет Дрю Линсли, Томас Серр и их коллеги сопоставили 135 сетей с записями из IT обезьян и вынесли диагноз прямо в заголовок статьи: «Глубокие нейросети, оптимизированные ради точности, эволюционируют во всё худшие модели нижневисочной зрительной коры»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

Тем временем Роберт Гайрхос с коллегами показали сети ResNet-50 силуэт кошки, обтянутый слоновьей кожей<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>. Люди говорят «кошка». Сеть говорит «слон».

В этом уроке мы повторим все эти открытия на исходных данных. У нас будут записи нейронов обезьян из лаборатории Дикарло, ответы IT людей и обезьян на 92 картинки Кригескорте и кошки Гайрхоса в слоновьей шкуре. Экзаменовать мы станем двадцать моделей зрения, от AlexNet до зрительного трансформера с 632 млн параметров.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Сеть, которую учат узнавать предметы, сама отращивает себе части вентрального пути, той дороги в коре, на которой мозг узнаёт увиденное. В ней заводятся нейроны, настроенные на ориентацию, и горизонтали с вертикалями им, как и мозгу, милее наклонных линий. Складывается иерархия: средние слои предсказывают область V4, слои поглубже предсказывают IT. У каждой категории предметов появляются свои нейроны, и если их отключить, сеть разучится узнавать эту категорию, а остальное почти не пострадает. Есть и нейроны лиц: с ними сеть находит лица, но одно от другого не отличает.

Сходство с мозгом росло вместе с точностью, пока не остановилось. От AlexNet до ViT-H точность на ImageNet поднялась на 29 процентных пунктов, а доля активности IT, которую предсказывают модели, сдвинулась лишь на несколько пунктов.

Люди судят о предмете по форме, сети большей частью по текстуре. Сети, обученные видеть форму, предсказывают IT ничуть не лучше остальных.

<div class="stats">
<div class="stat"><span class="stat-value">0,53–0,59</span><span class="stat-label">доля объяснимой дисперсии IT, которую предсказывают шестнадцать сетей ImageNet, от AlexNet с точностью top-1 56,5 % до ViT-H с 85,7 %</span></div>
<div class="stat"><span class="stat-value">21 %</span><span class="stat-label">ответов ResNet-50 следуют форме, когда форма спорит с текстурой; у людей таких ответов 96 %</span></div>
<div class="stat"><span class="stat-value">81 %</span><span class="stat-label">предпочтение формы у ResNet-50, обученной на Stylized-ImageNet; IT она предсказывает не лучше исходной, 0,570 против 0,575</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/ru/hero-light.png" width="760" alt="Вентральный путь макаки, а под ним ступени свёрточной сети. Вверху в ряд стоят четыре области коры, V1, V2, V4 и нижневисочная кора IT. Клетки V1 отвечают на края определённой ориентации, V2 на естественные текстуры, V4 на изгибы и части фигур, IT на целые предметы, например лица и руки, и на каждом шаге растёт рецептивное поле, то есть участок картинки, на который смотрит клетка. Внизу пять ступеней ResNet-50, обученной на ImageNet, от conv1 до layer4, и их нейроны тоже видят всё больший участок. Пунктир соединяет V4 с layer2, а IT с layer3, то есть каждую область с той ступенью, которая в этом уроке предсказывает её лучше всех" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/ru/hero-dark.png" width="760" alt="Вентральный путь макаки, а под ним ступени свёрточной сети. Вверху в ряд стоят четыре области коры, V1, V2, V4 и нижневисочная кора IT. Клетки V1 отвечают на края определённой ориентации, V2 на естественные текстуры, V4 на изгибы и части фигур, IT на целые предметы, например лица и руки, и на каждом шаге растёт рецептивное поле, то есть участок картинки, на который смотрит клетка. Внизу пять ступеней ResNet-50, обученной на ImageNet, от conv1 до layer4, и их нейроны тоже видят всё больший участок. Пунктир соединяет V4 с layer2, а IT с layer3, то есть каждую область с той ступенью, которая в этом уроке предсказывает её лучше всех" loading="lazy">

**Что мы сделаем**

1. Измерим, какую часть картинки видит каждая ступень ResNet-50, и получим вентральный путь в исполнении сети.
2. Повторим на её нейронах опыт Хьюбела и Визеля с решётками и найдём у сети ту же слабость к горизонтальным и вертикальным краям, что и у коры.
3. Откроем записи 168 точек в IT и 88 точек в V4 у двух обезьян и предскажем их по сети гребневой регрессией, которую сами же и напишем с нуля.
4. Найдём нейроны лиц в сети, которую лицам никто не учил, и отключим их.
5. Сравним, как раскладывают 92 предмета сеть, человеческая IT и IT обезьян.
6. Столкнём форму с текстурой на картинках Гайрхоса и посмотрим, чему поверят люди, а чему сеть.
7. Проведём через те же проверки двадцать моделей и узнаем, что можно купить за точность.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Записи, картинки и ответы людей ноутбук скачает из первоисточников сам, это примерно 450 МБ. Веса двадцати моделей тянут ещё гигабайт на 7, но каждую модель он удаляет, как только она отработала. На T4 весь прогон занимает минут 20.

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
import io
import math
import re
import tarfile
import time
import urllib.request
import warnings
import zipfile

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from IPython.display import display
from PIL import Image
from scipy.io import loadmat
from scipy.stats import spearmanr
from torchvision.models import convnext, efficientnet, mobilenetv3, regnet, resnet
from torchvision.models import vision_transformer

warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c04"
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

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Вентральный путь мозга и сети
{: id="1-the-ventral-stream"}

Свет попадает в глаз и дальше путешествует уже сигналом: через таламус в первичную зрительную кору, V1, на самом затылке. Оттуда расходятся две дороги.

В 1982 году Лесли Унгерлейдер и Мортимер Мишкин описали их как две зрительные системы коры. Дорсальный путь ведёт в теменную долю и выясняет, где что находится, вентральный ведёт в височную и выясняет, что это такое<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Ungerleider, L. G., &amp; Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, &amp; R. J. W. Mansfield (Eds.), Analysis of Visual Behavior (pp. 549–586). MIT Press. Summary: NIH Intramural Research Program.">7</a>]</sup>.

Десять лет спустя Мелвин Гудейл и Дэвид Милнер дали дорсальному пути новую должность, зрение для действия ([Goodale & Milner, 1992](https://doi.org/10.1016/0166-2236(92)90344-8)). Вентральный остался при прежней: он узнаёт предметы.

Идёт он от V1 через V2 и V4 к нижневисочной коре, IT. С каждым шагом клетки охватывают всё больший кусок поля зрения и становятся всё разборчивее. Клеткам V1 довольно края определённой ориентации.

Большинство клеток V2 откликается на естественные текстуры живее, чем на шум с тем же набором краёв, хотя клетки V1 разницы между ними не замечают<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., &amp; Movshon, J. A. (2013). A functional and perceptual signature of the second visual area in primates. Nature Neuroscience, 16(7), 974–981.">8</a>]</sup>. Клеткам V4 важно, как изогнут контур фигуры в определённом её месте<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Pasupathy, A., &amp; Connor, C. E. (2001). Shape representation in area V4: position-specific tuning for boundary conformation. Journal of Neurophysiology, 86(5), 2505–2519.">9</a>]</sup>.

В IT Чарльз Гросс с коллегами нашли клетки с большими рецептивными полями (так называют участок картинки, который видит клетка), и больше всего этим клеткам нравился силуэт руки<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Gross, C. G., Rocha-Miranda, C. E., &amp; Bender, D. B. (1972). Visual properties of neurons in inferotemporal cortex of the Macaque. Journal of Neurophysiology, 35(1), 96–111.">10</a>]</sup>. Роберт Дезимон с коллегами отыскали там клетки, которые отвечают на лица<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Desimone, R., Albright, T. D., Gross, C. G., &amp; Bruce, C. (1984). Stimulus-selective properties of inferior temporal neurons in the macaque. Journal of Neuroscience, 4(8), 2051–2062.">11</a>]</sup>. А Дорис Цао и её коллеги нашли с помощью фМРТ участок IT макаки, где лицам отдают предпочтение 97 % клеток, отзывающихся на зрительные стимулы<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., &amp; Livingstone, M. S. (2006). A cortical region consisting entirely of face-selective cells. Science, 311(5761), 670–674.">12</a>]</sup>. Лицевой участок есть и у людей, он называется веретенообразной областью лиц<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Kanwisher, N., McDermott, J., &amp; Chun, M. M. (1997). The fusiform face area: a module in human extrastriate cortex specialized for face perception. Journal of Neuroscience, 17(11), 4302–4311.">13</a>]</sup>.

Весь этот путь сигнал пробегает быстро. Человеку достаточно увидеть фотографию на 20 мс, чтобы сказать, есть ли на ней животное, а мозг его принимает это решение примерно за 150 мс<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Thorpe, S., Fize, D., &amp; Marlot, C. (1996). Speed of processing in the human visual system. Nature, 381, 520–522.">14</a>]</sup>.

По активности IT обезьяны можно прочесть, какой предмет перед ней, уже примерно через 100 мс после появления картинки<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: DiCarlo, J. J., Zoccolan, D., &amp; Rust, N. C. (2012). How does the brain solve visual object recognition? Neuron, 73(3), 415–434.">15</a>]</sup>.

Дикарло называет это *базовым узнаванием предметов* (core object recognition). За 100 мс сигнал едва успевает один раз подняться по иерархии снизу доверху. Поэтому сети, которые тоже считают за один проход, слой за слоем, с самого начала показались подходящей моделью.

Свёрточная сеть устроена по тому же плану. Каждый слой смотрит на предыдущий через маленькое окошко, а шаг свёртки (stride) и пулинг время от времени уменьшают карту вдвое, поэтому чем глубже сидит нейрон, тем больший кусок картинки ему виден. Весь урок мы будем работать с ResNet-50, обученной на ImageNet: в этой области она вроде дрозофилы у генетиков. Начнём с её рецептивных полей и измерим, из какого окна картинки сигнал может дойти до нейрона в конце каждой ступени. Свёртка $$k \times k$$ прибавляет к окну $$(k - 1)\,j$$ пикселей, где $$j$$ — шаг, накопленный к этому месту.

```python
def weights_of(chosen):
    path = fetch(chosen.url, chosen.url.split("/")[-1])
    return torch.load(path, map_location="cpu", weights_only=True)


def resnet50(weights="IMAGENET1K_V1"):
    model = torchvision.models.resnet50()
    if weights:
        model.load_state_dict(weights_of(torchvision.models.ResNet50_Weights[weights]))
    return model.eval().to(device)


net = resnet50()
field, jump, fields = 1, 1, {}
for name, module in net.named_modules():
    if isinstance(module, (nn.Conv2d, nn.MaxPool2d)) and "downsample" not in name:
        kernel = module.kernel_size
        stride = module.stride
        if isinstance(kernel, tuple):
            kernel, stride = kernel[0], stride[0]
        field = field + (kernel - 1) * jump
        jump = jump * stride
        fields[name.split(".")[0]] = field  # the stage this layer belongs to

shapes = {}
hooks = []
for stage in ["conv1", "layer1", "layer2", "layer3", "layer4"]:

    def remember(module, inputs, output, stage=stage):
        shapes[stage] = tuple(output.shape[1:])

    hooks.append(dict(net.named_modules())[stage].register_forward_hook(remember))
with torch.no_grad():
    net(torch.zeros(1, 3, 224, 224, device=device))
for hook in hooks:
    hook.remove()

rows = []
for stage, shape in shapes.items():
    rows.append(
        {
            "stage": stage,
            "output, channels × height × width": " × ".join(str(s) for s in shape),
            "receptive field, pixels": fields[stage],
            "degrees, if 224 pixels are 8°": round(fields[stage] * 8 / 224, 1),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stage</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output, channels × height × width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">receptive field, pixels</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">degrees, if 224 pixels are 8°</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64 × 112 × 112</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">256 × 56 × 56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">512 × 28 × 28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1024 × 14 × 14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2048 × 7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">427</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.20</td></tr></tbody></table></div>

От ступени к ступени карта сжимается со 112 × 112 позиций до 7 × 7, а число признаков растёт с 64 до 2048. Сеть понемногу выменивает *где* на *что*.

Окно вырастает с 7 пикселей до 427 и становится шире самой картинки. Впрочем, это окно теоретическое. От пикселей у его края к нейрону ведёт так мало путей, что они почти ничего не решают, и на деле поле меньше.

В последнем столбце пиксели пересчитаны в градусы поля зрения. Пересчёт годится для тех условий, в которых картинки показывали обезьянам: там каждая занимала 8°.

## 2. Опыт Хьюбела и Визеля на нейросети
{: id="2-hubel-and-wiesels-experiment-on-a-network"}

Первый слой ResNet состоит из 64 фильтров размером 7 × 7 пикселей в трёх цветах, выученных на фотографиях ImageNet. Каждый фильтр — это шаблон, который слой прикладывает к картинке место за местом.

```python
filters = net.conv1.weight.detach().cpu()
low = filters.amin(dim=(1, 2, 3), keepdim=True)
high = filters.amax(dim=(1, 2, 3), keepdim=True)
filters = (filters - low) / (high - low)
fig, axes = plt.subplots(4, 16, figsize=(9, 2.5))
for ax, one in zip(axes.flat, filters):
    ax.imshow(one.permute(1, 2, 0).numpy())
    ax.set_axis_off()
fig.suptitle("The 64 filters of ResNet-50's first layer", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-01.png" alt="Фильтры первого слоя ResNet-50, выученные на ImageNet. Их 64, в четыре ряда: большинство составлено из светлых и тёмных полос одной ориентации, остальные похожи на цветные пятна" loading="lazy">

Большинство фильтров полосатые: светлое рядом с тёмным, всё под одним углом, где помельче, где покрупнее. Остальные вышли цветными кляксами.

Полосок сети никто не заказывал. Точно такие рецептивные поля Хьюбел и Визель вычерчивали вручную, а авторы AlexNet обнаружили в первом слое своей сети то же самое, «разнообразные ядра, избирательные к частоте и ориентации, а также всевозможные цветные кляксы»<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Krizhevsky, A., Sutskever, I., &amp; Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. Advances in Neural Information Processing Systems, 25.">16</a>]</sup>.

Чтобы снять у клетки кривую настройки, физиолог показывает ей решётки, то есть полосы то под одним углом, то под другим, и чертит, как меняется частота разрядов. С нейронами сети мы поступим так же.

У решётки есть ориентация (0° у горизонтальных полос, 90° у вертикальных), ширина полос, которую мы задаём числом циклов на всю картинку, и фаза, то есть место, откуда полосы начинаются.

```python
ORIENTATIONS = np.arange(0, 180, 7.5)
CYCLES = [4, 8, 16, 32, 64]  # light-dark cycles across the 224 pixels
PHASES = np.arange(4) * np.pi / 2


def grating(orientation, cycles, phase, size=224):
    y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    angle = np.radians(orientation)
    across = -x * np.sin(angle) + y * np.cos(angle)  # distance across the stripes
    wave = np.cos(np.pi * cycles * across + phase)
    return np.uint8(np.round(127.5 + 127.5 * wave))


stack = []
for orientation in ORIENTATIONS:
    for cycles in CYCLES:
        for phase in PHASES:
            stack.append(grating(orientation, cycles, phase))
gratings = torch.from_numpy(np.stack(stack))[:, None].expand(-1, 3, -1, -1).contiguous()
print("gratings:", tuple(gratings.shape))

fig, axes = plt.subplots(1, 5, figsize=(8, 1.9))
examples = [(0, 8), (45, 8), (90, 8), (90, 32), (135, 64)]
for ax, (orientation, cycles) in zip(axes, examples):
    ax.imshow(grating(orientation, cycles, 0), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{orientation}°, {cycles} cycles", fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gratings: (480, 3, 224, 224)</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-02.png" alt="Пять решёток из 480. Первые три по 8 циклов, под углами 0°, 45° и 90°, четвёртая вертикальная с 32 циклами, последняя под углом 135° с 64 циклами, такая мелкая, что почти сливается в серый" loading="lazy">

Сеть ждёт стандартизованных картинок, где из каждого цвета вычтено его среднее по ImageNet, а остаток поделён на разброс. А ещё она быстрее считает батчами.

Эту бухгалтерию на весь урок возьмут на себя две небольшие функции. `normalise` превращает сохранённые 8-битные картинки во вход сети. `centre_units` записывает, что делают нейроны в центре карты слоя, по одному числу на канал признаков, как электрод записывает клетку у своего кончика.

```python
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def normalise(pictures):
    return (pictures.to(device).float() / 255 - MEAN) / STD


@torch.no_grad()
def centre_units(model, pictures, layers, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def record(module, inputs, output, name=name):
            middle = output[:, :, output.shape[2] // 2, output.shape[3] // 2]
            found[name].append(middle.float().cpu())

        hooks.append(modules[name].register_forward_hook(record))
    for start in range(0, len(pictures), batch):
        model(normalise(pictures[start : start + batch]))
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}


TUNED = [
    "relu",
    "layer1.0",
    "layer2.3",
    "layer3.5",
]  # the stem's output, then one block per stage
responses = centre_units(net, gratings, TUNED)
print({name: tuple(r.shape) for name, r in responses.items()})
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;relu&#x27;: (480, 64), &#x27;layer1.0&#x27;: (480, 256), &#x27;layer2.3&#x27;: (480, 512), &#x27;layer3.5&#x27;: (480, 1024)}</code></pre>

Теперь у каждого нейрона есть ответы на 480 решёток. Чтобы сделать из них кривую настройки, усредним ответы по четырём фазам, оставим ту ширину полос, которая нейрону нравится больше всего, и проследим, как ответ меняется с ориентацией. Кривую подытожат два числа.

Полосы, повёрнутые на 180°, совпадают сами с собой. Поэтому каждый угол мы удвоим, чтобы получился полный круг, а ответы сложим как стрелки, направленные под удвоенными углами:

$$z = \sum_\theta r(\theta)\, e^{\,2i\theta}, \qquad \text{любимая ориентация} = \tfrac{1}{2}\arg z, \qquad
\text{избирательность} = \frac{|z|}{\sum_\theta r(\theta)}.$$

У нейрона, который признаёт единственную ориентацию, избирательность равна 1, а у того, которому все одинаково хороши, 0. Физиологи пользуются той же мерой, только зовут её «единица минус круговая дисперсия»<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>.

```python
def tuning(r):
    r = r.clamp(min=0).view(len(ORIENTATIONS), len(CYCLES), len(PHASES), -1).mean(2)
    best = r.mean(0).argmax(0)  # each unit's favourite stripe width
    curves = r[:, best, torch.arange(r.shape[2])]  # orientations × units
    doubled = torch.from_numpy(np.radians(2 * ORIENTATIONS)).float()
    x = (curves * torch.cos(doubled)[:, None]).sum(0)
    y = (curves * torch.sin(doubled)[:, None]).sum(0)
    total = curves.sum(0)
    selectivity = torch.hypot(x, y) / total.clamp(min=1e-9)
    preferred = torch.rad2deg(torch.atan2(y, x)) / 2 % 180
    return curves.numpy(), preferred.numpy(), selectivity.numpy(), total.numpy() > 0


sharp = torch.zeros(len(ORIENTATIONS) * len(CYCLES) * len(PHASES), 2)
sharp.view(len(ORIENTATIONS), len(CYCLES), len(PHASES), 2)[6, :, :, 0] = 1  # only 45°
sharp[:, 1] = 1  # everything equally
_, check_preferred, check_selectivity, _ = tuning(sharp)
print("a unit for 45° only:", check_preferred[0].round(1), check_selectivity[0].round(2))
print("a unit for everything:", check_selectivity[1].round(2))
```

<pre class="tfs-printed" markdown="0"><code>a unit for 45° only: 45.0 1.0
a unit for everything: 0.0</code></pre>

```python
curves, preferred, selectivity, alive = tuning(responses["layer1.0"])
typical = np.where(alive & (selectivity > 0.3) & (selectivity < 0.8))[0]
by_orientation = typical[
    np.argsort(preferred[typical])
]  # six typical units, spread over angles
picked = by_orientation[np.linspace(0, len(by_orientation) - 1, 6).round().astype(int)]
fig, axes = plt.subplots(1, 6, figsize=(9.5, 2.0), sharey=True)
for ax, unit in zip(axes, picked):
    ax.plot(ORIENTATIONS, curves[:, unit] / curves[:, unit].max(), color=COLORS["enc"])
    ax.set_title(f"unit {unit}, {preferred[unit]:.0f}°", fontsize=9)
    ax.set_xticks([0, 90, 180])
axes[0].set_ylabel("response")
fig.supxlabel("orientation of the grating, °", fontsize=10)
fig.suptitle("Tuning curves of six units in layer1", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-03.png" alt="Кривые настройки шести нейронов из layer1. Слева направо меняется ориентация решётки, снизу вверх растёт ответ в долях от наибольшего. У пяти нейронов один пик, у нейрона 211 их два" loading="lazy">

У большинства один пик, а на перпендикулярной ориентации ответ падает до нуля, совсем как в записях Хьюбела и Визеля. Некоторые, например нейрон 211, влюблены сразу в две. Впрочем, шестью нейронами население слоя не исчерпывается, так что переберём всех.

Будь нейронам все ориентации одинаково милы, четверть из них оказалась бы в пределах 11,25° от горизонтали или вертикали и ещё четверть в пределах 11,25° от одной из двух диагоналей.

Посчитаем избирательные нейроны, то есть те, у которых избирательность к ориентации выше 0,2. Сделаем это для каждого слоя обученной сети и для неё же до обучения, со случайными весами.

```python
torch.manual_seed(SEED)
blank = resnet50(weights=None)
blank_responses = centre_units(blank, gratings, TUNED)


def preference_counts(r):
    _, preferred, selectivity, alive = tuning(r)
    chosen = preferred[alive & (selectivity > 0.2)]
    distance = np.minimum(
        chosen % 90, 90 - chosen % 90
    )  # degrees from the nearest cardinal
    return {
        "units": len(preferred),
        "mean selectivity": round(float(selectivity[alive].mean()), 2),
        "orientation-selective": len(chosen),
        "near horizontal or vertical, %": round(100 * np.mean(distance < 11.25), 1),
        "near a diagonal, %": round(100 * np.mean(np.abs(distance - 45) < 11.25), 1),
    }


rows = []
for name in TUNED:
    rows.append(
        {"layer": name, "network": "trained", **preference_counts(responses[name])}
    )
    rows.append(
        {
            "layer": name,
            "network": "untrained",
            **preference_counts(blank_responses[name]),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">units</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean selectivity</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">orientation-selective</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near horizontal or vertical, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near a diagonal, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">135</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">334</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">730</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">175</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.00</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8), sharey=True)
bins = np.arange(0, 181, 15) - 7.5
for ax, (name, source) in zip(
    axes, [("trained", responses), ("untrained", blank_responses)]
):
    _, preferred, selectivity, alive = tuning(source["layer3.5"])
    chosen = preferred[alive & (selectivity > 0.2)]
    chosen = np.where(chosen >= 172.5, chosen - 180, chosen)
    ax.hist(
        chosen, bins=bins, color=COLORS["enc"] if name == "trained" else COLORS["muted"]
    )
    ax.set_title(f"{name}, layer3")
    ax.set_xticks([0, 45, 90, 135])
    ax.set_xlabel("preferred orientation, °")
axes[0].set_ylabel("units")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-04.png" alt="Обучение прививает нейронам layer3 любовь к горизонталям и вертикалям. У обученной сети слева высокие столбцы стоят у 0° и 90°, у необученной справа избирательных нейронов намного меньше, и этих двух пиков нет" loading="lazy">

Обучение склонило сеть к горизонталям и вертикалям. В каждом слое обученной ResNet к ним тяготеет большая доля избирательных нейронов, чем у той же архитектуры со случайными весами, а в layer3 перекос уже нешуточный. Там 48,8 % избирательных нейронов стоят в пределах 11,25° от горизонтали или вертикали, хотя при равномерном распределении было бы 25 %, а возле диагоналей их всего 13,4 %.

Необученную сеть, у которой те же пиксели, те же решётки и та же арифметика, в каждом слое клонит в другую сторону. Значит, любовь к горизонталям и вертикалям выучена. Заодно обучение заостряет настройку: в layer3 средняя избирательность нейронов равна 0,52, а со случайными весами 0,17.

Клетки V1 держатся в тех же пределах. У средней клетки V1 макаки круговая дисперсия равна 0,60, то есть избирательность по нашей шкале 0,40<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>, аккурат между 0,38 в layer1 нашей сети и 0,42 в layer2.

У коры точно такой же перекос. Рассел Де Валуа с коллегами изучали у макаки клетки V1, которые обслуживают центральную ямку сетчатки, и клетки, настроенные на мелкие детали. Среди тех и других горизонталь и вертикаль предпочитали чаще, чем наклонные линии ([De Valois и др., 1982](https://doi.org/10.1016/0042-6989(82)90112-2)). Люди тоже видят горизонтальные и вертикальные линии чётче диагональных, и это называется *эффектом наклона* (oblique effect)<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Источник 18: Appelle, S. (1972). Perception and discrimination as a function of stimulus orientation: the &quot;oblique effect&quot; in man and animals. Psychological Bulletin, 78(4), 266–278.">18</a>]</sup>.

В предыдущем уроке горизонтальных и вертикальных краёв оказалось больше, чем диагональных, в самих фотографиях. Сеть учится на фотографиях, вот и наследует их статистику. Маргарет Хендерсон и Джон Серенсес обучили VGG-16 на картинках ImageNet, повёрнутых на 22,5° и на 45°, и любимые ориентации сети послушно повернулись на столько же<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Источник 19: Henderson, M., &amp; Serences, J. T. (2021). Biased orientation representations can be explained by experience with nonuniform training set statistics. Journal of Vision, 21(8), 10.">19</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Для нейробиологов</p>

Мы записали нейроны в центре каждой карты, по одному на канал признаков, и проверили их решётками во весь кадр, которые целиком накрывают рецептивное поле. «Клеткой» модели служит канал в одной позиции. Рецептивное поле настоящей клетки решётка может накрывать лишь отчасти, поэтому ширину настройки у сети и у V1 напрямую сравнивать нельзя. Сопоставлять можно только избыток горизонталей и вертикалей: он возникает при обучении, и у той же архитектуры со случайными весами его нет.
</div>

## 3. Что волнует IT обезьяны
{: id="3-inside-the-monkeys-it"}

Кривые настройки снимают с нейронов по одному. Чтобы сравнить сеть с мозгом на его собственных условиях, нужно много нейронов и много картинок, и самый ходовой набор таких данных собрали в лаборатории Дикарло.

Наджиб Маджадж, Ха Хон и их коллеги вживили двум макакам в V4 и IT матрицы электродов. Обезьяна удерживала взгляд на маленькой метке, а в центре её поля зрения вспыхивали картинки шириной 8°, каждая на 100 мс<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Источник 20: Majaj, N. J., Hong, H., Solomon, E. A., &amp; DiCarlo, J. J. (2015). Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance. Journal of Neuroscience, 35(39), 13402–13418. Data: the public half, through Brain-Score.">20</a>]</sup>.

Один электрод даёт одну *точку* записи (site), в которой сливаются спайки нескольких нейронов возле его кончика. Спайки считали с 70-й по 170-ю миллисекунду после появления картинки, а их число нормировали на разброс ответов этой точки.

Картинки нарисованы на компьютере. Предметов на них 64, из 8 категорий, и вклеены они в посторонние природные фоны, большей частью в случайном месте, размере и позе. Так что категорию не выдаёт ничего, кроме самого предмета: автомобиль здесь запросто парит среди облаков.

Примерно половину картинок Brain-Score выложил в открытый доступ вместе с ответами всех 168 точек IT и 88 из 128 точек V4. Эту половину мы и скачаем.

```python
BRAINSCORE = "https://brainscore-storage.s3.amazonaws.com/brainio-brainscore/"
recording = fetch(BRAINSCORE + "assy_dicarlo_MajajHong2015_public.nc", "majajhong2015.nc")
stimuli = pd.read_csv(fetch(BRAINSCORE + "stimulus_hvm-public.csv", "hvm.csv"))
if SMOKE:  # a quick check: three images of each object at each variation level
    stimuli = stimuli.groupby(["object_name", "variation"]).head(3).reset_index(drop=True)
with h5py.File(recording) as f:
    spikes = f["dicarlo.MajajHong2015.public"][:, :, 0].T  # presentations × sites
    shown = f["image_id"][:].astype(str)
    repetition = f["repetition"][:]
    region = f["region"][:].astype(str)
    animal = f["animal"][:].astype(str)
print("presentations × sites:", spikes.shape)
print("sites:", pd.crosstab(region, animal).to_dict())
print("images:", len(stimuli), "objects:", stimuli["object_name"].nunique())
print("variation levels:", stimuli["variation"].value_counts().to_dict())
```

<pre class="tfs-printed" markdown="0"><code>presentations × sites: (148480, 256)
sites: {&#x27;Chabo&#x27;: {&#x27;IT&#x27;: 58, &#x27;V4&#x27;: 70}, &#x27;Tito&#x27;: {&#x27;IT&#x27;: 110, &#x27;V4&#x27;: 18}}
images: 3200 objects: 64
variation levels: {3: 2560, 0: 640}</code></pre>

Открыты два уровня изменчивости. На 640 картинках предмет стоит на обычном месте, в обычном размере и позе, на остальных 2560 всё это умеренно меняется. Возьмём по четыре картинки каждой категории, по две на каждый уровень.

```python
with zipfile.ZipFile(fetch(BRAINSCORE + "stimulus_hvm-public.zip", "hvm.zip")) as z:
    hvm_images = [
        Image.open(io.BytesIO(z.read(n))).convert("RGB") for n in stimuli["filename"]
    ]
CATEGORIES = sorted(stimuli["category_name"].unique())
category = stimuli["category_name"].values
obj = stimuli["object_name"].values

fig, axes = plt.subplots(4, 8, figsize=(9, 4.8))
rng = np.random.default_rng(SEED)
for column, name in enumerate(CATEGORIES):
    for row, level in enumerate([0, 0, 3, 3]):
        options = np.where((category == name) & (stimuli["variation"].values == level))[0]
        axes[row, column].imshow(hvm_images[rng.choice(options)])
        axes[row, column].set_axis_off()
    axes[0, column].set_title(name, fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-05.png" alt="Картинки, которые показывали обезьянам. Восемь столбцов соответствуют восьми категориям: животные, лодки, машины, стулья, лица, фрукты, самолёты, столы. В двух верхних рядах предметы стоят в обычной позе, в двух нижних сдвинуты и повёрнуты" loading="lazy">

Каждую картинку показывали от 28 до 51 раза. Повторы мы усредним и получим по одному ответу каждой точки на каждую картинку. А ещё разделим их пополам, на чётные и нечётные, и узнаем, насколько точка надёжна. Если половины согласны, в ответе точки есть сигнал, если расходятся, перед нами шум.

Формула Спирмена–Брауна превращает согласие двух половин $$r$$ в надёжность полного среднего, $$2r / (1 + r)$$. Выше этого потолка не прыгнет ни одна модель, потому что предсказать шум нельзя.

```python
image_of = pd.Index(stimuli["image_id"]).get_indexer(shown)
known = image_of >= 0  # every presentation, unless a quick check dropped its image


def mean_response(keep):
    keep = keep & known
    total = np.zeros((len(stimuli), spikes.shape[1]))
    count = np.zeros(len(stimuli))
    np.add.at(total, image_of[keep], spikes[keep])
    np.add.at(count, image_of[keep], 1)
    return total / count[:, None]


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


rates = mean_response(repetition >= 0)

# four fifths of every object's images train the models, one fifth tests them
test = np.zeros(len(stimuli), bool)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    held_out = rng.choice(rows_of_object, size=len(rows_of_object) // 5, replace=False)
    test[held_out] = True
train = ~test

halves = correlation(
    mean_response(repetition % 2 == 0)[test], mean_response(repetition % 2 == 1)[test]
)
reliability = 2 * halves / (1 + halves)
reliable = reliability > 0.5
for area in ["V4", "IT"]:
    sites = region == area
    print(
        f"{area}: {sites.sum()} sites, "
        f"median reliability {np.median(reliability[sites]):.2f}, "
        f"{(reliable & sites).sum()} above 0.5"
    )
print("training images:", train.sum(), "test images:", test.sum())
```

<pre class="tfs-printed" markdown="0"><code>V4: 88 sites, median reliability 0.89, 80 above 0.5
IT: 168 sites, median reliability 0.82, 148 above 0.5
training images: 2560 test images: 640</code></pre>

Точки не подвели: после поправки Спирмена–Брауна согласие двух половин показов составляет в медиане 0,89 в V4 и 0,82 в IT. Оставим 80 точек V4 и 148 точек IT с надёжностью выше 0,5, а пятую часть картинок каждого предмета отложим для проверки.

Что же нравится точкам IT? Усредним ответы каждой из них по 50 картинкам каждого предмета, рассортируем точки по любимой категории, и вся IT уместится в одной матрице.

```python
it_sites = np.where((region == "IT") & reliable)[0]
objects = sorted(
    stimuli["object_name"].unique(), key=lambda o: (category[obj == o][0], o)
)
by_object = np.stack(
    [rates[obj == o][:, it_sites].mean(0) for o in objects]
)  # objects × sites
favourite = np.array(
    [CATEGORIES.index(category[obj == objects[i]][0]) for i in by_object.argmax(0)]
)
order = np.lexsort((-by_object.max(0), favourite))
liked = pd.Series(np.array(CATEGORIES)[favourite]).value_counts()
print("IT sites by favourite category:", liked.to_dict())
fig, ax = plt.subplots(figsize=(9, 3.6))
image = ax.imshow(by_object[:, order], aspect="auto", cmap="magma")
ax.set_yticks(np.arange(4, 64, 8), CATEGORIES, fontsize=8)
for edge in np.arange(8, 64, 8):
    ax.axhline(edge - 0.5, color="white", lw=0.6)
ax.set_xlabel("IT sites, sorted by their favourite category")
ax.set_ylabel("")
ax.grid(False)
plt.colorbar(image, label="normalised response")
ax.set_title("Mean response of every IT site to every object")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>IT sites by favourite category: {&#x27;Chairs&#x27;: 36, &#x27;Fruits&#x27;: 29, &#x27;Faces&#x27;: 22, &#x27;Animals&#x27;: 17, &#x27;Tables&#x27;: 17, &#x27;Cars&#x27;: 12, &#x27;Boats&#x27;: 11, &#x27;Planes&#x27;: 4}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-06.png" alt="Средний ответ каждой точки IT на каждый предмет. Столбцы — это 148 точек, отсортированных по любимой категории, строки — 64 предмета из восьми категорий; чем светлее ячейка, тем сильнее ответ. Посередине выделяется яркий прямоугольник лиц" loading="lazy">

Вкусы у точек разные. Стулья предпочитают 36 из них, фрукты 29, лица 22, животных 17, столы тоже 17, машины 12, лодки 11, а самолёты всего 4.

Точки лиц держатся особняком. Они отвечают на все восемь лиц, в любой позе и в любом месте, и почти ни на что другое, отсюда и яркий прямоугольник посередине матрицы.

Остальные не так верны своим привязанностям. Любимая категория есть у большинства, но светлые ячейки разбросаны по нескольким её предметам, а многие точки откликаются на предметы сразу двух или трёх категорий.

Один предмет от другого отличает узор ответов всей популяции. Маджадж с коллегами показали, что взвешенная сумма этого узора предсказывает, насколько хорошо люди узнают каждый предмет на тех же картинках.

## 4. Предсказываем нейроны обезьяны по сети
{: id="4-predicting-neurons-from-a-network"}

Яминс спрашивал, можно ли по признакам сети предсказать ответ каждой точки на картинки, которых при подгонке не было. Отвечает на такой вопрос *модель кодирования* (encoding model). Для каждой точки на обучающих картинках подбирают линейную комбинацию признаков сети, а потом проверяют её на отложенной пятой части.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/ru/compare-light.png" width="760" alt="Два способа сравнить сеть с мозгом. Слева модель кодирования: признаки сети для 3200 картинок поступают в гребневую регрессию, которая подбирает свои веса для каждой точки записи на четырёх пятых картинок. Предсказания для оставшейся пятой сопоставляют с записанными ответами, и квадрат корреляции делят на надёжность точки, то есть на ту долю её дисперсии, которая повторяется в обеих половинах показов. Справа анализ репрезентационного сходства: для 92 картинок сеть и мозг дают по матрице 92 на 92, где записано, насколько разной им кажется каждая пара картинок, и обе матрицы сравнивают ранговой корреляцией по 4186 парам, ничего не подгоняя" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/ru/compare-dark.png" width="760" alt="Два способа сравнить сеть с мозгом. Слева модель кодирования: признаки сети для 3200 картинок поступают в гребневую регрессию, которая подбирает свои веса для каждой точки записи на четырёх пятых картинок. Предсказания для оставшейся пятой сопоставляют с записанными ответами, и квадрат корреляции делят на надёжность точки, то есть на ту долю её дисперсии, которая повторяется в обеих половинах показов. Справа анализ репрезентационного сходства: для 92 картинок сеть и мозг дают по матрице 92 на 92, где записано, насколько разной им кажется каждая пара картинок, и обе матрицы сравнивают ранговой корреляцией по 4186 парам, ничего не подгоняя" loading="lazy">

Начнём с признаков. На выходе слоя получается стопка карт. В конце первой ступени их 256, по 56 × 56 позиций в каждой.

Каждую карту мы усредним по сетке 7 × 7. Место, где сработал признак, при этом сохранится, хоть и грубо, а любой слой превратится в вектор посильного размера, самое большее 2048 × 49 = 100 352 числа на картинку.

У зрительного трансформера такую сетку дают токены патчей, то есть кусочков, на которые он режет картинку. Функция `features` прогоняет картинки через сеть и возвращает эти векторы для слоёв, которые мы назовём, а с ними и выход сети.

```python
def pool(output, grid):
    if (
        output.dim() == 3
    ):  # a transformer's tokens: drop the class token, lay the rest out
        tokens = output[:, 1:]
        side = math.isqrt(tokens.shape[1])
        output = tokens.transpose(1, 2).reshape(len(output), -1, side, side)
    if output.dim() == 4 and output.shape[-1] > grid:
        output = F.adaptive_avg_pool2d(output.float(), grid)
    return output.flatten(1).half()


@torch.no_grad()
def features(model, pictures, layers, grid=7, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def keep(module, inputs, output, name=name):
            found[name].append(pool(output, grid))

        hooks.append(modules[name].register_forward_hook(keep))
    outputs = []
    for start in range(0, len(pictures), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            outputs.append(
                model(normalise(pictures[start : start + batch])).float().cpu()
            )
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}, torch.cat(outputs)


def as_pictures(images):
    arrays = [np.asarray(im.resize((224, 224), Image.BICUBIC)) for im in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


hvm = as_pictures(hvm_images)
BLOCKS = [name for name, m in net.named_modules() if isinstance(m, resnet.Bottleneck)]
found, _ = features(net, hvm[:8], ["layer1.0", "layer4.2"])
print("images:", tuple(hvm.shape))
print("8 images, layer1.0 →", tuple(found["layer1.0"].shape))
print("8 images, layer4.2 →", tuple(found["layer4.2"].shape))
print(len(BLOCKS), "blocks:", ", ".join(BLOCKS[:3]), "...", BLOCKS[-1])
```

<pre class="tfs-printed" markdown="0"><code>images: (3200, 3, 224, 224)
8 images, layer1.0 → (8, 12544)
8 images, layer4.2 → (8, 100352)
16 blocks: layer1.0, layer1.1, layer1.2 ... layer4.2</code></pre>

Теперь регрессия. Пусть у точки есть ответы $$y$$ на $$n$$ обучающих картинок, а признаки этих картинок стоят строками в матрице $$X$$ ($$n \times d$$). Гребневая регрессия (ridge) находит веса

$$\hat w = \arg\min_w \|y - Xw\|^2 + \lambda \|w\|^2 = (X^\top X + \lambda I)^{-1} X^\top y = X^\top (XX^\top +
\lambda I)^{-1} y .$$

Штраф $$\lambda$$ держит веса в узде, и без него не обойтись: признаков 100 352, а картинок всего 2560. Мы воспользуемся последней формой записи. Ей нужна только $$K = XX^\top$$, матрица $$n \times n$$ скалярных произведений между картинками, а предсказания для новых картинок с признаками $$X_*$$ равны $$X_*\hat w = K_*(K + \lambda I)^{-1}y$$, где $$K_* = X_*X^\top$$.

Сколько бы признаков ни было у слоя, работать придётся с 2560 × 2560 числами. Из признаков и ответов сначала вычитают их средние по обучающим картинкам, это даёт модели свободный член, которого штраф не касается.

Одного спектрального разложения $$K = U \Sigma U^\top$$ хватает на все точки и на все $$\lambda$$, потому что $$(K + \lambda I)^{-1} = U(\Sigma + \lambda I)^{-1}U^\top$$. В придачу оно даром даёт ошибку на отложенном примере (leave-one-out).

Если подогнать модель без картинки $$i$$, её ошибка на картинке $$i$$ будет равна $$e_i / (1 - h_i)$$. Здесь $$e_i$$ — остаток полной подгонки, а $$h_i$$ — диагональный элемент матрицы, которая переводит $$y$$ в подогнанные значения: $$h_i = 1/n + \sum_k U_{ik}^2\, \sigma_k / (\sigma_k + \lambda)$$, причём $$1/n$$ приходит от свободного члена.

По этой ошибке мы и выберем $$\lambda$$ для каждой точки из 13 значений, разбросанных на шесть порядков, а к тестовым картинкам даже не притронемся.

```python
LAMBDAS = 10.0 ** np.arange(-3, 3.5, 0.5)  # times the mean eigenvalue of K


def gram(x, rows, precision=torch.float32):
    x = x.to(device, precision)
    x = x - x[torch.as_tensor(np.where(rows)[0], device=x.device)].mean(0)
    return (x @ x.T).double()


def ridge(K, Y, train, test):
    fit_on = torch.as_tensor(np.where(train)[0], device=K.device)
    new = torch.as_tensor(np.where(test)[0], device=K.device)
    s, U = torch.linalg.eigh(K[fit_on][:, fit_on])
    s = s.clamp(min=0)
    Y_train = torch.from_numpy(Y[train]).to(K)
    mean = Y_train.mean(0)
    UtY = U.T @ (Y_train - mean)
    best_error = torch.full((Y.shape[1],), float("inf"), dtype=K.dtype, device=K.device)
    weights = torch.zeros_like(UtY)
    for lam in LAMBDAS * s.mean().item():
        shrink = s / (s + lam)
        leverage = 1 / len(fit_on) + (U**2) @ shrink
        fitted = U @ (shrink[:, None] * UtY)
        error = (((Y_train - mean - fitted) / (1 - leverage)[:, None]) ** 2).mean(0)
        better = error < best_error
        best_error[better] = error[better]
        weights[:, better] = (UtY / (s + lam)[:, None])[:, better]
    prediction = K[new][:, fit_on] @ (U @ weights) + mean
    return prediction.cpu().numpy(), (best_error / Y_train.var(0)).cpu().numpy()
```

Прежде чем доверить этой функции нейроны, устроим ей экзамен на маленькой задаче, которую можно решить и медленно. Возьмём 60 примеров с 300 случайными признаками, 50 для подгонки и 10 для проверки. `Ridge` из scikit-learn пойдёт длинной дорогой: для каждой $$\lambda$$ подгонит модель заново 50 раз, чтобы получить ту же ошибку на отложенном примере, а потом предскажет тестовые примеры с лучшей $$\lambda$$. Наш короткий путь должен привести к той же $$\lambda$$ и к тем же предсказаниям.

```python
from sklearn.linear_model import Ridge

small = np.random.default_rng(0)
X_small = small.standard_normal((60, 300))
y_small = X_small[:, :5].sum(1, keepdims=True) + small.standard_normal((60, 1))
fit_rows, test_rows = np.arange(60) < 50, np.arange(60) >= 50
K_small = gram(torch.from_numpy(X_small), fit_rows, precision=torch.float64)
ours, _ = ridge(K_small, y_small, fit_rows, test_rows)

X_fit, y_fit = X_small[fit_rows], y_small[fit_rows, 0]
centred = X_fit - X_fit.mean(0)
mean_eigenvalue = np.linalg.eigvalsh(centred @ centred.T).clip(min=0).mean()
slow_errors = []
for lam in LAMBDAS * mean_eigenvalue:
    squared = []
    for i in range(50):
        others = np.arange(50) != i
        one = Ridge(alpha=lam).fit(X_fit[others], y_fit[others])
        squared.append((one.predict(X_fit[i : i + 1])[0] - y_fit[i]) ** 2)
    slow_errors.append(np.mean(squared))
best_lam = LAMBDAS[np.argmin(slow_errors)] * mean_eigenvalue
theirs = Ridge(alpha=best_lam).fit(X_fit, y_fit).predict(X_small[test_rows])
print("largest difference from scikit-learn:", float(np.abs(ours[:, 0] - theirs).max()))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from scikit-learn: 4.884981308350689e-15</code></pre>

В 64-битной арифметике оба ответа совпали до последних цифр, какие вмещает число двойной точности. Значит, короткий путь даёт ту же самую модель, только быстрее.

На настоящих данных матрицу $$K$$ мы посчитаем в 32-битной арифметике, на T4 это вчетверо быстрее. Для наших штрафов такой точности хватает: самый маленький из них равен тысячной доле среднего собственного значения.

Осталось договориться об оценке. Для каждой точки найдём корреляцию предсказаний с записанными ответами на 640 тестовых картинок, возведём её в квадрат и разделим на надёжность точки.

Получится доля *объяснимой* дисперсии, которую предсказывает модель. Оценка 1 означает, что модель угадывает всё, что повторяется от показа к показу. Те самые 48,5 % у Яминса — такая же оценка, медиана по точкам IT.

```python
def brain_scores(K):
    prediction, error = ridge(K, rates, train, test)
    r = correlation(prediction, rates[test])
    explained = r**2 / reliability
    scores = {}
    for area in ["V4", "IT"]:
        sites = (region == area) & reliable
        scores[area] = float(np.median(explained[sites]))
        scores[area + " error"] = float(
            error[sites].mean()
        )  # leave-one-out, training images
    return scores, explained


layers = BLOCKS + ["avgpool"]
profile = []
for source, model, grid in [
    ("7 × 7", net, 7),
    ("1 × 1", net, 1),
    ("untrained", blank, 7),
]:
    found, _ = features(model, hvm, layers, grid=grid)
    for depth, name in enumerate(layers):
        scores, _ = brain_scores(gram(found[name], train))
        profile.append({"features": source, "layer": name, "depth": depth, **scores})
    del found
profile = pd.DataFrame(profile)
trained = profile[profile["features"] == "7 × 7"].set_index("layer")
best_rows = []
for source in ["7 × 7", "1 × 1", "untrained"]:
    rows = profile[profile["features"] == source].set_index("layer")
    for area in ["V4", "IT"]:
        best_rows.append(
            {
                "features": source,
                "area": area,
                "best layer": rows[area].idxmax(),
                "explainable variance predicted, %": round(100 * rows[area].max(), 1),
            }
        )
table(pd.DataFrame(best_rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">features</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">area</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">best layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">explainable variance predicted, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.80</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
styles = {
    "7 × 7": dict(color=COLORS["enc"], ls="-"),
    "1 × 1": dict(color=COLORS["enc"], ls="--"),
    "untrained": dict(color=COLORS["muted"], ls="-"),
}
for ax, area in zip(axes, ["V4", "IT"]):
    for source, style in styles.items():
        rows = profile[profile["features"] == source]
        ax.plot(rows["depth"], rows[area], marker="o", ms=3, label=source, **style)
    ax.set_title(f"{area}, {((region == area) & reliable).sum()} sites")
    ticks = [
        layers.index(n)
        for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
    ]
    ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"], fontsize=8)
axes[0].set_ylabel("explainable variance predicted")
axes[0].legend(title="features", fontsize=8, title_fontsize=8)
fig.suptitle("Which layer of ResNet-50 predicts which area", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-07.png" alt="Область V4 лучше всего предсказывают средние слои ResNet-50, а IT более глубокие. Слева V4, справа IT; слева направо растёт глубина слоя, снизу вверх предсказанная доля объяснимой дисперсии. Сплошная бирюзовая линия построена по признакам на сетке 7 × 7, пунктирная по одному числу на канал, серая по необученной сети" loading="lazy">

В глаза бросаются четыре вещи. Во-первых, иерархия на месте: V4 лучше всего предсказывает блок из layer2, а IT последний блок layer3. Так же было и в сети самого Яминса, где для V4 лучше других подошёл третий слой из четырёх, а для IT верхний.

Во-вторых, предсказано много: 57,6 % объяснимой дисперсии V4 и 57,5 % у IT. У Яминса десять лет и множество лучших сетей тому назад было 48,5 %. В-третьих, важно место, и важнее всего оно для V4. Если усреднить каждый канал до одного числа, лучший слой предсказывает всего 24,9 % V4 и 48,9 % IT.

И наконец, необученная сеть предсказывает 42,6 % V4, три четверти того, что даёт обученная. С IT у неё хуже: лишь 32,8 %, и с глубиной кривая падает, тогда как у обученной растёт. Сносные признаки для V4 получаются из случайных фильтров и пулинга почти задаром, а ради IT приходится учиться.

Место важно и самому мозгу. Ха Хон с коллегами расшифровали по тем же записям положение, размер и позу предметов и нашли, что в IT сведений обо всём этом больше, чем в V4<sup class="cite">[<a href="#ref-21" id="cite-22" data-ref="21" aria-label="Источник 21: Hong, H., Yamins, D. L. K., Majaj, N. J., &amp; DiCarlo, J. J. (2016). Explicit information for category-orthogonal object properties increases along the ventral stream. Nature Neuroscience, 19(4), 613–622.">21</a>]</sup>. Выходит, путь, который отвечает на вопрос *что*, присматривает и за тем, *где*. Модель, которая положение выбрасывает, теряет вместе с ним часть IT.

Среди точек IT есть рекордсменка, которую удалось предсказать лучше всех. Посмотрим на неё картинка за картинкой.

```python
found, _ = features(net, hvm, [trained["IT"].idxmax()])
prediction, _ = ridge(gram(found[trained["IT"].idxmax()], train), rates, train, test)
del found
r_site = correlation(prediction, rates[test])
site = it_sites[np.argmax(r_site[it_sites])]
fig, ax = plt.subplots(figsize=(4.6, 3.8))
palette = plt.get_cmap("tab10")
for k, name in enumerate(CATEGORIES):
    shown_here = category[test] == name
    x, y = prediction[shown_here, site], rates[test][shown_here, site]
    ax.scatter(x, y, s=10, color=palette(k), label=name)
ax.set_xlabel("predicted by ResNet-50")
ax.set_ylabel("recorded")
ax.set_title(f"IT site {site}, test images, r = {r_site[site]:.2f}")
ax.legend(fontsize=7, ncol=2, markerscale=1.5)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-08.png" alt="Точка 10 в IT отвечает на новые картинки почти так, как предсказала сеть. Каждый кружок соответствует одной из 640 тестовых картинок, слева направо растёт предсказанный ответ, снизу вверх записанный, цвет показывает категорию; лица и фрукты собрались справа вверху, корреляция равна 0,85" loading="lazy">

Этой точке больше всего по душе лица и фрукты, и регрессия, подогнанная на других картинках, тоже ставит отложенные лица и фрукты выше прочих. На 640 тестовых картинках корреляция её предсказаний с записью равна 0,85.

<div class="callout" markdown="1">
<p class="callout-label">Для инженеров</p>

Любое число в этом разделе зависит от решений, на вид чисто хозяйственных: как усредняются признаки, как выбирается слой, что позволено регрессии. Стоило свести каждый канал к одному числу, и доля V4 упала с 57,6 % до 24,9 %. Достаточно гибкая регрессия подгонит почти что угодно, и Конвелл с коллегами предупреждают, что привычные способы связывать модель с мозгом «могут быть слишком гибкими», чтобы отличить одну модель от другой<sup class="cite">[<a href="#ref-22" id="cite-23" data-ref="22" aria-label="Источник 22: Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., &amp; Konkle, T. (2024). A large-scale examination of inductive biases shaping high-level visual representation in brains and machines. Nature Communications, 15, 9383.">22</a>]</sup>. У нас штраф всегда выбирается на обучающих картинках, а в разделе 8 так же выбирается и слой. Но на графике выше у каждого слоя стоит оценка на тесте, поэтому вершина кривой слегка приукрашена.
</div>

## 5. Нейроны лиц в сети, которую лицам не учили
{: id="5-face-units-in-a-network-that-never-learned-faces"}

Среди тысячи классов ImageNet есть жених, аквалангист и бейсболист, а класса «лицо» нет. И всё же лица видны на многих его фотографиях, жениха ведь редко снимают со спины. Так что сеть могла кое-что узнать о них сама.

Нейробиолог, который ищет клетки лиц, пользуется *локализатором*: показывает лица вперемежку с другими вещами и оставляет те клетки, которые на лица отвечают сильнее. Мы поступим так же и возьмём картинки, которые показывали обезьянам: рядом с остальными семью категориями там есть восемь трёхмерных лиц.

Возьмём первый блок последней ступени и усредним каждый его канал по карте 7 × 7. Для каждого канала посчитаем $$d'$$, то есть разницу между средним ответом на одну категорию и на все остальные, измеренную в единицах их общего разброса. Локализатору известны только категории, поэтому ему можно отдать все 3200 картинок.

```python
LESION_LAYER = "layer4.0"
found, _ = features(net, hvm, [LESION_LAYER, "avgpool"], grid=1)
channels = found[LESION_LAYER].float().cpu().numpy()  # images × 2,048 channels
intact = found["avgpool"]  # what the network's classifier reads: 2,048 numbers per image

selectivity = {}
for name in CATEGORIES:
    inside = channels[category == name]
    outside = channels[category != name]
    spread = np.sqrt((inside.var(0) + outside.var(0)) / 2) + 1e-9
    selectivity[name] = (inside.mean(0) - outside.mean(0)) / spread
summary = []
for name in CATEGORIES:
    summary.append(
        {
            "category": name,
            "channels with d′ above 1": int((selectivity[name] > 1).sum()),
            "highest d′": round(float(selectivity[name].max()), 2),
        }
    )
table(pd.DataFrame(summary))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">category</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">channels with d′ above 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">highest d′</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.66</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.41</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.57</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(2, 8, figsize=(9, 2.7))
for row, name in enumerate(["Faces", "Cars"]):
    unit = int(np.argmax(selectivity[name]))
    favourites = np.argsort(channels[:, unit])[::-1][:8]
    for ax, i in zip(axes[row], favourites):
        ax.imshow(hvm_images[i])
        ax.set_axis_off()
    axes[row, 0].set_title(
        f"channel {unit}, the most {name[:-1].lower()}-selective", loc="left", fontsize=9
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-09.png" alt="У сети, которую лицам не учили, нашёлся канал лиц. Вверху любимые картинки канала 1848, самого избирательного к лицам, и на всех восьми лица. Внизу любимые картинки канала 670, самого избирательного к машинам, и на всех восьми машины" loading="lazy">

Самые избирательные каналы достались лицам: у 72 каналов $$d'$$ больше 1, и рекордный $$d'$$, 2,86, тоже здесь. На любимых картинках главного канала лиц и правда одни лица, повёрнутые, уменьшенные, вклеенные в холмы и комнаты. Канал машин так же предан машинам и любит их в любом положении, хоть на дыбах.

Канал с $$d'$$ около 3 избирателен, но до лицевого участка, который Цао с коллегами нашли у макак, ему далеко. Там 97 % клеток, отзывающихся на зрительные стимулы, отвечали на лица по меньшей мере вдвое сильнее, чем на другие предметы.

Повреждение расскажет о нейронах больше, чем локализатор, потому что оно показывает, *зачем* они нужны. После поражения веретенообразной извилины люди с прозопагнозией перестают узнавать лица. У пациента CK, которого описали Моррис Москович с коллегами, беда была обратная: он не мог ни узнавать предметы, ни читать, зато лица узнавал нормально<sup class="cite">[<a href="#ref-23" id="cite-24" data-ref="23" aria-label="Источник 23: Moscovitch, M., Winocur, G., &amp; Behrmann, M. (1997). What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition. Journal of Cognitive Neuroscience, 9(5), 555–604.">23</a>]</sup>.

Сеть можно повредить с хирургической точностью. Сначала декодер учится называть 64 предмета по последнему слою неповреждённой сети, по тем 2048 числам, которые читает её классификатор. Это та же гребневая регрессия, что и раньше, только теперь она предсказывает, какой предмет на картинке. Обучаем её на четырёх пятых картинок, проверяем на оставшейся пятой, и так пять раз.

Затем возьмём 2 % каналов, самых избирательных к одной категории (41 из 2048), и заглушим их, то есть обнулим на всех картинках. А потом попросим тот же декодер назвать предметы. Заново его никто не учит: мозг пациента на следующее утро тоже не перестраивается. Каждой категории достанется своё повреждение, а для сравнения мы пять раз отключим по 41 случайному каналу.

```python
OBJECTS = sorted(set(obj))
which = np.array([OBJECTS.index(o) for o in obj])
one_hot = np.eye(len(OBJECTS))[which]  # the decoder predicts these, one column per object
fold = np.zeros(len(stimuli), int)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    fold[rng.permutation(rows_of_object)] = np.arange(len(rows_of_object)) % 5


def identity_accuracy(readout):
    correct = np.zeros(len(stimuli), bool)
    for k in range(5):
        held = fold == k
        # fit on the intact network's four fifths, read the held-out fifth from `readout`
        mixed = torch.where(
            torch.as_tensor(held, device=device)[:, None], readout, intact
        )
        scores, _ = ridge(gram(mixed, ~held), one_hot, ~held, held)
        correct[held] = scores.argmax(1) == which[held]
    return pd.Series(correct).groupby(category).mean()


def lesioned(units):
    units = torch.as_tensor(np.asarray(units), device=device)

    def silence(module, inputs, output):
        output[:, units] = 0
        return output

    hook = dict(net.named_modules())[LESION_LAYER].register_forward_hook(silence)
    found, _ = features(net, hvm, ["avgpool"], grid=1)
    hook.remove()
    return found["avgpool"]


COUNT = round(0.02 * channels.shape[1])
accuracy = {"intact": identity_accuracy(intact)}
for name in CATEGORIES:
    most_selective = np.argsort(selectivity[name])[-COUNT:]
    accuracy[name] = identity_accuracy(lesioned(most_selective))
random_lesions = []
for _draw in range(5):
    units = rng.choice(channels.shape[1], COUNT, replace=False)
    random_lesions.append(identity_accuracy(lesioned(units)))
accuracy["random"] = pd.concat(random_lesions, axis=1).mean(axis=1)
accuracy = pd.DataFrame(accuracy).T  # rows: what was silenced; columns: objects named
print(f"chance: {1 / 8:.1%} within a category")
shown_accuracy = (100 * accuracy).round(1)
display(table(shown_accuracy.rename_axis("silenced").reset_index()))
```

<pre class="tfs-printed" markdown="0"><code>chance: 12.5% within a category</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">silenced</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Animals</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Boats</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Cars</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Chairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Faces</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Fruits</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Planes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Tables</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.60</td></tr></tbody></table></div>

```python
change = 100 * (accuracy.drop(index="intact") - accuracy.loc["intact"])
fig, ax = plt.subplots(figsize=(6.2, 4.4))
limit = np.abs(change.values).max()
image = ax.imshow(change.values, cmap="RdBu", vmin=-limit, vmax=limit)
ax.set_xticks(range(8), CATEGORIES, rotation=40, ha="right", fontsize=8)
row_names = [f"{n.lower()} channels" for n in change.index]
ax.set_yticks(range(len(change)), row_names, fontsize=8)
ax.set_xlabel("objects the decoder names")
ax.set_ylabel("channels silenced")
ax.grid(False)
for i in range(len(change)):
    for j in range(8):
        value = change.values[i, j]
        ink = "white" if abs(value) > 0.6 * limit else "black"
        ax.text(j, i, f"{value:+.0f}", ha="center", va="center", fontsize=7, color=ink)
plt.colorbar(image, label="change in accuracy, points")
ax.set_title("A lesion of 41 channels and what it costs")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-10.png" alt="Каждая категория страдает от потери своих каналов. В строках стоят отключённые каналы, по 41 за раз, в столбцах предметы, которые называет декодер, в клетках изменение точности в пунктах. Самые тёмные красные клетки лежат на диагонали" loading="lazy">

Смотрите на диагональ. Отключите 41 канал одной категории, и пострадает прежде всего она: самолёты лишаются 17,6 пункта, машины 15,2, столы 14,0, фрукты 11,0, стулья 9,5, лодки 8,0, а животные 3,7. Остальные категории теряют самое большее 3,6 пункта, а обычно меньше одного, и случайное повреждение того же размера обходится не дороже 2,4 пункта. Когда одно поражение отнимает одну способность, а другое другую, это называют двойной диссоциацией. Нейропсихологам она попадается лишь у редких пациентов, а с сетью на неё уходит несколько минут.

Лица выбиваются из ряда, и это самое любопытное. Каналов, избирательных к лицам, в сети больше, чем к любой другой категории, однако сами восемь лиц она называет верно лишь в 15,8 % случаев. Угадывая наобум, она набрала бы 12,5 %.

Найти лицо сеть может, но чьё оно, почти не понимает, так что повреждению и отнимать у неё почти нечего. Точность падает до 5,5 %, ниже угадывания, просто потому, что декодер неверно читает признаки, каких на обучении не видел.

Катарина Добс, Нэнси Кэнвишер и их коллеги нашли фильтры лиц, повреждение которых отнимает узнавание лиц и щадит предметы. Но для этого им понадобилась сеть, которую учили узнавать и предметы, и конкретных людей<sup class="cite">[<a href="#ref-24" id="cite-25" data-ref="24" aria-label="Источник 24: Dobs, K., Martinez, J., Kell, A. J. E., &amp; Kanwisher, N. (2022). Brain-like functional specialization emerges spontaneously in deep neural networks. Science Advances, 8(11), eabl8913.">24</a>]</sup>.

Нейроны, избирательные к лицам, находятся даже в сетях со случайными весами<sup class="cite">[<a href="#ref-25" id="cite-26" data-ref="25" aria-label="Источник 25: Baek, S., Song, M., Jang, J., Kim, G., &amp; Paik, S.-B. (2021). Face detection in untrained deep neural networks. Nature Communications, 12, 7328.">25</a>]</sup>. А клетки лиц у обезьян отвечают и на другие предметы, на одни сильнее, на другие слабее, и сети, обученные на предметах, эти ответы предсказывают<sup class="cite">[<a href="#ref-26" id="cite-27" data-ref="26" aria-label="Источник 26: Vinken, K., Prince, J. S., Konkle, T., &amp; Livingstone, M. S. (2023). The neural code for &quot;face cells&quot; is not face-specific. Science Advances, 9(35), eadg1736.">26</a>]</sup>. По крайней мере в сетях избирательность к лицам достаётся дёшево. Дорого стоит умение отличать одно лицо от другого: ему надо учиться на лицах.

## 6. Как раскладывают предметы сеть и кора
{: id="6-how-the-network-and-the-cortex-arrange-objects"}

Модель кодирования подбирает веса, а при достаточно гибкой подгонке похожими окажутся самые разные модели. Анализ репрезентационного сходства (representational similarity analysis, RSA), который придумал Николаус Кригескорте, не подгоняет ничего.

Область мозга или слой сети он описывает тем, насколько разными им кажутся картинки в каждой паре ($$1 - $$ корреляция двух узоров активности), и сравнивает получившиеся матрицы напрямую<sup class="cite">[<a href="#ref-27" id="cite-28" data-ref="27" aria-label="Источник 27: Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., &amp; Bandettini, P. A. (2008). Matching categorical object representations in inferior temporal cortex of man and monkey. Neuron, 60(6), 1126–1141. Data: rsagroup/rsatoolbox, MIT.">27</a>]</sup>.

Классические данные для такого анализа собраны на 92 фотографиях лиц, тел, животных, предметов и мест. Их смотрели четыре человека в томографе, каждый по два раза, и две обезьяны, у которых на двоих записали 674 нейрона IT<sup class="cite">[<a href="#ref-28" id="cite-29" data-ref="28" aria-label="Источник 28: Kiani, R., Esteky, H., Mirpour, K., &amp; Tanaka, K. (2007). Object category structure in response patterns of neuronal population in monkey inferior temporal cortex. Journal of Neurophysiology, 97(6), 4296–4309.">28</a>]</sup>. Матрицы и картинки прилагаются к библиотеке RSA toolbox.

```python
TOOLBOX = "https://raw.githubusercontent.com/rsagroup/rsatoolbox/main/demos/92imageData/"
supplement = loadmat(
    fetch(TOOLBOX + "Kriegeskorte_Neuron2008_supplementalData.mat", "k2008.mat")
)
brain_rdms = loadmat(fetch(TOOLBOX + "92_brainRDMs.mat", "brain_rdms.mat"))["RDMs"]
model_rdms = loadmat(fetch(TOOLBOX + "92_modelRDMs.mat", "model_rdms.mat"))["Models"][0]
images92 = [Image.fromarray(s["image"]) for s in supplement["stimuli_92objs"][0]]
kinds92 = [str(s["category"][0]) for s in supplement["stimuli_92objs"][0]]
print(pd.Series(kinds92).value_counts().to_dict())

fig, axes = plt.subplots(4, 23, figsize=(10, 2.0))
for ax, picture in zip(axes.flat, images92):
    ax.imshow(picture)
    ax.set_axis_off()
plt.subplots_adjust(wspace=0.05, hspace=0.05)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;natural inanimate&#x27;: 23, &#x27;artificial inanimate&#x27;: 21, &#x27;human face&#x27;: 12, &#x27;human bodypart&#x27;: 12, &#x27;nonhuman face&#x27;: 12, &#x27;nonhuman bodypart&#x27;: 12}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-11.png" alt="Девяносто две картинки из данных Кригескорте. В четырёх рядах на сером фоне части тела, лица людей и животных, звери, овощи и фрукты, пейзажи, здания и вещи" loading="lazy">

Чтобы сравнить две матрицы, возьмём две пары картинок и спросим у каждой матрицы, в какой паре картинки различаются сильнее. Мера $$\tau_A$$ Кендалла равна доле случаев, когда матрицы отвечают одинаково, минус доля случаев, когда они отвечают наоборот. Хамед Нили с коллегами советуют брать её вместо корреляции Спирмена, потому что она не льстит простым категориальным моделям, у которых много одинаковых расстояний<sup class="cite">[<a href="#ref-29" id="cite-30" data-ref="29" aria-label="Источник 29: Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &amp; Kriegeskorte, N. (2014). A toolbox for representational similarity analysis. PLoS Computational Biology, 10(4), e1003553.">29</a>]</sup>.

*Потолок шума* задаёт согласие людей между собой. Если сравнить каждого человека со средним по всем четырём, получится верхняя граница того, чего достигла бы верная модель, а если со средним по трём остальным, получится нижняя.

```python
pairs = np.triu_indices(92, 1)
people_rdms = np.zeros((4, 92, 92))
for person in range(4):
    for session in range(2):
        people_rdms[person] += brain_rdms[0, person, session]["RDM"] / 2
human_it = people_rdms.mean(0)[pairs]
named = {str(m["name"][0]): m["RDM"][pairs] for m in model_rdms}
monkey_it = named["monkeyIT"]


def tau_a(a, b):
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    agree = 0.0
    for rows in torch.arange(len(a), device=device).split(1024):
        agree += (
            (torch.sign(a[rows, None] - a) * torch.sign(b[rows, None] - b)).sum().item()
        )
    return agree / (len(a) * (len(a) - 1))


upper = np.mean([tau_a(people_rdms[p][pairs], human_it) for p in range(4)])
lower = np.mean(
    [
        tau_a(people_rdms[p][pairs], np.delete(people_rdms, p, 0).mean(0)[pairs])
        for p in range(4)
    ]
)
print(f"noise ceiling of human IT: {lower:.3f} to {upper:.3f}")
for name in ["monkeyIT", "animacy", "V1", "HMAX"]:
    print(f"{name} against human IT: τA = {tau_a(named[name], human_it):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>noise ceiling of human IT: 0.258 to 0.476
monkeyIT against human IT: τA = 0.304
animacy against human IT: τA = 0.340
V1 against human IT: τA = 0.026
HMAX against human IT: τA = 0.149</code></pre>

Четверо людей согласны друг с другом на уровне $$\tau_A$$ от 0,258 до 0,476, и в эту полосу должна попасть верная модель человеческой IT. Сравним с людьми IT обезьян: и вид другой, и записывали её электродами, а сходство 0,304, внутри полосы. Это и есть главное открытие Кригескорте: у человека и у обезьяны одна и та же структура категорий.

Модель, которой известно только, живой предмет или неживой, набирает 0,340 и тоже попадает внутрь. Модель V1 получает 0,026, а HMAX, иерархическая модель вентрального пути, собранная вручную<sup class="cite">[<a href="#ref-30" id="cite-31" data-ref="30" aria-label="Источник 30: Riesenhuber, M., &amp; Poggio, T. (1999). Hierarchical models of object recognition in cortex. Nature Neuroscience, 2(11), 1019–1025.">30</a>]</sup>, получает 0,149. Проведём через ту же проверку и нашу сеть, слой за слоем.

```python
def rdm(x):
    x = x.float()
    x = x - x.mean(1, keepdim=True)
    x = F.normalize(x, dim=1)
    return (1 - x @ x.T).cpu().numpy()


pictures92 = as_pictures(images92)
found, _ = features(net, pictures92, layers)
rsa = []
for depth, name in enumerate(layers):
    layer_rdm = rdm(found[name])[pairs]
    rsa.append(
        {
            "layer": name,
            "depth": depth,
            "human IT": tau_a(layer_rdm, human_it),
            "monkey IT": tau_a(layer_rdm, monkey_it),
        }
    )
rsa = pd.DataFrame(rsa)
for area in ["human IT", "monkey IT"]:
    best = rsa.loc[rsa[area].idxmax()]
    print(f"best layer against {area}: {best['layer']}, τA = {best[area]:.3f}")

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.axhspan(
    lower, upper, color=COLORS["data"], alpha=0.15, lw=0, label="noise ceiling, human IT"
)
ax.plot(
    rsa["depth"],
    rsa["human IT"],
    marker="o",
    ms=3,
    color=COLORS["enc"],
    label="against human IT",
)
ax.plot(
    rsa["depth"],
    rsa["monkey IT"],
    marker="o",
    ms=3,
    color=COLORS["att"],
    label="against monkey IT",
)
ax.axhline(
    tau_a(named["animacy"], human_it),
    color=COLORS["dec"],
    ls="--",
    lw=1.2,
    label="animate or not, against human IT",
)
ticks = [
    layers.index(n) for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
]
ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"])
ax.set_ylabel("Kendall's τA")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("ResNet-50 against the cortex, 92 images")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>best layer against human IT: layer4.2, τA = 0.198
best layer against monkey IT: layer4.2, τA = 0.217</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-12.png" alt="ResNet-50 ни на одном слое не дотягивается до потолка шума. Слева направо растёт глубина слоя, снизу вверх τA Кендалла. Бирюзовая линия сравнивает сеть с IT человека, фиолетовая с IT обезьяны, и обе идут ниже светлой полосы, потолка шума; красный пунктир внутри полосы отмечает модель, которая различает только живое и неживое" loading="lazy">

```python
best_layer = rsa.loc[rsa["human IT"].idxmax(), "layer"]
shown_rdms = [
    ("human IT", human_it),
    ("monkey IT", monkey_it),
    (f"ResNet-50, {best_layer}", rdm(found[best_layer])[pairs]),
    ("animate or not", named["animacy"]),
]
del found
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, (title, vector) in zip(axes, shown_rdms):
    full = np.zeros((92, 92))
    full[pairs] = (
        pd.Series(vector).rank(pct=True).values
    )  # ranks, which is what RSA compares
    ax.imshow(full + full.T, cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-13.png" alt="Насколько разными кажутся 92 картинки человеку, обезьяне и сети. Четыре матрицы: IT человека, IT обезьяны, слой layer4.2 сети ResNet-50 и модель, которая различает только живое и неживое; чем темнее ячейка, тем больше похожи две картинки" loading="lazy">

ResNet-50 на любой глубине остаётся ниже полосы и приподнимается только в самом конце layer4, где её сходство с IT человека доходит до 0,198, а с IT обезьяны до 0,217. Модель, которая знает лишь, что живое, а что нет, обходит её без труда. Чего сети не хватает, видно по матрицам.

В IT человека и обезьяны лица держатся вместе, человеческие они или звериные: об этом говорят два тёмных квадрата на диагонали и их двойники в стороне от неё. Сеть собирает в тесную группу человеческие лица, звериные оставляет среди прочих животных, а границу между живым и неживым проводит еле заметно.

Сейед-Махди Халиг-Разави и Кригескорте обнаружили то же самое у AlexNet. Ни один её слой не дотягивался до потолка шума, пока последний из них не перевзвесили с помощью трёх линейных классификаторов: живое против неживого, лица против всего остального и тела против всего остального. Тут он и дотянулся<sup class="cite">[<a href="#ref-31" id="cite-32" data-ref="31" aria-label="Источник 31: Khaligh-Razavi, S.-M., &amp; Kriegeskorte, N. (2014). Deep supervised, but not unsupervised, models may explain IT cortical representation. PLoS Computational Biology, 10(11), e1003915.">31</a>]</sup>. Нужные сведения у сети есть, только вес она придаёт им не тот, что кора.

## 7. Кошка в слоновьей шкуре
{: id="7-shape-or-texture"}

Люди узнают предметы по форме: всё, что выглядит как кошка, и есть кошка, из чего бы её ни сделали. Гайрхос с коллегами спросили, так ли поступают сети.

Они взяли картинки с предметами 16 видов и с помощью переноса стиля перекрасили каждую текстурой другого предмета. Среди прочих получилась и кошка в слоновьей шкуре. Всего вышло 1280 картинок, и десять человек и несколько сетей ответили, что они на них видят<sup class="cite">[<a href="#ref-6" id="cite-33" data-ref="6" aria-label="Источник 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>.

*Предпочтением формы* (shape bias) называется доля ответов, назвавших форму, среди всех ответов, где названа форма или текстура.

```python
MVH = "https://github.com/bethgelab/model-vs-human/"
RAW = "https://raw.githubusercontent.com/bethgelab/model-vs-human/master/"
archive = fetch(MVH + "releases/download/v0.1/cue-conflict.tar.gz", "cue-conflict.tar.gz")
cue_names, cue_images = [], []
with tarfile.open(archive) as tar:
    for member in sorted(tar.getmembers(), key=lambda m: m.name):
        if member.name.endswith(".png"):
            cue_names.append(member.name.split("/")[-1])
            cue_images.append(
                Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            )
cue = pd.DataFrame(
    {
        "shape": [re.sub(r"\d+", "", n.split("-")[0]) for n in cue_names],
        "texture": [
            re.sub(r"\d+", "", n.split("-")[1].removesuffix(".png")) for n in cue_names
        ],
    },
    index=cue_names,
)
print(len(cue), "images,", (cue["shape"] != cue["texture"]).sum(), "with a conflict")

people = []
for person in range(1, 11):
    name = f"cue-conflict_subject-{person:02d}_session_1.csv"
    people.append(pd.read_csv(fetch(RAW + "raw-data/cue-conflict/" + name, name)))
people = pd.concat(people, ignore_index=True)
people["image"] = people["imagename"].str.split("_").str[-1]
print(len(people), "answers from", people["subj"].nunique(), "people")


def shape_bias(images, answers):
    shape = cue.loc[images, "shape"].values
    texture = cue.loc[images, "texture"].values
    conflict = shape != texture
    said_shape = ((np.asarray(answers) == shape) & conflict).sum()
    said_texture = ((np.asarray(answers) == texture) & conflict).sum()
    return said_shape / (said_shape + said_texture)


per_person = {}
for person, answers in people.groupby("subj"):
    per_person[person] = shape_bias(answers["image"], answers["object_response"])
per_person = pd.Series(per_person)
print(
    f"people's shape bias: {per_person.mean():.1%}, "
    f"from {per_person.min():.1%} to {per_person.max():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>1280 images, 1200 with a conflict
12800 answers from 10 people
people&#x27;s shape bias: 95.8%, from 91.9% to 98.7%</code></pre>

Сеть, обученная на ImageNet, отвечает одним из тысячи классов. Инструменты Гайрхоса сводят их к 16 категориям: все породы собак становятся собакой, все полосатые и сиамские кошки просто кошкой, а вероятности внутри каждой категории усредняются. Таблицу соответствий мы прочтём прямо из их кода.

```python
source = fetch(
    RAW + "modelvshuman/helper/human_categories.py", "human_categories.py"
).read_text()
SIXTEEN = {}
for name, listed in re.findall(r"(\w+)_indices = (\[[^\]]*\])", source):
    SIXTEEN[name] = [int(i) for i in re.findall(r"\d+", listed)]
print({name: len(indices) for name, indices in SIXTEEN.items()})


def decide(logits):
    probabilities = logits.softmax(1).numpy()
    names = sorted(SIXTEEN)
    scores = np.stack([probabilities[:, SIXTEEN[n]].mean(1) for n in names], axis=1)
    return np.array(names)[scores.argmax(1)]


cue_pictures = as_pictures(cue_images)
if SMOKE:
    cue_names, cue_images, cue_pictures = (
        cue_names[::8],
        cue_images[::8],
        cue_pictures[::8],
    )
_, logits = features(net, cue_pictures, [])
resnet_answers = decide(logits)
print(f"ResNet-50's shape bias: {shape_bias(cue_names, resnet_answers):.1%}")
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;airplane&#x27;: 1, &#x27;bear&#x27;: 4, &#x27;bicycle&#x27;: 2, &#x27;bird&#x27;: 49, &#x27;boat&#x27;: 5, &#x27;bottle&#x27;: 7, &#x27;car&#x27;: 3, &#x27;cat&#x27;: 6, &#x27;chair&#x27;: 4, &#x27;clock&#x27;: 3, &#x27;dog&#x27;: 109, &#x27;elephant&#x27;: 2, &#x27;keyboard&#x27;: 2, &#x27;knife&#x27;: 1, &#x27;oven&#x27;: 1, &#x27;truck&#x27;: 8}
ResNet-50&#x27;s shape bias: 21.5%</code></pre>

```python
votes = people.groupby("image")["object_response"].agg(
    lambda a: a.value_counts().index[0]
)
agree = people.groupby("image")["object_response"].agg(lambda a: a.value_counts().iloc[0])
said = pd.Series(resnet_answers, index=cue_names)
examples = []
for n in cue_names:
    conflict = cue.loc[n, "shape"] != cue.loc[n, "texture"]
    people_saw_shape = votes[n] == cue.loc[n, "shape"]
    if conflict and people_saw_shape and said[n] == cue.loc[n, "texture"]:
        examples.append(n)
picked = rng.choice(examples, size=6, replace=False)
fig, axes = plt.subplots(1, 6, figsize=(10, 2.4))
for ax, n in zip(axes, picked):
    ax.imshow(cue_images[cue_names.index(n)])
    ax.set_title(f"people: {votes[n]} ({agree[n]}/10)\nResNet-50: {said[n]}", fontsize=8)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-14.png" alt="Люди называют форму, ResNet-50 называет текстуру. Над каждой из шести картинок стоит самый частый ответ людей, в скобках число проголосовавших за него из десяти, а ниже ответ сети. Люди видят птиц, велосипед, нож, лодку и стул, сеть называет бутылку, велосипед, грузовик, птицу и часы" loading="lazy">

Десять человек выбирали форму в 95,8 % случаев, от 91,9 % до 98,7 %, почти как в статье, где было 95,9 %. ResNet-50 выбрала её в 21,5 % случаев, и это согласуется с 22,1 % у Гайрхоса с коллегами.

Птицу с текстурой бутылок ResNet-50 объявляет бутылкой, велосипед с текстурой грузовика грузовиком, а нож в птичьем оперении, разумеется, птицей.

Модели побольше отчасти сократили этот разрыв. У зрительного трансформера с 22 млрд параметров, дообученного на ImageNet, предпочтение формы достигло 87 %<sup class="cite">[<a href="#ref-32" id="cite-34" data-ref="32" aria-label="Источник 32: Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). Scaling vision transformers to 22 billion parameters. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 7480–7512.">32</a>]</sup>. А на картинках с 17 видами искажений лучшие модели уже догнали людей по точности, хотя ошибаются по-прежнему на свой лад<sup class="cite">[<a href="#ref-33" id="cite-35" data-ref="33" aria-label="Источник 33: Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2021). Partial success in closing the gap between human and machine vision. Advances in Neural Information Processing Systems, 34, 23885–23899.">33</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Для психологов</p>

Название пришло из психологии развития. Барбара Ландау, Линда Смит и Сьюзан Джонс показывали детям 2 и 3 лет новый предмет, называли его новым словом и спрашивали, какие ещё предметы зовутся так же. И дети, и взрослые «придают форме больший вес, чем размеру или текстуре», и с возрастом это предпочтение растёт ([Landau и др., 1988](https://doi.org/10.1016/0885-2014(88)90014-7)). У людей предпочтение формы связано с тем, как они учат названия вещей, а обучение на ImageNet ничего подобного от сети не требует.
</div>

## 8. Очная ставка двадцати сетей с мозгом
{: id="8-twenty-networks-against-the-brain"}

До сих пор мы допрашивали одну сеть. Вернёмся к вопросу, с которого начался урок: правда ли, что чем лучше сеть узнаёт предметы, тем больше она похожа на вентральный путь?

Двадцать сетей пройдут те же три проверки. По каждой мы предскажем IT и V4, причём возьмём тот слой, у которого меньше всего ошибка на отложенных примерах из обучающих картинок. Сравним, как этот же слой и IT человека и обезьяны раскладывают 92 предмета. И измерим предпочтение формы в ответах сети.

Шестнадцать сетей взяты из torchvision вместе с опубликованной точностью на ImageNet, от AlexNet 2012 года до ConvNeXt и зрительных трансформеров.

Некоторые подобраны так, чтобы отличаться чем-то одним. ResNet-50 есть и с исходным обучением, и с новым рецептом, который той же архитектуре прибавляет почти 5 пунктов точности. Одни трансформеры обучены только на ImageNet, а два других, как и сеть RegNet, предобучены на 3,6 млрд картинок из Instagram. У всех трёх поверх готовых признаков обучили один линейный слой, а сами веса называются SWAG<sup class="cite">[<a href="#ref-34" id="cite-36" data-ref="34" aria-label="Источник 34: Singh, M., Gustafson, L., Adcock, A., et al. (2022). Revisiting weakly supervised pre-training of visual perception models. CVPR 2022. (The SWAG weights.)">34</a>]</sup>.

Ещё три ResNet-50 сидели на другой диете. Первая училась на Stylized-ImageNet, где каждая фотография перерисована в манере случайной картины, так что текстура ни о чём не говорит<sup class="cite">[<a href="#ref-6" id="cite-37" data-ref="6" aria-label="Источник 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>. Вторая получала Stylized-ImageNet и ImageNet вместе. Третья училась на ImageNet в состязательном режиме, который приучает сеть не замечать мелких искажений<sup class="cite">[<a href="#ref-35" id="cite-38" data-ref="35" aria-label="Источник 35: Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., &amp; Madry, A. (2020). Do adversarially robust ImageNet models transfer better? Advances in Neural Information Processing Systems, 33, 3533–3545. Weights: madrylab/robust-imagenet-models, MIT.">35</a>]</sup>. Замыкает список ResNet-50 натощак, то есть вовсе не обученная.

```python
ZOO = [
    ("AlexNet", "alexnet", "IMAGENET1K_V1"),
    ("VGG-16", "vgg16", "IMAGENET1K_V1"),
    ("ResNet-18", "resnet18", "IMAGENET1K_V1"),
    ("ResNet-50", "resnet50", "IMAGENET1K_V1"),
    ("ResNet-50, new recipe", "resnet50", "IMAGENET1K_V2"),
    ("ResNet-152, new recipe", "resnet152", "IMAGENET1K_V2"),
    ("MobileNetV3-L", "mobilenet_v3_large", "IMAGENET1K_V2"),
    ("EfficientNet-B0", "efficientnet_b0", "IMAGENET1K_V1"),
    ("EfficientNet-B4", "efficientnet_b4", "IMAGENET1K_V1"),
    ("ConvNeXt-T", "convnext_tiny", "IMAGENET1K_V1"),
    ("ConvNeXt-L", "convnext_large", "IMAGENET1K_V1"),
    ("RegNetY-16GF, SWAG", "regnet_y_16gf", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-B/32", "vit_b_32", "IMAGENET1K_V1"),
    ("ViT-B/16", "vit_b_16", "IMAGENET1K_V1"),
    ("ViT-L/16, SWAG", "vit_l_16", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-H/14, SWAG", "vit_h_14", "IMAGENET1K_SWAG_LINEAR_V1"),
]
GEIRHOS = "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/"
MADRY = "https://huggingface.co/madrylab/robust-imagenet-models/resolve/main/"
DIETS = [  # ResNet-50 on other diets, with the ImageNet accuracy their authors report
    (
        "ResNet-50, Stylized-ImageNet",
        GEIRHOS
        + "6f41d2e86fc60566f78de64ecff35cc61eb6436f/"
        + "resnet50_train_60_epochs-c8e5653e.pth.tar",
        60.18,
    ),
    (
        "ResNet-50, Stylized + ImageNet",
        GEIRHOS + "60b770e128fffcbd8562a3ab3546c1a735432d03/"
        "resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar",
        74.59,
    ),
    ("ResNet-50, adversarial training", MADRY + "resnet50_l2_eps3.ckpt", 62.83),
]
BLOCK_TYPES = (
    resnet.BasicBlock,
    resnet.Bottleneck,
    vision_transformer.EncoderBlock,
    convnext.CNBlock,
    efficientnet.MBConv,
    efficientnet.FusedMBConv,
    regnet.ResBottleneckBlock,
    mobilenetv3.InvertedResidual,
)


def candidate_layers(model, most=10):
    names = [n for n, m in model.named_modules() if isinstance(m, BLOCK_TYPES)]
    if not names:  # AlexNet and VGG: the output of every convolution
        names = [
            f"features.{i}"
            for i, m in enumerate(model.features)
            if isinstance(m, nn.ReLU)
        ]
    spaced = np.linspace(0, len(names) - 1, min(most, len(names))).round().astype(int)
    return [names[i] for i in sorted(set(spaced))]


def load_torchvision(arch, weights):
    chosen = torchvision.models.get_model_weights(arch)[weights]
    model = torchvision.models.get_model(arch)
    model.load_state_dict(weights_of(chosen))
    (DATA / chosen.url.split("/")[-1]).unlink()  # a few of them weigh gigabytes
    return model.eval().to(device), chosen.meta["_metrics"]["ImageNet-1K"]["acc@1"]


def load_resnet50_checkpoint(url):
    path = fetch(url, url.split("/")[-1])
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )  # the authors' files
    path.unlink()
    state = (
        checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint["model"]
    )
    clean = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key.startswith(
            ("attacker.", "normalizer.")
        ):  # the adversarial training machinery
            continue
        clean[key.removeprefix("model.")] = value
    model = torchvision.models.resnet50()
    model.load_state_dict(clean)
    return model.eval().to(device)


def evaluate(model):
    layers = candidate_layers(model)
    found, _ = features(model, hvm, layers)
    scores = {}
    for name in layers:
        scores[name], _ = brain_scores(gram(found[name], train))
    del found
    chosen = {}
    for area in ["V4", "IT"]:
        chosen[area] = layers[0]
        for name in layers:
            if scores[name][area + " error"] < scores[chosen[area]][area + " error"]:
                chosen[area] = name
    found, _ = features(model, pictures92, [chosen["IT"]])
    layer_rdm = rdm(found[chosen["IT"]])[pairs]
    _, logits = features(model, cue_pictures, [])
    return {
        "V4": scores[chosen["V4"]]["V4"],
        "IT": scores[chosen["IT"]]["IT"],
        "human IT, τA": tau_a(layer_rdm, human_it),
        "monkey IT, τA": tau_a(layer_rdm, monkey_it),
        "shape bias": shape_bias(cue_names, decide(logits)),
        "IT layer": f"{layers.index(chosen['IT']) + 1} of {len(layers)}",
    }
```

На одну сеть у T4 уходит примерно от десяти секунд до нескольких минут, и почти всё это время через неё идут 3200 картинок.

```python
if SMOKE:
    ZOO, DIETS = ZOO[2:3], DIETS[:1]
results = []
for label, arch, weights in ZOO:
    start = time.time()
    model, top1 = load_torchvision(arch, weights)
    family = "transformer" if arch.startswith("vit") else "CNN"
    scores = evaluate(model)
    results.append({"network": label, "kind": family, "ImageNet top-1": top1, **scores})
    del model
    torch.cuda.empty_cache()
    seconds = time.time() - start
    print(
        f"{label}: IT {scores['IT']:.3f}, "
        f"shape bias {scores['shape bias']:.2f}, {seconds:.0f} s"
    )
for label, url, top1 in DIETS:
    scores = evaluate(load_resnet50_checkpoint(url))
    results.append(
        {"network": label, "kind": "other diet", "ImageNet top-1": top1, **scores}
    )
    torch.cuda.empty_cache()
    print(f"{label}: IT {scores['IT']:.3f}, shape bias {scores['shape bias']:.2f}")
results.append(
    {
        "network": "ResNet-50, untrained",
        "kind": "untrained",
        "ImageNet top-1": 0.1,
        **evaluate(blank),
    }
)
results = pd.DataFrame(results)
shown_results = results.sort_values("ImageNet top-1").round(3)
table(shown_results.rename(columns={"ImageNet top-1": "ImageNet top-1, %"}))
```

<pre class="tfs-printed" markdown="0"><code>AlexNet: IT 0.535, shape bias 0.24, 8 s
VGG-16: IT 0.561, shape bias 0.08, 29 s
ResNet-18: IT 0.569, shape bias 0.21, 10 s
ResNet-50: IT 0.575, shape bias 0.21, 20 s
ResNet-50, new recipe: IT 0.567, shape bias 0.17, 20 s
ResNet-152, new recipe: IT 0.571, shape bias 0.24, 29 s
MobileNetV3-L: IT 0.574, shape bias 0.20, 14 s
EfficientNet-B0: IT 0.570, shape bias 0.24, 13 s
EfficientNet-B4: IT 0.572, shape bias 0.38, 20 s
ConvNeXt-T: IT 0.578, shape bias 0.22, 20 s
ConvNeXt-L: IT 0.579, shape bias 0.28, 51 s
RegNetY-16GF, SWAG: IT 0.585, shape bias 0.32, 47 s
ViT-B/32: IT 0.527, shape bias 0.61, 19 s
ViT-B/16: IT 0.564, shape bias 0.38, 29 s
ViT-L/16, SWAG: IT 0.549, shape bias 0.50, 94 s
ViT-H/14, SWAG: IT 0.542, shape bias 0.50, 200 s
ResNet-50, Stylized-ImageNet: IT 0.570, shape bias 0.81
ResNet-50, Stylized + ImageNet: IT 0.583, shape bias 0.35
ResNet-50, adversarial training: IT 0.574, shape bias 0.65</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ImageNet top-1, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">V4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">IT</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">human IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">monkey IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shape bias</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">IT layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">AlexNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 of 5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized-ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, adversarial training</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">69.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">VGG-16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized + ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MobileNetV3-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-152, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-T</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RegNetY-16GF, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-L/16, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-H/14, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 10</td></tr></tbody></table></div>

```python
imagenet = results[results["kind"].isin(["CNN", "transformer"])]
marks = {
    "CNN": dict(marker="o", color=COLORS["enc"]),
    "transformer": dict(marker="s", color=COLORS["att"]),
    "other diet": dict(marker="D", color=COLORS["data"]),
}
untrained = results[results["kind"] == "untrained"].iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, column in zip(axes, ["IT", "V4", "human IT, τA"]):
    for kind, mark in marks.items():
        rows = results[results["kind"] == kind]
        ax.scatter(rows["ImageNet top-1"], rows[column], s=26, label=kind, **mark)
    ax.axhline(untrained[column], color=COLORS["muted"], ls="--", lw=1, label="untrained")
    rho = spearmanr(imagenet["ImageNet top-1"], imagenet[column])[0]
    ax.set_title(f"{column}, Spearman ρ = {rho:+.2f}", fontsize=10)
    ax.set_xlabel("ImageNet top-1 accuracy, %")
    for name in ["AlexNet", "ViT-H/14, SWAG"]:
        row = results[results["network"] == name]
        if len(row):
            x, y = row["ImageNet top-1"].iloc[0], row[column].iloc[0]
            ax.annotate(
                name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7
            )
axes[0].set_ylabel("explainable variance predicted")
axes[2].set_ylabel("τA")
axes[0].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()

for column in ["IT", "V4", "human IT, τA", "monkey IT, τA", "shape bias"]:
    rho, p = spearmanr(imagenet["ImageNet top-1"], imagenet[column])
    print(
        f"accuracy against {column}: ρ = {rho:+.2f}, p = {p:.3f}, {len(imagenet)} networks"
    )
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-15.png" alt="Точность на ImageNet почти не связана со сходством с мозгом. На всех трёх графиках слева направо растёт точность top-1, а снизу вверх на первом оценка по IT, на втором оценка по V4, на третьем сходство с IT человека (τA). Бирюзовым отмечены свёрточные сети, фиолетовым трансформеры, охрой сети на другой диете, а пунктир показывает необученную сеть" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>accuracy against IT: ρ = +0.27, p = 0.305, 16 networks
accuracy against V4: ρ = -0.29, p = 0.284, 16 networks
accuracy against human IT, τA: ρ = -0.16, p = 0.542, 16 networks
accuracy against monkey IT, τA: ρ = -0.33, p = 0.208, 16 networks
accuracy against shape bias: ρ = +0.58, p = 0.019, 16 networks</code></pre>

Это главный результат урока. От AlexNet с точностью top-1 56,5 % до ViT-H/14 с 85,7 % доля объяснимой дисперсии IT, которую предсказывают сети, держится между 0,53 и 0,59. Её ранговая корреляция с точностью по шестнадцати сетям ImageNet равна +0,27. Когда сетей всего шестнадцать, такое число ни о какой связи не свидетельствует (p = 0,31).

Оценка по V4 слегка сползает в другую сторону (ρ = −0,29), и туда же клонится сходство с тем, как раскладывает предметы IT человека и обезьяны (ρ = −0,16 и −0,33).

До нижней границы человеческого потолка шума, 0,258, не дотягивает никто, лучшие добираются лишь до 0,24. Правда, наша выборка начинается примерно там, где у Brain-Score корреляция закончилась: из шестнадцати сетей ImageNet намного ниже 70 % стоит одна AlexNet.

Парные сравнения говорят то же самое, только подробнее. С новым рецептом обучения точность ResNet-50 выросла на 4,7 пункта, а оценка по IT сдвинулась с 0,575 до 0,567.

Предобучение на 3,6 млрд картинок из Instagram сделало зрительный трансформер самой точной сетью в нашем наборе и оставило его среди слабых моделей IT. У ViT-H/14 оценка 0,542, у ViT-L/16 0,549, а ниже среди свёрточных сетей только старушка AlexNet.

Три диеты, которые меняют то, что видит ResNet-50, сдвигают её оценку по IT меньше чем на пункт. Учиться сети, безусловно, надо: у необученной 0,33, у обученных от 0,53 до 0,59. Чему, как долго и с каким успехом, уже почти безразлично.

Осталось проверить поведение. Если сходства с мозгом не купишь за точность, может быть, его даёт человеческое предпочтение формы?

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for kind, mark in marks.items():
    rows = results[results["kind"] == kind]
    axes[0].scatter(rows["ImageNet top-1"], rows["shape bias"], s=26, label=kind, **mark)
    axes[1].scatter(rows["shape bias"], rows["IT"], s=26, label=kind, **mark)
DIET_LABELS = {
    "ResNet-50, Stylized-ImageNet": "Stylized-ImageNet",
    "ResNet-50, Stylized + ImageNet": "Stylized + ImageNet",
    "ResNet-50, adversarial training": "adversarial",
}
for name, short in DIET_LABELS.items():
    row = results[results["network"] == name].iloc[0]
    for ax, (x, y) in zip(
        axes, [(row["ImageNet top-1"], row["shape bias"]), (row["shape bias"], row["IT"])]
    ):
        ax.annotate(short, (x, y), xytext=(5, -3), textcoords="offset points", fontsize=7)
axes[0].axhline(per_person.mean(), color=COLORS["dec"], lw=1.4, label="people")
axes[0].set_ylim(0, 1)
axes[0].set_xlabel("ImageNet top-1 accuracy, %")
axes[0].set_ylabel("shape bias")
axes[0].legend(fontsize=7, loc="center left")
axes[1].set_xlabel("shape bias")
axes[1].set_ylabel("IT, explainable variance predicted")
trained_only = results[results["kind"] != "untrained"]
rho = spearmanr(trained_only["shape bias"], trained_only["IT"])[0]
axes[1].set_title(f"Shape bias against IT, ρ = {rho:+.2f}", fontsize=10)
axes[0].set_title("Shape bias of networks and people", fontsize=10)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/ru/output-16.png" alt="Сеть, которая судит по форме, ближе к мозгу не становится. Слева предпочтение формы у сетей с разной точностью на ImageNet, красная линия вверху показывает людей. Справа доля объяснимой дисперсии IT у сетей с разным предпочтением формы, ρ = −0,14" loading="lazy">

Само предпочтение формы за точность купить можно, ρ = +0,58 (p = 0,019), хотя заслуга здесь главным образом трансформеров: у них оно составляет от 0,38 до 0,61, а у свёрточных сетей держится между 0,08 и 0,39.

Диета действует ещё сильнее. На Stylized-ImageNet ResNet-50 поднимается до 0,81, ровно столько же получил и сам Гайрхос, а на состязательном обучении до 0,65. К человеческим 0,96 не приближается никто. А IT от всех этих стараний предсказывается ничуть не лучше.

По всем обученным сетям корреляция предпочтения формы с оценкой по IT равна −0,14. ResNet-50, которая научилась видеть форму, предсказывает IT примерно так же, как та, что читает текстуры, 0,570 против 0,575. Поведение и нейроны измеряют разное, и одно можно сдвинуть, не тронув другого.

Линсли с коллегами нашли способ сдвинуть то и другое сразу. Они учили сети полагаться на те же части картинки, на которые полагаются люди. Такие сети предсказывали IT лучше, хотя и они объясняли «лишь 50–60 % дисперсии нейронной активности»<sup class="cite">[<a href="#ref-5" id="cite-39" data-ref="5" aria-label="Источник 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

## Что этот урок добавляет к карте ума
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Мы проверяли утверждение, что вентральный путь и есть глубокая сеть, обученная узнавать предметы, и что сеть, обученная тому же делу, становится его моделью<sup class="cite">[<a href="#ref-36" id="cite-40" data-ref="36" aria-label="Источник 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>.

Доводов в его пользу набралось много. Сеть, которую учили только называть фотографии, сама отращивает части вентрального пути. В ней есть нейроны, настроенные на ориентацию, с выученной любовью к горизонталям и вертикалям. Есть иерархия, где средняя ступень предсказывает V4, а более поздняя IT, 57,5 % её объяснимой дисперсии. Есть и нейроны, избирательные к категориям: их потеря бьёт по своей категории и щадит остальные.

Обучение поднимает оценку по IT с 0,33 до 0,57, и такими моделями уже можно управлять настоящими нейронами. Пуйя Башиван, Кохитидж Кар и Дикарло с помощью одной из них синтезировали картинки, от которых 68 % проверенных точек V4 разрядились сильнее своего естественного максимума<sup class="cite">[<a href="#ref-37" id="cite-41" data-ref="37" aria-label="Источник 37: Bashivan, P., Kar, K., &amp; DiCarlo, J. J. (2019). Neural population control via deep image synthesis. Science, 364(6439), eaav9436.">37</a>]</sup>.

Доводы против ничуть не слабее. После AlexNet лучшее узнавание перестало давать лучшую модель. Девятнадцать обученных сетей расходятся по точности на ImageNet на 29 пунктов, среди них две архитектуры, предобучение масштаба Instagram и три диеты, а по IT все они уложились в шесть пунктов. И ни одна не раскладывает предметы так похоже на человеческую IT, как модель, которой известно только, что живое, а что нет.

Сеть видит лица и едва отличает одно от другого. Люди решают по форме, а сети по текстуре, и если это поведение исправить, предсказывать нейроны они лучше не станут.

Около четырёх десятых объяснимой дисперсии IT не предсказывает ни одна из этих сетей. Возможно, часть её требует того, чего нет у сетей, где сигнал идёт только вперёд. На картинках, которые сетям даются трудно, ответ IT приходит примерно на 30 мс позже, и это след рекуррентной обработки, при которой сигнал возвращается и проходит ещё круг<sup class="cite">[<a href="#ref-38" id="cite-42" data-ref="38" aria-label="Источник 38: Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., &amp; DiCarlo, J. J. (2019). Evidence that recurrent circuits are critical to the ventral stream&#x27;s execution of core object recognition behavior. Nature Neuroscience, 22(6), 974–983.">38</a>]</sup>.

Сегодняшний ИИ получает здесь отметку *отчасти*. Лучших моделей вентрального пути, чем модели зрения, ни у кого нет, но новые успехи на ImageNet больше не приближают их к мозгу.

Одной точностью оставшийся разрыв не закрыть. Помочь могут другие данные, другие цели обучения, рекуррентность или ограничения, взятые у самого мозга.

Группа Жана-Реми Кинга сравнила модели DINOv3, которые учатся без разметки, с фМРТ и МЭГ людей и нашла, что важны и размер, и объём обучения, и род картинок. Ближе всего к мозгу подошли самые большие модели, обученные на самых «человекоцентричных» картинках<sup class="cite">[<a href="#ref-39" id="cite-43" data-ref="39" aria-label="Источник 39: Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., &amp; King, J.-R. (2025). Disentangling the factors of convergence between brains and computer vision models. arXiv.">39</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">Для философов</p>

Сеть, признаков которой никто не придумывал, предсказывает IT лучше любой модели, собранной вручную, и никто не может сказать словами, что означают 2048 признаков её последней ступени. Допустим, модель предсказывает нейроны и так же непрозрачна, как они. Что же она тогда объяснила? Яминс и Дикарло в ответ поднимают объяснение этажом выше, к цели, архитектуре и правилу обучения, из которых эти признаки выросли<sup class="cite">[<a href="#ref-36" id="cite-44" data-ref="36" aria-label="Источник 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>. Наш урок испытывает этот ответ на прочность. Девятнадцать сетей с разными целями, архитектурами и диетами совпали с мозгом почти одинаково, и по одному совпадению не узнать, что из этого выбрал сам мозг.
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/ru/mind-map-light.png" width="760" alt="Карта ума после четвёртого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены четыре: «язык в коре», «восприятие как вывод» и «вентральный путь» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/ru/mind-map-dark.png" width="760" alt="Карта ума после четвёртого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашены четыре: «язык в коре», «восприятие как вывод» и «вентральный путь» с отметкой «отчасти», «нейроны и обучение» с отметкой «нет»" loading="lazy">

В этом уроке предмет на картинке был один. В следующем их станет много, и заниматься мы будем вниманием, рабочей памятью и проблемой связывания у людей и у моделей, которые работают с картинками и текстом.

## Источники
{: id="references"}

1. {:#ref-1} Hubel, D. H. (1981). [Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf). Нобелевская лекция, 8 декабря 1981 года. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Fukushima, K. (1980). [Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position](https://doi.org/10.1007/BF00344251). *Biological Cybernetics*, 36(4), 193–202. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., & DiCarlo, J. J. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). *PNAS*, 111(23), 8619–8624. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). [Brain-Score: which artificial neural network for object recognition is most brain-like?](https://doi.org/10.1101/407007) *bioRxiv*, 407007. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., & Serre, T. (2023). [Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex](https://arxiv.org/abs/2306.03779). *Advances in Neural Information Processing Systems*, 36, 28873–28891. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). *ICLR 2019*. Данные: [rgeirhos/texture-vs-shape](https://github.com/rgeirhos/texture-vs-shape), CC BY 4.0; [bethgelab/model-vs-human](https://github.com/bethgelab/model-vs-human). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Ungerleider, L. G., & Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, & R. J. W. Mansfield (Eds.), *Analysis of Visual Behavior* (pp. 549–586). MIT Press. Краткое изложение: [NIH Intramural Research Program](https://irp.nih.gov/accomplishments/anatomy-of-perception-identifying-two-visual-streams-in-the-brain). <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., & Movshon, J. A. (2013). [A functional and perceptual signature of the second visual area in primates](https://doi.org/10.1038/nn.3402). *Nature Neuroscience*, 16(7), 974–981. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Pasupathy, A., & Connor, C. E. (2001). [Shape representation in area V4: position-specific tuning for boundary conformation](https://doi.org/10.1152/jn.2001.86.5.2505). *Journal of Neurophysiology*, 86(5), 2505–2519. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Gross, C. G., Rocha-Miranda, C. E., & Bender, D. B. (1972). [Visual properties of neurons in inferotemporal cortex of the Macaque](https://doi.org/10.1152/jn.1972.35.1.96). *Journal of Neurophysiology*, 35(1), 96–111. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Desimone, R., Albright, T. D., Gross, C. G., & Bruce, C. (1984). [Stimulus-selective properties of inferior temporal neurons in the macaque](https://doi.org/10.1523/JNEUROSCI.04-08-02051.1984). *Journal of Neuroscience*, 4(8), 2051–2062. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., & Livingstone, M. S. (2006). [A cortical region consisting entirely of face-selective cells](https://doi.org/10.1126/science.1119983). *Science*, 311(5761), 670–674. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Kanwisher, N., McDermott, J., & Chun, M. M. (1997). [The fusiform face area: a module in human extrastriate cortex specialized for face perception](https://doi.org/10.1523/JNEUROSCI.17-11-04302.1997). *Journal of Neuroscience*, 17(11), 4302–4311. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Thorpe, S., Fize, D., & Marlot, C. (1996). [Speed of processing in the human visual system](https://doi.org/10.1038/381520a0). *Nature*, 381, 520–522. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} DiCarlo, J. J., Zoccolan, D., & Rust, N. C. (2012). [How does the brain solve visual object recognition?](https://doi.org/10.1016/j.neuron.2012.01.010) *Neuron*, 73(3), 415–434. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). *Advances in Neural Information Processing Systems*, 25. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Ringach, D. L., Shapley, R. M., & Hawken, M. J. (2002). [Orientation selectivity in macaque V1: diversity and laminar dependence](https://doi.org/10.1523/JNEUROSCI.22-13-05639.2002). *Journal of Neuroscience*, 22(13), 5639–5651. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Appelle, S. (1972). [Perception and discrimination as a function of stimulus orientation: the "oblique effect" in man and animals](https://doi.org/10.1037/h0033117). *Psychological Bulletin*, 78(4), 266–278. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Henderson, M., & Serences, J. T. (2021). [Biased orientation representations can be explained by experience with nonuniform training set statistics](https://doi.org/10.1167/jov.21.8.10). *Journal of Vision*, 21(8), 10. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Majaj, N. J., Hong, H., Solomon, E. A., & DiCarlo, J. J. (2015). [Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance](https://doi.org/10.1523/JNEUROSCI.5181-14.2015). *Journal of Neuroscience*, 35(39), 13402–13418. Данные: открытая половина, через [Brain-Score](https://github.com/brain-score/vision). <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Hong, H., Yamins, D. L. K., Majaj, N. J., & DiCarlo, J. J. (2016). [Explicit information for category-orthogonal object properties increases along the ventral stream](https://doi.org/10.1038/nn.4247). *Nature Neuroscience*, 19(4), 613–622. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., & Konkle, T. (2024). [A large-scale examination of inductive biases shaping high-level visual representation in brains and machines](https://doi.org/10.1038/s41467-024-53147-y). *Nature Communications*, 15, 9383. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Moscovitch, M., Winocur, G., & Behrmann, M. (1997). [What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition](https://doi.org/10.1162/jocn.1997.9.5.555). *Journal of Cognitive Neuroscience*, 9(5), 555–604. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Dobs, K., Martinez, J., Kell, A. J. E., & Kanwisher, N. (2022). [Brain-like functional specialization emerges spontaneously in deep neural networks](https://doi.org/10.1126/sciadv.abl8913). *Science Advances*, 8(11), eabl8913. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
25. {:#ref-25} Baek, S., Song, M., Jang, J., Kim, G., & Paik, S.-B. (2021). [Face detection in untrained deep neural networks](https://doi.org/10.1038/s41467-021-27606-9). *Nature Communications*, 12, 7328. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
26. {:#ref-26} Vinken, K., Prince, J. S., Konkle, T., & Livingstone, M. S. (2023). [The neural code for "face cells" is not face-specific](https://doi.org/10.1126/sciadv.adg1736). *Science Advances*, 9(35), eadg1736. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
27. {:#ref-27} Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., & Bandettini, P. A. (2008). [Matching categorical object representations in inferior temporal cortex of man and monkey](https://doi.org/10.1016/j.neuron.2008.10.043). *Neuron*, 60(6), 1126–1141. Данные: [rsagroup/rsatoolbox](https://github.com/rsagroup/rsatoolbox), MIT. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
28. {:#ref-28} Kiani, R., Esteky, H., Mirpour, K., & Tanaka, K. (2007). [Object category structure in response patterns of neuronal population in monkey inferior temporal cortex](https://doi.org/10.1152/jn.00024.2007). *Journal of Neurophysiology*, 97(6), 4296–4309. <a class="ref-back" href="#cite-29" aria-label="Вернуться к тексту">&#8617;</a>
29. {:#ref-29} Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., & Kriegeskorte, N. (2014). [A toolbox for representational similarity analysis](https://doi.org/10.1371/journal.pcbi.1003553). *PLoS Computational Biology*, 10(4), e1003553. <a class="ref-back" href="#cite-30" aria-label="Вернуться к тексту">&#8617;</a>
30. {:#ref-30} Riesenhuber, M., & Poggio, T. (1999). [Hierarchical models of object recognition in cortex](https://doi.org/10.1038/14819). *Nature Neuroscience*, 2(11), 1019–1025. <a class="ref-back" href="#cite-31" aria-label="Вернуться к тексту">&#8617;</a>
31. {:#ref-31} Khaligh-Razavi, S.-M., & Kriegeskorte, N. (2014). [Deep supervised, but not unsupervised, models may explain IT cortical representation](https://doi.org/10.1371/journal.pcbi.1003915). *PLoS Computational Biology*, 10(11), e1003915. <a class="ref-back" href="#cite-32" aria-label="Вернуться к тексту">&#8617;</a>
32. {:#ref-32} Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://proceedings.mlr.press/v202/dehghani23a.html). *Proceedings of the 40th International Conference on Machine Learning*, PMLR 202, 7480–7512. <a class="ref-back" href="#cite-34" aria-label="Вернуться к тексту">&#8617;</a>
33. {:#ref-33} Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., & Brendel, W. (2021). [Partial success in closing the gap between human and machine vision](https://arxiv.org/abs/2106.07411). *Advances in Neural Information Processing Systems*, 34, 23885–23899. <a class="ref-back" href="#cite-35" aria-label="Вернуться к тексту">&#8617;</a>
34. {:#ref-34} Singh, M., Gustafson, L., Adcock, A., et al. (2022). [Revisiting weakly supervised pre-training of visual perception models](https://arxiv.org/abs/2201.08371). *CVPR 2022*. (Веса SWAG.) <a class="ref-back" href="#cite-36" aria-label="Вернуться к тексту">&#8617;</a>
35. {:#ref-35} Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., & Madry, A. (2020). [Do adversarially robust ImageNet models transfer better?](https://arxiv.org/abs/2007.08489) *Advances in Neural Information Processing Systems*, 33, 3533–3545. Веса: [madrylab/robust-imagenet-models](https://huggingface.co/madrylab/robust-imagenet-models), MIT. <a class="ref-back" href="#cite-38" aria-label="Вернуться к тексту">&#8617;</a>
36. {:#ref-36} Yamins, D. L. K., & DiCarlo, J. J. (2016). [Using goal-driven deep learning models to understand sensory cortex](https://doi.org/10.1038/nn.4244). *Nature Neuroscience*, 19(3), 356–365. <a class="ref-back" href="#cite-40" aria-label="Вернуться к тексту">&#8617;</a>
37. {:#ref-37} Bashivan, P., Kar, K., & DiCarlo, J. J. (2019). [Neural population control via deep image synthesis](https://doi.org/10.1126/science.aav9436). *Science*, 364(6439), eaav9436. <a class="ref-back" href="#cite-41" aria-label="Вернуться к тексту">&#8617;</a>
38. {:#ref-38} Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., & DiCarlo, J. J. (2019). [Evidence that recurrent circuits are critical to the ventral stream's execution of core object recognition behavior](https://doi.org/10.1038/s41593-019-0392-5). *Nature Neuroscience*, 22(6), 974–983. <a class="ref-back" href="#cite-42" aria-label="Вернуться к тексту">&#8617;</a>
39. {:#ref-39} Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., & King, J.-R. (2025). [Disentangling the factors of convergence between brains and computer vision models](https://arxiv.org/abs/2508.18226). *arXiv*. <a class="ref-back" href="#cite-43" aria-label="Вернуться к тексту">&#8617;</a>
40. {:#ref-40} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148(3), 574–591.
41. {:#ref-41} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160(1), 106–154.
42. {:#ref-42} Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236(92)90344-8). *Trends in Neurosciences*, 15(1), 20–25.
43. {:#ref-43} Landau, B., Smith, L. B., & Jones, S. S. (1988). [The importance of shape in early lexical learning](https://doi.org/10.1016/0885-2014(88)90014-7). *Cognitive Development*, 3(3), 299–321.
44. {:#ref-44} De Valois, R. L., Yund, E. W., & Hepler, N. (1982). [The orientation and direction selectivity of cells in macaque visual cortex](https://doi.org/10.1016/0042-6989(82)90112-2). *Vision Research*, 22(5), 531–544.
{: .tfs-refs}

{% endraw %}
