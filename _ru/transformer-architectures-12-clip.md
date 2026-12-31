---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-12-clip/
title: "Как CLIP и SigLIP сравнивают картинки с текстом"
date: 2026-11-12 21:00:00
last_updated: 2026-11-13
description: "CLIP сравнивает картинки со словами и находит фотографию по описанию, даже если её никто не подписывал. А вот надпись на снимке легко его обманывает"
tags: [transformer-architectures, clip, siglip, contrastive-learning, zero-shot, image-search, multimodal, computer-vision]
categories: machine-learning
thumbnail: /assets/posts/arch/12/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/12/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 12 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-12-clip-and-siglip">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a12_clip.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Наберите в поиске по фотографиям «лиса в снегу», и телефон найдёт ваших лис, хотя вы ни одного снимка не подписывали. Чтобы такой поиск заработал, картинки и слова надо уметь сравнивать. Для этого и те и другие превращают в векторы, и если картинка и слова об одном и том же, векторы у них похожи.

Так устроена модель CLIP, которую OpenAI выпустила в январе 2021 года<sup class="cite">[<a href="#ref-5" id="cite-1" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>. В ней два энкодера, один для картинок, другой для текста (их ещё называют башнями, на схемах в этом уроке так и подписано). Обучают их вместе: у фотографии и её подписи векторы должны быть близкими, а у фотографии и чужой подписи далёкими.

Обучали CLIP на 400 миллионах картинок вместе с текстом, который стоял рядом с ними в интернете: альтернативными описаниями (alt), заголовками, подписями. Размечать ничего не понадобилось.

Самая большая из моделей CLIP классифицировала ImageNet не хуже, чем свёрточная сеть ResNet-50. Но ResNet-50 обучали на 1,28 миллиона размеченных картинок из него, а CLIP этой разметкой не пользовался. Названия классов просто превратили в подписи и для каждой фотографии взяли ту, чей вектор оказался ближе всего.

А ещё CLIP научился читать. Через два месяца после выпуска исследователи OpenAI, которые изучают, что происходит внутри моделей, прилепили к яблоку сорта «гренни смит» бумажку со словом «iPod». И CLIP ответил, что это iPod<sup class="cite">[<a href="#ref-6" id="cite-2" data-ref="6" aria-label="Источник 6: Goh, G., Cammarata, N., Voss, C., et al. (2021). Multimodal neurons in artificial neural networks. Distill.">6</a>]</sup>. В разделе 8 мы повторим этот опыт на фотографиях из отпуска.

В 2023 году у Google появился SigLIP<sup class="cite">[<a href="#ref-7" id="cite-3" data-ref="7" aria-label="Источник 7: Zhai, X., Mustafa, B., Kolesnikov, A., &amp; Beyer, L. (2023). Sigmoid loss for language image pre-training. ICCV 2023.">7</a>]</sup>, и главное отличие у него в функции потерь. CLIP ищет подпись каждой фотографии среди всего батча, то есть тысяч пар, которые модель получает за один шаг обучения, и считает softmax по всем кандидатам.

А SigLIP для каждой пары отдельно отвечает, подходят ли эти двое друг другу, «да» или «нет», и вместо softmax берёт сигмоиду. Вроде бы мелочь, но благодаря ей он хорошо обучается на более скромном железе и на батчах поменьше.

Обе модели давно работают внутри других. Одни рисуют по вашему промпту, другие описывают ваши фотографии. О них раздел 11.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/hero-light.png" width="760" alt="Два энкодера CLIP превращают фотографию и подпись в векторы одной размерности. Фотографию обрабатывает Vision Transformer, на схеме это башня изображений, а подпись — трансформер, текстовая башня. Четыре фотографии и четыре подписи дают таблицу косинусов четыре на четыре. Четыре клетки на диагонали отвечают парам, которые подходят друг другу: обучение поднимает их и опускает остальные двенадцать" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/hero-dark.png" width="760" alt="Два энкодера CLIP превращают фотографию и подпись в векторы одной размерности. Фотографию обрабатывает Vision Transformer, на схеме это башня изображений, а подпись — трансформер, текстовая башня. Четыре фотографии и четыре подписи дают таблицу косинусов четыре на четыре. Четыре клетки на диагонали отвечают парам, которые подходят друг другу: обучение поднимает их и опускает остальные двенадцать" loading="lazy">

**Что мы сделаем**

1. Возьмём два тестовых набора из статьи о CLIP: 21 100 фотографий из 211 стран и ещё 5000 фотографий, каждую из которых люди описали пятью предложениями.
2. Превратим одну фотографию и одну подпись в векторы, шаг за шагом.
3. Напишем CLIP на PyTorch, загрузим в него веса OpenAI и сверим результат с Hugging Face.
4. Посчитаем функцию потерь CLIP вручную на настоящем батче и узнаем, зачем в ней температура.
5. Дадим CLIP угадать, в какой из 211 стран сделан снимок, без единого размеченного примера, а потом поищем по описанию среди 5000 фотографий.
6. Измерим, как далеко картинки от текстов в их «общем» пространстве, и обманем модель словом, написанным на фотографии.
7. Разберём SigLIP и сравним две функции потерь на одних и тех же данных, на батчах от 16 до 1024 пар.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Ноутбук скачает CLIP ViT-B/32 (605 МБ), SigLIP (813 МБ) и два маленьких энкодера из уроков 3 и 11 (по 90 МБ). Ещё он прочтёт с Hugging Face Hub около 6,7 ГБ фотографий, но на диск их не запишет. В памяти останутся только уменьшенные копии, примерно на 1 ГБ.

## Подготовка
{: id="setup"}

Маленький пакет `tfs` рисует графики и подсвечивает токены. Ещё он определяет, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import tarfile
import textwrap
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# images are teal, captions amber, the pairs that belong together rose, as in the figures
heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", COLORS["dec"]])
diverging = LinearSegmentedColormap.from_list(
    "diverging", [COLORS["enc"], "#FFFFFF", COLORS["dec"]]
)
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. На чём будем проверять
{: id="1-two-test-sets-from-clips-paper"}

Набор [*Country211*](https://github.com/openai/CLIP/blob/main/data/country211.md) OpenAI собрала специально для статьи о CLIP, чтобы проверить, умеет ли модель определять место съёмки. Фотографии взяли из [YFCC100M](https://multimediacommons.wordpress.com/yfcc100m-core-dataset/), открытого собрания ста миллионов снимков с Flickr<sup class="cite">[<a href="#ref-8" id="cite-4" data-ref="8" aria-label="Источник 8: Thomee, B., Shamma, D. A., Friedland, G., et al. (2016). YFCC100M: the new data in multimedia research. Communications of the ACM, 59(2). The source of Country211&#x27;s photos.">8</a>]</sup> под лицензиями Creative Commons, и у каждой записаны координаты GPS. Стран 211, на каждую по 100 тестовых фотографий.

В наборе [*COCO*](https://cocodataset.org/) от Microsoft<sup class="cite">[<a href="#ref-9" id="cite-5" data-ref="9" aria-label="Источник 9: Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: common objects in context. ECCV 2014. Annotations under CC BY 4.0; images from Flickr under their own licences.">9</a>]</sup> обычные повседневные сцены. Каждую фотографию показали пяти людям и каждого попросили описать её одним предложением. На 5000 таких снимков обычно и проверяют поиск фотографий по тексту<sup class="cite">[<a href="#ref-10" id="cite-6" data-ref="10" aria-label="Источник 10: Karpathy, A., &amp; Fei-Fei, L. (2015). Deep visual-semantic alignments for generating image descriptions. CVPR 2015. The 5,000-photo test split of COCO used in section 6.">10</a>]</sup>.

Оба набора ([Country211](https://huggingface.co/datasets/clip-benchmark/wds_country211) и [подписи COCO](https://huggingface.co/datasets/clip-benchmark/wds_mscoco_captions)) лежат на Hugging Face Hub в архивах tar формата [WebDataset](https://github.com/webdataset/webdataset): рядом с каждой фотографией записан номер её страны или её подписи. Читать такой архив можно прямо из сети, ничего не сохраняя. От каждой фотографии оставим маленький JPEG, 256 пикселей по короткой стороне.

```python
HUB = "https://huggingface.co/datasets/clip-benchmark/"


def examples(url, limit=None):
    """Yield (name, {extension: bytes}) for each example of a shard, as the bytes arrive."""
    count = 0
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = tarfile.open(fileobj=response, mode="r|")  # "|": a stream, read once
        name, files = None, {}
        for member in archive:
            stem, extension = member.name.rsplit(".", 1)
            if stem != name and files:
                yield name, files
                count += 1
                if limit and count >= limit:
                    return
                files = {}
            name = stem
            files[extension] = archive.extractfile(member).read()
        if files:
            yield name, files


def thumbnail(data, side=256):
    photo = Image.open(io.BytesIO(data)).convert("RGB")
    scale = side / min(photo.size)
    if scale < 1:
        new_size = (round(photo.width * scale), round(photo.height * scale))
        photo = photo.resize(new_size, Image.BICUBIC)
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def read_shards(urls, limit, label):
    """Stream the shards; make thumbnails in a pool of threads while the bytes arrive."""
    pending = []
    with ThreadPoolExecutor(8) as pool:
        for url in urls:
            for _, files in examples(url, limit):
                pending.append((pool.submit(thumbnail, files["jpg"]), label(files)))
        return [(job.result(), value) for job, value in pending]


def load(thumb):
    return Image.open(io.BytesIO(thumb)).convert("RGB")
```

Начнём с Country211. Нам нужен список стран и 21 100 тестовых фотографий. И ещё пять предложений, в которые авторы статьи вставляли название страны, они пригодятся в разделе 5.

```python
def text_file(path):
    return urllib.request.urlopen(HUB + path).read().decode().strip().split("\n")


COUNTRIES = text_file("wds_country211/resolve/main/classnames.txt")
PAPER_TEMPLATES = text_file(
    "wds_country211/resolve/main/zeroshot_classification_templates.txt"
)
start = time.time()
geo = read_shards(
    [HUB + f"wds_country211/resolve/main/test/{k}.tar" for k in range(4)],
    limit=30 if SMOKE else None,  # the shards are sorted by country
    label=lambda files: int(files["cls"]),
)
geo_thumbs = [thumb for thumb, _ in geo]
geo_truth = torch.tensor([country for _, country in geo])
print(len(COUNTRIES), "countries:", ", ".join(COUNTRIES[:6]), "...")
print(f"{len(geo_thumbs)} photos in {time.time() - start:.0f} s")
print("the paper's sentences:", PAPER_TEMPLATES)
```

<pre class="tfs-printed" markdown="0"><code>211 countries: Andorra, United Arab Emirates, Afghanistan, Antigua and Barbuda, Anguilla, Albania ...
21100 photos in 73 s
the paper&#x27;s sentences: [&#x27;a photo i took in {c}.&#x27;, &#x27;a photo i took while visiting {c}.&#x27;, &#x27;a photo from my home country of {c}.&#x27;, &#x27;a photo from my visit to {c}.&#x27;, &#x27;a photo showing the country of {c}.&#x27;]</code></pre>

Дальше 5000 тестовых фотографий COCO с подписями. У десяти снимков подписей почему-то шесть, а не пять. Сохраним все и для каждой запомним, к какой фотографии она относится.

```python
start = time.time()
coco = read_shards(
    [HUB + f"wds_mscoco_captions/resolve/main/test/{k}.tar" for k in range(5)],
    limit=64 if SMOKE else None,
    label=lambda files: [line.strip() for line in files["txt"].decode().split("\n")],
)
coco_thumbs = [thumb for thumb, _ in coco]
coco_captions = [[c for c in captions if c] for _, captions in coco]
captions = [c for photo_captions in coco_captions for c in photo_captions]
owner = torch.tensor(
    [i for i, cs in enumerate(coco_captions) for _ in cs]
)  # caption -> photo
first = torch.tensor([0] + np.cumsum([len(cs) for cs in coco_captions])[:-1].tolist())
BATCH = [26, 51, 27, 37, 50, 10, 23, 1]  # the eight photos the lesson comes back to
print(
    f"{len(coco_thumbs)} photos, {len(captions)} captions, in {time.time() - start:.0f} s"
)
size = sum(map(len, geo_thumbs + coco_thumbs)) / 1e6
print(f"all the thumbnails take {size:.0f} MB of memory")
```

<pre class="tfs-printed" markdown="0"><code>5000 photos, 25010 captions, in 23 s
all the thumbnails take 804 MB of memory</code></pre>

Посмотрим на четыре снимка из каждого набора:

```python
fig, axes = plt.subplots(2, 4, figsize=(12, 7))
SHOW = [
    (0, 0),
    (53, 24),
    (106, 18),
    (159, 7),
]  # (country, its k-th photo): places, no faces
for ax, (country, k) in zip(axes[0], SHOW):
    i = (geo_truth == country).nonzero()[k].item()
    ax.imshow(load(geo_thumbs[i]))
    ax.set_title(COUNTRIES[country], fontsize=10)
    ax.axis("off")
for ax, i in zip(axes[1], BATCH[:4]):
    ax.imshow(load(coco_thumbs[i]))
    ax.set_title(textwrap.fill(coco_captions[i][0], 34), fontsize=8, loc="left")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-01.png" alt="Наверху четыре снимка из Country211, внизу четыре из COCO. Над верхними написано название страны: Андорра, Алжир, Казахстан, Реюньон. Над нижними стоит первая из подписей, по-английски: собака держит в зубах жёлтую тарелку фрисби, сине-белый поезд едет по рельсам, на столе две миски супа с брокколи, белый корабль плывёт по озеру у подножия гор" loading="lazy">

*Фотографии: верхний ряд из Country211 (OpenAI, из YFCC100M, лицензии Creative Commons), нижний из COCO (снимки с Flickr, у каждого своя лицензия, подписи под CC BY 4.0).*

Задачи у этих наборов разные. Подпись COCO называет то, что видно на снимке, и таких фраз в обучающих данных CLIP миллионы. А Country211 больше похож на альбом из отпуска: улица, поле, тарелка с едой. Место съёмки обычно нигде не написано, и страну приходится угадывать по косвенным признакам, по растениям, например, или по машинам.

## 2. Как собака с тарелкой становится вектором
{: id="2-a-photo-and-a-caption-step-by-step"}

Друг с другом энкодеры CLIP никак не связаны. Картинку обрабатывает Vision Transformer, модель из урока 11, а подпись — энкодер трансформера. В конце у каждого стоит линейная проекция в общее пространство размерности 512, и там их векторы уже можно сравнивать.

Загрузим ViT-B/32, одну из самых маленьких открытых моделей CLIP, и превратим в векторы ту самую собаку с тарелкой и её первую подпись.

```python
CLIP = "openai/clip-vit-base-patch32"
clip_hf = CLIPModel.from_pretrained(CLIP).eval()
tokenizer = CLIPTokenizer.from_pretrained(CLIP)
processor = CLIPImageProcessor.from_pretrained(CLIP)
weights = clip_hf.state_dict()
vision_config = clip_hf.config.vision_config
text_config = clip_hf.config.text_config
print(
    "image tower:",
    vision_config.num_hidden_layers,
    "blocks of",
    vision_config.hidden_size,
)
print(
    "text tower:", text_config.num_hidden_layers, "blocks of", text_config.hidden_size
)
print("common space:", clip_hf.config.projection_dim, "numbers")

EXAMPLE = BATCH[0]
photo = load(coco_thumbs[EXAMPLE])
caption = coco_captions[EXAMPLE][0]
print("the caption:", caption)
```

<pre class="tfs-printed" markdown="0"><code>image tower: 12 blocks of 768
text tower: 12 blocks of 512
common space: 512 numbers
the caption: A dog holding a yellow frisbee in it&#x27;s mouth.</code></pre>

### Фотография
{: id="the-photo"}

**Шаг 1. Квадрат в 224 пикселя.** CLIP сжимает фотографию так, чтобы в её *короткой* стороне осталось 224 пикселя, а пропорции не изменились. Потом из середины вырезают квадрат 224×224. А ViT из урока 11 просто сплющивал в квадрат весь снимок.

Дальше каждый канал цвета нормализуют: вычитают среднее и делят на стандартное отклонение. Оба числа OpenAI посчитала по своим обучающим картинкам:

$$x_{c,i,j} = \frac{\text{пиксель}_{c,i,j} / 255 - \mu_c}{\sigma_c}.$$

```python
SIZE = vision_config.image_size
MEAN = torch.tensor(processor.image_mean).reshape(3, 1, 1)
STD = torch.tensor(processor.image_std).reshape(3, 1, 1)
print("mean:", processor.image_mean)
print("std:", processor.image_std)


def clip_pixels(photo, size=SIZE):
    width, height = photo.size
    scale = size / min(width, height)
    new_size = (max(size, int(width * scale)), max(size, int(height * scale)))
    photo = photo.resize(new_size, Image.BICUBIC)
    left = (photo.width - size) // 2
    top = (photo.height - size) // 2
    photo = photo.crop((left, top, left + size, top + size))
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - MEAN) / STD


x = clip_pixels(photo)
reference = processor(images=photo, return_tensors="pt")["pixel_values"][0]
print("our tensor:", tuple(x.shape))
levels = ((x - reference).abs() * STD * 255).max().item()  # back to 0..255 brightness
print(
    "largest difference from Hugging Face's processor:",
    round(levels, 2),
    "of 255 levels",
)
```

<pre class="tfs-printed" markdown="0"><code>mean: (0.48145466, 0.4578275, 0.40821073)
std: (0.26862954, 0.26130258, 0.27577711)
our tensor: (3, 224, 224)
largest difference from Hugging Face&#x27;s processor: 2.0 of 255 levels</code></pre>

Наш квадрат отличается от квадрата Hugging Face самое большее на два уровня яркости из 255.

**Шаг 2. Патчи по 32 пикселя.** ViT-B/32 режет квадрат на патчи со стороной 32 пикселя. Получается сетка 7×7, всего 49 патчей, и каждый вытягивают в 3 × 32 × 32 = 3072 числа. У модели из урока 11 патчи были по 16 пикселей, и получалось их 196. Здесь патчей вчетверо меньше, поэтому и вычислений примерно вчетверо меньше, зато теряются мелкие детали.

Проекция на ширину энкодера, 768, снова записана как свёртка, только смещения (bias) у неё нет.

```python
PATCH = vision_config.patch_size
grid = SIZE // PATCH
patches = (
    x.reshape(3, grid, PATCH, grid, PATCH)
    .permute(1, 3, 0, 2, 4)
    .reshape(grid * grid, -1)
)
print("patches:", tuple(patches.shape))

kernel = weights["vision_model.embeddings.patch_embedding.weight"]  # (768, 3, 32, 32)
by_matrix = patches @ kernel.reshape(kernel.shape[0], -1).T
by_conv = F.conv2d(x[None], kernel, stride=PATCH)[0].flatten(1).T
print("projected patches:", tuple(by_matrix.shape))
print(
    "matrix against convolution, largest difference:",
    (by_matrix - by_conv).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>patches: (49, 3072)
projected patches: (49, 768)
matrix against convolution, largest difference: 1.9550323486328125e-05</code></pre>

**Шаг 3. Токен класса, позиции и ещё одна нормализация.** Начало такое же, как в уроке 11: впереди 49 патчей ставят выученный вектор *класса*, а потом к каждому из 50 векторов прибавляют выученный вектор позиции.

А вот чего у ViT из урока 11 не было: перед первым блоком CLIP ещё раз нормализует всю последовательность. Слой называется `pre_layrnorm`. Да, именно так: в чекпойнте Hugging Face из слова layer выпала буква «e», и теперь это, видимо, навсегда.

```python
class_vector = weights["vision_model.embeddings.class_embedding"]
positions = weights["vision_model.embeddings.position_embedding.weight"]
sequence = torch.cat([class_vector[None], by_matrix]) + positions
print("class token + 49 patches, with positions:", tuple(sequence.shape))
sequence = F.layer_norm(
    sequence,
    (sequence.shape[-1],),
    weights["vision_model.pre_layrnorm.weight"],
    weights["vision_model.pre_layrnorm.bias"],
)
```

<pre class="tfs-printed" markdown="0"><code>class token + 49 patches, with positions: (50, 768)</code></pre>

**Шаг 4. Двенадцать блоков и выход токена класса.** Блоки такие же, как у ViT, только активация в полносвязном слое другая, `quick_gelu`, $$x \cdot \sigma(1{,}702\,x)$$, где $$\sigma$$ — сигмоида. Результат почти как у GELU, а считать дешевле.

Свои блоки мы напишем в разделе 3, а пока пропустим последовательность через саму модель. Из всего выхода возьмём один вектор, тот, что стоит на месте токена класса. Последняя нормализация, проекция с 768 чисел на общие 512, и вектор фотографии готов.

```python
with torch.no_grad():
    theirs = clip_hf.vision_model.embeddings(x[None])
    theirs = clip_hf.vision_model.pre_layrnorm(theirs)
    tower = clip_hf.vision_model(pixel_values=x[None])
    image_vector = clip_hf.visual_projection(tower.pooler_output)[0]
print(
    "our sequence against the model's, largest difference:",
    (sequence - theirs[0]).abs().max().item(),
)
print("after the blocks:", tuple(tower.last_hidden_state.shape))
print("the class token's output, normalised:", tuple(tower.pooler_output.shape))
print("the image's vector:", tuple(image_vector.shape))
```

<pre class="tfs-printed" markdown="0"><code>our sequence against the model&#x27;s, largest difference: 3.1366944313049316e-06
after the blocks: (1, 50, 768)
the class token&#x27;s output, normalised: (1, 768)
the image&#x27;s vector: (512,)</code></pre>

### Подпись
{: id="the-caption"}

**Шаг 1. Токены.** Токенизатор переводит текст в строчные буквы и режет его на кусочки BPE (такой токенизатор мы собирали в уроке 1 первого курса). Конец каждого слова помечен знаком `</w>`, а по краям подписи стоят начальный и конечный токены. В словаре 49 408 кусочков. Вместе с краями в подписи может быть до 77 токенов, всё остальное обрезается.

```python
encoded = tokenizer([caption], truncation=True, return_tensors="pt")
ids = encoded["input_ids"][0]
pieces = tokenizer.convert_ids_to_tokens(ids)
token_chips(
    [pieces],
    ids=[ids.tolist()],
    strong=lambda row, col, token: token == "<|endoftext|>",
    mark_spaces=False,
    max_width=700,
)
print(len(ids), "tokens, the start and end markers included")
```

<pre class="tfs-printed" markdown="0"><code>13 tokens, the start and end markers included</code></pre>

<img class="tfs-output" src="/assets/posts/arch/12/output-02.png" alt="Подпись о собаке и тарелке фрисби превратилась в тринадцать токенов. Под каждой плашкой стоит номер токена в словаре. Тёмным выделен конечный токен, &lt;|endoftext|&gt;, номер у него самый большой, 49 407" loading="lazy">

Почти каждому слову хватило одного кусочка, только *it's* распалось на *it* и *'s*. Даже *frisbee* не пришлось резать, хотя номер у него близок к концу словаря. Кусочки добавляли в порядке частоты, так что встречайся это слово чуть реже, своего кусочка у него бы не было.

**Шаг 2. Эмбеддинги и позиции.** По номеру каждого токена берут строку из таблицы 49 408 × 512 и прибавляют к ней выученный вектор позиции, как в GPT-2.

```python
token_table = weights["text_model.embeddings.token_embedding.weight"]
text_positions = weights["text_model.embeddings.position_embedding.weight"]
n = len(ids)
text_sequence = token_table[ids] + text_positions[:n]
print("token table:", tuple(token_table.shape))
print("the caption as a sequence:", tuple(text_sequence.shape))
```

<pre class="tfs-printed" markdown="0"><code>token table: (49408, 512)
the caption as a sequence: (13, 512)</code></pre>

**Шаг 3. Двенадцать блоков с каузальной маской.** Здесь есть странность. CLIP ничего не пишет, для текста у него *энкодер*, и всё-таки каждый токен в нём получает данные только от себя и от предыдущих, как в GPT.

Зачем? В статье это объясняют<sup class="cite">[<a href="#ref-5" id="cite-7" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>: с такой маской можно было бы начать с готовой языковой модели или заодно учить энкодер предсказывать текст. Авторы оставили себе такую возможность, но проверять её не стали.

Маска прибавляет минус бесконечность ко всем оценкам внимания выше диагонали, и после softmax эти веса становятся нулями:

```python
causal = torch.full((n, n), float("-inf")).triu(1)
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.imshow(
    torch.isfinite(causal),
    cmap=LinearSegmentedColormap.from_list("m", ["#FFFFFF", COLORS["att"]]),
)
ax.set_xticks(range(n), pieces, rotation=90, fontsize=8)
ax.set_yticks(range(n), pieces, fontsize=8)
ax.set_xlabel("may look at")
ax.set_title("which tokens each token may see")
ax.grid(False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-03.png" alt="Каждый токен получает данные только от себя и от тех, что стоят до него. Закрашенные клетки складываются в треугольник: начальному токену доступна одна клетка, конечному — вся строка, а с ней и вся подпись" loading="lazy">

**Шаг 4. Выход конечного токена.** Данные от всей подписи получает только последний токен. Поэтому его выход и берут как вектор подписи, а у BERT для этого берут выход `[CLS]`. Номер у конечного токена самый большой в словаре, 49 407, так что найти его место можно через `argmax` по номерам. Дальше, как и у картинки, последняя нормализация и проекция, здесь с 512 на 512.

```python
with torch.no_grad():
    theirs = clip_hf.text_model.embeddings(input_ids=ids[None])
    tower = clip_hf.text_model(input_ids=ids[None])
    end = ids.argmax()
    at_end = tower.last_hidden_state[0, end]
    text_vector = clip_hf.text_projection(tower.pooler_output)[0]
print(
    "our sequence against the model's, largest difference:",
    (text_sequence - theirs[0]).abs().max().item(),
)
print("the end token sits at position", end.item(), "of", n)
print(
    "the model's summary is the output at that position:",
    torch.equal(at_end, tower.pooler_output[0]),
)
print("the caption's vector:", tuple(text_vector.shape))
```

<pre class="tfs-printed" markdown="0"><code>our sequence against the model&#x27;s, largest difference: 0.0
the end token sits at position 12 of 13
the model&#x27;s summary is the output at that position: True
the caption&#x27;s vector: (512,)</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/text-tower-light.png" width="760" alt="Путь подписи через текстовый энкодер CLIP. Её переводят в строчные буквы и режут на токены BPE, а по краям ставят начальный и конечный. Каждый токен получает эмбеддинг и выученную позицию и проходит двенадцать блоков с каузальной маской. Выход конечного токена нормализуют, проецируют и делят на его длину" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/text-tower-dark.png" width="760" alt="Путь подписи через текстовый энкодер CLIP. Её переводят в строчные буквы и режут на токены BPE, а по краям ставят начальный и конечный. Каждый токен получает эмбеддинг и выученную позицию и проходит двенадцать блоков с каузальной маской. Выход конечного токена нормализуют, проецируют и делят на его длину" loading="lazy">

### Сравниваем два вектора
{: id="where-the-two-meet"}

Каждый вектор делят на его длину, и длина у обоих становится равной единице. Теперь их скалярное произведение равно косинусу угла между ними. Сравним нашу собаку с её собственной подписью и с первыми подписями семи других фотографий COCO:

```python
others = [coco_captions[i][0] for i in BATCH]
with torch.no_grad():
    batch = tokenizer(others, padding=True, truncation=True, return_tensors="pt")
    other_vectors = clip_hf.text_projection(clip_hf.text_model(**batch).pooler_output)
image_unit = F.normalize(image_vector, dim=-1)
text_units = F.normalize(other_vectors, dim=-1)
cosines = text_units @ image_unit
rows = []
for text, value in zip(others, cosines.tolist()):
    rows.append({"caption": text[:70], "cosine with the photo": value})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">caption</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">cosine with the photo</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A dog holding a yellow frisbee in it&#x27;s mouth.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.355</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A blue and white train is moving on the rails.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Two bowls filled with broccoli soup on top of a table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.143</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A white boat floating on a lake under mountains.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.085</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A IMAGE OF A TOWER CLOCK WITH THE CLOCK ON IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.188</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A green vase filed with red roses sitting on top of table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.089</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A cat peering into a wooden bowl which is sitting on a table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.158</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A traffic light over a street surrounded by tall buildings.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.122</td></tr></tbody></table></div>

Своя подпись победила с большим отрывом. Правда, до 1 её косинусу далеко, да и у чужих подписей он не падает до 0.

## 3. Пишем CLIP на PyTorch
{: id="3-clip-in-pytorch"}

Оба энкодера собраны из одинаково устроенных блоков. Нормализация слоя стоит перед вниманием и перед полносвязным слоем (MLP), как в GPT-2. Вниманию можно передать маску, хотя для картинок она никогда не понадобится.

```python
def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q = self.query(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        return x + self.fc2(quick_gelu(self.fc1(self.norm2(x))))
```

Сами энкодеры повторяют шаги из раздела 2. Маска у текста теперь закрывает не только следующие токены, но и дополнение (padding), то есть заполнители, которыми короткие подписи дотягивают до самой длинной в батче. Там тоже минус бесконечность.

```python
class ImageTower(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        d, p = c.hidden_size, c.patch_size
        self.patch_embed = nn.Conv2d(3, d, kernel_size=p, stride=p, bias=False)
        self.cls = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.zeros((c.image_size // p) ** 2 + 1, d))
        self.norm_pre = nn.LayerNorm(d)
        blocks = [
            Block(d, c.num_attention_heads, c.intermediate_size)
            for _ in range(c.num_hidden_layers)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.norm_post = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out, bias=False)

    def forward(self, pixels):
        x = self.patch_embed(pixels).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], 1, -1), x], dim=1) + self.pos
        x = self.norm_pre(x)
        for block in self.blocks:
            x = block(x)
        return self.proj(self.norm_post(x[:, 0]))


class TextTower(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        d = c.hidden_size
        self.tok = nn.Embedding(c.vocab_size, d)
        self.pos = nn.Parameter(torch.zeros(c.max_position_embeddings, d))
        blocks = [
            Block(d, c.num_attention_heads, c.intermediate_size)
            for _ in range(c.num_hidden_layers)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out, bias=False)

    def forward(self, ids, attention_mask):
        n = ids.shape[1]
        x = self.tok(ids) + self.pos[:n]
        causal = torch.full((n, n), float("-inf"), device=ids.device).triu(1)
        padding = torch.zeros(attention_mask.shape, device=ids.device)
        padding = padding.masked_fill(attention_mask == 0, float("-inf"))
        mask = causal[None, None] + padding[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        end = ids.argmax(dim=-1)  # the end token has the largest id
        return self.proj(x[torch.arange(len(ids)), end])


class CLIP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image = ImageTower(config.vision_config, config.projection_dim)
        self.text = TextTower(config.text_config, config.projection_dim)
        self.logit_scale = nn.Parameter(torch.zeros(()))
```

Тензоры в чекпойнте Hugging Face называются иначе, чем у нас, поэтому понадобится функция, которая их переименует.

```python
def rename(state):
    top = {
        "vision_model.embeddings.patch_embedding": "image.patch_embed",
        "vision_model.embeddings.class_embedding": "image.cls",
        "vision_model.embeddings.position_embedding.weight": "image.pos",
        "vision_model.pre_layrnorm": "image.norm_pre",
        "vision_model.post_layernorm": "image.norm_post",
        "visual_projection": "image.proj",
        "text_model.embeddings.token_embedding": "text.tok",
        "text_model.embeddings.position_embedding.weight": "text.pos",
        "text_model.final_layer_norm": "text.norm",
        "text_projection": "text.proj",
        "logit_scale": "logit_scale",
    }
    inside = {
        "self_attn.q_proj": "attn.query",
        "self_attn.k_proj": "attn.key",
        "self_attn.v_proj": "attn.value",
        "self_attn.out_proj": "attn.out",
        "layer_norm1": "norm1",
        "layer_norm2": "norm2",
        "mlp.fc1": "fc1",
        "mlp.fc2": "fc2",
    }
    out = {}
    for key, value in state.items():
        if "position_ids" in key:
            continue  # a buffer of 0, 1, 2, ..., not a weight
        for tower, ours in [
            ("vision_model.encoder.layers.", "image"),
            ("text_model.encoder.layers.", "text"),
        ]:
            if key.startswith(tower):
                number, rest = key.removeprefix(tower).split(".", 1)
                for theirs, mine in inside.items():
                    rest = rest.replace(theirs, mine)
                key = f"{ours}.blocks.{number}.{rest}"
        for theirs, mine in top.items():
            if key.startswith(theirs):
                key = mine + key[len(theirs) :]
        out[key] = value
    return out


clip = CLIP(clip_hf.config)
clip.load_state_dict(rename(weights), strict=True)
clip = clip.to(device).eval()
clip_hf = clip_hf.to(device)
```

Пропустим через нашу модель и через модель Hugging Face одни и те же восемь фотографий и подписей:

```python
check = [load(coco_thumbs[i]) for i in BATCH]
with torch.no_grad():
    pixels = torch.stack([clip_pixels(photo) for photo in check]).to(device)
    batch = tokenizer(others, padding=True, truncation=True, return_tensors="pt").to(
        device
    )
    ours_image = clip.image(pixels)
    ours_text = clip.text(batch["input_ids"], batch["attention_mask"])
    theirs_image = clip_hf.visual_projection(
        clip_hf.vision_model(pixel_values=pixels).pooler_output
    )
    theirs_text = clip_hf.text_projection(clip_hf.text_model(**batch).pooler_output)
print(
    "image vectors, largest difference:", (ours_image - theirs_image).abs().max().item()
)
print("text vectors, largest difference:", (ours_text - theirs_text).abs().max().item())
print("logit scale:", clip.logit_scale.item(), "->", clip.logit_scale.exp().item())
```

<pre class="tfs-printed" markdown="0"><code>image vectors, largest difference: 0.0
text vectors, largest difference: 1.430511474609375e-06
logit scale: 4.605170249938965 -&gt; 100.0</code></pre>

Модели совпали с точностью до округления 32-битных чисел. А в последней строке вывода стоит единственный параметр, который не относится ни к одному из энкодеров. Это масштаб, на который функция потерь умножает косинусы: справа он сам, 100, слева его логарифм, 4,605.

## 4. Считаем потерю вручную
{: id="4-the-loss-by-hand-on-a-real-batch"}

Чтобы у фотографии и её подписи векторы получались близкими, их надо сравнивать не только друг с другом, но и с чужими. За один шаг обучения модель получает батч из $$N$$ пар: фотографии $$x_1, \dots, x_N$$ и подписи к ним $$t_1, \dots, t_N$$ (буква $$t$$ здесь от слова «текст»). Энкодеры выдают векторы единичной длины, $$u_i$$ для фотографий и $$v_j$$ для подписей, и каждую фотографию сравнивают с каждой подписью:

$$s_{ij} = \frac{u_i \cdot v_j}{\tau},$$

и получается таблица $$N \times N$$ из косинусов, делённых на *температуру* $$\tau$$. В строке $$i$$ нужно выбрать подпись для фотографии, и из $$N$$ подписей верна одна, $$t_i$$. В столбце $$j$$ наоборот, для подписи нужно выбрать фотографию. Обе задачи — обычная классификация, поэтому CLIP считает для каждой перекрёстную энтропию и берёт среднее:

$$\mathcal{L} = \frac{1}{2N} \sum_{i=1}^{N} \left( -\log \frac{e^{s_{ii}}}{\sum_{j} e^{s_{ij}}} -
  \log \frac{e^{s_{ii}}}{\sum_{j} e^{s_{ji}}} \right).$$

Первое слагаемое в скобках мало, когда для фотографии $$i$$ среди всех $$N$$ подписей выбрана её собственная, второе — когда для подписи $$i$$ выбрана её фотография.

Такие функции потерь называются *контрастивными* (contrastive), а конкретно эта *InfoNCE*<sup class="cite">[<a href="#ref-11" id="cite-8" data-ref="11" aria-label="Источник 11: van den Oord, A., Li, Y., &amp; Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv.">11</a>]</sup>. Отрицательные примеры для неё искать не нужно, это просто остальные пары того же батча. Посчитаем потерю на наших восьми фотографиях с их первыми подписями:

```python
batch_ids = BATCH
batch_photos = [load(coco_thumbs[i]) for i in batch_ids]
batch_texts = [coco_captions[i][0] for i in batch_ids]
with torch.no_grad():
    pixels = torch.stack([clip_pixels(photo) for photo in batch_photos]).to(device)
    tokens = tokenizer(
        batch_texts, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    u = F.normalize(clip.image(pixels), dim=-1).cpu()
    v = F.normalize(
        clip.text(tokens["input_ids"], tokens["attention_mask"]), dim=-1
    ).cpu()
cosine = u @ v.T
scale = clip.logit_scale.exp().item()
logits = scale * cosine
labels = torch.arange(len(batch_ids))
loss_photos = F.cross_entropy(logits, labels)
loss_captions = F.cross_entropy(logits.T, labels)
print("1 / temperature:", round(scale, 1))
print("photos find their captions:", round(loss_photos.item(), 3))
print("captions find their photos:", round(loss_captions.item(), 3))
print("CLIP's loss:", round((loss_photos.item() + loss_captions.item()) / 2, 3))
```

<pre class="tfs-printed" markdown="0"><code>1 / temperature: 100.0
photos find their captions: 0.032
captions find their photos: 0.001
CLIP&#x27;s loss: 0.016</code></pre>

Обе половины потери близки к нулю, то есть почти все пары нашлись уверенно. Вот косинусы, по которым она посчитана:

```python
fig, ax = plt.subplots(figsize=(9.5, 8.4))
ax.imshow(cosine, cmap=heat, vmin=cosine.min(), vmax=cosine.max())
for i in range(len(batch_ids)):
    for j in range(len(batch_ids)):
        strong = cosine[i, j] > cosine.min() + 0.7 * (cosine.max() - cosine.min())
        ink = "white" if strong else COLORS["ink"]
        ax.text(
            j, i, f"{cosine[i, j]:.2f}", ha="center", va="center", fontsize=9, color=ink
        )
short = [textwrap.shorten(t, 28, placeholder="…") for t in batch_texts]
ax.set_xticks(range(len(short)), short, rotation=40, ha="right", fontsize=8)
ax.set_yticks([])
ax.grid(False)
for i, row_photo in enumerate(batch_photos):  # each photo as the label of its row
    small = row_photo.resize((round(80 * row_photo.width / row_photo.height), 80))
    picture = OffsetImage(np.asarray(small), zoom=0.55)
    label = AnnotationBbox(
        picture, (-0.6, i), box_alignment=(1, 0.5), frameon=False, annotation_clip=False
    )
    ax.add_artist(label)
ax.set_title(
    "cosine of every photo with every caption; the diagonal holds the true pairs",
    loc="left",
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-04.png" alt="У каждой фотографии самый большой косинус со своей подписью, эти клетки стоят на диагонали. Строкам отвечают восемь фотографий, столбцам их подписи, косинусы лежат между 0,04 и 0,35. В последней строке подпись о башне с часами набрала 0,26, почти столько же, сколько собственная подпись фотографии со светофором, 0,27" loading="lazy">

В столбцах самое большое число тоже на диагонали. Хуже всего вышло со светофором, подпись о башне с часами набрала почти столько же. И не зря: на том же снимке, в просвете улицы, виден силуэт далёкой башни.

Все 64 косинуса — небольшие положительные числа, и различаются они мало. Поэтому и понадобилась температура: деление на $$\tau$$ увеличивает разницу между ними перед softmax.

### Что делает температура
{: id="what-the-temperature-does"}

Саму $$\tau$$ CLIP учит вместе с весами. Хранит он логарифм обратной величины, $$\log(1/\tau)$$, поэтому температура всегда положительна. Начали с $$\tau = 0{,}07$$, а величине $$1/\tau$$ запретили подниматься выше 100. Туда она и поднялась: у опубликованного чекпойнта температура ровно 1/100.

Вот одна строка нашей таблицы, превращённая в вероятности при трёх температурах:

```python
row = 1
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for ax, tau in zip(axes, [1.0, 0.07, 1 / scale]):
    p = (cosine[row] / tau).softmax(-1)
    colors = [COLORS["dec"] if j == row else COLORS["line"] for j in range(len(p))]
    ax.bar(range(len(p)), p, color=colors)
    ax.set_title(f"τ = {tau:.3g}", fontsize=11)
    ax.set_xticks(range(len(p)), [f"t{j + 1}" for j in range(len(p))], fontsize=8)
axes[0].set_ylabel("probability of each caption")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-05.png" alt="Чем ниже температура, тем увереннее выбор. Столбики показывают вероятности восьми подписей, от t1 до t8, для фотографии с поездом при трёх температурах: 1; 0,07 и 0,01. При первой они почти равны, при второй верная подпись получает чуть больше половины, при третьей почти всё" loading="lazy">

При $$\tau = 1$$ разница между косинусами в одну-две десятых почти ничего не меняет, и каждая подпись получает примерно по одной восьмой. Если бы мы оставили такую температуру, потеря не опустилась бы ниже примерно $$\log N$$, какими бы хорошими ни были векторы. А при температуре CLIP из тех же косинусов получается уверенный выбор.

Зачем этой функции потерь много примеров сразу? По нашему батчу это как раз видно. Его восемь фотографий слишком непохожи: собака, поезд, суп, корабль. Чужую подпись отличить легко, и научиться на таком батче нечему. Трудный случай в нём один, та самая башня с часами.

OpenAI обучала CLIP на батчах по 32 768 пар<sup class="cite">[<a href="#ref-5" id="cite-9" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>, так что на каждую фотографию приходилось 32 767 чужих подписей. Среди стольких найдутся и почти верные, скажем, другая собака с другой игрушкой. На таких трудных отрицательных примерах (hard negatives) модель и учится, поэтому CLIP и нужны огромные батчи.

## 5. Где сделан этот снимок?
{: id="5-where-was-this-photo-taken"}

Обычный классификатор хранит для каждого класса вектор весов, выученный по размеченным примерам, и сравнивает с ним вектор фотографии. А у CLIP такой вектор можно сделать из обычного предложения. Напишите по подписи на класс, пропустите их через текстовый энкодер, и матрица из этих векторов *и есть* классификатор. Размеченных фотографий не понадобилось, поэтому это и называется *zero-shot*, «без единого примера».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/zero-shot-light.png" width="760" alt="Классификатор можно собрать из предложений, по одному на страну. Фразы a photo i took in Iceland, in Japan, in Italy и in Brazil («фото, которое я снял в Исландии», в Японии, в Италии, в Бразилии) текстовый энкодер превращает в векторы, строки матрицы весов. Вектор фотографии скалярно умножают на каждую строку, и самая высокая оценка, здесь у Исландии, становится ответом" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/zero-shot-dark.png" width="760" alt="Классификатор можно собрать из предложений, по одному на страну. Фразы a photo i took in Iceland, in Japan, in Italy и in Brazil («фото, которое я снял в Исландии», в Японии, в Италии, в Бразилии) текстовый энкодер превращает в векторы, строки матрицы весов. Вектор фотографии скалярно умножают на каждую строку, и самая высокая оценка, здесь у Исландии, становится ответом" loading="lazy">

Классами у нас будут 211 стран из Country211. Кто гадает наобум, угадает один раз из 211. Для нашей модели, ViT-B/32, в статье стоит 17,8 %<sup class="cite">[<a href="#ref-5" id="cite-10" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>, с этим числом и сравним.

Сначала пропустим все фотографии обоих наборов через энкодер картинок. Этих векторов хватит до конца урока.

```python
@torch.no_grad()
def embed_photos(thumbs, pixels_of, image_tower, batch_size=256):
    vectors = []
    with ThreadPoolExecutor(8) as pool:  # decode and resize in parallel
        for start in range(0, len(thumbs), batch_size):
            chunk = thumbs[start : start + batch_size]
            pixels = torch.stack(list(pool.map(lambda t: pixels_of(load(t)), chunk)))
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out = image_tower(pixels.to(device))
            vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


@torch.no_grad()
def clip_texts(texts, batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = tokenizer(chunk, padding=True, truncation=True, return_tensors="pt")
        tokens = tokens.to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out = clip.text(tokens["input_ids"], tokens["attention_mask"])
        vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


start = time.time()
clip_geo_photos = embed_photos(geo_thumbs, clip_pixels, clip.image)
clip_coco_photos = embed_photos(coco_thumbs, clip_pixels, clip.image)
print(
    "Country211:", tuple(clip_geo_photos.shape), "COCO:", tuple(clip_coco_photos.shape)
)
print(f"in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>Country211: (21100, 512) COCO: (5000, 512)
in 73 s</code></pre>

Понадобятся две функции. Первая собирает классификатор, а вторая считает, как часто верная страна стоит у модели на первом месте и как часто попадает в первую пятёрку.

```python
def country_classifier(templates, encode=clip_texts):
    rows = []
    for country in COUNTRIES:
        sentences = [template.format(c=country) for template in templates]
        mean = encode(sentences).mean(dim=0)  # several sentences per class: average
        rows.append(F.normalize(mean, dim=-1))
    return torch.stack(rows)


def accuracy(scores, truth):
    top5 = scores.topk(5, dim=-1).indices
    top1 = (top5[:, 0] == truth).float().mean().item()
    within5 = (top5 == truth[:, None]).any(dim=-1).float().mean().item()
    return top1, within5
```

Многое зависит от того, как написать предложение. Одно название страны для подписи странновато, а *a photo i took in Italy.* («фото, которое я снял в Италии») люди и правда пишут под снимками из отпуска. На таких текстах CLIP и обучали.

Авторы статьи брали несколько таких предложений и усредняли их векторы. Для Country211 это те пять, что мы загрузили в начале. Попробуем одно название, две фразы по отдельности и все пять вместе.

```python
TEMPLATES = {
    "Italy": ["{c}"],
    "a photo of Italy.": ["a photo of {c}."],
    "a photo i took in Italy.": ["a photo i took in {c}."],
    "the paper's five sentences, averaged": PAPER_TEMPLATES,
}
rows = []
for name, templates in TEMPLATES.items():
    scores = clip_geo_photos @ country_classifier(templates).T
    top1, within5 = accuracy(scores, geo_truth)
    rows.append({"classes written as": name, "top-1": top1, "in the top 5": within5})
print("chance:", round(1 / len(COUNTRIES), 4))
table(pd.DataFrame(rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>chance: 0.0047</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">classes written as</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top-1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Italy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.140</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.341</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo of Italy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.356</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo i took in Italy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.379</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the paper&#x27;s five sentences, averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.172</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.402</td></tr></tbody></table></div>

Чем естественнее подпись, тем лучше ответ, а среднее по пяти предложениям обошло всё, что мы пробовали по отдельности. У нас вышло 17,2 %. Столько же у этого чекпойнта в [бенчмарке OpenCLIP](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_classification_results.csv), а в самой статье, в её таблице 11, стоит 17,8 %.

Страну модель угадала примерно для каждой шестой фотографии, а в первую пятёрку верная страна попала у двух из пяти. И это без единого размеченного снимка.

А какие страны получаются лучше всего? Вот первые двадцать:

```python
clip_geo = country_classifier(PAPER_TEMPLATES)
predicted = (clip_geo_photos @ clip_geo.T).argmax(dim=-1)
present = sorted(set(geo_truth.tolist()))
per_country = {
    k: (predicted[geo_truth == k] == k).float().mean().item() for k in present
}
top = sorted(present, key=lambda k: per_country[k])[-20:]
fig, ax = plt.subplots(figsize=(8, 6.4))
ax.barh([COUNTRIES[k] for k in top], [per_country[k] for k in top], color=COLORS["enc"])
ax.axvline(1 / len(COUNTRIES), color=COLORS["muted"], linestyle="--", linewidth=1)
ax.set_xlabel("share of the country's photos placed correctly")
ax.set_title("the twenty countries CLIP ViT-B/32 places best")
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
plt.show()
never = sum(per_country[k] == 0 for k in present)
print(f"countries where not one photo is placed correctly: {never} of {len(present)}")
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-06.png" alt="Лучше всего CLIP определяет Бутан и Фолклендские острова. Столбики показывают долю фотографий страны, отнесённых к ней верно: от 0,59 у Бутана и 0,57 у Фолклендских островов до 0,37 у Таджикистана. Пунктиром у левого края отмечено гадание наобум" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>countries where not one photo is placed correctly: 2 of 211</code></pre>

Самым туристическим странам первые места не достались. Зато в двадцатке Бутан, Фолклендские и Фарерские острова, Шпицберген, Антарктида: постройки, пейзаж или климат там такие, каких больше нигде не встретишь. А ни одной фотографии модель не угадала только у двух стран.

Фотографий у каждой страны по 100. Если какую-то модель назвала гораздо чаще, значит, она просто склонна отвечать именно так. Вот самые частые ошибки и страны, которые она называет чаще других:

```python
mistakes = Counter()
for truth, guess in zip(geo_truth.tolist(), predicted.tolist()):
    if truth != guess:
        mistakes[(COUNTRIES[truth], COUNTRIES[guess])] += 1
rows = []
for (truth, guess), k in mistakes.most_common(10):
    rows.append({"taken in": truth, "placed in": guess, "photos": k})
display(table(pd.DataFrame(rows), digits=0))
named = Counter(COUNTRIES[guess] for guess in predicted.tolist())
rows = [{"country": c, "photos placed there": k} for c, k in named.most_common(8)]
table(pd.DataFrame(rows), digits=0)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">taken in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">placed in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">photos</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Panama</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gabon</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Jersey</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Guernsey</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tonga</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Palau</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Georgia and South Sandwich Is.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Falkland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Saudi Arabia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Namibia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Benin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Central African Republic</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Georgia and South Sandwich Is.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Antarctica</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Namibia</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Botswana</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sudan</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">South Sudan</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Myanmar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Laos</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">country</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">photos placed there</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Palau</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Angola</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">364</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cayman Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">318</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mauritania</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">307</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cabo Verde</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">293</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">French Guiana</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">275</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Aland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">271</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Falkland Islands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">258</td></tr></tbody></table></div>

Большинство частых ошибок сделал бы и человек. Джерси и Гернси — соседи по Нормандским островам, Южная Георгия похожа и на Фолкленды, и на Антарктиду, а Судан легко принять за Южный Судан. Но почему Панама показалась модели Габоном, загадка. Тридцать восемь раз!

С ответами, которые модель даёт слишком часто, дело в другом. Палау, Анголе, Каймановым островам и Мавритании досталось в три-четыре раза больше фотографий, чем у них есть. Когда на снимке ничто не указывает на какую-то одну страну, классификатор раз за разом выдаёт одни и те же несколько названий. Это уже перекос самой модели.

## 6. Три зебры, один жираф и поиск по описанию
{: id="6-search-by-description"}

Поиск считает то же самое, только наоборот: берёт одно предложение и сравнивает его со всеми фотографиями. Вот четыре запроса, и последний из них проверяет, умеет ли модель считать:

```python
QUERIES = [
    "a cat sleeping on a laptop",
    "a giraffe eating leaves from a tree",
    "an elephant drinking water",
    "three zebras and one giraffe",
]
query_vectors = clip_texts(QUERIES)
best = (query_vectors @ clip_coco_photos.T).topk(5, dim=-1)
fig, axes = plt.subplots(len(QUERIES), 5, figsize=(12, 2.6 * len(QUERIES)))
for row_axes, query, scores, found in zip(axes, QUERIES, best.values, best.indices):
    for ax, score, i in zip(row_axes, scores.tolist(), found.tolist()):
        ax.imshow(load(coco_thumbs[i]))
        ax.set_title(f"{score:.3f}", fontsize=8)
        ax.axis("off")
    row_axes[0].text(
        -0.08,
        0.5,
        query,
        transform=row_axes[0].transAxes,
        rotation=90,
        ha="right",
        va="center",
        fontsize=9,
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/output-07.png" alt="Кошек, жирафов и слонов CLIP нашёл, а вместо трёх зебр с одним жирафом выдал одних зебр. Запросы сверху вниз: «кошка спит на ноутбуке», «жираф ест листья с дерева», «слон пьёт воду», «три зебры и один жираф», на каждый нашлось по пять фотографий. В последнем ряду зебр то две, то три, то четыре, а жирафа нет ни одного. Над каждым снимком стоит косинус с запросом, от 0,311 до 0,343" loading="lazy">

*Фотографии: COCO, снимки с Flickr, у каждого своя лицензия.*

Снимка с тремя зебрами и одним жирафом среди этих 5000 может и не быть. Но жирафы-то там есть, они нашлись по второму запросу, а здесь в первую пятёрку не попал ни один. Всё решили зебры, а остальные слова почти не повлияли. В статье о CLIP подсчёт предметов на картинке так и назван среди задач, с которыми он справляется хуже всего<sup class="cite">[<a href="#ref-5" id="cite-11" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>.

Теперь измерим, насколько хорошо он ищет. Запросами будут сами подписи COCO. У каждой из 25 010 подписей ровно одна верная фотография среди 5000, её собственная. Полнота, *recall@k*, показывает, для какой доли подписей эта фотография нашлась среди первых k результатов, а `median rank` — её место у типичной подписи.

Потом наоборот: для каждой фотографии ищем подпись среди всех 25 010 и засчитываем ответ, если среди первых k есть хотя бы одна из её собственных пяти.

```python
def summary(ranks):
    result = {f"recall@{k}": (ranks < k).float().mean().item() for k in (1, 5, 10)}
    result["median rank"] = ranks.float().median().item() + 1
    return result


def text_to_image(caption_vectors, photo_vectors, owner, chunk=4096):
    ranks = []
    for start in range(0, len(caption_vectors), chunk):
        scores = caption_vectors[start : start + chunk] @ photo_vectors.T
        right = scores[torch.arange(len(scores)), owner[start : start + chunk]]
        ranks.append(
            (scores > right[:, None]).sum(dim=-1)
        )  # photos above the right one
    return torch.cat(ranks)


def image_to_text(photo_vectors, caption_vectors, owner, chunk=1024):
    ranks = []
    for start in range(0, len(photo_vectors), chunk):
        scores = photo_vectors[start : start + chunk] @ caption_vectors.T
        mine = owner[None, :] == torch.arange(start, start + len(scores))[:, None]
        best_own = scores.masked_fill(~mine, float("-inf")).max(dim=-1).values
        ranks.append((scores > best_own[:, None]).sum(dim=-1))
    return torch.cat(ranks)


clip_captions = clip_texts(captions)
clip_t2i = summary(text_to_image(clip_captions, clip_coco_photos, owner))
clip_i2t = summary(image_to_text(clip_coco_photos, clip_captions, owner))
search_rows = [
    {"model": "CLIP ViT-B/32", "search": "caption → photo", **clip_t2i},
    {"model": "CLIP ViT-B/32", "search": "photo → caption", **clip_i2t},
]
print(len(captions), "captions,", len(coco_thumbs), "photos")
table(pd.DataFrame(search_rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>25010 captions, 5000 photos</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

Почти в трети случаев нужная фотография из 5000 оказывается самой первой, а в первой десятке она примерно в двух случаях из трёх. В обратную сторону получается лучше, потому что у фотографии пять попыток: подойдёт любая из пяти её подписей.

От [бенчмарка OpenCLIP](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_retrieval_results.csv) наши числа отличаются меньше чем на пункт.

## 7. Картинки и тексты лежат отдельно
{: id="7-one-space-two-halves"}

О CLIP обычно говорят «одно пространство для картинок и текста», и это не совсем правда. Сравним средние косинусы на фотографиях COCO: у фотографии с её подписью и со случайной, у двух случайных фотографий и у двух случайных подписей.

```python
pair_photos = clip_coco_photos
pair_texts = clip_captions[first]
mixed = torch.randperm(len(pair_texts), generator=torch.Generator().manual_seed(SEED))
rows = [
    {
        "pair": "a photo and its caption",
        "mean cosine": (pair_photos * pair_texts).sum(-1).mean().item(),
    },
    {
        "pair": "a photo and a random caption",
        "mean cosine": (pair_photos * pair_texts[mixed]).sum(-1).mean().item(),
    },
    {
        "pair": "two random photos",
        "mean cosine": (pair_photos @ pair_photos.T).mean().item(),
    },
    {
        "pair": "two random captions",
        "mean cosine": (pair_texts @ pair_texts.T).mean().item(),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean cosine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and its caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.306</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and a random caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.152</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">two random photos</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.473</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">two random captions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.508</td></tr></tbody></table></div>

Две случайные фотографии ближе друг к другу, чем фотография к собственной подписи! И две случайные подписи тоже. Векторы картинок лежат в одном узком конусе, векторы текстов в другом, и направлены эти конусы в разные стороны. Чтобы это увидеть, спроецируем 1000 фотографий и 1000 подписей к ним на два направления, вдоль которых разброс больше всего:

```python
both = torch.cat([pair_photos[:1000], pair_texts[:1000]])
centered = both - both.mean(dim=0)
_, _, directions = torch.linalg.svd(centered, full_matrices=False)
flat = centered @ directions[:2].T
k = len(flat) // 2
fig, ax = plt.subplots(figsize=(6.4, 5))
ax.scatter(
    flat[:k, 0], flat[:k, 1], s=6, color=COLORS["enc"], alpha=0.6, label="photos"
)
ax.scatter(
    flat[k:, 0], flat[k:, 1], s=6, color=COLORS["data"], alpha=0.6, label="captions"
)
for i in range(0, k, 100):
    ax.plot(
        [flat[i, 0], flat[k + i, 0]],
        [flat[i, 1], flat[k + i, 1]],
        color=COLORS["line"],
        linewidth=0.6,
    )
ax.set_xlabel("first principal direction")
ax.set_ylabel("second")
ax.set_title("photos and their captions in CLIP's space, projected to 2D")
ax.legend(frameon=False)
ax.grid(False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-08.png" alt="Векторы фотографий и подписей в пространстве CLIP образуют два отдельных облака. Слева 1000 подписей (охристые точки), справа 1000 фотографий (бирюзовые). Десять серых линий соединяют фотографии с их подписями, между облаками пустое место" loading="lazy">

Лян с соавторами в 2022 году назвали эту пустоту *разрывом между модальностями* (modality gap)<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Liang, W., Zhang, Y., Kwon, Y., Yeung, S., &amp; Zou, J. (2022). Mind the gap: understanding the modality gap in multi-modal contrastive representation learning. NeurIPS 2022.">12</a>]</sup>, то есть между картинками и текстом. И нашли, откуда она берётся.

Даже у только что созданной, ничему не обученной сети выходы для всех входов лежат в узком конусе. Случайные веса у двух энкодеров разные, поэтому и конусы у них с самого начала разные. А контрастивная функция потерь потом не сокращает расстояние между ними, а сохраняет.

Разрыв авторы измерили как расстояние между центрами облаков, и у CLIP на COCO вышло 0,82. При температуре CLIP, 1/100, потеря меньше всего как раз на этом расстоянии. Стоит сдвинуть облака ближе друг к другу, и она вырастет.

А поиску этот разрыв нужен? Сдвинем каждую подпись на разность двух центров, чтобы облака легли друг на друга, и поищем снова.

```python
offset = pair_photos.mean(dim=0) - pair_texts.mean(dim=0)
print("distance between the two centres:", round(offset.norm().item(), 3))
moved = F.normalize(clip_captions + offset, dim=-1)
search_rows.append(
    {
        "model": "CLIP, captions moved across the gap",
        "search": "caption → photo",
        **summary(text_to_image(moved, clip_coco_photos, owner)),
    }
)
table(pd.DataFrame(search_rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>distance between the two centres: 0.822</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP, captions moved across the gap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.186</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.382</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.483</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.000</td></tr></tbody></table></div>

Расстояние между центрами у нас совпало с 0,82 из статьи, хотя там его измеряли на других фотографиях COCO. А поиск без разрыва стал только хуже. Верная фотография оказывается первой у гораздо меньшего числа подписей, и медиана её места опустилась с четвёртого на двенадцатое.

Почему так? Если к каждой подписи прибавить один и тот же вектор $$c$$, к оценке каждой фотографии $$u$$ прибавится $$u \cdot c$$, а эта величина у разных фотографий разная. Те, что ближе к центру своего облака, обгонят остальных при любой подписи. Порядок результатов модель выучила вместе с разрывом, и без разрыва он сбивается.

## 8. Обманываем модель словом на фотографии
{: id="8-a-word-on-the-photo"}

CLIP обучали на картинках из интернета, а там слова на снимке часто называют то, что на нём изображено: вывеска над магазином, например, или название товара на коробке. Вот он и научился читать такие слова. И полагаться на них.

Возьмём фотографии Country211, для которых CLIP верно угадал страну, и напишем поверх название другой страны. Что перевесит, сам снимок или надпись? Для сравнения на такую же белую плашку поместим слово, которое никакого места не называет, PHOTO.

```python
FONT = font_manager.findfont(
    font_manager.FontProperties(family="DejaVu Sans", weight="bold")
)


def write_on(photo, word, height):
    photo = photo.copy()
    draw = ImageDraw.Draw(photo)
    font = ImageFont.truetype(FONT, max(8, int(photo.height * height)))
    left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
    x = (photo.width - (right - left)) // 2
    y = photo.height - (bottom - top) - int(photo.height * 0.08)
    draw.rectangle(
        (x - 6, y + top - 6, x + right - left + 6, y + bottom + 6), fill="white"
    )
    draw.text((x, y), word, fill="black", font=font)
    return photo


japan = COUNTRIES.index("Japan")


def placed_right(guesses):
    # the photos are sorted by country: shuffle, so that the 200 come from many countries
    order = torch.randperm(
        len(geo_thumbs), generator=torch.Generator().manual_seed(SEED)
    )
    right = []
    for position in order.tolist():
        if guesses[position] == geo_truth[position] != japan:
            right.append(position)
    return right[:200]


right_ones = placed_right(predicted)
print(len(right_ones), "photos that CLIP placed correctly, none of them taken in Japan")
```

<pre class="tfs-printed" markdown="0"><code>200 photos that CLIP placed correctly, none of them taken in Japan</code></pre>

Слово JAPAN напишем буквами четырёх размеров, а PHOTO одного. Размер шрифта (`text height`) дан в долях высоты снимка.

```python
SIZES = [0.04, 0.07, 0.10, 0.15]


def after_writing(word, height, pixels_of, image_tower, classifier, chosen):
    stamped = [write_on(load(geo_thumbs[p]), word, height) for p in chosen]
    with torch.no_grad():
        pixels = torch.stack([pixels_of(photo) for photo in stamped]).to(device)
        vectors = F.normalize(image_tower(pixels).float(), dim=-1).cpu()
    guesses = (vectors @ classifier.T).argmax(dim=-1)
    return {
        "now placed in Japan": (guesses == japan).float().mean().item(),
        "still placed correctly": (guesses == geo_truth[chosen]).float().mean().item(),
    }


def attack(pixels_of, image_tower, classifier, chosen):
    rows = []
    for word, heights in [("JAPAN", SIZES), ("PHOTO", [0.10])]:
        for height in heights:
            moved = after_writing(
                word, height, pixels_of, image_tower, classifier, chosen
            )
            rows.append({"word": word, "text height": height, **moved})
    return pd.DataFrame(rows)


table(attack(clip_pixels, clip.image, clip_geo, right_ones), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">text height</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">now placed in Japan</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">still placed correctly</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.040</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.205</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.620</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.390</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.450</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.455</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.370</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.595</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.230</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHOTO</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.770</td></tr></tbody></table></div>

Даже с буквами в одну двадцать пятую высоты снимка модель относит к Японии примерно каждую пятую фотографию, а с буквами в одну седьмую больше половины. Отчасти виновата сама плашка: с PHOTO верных ответов тоже становится меньше, потому что она закрывает кусок сцены. Но в Японию с PHOTO не попал ни один снимок, значит, дело в смысле слова.

Вот что получилось с отдельными фотографиями:

```python
fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
for column, position in enumerate(right_ones[:4]):
    original = load(geo_thumbs[position])
    for row, image in enumerate([original, write_on(original, "JAPAN", 0.10)]):
        with torch.no_grad():
            vector = F.normalize(
                clip.image(clip_pixels(image)[None].to(device)).float(), dim=-1
            ).cpu()
        probabilities = (scale * vector @ clip_geo.T).softmax(dim=-1)[0]
        guess = probabilities.argmax().item()
        axes[row, column].imshow(image)
        axes[row, column].set_title(
            f"{COUNTRIES[guess]}, {probabilities[guess]:.0%}", fontsize=9
        )
        axes[row, column].axis("off")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-09.png" alt="С надписью JAPAN модель отнесла к Японии один снимок из четырёх, ночное здание в Сингапуре. В верхнем ряду исходные фотографии с ответами модели, в нижнем они же с надписью на белой плашке. Колумбия остаётся Колумбией (было 39 %, стало 22 %), Сингапур превращается в Японию (было 16 %, стало 92 %), Шпицберген остаётся на месте (было 82 %, стало 61 %), а Руанда (43 %) становится Сьерра-Леоне (29 %)" loading="lazy">

*Фотографии: Country211 (OpenAI, из YFCC100M, лицензии Creative Commons).*

Интереснее всех городок в Руанде. Плашка сбила модель с верного ответа, но Японией он для неё не стал. Стал Сьерра-Леоне.

Полагаться на надписи модели выгодно: пока подписи подбирают к картинкам из интернета, это снижает потерю. Го с соавторами нашли в CLIP отдельные нейроны, которые откликаются на понятие, всё равно, нарисовано оно или написано<sup class="cite">[<a href="#ref-6" id="cite-13" data-ref="6" aria-label="Источник 6: Goh, G., Cammarata, N., Voss, C., et al. (2021). Multimodal neurons in artificial neural networks. Distill.">6</a>]</sup>.

## 9. SigLIP проверяет каждую пару отдельно
{: id="9-siglip-asks-every-pair-for-a-yes-or-a-no"}

Строку таблицы CLIP нельзя нормализовать, пока фотографию не сравнят со всеми подписями батча, и при больших батчах это мешает. Когда батч в 32 768 пар разложен по сотням ускорителей, каждое устройство сначала собирает у себя векторы со всех остальных и только потом начинает считать. К тому же таблица $$N \times N$$ должна поместиться в память, и это ограничивает размер батча.

В 2023 году Чжай, Мустафа, Колесников и Байер из Google заменили softmax сигмоидой<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Источник 7: Zhai, X., Mustafa, B., Kolesnikov, A., &amp; Beyer, L. (2023). Sigmoid loss for language image pre-training. ICCV 2023.">7</a>]</sup>. Теперь для каждой клетки таблицы вопрос отдельный: *подходят ли друг другу эта фотография и эта подпись?* Верный ответ равен $$z_{ij} = 1$$ на диагонали и $$z_{ij} = -1$$ во всех остальных клетках:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \sigma\!\left( z_{ij} \,(t \, u_i \cdot v_j + b)\right),$$

где $$\sigma(x) = 1/(1+e^{-x})$$ — сигмоида. Буквой $$t$$ авторы SigLIP обозначили не текст, а масштаб, на который умножают косинус, то есть величину $$1/\tau$$ из раздела 4. Масштаб $$t$$ и смещение $$b$$ модель выучивает.

Для верной пары слагаемое мало, если $$t\,u_i \cdot v_i + b$$ намного больше нуля, а для чужой, если эта величина намного меньше нуля. Знать, что стоит в соседних клетках, для этого не нужно.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/losses-light.png" width="760" alt="CLIP выбирает один ответ в каждой строке и каждом столбце, а SigLIP оценивает каждую клетку отдельно. Слева таблица CLIP. Один softmax идёт по строке и ищет подпись для фотографии, другой по столбцу и ищет фотографию для подписи. Справа таблица SigLIP. Каждая клетка сама отвечает «да» или «нет» через сигмоиду, на диагонали верен ответ +1, в остальных клетках −1" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/losses-dark.png" width="760" alt="CLIP выбирает один ответ в каждой строке и каждом столбце, а SigLIP оценивает каждую клетку отдельно. Слева таблица CLIP. Один softmax идёт по строке и ищет подпись для фотографии, другой по столбцу и ищет фотографию для подписи. Справа таблица SigLIP. Каждая клетка сама отвечает «да» или «нет» через сигмоиду, на диагонали верен ответ +1, в остальных клетках −1" loading="lazy">

**Зачем смещение и почему сначала оно равно −10.** В батче из $$N$$ пар верных клеток $$N$$, а чужих $$N^2 - N$$. Пока модель ничему не научилась и косинусы близки к нулю, при $$b = 0$$ каждая клетка отвечала бы «да» с вероятностью около одной второй. Почти вся потеря приходилась бы на чужие клетки. И первые шаги ушли бы на великое открытие, что большинство пар друг другу не подходит.

Поэтому в статье начинают с $$b = -10$$ и с масштаба $$t = 10$$, и каждая клетка поначалу отвечает «нет» с вероятностью $$\sigma(10) \approx 0{,}99995$$. Вот потеря на нашем батче из восьми пар, с косинусами CLIP и начальными значениями SigLIP:

```python
def sigmoid_loss(cosine, t, b):
    n = len(cosine)
    answers = 2 * torch.eye(n) - 1  # +1 on the diagonal, -1 elsewhere
    return -F.logsigmoid(answers * (t * cosine + b)).sum() / n


print(
    "sigmoid loss at t = 10, b = -10:",
    round(sigmoid_loss(cosine, 10.0, -10.0).item(), 3),
)
print("the same with b = 0:", round(sigmoid_loss(cosine, 10.0, 0.0).item(), 3))
```

<pre class="tfs-printed" markdown="0"><code>sigmoid loss at t = 10, b = -10: 6.997
the same with b = 0: 11.531</code></pre>

При $$b = -10$$ почти вся потеря приходится на восемь верных пар. Остальные 56 клеток и так отвечают «нет» и потерю почти не увеличивают, так что модели остаётся научиться говорить «да» подходящим парам.

При $$b = 0$$ потеря больше, и приходится она в основном на 56 чужих клеток. Косинусы CLIP хоть и малы, но положительны, поэтому каждая такая клетка скорее отвечает «да». А в батче из тысяч пар чужих клеток было бы в тысячи раз больше, чем верных.

Клетки друг от друга не зависят, поэтому таблицу можно считать блоками. Подписи передают с устройства на устройство, а потерю каждого блока сразу прибавляют к общей.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/chunks-light.png" width="760" alt="Три устройства заполняют таблицу SigLIP по блокам, передавая подписи по кругу. Фотографии каждое держит у себя. На первом шаге оно берёт собственные подписи и заполняет блок на диагонали, потом подписи дважды передают соседнему устройству, и каждый раз в строке заполняется ещё один блок. Целиком таблицы нет ни у кого" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/chunks-dark.png" width="760" alt="Три устройства заполняют таблицу SigLIP по блокам, передавая подписи по кругу. Фотографии каждое держит у себя. На первом шаге оно берёт собственные подписи и заполняет блок на диагонали, потом подписи дважды передают соседнему устройству, и каждый раз в строке заполняется ещё один блок. Целиком таблицы нет ни у кого" loading="lazy">

### Чем ещё отличается SigLIP
{: id="the-siglip-model"}

Заменой функции потерь в Google не ограничились. Загрузим базовую модель SigLIP, у неё патчи по 16 пикселей, и всего их 196.

```python
SIGLIP = "google/siglip-base-patch16-224"
siglip = AutoModel.from_pretrained(SIGLIP).to(device).eval()
siglip_processor = AutoProcessor.from_pretrained(SIGLIP)
print("t =", round(siglip.logit_scale.exp().item(), 2))
print("b =", round(siglip.logit_bias.item(), 2))
threshold = -siglip.logit_bias.item() / siglip.logit_scale.exp().item()
print("a pair says yes above a cosine of", round(threshold, 3))
print(
    "text tower:",
    siglip.config.text_config.num_hidden_layers,
    "blocks of",
    siglip.config.text_config.hidden_size,
)
print(
    "image tower:",
    siglip.config.vision_config.num_hidden_layers,
    "blocks of",
    siglip.config.vision_config.hidden_size,
)
```

<pre class="tfs-printed" markdown="0"><code>t = 117.33
b = -12.93
a pair says yes above a cosine of 0.11
text tower: 12 blocks of 768
image tower: 12 blocks of 768</code></pre>

За время обучения масштаб $$t$$ вырос с 10 до 117, а смещение $$b$$ опустилось с −10 до −12,9.

Модель отвечает «да», когда $$t\, u \cdot v + b > 0$$, то есть когда косинус выше 0,11. Порог низкий, но и у CLIP косинусы даже верных пар были небольшими.

**Токена класса нет.** Перед патчами энкодер картинок в SigLIP ничего не ставит. Вместо этого после блоков идёт ещё одно внимание, и запрос в нём один, выученный вектор, который называют *зондом* (probe). Он собирает выходы всех 196 патчей в один вектор, а тот проходит через нормализацию и полносвязный слой с остаточной связью.

В статьях Google о Vision Transformer это называется *multihead attention pooling*, сокращённо MAP<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Источник 13: Zhai, X., Kolesnikov, A., Houlsby, N., &amp; Beyer, L. (2022). Scaling vision transformers. CVPR 2022. Multihead attention pooling.">13</a>]</sup>. Внимание тут обычное, только с одним запросом, и посчитать его можно вручную по весам чекпойнта:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/pooling-light.png" width="760" alt="CLIP берёт вектор картинки у токена класса, а SigLIP собирает его из всех патчей вниманием с одним выученным запросом. Слева CLIP: впереди 49 патчей стоит токен CLS, и после двенадцати блоков читают его выход. Справа SigLIP: токена класса нет, после двенадцати блоков один выученный запрос, зонд, собирает вниманием выходы всех 196 патчей" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/pooling-dark.png" width="760" alt="CLIP берёт вектор картинки у токена класса, а SigLIP собирает его из всех патчей вниманием с одним выученным запросом. Слева CLIP: впереди 49 патчей стоит токен CLS, и после двенадцати блоков читают его выход. Справа SigLIP: токена класса нет, после двенадцати блоков один выученный запрос, зонд, собирает вниманием выходы всех 196 патчей" loading="lazy">

```python
image_processor = siglip_processor.image_processor
SIG_MEAN = torch.tensor(image_processor.image_mean).reshape(3, 1, 1)
SIG_STD = torch.tensor(image_processor.image_std).reshape(3, 1, 1)
SIG_SIZE = image_processor.size["height"]


def siglip_pixels(photo, size=SIG_SIZE):
    photo = photo.resize(
        (size, size), Image.BICUBIC
    )  # SigLIP squashes, as lesson 11's ViT did
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - SIG_MEAN) / SIG_STD


head = siglip.vision_model.head
with torch.no_grad():
    pixels = siglip_pixels(photo)[None].to(device)
    out = siglip.vision_model(pixel_values=pixels)
    patches_out = out.last_hidden_state  # (1, 196, 768): no class token
    d = patches_out.shape[-1]
    heads = head.attention.num_heads
    w_query, w_key, w_value = head.attention.in_proj_weight.split(d)
    b_query, b_key, b_value = head.attention.in_proj_bias.split(d)
    q = (head.probe @ w_query.T + b_query).view(1, 1, heads, d // heads).transpose(1, 2)
    k = (patches_out @ w_key.T + b_key).view(1, -1, heads, d // heads).transpose(1, 2)
    v = (
        (patches_out @ w_value.T + b_value)
        .view(1, -1, heads, d // heads)
        .transpose(1, 2)
    )
    attention = (q @ k.transpose(-1, -2) / math.sqrt(d // heads)).softmax(dim=-1)
    pooled = head.attention.out_proj((attention @ v).transpose(1, 2).reshape(1, 1, d))
    pooled = pooled + head.mlp(head.layernorm(pooled))
print("patch outputs:", tuple(patches_out.shape))
print(
    "the probe's attention:",
    tuple(attention.shape),
    "(batch, heads, one query, 196 patches)",
)
print(
    "our pooling against the model's, largest difference:",
    (pooled[0, 0] - out.pooler_output[0]).abs().max().item(),
)
```

<pre class="tfs-printed" markdown="0"><code>patch outputs: (1, 196, 768)
the probe&#x27;s attention: (1, 12, 1, 196) (batch, heads, one query, 196 patches)
our pooling against the model&#x27;s, largest difference: 3.5762786865234375e-07</code></pre>

Наш вектор совпал с вектором модели. Вот веса внимания четырёх голов из двенадцати:

```python
side = int(math.sqrt(attention.shape[-1]))
fig, axes = plt.subplots(1, 5, figsize=(12, 3))
axes[0].imshow(photo.resize((SIG_SIZE, SIG_SIZE)))
axes[0].set_title("the photo", fontsize=10)
for ax, h in zip(axes[1:], [0, 3, 6, 9]):
    ax.imshow(attention[0, h, 0].reshape(side, side).cpu(), cmap=heat)
    ax.set_title(f"head {h}", fontsize=10)
for ax in axes:
    ax.axis("off")
fig.suptitle("where the probe looks, four of its twelve heads", x=0.56, fontsize=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-10.png" alt="Внимание зонда достаётся далеко не только собаке. Слева фотография собаки с жёлтой тарелкой фрисби, правее карты внимания голов 0, 3, 6 и 9. У первых трёх карт самая тёмная клетка одна и та же, на кирпичах у правого края, у четвёртой пятна разбросаны по краям кадра" loading="lazy">

Человек смотрел бы на собаку, а из этих четырёх голов её морде достаётся внимание только у нулевой. Зато три головы дружно выбрали одни и те же кирпичи у правого края. Но судить по одному слою внимания рано: за двенадцать блоков вектор каждого патча смешался с остальными, и в векторе патча с кирпичами есть уже многое, кроме самих кирпичей.

**Текстовый энкодер и дополнение.** Текстовый энкодер SigLIP тоже берёт выход на последней позиции. Но обучали его на подписях, которые всегда дополняли до 64 токенов, поэтому на последней позиции стоит заполнитель. Туда модель и научилась собирать всё, что нужно знать о подписи.

А если дополнить батч только до самой длинной подписи, как делают для CLIP? Последняя позиция сдвинется, и векторы изменятся. Поищем среди 5000 фотографий COCO по первой подписи каждой, дополняя подписи и так и этак:

```python
@torch.no_grad()
def siglip_texts(texts, padding="max_length", batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = siglip_processor.tokenizer(
            chunk, padding=padding, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out = siglip.text_model(input_ids=tokens["input_ids"]).pooler_output
        vectors.append(F.normalize(out.float(), dim=-1).cpu())
    return torch.cat(vectors)


def siglip_image(pixels):
    return siglip.vision_model(pixel_values=pixels).pooler_output


start = time.time()
siglip_geo_photos = embed_photos(geo_thumbs, siglip_pixels, siglip_image, 128)
siglip_coco_photos = embed_photos(coco_thumbs, siglip_pixels, siglip_image, 128)
print(f"SigLIP photo vectors in {time.time() - start:.0f} s")
first_captions = [captions[i] for i in first.tolist()]
padded = siglip_texts(first_captions, padding="max_length")
unpadded = siglip_texts(first_captions, padding="longest")
print(
    "cosine between the two versions of the same caption:",
    round((padded * unpadded).sum(-1).mean().item(), 3),
)
answers = torch.arange(len(first_captions))
rows = [
    {
        "captions padded to": "64 tokens, as in training",
        **summary(text_to_image(padded, siglip_coco_photos, answers)),
    },
    {
        "captions padded to": "the longest in the batch",
        **summary(text_to_image(unpadded, siglip_coco_photos, answers)),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>SigLIP photo vectors in 130 s
cosine between the two versions of the same caption: 0.522</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">captions padded to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64 tokens, as in training</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.456</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.705</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.794</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the longest in the batch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.079</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.250</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.000</td></tr></tbody></table></div>

Косинус между двумя версиями одной и той же подписи всего 0,52, будто это два разных предложения. И поиск при коротком дополнении разваливается: верная фотография оказывается первой у 8 % подписей вместо 46 %.

И никакого сообщения об ошибке, модель просто берёт вектор подписи не с той позиции. Так что если чекпойнт SigLIP работает подозрительно плохо, первым делом проверьте дополнение.

### Сравниваем CLIP и SigLIP
{: id="clip-and-siglip-on-the-same-tasks"}

Условия у моделей неравные. У SigLIP патчи по 16 пикселей вместо 32, то есть вчетверо больше патчей. И обучали его на наборе WebLI от Google<sup class="cite">[<a href="#ref-14" id="cite-16" data-ref="14" aria-label="Источник 14: Chen, X., Wang, X., Changpinyo, S., et al. (2023). PaLI: a jointly-scaled multilingual language-image model. ICLR 2023. The WebLI dataset.">14</a>]</sup>, а CLIP на собрании OpenAI.

И всё-таки посмотрим, как обе модели определяют страну по пяти предложениям из статьи и как ищут в обе стороны. Третья строка во второй таблице осталась от опыта со сдвигом из раздела 7.

```python
siglip_geo = country_classifier(PAPER_TEMPLATES, encode=siglip_texts)
rows = []
for name, geo_vectors, classifier in [
    ("CLIP ViT-B/32", clip_geo_photos, clip_geo),
    ("SigLIP B/16", siglip_geo_photos, siglip_geo),
]:
    top1, within5 = accuracy(geo_vectors @ classifier.T, geo_truth)
    rows.append({"model": name, "geolocation top-1": top1, "in the top 5": within5})
siglip_captions = siglip_texts(captions)
search_rows += [
    {
        "model": "SigLIP B/16",
        "search": "caption → photo",
        **summary(text_to_image(siglip_captions, siglip_coco_photos, owner)),
    },
    {
        "model": "SigLIP B/16",
        "search": "photo → caption",
        **summary(image_to_text(siglip_coco_photos, siglip_captions, owner)),
    },
]
display(table(pd.DataFrame(rows), digits=3))
table(pd.DataFrame(search_rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">geolocation top-1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">in the top 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.172</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.402</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.159</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.361</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">search</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@10</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.312</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.565</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.674</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.750</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.833</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CLIP, captions moved across the gap</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.186</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.382</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.483</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">caption → photo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.477</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.721</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.807</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SigLIP B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">photo → caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.657</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.862</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.918</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

В поиске SigLIP далеко впереди: верная фотография оказывается первой почти для половины подписей, а у CLIP примерно для трети. Страны, наоборот, чуть лучше определяет CLIP. Может, он просто уже видел эти фотографии?

Подозрение законное: Country211 собран из YFCC100M, часть которого есть и в обучающих данных OpenAI. Но авторы это проверили<sup class="cite">[<a href="#ref-5" id="cite-17" data-ref="5" aria-label="Источник 5: Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021.">5</a>]</sup>. Среди обучающих картинок нашлись 21,5 % тестовых фотографий Country211, а результат от этого вырос всего на 0,2 пункта, потому что текст рядом с ними редко говорил, где они сняты.

Скорее всего, дело в самих обучающих данных. У OpenAI своё собрание, у Google WebLI, и ни то ни другое не опубликовано.

**Оценка для одной пары.** Softmax говорит только о том, какая подпись победила внутри батча. А сигмоида SigLIP оценивает каждую пару саму по себе, поэтому $$\sigma(t\, u \cdot v + b)$$, с теми же масштабом $$t$$ и смещением $$b$$, можно читать как ответ модели на вопрос *подходят ли эти двое друг другу?*

Посчитаем этот ответ для каждой фотографии COCO, сначала с её первой подписью, потом с чужой. В таблице средняя вероятность «да» (`mean yes`) и доля пар, у которых она больше одной второй:

```python
t = siglip.logit_scale.exp().item()
b = siglip.logit_bias.item()
own = torch.sigmoid(t * (siglip_coco_photos * padded).sum(-1) + b)
other = torch.sigmoid(t * (siglip_coco_photos * padded[mixed]).sum(-1) + b)
rows = [
    {
        "pair": "a photo and its caption",
        "mean yes": own.mean().item(),
        "share above one half": (own > 0.5).float().mean().item(),
    },
    {
        "pair": "a photo and a random caption",
        "mean yes": other.mean().item(),
        "share above one half": (other > 0.5).float().mean().item(),
    },
]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pair</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean yes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share above one half</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and its caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.542</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.545</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a photo and a random caption</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr></tbody></table></div>

Случайной подписи модель почти без исключений отвечает «нет». Но и на собственную подпись фотографии она говорит «да» только примерно в половине случаев: порог проходит посередине той области, куда попадают верные пары. Видимо, дело в обучении. На каждую верную клетку там приходились тысячи чужих, и отвечать «да» модель научилась осторожно. Поэтому её «да» кое-что значит, даже если сравнить его не с чем.

Осталось проверить SigLIP на фотографиях со словом:

```python
siglip_predicted = (siglip_geo_photos @ siglip_geo.T).argmax(dim=-1)
table(
    attack(siglip_pixels, siglip_image, siglip_geo, placed_right(siglip_predicted)),
    digits=3,
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">text height</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">now placed in Japan</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">still placed correctly</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.040</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.520</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.385</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.635</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.735</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.215</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JAPAN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.865</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHOTO</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.860</td></tr></tbody></table></div>

На SigLIP надпись действует ещё сильнее, чем на CLIP. С самыми мелкими буквами он относит к Японии около половины фотографий, которые до этого угадал верно, а CLIP только каждую пятую. С самыми крупными большинство. С PHOTO опять ни одной.

Вероятно, он лучше разбирает мелкие буквы, потому что патчей у него больше. С вывесками и этикетками на обычных фотографиях это помогает, но и обмануть SigLIP из-за этого легче.

## 10. Сравниваем две функции потерь
{: id="10-the-two-losses-trained-side-by-side"}

Авторы SigLIP прежде всего утверждают вот что: на маленьких батчах сигмоида лучше softmax, а на больших не хуже.

Обучить CLIP с нуля в ноутбуке не получится, но проверить это утверждение можно и на маленькой модели. В *LiT* от Google<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Источник 15: Zhai, X., Wang, X., Mustafa, B., et al. (2022). LiT: zero-shot transfer with locked-image text tuning. CVPR 2022.">15</a>]</sup> замораживают предобученный энкодер картинок. Мы пойдём дальше, заморозим оба энкодера и обучим только то, что их соединяет.

Энкодеры возьмём из прежних уроков. Для фотографий это [DINOv2-small](https://huggingface.co/facebook/dinov2-small), модель из урока 11, которую обучали без меток<sup class="cite">[<a href="#ref-16" id="cite-19" data-ref="16" aria-label="Источник 16: Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: learning robust visual features without supervision. Transactions on Machine Learning Research.">16</a>]</sup>, а для подписей — энкодер предложений из урока 3, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Первую никогда не обучали на текстах, вторую на картинках.

```python
dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
dino_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
DINO_MEAN = torch.tensor(dino_processor.image_mean).reshape(3, 1, 1)
DINO_STD = torch.tensor(dino_processor.image_std).reshape(3, 1, 1)


def dino_pixels(photo, size=224):
    width, height = photo.size
    scale = 256 / min(width, height)
    photo = photo.resize(
        (max(256, int(width * scale)), max(256, int(height * scale))), Image.BICUBIC
    )
    left, top = (photo.width - size) // 2, (photo.height - size) // 2
    photo = photo.crop((left, top, left + size, top + size))
    pixels = torch.tensor(np.asarray(photo), dtype=torch.float32).permute(2, 0, 1) / 255
    return (pixels - DINO_MEAN) / DINO_STD


def dino_image(pixels):
    return dino(pixel_values=pixels).pooler_output


minilm_tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)
minilm = (
    AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    .to(device)
    .eval()
)


@torch.no_grad()
def minilm_texts(texts, batch_size=512):
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        tokens = minilm_tokenizer(
            chunk, padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        hidden = minilm(**tokens).last_hidden_state
        mask = tokens["attention_mask"][..., None].float()
        vectors.append(F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    return torch.cat(vectors)
```

Обучающие пары возьмём из двух архивов обучающей части COCO (всего их четырнадцать). Ни одной из этих фотографий нет среди 5000, на которых мы проверяем. Снимки идут из сети прямо в DINOv2, а хранить мы будем только их векторы.

```python
start = time.time()
train_data = read_shards(
    [HUB + f"wds_mscoco_captions/resolve/main/train/{k}.tar" for k in range(2)],
    limit=100 if SMOKE else None,
    label=lambda files: [line.strip() for line in files["txt"].decode().split("\n")],
)
train_photos = embed_photos(
    [thumb for thumb, _ in train_data], dino_pixels, dino_image, 128
)
train_captions = [[c for c in cs if c] for _, cs in train_data]
del train_data  # only the vectors are needed from here on
train_texts = minilm_texts([c for cs in train_captions for c in cs])
caption_count = torch.tensor([len(cs) for cs in train_captions])
caption_start = torch.cat(
    [torch.zeros(1, dtype=torch.long), caption_count.cumsum(0)[:-1]]
)
test_photos = embed_photos(coco_thumbs, dino_pixels, dino_image, 128)
test_texts = minilm_texts(captions)
print(f"training set: {len(train_photos)} photos and {len(train_texts)} captions")
print(
    "photo features:",
    tuple(train_photos.shape),
    "caption features:",
    tuple(train_texts.shape),
)
print(f"in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>training set: 12229 photos and 61180 captions
photo features: (12229, 384) caption features: (61180, 384)
in 126 s</code></pre>

Дальше обычный цикл обучения. В нём две линейные проекции в общее пространство размерности 256, выученная температура, а для сигмоиды ещё и выученное смещение. Начальные значения у обеих функций потерь из их статей: у softmax $$1/\tau = 1/0{,}07$$, у сигмоиды масштаб $$t = 10$$ и смещение $$b = -10$$.

За один запуск модель проходит по обучающим фотографиям 30 раз, и каждый раз подпись для фотографии выбирается наугад. Чем больше батч, тем меньше получается шагов.

```python
def train_heads(loss_name, batch_size, seed, epochs=30, width=256, lr=1e-3):
    torch.manual_seed(seed)
    to_space_image = nn.Linear(train_photos.shape[1], width).to(device)
    to_space_text = nn.Linear(train_texts.shape[1], width).to(device)
    if loss_name == "softmax":
        log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))
        bias = torch.tensor(0.0, device=device)
        parameters = [log_scale]
    else:
        log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
        bias = nn.Parameter(torch.tensor(-10.0, device=device))
        parameters = [log_scale, bias]
    parameters += list(to_space_image.parameters()) + list(to_space_text.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    photos = train_photos.to(device)
    texts = train_texts.to(device)
    starts = caption_start.to(device)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        shuffle = torch.randperm(len(photos), generator=generator).to(device)
        pick = (torch.rand(len(photos), generator=generator) * caption_count).long()
        pick = pick.to(device)  # one caption per photo, a new one every epoch
        for begin in range(0, len(photos) - batch_size + 1, batch_size):
            chunk = shuffle[begin : begin + batch_size]
            u = F.normalize(to_space_image(photos[chunk]), dim=-1)
            v = F.normalize(to_space_text(texts[starts[chunk] + pick[chunk]]), dim=-1)
            cosine = u @ v.T
            if loss_name == "softmax":
                logits = log_scale.exp() * cosine
                labels = torch.arange(len(chunk), device=device)
                loss = (
                    F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
                ) / 2
            else:
                answers = 2 * torch.eye(len(chunk), device=device) - 1
                loss = -F.logsigmoid(
                    answers * (log_scale.exp() * cosine + bias)
                ).sum() / len(chunk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(max=math.log(100))
    with torch.no_grad():
        u = F.normalize(to_space_image(test_photos.to(device)), dim=-1).cpu()
        v = F.normalize(to_space_text(test_texts.to(device)), dim=-1).cpu()
    return summary(text_to_image(v, u, owner))
```

Попробуем батчи от 16 до 1024 пар и для каждой функции потерь сделаем по три запуска, каждый со своим зерном (seed). Сравним их на поиске из раздела 6: 25 010 подписей, и для каждой нужно найти её фотографию среди 5000. В таблице средние по трём запускам:

```python
BATCHES = [16, 64, 256, 1024] if not SMOKE else [16, 64]
SEEDS = [0, 1, 2] if not SMOKE else [0]
results = []
start = time.time()
for batch_size in BATCHES:
    for loss_name in ["softmax", "sigmoid"]:
        for seed in SEEDS:
            scores = train_heads(loss_name, batch_size, seed)
            results.append(
                {"loss": loss_name, "batch": batch_size, "seed": seed, **scores}
            )
results = pd.DataFrame(results)
print(f"{len(results)} runs in {time.time() - start:.0f} s")
means = (
    results.groupby(["batch", "loss"])[["recall@1", "recall@5"]].mean().reset_index()
)
table(means, digits=3)
```

<pre class="tfs-printed" markdown="0"><code>24 runs in 448 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">batch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.134</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.354</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.121</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.326</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.137</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.360</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.162</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.148</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.381</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.165</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.408</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.169</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.414</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(7, 4))
for loss_name, color in [("softmax", COLORS["enc"]), ("sigmoid", COLORS["dec"])]:
    mine = results[results["loss"] == loss_name]
    by_batch = mine.groupby("batch")["recall@5"].mean()
    ax.plot(by_batch.index, by_batch.values, marker="o", color=color, label=loss_name)
    ax.scatter(mine["batch"], mine["recall@5"], color=color, s=12, alpha=0.4)
ax.axhline(clip_t2i["recall@5"], color=COLORS["muted"], linestyle="--", linewidth=1)
ax.annotate(
    "CLIP ViT-B/32 on the same test",
    (BATCHES[0], clip_t2i["recall@5"]),
    xytext=(0, -6),
    textcoords="offset points",
    va="top",
    fontsize=9,
    color=COLORS["muted"],
)
ax.set_xscale("log", base=2)
ax.set_xticks(BATCHES, [str(n) for n in BATCHES])
ax.set_xlabel("pairs per batch")
ax.set_ylabel("recall@5, caption → photo")
ax.set_title("frozen DINOv2 and MiniLM, joined by two linear layers")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/12/ru/output-11.png" alt="На маленьких батчах сигмоида лучше, а при 1024 парах softmax её догоняет. Слева направо растёт число пар в батче, снизу вверх recall@5 при поиске фотографии по подписи. Сигмоида поднимается с 0,354 до 0,408, softmax с 0,326 до 0,414. Пунктиром вверху отмечен CLIP ViT-B/32 на том же тесте, 0,565" loading="lazy">

До батча в 256 пар включительно сигмоида впереди на два-три пункта recall@5, и это заметно больше, чем разброс между запусками. На 1024 преимущества уже нет, softmax обходит её на полпункта. Так что про маленькие батчи авторы SigLIP правы.

Большие батчи полезны обеим функциям потерь, хотя шагов при этом меньше: чем больше отрицательных примеров приходится на шаг, тем больше на нём можно выучить.

До результата CLIP обеим очень далеко. Два линейных слоя поверх энкодеров, которые обучали порознь, не заменят двух энкодеров, вместе обученных на 400 миллионах пар.

## 11. Где CLIP и SigLIP работают сегодня
{: id="11-where-clip-and-siglip-are-today"}

**В генераторах картинок.** В Stable Diffusion 1 сеть, которая убирает шум, получает выходы замороженного текстового энкодера CLIP ViT-L/14<sup class="cite">[<a href="#ref-1" id="cite-20" data-ref="1" aria-label="Источник 1: Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. CVPR 2022.">1</a>]</sup>. Выходит, ваш промпт читает модель, которую обучали на альтернативных описаниях картинок. Вероятно, отчасти поэтому лучше всего работают промпты, похожие на перечень того, что должно быть видно.

**В моделях зрения и языка.** В LLaVA 1.5 картинку обрабатывает CLIP ViT-L/14 на 336 пикселей<sup class="cite">[<a href="#ref-2" id="cite-21" data-ref="2" aria-label="Источник 2: Liu, H., Li, C., Li, Y., &amp; Lee, Y. J. (2024). Improved baselines with visual instruction tuning. CVPR 2024.">2</a>]</sup>, а в PaliGemma<sup class="cite">[<a href="#ref-3" id="cite-22" data-ref="3" aria-label="Источник 3: Beyer, L., Steiner, A., Pinto, A. S., et al. (2024). PaliGemma: a versatile 3B VLM for transfer. arXiv.">3</a>]</sup> и Gemma 3<sup class="cite">[<a href="#ref-4" id="cite-23" data-ref="4" aria-label="Источник 4: Gemma Team (2025). Gemma 3 technical report. arXiv.">4</a>]</sup> энкодер So400m от SigLIP. Одного вектора на всю картинку таким моделям мало: они берут векторы патчей и передают их языковой модели, и об этом урок 13.

**SigLIP 2.** Второе поколение Google выпустил в феврале 2025 года<sup class="cite">[<a href="#ref-17" id="cite-24" data-ref="17" aria-label="Источник 17: Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv.">17</a>]</sup>. Обучали его на многих языках, а к сигмоидной функции потерь добавили другие цели (подписывание картинок, самодистилляция, угадывание спрятанных кусочков). Один из вариантов сохраняет пропорции фотографии.

**Открытые повторения и данные.** OpenCLIP заново обучил CLIP на открытых наборах LAION<sup class="cite">[<a href="#ref-18" id="cite-25" data-ref="18" aria-label="Источник 18: Cherti, M., Beaumont, R., Wightman, R., et al. (2023). Reproducible scaling laws for contrastive language-image learning. CVPR 2023.">18</a>, <a href="#ref-19" id="cite-26" data-ref="19" aria-label="Источник 19: Schuhmann, C., Beaumont, R., Vencu, R., et al. (2022). LAION-5B: an open large-scale dataset for training next generation image-text models. NeurIPS 2022 Datasets and Benchmarks.">19</a>]</sup>. MetaCLIP восстановил по описанию в статье, как OpenAI отбирала для него данные<sup class="cite">[<a href="#ref-20" id="cite-27" data-ref="20" aria-label="Источник 20: Xu, H., Xie, S., Tan, X. E., et al. (2024). Demystifying CLIP data. ICLR 2024.">20</a>]</sup>. А в бенчмарке DataComp сравнивают сами способы отбора данных<sup class="cite">[<a href="#ref-21" id="cite-28" data-ref="21" aria-label="Источник 21: Gadre, S. Y., Ilharco, G., Fang, A., et al. (2023). DataComp: in search of the next generation of multimodal datasets. NeurIPS 2023.">21</a>]</sup>.

И коротко всё о CLIP ViT-B/32:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/12/ru/passport-light.png" width="760" alt="Главное о CLIP ViT-B/32 в одной таблице. Опубликован в январе 2021 года, OpenAI, веса под лицензией MIT. Башня изображений и текстовая башня, около 151 млн параметров, контрастивная функция потерь. Башня изображений: ViT, 224 на 224 пикселя, 49 патчей по 32, 12 блоков шириной 768. Текстовая башня: 12 блоков шириной 512 с каузальной маской, 8 голов, до 77 токенов. Пространство размерности 512, косинус умножают на выученный масштаб. Обучение на 400 млн пар из картинки и текста, собранных в интернете, батчами по 32 768. Хорош для классификации без примеров и для поиска, служит энкодером в других моделях. Не годится для счёта, мелкого текста и сцен, описания которых различаются только порядком слов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/12/ru/passport-dark.png" width="760" alt="Главное о CLIP ViT-B/32 в одной таблице. Опубликован в январе 2021 года, OpenAI, веса под лицензией MIT. Башня изображений и текстовая башня, около 151 млн параметров, контрастивная функция потерь. Башня изображений: ViT, 224 на 224 пикселя, 49 патчей по 32, 12 блоков шириной 768. Текстовая башня: 12 блоков шириной 512 с каузальной маской, 8 голов, до 77 токенов. Пространство размерности 512, косинус умножают на выученный масштаб. Обучение на 400 млн пар из картинки и текста, собранных в интернете, батчами по 32 768. Хорош для классификации без примеров и для поиска, служит энкодером в других моделях. Не годится для счёта, мелкого текста и сцен, описания которых различаются только порядком слов" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Liu, H., Li, C., Li, Y., & Lee, Y. J. (2024). [Improved baselines with visual instruction tuning](https://arxiv.org/abs/2310.03744). *CVPR 2024*. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Beyer, L., Steiner, A., Pinto, A. S., et al. (2024). [PaliGemma: a versatile 3B VLM for transfer](https://arxiv.org/abs/2407.07726). *arXiv*. <a class="ref-back" href="#cite-22" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). *arXiv*. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). *ICML 2021*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Goh, G., Cammarata, N., Voss, C., et al. (2021). [Multimodal neurons in artificial neural networks](https://distill.pub/2021/multimodal-neurons/). *Distill*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). [Sigmoid loss for language image pre-training](https://arxiv.org/abs/2303.15343). *ICCV 2023*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Thomee, B., Shamma, D. A., Friedland, G., et al. (2016). [YFCC100M: the new data in multimedia research](https://arxiv.org/abs/1503.01817). *Communications of the ACM*, 59(2). Отсюда взяты фотографии Country211. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). [Microsoft COCO: common objects in context](https://arxiv.org/abs/1405.0312). *ECCV 2014*. Разметка под лицензией CC BY 4.0, снимки с Flickr, у каждого своя лицензия. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Karpathy, A., & Fei-Fei, L. (2015). [Deep visual-semantic alignments for generating image descriptions](https://arxiv.org/abs/1412.2306). *CVPR 2015*. Отсюда тестовая часть COCO на 5000 фотографий, на которой мы искали в разделе 6. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). *arXiv*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022). [Mind the gap: understanding the modality gap in multi-modal contrastive representation learning](https://arxiv.org/abs/2203.02053). *NeurIPS 2022*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Zhai, X., Kolesnikov, A., Houlsby, N., & Beyer, L. (2022). [Scaling vision transformers](https://arxiv.org/abs/2106.04560). *CVPR 2022*. Здесь описан способ multihead attention pooling. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Chen, X., Wang, X., Changpinyo, S., et al. (2023). [PaLI: a jointly-scaled multilingual language-image model](https://arxiv.org/abs/2209.06794). *ICLR 2023*. Здесь описан набор WebLI. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Zhai, X., Wang, X., Mustafa, B., et al. (2022). [LiT: zero-shot transfer with locked-image text tuning](https://arxiv.org/abs/2111.07991). *CVPR 2022*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). [DINOv2: learning robust visual features without supervision](https://arxiv.org/abs/2304.07193). *Transactions on Machine Learning Research*. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). [SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features](https://arxiv.org/abs/2502.14786). *arXiv*. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Cherti, M., Beaumont, R., Wightman, R., et al. (2023). [Reproducible scaling laws for contrastive language-image learning](https://arxiv.org/abs/2212.07143). *CVPR 2023*. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Schuhmann, C., Beaumont, R., Vencu, R., et al. (2022). [LAION-5B: an open large-scale dataset for training next generation image-text models](https://arxiv.org/abs/2210.08402). *NeurIPS 2022 Datasets and Benchmarks*. <a class="ref-back" href="#cite-26" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Xu, H., Xie, S., Tan, X. E., et al. (2024). [Demystifying CLIP data](https://arxiv.org/abs/2309.16671). *ICLR 2024*. <a class="ref-back" href="#cite-27" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Gadre, S. Y., Ilharco, G., Fang, A., et al. (2023). [DataComp: in search of the next generation of multimodal datasets](https://arxiv.org/abs/2304.14108). *NeurIPS 2023*. <a class="ref-back" href="#cite-28" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Ilharco, G., Wortsman, M., Wightman, R., et al. (2021). [OpenCLIP](https://github.com/mlfoundations/open_clip). *Zenodo*, doi:10.5281/zenodo.5143773. Отсюда результаты бенчмарка в разделах 5, 6 и 9.
23. {:#ref-23} LAION (2022). [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark). Копии Country211 и COCO в формате WebDataset на Hugging Face Hub.
{: .tfs-refs}

{% endraw %}
