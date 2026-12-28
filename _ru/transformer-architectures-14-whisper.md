---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-14-whisper/
title: "Whisper записывает речь, а в тишине сочиняет титры"
date: 2026-11-16 09:14:00
description: "Whisper с нуля на PyTorch, от мел-спектрограммы до текста. Доля ошибок по-русски и по-английски, перевод, метки времени и титры, которых никто не говорил"
tags: [transformer-architectures, whisper, speech-recognition, asr, audio, spectrogram, encoder-decoder, openai]
categories: machine-learning
thumbnail: /assets/posts/arch/14/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/14/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 14 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-14-whisper">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a14_whisper.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Дайте Whisper послушать тридцать секунд цифровой тишины, скажите, что говорят по-русски, и попросите расставить метки времени. Самая маленькая из его моделей прилежно запишет: «Редактор субтитров А.Синецкая Корректор А.Сухиашвили». Целых два сотрудника, и оба с инициалами.

За эти полминуты никто не произнёс ни слова. А ведь тот же Whisper почти без ошибок записывает аудиокнигу, узнаёт 99 языков, переводит с них на английский и находит каждому слову место во времени с точностью до одной пятидесятой секунды. Всё это умеет одна сеть, и никто ей не рассказывал, как устроена речь.

OpenAI выпустила Whisper в сентябре 2022 года и поставила на простоту там, где другие хитрили. Сильнейшие распознаватели того времени сначала слушали десятки тысяч часов неразмеченных записей, чтобы освоиться со звучанием речи, а потом дообучались на 960 часах аудиокниг с расшифровками из набора LibriSpeech<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Baevski, A., Zhou, H., Mohamed, A., &amp; Auli, M. (2020). wav2vec 2.0: a framework for self-supervised learning of speech representations. NeurIPS 2020.">1</a>]</sup>.

Аудиокниги они записывали блестяще, а телефонный разговор или лекцию куда хуже. Для Whisper взяли почти нетронутым трансформер 2017 года с энкодером и декодером, архитектуру из урока 5, и обучили его на 680 000 часов звука с расшифровками, найденными в интернете. Качество у расшифровок было разное, а почистили их лишь начерно.

Самая большая модель сравнялась на LibriSpeech с wav2vec 2.0, которую на нём дообучали: обе ошиблись в 2,7 % слов. Зато в среднем по тринадцати другим тестовым наборам ошибок у неё вышло на 55 % меньше<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., &amp; Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. ICML 2023. Code and weights: openai/whisper, MIT.">2</a>]</sup>.

Поэтому на Whisper удобно изучать, как трансформер обходится со звуком. Середина у него знакомая: энкодер и декодер из урока 5.

Новое собрано по краям. На входе звуковую волну надо превратить в последовательность векторов, а на выходе растолковать декодеру, который пишет текст, какой работы от него ждут.

Заодно декодер приносит с собой привычки языковой модели. К чему они приводят, когда в записи нет речи, вы уже видели: откуда-то берутся редактор и корректор.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Whisper — обычный трансформер с энкодером и декодером. Энкодер читает 30 секунд звука в виде логарифмической мел-спектрограммы, декодер пишет текст, а язык, задачу и метки времени ему задают несколько служебных токенов. Устойчивостью он обязан 680 000 часов звука из интернета с приблизительной разметкой. Оттуда же у него привычка писать текст там, где никто не говорил.

<div class="stats">
<div class="stat"><span class="stat-value">680 000 ч</span><span class="stat-label">звука с расшифровками из интернета ушло на обучение</span></div>
<div class="stat"><span class="stat-value">1500</span><span class="stat-label">векторов делает энкодер из каждых 30 секунд, по одному на 20 мс</span></div>
<div class="stat"><span class="stat-value">53 %</span><span class="stat-label">весов whisper-tiny занимает таблица векторов для токенов</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/hero-light.png" width="760" alt="Весь Whisper умещается на одной схеме. Тридцать секунд звука превращаются в логарифмическую мел-спектрограмму, 80 строк на 3000 кадров. Две свёртки, вторая с шагом 2, делают из неё 1500 векторов, и их читает энкодер трансформера. Декодер пишет расшифровку токен за токеном, начиная со служебных токенов, которые называют язык и задачу, и через перекрёстное внимание смотрит на векторы энкодера" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/hero-dark.png" width="760" alt="Весь Whisper умещается на одной схеме. Тридцать секунд звука превращаются в логарифмическую мел-спектрограмму, 80 строк на 3000 кадров. Две свёртки, вторая с шагом 2, делают из неё 1500 векторов, и их читает энкодер трансформера. Декодер пишет расшифровку токен за токеном, начиная со служебных токенов, которые называют язык и задачу, и через перекрёстное внимание смотрит на векторы энкодера" loading="lazy">

**Что мы сделаем**

1. Послушаем английское чтение из LibriSpeech и русское из FLEURS и увидим каждую запись в виде спектрограммы, по которой вслед за звуком бежит указатель.
2. Напишем с нуля входную часть Whisper, от звуковой волны до логарифмической мел-спектрограммы, и получим те же признаки, что у библиотеки.
3. Напишем с нуля энкодер и декодер, загрузим в них веса whisper-tiny и получим те же логиты, что у самой модели.
4. Научимся управлять декодером с помощью служебных токенов: определим язык, расшифруем речь, переведём её, попросим метки времени. А потом сами напишем жадное декодирование.
5. Измерим долю ошибочных слов (WER) на английском и на русском у четырёх размеров Whisper, причём считать её тоже будет наш собственный код.
6. Расшифруем двухминутные записи, разрезав их сначала вслепую, а потом так, как это делает сам Whisper, и увидим, что теряется в первом случае.
7. Дадим ему тишину и шум, посмотрим, что он напишет, и проверим правило, которому положено такое ловить.
8. Узнаем по перекрёстному вниманию, когда было сказано каждое слово. Для этого напишем с нуля DTW, алгоритм динамической трансформации временной шкалы.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачивает Whisper размеров tiny (151 МБ), base (290 МБ), small (967 МБ) и large-v3-turbo (1,6 ГБ), набор LibriSpeech test-clean (350 МБ) и русскую тестовую часть FLEURS (565 МБ).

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
import time
import zlib
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import Audio, display
from scipy.ndimage import median_filter
from tfs.viz import audio_spectrogram
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
torch.set_grad_enabled(False)  # the lesson runs models and never trains them
SR = 16_000  # Whisper hears 16,000 samples per second
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Голос, записанный числами
{: id="1-speech-as-a-list-of-numbers"}

Микрофон измеряет давление воздуха, а цифровая запись хранит эти измерения числами. Whisper работает с частотой дискретизации 16 кГц, поэтому чисел у нас 16 000 в секунду. Оцифрованный сигнал вмещает частоты не выше половины частоты дискретизации, так что сохранится всё, что ниже 8 кГц.

Для речи этого довольно. Гласные держат большую часть энергии ниже 4 кГц, шипение *с* и *ш* лежит выше, а телефонная линия, которая обрывается около 3,4 кГц, всё равно передаёт разговор вполне разборчиво. Окно Whisper длится тридцать секунд, и умещается в нём 480 000 чисел.

Речь с точными расшифровками дадут нам два тестовых набора. В [LibriSpeech](https://www.openslr.org/12/) около тысячи часов английского чтения из аудиокниг проекта LibriVox, свободных от авторских прав<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Panayotov, V., Chen, G., Povey, D., &amp; Khudanpur, S. (2015). LibriSpeech: an ASR corpus based on public domain audio books. ICASSP 2015. Data: openslr/librispeechasr, CC BY 4.0.">3</a>]</sup>. Его часть *test-clean* состоит из 2620 фраз, которые прочли 40 дикторов, всего пять с половиной часов. Результат на ней сообщает каждая статья о распознавании английской речи.

[FLEURS](https://huggingface.co/datasets/google/fleurs) устроен иначе. Одни и те же примерно две тысячи предложений из FLoRes-101, теста для систем перевода, прочитаны в нём вслух на 102 языках, около 12 часов на каждый<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Conneau, A., Ma, M., Khanuja, S., et al. (2022). FLEURS: few-shot learning evaluation of universal representations of speech. IEEE SLT 2022. Data: google/fleurs, CC BY 4.0.">4</a>]</sup>. В русской тестовой части 775 записей.

Оба набора опубликованы под лицензией [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), поэтому записи можно послушать прямо здесь. Измерять будем на 200 записях из каждого, а одно предложение из LibriSpeech пройдёт примером через весь урок.

```python
def read_audio(blob):
    audio, rate = sf.read(io.BytesIO(blob), dtype="float32")
    assert rate == SR, rate  # both sets are recorded at 16 kHz
    return audio


LIBRI = hf_hub_download(
    "openslr/librispeech_asr", "clean/test/0000.parquet", repo_type="dataset"
)
libri = pd.read_parquet(LIBRI)
FLEURS = hf_hub_download(
    "google/fleurs",
    "parquet-data/ru_ru/test-00000-of-00001.parquet",
    repo_type="dataset",
)
fleurs = pd.read_parquet(FLEURS)
n = 8 if SMOKE else 200
english = [
    dict(id=r.id, audio=read_audio(r.audio["bytes"]), text=r.text)
    for r in libri.sample(n=n, random_state=0).itertuples()
]
russian = [
    dict(id=str(r.id), audio=read_audio(r.audio["bytes"]), text=r.transcription)
    for r in fleurs.sample(n=n, random_state=0).itertuples()
]
row = libri[libri.id == "1089-134686-0000"].iloc[0]
example = dict(id=row.id, audio=read_audio(row.audio["bytes"]), text=row.text)
for name, items in (("LibriSpeech", english), ("FLEURS ru", russian)):
    seconds = sum(len(x["audio"]) for x in items) / SR
    print(f"{name}: {len(items)} utterances, {seconds / 60:.1f} minutes")
print(f"example: {len(example['audio']) / SR:.2f} s, {len(example['audio']):,} numbers")
print(example["text"])
```

<pre class="tfs-printed" markdown="0"><code>LibriSpeech: 200 utterances, 24.0 minutes
FLEURS ru: 200 utterances, 37.8 minutes
example: 10.44 s, 166,960 numbers
HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE</code></pre>

```python
display(Audio(example["audio"], rate=SR))
```

<audio class="tfs-audio" controls preload="none" src="/assets/posts/arch/14/output-01.mp3"></audio>

*LibriSpeech, запись 1089-134686-0000, CC BY 4.0.*

Герой книги надеется, что на обед дадут рагу. Вот его надежда, записанная числами, в трёх масштабах: вся фраза, её первые слова и тридцать миллисекунд из самого громкого места в этих словах.

```python
audio = example["audio"]
t = np.arange(len(audio)) / SR
frame = int(0.03 * SR)  # 30 ms
head = audio[: int(1.2 * SR)]
energy = [
    np.sqrt(np.mean(head[i : i + frame] ** 2)) for i in range(0, len(head) - frame, 80)
]
start = 80 * int(np.argmax(energy))  # the loudest 30 ms: the middle of a vowel
piece = audio[start : start + frame]
# periods of 2.5 to 16.7 ms: a voice from 60 to 400 Hz
lags = np.arange(SR // 400, SR // 60)
corr = [np.dot(piece[:-lag], piece[lag:]) for lag in lags]
pitch = SR / lags[int(np.argmax(corr))]

fig, axes = plt.subplots(1, 3, figsize=(13, 3), gridspec_kw={"width_ratios": [3, 2, 2]})
axes[0].plot(t, audio, color=COLORS["data"], lw=0.4)
axes[0].axvspan(0, 1.2, color=COLORS["dec"], alpha=0.12)
axes[0].set_title("the whole sentence")
axes[1].plot(t[: len(head)], head, color=COLORS["data"], lw=0.5)
axes[1].axvspan(start / SR, (start + frame) / SR, color=COLORS["dec"], alpha=0.2)
axes[1].set_title("its first 1.2 seconds")
axes[2].plot(1000 * np.arange(frame) / SR, piece, color=COLORS["data"], lw=1.2)
axes[2].set_title(f"30 ms of a vowel: a pitch of {pitch:.0f} Hz")
axes[0].set_xlabel("seconds")
axes[1].set_xlabel("seconds")
axes[2].set_xlabel("milliseconds")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-02.png" alt="Одна и та же фраза показана в трёх масштабах. Слева вся запись, десять с лишним секунд. Посередине её первые 1,2 секунды. Справа 30 миллисекунд гласного звука, где похожий рисунок повторяется снова и снова, около 128 раз в секунду" loading="lazy">

Рисунок, который повторяется на третьем графике, и есть сам голос. Каждый повтор — это один толчок воздуха через дрожащие голосовые связки, и автокорреляция насчитала таких толчков около 128 в секунду. Для мужского голоса высота самая обычная.

Рябь помельче, внутри каждого повтора, зависит от того, какую форму придали рту язык и губы, и по ней один гласный отличается от другого. Ни *he*, ни *hoped* в самих числах не написано, и отыскать слова предстоит модели.

Русские записи звучат так. Диктор, мужчина или женщина, читает предложение из текста энциклопедического толка:

```python
display(Audio(russian[0]["audio"], rate=SR))
print(russian[0]["text"])
```

<audio class="tfs-audio" controls preload="none" src="/assets/posts/arch/14/output-03.mp3"></audio>

<pre class="tfs-printed" markdown="0"><code>исследователи университета сообщили что эти два соединения вступают друг с другом в реакцию образуя кристаллы которые могут блокировать работу почек</code></pre>

*FLEURS, русская тестовая часть, CC BY 4.0.*

## 2. Как звук становится картинкой
{: id="2-from-sound-to-a-picture"}

Модель могла бы читать эти 480 000 чисел напрямую, и некоторые так и делают, но сырая звуковая волна описывает речь очень уж расточительно. Скажите одно и то же слово дважды, и две волны разойдутся всюду: у составляющих сдвинутся фазы, изменится высота голоса, комната добавит эхо.

Неизменным останется другое: как энергия распределена по частотам на протяжении нескольких десятков миллисекунд и как это распределение меняется со временем. К тому же и высоту, и громкость ухо воспринимает в логарифмической шкале.

Распознавание речи пользуется таким описанием не одно десятилетие, и Whisper его сохранил. В статье оно названо «80-канальной логарифмической мел-спектрограммой амплитуд… вычисленной по окнам в 25 миллисекунд с шагом 10 миллисекунд».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/frontend-light.png" width="760" alt="Так Whisper слышит. Волну с частотой дискретизации 16 кГц режут на перекрывающиеся окна по 400 отсчётов (25 мс) с шагом 160 отсчётов (10 мс). Преобразование Фурье находит для каждого окна мощность на 201 частоте, а 80 треугольных мел-фильтров, узких внизу и широких вверху, собирают её в 80 полос. Затем берут логарифм, поднимают до границы всё, что слабее максимума больше чем на 8 порядков, и приводят значения примерно к промежутку от −1 до 1" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/frontend-dark.png" width="760" alt="Так Whisper слышит. Волну с частотой дискретизации 16 кГц режут на перекрывающиеся окна по 400 отсчётов (25 мс) с шагом 160 отсчётов (10 мс). Преобразование Фурье находит для каждого окна мощность на 201 частоте, а 80 треугольных мел-фильтров, узких внизу и широких вверху, собирают её в 80 полос. Затем берут логарифм, поднимают до границы всё, что слабее максимума больше чем на 8 порядков, и приводят значения примерно к промежутку от −1 до 1" loading="lazy">

Считают спектрограмму в четыре приёма. Сначала сигнал режут на куски по 400 отсчётов (25 мс) с шагом 160 отсчётов (10 мс), и 30 секунд превращаются в 3000 кадров. Края каждого куска плавно сводят на нет окном Ханна, иначе разрез добавил бы ложных частот.

Затем каждый кусок проходит через преобразование Фурье (вместе с нарезкой оно называется оконным). На выходе 201 частота от 0 до 8000 Гц с шагом 40 Гц, и квадрат модуля на каждой из них даёт её мощность. В статье говорится об амплитуде (*magnitude*), но код возводит её в квадрат.

Дальше 80 треугольных фильтров собирают мощность в 80 полос, расставленных по шкале *мел*. Это шкала воспринимаемой высоты звука. Её измерили в 1930-х годах, попросив слушателей настроить один тон так, чтобы он казался вдвое ниже другого<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Stevens, S. S., Volkmann, J., &amp; Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. Journal of the Acoustical Society of America, 8(3), 185–190.">5</a>]</sup>.

В Whisper взят вариант Малкольма Слейни, он же стоит по умолчанию в библиотеке librosa. До 1 кГц шкала линейная, выше логарифмическая, поэтому самые нижние полосы занимают около 75 Гц, а самые верхние около 600. Высоту треугольников подбирают так, чтобы площадь у всех была одинаковой.

Наконец, мощности переводят в логарифмическую шкалу, и у этой шкалы есть дно. Всё, что слабее самой громкой точки записи больше чем на 8 порядков, то есть на 80 дБ, поднимают до него, а потом значения сдвигают и делят по формуле $$(x + 4)/4$$, чтобы они легли примерно между −1 и 1.

Фильтры пишем прямо по формулам:

```python
def hz_to_mel(f):  # Slaney: linear below 1 kHz, logarithmic above
    f = np.asarray(f, dtype=np.float64)
    log = 15 + 27 * np.log(np.maximum(f, 1e-9) / 1000) / np.log(6.4)
    return np.where(f < 1000, 3 * f / 200, log)


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m < 15, 200 * m / 3, 1000 * np.exp(np.log(6.4) * (m - 15) / 27))


def mel_filters(n_mels=80, n_fft=400):
    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)  # 201 bins, 40 Hz apart
    mels = np.linspace(hz_to_mel(0), hz_to_mel(SR / 2), n_mels + 2)
    edges = mel_to_hz(mels)  # equally spaced in mel, not in Hz
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rise = (freqs - lower) / (centre - lower)
    fall = (upper - freqs) / (upper - centre)
    triangles = np.maximum(0, np.minimum(rise, fall))
    return (triangles * 2 / (upper - lower)).astype(np.float32)  # equal areas


FILTERS = mel_filters()
widths = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(SR / 2), 82))
print("filters:", FILTERS.shape)
print(f"band width: {widths[2] - widths[0]:.0f} Hz at the bottom,")
print(f"            {widths[-1] - widths[-3]:.0f} Hz at the top")
```

<pre class="tfs-printed" markdown="0"><code>filters: (80, 201)
band width: 74 Hz at the bottom,
            591 Hz at the top</code></pre>

А вся входная часть умещается в одиннадцать строк:

```python
def log_mel(audio, filters=FILTERS):
    x = torch.as_tensor(audio, dtype=torch.float32)
    x = F.pad(x, (0, max(0, 30 * SR - len(x))))[: 30 * SR]  # always 30 seconds
    window = torch.hann_window(400)
    spec = torch.stft(x, 400, 160, window=window, return_complex=True)
    # 201 bins × 3,000 frames; the last frame is dropped
    power = spec[:, :-1].abs() ** 2
    mel = torch.from_numpy(filters) @ power  # 80 bands × 3,000 frames
    logm = torch.clamp(mel, min=1e-10).log10()
    # an 80 dB range below the loudest point
    logm = torch.maximum(logm, logm.max() - 8.0)
    return (logm + 4.0) / 4.0


TINY = "openai/whisper-tiny"
processor = WhisperProcessor.from_pretrained(TINY)
ours = log_mel(example["audio"])
theirs = processor.feature_extractor(
    example["audio"], sampling_rate=SR, return_tensors="pt"
).input_features[0]
library_filters = processor.feature_extractor.mel_filters.T
print("features:", tuple(ours.shape))
print(
    "largest difference from the library's features:",
    float((ours - theirs).abs().max()),
)
print(
    "largest difference in the filters:", float(np.abs(FILTERS - library_filters).max())
)
```

<pre class="tfs-printed" markdown="0"><code>features: (80, 3000)
largest difference from the library&#x27;s features: 0.0
largest difference in the filters: 9.183393247236271e-10</code></pre>

Признаки совпали полностью, фильтры до девятого знака после запятой. Проследим на нашем примере, что делает каждый шаг, от сырой мощности до того, что достаётся модели:

```python
x = torch.as_tensor(example["audio"])
spec = torch.stft(x, 400, 160, window=torch.hann_window(400), return_complex=True)
power = (spec[:, :-1].abs() ** 2).numpy()
seconds = len(example["audio"]) / SR
frames = power.shape[1]
log_power = np.log10(np.maximum(power, 1e-10))
panels = [  # values, title, axis, top of the axis, darkest value
    (power, "power by frequency, linear scale", "Hz", 8000, 0),
    (log_power, "power by frequency, log scale", "Hz", 8000, log_power.max() - 8),
    (
        ours[:, :frames].numpy(),
        "80 mel bands, log, scaled: what Whisper reads",
        "band",
        80,
        None,
    ),
]
fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
for ax, (values, title, unit, top, vmin) in zip(axes, panels):
    ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=vmin,
        extent=(0, seconds, 0, top),
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.grid(False)
axes[-1].set_xlabel("seconds")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-04.png" alt="Логарифм проявляет то, что прячет линейная шкала. Вверху мощность по частотам в линейной шкале, почти сплошная чернота. Посередине та же мощность в логарифмической, внизу 80 мел-полос, которые и читает Whisper. Время идёт слева направо" loading="lazy">

В линейной шкале почти всё черно. Большую часть мощности забрали несколько громких гласных, а согласные, которые несут немалую долю сведений, слабее в тысячу раз. Логарифм вытаскивает их на свет.

Гласные видны как стопки горизонтальных полосок. Это гармоники основного тона голоса, а тёмные промежутки между ними показывают, какие частоты заглушил рот. Звуки *s* и *sh* похожи на размытые облака вверху. Мел-полосы отдают больше строк низким частотам, по которым гласные и различаются, и меньше высоким.

Включите запись, и указатель побежит по спектрограмме вслед за звуком. Щелчок по картинке перенесёт вас в нужное мгновение.

```python
def listen(item, title):
    frames = len(item["audio"]) // 160
    values = log_mel(item["audio"])[:, :frames].numpy()
    return audio_spectrogram(
        item["audio"],
        SR,
        values,
        title=title,
        vmin=values.min(),
        vmax=values.max(),
        alt=f"Log-mel spectrogram of a recording with its sound: {item['text']}",
    )


display(
    listen(example, "“He hoped there would be stew for dinner…”, as Whisper sees it")
)
display(listen(russian[0], "A Russian sentence from FLEURS"))
```

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="10.435"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/ru/output-05.png" loading="lazy" alt="Логарифмическая мел-спектрограмма записи вместе с её звуком: HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-05.mp3"></audio></figure>

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="10.800"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/ru/output-06.png" loading="lazy" alt="Логарифмическая мел-спектрограмма записи вместе с её звуком: исследователи университета сообщили что эти два соединения вступают друг с другом в реакцию образуя кристаллы которые могут блокировать работу почек" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-06.mp3"></audio></figure>

Два числа из формулы понадобятся нам позже. Каждую запись дополняют до 30 секунд и нормируют по её же самой громкой точке, поэтому значения укладываются в 2 единицы, от максимума $$M$$ вниз до границы $$M - 2$$. А цифровая тишина, сплошные нули, превращается в константу: $$\log_{10} 10^{-10} = -10$$, и $$(-10 + 4)/4 = -1{,}5$$.

```python
silence = log_mel(np.zeros(30 * SR, dtype=np.float32))
tail = ours[:, int(seconds * 100) + 5 :]  # the padding after the speech
print(f"example: from {float(ours.min()):.3f} to {float(ours.max()):.3f}")
print(f"its padded tail: {float(tail.min()):.3f} to {float(tail.max()):.3f}")
print(f"30 s of silence: {float(silence.min()):.3f} to {float(silence.max()):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>example: from -0.699 to 1.301
its padded tail: -0.699 to -0.699
30 s of silence: -1.500 to -1.500</code></pre>

Наш пример занимает ровно 2 единицы, от −0,699 до 1,301. Те 20 секунд, которыми его дополнили, для модели не тишина. Они лежат на нижней границе этой записи, на −0,699, и модель, которая училась на дополненных окнах, привыкла читать это как *дальше ничего нет*. А число −1,5 запомните: в разделе 8 оно попадёт модели на вход.

## 3. Знакомый трансформер с ушами
{: id="3-whisper-in-one-picture"}

Всё, что стоит после входной части, вы в этом курсе уже видели.

**Свёртки на входе** (stem). Две одномерные свёртки с ядрами шириной 3 скользят вдоль времени, после каждой стоит GELU. Первая превращает 80 мел-полос каждого кадра в вектор той ширины, с какой работает модель, у whisper-tiny это 384.

У второй шаг 2, и из 3000 кадров остаётся 1500 векторов, по одному на 20 мс. Свёртка перемешивает соседние кадры, поэтому каждый вектор ещё до внимания немного знает о своём окружении. А последовательность, ставшая вдвое короче, обходится вниманию вчетверо дешевле.

**Энкодер.** К векторам прибавляют неизменные синусоидальные позиции, такие же, как в первом трансформере, разве что синусы и косинусы стоят двумя половинами, а не вперемежку.

Обучать эти позиции незачем, потому что длина входа никогда не меняется: их всегда 1500, а короткие записи дополняют. Дальше идут блоки, в которых нормализация стоит впереди (pre-norm), как в GPT-2: LayerNorm, внимание, остаточная связь, потом LayerNorm, полносвязная сеть с GELU, остаточная связь. Замыкает энкодер ещё одна LayerNorm.

**Декодер.** К эмбеддингам токенов прибавляют выученные позиции, их 448. Дальше идут блоки из трёх частей: каузальное самовнимание по уже написанному тексту, перекрёстное внимание к 1500 векторам энкодера и полносвязная сеть.

Выходным слоем работает сама матрица эмбеддингов, только транспонированная. Одна и та же таблица превращает токены в векторы, а векторы в оценки токенов. Ширина и число блоков у энкодера и декодера одинаковы.

По одной мелочи видно, как придирчиво вычищали этот код: у проекций *ключей* нет смещения, оно есть только у запросов, значений и выхода.

Смещение $$b$$, общее для всех ключей, прибавило бы ко всем оценкам запроса одно и то же число $$q \cdot b$$, а softmax и не заметит, если все его входы сдвинутся одинаково. Веса на такое смещение ушли бы, а изменить оно не изменило бы ничего.

```python
tiny = WhisperForConditionalGeneration.from_pretrained(TINY, dtype=torch.float32)
tiny = tiny.to(device).eval()
cfg = tiny.config
print(f"width {cfg.d_model}, {cfg.encoder_layers} + {cfg.decoder_layers} blocks,")
print(
    f"{cfg.encoder_attention_heads} heads, MLP {cfg.encoder_ffn_dim},",
    f"{cfg.vocab_size:,} tokens",
)
print(
    f"{cfg.max_source_positions:,} audio positions,",
    f"{cfg.max_target_positions} text positions",
)
shared = (
    tiny.proj_out.weight.data_ptr() == tiny.model.decoder.embed_tokens.weight.data_ptr()
)
print("output layer shares the token embeddings:", shared)

PARTS = [
    ("encoder.conv", "convolutional stem"),
    ("encoder.embed_positions", "encoder positions, fixed sinusoids"),
    ("encoder.layer", "encoder blocks and final norm"),
    ("decoder.embed_tokens", "token embeddings, shared with the output"),
    ("decoder.embed_positions", "decoder positions, learned"),
    ("decoder.layer", "decoder blocks and final norm"),
]
counts = dict.fromkeys([label for _, label in PARTS], 0)
for name, p in tiny.named_parameters():  # a shared tensor is listed once
    label = next(label for key, label in PARTS if key in name)
    counts[label] += p.numel()
total = sum(counts.values())
display(
    table(
        pd.DataFrame(
            [
                {"part": k, "parameters": v, "share, %": 100 * v / total}
                for k, v in counts.items()
            ]
            + [{"part": "total", "parameters": total, "share, %": 100.0}]
        ),
        digits=1,
    )
)
```

<pre class="tfs-printed" markdown="0"><code>width 384, 4 + 4 blocks,
6 heads, MLP 1536, 51,865 tokens
1,500 audio positions, 448 text positions
output layer shares the token embeddings: True</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">part</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">convolutional stem</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">535,296</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder positions, fixed sinusoids</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">576,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder blocks and final norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,097,088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">token embeddings, shared with the output</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,916,160</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder positions, learned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">172,032</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder blocks and final norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,464,064</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">total</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,760,640</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100.0</td></tr></tbody></table></div>

В whisper-tiny 37,8 млн параметров, чуть меньше тех 39 млн, о которых говорит статья. Больше половины из них занимает таблица векторов для 51 865 токенов.

На ту часть, которая слушает, то есть на свёртки и четыре блока энкодера, приходится всего 7,6 млн. Модель маленькая, а пишет на 99 языках, вот и уходит большая часть весов на азбуку.

## 4. Энкодер и декодер на PyTorch
{: id="4-the-encoder-and-the-decoder-from-scratch"}

Напишем всю модель целиком. От библиотеки нам понадобятся только тензоры с весами whisper-tiny. Сложим их в обычный словарь Python, и каждый слой займёт несколько строк на чистом PyTorch.

```python
W = {name: w.float() for name, w in tiny.state_dict().items()}


def linear(x, name):
    return F.linear(x, W[f"{name}.weight"], W.get(f"{name}.bias"))  # keys have no bias


def norm(x, name):
    return F.layer_norm(
        x, x.shape[-1:], W[f"{name}.weight"], W[f"{name}.bias"], eps=1e-5
    )


def split(t, heads):
    return t.unflatten(-1, (heads, -1)).transpose(-3, -2)  # [batch, head, n, 64]


def attention(x, source, name, heads, causal=False):
    """Queries from x, keys and values from source: self-attention if they're the same."""
    q = split(linear(x, f"{name}.q_proj"), heads)
    k = split(linear(source, f"{name}.k_proj"), heads)
    v = split(linear(source, f"{name}.v_proj"), heads)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:  # a text token sees only the tokens before it
        n = scores.shape[-1]
        scores = scores + torch.full((n, n), -math.inf, device=x.device).triu(1)
    out = torch.softmax(scores, -1) @ v
    return linear(out.transpose(-3, -2).flatten(-2), f"{name}.out_proj")


def mlp(x, prefix):
    return linear(F.gelu(linear(x, f"{prefix}.fc1")), f"{prefix}.fc2")


def encode(mel):
    """[batch, 80, 3000] log-mel -> [batch, 1500, 384]: one vector per 20 ms."""
    x = F.conv1d(
        mel, W["model.encoder.conv1.weight"], W["model.encoder.conv1.bias"], padding=1
    )
    x = F.gelu(x)
    x = F.conv1d(
        x,
        W["model.encoder.conv2.weight"],
        W["model.encoder.conv2.bias"],
        stride=2,
        padding=1,
    )
    x = F.gelu(x).transpose(-1, -2) + W["model.encoder.embed_positions.weight"]
    for i in range(cfg.encoder_layers):
        p = f"model.encoder.layers.{i}"
        h = norm(x, f"{p}.self_attn_layer_norm")
        x = x + attention(h, h, f"{p}.self_attn", cfg.encoder_attention_heads)
        x = x + mlp(norm(x, f"{p}.final_layer_norm"), p)
    return norm(x, "model.encoder.layer_norm")


def decode(tokens, audio):
    """Token ids [batch, n] and the encoder output -> scores for each next token."""
    vocab = W["model.decoder.embed_tokens.weight"]
    y = vocab[tokens] + W["model.decoder.embed_positions.weight"][: tokens.shape[-1]]
    for i in range(cfg.decoder_layers):
        p = f"model.decoder.layers.{i}"
        h = norm(y, f"{p}.self_attn_layer_norm")
        y = y + attention(
            h, h, f"{p}.self_attn", cfg.decoder_attention_heads, causal=True
        )
        h = norm(y, f"{p}.encoder_attn_layer_norm")
        y = y + attention(h, audio, f"{p}.encoder_attn", cfg.decoder_attention_heads)
        y = y + mlp(norm(y, f"{p}.final_layer_norm"), p)
    return norm(y, "model.decoder.layer_norm") @ vocab.T  # the same table, transposed
```

Декодеру нужно с чего-то начать, и у Whisper это четыре служебных токена, которые мы разберём в разделе 5: *начало расшифровки*, *английский*, *расшифровать*, *без меток времени*. Дадим их модели вместе с первыми словами верной расшифровки и сравним её оценки каждого следующего токена с нашими.

```python
tok = processor.tokenizer
token_id = tok.convert_tokens_to_ids
SOT, EOT = token_id("<|startoftranscript|>"), tok.eos_token_id
TRANSCRIBE, TRANSLATE = token_id("<|transcribe|>"), token_id("<|translate|>")
NO_TIMESTAMPS = token_id("<|notimestamps|>")
EN, RU = token_id("<|en|>"), token_id("<|ru|>")
PROMPT = [SOT, EN, TRANSCRIBE, NO_TIMESTAMPS]

mel = log_mel(example["audio"])[None].to(device)
words = tok(
    " he hoped there would be stew for dinner", add_special_tokens=False
).input_ids
ids = torch.tensor([PROMPT + words], device=device)
mine, lib = encode(mel), tiny.model.encoder(mel).last_hidden_state
print("encoder output:", tuple(mine.shape))
print(
    f"encoder, largest difference: {float((mine - lib).abs().max()):.1e}"
    f" on values up to {float(lib.abs().max()):.1f}"
)
logits = tiny(input_features=mel, decoder_input_ids=ids).logits
print(
    f"logits, largest difference: {float((decode(ids, mine) - logits).abs().max()):.1e}"
)

W32, W = W, {name: w.double() for name, w in W.items()}  # the same check in float64
tiny64 = WhisperForConditionalGeneration.from_pretrained(TINY, dtype=torch.float64).to(
    device
)
diff = encode(mel.double()) - tiny64.model.encoder(mel.double()).last_hidden_state
print(f"encoder in float64, largest difference: {float(diff.abs().max()):.1e}")
W = W32
del tiny64
```

<pre class="tfs-printed" markdown="0"><code>encoder output: (1, 1500, 384)
encoder, largest difference: 9.4e-04 on values up to 17.4
logits, largest difference: 7.1e-05
encoder in float64, largest difference: 0.0e+00</code></pre>

На видеокарте обе версии в float64 совпадают до последнего бита (на процессоре до двенадцатого знака после запятой), так что код выше и есть эта модель.

В float32 небольшое расхождение есть, потому что библиотека складывает те же числа в другом порядке. Выходы энкодера отличаются меньше чем на 0,001 при значениях до 17, оценки следующего токена меньше чем на 0,0001.

По размерам тензоров видно, куда уходит работа. Энкодер запускается один раз на каждое окно в 30 секунд и читает 1500 позиций, поэтому каждый его слой внимания заполняет в каждой голове таблицу 1500 × 1500. Говорят ли в окне все тридцать секунд или звучит одно слово, а дальше тишина, ему безразлично: таблица одной и той же величины.

Декодер запускается по разу на каждый токен, не больше 224 раз на окно, и каждый запуск невелик: одна новая позиция смотрит на предыдущие токены и на 1500 векторов звука. Ключи и значения этих векторов считают один раз на окно и хранят. Это тот самый кэш из урока 8.

Если считать операции, единственный проход энкодера тяжелее при любом размере модели. Но если смотреть на часы, дороже обычно выходит декодер. Его проходы идут один за другим, и каждый ради единственного токена читает из памяти все веса декодера.

Поэтому в быстрой модели *turbo* OpenAI сохранила все 32 блока энкодера большой модели, а из 32 блоков декодера оставила только 4. В разделе 6 мы засечём время и энкодера, и декодера.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Кроме входной части и свёрток, ничего собственно речевого в этой архитектуре нет. Декодер — маленькая языковая модель, которая умеет читать звук через перекрёстное внимание. Новых видов слоёв для Whisper не придумывали, и хорош он благодаря тому, на чём его обучили.
</div>

## 5. Декодер на все руки
{: id="5-one-decoder-several-jobs"}

Что делать, декодер Whisper узнаёт из первых токенов собственного выхода. Каждый обучающий пример начинался с токена *начало расшифровки*. За ним шёл токен языка, потом *расшифровать* или *перевести* (на английский), а потом либо *без меток времени*, либо метка времени перед каждым фрагментом текста.

Метка указывает мгновение внутри окна, от 0,00 до 30,00 секунды с шагом 0,02. Текст, стоящий между двумя метками, в этом промежутке и прозвучал.

Предсказывать все эти токены модель тоже научилась, так что ей можно и приказывать, и задавать вопросы. Дайте ей одно *начало расшифровки*, и следующим токеном она назовёт язык, который ей послышался.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/tokens-light.png" width="760" alt="Задачу декодеру Whisper задают первые токены. Любой выход начинается с токена начала расшифровки, за ним идёт токен языка, потом &lt;|transcribe|&gt; или &lt;|translate|&gt;, а потом отказ от меток времени или сами метки вокруг каждого фрагмента. Один и тот же декодер расшифровывает английскую речь, расставляет время и переводит русскую речь на английский. Если попросить у него только токен, следующий за началом расшифровки, он назовёт язык" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/tokens-dark.png" width="760" alt="Задачу декодеру Whisper задают первые токены. Любой выход начинается с токена начала расшифровки, за ним идёт токен языка, потом &lt;|transcribe|&gt; или &lt;|translate|&gt;, а потом отказ от меток времени или сами метки вокруг каждого фрагмента. Один и тот же декодер расшифровывает английскую речь, расставляет время и переводит русскую речь на английский. Если попросить у него только токен, следующий за началом расшифровки, он назовёт язык" loading="lazy">

Живут все эти токены в конце словаря, после 50 257 токенов байтового BPE, то есть токенизатора GPT-2, заново обученного на многоязычных текстах:

```python
gen = tiny.generation_config
LANGS = gen.lang_to_id  # {"<|af|>": 50327, ..., "<|zh|>": 50260}
NO_SPEECH = token_id("<|nocaptions|>")  # OpenAI's code calls it <|nospeech|>
TIME0 = token_id("<|0.00|>")
rows = [
    ("<|endoftext|>", EOT),
    ("<|startoftranscript|>", SOT),
    (
        "<|en|>, <|ru|> and 97 more languages",
        f"{min(LANGS.values())}–{max(LANGS.values())}",
    ),
    ("<|translate|>, <|transcribe|>", f"{TRANSLATE}, {TRANSCRIBE}"),
    ("<|nocaptions|>, <|notimestamps|>", f"{NO_SPEECH}, {NO_TIMESTAMPS}"),
    ("<|0.00|> … <|30.00|>", f"{TIME0}–{token_id('<|30.00|>')}"),
]
display(table(pd.DataFrame(rows, columns=["special tokens", "ids"])))
print(
    f"{len(LANGS)} languages;",
    f"{cfg.vocab_size - EOT:,} special tokens after {EOT:,} text tokens",
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">special tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ids</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|endoftext|&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|startoftranscript|&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,258</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|en|&gt;, &lt;|ru|&gt; and 97 more languages</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50259–50357</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|translate|&gt;, &lt;|transcribe|&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50358, 50359</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|nocaptions|&gt;, &lt;|notimestamps|&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50362, 50363</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|0.00|&gt; … &lt;|30.00|&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50364–51864</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>99 languages; 1,608 special tokens after 50,257 text tokens</code></pre>

Чтобы узнать язык, хватит одного шага декодера. Проделаем его на двадцати английских и двадцати русских записях, а смотреть будем только на вероятности 99 языковых токенов.

```python
def features_of(items, proc=processor, dtype=torch.float32):
    audio = [x["audio"] for x in items]
    out = proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt")
    return out.input_features.to(device, dtype)


def first_step(model, features):
    """The decoder's scores right after <|startoftranscript|>."""
    start = torch.full((features.shape[0], 1), SOT, device=device)
    return model(input_features=features, decoder_input_ids=start).logits[:, -1].float()


names = [name[2:-2] for name in LANGS]
lang_ids = torch.tensor(list(LANGS.values()), device=device)
results = []
for truth, items in (("en", english[:20]), ("ru", russian[:20])):
    probs = first_step(tiny, features_of(items))[:, lang_ids].softmax(-1)
    best = probs.argmax(-1).tolist()
    results.append(
        {
            "spoken": truth,
            "clips": len(items),
            "named correctly": sum(names[b] == truth for b in best),
            "mean probability of the right language": float(
                probs[:, names.index(truth)].mean()
            ),
            "wrong guesses": ", ".join(sorted({names[b] for b in best} - {truth}))
            or "—",
        }
    )
display(table(pd.DataFrame(results), digits=3))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">spoken</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">clips</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">named correctly</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean probability of the right language</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">wrong guesses</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.989</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.936</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">uk</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 2.8))
for ax, item, title in (
    (axes[0], english[0], "an English clip"),
    (axes[1], russian[0], "a Russian clip"),
):
    p = first_step(tiny, features_of([item]))[0, lang_ids].softmax(-1).cpu()
    top = p.topk(6)
    ax.bar([names[i] for i in top.indices], top.values, color=COLORS["att"])
    for k, v in enumerate(top.values.tolist()):
        ax.text(
            k, v * 1.4, f"{v:.0e}" if v < 0.01 else f"{v:.3f}", ha="center", fontsize=9
        )
    ax.set_yscale("log")  # the runners-up are thousands of times less likely
    ax.set_ylim(1e-6, 5)
    ax.set_title(f"whisper-tiny's guess for {title}, log scale")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-07.png" alt="Язык обеих записей whisper-tiny узнаёт уверенно. Слева английская запись, где токен en получил 0,998, справа русская, где токен ru получил 0,995. Остальные языки отстают в сотни и тысячи раз. Шкала логарифмическая" loading="lazy">

Tiny правильно назвала язык всех двадцати английских записей и девятнадцати русских, а ещё одну русскую приняла за украинскую. Когда она права, она не сомневается: верный язык получает в среднем 0,99 вероятности на английских записях и 0,94 на русских.

На логарифмической шкале видно, кто пришёл следом. У русской записи порядок понятен: белорусский и, после английского, украинский, ближайшие родственники русского. У английской за победителем идут латынь, валлийский и японский с несколькими десятитысячными, а в таких крохах смысла искать не стоит.

Тот же шаг даёт и второе число. Когда в обучающем окне не было речи, модель учили писать токен `<|nocaptions|>` сразу после *начала расшифровки*, на том месте, где стоял бы язык. Его вероятность на этом шаге называют *вероятностью отсутствия речи* (no-speech probability). Насколько ей можно верить, покажет раздел 8.

Смените токен задачи, и декодер займётся другой работой. Дадим одну русскую запись tiny и small, модели вшестеро больше, и попросим её расшифровать, перевести на английский и расшифровать ещё раз, уже с метками времени.

```python
HALF = torch.float16 if device == "cuda" else torch.float32
SMALL = "openai/whisper-small"
small_processor = WhisperProcessor.from_pretrained(SMALL)
small = (
    WhisperForConditionalGeneration.from_pretrained(SMALL, dtype=HALF).to(device).eval()
)

clip = russian[0]
rows = []
for name, model, proc in (("tiny", tiny, processor), ("small", small, small_processor)):
    features = features_of([clip], proc, model.dtype)
    for task, stamps in (
        ("transcribe", False),
        ("translate", False),
        ("transcribe", True),
    ):
        out = model.generate(
            features, language="ru", task=task, return_timestamps=stamps
        )
        text = proc.tokenizer.decode(
            out[0], skip_special_tokens=not stamps, decode_with_timestamps=stamps
        )
        for junk in (
            "<|startoftranscript|>",
            "<|ru|>",
            "<|transcribe|>",
            "<|endoftext|>",
        ):
            text = text.replace(junk, "")
        label = task + (", with timestamps" if stamps else "")
        rows.append({"model": name, "asked to": label, "output": text.strip()})
display(table(pd.DataFrame(rows)))
print("reference:", clip["text"])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">asked to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transcribe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">И следователи университета сообщили, что эти два садения вступают друг с другом реакцию образуя кресталы, которые могут блокировать работу почек.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">If you are interested in this, you can find a way to make a new reaction.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transcribe, with timestamps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|0.00|&gt; исследовать для университета сообщили, что эти два садения вступают друг с другом реакцию,&lt;|6.94|&gt;&lt;|6.94|&gt; образуя кресталы, которые могут блокировать работу почек.&lt;|10.06|&gt;</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transcribe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи университета сообщили, что эти два соединения вступают друг с другом в реакцию, образуя кристаллы, которые могут блокировать работу почек.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Researchers at the university reported that these two connections are coming into contact with each other by forming crystals that can block the work of the buds.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transcribe, with timestamps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;|0.00|&gt; Исследователи университета сообщили, что эти два соединения вступают друг с другом в реакцию,&lt;|6.76|&gt;&lt;|6.76|&gt; образуя кристаллы, которые могут блокировать работу почек.&lt;|9.96|&gt;</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>reference: исследователи университета сообщили что эти два соединения вступают друг с другом в реакцию образуя кристаллы которые могут блокировать работу почек</code></pre>

У tiny предложение узнаётся, но учёные в нём превратились в сыщиков (*И следователи* вместо *Исследователи*), а соединения в загадочные *садения*.

Стоит попросить метки времени, и та же модель на той же записи начинает иначе и хуже: *исследовать для университета*. Токены задачи входят в контекст, и догадки слабой модели сдвигаются вместе с ним. А когда tiny просят перевести, она пишет гладкую английскую фразу, которая не имеет к записи никакого отношения.

Small расшифровывает предложение без единой ошибки и переводит хорошо, споткнувшись лишь на двух русских словах, у каждого из которых два смысла. Химические *соединения* стали *connections*, то есть связями, а *почек* превратилось в *of the buds*, так что от кристаллов теперь страдают деревья.

Перевод с русского на английский на FLEURS оценён в статье в 3,1 BLEU у tiny и в 19,7 у small. По строкам с метками видно, как устроен этот формат: каждый фрагмент открывается и закрывается меткой времени. Обе модели разбили предложение надвое, tiny на отметке 6,94 секунды, small на 6,76.

Работа, которую проделывает с этими токенами библиотечный метод `generate`, укладывается в цикл, и его можно написать самим. Жадное декодирование берёт самый вероятный следующий токен, дописывает его и запускает декодер снова, пока не встретится *конец текста*. Чтобы результат в точности совпал с библиотечным, нужно учесть две подробности.

Во-первых, 88 токенов запрещены всегда. В основном это знаки вроде скобок и нот и сами управляющие токены. Во-вторых, первым токеном не может стать ни одиночный пробел, ни *конец текста*, чтобы модель не отделалась пустым ответом.

```python
SUPPRESS = torch.tensor(gen.suppress_tokens, device=device)
# a bare space and <|endoftext|>, banned as the first token
AT_START = torch.tensor(gen.begin_suppress_tokens, device=device)


def greedy(features, prompt, limit=224):
    audio = encode(features)  # once per window
    tokens, logprobs = list(prompt), []
    for step in range(limit):
        scores = decode(torch.tensor([tokens], device=device), audio)[0, -1]
        scores[SUPPRESS] = -math.inf
        if step == 0:
            scores[AT_START] = -math.inf
        logp = torch.log_softmax(scores, -1)
        nxt = int(logp.argmax())
        logprobs.append(float(logp[nxt]))
        if nxt == EOT:
            break
        tokens.append(nxt)
    return tokens[len(prompt) :], logprobs


same = 0
for item in english[:20]:
    features = features_of([item])
    ours, logprobs = greedy(features, PROMPT)
    theirs = tiny.generate(features, language="en", task="transcribe")[0].tolist()
    same += ours == [t for t in theirs if t < EOT]  # without the special tokens
print(
    f"our loop and generate() wrote the same tokens for {same} of {len(english[:20])} clips"
)
ours, logprobs = greedy(features_of([example]), PROMPT)
print(tok.decode(ours))
print(f"mean log-probability per token: {np.mean(logprobs):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>our loop and generate() wrote the same tokens for 20 of 20 clips
 He hoped there would be stew for dinner, turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick, peppered flour-fat and sauce.
mean log-probability per token: -0.174</code></pre>

На всех двадцати записях наш цикл пишет те же токены, что и `generate()`. Правда, ради каждого нового токена он пересчитывает весь декодер. Для урока сойдёт, а на практике расточительно, поэтому библиотека хранит ключи и значения прошлых токенов и звука и считает только новую позицию.

Средний логарифм вероятности выбранных токенов здесь равен −0,17, то есть в среднем геометрическом на токен приходится вероятность 0,84. Так модель сама оценивает, насколько она уверена в написанном. В разделе 7 Whisper будет решать по этому числу, верить ли расшифровке.

## 6. Считаем ошибки
{: id="6-counting-the-mistakes"}

Качество распознавания измеряют *долей ошибочных слов* (word error rate, WER). Расшифровку ставят рядом с эталоном, то есть с верным текстом записи, и сопоставляют их слово за словом так, чтобы исправлять пришлось как можно меньше. Потом считают замены $$S$$, пропуски $$D$$ и вставки $$I$$ и делят их сумму на число слов в эталоне $$N$$:

$$\mathrm{WER} = \frac{S + D + I}{N}.$$

Наименьшее число исправлений — это редакционное расстояние по словам, и находят его тем же динамическим программированием, каким сравнивают две строки буква за буквой. Верхнего предела у WER нет: модель, которая пишет текст на пустом месте, может набирать вставки без конца.

```python
def align(ref, hyp):
    """The fewest word edits that turn ref into hyp, as (kind, ref word, hyp word)."""
    r, h = ref.split(), hyp.split()
    # cost[i][j]: edits needed to turn the first i words of r into the first j of h
    cost = [
        [i + j if i * j == 0 else 0 for j in range(len(h) + 1)]
        for i in range(len(r) + 1)
    ]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (r[i - 1] != h[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    ops, i, j = [], len(r), len(h)
    while i or j:  # walk back along one cheapest path
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("=" if r[i - 1] == h[j - 1] else "S", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("D", r[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", h[j - 1]))
            j -= 1
    return ops[::-1]


def wer(refs, hyps):
    kinds = Counter(op[0] for r, h in zip(refs, hyps) for op in align(r, h))
    return (kinds["S"] + kinds["D"] + kinds["I"]) / (
        kinds["="] + kinds["S"] + kinds["D"]
    )


hyp = tok.decode(greedy(features_of([example]), PROMPT)[0]).strip()
print("reference: ", example["text"])
print("whisper:   ", hyp)
print(f"WER as written: {100 * wer([example['text']], [hyp]):.0f}%")
```

<pre class="tfs-printed" markdown="0"><code>reference:  HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE
whisper:    He hoped there would be stew for dinner, turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick, peppered flour-fat and sauce.
WER as written: 100%</code></pre>

Если верить этому счёту, tiny не угадала ни одного слова, но верить ему не стоит. Эталоны в LibriSpeech записаны заглавными буквами и без знаков препинания, а Whisper пишет обычным текстом, и потому *He* против *HE* или *dinner,* против *DINNER* считается ошибкой.

Whisper учился на расшифровках всех стилей, какие есть в интернете, и угадывать правила одного набора данных не обязан. Поэтому авторы перед подсчётом нормализуют оба текста: все буквы делают строчными, знаки препинания убирают, *Mr.* превращают в *mister*, *won't* в *will not*, британское написание в американское, а числа записывают цифрами.

Правила для английского прилагаются к токенизатору. Для остальных языков там есть вариант попроще, который переводит всё в строчные буквы и убирает пунктуацию и значки. Для русского мы вдобавок заменим в обоих текстах *ё* на *е*, потому что один и тот же звук пишут то так, то этак.

```python
def normalize_en(text):
    return tok.normalize(text)  # Whisper's English normaliser


def normalize_ru(text):
    return tok.basic_normalize(text).replace("ё", "е")


NORMALIZE = {"en": normalize_en, "ru": normalize_ru}
ref, hyp = normalize_en(example["text"]), normalize_en(hyp)
print("reference: ", ref)
print("whisper:   ", hyp)
print(f"WER normalised: {100 * wer([ref], [hyp]):.1f}%")
for kind, r, h in align(ref, hyp):
    if kind != "=":
        print(f"  {kind}: {r or '—'} → {h or '—'}")
```

<pre class="tfs-printed" markdown="0"><code>reference:  he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick peppered flour fattened sauce
whisper:    he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick peppered flour fat and sauce
WER normalised: 7.1%
  I: — → fat
  S: fattened → and</code></pre>

Остались две ошибки, и обе настоящие. Вместо подливки, загущённой мукой (*flour fattened sauce*), tiny услышала мучной жир и подливку (*flour fat and sauce*). Это одна замена и одна вставка, 2 ошибки на 28 слов эталона, то есть 7,1 %.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Доля ошибочных слов ничего не значит, пока не сказано, как нормализовали текст. Одна и та же расшифровка получает 100 % или 7,1 % в зависимости от того, считать ли заглавные буквы и запятые, и статьи, где нормализуют по-разному, сравнивать нельзя. По наблюдениям авторов Whisper, на некоторых наборах из-за одних таких мелочей WER меняется вплоть до двух раз.
</div>

Теперь устроим экзамен четырём размерам Whisper на наших 200 английских и 200 русских записях. Модели tiny, base и small взяты из первого выпуска 2022 года. Large-v3-turbo вышла в 2024 году: это большая модель, у которой от 32 блоков декодера оставили 4.

Tiny считает в float32, остальные в float16, как их запускает на видеокарте и код OpenAI. Декодирование жадное, оно стоит по умолчанию и в библиотеке, и в `transcribe()` от OpenAI. Заодно измерим у каждой модели время одного прохода энкодера и одного шага декодера, на нашем примере и без батча, как шёл бы одиночный запрос.

```python
MODELS = {
    "tiny": TINY,
    "base": "openai/whisper-base",
    "small": SMALL,
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}
PAPER = {
    "tiny": (7.6, 31.1),
    "base": (5.0, 20.5),
    "small": (3.4, 11.4),
}  # greedy, en / ru
SETS = {"en": english, "ru": russian}


def load(repo):
    proc = WhisperProcessor.from_pretrained(repo)
    model = WhisperForConditionalGeneration.from_pretrained(repo, dtype=HALF)
    return model.to(device).eval(), proc


def transcribe(model, proc, items, language, batch=16, **options):
    texts = []
    for i in range(0, len(items), batch):
        features = features_of(items[i : i + batch], proc, model.dtype)
        out = model.generate(features, language=language, task="transcribe", **options)
        texts += proc.tokenizer.batch_decode(out, skip_special_tokens=True)
    return texts


def now():
    if device == "cuda":
        torch.cuda.synchronize()  # wait for the GPU to finish before reading the clock
    return time.perf_counter()


def latency(model, proc):
    """Milliseconds for one encoder pass and for one decoder step, batch of one."""
    features = features_of([example], proc, model.dtype)
    model.generate(features, language="en", task="transcribe")  # warm-up
    start = now()
    model.model.encoder(features)
    encoder = now() - start
    start = now()
    out = model.generate(features, language="en", task="transcribe")
    total = now() - start
    return 1000 * encoder, 1000 * (total - encoder) / out.shape[-1]


accuracy, speed, outputs = [], [], {}
for name in ["tiny", "base"] if SMOKE else list(MODELS):
    if name == "tiny":
        model, proc = tiny, processor
    elif name == "small":
        model, proc = small, small_processor
    else:
        model, proc = load(MODELS[name])
    size = sum(p.numel() for p in model.parameters()) / 1e6
    row = {"model": name, "parameters, M": size}
    clock = {"model": name}
    for lang, items in SETS.items():
        start = now()
        hyps = outputs[name, lang] = transcribe(model, proc, items, lang)
        seconds = now() - start
        refs = [NORMALIZE[lang](x["text"]) for x in items]
        row[f"WER {lang}, %"] = 100 * wer(refs, [NORMALIZE[lang](h) for h in hyps])
        row[f"paper {lang}, %"] = PAPER.get(name, (math.nan, math.nan))[lang == "ru"]
        clock[f"{lang}: seconds for {len(items)} clips"] = seconds
    clock["encoder pass, ms"], clock["decoder step, ms"] = latency(model, proc)
    accuracy.append(row)
    speed.append(clock)
    if name not in ("tiny", "small"):
        del model
        torch.cuda.empty_cache()
accuracy, speed = pd.DataFrame(accuracy), pd.DataFrame(speed)
display(table(accuracy, digits=1))
display(table(speed, digits=1))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters, M</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">WER en, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">paper en, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">WER ru, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">paper ru, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">base</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">241.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large-v3-turbo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">808.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">en: seconds for 200 clips</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ru: seconds for 200 clips</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">encoder pass, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">decoder step, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">base</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large-v3-turbo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">173.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.7</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(7, 3.6))
for lang, color, label in (
    ("en", COLORS["enc"], "English, LibriSpeech"),
    ("ru", COLORS["dec"], "Russian, FLEURS"),
):
    ax.plot(
        accuracy["parameters, M"],
        accuracy[f"WER {lang}, %"],
        "o-",
        color=color,
        lw=2,
        ms=7,
        label=label,
    )
for _, r in accuracy.iterrows():  # model names once, above the upper line
    ax.annotate(
        r["model"],
        (r["parameters, M"], r["WER ru, %"]),
        textcoords="offset points",
        xytext=(0, 9),
        ha="center",
        fontsize=9,
        color=COLORS["muted"],
    )
ax.set_xscale("log")
ax.margins(x=0.12)  # room for the last name
ax.set_xticks(
    accuracy["parameters, M"], [f"{v:,.0f}" for v in accuracy["parameters, M"]]
)
ax.minorticks_off()
ax.set_xlabel("parameters, millions (log scale)")
ax.set_ylabel("word error rate, %")
ax.set_ylim(0, None)
ax.legend(frameon=False)
ax.set_title("Word error rate by model size, greedy decoding")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-08.png" alt="Чем больше модель, тем меньше ошибок, и на русском это заметнее. Слева направо растёт число параметров, 38, 73, 242 и 809 млн, снизу вверх доля ошибочных слов. На русском она падает с 35 % у tiny до 3,8 % у large-v3-turbo, на английском с 6,7 до 2,0 %" loading="lazy">

На английском три первые модели расходятся со статьёй меньше чем на пункт. Там считали по всем 2620 фразам test-clean, а на двухстах фразах доля ошибок примерно настолько и гуляет.

Русский всем моделям даётся труднее, но с размером разрыв сужается. Tiny промахивается больше чем в трети слов, каждая ступень вверх убирает от трети до двух третей оставшихся ошибок, и у turbo их 3,8 %.

По-русски tiny у нас на четыре пункта хуже, чем в статье. Как именно декодировали для многоязычных таблиц, там не сказано, но столбец английского FLEURS в них совпадает с таблицей для лучевого поиска, а лучевой поиск сильнее всего выручает слабую модель.

Что выгадали в turbo, видно по таблице времени. Энкодер, 32 блока шириной 1280, тратит на окно 173 мс, в девять раз больше, чем у small.

Зато шаг декодера занимает 6,7 мс, примерно вдвое меньше, чем у small, и почти столько же, сколько у tiny. Когда токены идут по одному, время на видеокарте зависит от числа блоков, стоящих друг за другом, сильнее, чем от их ширины, а блоков в декодере turbo четыре.

На окно в 30 секунд английской речи нужно около ста шагов декодера, так что после 0,17 с на энкодер turbo тратит на декодирование около 0,7 с. А с 32 блоками декодера, как у large-v3, каждый такой шаг проходил бы в восемь раз больше блоков.

Энкодер tiny медленнее энкодера base только потому, что tiny считает здесь в float32, а такие вычисления тензорные ядра T4 не ускоряют.

За разрывом между языками стоит состав обучающих данных. Из 680 000 часов 438 218 приходится на английскую речь с английскими расшифровками, а 9761 на русскую. Если не считать английского, русский идёт четвёртым, после китайского, немецкого и испанского. Авторы статьи обнаружили, что при сравнении языков доля ошибок падает вдвое с каждым шестнадцатикратным увеличением обучающих данных. Острее всего нехватку чувствует маленькая модель.

По оставшимся ошибкам лучшей модели хорошо видно, что именно считает эта мера. Вот русские записи, где их набралось больше всего:

```python
best = accuracy.iloc[-1]["model"]
worst = []
for item, hyp in zip(russian, outputs[best, "ru"]):
    ops = align(normalize_ru(item["text"]), normalize_ru(hyp))
    errors = sum(kind != "=" for kind, _, _ in ops)
    worst.append(
        {
            "errors": errors,
            "reference": normalize_ru(item["text"]),
            best: normalize_ru(hyp),
        }
    )
display(table(pd.DataFrame(worst).sort_values("errors", ascending=False).head(6)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">errors</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">large-v3-turbo</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">доктора малар баласубраманиан 29 лет нашли в блю эше штат огайо пригороде примерно в 15 милях к северу от цинциннати он лежал на земле рядом с дорогой в футболке и нижнем белье и по видимому в состоянии сильного наркотического опьянения</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> доктора малар баласу браманиан 29 лет нашли в блюэше штат огайо пригороде примерно в 15 милях к северу от сан ценнати он лежал на земле рядом с дорогой футболкой и нижним белье и по видимому в состоянии сильного наркотического объединения </td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">сундарбан это крупнейший пояс прибрежных мангровых зарослей простирающийся от берега на 80 км 50 миль вглубь континента в бангладеше и индии</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> сундарбан это крупнейший пояс прибрежных мангровых зарослей простирающийся от берега на 80 км вглубь континентов бангладеша и индии </td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">хотя никто не знает наверняка кто его написал известно что в начале своего существования этот большой пергаментный документ размером 293 4 на 241 2 дюйма был свернут для более удобного хранения</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> хотя никто не знает наверняка кто его написал известно что в начале своего существования этот большой пергаментный документ размером 29 75 на 24 1 дюйма был свернут для более удобного хранения </td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">вы можете по гома на бода бода мототакси обычная местная цена 500 конголезских франков за короткую поездку</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> вы можете по гомо на бодобода мототакси обычная местная цена 500 конголесских франков за короткую поездку </td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">чтобыу видеть самые живописные места гонконга следует покинуть остров и направиться на побережье полуострова цзюлун что находится напротив</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> чтобы увидеть самые живописные места гонконга следует покинуть остров и направиться на побережье полуострова тсю лун что находится напротив </td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">в 1990 году он был добавлен в список всемирного наследия находящегося под угрозой из за опасности со стороны песков пустыни</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"> в 1990 году он был добавлен в список всемирного наследия находящегося под угрозой из за опасностей со стороны песка в пустыне </td></tr></tbody></table></div>

В худшей записи turbo сделала десять ошибок, и по ним можно судить, что остаётся на таком уровне. Имя разбито надвое (*Баласубраманиан* стал *баласу браманиан*), вместо *Цинциннати* послышалось *сан ценнати*, а *Блю-Эш* записан одним словом. И есть один настоящий перл: из *наркотического опьянения* вышло *наркотическое объединение*.

Дальше по списку ошибки едва ли заслуживают этого имени. В эталоне остались *50 миль*, которые в исходном тексте стояли в скобках, а turbo их опустила. Нормализация превратила эталонные *29¾ на 24½* в *293 4 на 241 2*. В самом эталоне сидит опечатка, *чтобыу*. А *Цзюлун* и *тсю лун* — два написания одного и того же полуострова, известного ещё как Коулун.

Когда счёт идёт на несколько процентов, доля ошибочных слов измеряет эталоны и нормализацию почти в той же мере, что и саму модель.

Те же запуски расскажут и о том, сколько токенов пишет декодер на секунду речи.

```python
for lang, items in SETS.items():
    tokens = sum(
        len(tok(h, add_special_tokens=False).input_ids) for h in outputs["tiny", lang]
    )
    seconds = sum(len(x["audio"]) for x in items) / SR
    words = sum(len(h.split()) for h in outputs["tiny", lang])
    print(
        f"{lang}: {tokens / seconds:.1f} tokens per second of speech,",
        f"{tokens / words:.2f} per word",
    )
```

<pre class="tfs-printed" markdown="0"><code>en: 3.3 tokens per second of speech, 1.24 per word
ru: 4.1 tokens per second of speech, 2.41 per word</code></pre>

Английскому нужно 3,3 токена на секунду речи и 1,24 на слово, русскому 4,1 на секунду и 2,41 на слово. Словарь здесь той же величины, что у GPT-2, а обслуживает 99 языков, поэтому на русское слово идёт примерно вдвое больше кусочков, чем на английское.

Декодер запускается по разу на токен, и секунда русской речи обходится ему на четверть дороже. Да и угадать в каждом слове нужно больше кусочков.

## 7. Как слушать дольше 30 секунд
{: id="7-recordings-longer-than-30-seconds"}

Whisper слышит по 30 секунд за раз, а лекция длится час, поэтому длинную запись приходится резать. Проще всего разрезать её через каждые 30 секунд и расшифровать куски по отдельности.

Но тогда разрез нет-нет да и придётся на середину слова. Половинки достанутся разным окнам, а каждое окно начинает, понятия не имея о том, что было раньше.

Функция `transcribe()` самого Whisper идёт по записи *последовательно*. Она декодирует окно с метками времени. Если у последнего фрагмента нет закрывающей метки, значит, речь вышла за конец окна. Тогда следующее окно начинается с последней метки, а недосказанные слова модель слышит ещё раз, уже целиком.

Текст предыдущего окна попадает в промпт после токена `<|startofprev|>`, не больше 223 токенов, чтобы имена и написание слов не менялись от окна к окну. И каждое окно проверяют: если его текст слишком однообразен или слишком маловероятен, окно декодируют заново при более высокой температуре.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/longform-light.png" width="760" alt="Длинную запись Whisper читает окнами по 30 секунд. Следующее окно начинается там, где закончился последний целый фрагмент предыдущего, а прежний текст идёт в промпт. Сначала окно декодируют жадно, при температуре 0. Если выход зациклился (степень сжатия выше 2,4) или маловероятен (средний логарифм вероятности ниже −1), окно декодируют снова при температуре повыше, вплоть до 1. Окно, где вероятность отсутствия речи выше 0,6, а текст маловероятен, считают тишиной" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/longform-dark.png" width="760" alt="Длинную запись Whisper читает окнами по 30 секунд. Следующее окно начинается там, где закончился последний целый фрагмент предыдущего, а прежний текст идёт в промпт. Сначала окно декодируют жадно, при температуре 0. Если выход зациклился (степень сжатия выше 2,4) или маловероятен (средний логарифм вероятности ниже −1), окно декодируют снова при температуре повыше, вплоть до 1. Окно, где вероятность отсутствия речи выше 0,6, а текст маловероятен, считают тишиной" loading="lazy">

*Однообразие* измеряют сжатием. Зациклившийся декодер твердит одну и ту же фразу, а такой текст прекрасно сжимается. Код OpenAI сжимает текст в UTF-8 с помощью zlib и бракует окно, если текст ужался больше чем в 2,4 раза.

*Маловероятным* текст считают, когда средний логарифм вероятности на токен ниже −1. Температуры пробуют по порядку: 0; 0,2; 0,4 и так далее до 1. Выше 0,5 предыдущий текст в промпт уже не кладут.

Окно, где вероятность отсутствия речи выше 0,6, а текст маловероятен, отбрасывают как тишину. В испытаниях из статьи, на длинных записях из семи наборов, лучевой поиск и эти правила вместе снизили среднюю долю ошибок с 11,0 % у простого жадного декодирования до 10,0 %.

```python
def compression_ratio(text):
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data))


normal = " ".join(outputs["tiny", "en"][:3])
stuck = "and the stew was hot, " * 12
print(f"three ordinary transcripts: {compression_ratio(normal):.2f}")
print(f"a decoder stuck in a loop:  {compression_ratio(stuck):.2f}")
```

<pre class="tfs-printed" markdown="0"><code>three ordinary transcripts: 1.58
a decoder stuck in a loop:  8.00</code></pre>

Три обычные расшифровки сжались в 1,58 раза, а текст зациклившегося декодера в 8 раз. Библиотека следует тому же рецепту внутри своей функции `generate`, но с одним отличием, о котором надо знать. Вместо текста она сжимает номера токенов, по два байта на токен, поэтому и порог у неё 1,35 вместо 2,4.

Чтобы проверить рецепт, нужны длинные записи с точными расшифровками. На наше счастье, фразы LibriSpeech нарезаны подряд из глав аудиокниг. Склеим первые фразы главы, пока не наберётся около двух минут, и получим длинную запись, текст которой мы знаем.

Каждую расшифруем четырьмя способами: разрезав вслепую через 30 секунд, без меток времени и с ними; последовательно, с окнами, которые сдвигаются к последней метке; и последовательно, но ещё с предыдущим текстом в промпте и с повторными попытками. Помимо доли ошибок посчитаем, сколько слов пропало и сколько добавилось.

```python
libri["chapter"] = libri.id.str.rsplit("-", n=1).str[0]
recordings = []
for _, group in libri.sort_values("id").groupby("chapter"):
    pieces, texts = [], []
    for r in group.itertuples():
        pieces.append(read_audio(r.audio["bytes"]))
        texts.append(r.text)
        if sum(map(len, pieces)) >= 120 * SR:
            break
    if sum(map(len, pieces)) >= 90 * SR:
        recordings.append(dict(audio=np.concatenate(pieces), text=" ".join(texts)))
    if len(recordings) == (1 if SMOKE else 12):
        break
minutes = [len(r["audio"]) / SR / 60 for r in recordings]
print(
    f"{len(recordings)} recordings of {min(minutes):.1f} to {max(minutes):.1f} minutes"
)


def cut_blindly(model, proc, audio, stamps=False):
    pieces = [dict(audio=audio[i : i + 30 * SR]) for i in range(0, len(audio), 30 * SR)]
    return " ".join(transcribe(model, proc, pieces, "en", return_timestamps=stamps))


def sequential(model, proc, audio, recipe=False):
    inputs = proc.feature_extractor(
        audio,
        sampling_rate=SR,
        return_tensors="pt",
        truncation=False,
        padding="longest",
        return_attention_mask=True,
    )
    extra = (
        dict(
            condition_on_prev_tokens=True,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            compression_ratio_threshold=1.35,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        if recipe
        else {}
    )
    out = model.generate(
        inputs.input_features.to(device, model.dtype),
        attention_mask=inputs.attention_mask.to(device),
        language="en",
        task="transcribe",
        return_timestamps=True,
        **extra,
    )
    return proc.tokenizer.batch_decode(out, skip_special_tokens=True)[0]


METHODS = {
    "cut every 30 s": cut_blindly,
    "cut every 30 s, timestamps": lambda m, p, a: cut_blindly(m, p, a, stamps=True),
    "sequential windows": sequential,
    "sequential + prompt + fallback": lambda m, p, a: sequential(m, p, a, recipe=True),
}
rows, long_outputs = [], {}
refs = [normalize_en(r["text"]) for r in recordings]
for name, model, proc in (("tiny", tiny, processor), ("small", small, small_processor)):
    for method, run in METHODS.items():
        torch.manual_seed(SEED)  # the fallback samples
        start = now()
        hyps = [normalize_en(run(model, proc, r["audio"])) for r in recordings]
        seconds = now() - start
        long_outputs[name, method] = hyps
        kinds = Counter(op[0] for r, h in zip(refs, hyps) for op in align(r, h))
        rows.append(
            {
                "model": name,
                "method": method,
                "WER, %": 100 * wer(refs, hyps),
                "words dropped": kinds["D"],
                "words added": kinds["I"],
                "seconds": seconds,
            }
        )
display(table(pd.DataFrame(rows), digits=2))
```

<pre class="tfs-printed" markdown="0"><code>12 recordings of 1.6 to 2.2 minutes</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">WER, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">words dropped</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">words added</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cut every 30 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">354</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">392</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.78</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cut every 30 s, timestamps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sequential windows</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sequential + prompt + fallback</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cut every 30 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">655</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.57</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cut every 30 s, timestamps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sequential windows</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sequential + prompt + fallback</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.21</td></tr></tbody></table></div>

Удивляет первая строка у каждой модели. Если резать вслепую и декодировать без меток времени, small делает 17,5 % ошибок на записях, которые в остальных случаях расшифровывает с 2–3 %. Почти все эти ошибки — пропущенные слова, их 655. Tiny и теряет, и выдумывает: 354 слова пропали, 392 добавились. Те же куски, декодированные с метками, дают 2,9 % у small и 6,8 % у tiny.

Слова, разрезанные на границах, обходятся куда дешевле. Когда окна сдвигаются к последней метке, small спускается с 2,9 % до 1,8 %, а tiny с 6,8 % до 5,8 %. Промпт и повторные попытки на чистых аудиокнигах прибавляют мало: у small вместо 1,8 % становится 1,7 %, а tiny остаётся при своих.

Вот самые длинные отрезки эталона, которые small проглотила, когда читала нарезанные вслепую куски по 30 секунд без меток времени:

```python
def dropped_runs(ref, hyp, shortest=6):
    """Stretches of at least `shortest` reference words that the transcript left out."""
    runs, current = [], []
    for kind, word, _ in align(ref, hyp) + [("=", "", "")]:
        if kind == "D":
            current.append(word)
        elif kind != "I":  # an inserted word doesn't end a run of deletions
            if len(current) >= shortest:
                runs.append(" ".join(current))
            current = []
    return runs


runs = [
    run
    for r, h in zip(refs, long_outputs["small", "cut every 30 s"])
    for run in dropped_runs(r, h)
]
for run in sorted(runs, key=len, reverse=True)[:5]:
    print(f"{len(run.split())} words: {run}")
print(f"{len(runs)} stretches of six words or more in {len(recordings)} recordings")
```

<pre class="tfs-printed" markdown="0"><code>74 words: impelled hester at this time to seek an interview with a personage of so much power and activity in the affairs of the settlement at that epoch of pristine simplicity however matters of even slighter public interest and of far less intrinsic weight than the welfare of hester and her child were strangely mixed up with the deliberations of legislators and acts of state the period was hardly if at all earlier than that
84 words: come come returned hawkeye uncasing his honest countenance the better to assure the wavering confidence of his companion you may see a skin which if it be not as white as one of the gentle ones has no tinge of red to it that the winds of the heaven and the sun have not bestowed now let us to business the young man is in bondage and much i fear his death is decreed i greatly mourn that one so well disposed should die
84 words: we are traveling replied ojo and we stopped at your house just to rest and refresh ourselves the woman seemed thoughtful at one end stood a great fireplace in which a blue log was blazing with a blue flame and over the fire hung 4 kettles in a row all bubbling and steaming at a great rate it takes me several years to make this magic powder but at this moment i am pleased to say it is nearly done you see i am
74 words: well that may be true agreed margolotte but on the contrary a servant with too much brains is sure to become independent and high and mighty and feel above her work she poured into the dish a quantity from each of these bottles i think that will do she continued for the other qualities are not needed in a servant she ran to her husband is side at once and helped him lift the
62 words: well now ennis i declare you have a head and so has my stick on saturday mornings when the sodality met in the chapel to recite the little office his place was a cushioned kneeling desk at the right of the altar from which he led his wing of boys through the responses her eyes seemed to regard him with mild pity
15 stretches of six words or more in 12 recordings</code></pre>

Пропали целые предложения, до 84 слов подряд, а расшифровка об этом молчит и как ни в чём не бывало продолжается с более позднего места. Без меток модель пишет на всё окно один сплошной текст и, когда окно до отказа заполнено речью, порой обрывает его раньше времени.

С метками времени она пишет короткие фрагменты, привязанные каждый к своему времени, и доходит до конца окна. Поэтому `transcribe()` от OpenAI всегда декодирует с метками, а библиотека отказывается принимать звук длиннее 30 секунд, если не указать `return_timestamps=True`.

За аккуратность приходится платить: последовательный способ здесь раза в три-четыре медленнее. Окна зависят друг от друга и декодируются по очереди, а нарезанные вслепую куски уходят одним батчем.

## 8. Титры из тишины
{: id="8-when-nobody-speaks"}

Пора вернуться к опыту из первого абзаца. Возьмём четыре записи по 30 секунд, в которых нет голоса: цифровую тишину, слабое шипение на −60 дБ, как в тихой комнате при выкрученном усилении, громкое шипение на −20 дБ и несколько музыкальных аккордов, которые то включаются, то выключаются.

Каждую дадим трём моделям, и каждой модели трижды. В первый раз скажем, что речь английская, во второй, что она русская, а в третий предоставим модели определить язык самой. Декодировать будем так же, как `transcribe()`, с метками времени.

```python
rng = np.random.default_rng(SEED)
t = np.arange(30 * SR) / SR
hiss = rng.standard_normal(30 * SR).astype(np.float32)
chords = sum(
    0.08 * np.sin(2 * np.pi * f * t) * (np.sin(2 * np.pi * 0.2 * t + k) > 0)
    for k, f in enumerate([262, 330, 392, 523])
).astype(np.float32)
CLIPS = {
    "digital silence": np.zeros(30 * SR, dtype=np.float32),
    "faint hiss, −60 dB": 10 ** (-60 / 20) * hiss,  # root mean square 0.001
    "loud hiss, −20 dB": 10 ** (-20 / 20) * hiss,
    "chords": chords,
}
for name in ("loud hiss, −20 dB", "chords"):
    values = log_mel(CLIPS[name]).numpy()
    display(
        audio_spectrogram(
            CLIPS[name],
            SR,
            values,
            title=name,
            vmin=values.min(),
            vmax=values.max(),
            alt=f"Log-mel spectrogram and sound of {name}",
        )
    )
```

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="30.000"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/ru/output-09.png" loading="lazy" alt="Логарифмическая мел-спектрограмма и звук громкого шипения, −20 дБ" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-09.mp3"></audio></figure>

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="30.000"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/ru/output-10.png" loading="lazy" alt="Логарифмическая мел-спектрограмма и звук аккордов" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-10.mp3"></audio></figure>

Для каждого выхода посчитаем и те два числа, по которым `transcribe()` решает, была ли в окне речь: вероятность токена `<|nocaptions|>` сразу после *начала расшифровки* и средний логарифм вероятности написанных токенов, включая завершающий. По правилу OpenAI окно отбрасывают, только если первое число выше 0,6 *и* второе ниже −1. В таблице такие выходы помечены словом *skipped*.

```python
def special(proc, *names):
    vocab = proc.tokenizer.get_vocab()
    return next(vocab[n] for n in names if n in vocab)


def detect_language(model, features):
    """The language token the model finds most likely right after <|startoftranscript|>."""
    langs = model.generation_config.lang_to_id
    ids = torch.tensor(list(langs.values()), device=device)
    return list(langs)[int(first_step(model, features)[0, ids].argmax())][2:-2]


def listen_for_speech(model, proc, audio, language=None):
    """Decode as transcribe() does: language, text, no-speech probability, mean log-prob."""
    features = features_of([dict(audio=audio)], proc, model.dtype)
    language = language or detect_language(model, features)
    out = model.generate(  # at most 224 new tokens, as transcribe() allows
        features,
        language=language,
        task="transcribe",
        return_timestamps=True,
        max_new_tokens=224,
    )
    prompt = [SOT, special(proc, f"<|{language}|>"), special(proc, "<|transcribe|>")]
    tokens = [x for x in out[0].tolist() if x not in prompt and x != EOT]
    tokens = tokens[: model.config.max_target_positions - len(prompt) - 1]
    ids = torch.tensor([prompt + tokens + [EOT]], device=device)
    logits = model(input_features=features, decoder_input_ids=ids).logits[0].float()
    no_speech = logits[0].softmax(-1)[special(proc, "<|nocaptions|>", "<|nospeech|>")]
    # the scores at each place predict the next token
    logp = logits.log_softmax(-1)[len(prompt) - 1 : -1]
    chosen = logp.gather(1, ids[0, len(prompt) :, None])
    text = proc.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return language, text, float(no_speech), float(chosen.mean())


LISTENERS = {"tiny": (tiny, processor), "small": (small, small_processor)}
if not SMOKE:
    LISTENERS["large-v3-turbo"] = load(MODELS["large-v3-turbo"])
heard, outputs_table = [], []
for clip, audio in CLIPS.items():
    for language in ("en", "ru", None):
        row = {"recording": clip, "language": language or "detected"}
        for name, (model, proc) in LISTENERS.items():
            used, text, no_speech, logprob = listen_for_speech(
                model, proc, audio, language
            )
            skipped = no_speech > 0.6 and logprob < -1
            heard.append(
                dict(
                    model=name,
                    clip=clip,
                    language=used,
                    text=text,
                    no_speech=no_speech,
                    logprob=logprob,
                    skipped=skipped,
                )
            )
            shown = f"[{used}] " if language is None else ""
            short = text if len(text) <= 140 else text[:140] + "…"  # loops run on
            row[name] = ("(skipped) " if skipped else "") + shown + (short or "—")
        outputs_table.append(row)
display(table(pd.DataFrame(outputs_table)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">recording</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">language</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tiny</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">small</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">large-v3-turbo</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">digital silence</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">digital silence</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Редактор субтитров А.Синецкая Корректор А.Сухиашвили</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Редактор субтитров А.Семкин Корректор А.Егорова</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Продолжение следует...</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">digital silence</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">detected</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) [en] you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[en] you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[en] Thank you.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">faint hiss, −60 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) .</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">faint hiss, −60 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) Слышь, что я не знаю, что я не знаю. Я не знаю, что я не знаю. Я не знаю, что я не знаю. Я не знаю, что я не знаю. Я не знаю, что я не знаю.…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) Смешно.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Продолжение следует...</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">faint hiss, −60 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">detected</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[nn] I&#x27;m going to do a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[cy] Yn ymwneud yw&#x27;r llwyddiad, yw&#x27;r llwyddiad yn ymwneud yw&#x27;r llwyddiad. Yn ymwneud yw&#x27;r llwyddiad, yw&#x27;r llwyddiad yn ymwneud yw&#x27;r llwyddiad. Yn…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[en] Thank you.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">loud hiss, −20 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) you</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) .</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">so</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">loud hiss, −20 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ДИНАМИЧНАЯ МУЗЫКА</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) Смешка.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Субтитры сделал DimaTorzok</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">loud hiss, −20 dB</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">detected</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) [nn] 1.5mm diapot</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[nn] වවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවව</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[en] so</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chords</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) .</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) I&#x27;m not sure what I&#x27;m doing here.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chords</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) ДИНАМИЧНАЯ МУЗЫКА</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Попадаем в панели. Попадаем в панели. Попадаем в панели. Попадаем в панели. Попадаем в панели. Попадаем в панели. Попадаем в панели. Попадае…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Продолжение следует...</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chords</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">detected</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(skipped) [en] .</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[jw] වවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවවව</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[en] Thank you.</td></tr></tbody></table></div>

Все 36 запусков что-нибудь да написали, хотя голоса нет ни в одной записи. По-английски обычно выходит коротко и с виду безобидно: *you*, точка, *Thank you.*, *so*.

Скажите, что речь русская, и на цифровой тишине tiny и small выдадут титры редактора субтитров и корректора, которых в записи никто не называл. Шаблон у обеих моделей один, фамилии разные. Turbo обещает *Продолжение следует…*, а под громким шипением подписывается: *Субтитры сделал DimaTorzok*.

Когда язык приходится определять самим, tiny и small слышат в шуме нюнорск (один из двух литературных норвежских языков), валлийский и яванский и почти каждый раз заполняют окно бесконечным повтором. Turbo останавливается на английском и чаще всего благодарит нас.

Фразы эти не случайны, а две, которые пишет turbo, хорошо известны. Те, кто расшифровывает с помощью Whisper длинные записи, коллекционируют их не первый год. В коллекции есть *Thank you for watching*, *Subtitles by the Amara.org community* на дюжине языков и немецкое *Untertitel im Auftrag des ZDF*. Русский её отдел составляют *Продолжение следует…*, *Субтитры сделал DimaTorzok* и *Редактор субтитров … Корректор …* с разными именами<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

Всё это титры и прощания из субтитров и роликов, текст, который стоит на экране, когда фильм или клип уже затихает.

Откуда взялись записи, OpenAI не рассказывала никогда и упомянула лишь «звук в паре с расшифровками из интернета», так что объяснение это принадлежит сообществу. Но оно сходится: модель усвоила, что отрезок без голоса часто сопровождается ровно таким текстом.

В карточке модели OpenAI называет причину более общую. Декодер знает язык и потому, расшифровывая звук, заодно предсказывает правдоподобный текст. Когда звук ничего ему не даёт, остаётся одно правдоподобие.

Вот оба числа для всех выходов из таблицы, а рядом для сравнения настоящая речь, двадцать записей LibriSpeech:

```python
speech = []
for name, (model, proc) in LISTENERS.items():
    for item in english[:20]:
        _, _, no_speech, logprob = listen_for_speech(model, proc, item["audio"], "en")
        speech.append(dict(model=name, no_speech=no_speech, logprob=logprob))
heard, speech = pd.DataFrame(heard), pd.DataFrame(speech)

fig, axes = plt.subplots(
    1, len(LISTENERS), figsize=(4.2 * len(LISTENERS), 3.6), sharey=True
)
low = min(-2.5, heard.logprob.min() - 0.2)
for ax, name in zip(np.atleast_1d(axes), LISTENERS):
    # transcribe() skips a window only in the lower right: no speech expected, text unsure
    ax.fill_between([0.6, 1], low, -1, color=COLORS["dec"], alpha=0.08, lw=0)
    ax.axvline(0.6, color=COLORS["dec"], lw=1, ls="--")
    ax.axhline(-1, color=COLORS["dec"], lw=1, ls="--")
    s = speech[speech.model == name]
    ax.scatter(s.no_speech, s.logprob, s=22, color=COLORS["enc"], label="speech")
    h = heard[heard.model == name]
    ax.scatter(
        h.no_speech,
        h.logprob,
        s=40,
        marker="D",
        color=COLORS["dec"],
        label="no speech",
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xlim(0, 1)
    ax.set_title(name)
    ax.set_xlabel("no-speech probability")
ax.set_ylim(low, 0.05)
np.atleast_1d(axes)[0].set_ylabel("mean log-probability of the text")
np.atleast_1d(axes)[0].legend(frameon=False, loc="lower left")
plt.tight_layout()
plt.show()
counts = heard.groupby("model").agg(
    outputs=("text", lambda s: (s != "").sum()),
    skipped=("skipped", "sum"),
    recordings=("text", "size"),
)
display(table(counts.reset_index()))
```

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-11.png" alt="По вероятности отсутствия речи tiny и small отличают шум от голоса, а turbo нет. Слева направо растёт эта вероятность, снизу вверх средний логарифм вероятности текста. Бирюзовые точки показывают настоящую речь, а красные ромбы записи без речи. Правило отбрасывает только то, что попало в закрашенный правый нижний угол: у tiny и small там часть ромбов, у turbo ни одного" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">outputs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">skipped</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recordings</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large-v3-turbo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr></tbody></table></div>

У tiny и small эти два числа хорошо отделяют речь от шума. Настоящая речь сидит вверху слева, а у каждой записи без голоса вероятность отсутствия речи выше 0,8. Но правило требует ещё и того, чтобы текст был маловероятным, а складные галлюцинации как раз вероятны. Титры редакторов, *you* у small и почти все повторы лежат выше −1 (начавшись, повтор становится очень вероятным), и правило их оставляет.

Оно отбрасывает 9 выходов из 12 у tiny и 5 у small. С turbo история другая. Вероятность отсутствия речи у неё всегда близка к нулю, говорит в записи кто-нибудь или нет, поэтому правило не срабатывает ни разу и все двенадцать выходов остаются.

В заметках о выпуске сказано только, что turbo дообучали на данных для расшифровки. Какой бы ни была причина, у этой модели вероятность отсутствия речи не говорит ни о чём, и толку от правила, которое на ней построено, столько же.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Вероятность отсутствия речи не заменит отдельного детектора. `transcribe()` отбрасывает окно, только когда эта вероятность высока *и* текст маловероятен, поэтому галлюцинация, в которой модель уверена, попадает прямо в расшифровку. Ставьте перед Whisper детектор речевой активности (VAD) или проверяйте, что он написал там, где речи не было.
</div>

Исследователи проделали то же самое с размахом. Бараньский с соавторами (Barański) взяли 301 317 записей без речи из AudioSet, MUSAN, UrbanSound8K, FSD50K и синтетического шума, прогнали их через large-v3 и в 40,3 % случаев получили текст. Каждый четвёртый из этих текстов гласил *thank you*, а более широкий луч делал только хуже<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., &amp; Kowalczyk, K. (2025). Investigation of Whisper ASR hallucinations induced by non-speech audio. ICASSP 2025.">7</a>]</sup>.

На городских звуках из UrbanSound8K large-v3 написала что-нибудь для 99,97 % записей. Авторы другой работы выяснили, что виноваты в этом большей частью три из двадцати голов самовнимания в декодере, и дообучили на записях без речи только их. Галлюцинаций стало меньше более чем на 80 %, а доля ошибок на LibriSpeech почти не изменилась<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Wang, Y., Alhmoud, A., Alsahly, S., Alqurishi, M., &amp; Ravanelli, M. (2025). Calm-Whisper: reduce Whisper hallucination on non-speech by calming crazy heads down. Interspeech 2025.">8</a>]</sup>.

Опаснее всего такие выдумки на настоящей речи. Когда через API OpenAI расшифровали короткие записи людей с афазией (нарушением речи после поражения мозга) и без неё, выдуманные предложения нашлись примерно в 1,4 % расшифровок. Вредными из них были 38 %: придуманное насилие, ложные сведения о людях или слова, сказанные будто бы кем-то авторитетным, например сочинённая благодарность или ссылка<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., &amp; Sloane, M. (2024). Careless Whisper: speech-to-text hallucination harms. FAccT 2024.">9</a>]</sup>.

Лечат Whisper снаружи, не трогая саму модель. WhisperX режет звук с помощью детектора речевой активности и отдаёт Whisper только куски с речью<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Bain, M., Huh, J., Han, T., &amp; Zisserman, A. (2023). WhisperX: time-accurate speech transcription of long-form audio. Interspeech 2023.">10</a>]</sup>. В faster-whisper встроен детектор Silero. А в `transcribe()` от OpenAI появилась настройка `hallucination_silence_threshold`, которая перескакивает через тихие отрезки вокруг слов, похожих на галлюцинацию, но лишь когда включены метки времени для слов.

## 9. Когда сказано каждое слово
{: id="9-when-each-word-was-said"}

Метки времени привязывают текст к записи с точностью до 20 мс, но между двумя метками обычно умещается целое предложение или его часть.

Чтобы узнать время каждого слова, код Whisper берёт то, что модель и так вычисляет, перекрёстное внимание. Когда декодер предсказывает слово, некоторые его головы смотрят на тот отрезок звука, где оно прозвучало.

Так ведут себя не все головы. OpenAI выбрала для каждой модели несколько таких, чьё внимание идёт вслед за речью, и приложила их список под названием *alignment heads*, головы выравнивания. У whisper-tiny их шесть, одна в третьем блоке декодера и пять в четвёртом.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/alignment-light.png" width="760" alt="Время слова узнают по тому, куда в записи смотрит декодер. Несколько голов перекрёстного внимания, головы выравнивания, смотрят на ту часть звука, из которой взялся каждый токен. На таблице, где строки отведены токенам, а столбцы кадрам звука, их внимание складывается в яркую диагональ. Алгоритм DTW находит вдоль неё путь, который никогда не идёт назад, и по этому пути у каждого слова узнают начало и конец" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/alignment-dark.png" width="760" alt="Время слова узнают по тому, куда в записи смотрит декодер. Несколько голов перекрёстного внимания, головы выравнивания, смотрят на ту часть звука, из которой взялся каждый токен. На таблице, где строки отведены токенам, а столбцы кадрам звука, их внимание складывается в яркую диагональ. Алгоритм DTW находит вдоль неё путь, который никогда не идёт назад, и по этому пути у каждого слова узнают начало и конец" loading="lazy">

Прогоним декодер один раз по расшифровке нашего примера и сохраним перекрёстное внимание всех 24 голов. В строке каждой позиции лежит внимание того запроса, который *предсказывает следующий токен*, поэтому нужные нам строки начинаются с `<|notimestamps|>`: по нему предсказывается первое слово.

```python
heads = [tuple(h) for h in gen.alignment_heads]
print("alignment heads (block, head):", heads)
eager = WhisperForConditionalGeneration.from_pretrained(
    TINY, attn_implementation="eager"
)
eager = eager.to(
    device
).eval()  # the default attention kernel doesn't return its weights
features = features_of([example])
text_tokens = greedy(features, PROMPT)[0]
sequence = torch.tensor([PROMPT + text_tokens + [EOT]], device=device)
out = eager(input_features=features, decoder_input_ids=sequence, output_attentions=True)
frames = len(example["audio"]) // 320  # positions that hold the clip, 20 ms each
cross = torch.stack(out.cross_attentions)[:, 0, :, 3:-1, :frames].float().cpu()
print(
    "cross-attention:",
    tuple(cross.shape),
    "(block, head, predicted token, audio position)",
)

fig, axes = plt.subplots(
    cfg.decoder_layers,
    cfg.decoder_attention_heads,
    figsize=(13, 6.5),
    sharex=True,
    sharey=True,
)
for layer in range(cfg.decoder_layers):
    for head in range(cfg.decoder_attention_heads):
        ax = axes[layer, head]
        ax.imshow(
            cross[layer, head], aspect="auto", cmap="magma", interpolation="nearest"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if (layer, head) in heads:
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(COLORS["dec"])
                side.set_linewidth(3)
        if head == 0:
            ax.set_ylabel(f"block {layer + 1}")
        if layer == 0:
            ax.set_title(f"head {head + 1}", fontsize=10)
fig.suptitle(
    "Cross-attention of whisper-tiny's 24 decoder heads: tokens down, time across; "
    "alignment heads framed",
    x=0.01,
    ha="left",
    fontsize=11,
)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>alignment heads (block, head): [(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)]
cross-attention: (4, 6, 39, 521) (block, head, predicted token, audio position)</code></pre>

<img class="tfs-output" src="/assets/posts/arch/14/ru/output-12.png" alt="Шесть обведённых голов выравнивания рисуют чёткую диагональ. На сетке показаны все 24 головы декодера whisper-tiny, четыре блока по шесть; у каждой сверху вниз идут токены, слева направо время. Диагональ видна и у нескольких голов без рамки, а некоторые смотрят в одни и те же места при любом токене" loading="lazy">

Диагональ у шести обведённых голов вышла чёткая: каждый токен текста смотрит на короткий отрезок звука, и чем позже токен, тем позже этот отрезок. Но так умеют и некоторые другие.

Среди голов без рамки есть диагонали ничуть не хуже, и одна из них нашлась уже в первом блоке. А вторая и пятая головы во втором блоке, например, при любом токене упрямо глядят на одни и те же несколько кадров. Список OpenAI хорош, но собрать его можно было и по-другому.

Чтобы превратить внимание во время, код OpenAI проделывает четыре шага, и мы их повторим. Сначала веса каждой головы стандартизуют вдоль токенов, чтобы ценился тот кадр, который выделяется для одного токена, а не для всех сразу. Потом медианный фильтр шириной в семь кадров убирает одиночные всплески, после чего шесть голов усредняют.

Последним за дело берётся алгоритм динамической трансформации временной шкалы (dynamic time warping, DTW). Он ищет путь из левого верхнего угла в правый нижний, который собирает больше всего внимания, но идёт при этом только вправо, вниз или по диагонали. Поэтому слова следуют по порядку, а время никогда не бежит назад. Слово начинается там, где путь впервые входит в строку его первого токена.

```python
def dtw(cost):
    """The cheapest monotonic path through a [tokens, frames] cost matrix."""
    n, m = cost.shape
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0
    step = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (total[i - 1, j - 1], total[i - 1, j], total[i, j - 1])
            step[i, j] = int(np.argmin(options))
            total[i, j] = cost[i - 1, j - 1] + options[step[i, j]]
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        di, dj = [(1, 1), (1, 0), (0, 1)][step[i, j]]
        i, j = i - di, j - dj
    return np.array(path[::-1])


weights = torch.stack([cross[layer, head] for layer, head in heads])
std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
weights = median_filter(((weights - mean) / std).numpy(), size=(1, 1, 7))
matrix = weights.mean(0)  # [predicted token, audio position]
path = dtw(-matrix.astype(np.float64))
enters = np.r_[True, np.diff(path[:, 0]) > 0]  # where the path enters each row
starts = path[enters, 1] / 50  # 50 encoder positions per second

pieces = [tok.decode([t]) for t in text_tokens]
first = [k for k, p in enumerate(pieces) if k == 0 or p.startswith(" ")] + [len(pieces)]
timing = pd.DataFrame(
    [
        {
            "word": "".join(pieces[a:b]).strip(),
            "start, s": starts[a],
            "end, s": starts[b],
        }
        for a, b in zip(first[:-1], first[1:])
    ]
)
display(table(timing.head(16), digits=2))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">start, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">end, s</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hoped</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">there</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">would</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">be</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">stew</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">for</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">dinner,</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">turnips</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.36</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">carrots</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bruised</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">potatoes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fat</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.64</td></tr></tbody></table></div>

Вот усреднённое внимание шести голов вместе со звуком. Каждая строка отведена одному токену. Включите запись, и указатель должен проходить через яркую клетку строки в тот самый миг, когда слово звучит.

```python
labels = [p.strip() or "␣" for p in pieces] + ["<|endoftext|>"]
display(
    audio_spectrogram(
        example["audio"],
        SR,
        matrix,
        labels=labels,
        left=0.12,
        ylabel="",
        cmap="magma",
        figsize=(9, 0.16 * len(labels) + 1.4),
        title="Alignment heads of whisper-tiny, averaged: tokens down, time across",
        alt="Averaged cross-attention of whisper-tiny's alignment heads for the example, "
        "with the audio: a bright diagonal band from the first word to the last",
    )
)
```

<figure class="tfs-audio-spec" markdown="0" data-x0="0.12" data-x1="0.985" data-duration="10.435"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/ru/output-13.png" loading="lazy" alt="Усреднённое перекрёстное внимание голов выравнивания whisper-tiny на нашем примере вместе со звуком: яркая диагональ от первого слова до последнего" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:5.2%;height:87.6%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-13.mp3"></audio></figure>

Время получается приблизительным: такое внимание возникло попутно, при обучении расшифровке, и отмечать границы слов его никто не учил. *He* начинается с 0,00, хотя голос вступает примерно через полсекунды: путь обязан выйти из угла. А *dinner,* тянется до 2,82, потому что строке запятой досталась пауза после слова.

Когда нужны точные границы, например в субтитрах, подогнанных до кадра, WhisperX выравнивает расшифровку заново с помощью отдельного распознавателя фонем. А чтобы искать внутри записи или читать текст вслед за звуком, внимания достаточно, и стоит оно одного лишнего прохода декодера.

## 10. Что стало с Whisper к 2026 году
{: id="10-where-speech-recognition-is-in-2026"}

**Сам Whisper.** В декабре 2022 года вышла large-v2, та же модель, но обучали её в 2,5 раза дольше и с регуляризацией<sup class="cite">[<a href="#ref-6" id="cite-11" data-ref="6" aria-label="Источник 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>. В ноябре 2023 года large-v3 перешла с 80 мел-полос на 128 и получила токен для кантонского языка. Обучалась она на миллионе часов слабо размеченного звука и ещё четырёх миллионах часов, которые разметила large-v2<sup class="cite">[<a href="#ref-6" id="cite-12" data-ref="6" aria-label="Источник 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

В октябре 2024 года в large-v3-turbo декодер сократили с 32 блоков до 4, а дообучали её только на расшифровке, так что переводить она не умеет<sup class="cite">[<a href="#ref-6" id="cite-13" data-ref="6" aria-label="Источник 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

Turbo пошла по стопам Distil-Whisper. Там большой энкодер заморожен, а декодер дистиллирован в два блока, и работает такая модель примерно в шесть раз быстрее, проигрывая в доле ошибок не больше одного пункта<sup class="cite">[<a href="#ref-11" id="cite-14" data-ref="11" aria-label="Источник 11: Gandhi, S., von Platen, P., &amp; Rush, A. M. (2023). Distil-Whisper: robust knowledge distillation via large-scale pseudo labelling. arXiv.">11</a>]</sup>.

На практике Whisper чаще всего запускают без PyTorch. Faster-whisper работает на CTranslate2 с 8-битными весами, whisper.cpp написан на чистом C++ для ноутбуков и телефонов, а WhisperX расшифровывает батчами, с детектором речи и выравниванием слов.

**Кто сменил его наверху.** В таблице лидеров Open ASR Leaderboard на Hugging Face к ноябрю 2026 года собралось 69 моделей. Их сравнивают на английском, по умолчанию в среднем по девяти тестовым наборам, два из которых закрытые. Whisper-large-v3 занимает там 48-е место со средней долей ошибок 8,24 % ([Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), v1.16.0).

Лидеры бывают трёх видов. У первых к энкодеру Conformer, где в каждом блоке есть и свёртка, и внимание, приставлен лёгкий декодер. Так устроены Canary от NVIDIA и Transcribe от Cohere (в работе [Srivastav и др., 2025](https://arxiv.org/abs/2510.06961) такое сочетание оказалось в среднем точнее всех).

Вторые обходятся без большого авторегрессионного декодера. У моделей CTC его нет совсем, а у трансдьюсеров от него осталась маленькая сеть предсказания, которая помнит уже написанные токены. Трансдьюсер Parakeet от NVIDIA за один проход расшифровывает до 24 минут записи и на серверной видеокарте работает в тысячи раз быстрее, чем звучит сама речь.

Третьи — языковые модели, которым добавили слух. Выход звукового энкодера подают большой языковой модели так же, как в уроке 13 подавали картинки. Voxtral от Mistral берёт для этого энкодер Whisper large-v3<sup class="cite">[<a href="#ref-12" id="cite-15" data-ref="12" aria-label="Источник 12: Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025). Voxtral. arXiv.">12</a>]</sup>, и так же устроены Canary-Qwen от NVIDIA, Granite Speech от IBM и Qwen3-ASR.

Впрочем, примерно треть открытых моделей в этой таблице и сегодня ведёт род от энкодера или архитектуры Whisper.

**Потоковое распознавание.** Прежде чем начать, Whisper должен получить всё окно в 30 секунд. Для файлов это годится, для живых субтитров нет. В Moonshine от окна постоянной длины отказались: позиции там вращательные, и дополнять записи не нужно. Вторая её версия смотрит только в пределах скользящего окна и поэтому умеет работать в потоке<sup class="cite">[<a href="#ref-13" id="cite-16" data-ref="13" aria-label="Источник 13: Jeffries, N., King, E., Kudlur, M., Nicholson, G., Wang, J., &amp; Warden, P. (2024). Moonshine: speech recognition for live transcription and voice commands. arXiv.">13</a>, <a href="#ref-14" id="cite-17" data-ref="14" aria-label="Источник 14: Kudlur, M., King, E., Wang, J., &amp; Warden, P. (2026). Moonshine v2: ergodic streaming encoder ASR for latency-critical speech applications. arXiv.">14</a>]</sup>.

Для моделей Kyutai и Voxtral Realtime распознавание — это поток текста, который идёт за звуком с постоянным отставанием<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Источник 15: Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). Streaming sequence-to-sequence learning with delayed streams modeling. arXiv.">15</a>]</sup>.

Сама OpenAI объявила в августе 2026 года, что 26 февраля 2027 года отключит в своём API модель `whisper-1` в пользу более новых моделей расшифровки, архитектуру которых она не публиковала ([журнал изменений OpenAI](https://developers.openai.com/api/docs/changelog)).

**Лицензии и данные.** Код и веса Whisper лежат на GitHub под лицензией MIT, а в карточках на Hugging Face у всех моделей указана Apache 2.0, и только у turbo MIT. Обе лицензии разрешают коммерческое использование.

LibriSpeech и FLEURS распространяются по CC BY 4.0. Common Voice, самый большой многоязычный набор, собранный добровольцами, в октябре 2025 года ушёл с Hugging Face. Теперь он доступен только через Mozilla Data Collective, чтобы можно было удалять записи тех, кто отозвал согласие. С русскими наборами нужна осторожность: у Golos от SberDevices своя лицензия, а Open STT запрещает коммерческое использование.

Паспорт whisper-tiny и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/passport-light.png" width="760" alt="Паспорт whisper-tiny умещается на одной карточке. Модель опубликовала в сентябре 2022 года OpenAI, лицензия MIT на код и веса. Энкодер-декодер, по 4 блока шириной 384 в каждой половине. На входе логарифмическая мел-спектрограмма из 80 полос, 30 секунд звука, 1500 позиций энкодера. На выходе текст в токенах байтового BPE, в словаре 51 865 токенов, позиций не больше 448. Задачи: расшифровка, перевод на английский, определение языка, метки времени. Обучение на 680 000 часов слабо размеченного звука из интернета. Хорош для чистой речи на многих языках. Не годится для речи в потоке, для тишины без детектора речи и для дословных протоколов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/passport-dark.png" width="760" alt="Паспорт whisper-tiny умещается на одной карточке. Модель опубликовала в сентябре 2022 года OpenAI, лицензия MIT на код и веса. Энкодер-декодер, по 4 блока шириной 384 в каждой половине. На входе логарифмическая мел-спектрограмма из 80 полос, 30 секунд звука, 1500 позиций энкодера. На выходе текст в токенах байтового BPE, в словаре 51 865 токенов, позиций не больше 448. Задачи: расшифровка, перевод на английский, определение языка, метки времени. Обучение на 680 000 часов слабо размеченного звука из интернета. Хорош для чистой речи на многих языках. Не годится для речи в потоке, для тишины без детектора речи и для дословных протоколов" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/ru/family-light.png" width="760" alt="Whisper растёт на той ветви, где энкодер работает вместе с декодером. От трансформера 2017 года пошли энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды), энкодер вместе с декодером (T5 и BART, Whisper) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 14, бирюзовым пройденные уроки с 1 по 13" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/ru/family-dark.png" width="760" alt="Whisper растёт на той ветви, где энкодер работает вместе с декодером. От трансформера 2017 года пошли энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды), энкодер вместе с декодером (T5 и BART, Whisper) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 14, бирюзовым пройденные уроки с 1 по 13" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). [wav2vec 2.0: a framework for self-supervised learning of speech representations](https://arxiv.org/abs/2006.11477). *NeurIPS 2020*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). *ICML 2023*. Код и веса: [openai/whisper](https://github.com/openai/whisper), MIT. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). [LibriSpeech: an ASR corpus based on public domain audio books](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf). *ICASSP 2015*. Данные: [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr), CC BY 4.0. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Conneau, A., Ma, M., Khanuja, S., et al. (2022). [FLEURS: few-shot learning evaluation of universal representations of speech](https://arxiv.org/abs/2205.12446). *IEEE SLT 2022*. Данные: [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). [A scale for the measurement of the psychological magnitude pitch](https://doi.org/10.1121/1.1915893). *Journal of the Acoustical Society of America*, 8(3), 185–190. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} OpenAI (2022–2024). Заметки о выпуске large-v2, large-v3 и large-v3-turbo: [#661](https://github.com/openai/whisper/discussions/661), [#1762](https://github.com/openai/whisper/discussions/1762), [#2363](https://github.com/openai/whisper/discussions/2363). Сообщения о галлюцинациях: [#928](https://github.com/openai/whisper/discussions/928), [#1873](https://github.com/openai/whisper/discussions/1873), [#2372](https://github.com/openai/whisper/discussions/2372). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). *ICASSP 2025*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Wang, Y., Alhmoud, A., Alsahly, S., Alqurishi, M., & Ravanelli, M. (2025). [Calm-Whisper: reduce Whisper hallucination on non-speech by calming crazy heads down](https://arxiv.org/abs/2505.12969). *Interspeech 2025*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). *FAccT 2024*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). [WhisperX: time-accurate speech transcription of long-form audio](https://arxiv.org/abs/2303.00747). *Interspeech 2023*. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Gandhi, S., von Platen, P., & Rush, A. M. (2023). [Distil-Whisper: robust knowledge distillation via large-scale pseudo labelling](https://arxiv.org/abs/2311.00430). *arXiv*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025). [Voxtral](https://arxiv.org/abs/2507.13264). *arXiv*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Jeffries, N., King, E., Kudlur, M., Nicholson, G., Wang, J., & Warden, P. (2024). [Moonshine: speech recognition for live transcription and voice commands](https://arxiv.org/abs/2410.15608). *arXiv*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Kudlur, M., King, E., Wang, J., & Warden, P. (2026). [Moonshine v2: ergodic streaming encoder ASR for latency-critical speech applications](https://arxiv.org/abs/2602.12241). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). [Streaming sequence-to-sequence learning with delayed streams modeling](https://arxiv.org/abs/2509.08753). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Srivastav, V., Zheng, S., Bezzam, E., et al. (2025). [Open ASR Leaderboard: towards reproducible and transparent multilingual and long-form speech recognition evaluation](https://arxiv.org/abs/2510.06961). *arXiv*. Таблица лидеров: [hf-audio/open_asr_leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard).
{: .tfs-refs}

{% endraw %}
