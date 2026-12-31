---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-14-whisper/
title: "Whisper transcribe el habla y en el silencio inventa subtítulos"
date: 2026-11-16 09:14:00
description: "Escribimos Whisper desde cero, del espectrograma mel al texto, medimos sus errores en inglés y ruso y vemos por qué oye créditos donde nadie habla."
tags: [transformer-architectures, whisper, speech-recognition, asr, audio, spectrogram, encoder-decoder, openai]
categories: machine-learning
thumbnail: /assets/posts/arch/14/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/14/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 14 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-14-whisper">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a14_whisper.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Dele a Whisper treinta segundos de silencio digital, dígale que el audio está en ruso y pídale las marcas de tiempo. El más pequeño de sus modelos escribirá «Редактор субтитров А.Синецкая Корректор А.Сухиашвили», es decir, quién redactó los subtítulos y quién los corrigió, con inicial y todo.

En ese audio no habla nadie. El mismo modelo transcribe un audiolibro casi sin errores, reconoce 99 idiomas, los traduce al inglés y sitúa cada palabra en el tiempo con una precisión de dos centésimas de segundo. Todo eso lo hace una sola red, a la que nadie le explicó nunca cómo funciona el habla.

OpenAI publicó Whisper en septiembre de 2022, y fue una apuesta contra la sofisticación. Los mejores reconocedores de voz de entonces aprendían cómo suena el habla con decenas de miles de horas de audio sin transcribir y después se ajustaban con las 960 horas de audiolibros transcritos de LibriSpeech<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Baevski, A., Zhou, H., Mohamed, A., &amp; Auli, M. (2020). wav2vec 2.0: a framework for self-supervised learning of speech representations. NeurIPS 2020.">1</a>]</sup>.

Con los audiolibros obtenían unos resultados magníficos; con una llamada telefónica o una conferencia, mucho peores. Los autores de Whisper tomaron casi sin cambios el Transformer de 2017, el de codificador y decodificador que vimos en la lección 5, y lo entrenaron con 680 000 horas de audio emparejado con transcripciones de internet, de calidad desigual y con una limpieza somera.

Su modelo más grande igualó en LibriSpeech a un wav2vec 2.0 ajustado con esos mismos audiolibros, los dos con un 2,7% de palabras equivocadas. En el promedio de otros trece conjuntos de prueba cometió un 55% menos de errores<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., &amp; Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. ICML 2023. Code and weights: openai/whisper, MIT.">2</a>]</sup>.

Por eso Whisper es un buen ejemplo para ver qué hace un Transformer con el sonido. La parte central ya la conocemos, porque es el codificador y el decodificador de la lección 5.

Lo nuevo está en los dos extremos. A la entrada, una onda sonora tiene que convertirse en una secuencia de vectores; a la salida, a un decodificador que escribe texto hay que decirle qué trabajo se espera de él.

El decodificador trae además las costumbres de un modelo de lenguaje, y el silencio del principio muestra a qué conducen cuando en el audio no habla nadie.

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Whisper es un Transformer corriente, con codificador y decodificador. El codificador lee 30 segundos de sonido en forma de espectrograma log-mel; el decodificador escribe el texto, y unos pocos tokens especiales le indican el idioma, la tarea y si debe poner marcas de tiempo. Sus 680 000 horas de audio de internet, con transcripciones aproximadas, explican que funcione bien con grabaciones de toda clase, y también que escriba texto donde nadie ha hablado.

<div class="stats">
<div class="stat"><span class="stat-value">680 000 h</span><span class="stat-label">de audio con transcripciones de internet en los datos de entrenamiento</span></div>
<div class="stat"><span class="stat-value">1500</span><span class="stat-label">vectores produce el codificador con cada 30 segundos, uno por cada 20 ms</span></div>
<div class="stat"><span class="stat-value">53%</span><span class="stat-label">de los pesos de whisper-tiny son su tabla de vectores de tokens</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/hero-light.png" width="760" alt="Whisper en una sola imagen. Treinta segundos de sonido se convierten en un espectrograma log-mel de 80 filas por 3000 cuadros. Dos convoluciones, la segunda con paso 2, lo dejan en 1500 vectores, que lee el codificador de un Transformer. El decodificador escribe la transcripción token a token, empezando por los tokens especiales que nombran el idioma y la tarea, y atiende a los vectores del codificador por medio de la atención cruzada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/hero-dark.png" width="760" alt="Whisper en una sola imagen. Treinta segundos de sonido se convierten en un espectrograma log-mel de 80 filas por 3000 cuadros. Dos convoluciones, la segunda con paso 2, lo dejan en 1500 vectores, que lee el codificador de un Transformer. El decodificador escribe la transcripción token a token, empezando por los tokens especiales que nombran el idioma y la tarea, y atiende a los vectores del codificador por medio de la atención cruzada" loading="lazy">

**Qué vamos a hacer**

1. Escuchar lecturas en inglés de LibriSpeech y en ruso de FLEURS, y ver cada grabación como un espectrograma con un
   cursor que sigue al sonido.
2. Escribir desde cero la etapa de entrada de Whisper, de la onda sonora al espectrograma log-mel, y obtener los
   mismos valores que la biblioteca.
3. Escribir desde cero el codificador y el decodificador de whisper-tiny con sus pesos y obtener los mismos logits
   que el modelo.
4. Dirigir el decodificador con sus tokens especiales para reconocer el idioma, transcribir, traducir y pedir marcas
   de tiempo; después, decodificar a mano con el método voraz.
5. Medir la tasa de error por palabra en inglés y en ruso con cuatro tamaños de Whisper y una WER escrita desde cero.
6. Transcribir grabaciones de dos minutos, primero con cortes a ciegas y luego como lo hace Whisper, y ver qué se
   pierde al cortar a ciegas.
7. Darle silencio y ruido, ver qué escribe y poner a prueba la regla que debería evitarlo.
8. Averiguar cuándo se dijo cada palabra a partir de la atención cruzada, con el alineamiento temporal dinámico
   escrito desde cero.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4
GPU*. El notebook descarga Whisper tiny (151 MB), base (290 MB), small (967 MB) y large-v3-turbo (1,6 GB), el conjunto
test-clean de LibriSpeech (350 MB) y la parte de prueba rusa de FLEURS (565 MB).

## Preparativos
{: id="setup"}

Un pequeño paquete auxiliar, `tfs`, dibuja los gráficos y los tokens coloreados del curso y sabe dónde se ejecuta el notebook (en Kaggle, en Colab o en su máquina). Todo lo que la lección enseña está escrito en el propio notebook.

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

## 1. El habla en números
{: id="1-speech-as-a-list-of-numbers"}

Un micrófono mide la presión del aire, y el audio digital guarda esas medidas como números, aquí 16 000 por segundo, que es la frecuencia con la que trabaja Whisper. Una señal muestreada solo puede contener frecuencias de hasta la mitad de su frecuencia de muestreo, así que con 16 kHz se conserva todo lo que está por debajo de 8 kHz.

Para el habla basta. Las vocales llevan casi toda su energía por debajo de 4 kHz, el siseo de la *s* y de la *sh* inglesa queda por encima, y una línea telefónica, que se corta cerca de los 3,4 kHz, se sigue entendiendo sin esfuerzo. Treinta segundos, la duración de la ventana de Whisper, son 480 000 números.

Dos conjuntos de prueba nos dan habla con su transcripción exacta. [LibriSpeech](https://www.openslr.org/12/) son unas mil horas de lecturas en inglés, tomadas de los audiolibros de dominio público del proyecto LibriVox<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Panayotov, V., Chen, G., Povey, D., &amp; Khudanpur, S. (2015). LibriSpeech: an ASR corpus based on public domain audio books. ICASSP 2015. Data: openslr/librispeechasr, CC BY 4.0.">3</a>]</sup>. Su parte *test-clean* tiene 2620 grabaciones de 40 lectores, cinco horas y media en total, y todos los artículos sobre reconocimiento del inglés miden en ella sus resultados.

[FLEURS](https://huggingface.co/datasets/google/fleurs) reúne unas dos mil frases del benchmark de traducción FLoRes-101, las mismas en 102 idiomas, leídas en voz alta, unas 12 horas por idioma<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Conneau, A., Ma, M., Khanuja, S., et al. (2022). FLEURS: few-shot learning evaluation of universal representations of speech. IEEE SLT 2022. Data: google/fleurs, CC BY 4.0.">4</a>]</sup>. La parte de prueba rusa tiene 775 grabaciones.

Los dos se publican con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), y por eso podemos reproducirlos aquí. Tomamos 200 grabaciones de cada uno para las mediciones y reservamos una frase de LibriSpeech como ejemplo para toda la lección.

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

*LibriSpeech, grabación 1089-134686-0000, CC BY 4.0.*

Así se ven esos números a tres escalas, primero la frase entera, después sus primeras palabras y, al final, treinta
milisegundos del punto donde suenan más fuerte.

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-02.png" alt="La misma frase, cada vez más de cerca. A la izquierda, los diez segundos largos de la frase entera; en el centro, los primeros 1,2 segundos; a la derecha, 30 ms de una vocal, donde la misma forma se repite a 128 Hz" loading="lazy">

La forma que se repite en el tercer panel es la voz. Cada repetición es una bocanada de aire que pasa entre las cuerdas vocales mientras vibran, y la autocorrelación cuenta unas 128 por segundo, un tono corriente en una voz de hombre.

Lo que hay dentro de cada repetición, las ondulaciones más pequeñas, depende de la forma que la lengua y los labios le dan a la boca, y es lo que distingue esta vocal de las demás. Nada en los números en bruto dice *he* ni *hoped*; encontrarlo es trabajo del modelo.

Las grabaciones rusas suenan así. Un hombre o una mujer lee una frase de tono enciclopédico:

```python
display(Audio(russian[0]["audio"], rate=SR))
print(russian[0]["text"])
```

<audio class="tfs-audio" controls preload="none" src="/assets/posts/arch/14/output-03.mp3"></audio>

<pre class="tfs-printed" markdown="0"><code>исследователи университета сообщили что эти два соединения вступают друг с другом в реакцию образуя кристаллы которые могут блокировать работу почек</code></pre>

*FLEURS, conjunto de prueba ruso, CC BY 4.0.*

## 2. Del sonido a una imagen
{: id="2-from-sound-to-a-picture"}

Un modelo podría leer directamente los 480 000 números, y algunos lo hacen, pero la onda en bruto es una descripción muy poco económica del habla. Pronuncie dos veces la misma palabra y tendrá dos ondas distintas de principio a fin, porque se desplaza la fase de cada componente, cambia el tono y la habitación añade sus ecos.

Lo que se conserva es el reparto de la energía entre las frecuencias a lo largo de unas decenas de milisegundos, y la manera en que ese reparto va cambiando. El oído, además, trabaja con escalas logarítmicas, tanto para el tono como para el volumen.

El reconocimiento de voz usa esa descripción desde hace décadas, y Whisper la conserva. En palabras del artículo, es un «espectrograma mel de 80 canales con la magnitud en logaritmos … calculado en ventanas de 25 milisegundos con un paso de 10 milisegundos».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/frontend-light.png" width="760" alt="Cómo oye Whisper. La onda de 16 kHz se corta en ventanas solapadas de 400 muestras (25 ms), una cada 160 muestras (10 ms); la transformada de Fourier convierte cada ventana en 201 franjas de frecuencia; 80 filtros mel triangulares, estrechos en las frecuencias bajas y anchos en las altas, suman la energía en 80 bandas; se toma el logaritmo del resultado, lo que queda más de 8 órdenes de magnitud por debajo del máximo se sube hasta ese límite, y los valores se escalan para que caigan más o menos entre −1 y 1" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/frontend-dark.png" width="760" alt="Cómo oye Whisper. La onda de 16 kHz se corta en ventanas solapadas de 400 muestras (25 ms), una cada 160 muestras (10 ms); la transformada de Fourier convierte cada ventana en 201 franjas de frecuencia; 80 filtros mel triangulares, estrechos en las frecuencias bajas y anchos en las altas, suman la energía en 80 bandas; se toma el logaritmo del resultado, lo que queda más de 8 órdenes de magnitud por debajo del máximo se sube hasta ese límite, y los valores se escalan para que caigan más o menos entre −1 y 1" loading="lazy">

Son cuatro pasos. La señal se corta en ventanas de 400 muestras (25 ms), una cada 160 muestras (10 ms), y así 30 segundos dan 3000 cuadros. Los bordes de cada ventana se atenúan con una ventana de Hann, para que el corte no añada frecuencias falsas.

La transformada de Fourier convierte cada ventana en 201 franjas de frecuencia, de 0 a 8000 Hz y separadas 40 Hz, y la magnitud de cada una, elevada al cuadrado, es la potencia en esa frecuencia. El artículo habla de *magnitud*, pero el código la eleva al cuadrado.

Después, 80 filtros triangulares suman la potencia en 80 bandas repartidas según la escala *mel*, la del tono tal como lo percibimos. Se midió en los años treinta, pidiéndoles a unos oyentes que ajustaran un sonido hasta oírlo la mitad de agudo que otro<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Stevens, S. S., Volkmann, J., &amp; Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. Journal of the Acoustical Society of America, 8(3), 185–190.">5</a>]</sup>.

Whisper usa la versión de Malcolm Slaney, la que trae por defecto la biblioteca librosa. Es lineal por debajo de 1 kHz y logarítmica por encima, de modo que las bandas más bajas abarcan unos 75 Hz y las más altas, unos 600. Los triángulos se escalan para que todos tengan la misma área.

Por último, las potencias pasan a escala logarítmica. Todo lo que quede más de 8 órdenes de magnitud, 80 dB, por debajo del punto más fuerte de la grabación se sube hasta ese suelo, y los valores se desplazan y se escalan con $$(x + 4)/4$$ para que caigan más o menos entre −1 y 1.

Estos son los filtros, escritos a partir de las fórmulas:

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

Y esta es la etapa de entrada completa, en once líneas:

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

Los valores coinciden exactamente, y los filtros, hasta el noveno decimal. Esto es lo que cada paso le hace a la frase
de ejemplo, desde la potencia en bruto hasta lo que recibe el modelo:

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-04.png" alt="La escala logarítmica muestra lo que la lineal deja a oscuras. Tres espectrogramas de la frase de ejemplo: arriba, la potencia en escala lineal, casi toda negra; en medio, la misma potencia en escala logarítmica, con las rayas de las vocales y las nubes de las consonantes; abajo, las 80 bandas mel que lee Whisper" loading="lazy">

En la escala lineal casi todo es negro, porque unas pocas vocales fuertes se llevan la mayor parte de la potencia, y las consonantes, que llevan buena parte de la información, son mil veces más débiles. En la logarítmica por fin se ven.

Las vocales aparecen como pilas de rayas horizontales, los armónicos del tono de la voz, y las bandas oscuras entre unas y otras son lo que la boca no deja pasar; la *s* y la *sh* son nubes difusas en la parte de arriba. Las bandas mel dan después más filas a las frecuencias bajas, donde se distinguen las vocales, que a las altas.

Pulse el botón de reproducir y el cursor seguirá al sonido por el espectrograma. Un clic en la imagen salta a ese momento.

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

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="10.435"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/es/output-05.png" loading="lazy" alt="Espectrograma log-mel de una grabación, con su sonido: HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-05.mp3"></audio></figure>

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="10.800"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/es/output-06.png" loading="lazy" alt="Espectrograma log-mel de una grabación, con su sonido: исследователи университета сообщили что эти два соединения вступают друг с другом в реакцию образуя кристаллы которые могут блокировать работу почек" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-06.mp3"></audio></figure>

Dos detalles de la fórmula nos harán falta más adelante. Cada grabación se rellena hasta los 30 segundos y se
normaliza con su propio punto más fuerte, de modo que sus valores ocupan como mucho 2 unidades, desde el máximo $$M$$
hasta el suelo $$M - 2$$. Y el silencio digital, que es todo ceros, se convierte en una constante, porque
$$\log_{10} 10^{-10} = -10$$ y $$(-10 + 4)/4 = -1{,}5$$.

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

La frase de ejemplo ocupa 2 unidades justas, de −0,699 a 1,301. Los 20 segundos de relleno que la siguen no son
silencio para el modelo. Están en el suelo de esta grabación, en −0,699, y un modelo entrenado con ventanas
rellenas ha aprendido que ese valor significa *no hay nada más*. Recuerde el −1,5, porque en la sección 8 se lo
daremos al modelo.

## 3. Whisper en una sola imagen
{: id="3-whisper-in-one-picture"}

Pasada la etapa de entrada, lo que queda es un Transformer como los de este curso.

**Las convoluciones.** Dos convoluciones de una dimensión, con núcleos de ancho 3, recorren el tiempo, y detrás de cada una va una GELU. La primera convierte las 80 bandas mel de cada cuadro en un vector del ancho del modelo, 384 en whisper-tiny.

La segunda avanza de dos en dos, así que los 3000 cuadros se quedan en 1500 vectores, uno por cada 20 ms. Una convolución mezcla cuadros vecinos, y por eso cada vector ya sabe algo de sus alrededores antes de que empiece la atención. Con la secuencia reducida a la mitad, además, la atención cuesta cuatro veces menos.

**El codificador.** Se suman posiciones sinusoidales fijas, del mismo tipo que en el Transformer original, solo que con los senos en una mitad y los cosenos en la otra, sin intercalar.

Pueden ser fijas porque la entrada nunca cambia de longitud. Son siempre 1500 posiciones, y el audio más corto se rellena. Después vienen bloques que normalizan antes de cada operación, como en GPT-2: LayerNorm, atención y conexión residual; LayerNorm, un MLP con GELU y otra conexión residual; y, al final de la pila, una última LayerNorm.

**El decodificador.** Embeddings de tokens más 448 posiciones aprendidas, y luego bloques de tres partes: la autoatención causal sobre el texto ya escrito, la atención cruzada a los 1500 vectores del codificador y el MLP.

La capa de salida es la propia matriz de embeddings, transpuesta, de modo que una sola tabla convierte los tokens en vectores y los vectores en puntuaciones de tokens. El codificador y el decodificador tienen el mismo ancho y el mismo número de bloques.

Un detalle muestra hasta qué punto se depuró el código. Las proyecciones de las *claves* no llevan término de sesgo; lo llevan solo las de las consultas, los valores y las salidas.

Un sesgo $$b$$ en todas las claves suma $$q \cdot b$$ a las puntuaciones de una consulta, el mismo número para cada clave, y el softmax no cambia cuando todas sus entradas suben o bajan lo mismo. Ese sesgo añadiría parámetros y no cambiaría nada.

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

Whisper-tiny tiene 37,8 millones de parámetros, algo menos que los 39 millones que da el artículo, y más de la mitad son la tabla con los vectores de sus 51 865 tokens.

La parte que escucha, las convoluciones y los cuatro bloques del codificador, son 7,6 millones. Un modelo pequeño que escribe en 99 idiomas gasta la mayor parte de sus pesos en la tabla de tokens con la que los escribe.

## 4. El codificador y el decodificador desde cero
{: id="4-the-encoder-and-the-decoder-from-scratch"}

Ahora el modelo entero, escrito con los pesos de whisper-tiny y sin tomar de la biblioteca nada más que los tensores.
Los pesos van a un diccionario, y cada capa son unas pocas líneas de PyTorch corriente.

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

El decodificador necesita un comienzo, y el de Whisper son cuatro tokens especiales que la sección 5 explica uno por
uno: *comienzo de la transcripción*, *inglés*, *transcribir*, *sin marcas de tiempo*. Le damos al modelo esos cuatro y
las primeras palabras de la transcripción verdadera, y comparamos sus puntuaciones para cada token siguiente con las
nuestras.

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

En una GPU las dos versiones coinciden en float64 hasta el último bit (en una CPU, hasta el duodécimo decimal), así que el código de arriba es el modelo.

En float32, las salidas del codificador difieren en menos de 0,001, con valores de hasta 17, porque la biblioteca suma los mismos números en otro orden. Las puntuaciones del token siguiente difieren en menos de 0,0001.

Las dimensiones de los tensores dicen dónde está el trabajo. El codificador se ejecuta una vez por ventana de 30 segundos, sobre 1500 posiciones, de modo que cada una de sus capas de atención llena una tabla de 1500 × 1500 por cabeza. Y la llena igual cuando en la ventana hay treinta segundos de habla que cuando hay una palabra y silencio.

El decodificador se ejecuta una vez por token, como mucho 224 veces por ventana, y cada pasada es pequeña. Una sola posición nueva atiende a los tokens anteriores y a los 1500 vectores del audio, cuyas claves y valores se calculan una vez por ventana y se guardan en una caché como la de la lección 8.

En número de operaciones, la única pasada del codificador es el trabajo mayor, sea cual sea el tamaño del modelo. En tiempo, el decodificador suele costar más, porque sus pasadas van una detrás de otra y en cada una hay que leer de la memoria todos sus pesos para producir un solo token.

Por eso *turbo*, el modelo rápido de OpenAI, conserva los 32 bloques de codificador del modelo grande y solo 4 de sus 32 bloques de decodificador. En la sección 6 cronometraremos las dos mitades.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En esta arquitectura lo único propio del habla son la etapa de entrada y las convoluciones. El decodificador es un pequeño modelo de lenguaje que lee el audio por medio de la atención cruzada. Whisper no incorpora ningún tipo de capa nuevo, y su calidad se debe a los datos con los que se entrenó.
</div>

## 5. Un decodificador para varias tareas
{: id="5-one-decoder-several-jobs"}

Los primeros tokens de su propia salida le dicen al decodificador de Whisper qué debe hacer. Todos los ejemplos de entrenamiento empezaban con *comienzo de la transcripción*; luego venía un token con el idioma que se habla, después *transcribir* o *traducir* (al inglés) y, para terminar, *sin marcas de tiempo* o bien una marca de tiempo delante de cada trozo de texto.

Cada marca señala un momento de la ventana, de 0,00 a 30,00 segundos y de 0,02 en 0,02, y el texto que hay entre dos marcas se dijo entre esos dos momentos.

El modelo aprendió a predecir también todos esos tokens, así que además de darle órdenes se le puede preguntar. Si recibe solo *comienzo de la transcripción*, el token siguiente es su respuesta a la pregunta de qué idioma oye.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/tokens-light.png" width="760" alt="La tarea de Whisper se elige con los primeros tokens. Toda salida empieza con el token de comienzo de la transcripción; siguen el del idioma, el de transcribir o traducir y, por último, el que indica que no habrá marcas de tiempo o las propias marcas alrededor de cada segmento. Según cuáles sean, el mismo decodificador transcribe inglés, anota los tiempos o convierte el habla rusa en texto inglés. Si se le pide el token que sigue al comienzo, dice el idioma" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/tokens-dark.png" width="760" alt="La tarea de Whisper se elige con los primeros tokens. Toda salida empieza con el token de comienzo de la transcripción; siguen el del idioma, el de transcribir o traducir y, por último, el que indica que no habrá marcas de tiempo o las propias marcas alrededor de cada segmento. Según cuáles sean, el mismo decodificador transcribe inglés, anota los tiempos o convierte el habla rusa en texto inglés. Si se le pide el token que sigue al comienzo, dice el idioma" loading="lazy">

Todos están al final del vocabulario, detrás de los 50 257 tokens del BPE por bytes, que es el tokenizador de GPT-2
reajustado con texto en muchos idiomas:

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

Con eso, reconocer el idioma es un solo paso del decodificador. Lo damos con veinte grabaciones inglesas y veinte
rusas, y nos quedamos únicamente con las probabilidades de los 99 tokens de idioma.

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-07.png" alt="Whisper-tiny casi no duda del idioma. Los seis idiomas más probables para una grabación inglesa y para una rusa, en escala logarítmica. En la primera el inglés se lleva 0,998 y lo siguen de muy lejos el latín, el galés, el japonés, el noruego nynorsk y el chino; en la segunda el ruso se lleva 0,995 y detrás van el bielorruso, el inglés, el ucraniano, el nynorsk y el portugués" loading="lazy">

Tiny acierta el idioma de las veinte grabaciones inglesas y el de diecinueve de las veinte rusas; la única que falla la toma por ucraniana. Y cuando acierta, lo hace con seguridad. Al idioma correcto le da en promedio una probabilidad de 0,99 en inglés y de 0,94 en ruso.

En la escala logarítmica se ve quién va detrás. En la grabación rusa los candidatos tienen sentido, porque son el bielorruso y, después del inglés, el ucraniano, los idiomas más cercanos al ruso. En la inglesa son el latín, el galés y el japonés, con unas pocas diezmilésimas, demasiado poco para que signifiquen algo.

Ese mismo paso da otro número. Cuando en una ventana de entrenamiento no hablaba nadie, al modelo se le enseñaba a
escribir `<|nocaptions|>` justo después de *comienzo de la transcripción*, en el lugar del idioma. La probabilidad de
ese token en ese paso es la *probabilidad de que no haya voz*, y en la sección 8 veremos hasta qué punto se puede
confiar en ella.

El token de la tarea cambia el trabajo. Aquí una misma grabación rusa se transcribe, se traduce al inglés y se
transcribe con marcas de tiempo, primero con tiny y luego con small, un modelo seis veces mayor:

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

La transcripción de tiny tiene la forma de la frase y las letras equivocadas. *Исследователи*, los investigadores de la universidad, se convierte en *И следователи*, «y los detectives», y en lugar de *соединения* («compuestos») pone *садения*, que no es ninguna palabra.

Si se le piden marcas de tiempo, el mismo modelo empieza la misma grabación de otra manera, y peor, con *исследовать для университета* («investigar para la universidad»). Los tokens de la tarea forman parte del contexto, y un modelo débil cambia de conjetura en cuanto cambia el contexto. Cuando se le pide que traduzca, tiny escribe una frase inglesa muy fluida que no tiene nada que ver con la grabación.

Small transcribe la frase sin un solo error y la traduce bien, salvo dos palabras rusas con dos sentidos cada una. *Соединения*, que aquí son compuestos químicos, se convirtió en *connections*, conexiones, y *почек*, «de los riñones», en *of the buds*, «de los brotes».

Según el artículo, la traducción del ruso al inglés en FLEURS obtiene 3,1 puntos de BLEU con tiny y 19,7 con small. En las filas con marcas se ve el formato. Cada segmento se abre y se cierra con una marca de tiempo, y los dos modelos parten esta frase en dos, tiny en el segundo 6,94 y small en el 6,76.

Lo que hace el `generate` de la biblioteca con estos tokens es un bucle que podemos escribir nosotros. La decodificación voraz toma el token más probable, lo añade y vuelve a ejecutar el decodificador, hasta que sale *fin del texto*. Para que el resultado coincida exactamente con el de la biblioteca hacen falta dos detalles.

Hay una lista de 88 tokens prohibidos siempre, casi todos símbolos, como los corchetes y las notas musicales, además de los propios tokens de control. Y el primer token no puede ser ni un espacio suelto ni *fin del texto*, para que el modelo no pueda dar una respuesta vacía.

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

Nuestro bucle escribe los mismos tokens que `generate()` en las veinte grabaciones. Por cada token nuevo vuelve a calcular el decodificador entero, algo aceptable en una lección y un derroche en la práctica; la biblioteca guarda las claves y los valores de los tokens anteriores y del audio, y calcula solo la posición nueva.

La log-probabilidad media de los tokens elegidos, aquí −0,17, equivale a una probabilidad de 0,84 por token en media geométrica. Es la medida que el propio modelo da de su seguridad, y en la sección 7 veremos que Whisper la usa para decidir si una transcripción es de fiar.

## 6. Cómo se cuentan los errores
{: id="6-counting-the-mistakes"}

Un reconocedor de voz se evalúa por su *tasa de error por palabra*, o WER, por sus siglas en inglés. Se alinea la
transcripción con la de referencia de manera que haya que cambiar el menor número posible de palabras, se cuentan las
sustituidas $$S$$, las omitidas $$D$$ y las añadidas $$I$$, y se divide por el número de palabras de la referencia,
$$N$$:

$$\mathrm{WER} = \frac{S + D + I}{N}.$$

La alineación es una distancia de edición entre palabras, la misma programación dinámica que compara dos cadenas letra
por letra, y la tasa no tiene límite superior. Un modelo que escribe texto donde no hay habla puede acumular palabras añadidas sin
fin.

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

Según esta cuenta, tiny no acertó ni una palabra, cuando en realidad las acertó casi todas. Las referencias de LibriSpeech están en mayúsculas y sin puntuación, y Whisper escribe texto normal, así que *He* frente a *HE* y *dinner,* frente a *DINNER* cuentan como errores.

Whisper aprendió de transcripciones escritas en todos los estilos que hay en la web, y no se puede esperar que siga las convenciones de un conjunto de datos en particular. Por eso sus autores normalizan los dos lados antes de contar. Todo pasa a minúsculas y pierde la puntuación, *Mr.* se convierte en *mister* y *won't* en *will not*, la ortografía británica se vuelve estadounidense y los números se ponen en cifras.

Las reglas vienen con el tokenizador. Para los demás idiomas hay una versión básica, que pone minúsculas y quita la puntuación y los símbolos. En ruso escribimos además *ё* como *е* en los dos lados, porque los textos usan las dos letras para el mismo sonido.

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

Quedan dos errores, y los dos son reales. Donde el lector dijo *flour fattened sauce*, «salsa espesada con harina»,
tiny oyó *flour fat and sauce*, «grasa de harina y salsa». Son una sustitución y una palabra añadida, 2 errores sobre
28 palabras de referencia, un 7,1%.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Una tasa de error por palabra no significa nada sin su normalización. La misma transcripción obtiene un 100% o un 7,1% según cuenten o no las mayúsculas y las comas, y dos artículos que normalizan de distinta manera no se pueden comparar. Según el artículo de Whisper, en algunos conjuntos de datos bastaban detalles así para que la WER bajara hasta un 50%.
</div>

Ahora, cuatro tamaños de Whisper con nuestras 200 grabaciones inglesas y 200 rusas. Tiny, base y small son de la primera publicación, la de 2022; large-v3-turbo es de 2024, el modelo grande con el decodificador recortado de 32 bloques a 4.

Tiny se queda en float32 y los demás van en float16, como los ejecuta en una GPU el código de OpenAI. La decodificación es voraz, que es la que traen por defecto la biblioteca y el `transcribe()` de OpenAI. De cada modelo cronometramos también una pasada del codificador y un paso del decodificador con la frase de ejemplo sola, como llegaría una solicitud suelta.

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-08.png" alt="Con el tamaño bajan los errores, y en ruso bajan mucho más. Tasa de error por palabra de tiny, base, small y large-v3-turbo según sus millones de parámetros, con decodificación voraz: en inglés va de un 7% a un 2%, y en ruso, de un 35% a menos de un 4%" loading="lazy">

En inglés, los tres modelos originales quedan a un punto o menos de las cifras del artículo, que se midieron con las 2620 grabaciones de test-clean. Con solo doscientas, la tasa puede desviarse más o menos eso.

El ruso les cuesta más a todos, y la distancia se acorta con el tamaño. Tiny se equivoca en más de un tercio de las palabras, cada aumento de tamaño elimina entre un tercio y dos tercios de los errores que quedaban, y turbo termina en un 3,8%.

En ruso, el resultado de tiny es cuatro puntos peor que el del artículo. Los autores no dicen cómo decodificaron para sus tablas multilingües, pero la columna del inglés de FLEURS coincide con la de su tabla de búsqueda en haz, un método que ayuda sobre todo a los modelos débiles.

En la tabla de tiempos se ve qué se ganó con turbo. Su codificador, de 32 bloques de ancho 1280, tarda 173 ms por ventana, nueve veces lo que el de small.

A cambio, cada paso del decodificador le lleva 6,7 ms, más o menos la mitad que a small y casi lo mismo que a tiny. Cuando los tokens van de uno en uno, el tiempo de la GPU depende más del número de bloques que se ejecutan uno tras otro que de su ancho, y turbo tiene cuatro.

Una ventana de 30 segundos en inglés pide unos cien pasos del decodificador, así que turbo gasta unos 0,7 s en decodificarla después de 0,17 s de codificador. Con los 32 bloques de decodificador de large-v3, en cada uno de esos pasos se ejecutarían ocho veces más bloques.

El codificador de tiny es más lento que el de base solo porque aquí tiny va en float32, y los núcleos tensoriales de la T4 no aceleran esa precisión.

La distancia entre los dos idiomas viene de los datos de entrenamiento. De las 680 000 horas de Whisper, 438 218 son
de habla inglesa con transcripción en inglés y 9761, de habla rusa; descontado el inglés, el ruso es el cuarto idioma,
detrás del chino, el alemán y el español. Los autores encontraron que, de un idioma a otro, la tasa de error se reduce
a la mitad cada vez que los datos se multiplican por dieciséis. Los modelos pequeños son los que más notan la escasez.

Los errores que le quedan al mejor modelo muestran qué cuenta en realidad una tasa de error por palabra. Estas son las
grabaciones rusas en las que cometió más:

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

La peor grabación de turbo tiene diez errores y es buena muestra de lo que queda a este nivel. El apellido *Баласубраманиан* sale partido en dos, *баласу браманиан*. *Цинциннати* (Cincinnati) se oyó como *сан ценнати*, y *Блю-Эш* (Blue Ash) está escrito en una sola palabra. También hay un verdadero disparate: *наркотического опьянения*, «intoxicación narcótica», acabó en *наркотического объединения*, «asociación narcótica».

Más abajo en la lista, los errores apenas lo son. La referencia conserva *50 миль* (50 millas), que en el texto original iban entre paréntesis y que turbo se saltó. El normalizador convirtió el *29¾ на 24½* de la referencia en *293 4 на 241 2*. La propia referencia trae una errata, *чтобыу*, y *Цзюлун* y *тсю лун* son dos transliteraciones de Kowloon.

Cuando los errores son unos pocos de cada cien, la tasa mide las referencias y el normalizador casi tanto como el modelo.

Estas pruebas dan un número más, el de tokens que escribe el decodificador por cada segundo de habla:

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

El inglés cuesta 3,3 tokens por segundo de habla y 1,24 por palabra; el ruso, 4,1 por segundo y 2,41 por palabra. El vocabulario es del tamaño del de GPT-2 y tiene que alcanzar para 99 idiomas, de modo que una palabra rusa sale partida más o menos en el doble de trozos que una inglesa.

El decodificador, que se ejecuta una vez por token, trabaja una cuarta parte más por cada segundo de habla rusa y tiene que acertar más trozos en cada palabra.

## 7. Grabaciones de más de 30 segundos
{: id="7-recordings-longer-than-30-seconds"}

Whisper oye 30 segundos de una vez y una conferencia dura una hora, así que hay que cortar el audio largo. Lo más obvio es cortar cada 30 segundos y transcribir los trozos por separado.

De vez en cuando el corte cae en mitad de una palabra. Cada mitad queda entonces en una ventana distinta, y ninguna ventana sabe qué se dijo antes.

El `transcribe()` de Whisper recorre la grabación *en secuencia*. Decodifica una ventana con marcas de tiempo. Si al último trozo de texto le falta la marca de cierre, es que el habla seguía más allá del final; entonces la ventana siguiente empieza en la última marca, y las palabras a medias se vuelven a oír enteras.

El texto de la ventana anterior entra en el prompt detrás de un token `<|startofprev|>`, hasta 223 tokens, para que los nombres y la ortografía se mantengan de una ventana a otra. Además, cada ventana se revisa. Si su texto es demasiado repetitivo o demasiado improbable, se decodifica otra vez con una temperatura más alta.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/longform-light.png" width="760" alt="Una grabación larga se lee de 30 en 30 segundos. Whisper decodifica una ventana, la adelanta hasta el final del último segmento completo y vuelve a decodificar, con el texto anterior como prompt. Cada ventana se decodifica primero con temperatura 0; si la salida se repite (se comprime más de 2,4 veces) o es improbable (log-probabilidad media por debajo de −1), se intenta de nuevo con una temperatura más alta, hasta llegar a 1. Cuando la probabilidad de que no haya voz pasa de 0,6 y el texto es improbable, la ventana se da por silencio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/longform-dark.png" width="760" alt="Una grabación larga se lee de 30 en 30 segundos. Whisper decodifica una ventana, la adelanta hasta el final del último segmento completo y vuelve a decodificar, con el texto anterior como prompt. Cada ventana se decodifica primero con temperatura 0; si la salida se repite (se comprime más de 2,4 veces) o es improbable (log-probabilidad media por debajo de −1), se intenta de nuevo con una temperatura más alta, hasta llegar a 1. Cuando la probabilidad de que no haya voz pasa de 0,6 y el texto es improbable, la ventana se da por silencio" loading="lazy">

*Demasiado repetitivo* se mide comprimiendo. Un decodificador atascado escribe la misma frase una y otra vez, y un texto así se comprime muy bien. El código de OpenAI comprime el texto en UTF-8 con zlib y da la ventana por fallida si encoge más de 2,4 veces.

*Demasiado improbable* es una log-probabilidad media por token inferior a −1. Se prueban las temperaturas 0; 0,2; 0,4 y así hasta 1, y por encima de 0,5 el texto anterior ya no entra en el prompt.

Una ventana se salta como silencio cuando la probabilidad de que no haya voz pasa de 0,6 y su texto es improbable. En las pruebas del artículo con audio largo, en promedio de siete conjuntos, la decodificación voraz a secas cometía un 11,0% de errores; con la búsqueda en haz y todas estas reglas, la cifra bajó al 10,0%.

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

El texto de tres transcripciones corrientes se comprime 1,58 veces; el de un decodificador atascado, 8. La biblioteca sigue la misma
receta en su `generate`, con una diferencia que conviene conocer. En vez del texto comprime los identificadores de los
tokens, a dos bytes por token, y por eso su umbral es 1,35 y no 2,4.

Para probar la receta hacen falta grabaciones largas con una transcripción exacta. Las de LibriSpeech son trozos consecutivos de capítulos de audiolibros, así que basta con empalmar las primeras de un capítulo hasta reunir unos dos minutos para tener una grabación larga cuyo texto conocemos.

Transcribimos cada una de cuatro maneras. Dos cortan a ciegas cada 30 segundos, una sin marcas de tiempo y otra con ellas. Las otras dos van en secuencia, con ventanas que avanzan hasta la última marca, y la segunda añade el texto anterior en el prompt y los reintentos. Además de la tasa de error contamos las palabras perdidas y las añadidas.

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

La sorpresa está en la primera fila de cada modelo. Con cortes a ciegas y sin marcas de tiempo, small comete un 17,5% de errores en unas grabaciones que de otro modo transcribe con un 2 o un 3%, y casi todos son palabras que se saltó, 655 en total. Tiny pierde e inventa a la vez, con 354 palabras perdidas y 392 añadidas. Los mismos trozos, decodificados con marcas de tiempo, dan un 2,9% y un 6,8%.

Las palabras partidas en los bordes cuestan mucho menos. Cuando las ventanas avanzan hasta la última marca, small baja del 2,9% al 1,8% y tiny, del 6,8% al 5,8%. En audiolibros limpios el prompt y los reintentos aportan poco. Small pasa del 1,8% al 1,7% y tiny se queda igual.

Estos son los pasajes más largos de la referencia que small omitió al leer trozos de 30 segundos cortados a ciegas y
sin marcas de tiempo:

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

Faltan frases enteras, hasta 84 palabras seguidas, y en la salida nada lo delata, porque la transcripción continúa sin aviso desde un punto posterior. Sin marcas de tiempo el modelo escribe un solo bloque de texto para toda la ventana, y cuando la ventana está llena de habla, a veces cierra ese bloque antes de tiempo.

Con marcas escribe segmentos cortos, cada uno atado a su momento, y sigue hasta el final de la ventana. Por eso el `transcribe()` de OpenAI decodifica siempre con marcas de tiempo, y por eso la biblioteca rechaza el audio de más de 30 segundos si no se le pasa `return_timestamps=True`.

El método secuencial sale aquí de tres a cuatro veces más lento que el corte sin marcas. Cada ventana depende de la anterior y hay que decodificarlas una tras otra, mientras que los trozos a ciegas van todos en un lote.

## 8. Cuando nadie habla
{: id="8-when-nobody-speaks"}

Volvamos al experimento del primer párrafo. Son cuatro grabaciones de 30 segundos sin ninguna voz. Una es silencio digital; otra, un siseo débil a −60 dB, como el de una habitación silenciosa grabada con la ganancia subida; la tercera, un siseo fuerte a −20 dB; y la cuarta, unos acordes que se encienden y se apagan.

Cada una pasa por tres modelos. Primero les decimos que el audio está en inglés, luego que está en ruso, y al final dejamos que ellos mismos reconozcan el idioma. Se decodifica como lo hace `transcribe()`, con marcas de tiempo.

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

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="30.000"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/es/output-09.png" loading="lazy" alt="Espectrograma log-mel y sonido de un siseo fuerte, −20 dB" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-09.mp3"></audio></figure>

<figure class="tfs-audio-spec" markdown="0" data-x0="0.07" data-x1="0.985" data-duration="30.000"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/es/output-10.png" loading="lazy" alt="Espectrograma log-mel y sonido de unos acordes" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:15.4%;height:63.5%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-10.mp3"></audio></figure>

De cada salida calculamos además los dos números con los que `transcribe()` decide si en una ventana había voz. Uno es
la probabilidad de `<|nocaptions|>` justo después de *comienzo de la transcripción*; el otro, la log-probabilidad
media de los tokens escritos, incluido el de fin. La regla de OpenAI se salta una ventana solo si el primero pasa de
0,6 *y* el segundo baja de −1. En la tabla, esas ventanas llevan delante la palabra *skipped*, «saltada».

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

En las 36 pruebas los modelos escribieron algo, aunque en ninguna de las grabaciones se oye una sola voz. En inglés suelen ser salidas cortas y de aspecto inofensivo, como *you*, un punto, *Thank you.* o *so*.

Cuando se les dice que el audio está en ruso, tiny y small responden al silencio digital con los créditos de un redactor de subtítulos y un corrector, la misma plantilla con apellidos distintos. Turbo escribe *Продолжение следует…*, «continuará», y ante el siseo fuerte, *Субтитры сделал DimaTorzok*, «subtítulos hechos por DimaTorzok».

Si el idioma lo eligen ellos, tiny y small oyen nynorsk (una variante del noruego), galés y javanés en el ruido, y más de una vez llenan la ventana con un bucle. Turbo se decide por el inglés y casi siempre nos da las gracias.

Las frases no son aleatorias, y las dos de turbo son bien conocidas. Quienes transcriben con Whisper grabaciones largas
llevan años coleccionándolas. Entre ellas están *Thank you for watching*; *Subtitles by the Amara.org community*, en una docena de
idiomas (en español, «Subtítulos realizados por la comunidad de Amara.org»); *Untertitel im Auftrag des ZDF*,
«subtítulos por encargo de la ZDF», en alemán; y en ruso, *Продолжение следует…*, *Субтитры сделал DimaTorzok* y
*Редактор субтитров … Корректор …* con apellidos que van cambiando<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

Son los créditos y las despedidas de los subtítulos y los videos, el texto que acompaña el final sin voces de una película o de un clip.

OpenAI nunca ha contado de dónde sacó el audio, aparte de que era «audio emparejado con transcripciones en internet», así que la explicación es de la comunidad. Pero encaja. El modelo aprendió que a un tramo sin voz le suele corresponder justo ese texto.

La ficha del modelo que publicó OpenAI da una razón más general. El decodificador sabe de lenguaje, y ese saber lo empuja a predecir texto probable a la vez que transcribe el audio. Cuando el audio no le da nada, solo le queda el texto probable.

Estos son los dos números de todas las salidas de arriba, con veinte grabaciones de habla real de LibriSpeech para comparar:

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-11.png" alt="En tiny y small el ruido se distingue del habla; en turbo, no. Cada punto es una grabación: hacia la derecha crece la probabilidad de que no haya voz y hacia arriba, la log-probabilidad media del texto. Los círculos verdes son habla real y los rombos rojos, grabaciones sin voz. La regla se salta solo lo que cae en la zona sombreada, abajo a la derecha, donde están muchos rombos de tiny, unos cuantos de small y ninguno de turbo" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">outputs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">skipped</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recordings</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">large-v3-turbo</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">small</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tiny</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr></tbody></table></div>

En tiny y small los dos números separan bien el habla del ruido. El habla real se queda arriba a la izquierda, y en todas las grabaciones sin voz la probabilidad de que no la haya pasa de 0,8. Pero la regla exige además que el texto sea improbable, y las alucinaciones bien redactadas son probables. Los créditos de los subtítulos, el *you* de small y casi todos los bucles quedan por encima de −1 (un bucle, una vez empezado, se vuelve muy probable), y la regla los deja pasar.

Se salta 9 de las 12 salidas de tiny y 5 de las de small. Con turbo pasa otra cosa. Su probabilidad de que no haya voz ronda siempre el cero, hable alguien o no, así que la regla nunca se activa y sus doce salidas pasan.

Las notas de su publicación solo dicen que se ajustó con datos de transcripción. Sea cual sea el motivo, en este modelo ese número no informa de nada, y la regla construida sobre él, tampoco.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

La probabilidad de que no haya voz no sirve de detector de voz. `transcribe()` descarta una ventana solo cuando esa probabilidad es alta *y* el texto es improbable, de modo que una alucinación de la que el modelo esté seguro pasa directamente a la transcripción. Ponga un detector de voz delante de Whisper, o revise lo que escribió en los tramos donde nadie habla.
</div>

Otros han medido lo mismo a gran escala. Barański y sus colegas hicieron pasar por large-v3 un total de 301 317 grabaciones sin habla, sacadas de AudioSet, MUSAN, UrbanSound8K y FSD50K y completadas con ruido sintético, y en el 40,3% de los casos obtuvieron texto. La cuarta parte de esas salidas era *thank you*, y con un haz más ancho el resultado empeoraba<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., &amp; Kowalczyk, K. (2025). Investigation of Whisper ASR hallucinations induced by non-speech audio. ICASSP 2025.">7</a>]</sup>.

Wang y sus colegas se fijaron en los ruidos callejeros de UrbanSound8K, donde large-v3 escribió algo el 99,97% de las veces. Esa cifra no se puede comparar sin más con el 40,3% de antes, porque son estudios distintos con grabaciones distintas. Los autores atribuyen la mayor parte de las alucinaciones a tres de las veinte cabezas de autoatención del decodificador. Ajustaron solo esas tres con audio sin habla, y las alucinaciones bajaron más de un 80% mientras la tasa de error en LibriSpeech apenas se movía<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Wang, Y., Alhmoud, A., Alsahly, S., Alqurishi, M., &amp; Ravanelli, M. (2025). Calm-Whisper: reduce Whisper hallucination on non-speech by calming crazy heads down. Interspeech 2025.">8</a>]</sup>.

Donde más importan las alucinaciones es en el habla real. En las transcripciones que hizo la API de OpenAI de grabaciones cortas de personas con afasia y sin ella, alrededor del 1,4% contenía frases inventadas, y el 38% de esas invenciones era dañino, con violencia de la que nadie había hablado, asociaciones falsas o una falsa voz de autoridad, como un agradecimiento o un enlace inventados<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., &amp; Sloane, M. (2024). Careless Whisper: speech-to-text hallucination harms. FAccT 2024.">9</a>]</sup>.

Los remedios prácticos están fuera del modelo. WhisperX corta el audio con un detector de voz y le da a Whisper solo
las partes habladas<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Bain, M., Huh, J., Han, T., &amp; Zisserman, A. (2023). WhisperX: time-accurate speech transcription of long-form audio. Interspeech 2023.">10</a>]</sup>; faster-whisper lleva incorporado el detector Silero. El `transcribe()` de OpenAI incorporó una
opción, `hallucination_silence_threshold`, que se salta los tramos de silencio que rodean a las palabras que parecen una
alucinación, aunque solo cuando están activadas las marcas de tiempo por palabra.

## 9. Cuándo se dijo cada palabra
{: id="9-when-each-word-was-said"}

Los tokens de tiempo sitúan cada trozo de texto con una precisión de 20 ms, pero un trozo suele ser una frase entera o una buena parte de ella.

Para saber el momento de cada palabra, el código de Whisper aprovecha algo que el modelo calcula de todos modos, la atención cruzada. Cuando el decodificador predice una palabra, algunas de sus cabezas miran el tramo de audio donde se dijo.

No lo hacen todas. OpenAI eligió para cada modelo unas cuantas cabezas cuya atención sigue el habla, y publica la lista con el nombre de *cabezas de alineamiento*. En whisper-tiny son seis, una en el tercer bloque del decodificador y cinco en el cuarto.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/alignment-light.png" width="760" alt="Cómo averigua Whisper cuándo se dijo cada palabra. Unas pocas cabezas de atención cruzada, las de alineamiento, miran la parte del sonido de la que sale cada token del texto. Su atención, con los tokens en vertical y los cuadros de audio en horizontal, forma una banda diagonal; el alineamiento temporal dinámico encuentra el camino que la recorre sin retroceder, y ese camino le da a cada palabra su comienzo y su final" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/alignment-dark.png" width="760" alt="Cómo averigua Whisper cuándo se dijo cada palabra. Unas pocas cabezas de atención cruzada, las de alineamiento, miran la parte del sonido de la que sale cada token del texto. Su atención, con los tokens en vertical y los cuadros de audio en horizontal, forma una banda diagonal; el alineamiento temporal dinámico encuentra el camino que la recorre sin retroceder, y ese camino le da a cada palabra su comienzo y su final" loading="lazy">

Pasamos el decodificador una vez por la transcripción del ejemplo y guardamos la atención cruzada de las 24 cabezas. La
fila de cada posición es la atención de la consulta que *predice el token siguiente*, de modo que las filas que nos
interesan empiezan en `<|notimestamps|>`, que es el que predice la primera palabra.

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

<img class="tfs-output" src="/assets/posts/arch/14/es/output-12.png" alt="Unas cabezas siguen el habla y otras no. Atención cruzada de las 24 cabezas del decodificador de whisper-tiny, cuatro bloques de seis, con los tokens de arriba abajo y el tiempo de izquierda a derecha. Las seis de alineamiento van enmarcadas y trazan una diagonal; también la trazan varias sin marco, y algunas miran a los mismos sitios con todos los tokens" loading="lazy">

Las seis cabezas enmarcadas dibujan una diagonal limpia. Cada token del texto atiende a un tramo corto del sonido, y los tokens que vienen después, a un sonido posterior. No son las únicas.

Algunas cabezas sin marco trazan diagonales igual de limpias, una de ellas ya en el primer bloque. Otras, como la 2 y la 5 del segundo bloque, atienden a los mismos pocos cuadros sea cual sea el token. La lista de OpenAI es una buena elección, pero también habrían servido otras.

Para convertir la atención en tiempos, el código de OpenAI hace cuatro cosas, y las copiamos. Los pesos de cada cabeza se estandarizan a lo largo de los tokens, para que un cuadro cuente cuando destaca para un token y no para todos. Un filtro de mediana de siete cuadros de ancho quita los picos aislados, y las seis cabezas se promedian.

Por último, el alineamiento temporal dinámico (DTW, por sus siglas en inglés) busca, de la esquina superior izquierda a la inferior derecha, el camino que reúne más atención. Solo puede moverse a la derecha, hacia abajo o en diagonal, es decir, las palabras van en orden y el tiempo nunca corre hacia atrás. Una palabra empieza donde el camino entra por primera vez en la fila de su primer token.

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

Esta es la atención media de las seis cabezas, con el sonido. Cada fila es un token; reproduzca la grabación, y el
cursor debería cruzar la celda brillante de cada fila en el momento en que se dice la palabra.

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

<figure class="tfs-audio-spec" markdown="0" data-x0="0.12" data-x1="0.985" data-duration="10.435"><div class="tfs-spec" style="position:relative;display:inline-block;max-width:100%;"><img src="/assets/posts/arch/14/es/output-13.png" loading="lazy" alt="Atención cruzada media de las cabezas de alineamiento de whisper-tiny en la frase de ejemplo, con el audio: una banda diagonal brillante de la primera palabra a la última" style="max-width:100%;cursor:pointer;display:block"><div class="tfs-playhead" style="position:absolute;top:5.2%;height:87.6%;width:2px;margin-left:-1px;background:#e8433a;opacity:0;pointer-events:none;"></div></div><audio controls preload="none" style="width:100%" src="/assets/posts/arch/14/output-13.mp3"></audio></figure>

Los tiempos son aproximados, porque esta atención es un subproducto de la transcripción y nadie la entrenó para marcar fronteras. *He* empieza en 0,00 aunque la voz entra medio segundo después, ya que el camino tiene que arrancar en la esquina, y *dinner,* se alarga hasta 2,82 porque la fila de la coma se queda con la pausa que sigue a la palabra.

Cuando importan los bordes exactos, como en unos subtítulos ajustados al fotograma, WhisperX vuelve a alinear la transcripción con un reconocedor de fonemas aparte. Para buscar dentro de una grabación, o para seguirla con la vista, basta la atención, que cuesta una pasada más del decodificador.

## 10. El reconocimiento de voz en 2026
{: id="10-where-speech-recognition-is-in-2026"}

**La familia de Whisper.** En diciembre de 2022 salió large-v2, el mismo modelo entrenado 2,5 veces más tiempo y con regularización<sup class="cite">[<a href="#ref-6" id="cite-11" data-ref="6" aria-label="Referencia 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>. En noviembre de 2023, large-v3 pasó de 80 bandas mel a 128, añadió un token para el cantonés y se entrenó con un millón de horas de audio etiquetado de manera aproximada y otros cuatro millones que etiquetó large-v2<sup class="cite">[<a href="#ref-6" id="cite-12" data-ref="6" aria-label="Referencia 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

En octubre de 2024, large-v3-turbo recortó el decodificador de 32 bloques a 4 y se ajustó solo para transcribir, así que no traduce<sup class="cite">[<a href="#ref-6" id="cite-13" data-ref="6" aria-label="Referencia 6: OpenAI (2022–2024). Release notes of large-v2, large-v3 and large-v3-turbo: #661, #1762, #2363. Hallucination reports: #928, #1873, #2372.">6</a>]</sup>.

Turbo siguió los pasos de Distil-Whisper, que deja congelado el codificador grande y destila el decodificador en dos bloques. Va unas seis veces más rápido, y su tasa de error queda a un punto o menos<sup class="cite">[<a href="#ref-11" id="cite-14" data-ref="11" aria-label="Referencia 11: Gandhi, S., von Platen, P., &amp; Rush, A. M. (2023). Distil-Whisper: robust knowledge distillation via large-scale pseudo labelling. arXiv.">11</a>]</sup>.

La mayoría de los servicios ejecuta Whisper sin PyTorch. Para eso están faster-whisper, hecho sobre CTranslate2 y con pesos de 8 bits; whisper.cpp, en C++ puro, para computadoras portátiles y teléfonos; y WhisperX, que transcribe por lotes con detector de voz y alineamiento de palabras.

**Quién ocupa ahora los primeros puestos.** En el Open ASR Leaderboard de Hugging Face, que en noviembre de 2026 ordena 69 modelos
por su media en inglés sobre nueve conjuntos de prueba, dos de ellos privados, whisper-large-v3 ocupa el puesto 48,
con una tasa de error media del 8,24% ([Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard),
v1.16.0).

Los primeros de la lista son de tres clases. Unos llevan un codificador Conformer, con convolución y atención en cada bloque, y un decodificador ligero; así son Canary, de NVIDIA, y Transcribe, de Cohere ([Srivastav et al., 2025](https://arxiv.org/abs/2510.06961) encontraron que esta pareja da la mejor exactitud media).

Otros prescinden del decodificador autorregresivo grande. Los modelos CTC no tienen ninguno, y a los transductores les queda una pequeña red de predicción. Entre ellos está Parakeet, de NVIDIA, que transcribe hasta 24 minutos de una pasada y en una GPU de centro de datos va miles de veces más rápido que el tiempo real.

Y luego están los modelos de lenguaje ampliados con audio, que reciben la salida de un codificador de audio igual que los de la lección 13 recibían las imágenes. Voxtral, de Mistral, usa para eso el codificador de Whisper large-v3<sup class="cite">[<a href="#ref-12" id="cite-15" data-ref="12" aria-label="Referencia 12: Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025). Voxtral. arXiv.">12</a>]</sup>, y del mismo modo están hechos Canary-Qwen, de NVIDIA, Granite Speech, de IBM, y Qwen3-ASR.

Cerca de un tercio de los modelos abiertos de la clasificación desciende todavía del codificador o de la arquitectura de Whisper.

**En directo.** Whisper necesita la ventana entera de 30 segundos antes de empezar, algo que sirve para archivos, pero no para subtítulos en vivo. Moonshine cambió la ventana fija por posiciones rotatorias y prescindió del relleno, y su segunda versión atiende dentro de una ventana deslizante para poder transcribir en directo<sup class="cite">[<a href="#ref-13" id="cite-16" data-ref="13" aria-label="Referencia 13: Jeffries, N., King, E., Kudlur, M., Nicholson, G., Wang, J., &amp; Warden, P. (2024). Moonshine: speech recognition for live transcription and voice commands. arXiv.">13</a>, <a href="#ref-14" id="cite-17" data-ref="14" aria-label="Referencia 14: Kudlur, M., King, E., Wang, J., &amp; Warden, P. (2026). Moonshine v2: ergodic streaming encoder ASR for latency-critical speech applications. arXiv.">14</a>]</sup>.

Los modelos de Kyutai y Voxtral Realtime tratan el reconocimiento como un flujo de texto que va detrás del audio con un retraso fijo<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Referencia 15: Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). Streaming sequence-to-sequence learning with delayed streams modeling. arXiv.">15</a>]</sup>.

La propia OpenAI anunció en agosto de 2026 que el modelo `whisper-1` de su API se apagará el 26 de febrero de 2027 y dará paso a modelos de transcripción más nuevos, cuya arquitectura no ha publicado ([registro de cambios de OpenAI](https://developers.openai.com/api/docs/changelog)).

**Licencias y datos.** El código y los pesos de Whisper tienen licencia MIT en GitHub; las fichas de Hugging Face ponen Apache 2.0 en todos los modelos menos en turbo, donde ponen MIT. Las dos licencias admiten el uso comercial.

LibriSpeech y FLEURS son CC BY 4.0. Common Voice, el mayor conjunto multilingüe reunido por voluntarios, dejó Hugging Face en octubre de 2025 y se distribuye solo a través del Mozilla Data Collective, para poder borrar las voces de quienes retiren su consentimiento. Con los conjuntos rusos hay que tener cuidado, porque Golos, de SberDevices, tiene licencia propia y Open STT no admite uso comercial.

El pasaporte de whisper-tiny:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/14/es/passport-light.png" width="760" alt="Pasaporte de whisper-tiny. Lo publicó OpenAI en septiembre de 2022, con licencia MIT para el código y los pesos. Transformer con 4 bloques de codificador y 4 de decodificador, de ancho 384. Entra audio, un espectrograma log-mel de 80 bandas y 30 segundos, 1500 posiciones del codificador. Sale texto en tokens de un BPE por bytes con 51 865 entradas, hasta 448 posiciones. Sabe transcribir, traducir al inglés, reconocer el idioma y poner marcas de tiempo. Se entrenó con 680 000 horas de audio de internet con transcripciones aproximadas. Sirve para habla limpia en muchos idiomas; no sirve para transcribir en directo, ni para silencios sin detector de voz, ni para actas literales" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/14/es/passport-dark.png" width="760" alt="Pasaporte de whisper-tiny. Lo publicó OpenAI en septiembre de 2022, con licencia MIT para el código y los pesos. Transformer con 4 bloques de codificador y 4 de decodificador, de ancho 384. Entra audio, un espectrograma log-mel de 80 bandas y 30 segundos, 1500 posiciones del codificador. Sale texto en tokens de un BPE por bytes con 51 865 entradas, hasta 448 posiciones. Sabe transcribir, traducir al inglés, reconocer el idioma y poner marcas de tiempo. Se entrenó con 680 000 horas de audio de internet con transcripciones aproximadas. Sirve para habla limpia en muchos idiomas; no sirve para transcribir en directo, ni para silencios sin detector de voz, ni para actas literales" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). [wav2vec 2.0: a framework for self-supervised learning of speech representations](https://arxiv.org/abs/2006.11477). *NeurIPS 2020*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). *ICML 2023*. Código y pesos: [openai/whisper](https://github.com/openai/whisper), MIT. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). [LibriSpeech: an ASR corpus based on public domain audio books](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf). *ICASSP 2015*. Datos: [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr), CC BY 4.0. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Conneau, A., Ma, M., Khanuja, S., et al. (2022). [FLEURS: few-shot learning evaluation of universal representations of speech](https://arxiv.org/abs/2205.12446). *IEEE SLT 2022*. Datos: [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). [A scale for the measurement of the psychological magnitude pitch](https://doi.org/10.1121/1.1915893). *Journal of the Acoustical Society of America*, 8(3), 185–190. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} OpenAI (2022–2024). Notas de publicación de large-v2, large-v3 y large-v3-turbo: [#661](https://github.com/openai/whisper/discussions/661), [#1762](https://github.com/openai/whisper/discussions/1762), [#2363](https://github.com/openai/whisper/discussions/2363). Informes de alucinaciones: [#928](https://github.com/openai/whisper/discussions/928), [#1873](https://github.com/openai/whisper/discussions/1873), [#2372](https://github.com/openai/whisper/discussions/2372). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). *ICASSP 2025*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Wang, Y., Alhmoud, A., Alsahly, S., Alqurishi, M., & Ravanelli, M. (2025). [Calm-Whisper: reduce Whisper hallucination on non-speech by calming crazy heads down](https://arxiv.org/abs/2505.12969). *Interspeech 2025*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). *FAccT 2024*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). [WhisperX: time-accurate speech transcription of long-form audio](https://arxiv.org/abs/2303.00747). *Interspeech 2023*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Gandhi, S., von Platen, P., & Rush, A. M. (2023). [Distil-Whisper: robust knowledge distillation via large-scale pseudo labelling](https://arxiv.org/abs/2311.00430). *arXiv*. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025). [Voxtral](https://arxiv.org/abs/2507.13264). *arXiv*. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Jeffries, N., King, E., Kudlur, M., Nicholson, G., Wang, J., & Warden, P. (2024). [Moonshine: speech recognition for live transcription and voice commands](https://arxiv.org/abs/2410.15608). *arXiv*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Kudlur, M., King, E., Wang, J., & Warden, P. (2026). [Moonshine v2: ergodic streaming encoder ASR for latency-critical speech applications](https://arxiv.org/abs/2602.12241). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). [Streaming sequence-to-sequence learning with delayed streams modeling](https://arxiv.org/abs/2509.08753). *arXiv*. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Srivastav, V., Zheng, S., Bezzam, E., et al. (2025). [Open ASR Leaderboard: towards reproducible and transparent multilingual and long-form speech recognition evaluation](https://arxiv.org/abs/2510.06961). *arXiv*. Clasificación: [hf-audio/open_asr_leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard).
{: .tfs-refs}

{% endraw %}
