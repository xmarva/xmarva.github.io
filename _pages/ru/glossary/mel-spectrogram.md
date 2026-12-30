---
layout: term
permalink: /ru/glossary/mel-spectrogram/
term: mel-spectrogram
title: "Мел-спектрограмма"
aka: "Mel spectrogram, log-mel"
seo_title: "Мел-спектрограмма, картинка звука для нейросети"
seo_description: "Мел-спектрограмма превращает звук в картинку, где время идёт вправо, а высота звука вверх. Как её считают, зачем неравномерная шкала, пример на NumPy."
answer: "Мел-спектрограмма — это картинка звука. Время на ней идёт слева направо, внизу низкие звуки, вверху высокие, а яркость показывает, насколько громко звучит каждая высота в каждый момент. Высоту размечают так, как её слышит человек, низким звукам отводят больше места, высоким меньше. Программы распознавания речи, например Whisper, читают эту картинку вместо самого звука."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Как речь становится картинкой и как её читает Whisper"
sources:
  - "Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. Journal of the Acoustical Society of America, 8(3), 185–190."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [word-error-rate, vision-transformer, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mel-spectrogram.png
og_image_alt: "Мел-спектрограмма, картинка звука для нейросети"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/mel-spectrogram.liquid %}

## Почему не дать сети сам звук

Запись — это длинный ряд чисел, то, как меняется давление воздуха. Для распознавания речи обычно берут 16 000 чисел в секунду. Если один человек дважды произнесёт одно слово, ряды будут отличаться почти везде, хотя на слух это то же слово.

Похожим остаётся другое, какие высоты звучат в каждый момент. У гласной «а» они одни, у «ш» другие. Это и показывает картинка.

## Как её делают

1. **Звук режут на короткие куски** по 25 тысячных секунды, причём новый начинается каждые 10 тысячных. За такое время звук почти не меняется.
2. **Каждый кусок раскладывают на высоты.** Это делает преобразование Фурье, вычисление, которое показывает, сколько в звуке каждой частоты. Частота — это число колебаний в секунду, её измеряют в герцах, и чем она больше, тем выше звук.
3. **Частоты собирают в полосы** по шкале мел.
4. **Берут логарифм громкости.** Для уха тихий звук и звук в тысячу раз сильнее отличаются не так уж сильно, и логарифм так же сжимает большие различия, вместо «в тысячу раз больше» получается «больше на 3».

## Шкала мел

Разницу между 200 и 300 герцами люди замечают легко, а между 7000 и 7100 гораздо труднее. Шкала мел (от слова *melody*, «мелодия») это учитывает.

$$m = 2595 \cdot \log_{10}\!\left(1 + \frac{f}{700}\right)$$

Здесь $$f$$ — частота в герцах, а $$m$$ — высота в мелах. Шаги, равные в мелах, слышатся примерно равными. В примере ниже середины соседних полос внизу разделяют около 180 герц, а вверху больше 1200.

## Гул и свист

Сделаем две секунды звука, низкий гул в 150 герц и свист, который поднимается от 400 до 4000. Потом нарисуем мел-спектрограмму знаками. От тихого к громкому они идут так: пробел, точка, двоеточие, o, O, @.

```python
import numpy as np

rate = 16_000                                             # 16,000 numbers a second
t = np.arange(2 * rate) / rate
hum = np.sin(2 * np.pi * 150 * t)                         # a low hum, 150 vibrations a second
whistle = np.sin(2 * np.pi * (400 * t + 900 * t ** 2))    # a whistle that rises from 400 to 4,000
sound = hum + 0.5 * whistle

window = 400                                              # 25 thousandths of a second
pieces = np.lib.stride_tricks.sliding_window_view(sound, window)[::160] * np.hanning(window)
power = np.abs(np.fft.rfft(pieces)) ** 2                  # how much of each pitch there is in a piece

mel = lambda hz: 2595 * np.log10(1 + hz / 700)
hz = lambda m: 700 * (10 ** (m / 2595) - 1)
bands = 12
edges = hz(np.linspace(0, mel(8000), bands + 2))          # equal steps for the ear
pitch = np.fft.rfftfreq(window, 1 / rate)
filters = np.stack([np.interp(pitch, edges[i:i + 3], [0, 1, 0]) for i in range(bands)])
picture = np.log10(power @ filters.T + 1e-3)

print(len(sound), "numbers of sound ->", picture.shape, "numbers of the picture")
shades = " .:oO@"
low, high = picture.max() - 4, picture.max()
for band in reversed(range(bands)):
    row = np.clip((picture[::5, band] - low) / (high - low), 0, 1) * (len(shades) - 1)
    print(f"{edges[band + 1]:5.0f} Hz |" + "".join(shades[int(v)] for v in row) + "|")
```

<pre class="gl-out" markdown="0"><code>32000 numbers of sound -&gt; (198, 12) numbers of the picture
 6467 Hz |                                        |
 5204 Hz |                                        |
 4164 Hz |                                .oooooOO|
 3307 Hz |                         ooooOOOOOOOOooo|
 2601 Hz |                  :oooOOOOOOoooo:       |
 2019 Hz |             oooOOOOOooo:               |
 1540 Hz |        :ooOOOOooo.                     |
 1145 Hz |    .ooOOOooo                           |
  820 Hz | .ooOOOo:                               |
  552 Hz |oOOoo                                   |
  332 Hz |Oooooooooooooooooooooooooooooooooooooooo|
  150 Hz |@OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO|</code></pre>

Слева частота в середине каждой полосы. Гул дал ровную линию в самой нижней полосе и более слабую в соседней, 332 Hz, потому что в коротком куске частоту нельзя определить точно и она немного расплывается. Свист дал линию, которая идёт вверх. Она изгибается, хотя частота росла равномерно, потому что верхние полосы шире и свист задерживается в каждой дольше.

В звуке было 32 000 чисел, а в картинке 198 × 12 = 2376.

## Где она нужна

**Распознавание речи.** Whisper от OpenAI берёт 30 секунд звука, 480 000 чисел, и делает из них картинку, где 3000 моментов и 80 полос (в версии large-v3 их 128). Для сети эта картинка — ряд моментов, и она читает их примерно так, как другие сети читают слова предложения.

**Синтез речи и музыки.** Здесь всё идёт в обратную сторону. Сеть рисует мел-спектрограмму, а другая сеть, вокодер, превращает её в звук. Точно вернуть звук нельзя, потому что картинка не хранит, как волны были сдвинуты по времени.

**Распознавание птиц, моторов, кашля.** Способы, придуманные для фотографий, можно применить к звуку.

Если вы берёте готовую модель, делайте картинку с её настройками. Число полос, длина куска и формула шкалы в разных библиотеках разные, и с неверными модель ошибается без всякого предупреждения.
