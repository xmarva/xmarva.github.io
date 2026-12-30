---
layout: term
permalink: /glossary/mel-spectrogram/
term: mel-spectrogram
title: "Mel spectrogram"
aka: "Log-mel spectrogram"
seo_title: "Mel spectrogram, a picture of sound for a network"
seo_description: "A mel spectrogram turns sound into a picture where time runs across and pitch goes up. How it is calculated, why the scale is uneven, and code in NumPy."
answer: "A mel spectrogram is a picture of sound. Time runs from left to right, the pitch goes from low sounds at the bottom to high ones at the top, and the brightness shows how loud each pitch is at each moment. The pitch is marked as people hear it, with more room for low sounds and less for high ones. Speech recognition programs, for example Whisper, read this picture in place of the sound itself."
draw:
  label: "How many numbers describe two seconds of sound. 32,000 in the recording itself, 2,376 in the mel spectrogram of our example."
  rows:
    - { name: "recording", width: 100, text: "32,000", rest: true }
    - { name: "spectrogram", width: 7, text: "2,376" }
  note: "How many numbers describe two seconds of sound, in the recording itself and in the mel spectrogram from the example below with its 198 moments and 12 pitches."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "How speech becomes a picture and how Whisper reads it"
sources:
  - "Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. Journal of the Acoustical Society of America, 8(3), 185–190."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [word-error-rate, vision-transformer, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-mel-spectrogram.png
og_image_alt: "Mel spectrogram, a picture of sound for a network"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why not give the network the sound itself

A recording is a long row of numbers, how the pressure of the air changes. For speech recognition there are usually 16,000 of them a second. If one person says the same word twice, the rows will differ almost everywhere, though to the ear it is the same word.

What stays alike is which pitches sound at each moment. In the vowel “a” they are of one kind, in “sh” of another. This is what the picture shows.

## How it is made

1. **The sound is cut into short pieces**, of 25 thousandths of a second, with a new one beginning every 10 thousandths. In such a short time the sound hardly changes.
2. **Each piece is decomposed into pitches.** This is done by the Fourier transform, a calculation that shows how much of each frequency there is in the sound. A frequency is the number of vibrations a second, it is measured in hertz, and the higher the frequency, the higher the sound.
3. **The frequencies are gathered into bands** by the mel scale.
4. **The logarithm of the loudness is taken.** The ear hears a quiet sound and a sound a thousand times stronger as not very far apart, and the logarithm shrinks large differences in the same way, “a thousand times more” becomes “3 more”.

## The mel scale

People notice the difference between 200 and 300 hertz easily, and the one between 7,000 and 7,100 is much harder to hear. The mel scale (from the word *melody*) takes this into account.

$$m = 2595 \cdot \log_{10}\!\left(1 + \frac{f}{700}\right)$$

Here $$f$$ is the frequency in hertz, and $$m$$ is the height in mels. Steps that are equal in mels are heard as roughly equal. In the example below the middles of neighbouring bands are about 180 hertz apart at the bottom and more than 1,200 at the top.

## A hum and a whistle

Let us make two seconds of sound, a low hum of 150 hertz and a whistle that rises from 400 to 4,000. Then we draw a mel spectrogram with characters. From quiet to loud they are a space, a dot, a colon, o, O and @.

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

On the left there is the frequency in the middle of each band. The hum gave a straight line in the lowest band and a weaker one in the band next to it, 332 Hz, because in a short piece a frequency can’t be found exactly and spreads a little. The whistle gave a line that goes up. It bends, although the frequency grew evenly, because the bands at the top are wider, and the whistle stays longer in each.

There were 32,000 numbers of sound, and the picture has 198 × 12 = 2,376.

## Where it is used

**Speech recognition.** Whisper from OpenAI takes 30 seconds of sound, 480,000 numbers, and makes a picture of them with 3,000 moments and 80 bands (128 in the version large-v3). To the network this picture is a row of moments, and it reads them much as other networks read the words of a sentence.

**Synthesis of speech and music.** Here everything goes the other way round. The network draws a mel spectrogram, and another one, a vocoder, turns it into sound. One can’t get the sound back exactly, because the picture doesn’t keep how the waves were shifted in time.

**Recognition of birds, engines, a cough.** Methods that were made for photos can be applied to sound.

If you use a pretrained model, make the picture with its own settings. The number of bands, the length of a piece and the formula of the scale differ from one library to another, and with the wrong ones a model makes mistakes without any warning.
