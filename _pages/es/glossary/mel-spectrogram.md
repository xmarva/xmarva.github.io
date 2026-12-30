---
layout: term
permalink: /es/glossary/mel-spectrogram/
term: mel-spectrogram
title: "Espectrograma mel"
aka: "Mel spectrogram, log-mel"
seo_title: "Espectrograma mel, una imagen del sonido para una red"
seo_description: "Un espectrograma mel convierte el sonido en una imagen, con el tiempo a lo ancho y el tono en vertical. Cómo se calcula y por qué su escala es desigual."
answer: "Un espectrograma mel es una imagen del sonido. El tiempo va de izquierda a derecha, abajo están los sonidos graves y arriba los agudos, y el brillo muestra con qué fuerza suena cada tono en cada momento. El tono se marca como lo oye una persona, con más lugar para los sonidos graves y menos para los agudos. Los programas de reconocimiento del habla, por ejemplo Whisper, leen esta imagen en lugar del propio sonido."
draw:
  label: "Cuántos números describen dos segundos de sonido. 32 000 en la propia grabación, 2376 en el espectrograma mel de nuestro ejemplo."
  rows:
    - { name: "grabación", width: 100, text: "32 000", rest: true }
    - { name: "imagen", width: 7, text: "2376" }
  note: "Cuántos números describen dos segundos de sonido, en la propia grabación y en el espectrograma mel del ejemplo de abajo, con 198 momentos y 12 bandas de tonos."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Cómo el habla se vuelve una imagen y cómo la lee Whisper"
sources:
  - "Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. Journal of the Acoustical Society of America, 8(3), 185–190."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [word-error-rate, vision-transformer, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mel-spectrogram.png
og_image_alt: "Espectrograma mel, una imagen del sonido para una red"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué no darle a la red el propio sonido

Una grabación es una larga fila de números que muestra cómo cambia la presión del aire. Para el reconocimiento del habla suelen ser 16 000 por segundo. Si una persona dice dos veces la misma palabra, las filas serán distintas casi en todas partes, aunque al oído sea la misma palabra.

Lo que se mantiene parecido es qué tonos suenan en cada momento. En la vocal «a» son unos, y en «s», otros. Eso es lo que muestra la imagen.

## Cómo se hace

1. **El sonido se corta en trozos cortos**, de 25 milésimas de segundo, y cada 10 milésimas empieza uno nuevo. En tan poco tiempo el sonido casi no cambia.
2. **Cada trozo se descompone en tonos.** Lo hace la transformada de Fourier, un cálculo que muestra cuánto hay de cada frecuencia en el sonido. La frecuencia es el número de vibraciones por segundo, se mide en hercios, y cuanto mayor es, más agudo es el sonido.
3. **Las frecuencias se reúnen en bandas** según la escala mel.
4. **Se toma el logaritmo de la fuerza.** Para el oído un sonido débil y otro mil veces más fuerte no parecen tan distintos, y el logaritmo reduce de forma parecida las diferencias grandes, así que «mil veces más» se convierte en «3 más».

## La escala mel

La diferencia entre 200 y 300 hercios se nota con facilidad, y la que hay entre 7000 y 7100 es mucho más difícil de oír. La escala mel (de la palabra *melody*, «melodía») lo tiene en cuenta.

$$m = 2595 \cdot \log_{10}\!\left(1 + \frac{f}{700}\right)$$

Aquí $$f$$ es la frecuencia en hercios, y $$m$$, la altura del tono en mels. Los pasos iguales en mels se oyen más o menos iguales. En el ejemplo de abajo los centros de dos bandas vecinas están a unos 180 hercios en los graves y a más de 1200 en los agudos.

## Un zumbido y un silbido

Hagamos dos segundos de sonido, un zumbido grave de 150 hercios y un silbido que sube de 400 a 4000. Después dibujamos un espectrograma mel con signos. Del sonido más débil al más fuerte son un espacio, un punto (.), el signo de dos puntos (:), la letra o, la O mayúscula y @.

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

A la izquierda está la frecuencia del centro de cada banda. El zumbido dio una línea horizontal en la banda más baja y otra más débil en la banda vecina, la de 332 Hz, porque en un trozo corto no se puede determinar una frecuencia con exactitud y esta se reparte un poco.

El silbido dio una línea que sube. Se curva, aunque la frecuencia crecía de manera uniforme, porque las bandas de arriba son más anchas y el silbido se queda más tiempo en cada una.

En el sonido había 32 000 números, y en la imagen, 198 × 12 = 2376.

## Dónde se usa

**Reconocimiento del habla.** Whisper, de OpenAI, toma 30 segundos de sonido, 480 000 números, y hace con ellos una imagen de 3000 momentos y 80 bandas (128 en la versión large-v3). Para la red esa imagen es una fila de momentos, y la lee de forma parecida a como otras redes leen las palabras de una oración.

**Síntesis de voz y música.** Aquí todo va al revés. Una red dibuja un espectrograma mel, y otra, llamada vocoder, lo convierte en sonido. No se puede recuperar el sonido exacto, porque la imagen no guarda cómo estaban desplazadas las ondas en el tiempo.

**Reconocimiento de cantos de aves, ruidos de motor y tos.** Los métodos pensados para fotos se pueden aplicar al sonido.

Si toma un modelo ya hecho, haga la imagen con los mismos ajustes con que se entrenó ese modelo. El número de bandas, la longitud del trozo y la fórmula de la escala cambian de una biblioteca a otra, y con los equivocados el modelo se equivoca sin ningún aviso.
