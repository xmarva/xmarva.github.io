---
layout: term
permalink: /es/glossary/fourier-transform/
term: fourier-transform
title: "Transformada de Fourier"
aka: "Fourier transform, FFT, espectro"
seo_title: "Transformada de Fourier, el sonido dividido en ondas"
seo_description: "La transformada de Fourier halla de qué ondas simples está hecha una señal. Dos notas ocultas en un ruido fuerte en Python, la fórmula en palabras y su uso."
answer: "La transformada de Fourier toma una señal complicada y halla de qué ondas simples está hecha. Cada onda tiene una frecuencia, es decir, cuántas veces oscila por segundo, y una fuerza. Un acorde de piano se convierte en una lista de notas, y una línea que salta, en unos pocos picos claros. Se usa en los servicios de música, en los aparatos de resonancia y en la compresión de fotos, y es lo primero que se hace con el sonido antes de reconocer el habla."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Qué hace primero con el sonido un modelo de voz"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Las frecuencias de RoPE y qué pasa con ellas en un texto largo"
sources:
  - "Cooley, J. W., & Tukey, J. W. (1965). [An algorithm for the machine calculation of complex Fourier series](https://doi.org/10.1090/S0025-5718-1965-0178586-1). Mathematics of Computation, 19(90), 297–301."
  - "Heideman, M. T., Johnson, D. H., & Burrus, C. S. (1984). [Gauss and the history of the fast Fourier transform](https://doi.org/10.1109/MASSP.1984.1162257). IEEE ASSP Magazine, 1(4), 14–21."
near: [mel-spectrogram, positional-encoding, convolution, dot-product]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-fourier-transform.png
og_image_alt: "Transformada de Fourier, el sonido dividido en ondas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/fourier-transform.liquid %}

## Dos notas en el ruido

Un sonido es una vibración del aire. Un micrófono mide la presión miles de veces por segundo y anota una fila de números. Hagamos un segundo de sonido con dos notas. Una oscila 440 veces por segundo, es la nota *la* con la que afinan las orquestas. La otra oscila 660 veces y tiene la mitad de fuerza. Luego añadimos un ruido más fuerte que las dos.

```python
import numpy as np

rate = 8000                                          # measurements in a second
time = np.arange(rate) / rate
sound = 1.0 * np.sin(2 * np.pi * 440 * time) + 0.5 * np.sin(2 * np.pi * 660 * time)
sound += np.random.default_rng(0).normal(0, 1, rate)          # loud noise

strength = np.abs(np.fft.rfft(sound)) / (rate / 2)
for f in np.argsort(strength)[::-1][:4]:
    print(f"{f:4} waves a second   strength {strength[f]:.2f}")
```

<pre class="gl-out" markdown="0"><code> 440 waves a second   strength 0.99
 660 waves a second   strength 0.48
3107 waves a second   strength 0.07
  40 waves a second   strength 0.06</code></pre>

*Waves a second* son ondas por segundo, y *strength*, la fuerza. En la fila de 8000 números no se ve nada a simple vista. La transformada de Fourier encuentra dos ondas, 440 con una fuerza de 0,99 y 660 con una de 0,48. Habíamos puesto 1 y 0,5. Todas las demás son al menos seis veces más débiles, son el ruido repartido en una capa fina por todas las frecuencias.

## Cómo lo hace

Para saber si en un sonido hay una onda de 440 oscilaciones, multiplique el sonido por esa onda, punto por punto, y súmelo todo. Si la onda está, las subidas coinciden con subidas y las bajadas con bajadas, y los productos son positivos. La suma sale grande. Si no está, los productos son unas veces positivos y otras negativos, y se anulan.

Es el [producto escalar](/glossary/dot-product/), una comprobación de cuánto se parecen dos filas de números. La transformada de Fourier hace esta comprobación con ondas de todas las frecuencias.

$$X_k = \sum_{n=0}^{N-1} x_n\, e^{-2\pi i\, k n / N}$$

Aquí $$x_n$$ son las mediciones, $$N$$, cuántas hay, $$k$$, el número de la frecuencia, y $$X_k$$, la respuesta para ella. La expresión con $$e$$ es una manera compacta de escribir dos ondas a la vez, un seno y un coseno. Hacen falta dos porque la onda del sonido puede empezar en cualquier momento, y sus subidas pueden no coincidir con las del seno. Entonces la detecta el coseno.

## La versión rápida

Si se sigue la fórmula al pie de la letra, un millón de mediciones exige un billón de multiplicaciones. En 1965 James Cooley y John Tukey publicaron un método que necesita unos 20 millones, la FFT. Reutiliza sumas ya calculadas. En cálculos así de rápidos se apoyan la telefonía digital y la música por internet. Más tarde se supo que Carl Friedrich Gauss había hallado el mismo truco hacia 1805, cuando calculaba las órbitas de los asteroides.

El propio Joseph Fourier estudiaba el calor. En 1807 afirmó que cualquier curva se puede formar con senos y cosenos, y los mejores matemáticos de la época no le creyeron.

## Dónde aparece en la IA

**El habla.** Whisper y otros modelos parecidos no reciben el sonido en bruto. Se corta en trozos de 25 milisegundos, cada uno se divide en frecuencias, y sale una imagen del sonido, un [espectrograma mel](/glossary/mel-spectrogram/).

**La posición de una palabra.** El primer transformer describía el lugar de una palabra en el texto con un conjunto de senos de frecuencias distintas, como cuenta la página sobre la [codificación posicional](/glossary/positional-encoding/).

**Las convoluciones.** Una [convolución](/glossary/convolution/) con una ventana muy ancha es más fácil de calcular a través de las frecuencias, donde se convierte en una multiplicación común.

**El cerebro.** Los ritmos de un registro de la actividad eléctrica del cerebro se encuentran de la misma manera.
