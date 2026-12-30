---
layout: term
permalink: /glossary/fourier-transform/
term: fourier-transform
title: "Fourier transform"
aka: "FFT, spectrum"
seo_title: "Fourier transform, how a sound is split into waves"
seo_description: "The Fourier transform finds which simple waves a signal is made of. Two notes hidden in noise in Python, the formula in words, and its use in speech models."
answer: "The Fourier transform takes a complicated signal and finds which simple waves it consists of. Each wave has a frequency, that is, how many times it swings in a second, and a strength. A chord on a piano becomes a list of notes, and a jagged line becomes a few clear spikes. It is used in music services, in MRI scanners, in the compression of photos, and it is the first thing done to sound before it reaches a speech recognition model."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "What a speech model does with sound first"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "The frequencies in RoPE and what happens to them in a long text"
sources:
  - "Cooley, J. W., & Tukey, J. W. (1965). [An algorithm for the machine calculation of complex Fourier series](https://doi.org/10.1090/S0025-5718-1965-0178586-1). Mathematics of Computation, 19(90), 297–301."
  - "Heideman, M. T., Johnson, D. H., & Burrus, C. S. (1984). [Gauss and the history of the fast Fourier transform](https://doi.org/10.1109/MASSP.1984.1162257). IEEE ASSP Magazine, 1(4), 14–21."
near: [mel-spectrogram, positional-encoding, convolution, dot-product]
og_image: https://modelsofmind.com/assets/img/glossary/card-fourier-transform.png
og_image_alt: "Fourier transform, how a sound is split into waves"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/fourier-transform.liquid %}

## Two notes in the noise

A sound is a vibration of the air. A microphone measures the pressure thousands of times a second and writes down a row of numbers. Let us make a second of sound from two notes. One swings 440 times a second, this is the A to which orchestras tune. The other swings 660 times and is half as strong. Then we add noise louder than both.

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

In the row of 8,000 numbers nothing can be seen by eye. The Fourier transform finds two waves, 440 with a strength of 0.99 and 660 with a strength of 0.48. We put in 1 and 0.5. All the others are at least six times weaker, they are the noise spread thinly over all the frequencies.

## How it does it

To find out whether there is a wave of 440 swings in a sound, multiply the sound by such a wave, point by point, and add everything up. If the wave is there, the rises coincide with rises and the falls with falls, and the products are positive. The sum comes out large. If it isn’t there, the products are positive and negative by turns and cancel out.

This is the [dot product](/glossary/dot-product/), a check of how similar two rows of numbers are. The Fourier transform does this check with waves of every frequency.

$$X_k = \sum_{n=0}^{N-1} x_n\, e^{-2\pi i\, k n / N}$$

Here $$x_n$$ are the measurements, $$n$$ is the number of the measurement, $$N$$ is how many there are in all, $$k$$ is the number of the frequency, and $$X_k$$ is the answer for it. The expression with $$e$$ is a compact way to write two waves at once, a sine and a cosine. Two are needed because the wave in the sound may begin at any moment, and its rises may miss the rises of the sine. Then the cosine will catch it.

## The fast version

If one follows the formula directly, a million measurements take a trillion multiplications. In 1965 James Cooley and John Tukey published the fast Fourier transform, or FFT, which needs about 20 million. It reuses sums that have already been counted. Digital telephony and music streaming rely on such fast calculations. Later it turned out that Carl Friedrich Gauss had found the same trick around 1805, when he was calculating the orbits of asteroids.

Joseph Fourier himself was studying heat. In 1807 he claimed that any curve can be put together from sines and cosines, and the best mathematicians of the time didn’t believe him.

## Where it turns up in AI

**Speech.** Whisper and similar models don’t receive raw sound. It is cut into pieces of 25 milliseconds, each is split into frequencies, and the result is a picture of the sound, a [mel spectrogram](/glossary/mel-spectrogram/).

**Position of a word.** The first transformer described the place of a word in a text with a set of sines of different frequencies, see [positional encoding](/glossary/positional-encoding/).

**Convolutions.** A [convolution](/glossary/convolution/) with a very wide window is easier to calculate through frequencies, there it turns into ordinary multiplication.

**The brain.** The rhythms in a recording of the brain’s electrical activity are found in the same way.
