---
layout: term
permalink: /glossary/eeg/
term: eeg
title: "EEG"
aka: "Electroencephalography"
seo_title: "What an EEG shows and how brain waves are read"
seo_description: "An EEG records the electricity of the brain through electrodes on the head. How a tiny answer is found in the noise, and what it says about sleep and epilepsy."
answer: "An EEG, or electroencephalogram, is a recording of the electrical activity of the brain made through electrodes on the head. It needs no operation and follows changes to a thousandth of a second. In exchange it shows only roughly where in the brain they happen."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "How recordings of the brain are used to look for consciousness"
sources:
  - "Berger, H. (1929). [Über das Elektrenkephalogramm des Menschen](https://doi.org/10.1007/BF01797193). Archiv für Psychiatrie und Nervenkrankheiten, 87(1), 527–570."
  - "Kutas, M., & Hillyard, S. A. (1980). [Reading senseless sentences: brain potentials reflect semantic incongruity](https://doi.org/10.1126/science.7350657). Science, 207(4427), 203–205."
near: [neural-oscillations, fmri, rem-sleep, law-of-large-numbers]
og_image: https://modelsofmind.com/assets/img/glossary/card-eeg.png
og_image_alt: "What an EEG shows and how brain waves are read"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/eeg.liquid %}

## What the electrodes catch

One nerve cell is far too quiet to be heard through the skull. But in the cortex millions of large cells stand side by side like trees in a forest. When many of them get signals at the same moment, their weak currents add up. This sum reaches the skin of the head.

It is measured in microvolts, which are millionths of a volt. An ordinary battery gives 1.5 volts, that is, tens of thousands of times more. So the signal is amplified, and the person is asked not to blink or clench the teeth. The muscles of the face are much louder than the brain.

The first human EEG was recorded by the German psychiatrist Hans Berger in 1924. He doubted for five years whether it was really the brain, and published the result only in 1929.

## Waves that change with our state

Berger noticed that when a person closes the eyes and relaxes, an even wave appears at the back of the head, about ten swings a second. When the eyes open, it fades. It is called the alpha rhythm, and it is the best known of the [rhythms of the brain](/glossary/neural-oscillations/).

In deep sleep the waves become slow and high. In [REM sleep](/glossary/rem-sleep/) they look almost as they do in a waking person. In an epileptic seizure thousands of cells fire together, and sharp peaks appear. This is why the EEG is used to diagnose epilepsy and to tell the stages of sleep.

## How a small answer is found

Suppose we want to know how the brain reacts to a short beep. The reaction is several times weaker than everything else that is going on in the brain. So the beep is repeated many times, and the recordings are averaged. Let us check it on a model in which the brain responds 300 milliseconds after the beep.

```python
import numpy as np

rng = np.random.default_rng(2)
time = np.arange(0, 600, 2)                                     # milliseconds after a beep
answer = 5 * np.exp(-((time - 300) / 60) ** 2)                  # what the brain really does: a wave of 5 microvolts at 300 ms

def record():
    """One recording: the answer drowns in the other activity of the brain, which is four times stronger."""
    noise = np.convolve(rng.normal(size=len(time) + 40), np.ones(20) / 20 ** 0.5, "same")[20:-20]
    return answer + 20 * noise

for repeats in (1, 10, 100, 1000):
    mean = np.mean([record() for _ in range(repeats)], axis=0)
    peak = time[mean.argmax()]
    rest = mean[time < 150].std()
    print(f"{repeats:4d} beeps: highest point at {peak:3d} ms, noise {rest:4.1f} microvolts")
```

<pre class="gl-out" markdown="0"><code>   1 beeps: highest point at 408 ms, noise 11.8 microvolts
  10 beeps: highest point at 342 ms, noise  4.9 microvolts
 100 beeps: highest point at 328 ms, noise  1.1 microvolts
1000 beeps: highest point at 304 ms, noise  0.5 microvolts</code></pre>

In a single recording the highest point is an accident. After a hundred beeps the noise is ten times weaker, and after a thousand the peak is almost where it should be, at 300 milliseconds. The same law works in polls and in coin tossing, and it is called the [law of large numbers](/glossary/law-of-large-numbers/).

## What was learned in this way

In 1980 Marta Kutas and Steven Hillyard gave people sentences with a strange ending, such as “He spread the warm bread with socks”. About 400 milliseconds after the strange word a wave appeared that an ordinary word does not give. The person hasn’t yet had time to show surprise, but the brain has already noticed.

## What an EEG cannot do

It is hard to say from an EEG where exactly the signal arose. The skull smears it, and one electrode hears a large area at once. For questions about the place [fMRI](/glossary/fmri/) is better, but it is hundreds of times slower.

An EEG also doesn’t read thoughts. It can show that a person is asleep, has heard a sound or is having a seizure. What exactly the person is thinking about can’t be seen in it.
