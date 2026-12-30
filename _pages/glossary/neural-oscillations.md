---
layout: term
permalink: /glossary/neural-oscillations/
term: neural-oscillations
title: "Neural oscillations"
aka: "Brain waves, brain rhythms"
seo_title: "Neural oscillations, what brain waves are and do"
seo_description: "Neural oscillations, or brain waves, appear when many nerve cells are active in one rhythm. Alpha, theta, delta and gamma, and a model in Python."
answer: "Neural oscillations are rhythms that arise when many nerve cells become active and fall silent together. They are also called brain waves. They can be recorded by electrodes on the head. By the number of waves in a second they are divided into delta, theta, alpha, beta and gamma. When cells work in one rhythm, their signals arrive together and are heard better."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "How rhythm may bind separate features into one thing"
sources:
  - "Buzsáki, G., & Draguhn, A. (2004). [Neuronal oscillations in cortical networks](https://doi.org/10.1126/science.1099745). Science, 304(5679), 1926–1929."
  - "Fries, P. (2015). [Rhythms for Cognition: Communication through Coherence](https://doi.org/10.1016/j.neuron.2015.09.034). Neuron, 88(1), 220–235."
  - "Ngo, H. V., Martinetz, T., Born, J., & Mölle, M. (2013). [Auditory closed-loop stimulation of the sleep slow oscillation enhances memory](https://doi.org/10.1016/j.neuron.2013.03.006). Neuron, 78(3), 545–553."
  - "Ingendoh, R. M., Posny, E. S., & Heine, A. (2023). [Binaural beats to entrain the brain? A systematic review of the effects of binaural beat stimulation on brain oscillatory activity, and the implications for psychological research and intervention](https://doi.org/10.1371/journal.pone.0286023). PloS One, 18(5), e0286023."
near: [eeg, binding-problem, memory-consolidation, selective-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-neural-oscillations.png
og_image_alt: "Neural oscillations, what brain waves are and do"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/neural-oscillations.liquid %}

## Close your eyes

In 1924 the German psychiatrist Hans Berger was the first to record the electricity of a human brain with electrodes on the head. He published it five years later, and at first hardly anyone believed him.

One of his discoveries can be seen by anyone who has such a device. When a person closes their eyes and relaxes, clear waves appear at the back of the head, about ten a second. When the eyes open, they disappear. Berger called them alpha, since they were the first.

| Rhythm | Waves a second | When it is strong |
|---|---|---|
| delta | 1–4 | deep sleep |
| theta | 4–8 | drowsiness, remembering, a rat exploring a place |
| alpha | 8–13 | eyes closed, calm |
| beta | 13–30 | movement is being held back, ordinary wakefulness |
| gamma | over 30 | work of small groups of cells |

These borders are only a convention. There are no sharp lines in the brain itself.

## Why shout in chorus

One signal can hardly excite a cell. Several dozen have to arrive almost at once. Let us check how much the rhythm helps. A hundred cells send one pulse each. In the first case at any moment within 25 milliseconds, in the second all of them around the same time.

```python
import numpy as np

rng = np.random.default_rng(0)
senders, window, needed = 100, 4, 25                # the receiver adds up what comes within 4 ms, and needs 25 pulses

def strongest(times):
    return max(((times >= t) & (times < t + window)).sum() for t in np.arange(-20, 45, 0.5))

scattered = [strongest(rng.uniform(0, 25, senders)) for _ in range(1000)]
together = [strongest(rng.normal(12, 3, senders)) for _ in range(1000)]
for name, peaks in (("each at its own time", scattered), ("in one rhythm", together)):
    print(f"{name:21s} at most {np.mean(peaks):4.1f} pulses at once, the receiver answers in {np.mean(np.array(peaks) >= needed):.0%} of cases")
```

<pre class="gl-out gl-told" markdown="0"><code>each at its own time  at most 23.2 pulses at once, the receiver answers in 24% of cases
in one rhythm         at most 51.9 pulses at once, the receiver answers in 100% of cases</code></pre>

The number of pulses is the same. But scattered ones reach the needed strength in 24% of cases, while those in one rhythm always do. So by getting into rhythm, a group of cells can make itself heard without spending more energy. According to one hypothesis, this is how [attention](/glossary/selective-attention/) works. The cells that deal with the important thing start to work more in step.

## Cause or noise?

There has been a long argument about this. A stadium makes a hum too, but the hum isn’t what people came for. Perhaps brain waves only accompany the work of cells?

There are arguments for their usefulness. In sleep slow waves and the replay of memories go together, and if they are made stronger with quiet clicks in time with them, people remember word pairs better in the morning. On the other hand, the idea that gamma waves bind a colour and a shape into one object hasn’t been proved. There is more about it on the page about the [binding problem](/glossary/binding-problem/).

## About devices that “tune the brain”

Headphones with “alpha waves” and apps with binaural sounds promise focus and calm. Some studies did find a benefit, but they are small and contradict one another, and a 2023 review couldn’t even confirm that such sounds reliably change the waves of the brain. Alpha waves do appear when we are calm. It doesn’t follow that by making the waves we make the calm.
