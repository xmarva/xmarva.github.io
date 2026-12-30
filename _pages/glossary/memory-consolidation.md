---
layout: term
permalink: /glossary/memory-consolidation/
term: memory-consolidation
title: "Memory consolidation"
aka: "Systems consolidation"
seo_title: "Memory consolidation, why we need sleep to remember"
seo_description: "Memory consolidation turns a fresh memory into a lasting one. How the brain repeats the day during sleep, and why neural networks forget without repetition."
answer: "Memory consolidation is the process by which a fresh, fragile memory becomes a lasting one. The hippocampus remembers an event at once and then, mostly in deep sleep, replays it to the cortex many times. The cortex learns slowly, but in the end it can keep the memory without the hippocampus."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Why a brain and a network forget old things when they learn new ones"
sources:
  - "Wilson, M. A., & McNaughton, B. L. (1994). [Reactivation of hippocampal ensemble memories during sleep](https://doi.org/10.1126/science.8036517). Science, 265(5172), 676–679."
  - "Lee, A. K., & Wilson, M. A. (2002). [Memory of sequential experience in the hippocampus during slow wave sleep](https://doi.org/10.1016/S0896-6273(02)01096-6). Neuron, 36(6), 1183–1194."
  - "McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). [Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory](https://doi.org/10.1037/0033-295X.102.3.419). Psychological Review, 102(3), 419–457."
  - "Peigneux, P., Laureys, S., Fuchs, S., et al. (2004). [Are spatial memories strengthened in the human hippocampus during slow wave sleep?](https://doi.org/10.1016/j.neuron.2004.10.007). Neuron, 44(3), 535–545."
  - "Rasch, B., Büchel, C., Gais, S., & Born, J. (2007). [Odor cues during slow-wave sleep prompt declarative memory consolidation](https://doi.org/10.1126/science.1138581). Science, 315(5817), 1426–1429."
  - "Rasch, B., & Born, J. (2013). [About sleep's role in memory](https://doi.org/10.1152/physrev.00032.2012). Physiological Reviews, 93(2), 681–766."
near: [hippocampus, place-cells, rem-sleep, long-term-potentiation]
og_image: https://modelsofmind.com/assets/img/glossary/card-memory-consolidation.png
og_image_alt: "Memory consolidation, why we need sleep to remember"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/memory-consolidation.liquid %}

## The rat runs again in its sleep

A rat runs along a track, and its [place cells](/glossary/place-cells/) respond one after another, each at its own point of the track. In 1994 Matthew Wilson and Bruce McNaughton went on recording the same cells when the rat fell asleep. Those that had been active together on the track were active together again. Later it was found that whole routes are repeated in sleep in the same order, only many times faster.

People do something similar. After a day of learning a route in a computer game, the hippocampus is more active in deep sleep, and the more active it is, the better a person finds the way in the morning.

## Why there are two memories

Why not write everything straight into the cortex? In 1995 James McClelland, Bruce McNaughton and Randall O’Reilly gave an answer with the help of neural networks. If a network quickly learns something new, it spoils what it knew before.

Let us check. A small network learns 15 pairs, a picture and an answer to it, and then 15 others.

```python
import numpy as np

rng = np.random.default_rng(0)

def world(n):
    """Pairs that a small network has to remember: a picture of 40 random numbers and an answer of 5."""
    return rng.normal(size=(n, 40)), rng.normal(size=(n, 5))

def learn(w, x, y, steps=2000):
    for _ in range(steps):
        i = rng.integers(len(x))
        w += 0.01 * np.outer(x[i], y[i] - x[i] @ w)     # one example at a time
    return w

def recall(w, x, y):
    """How well the answers of the network agree with the right ones, 100% is perfect."""
    return np.corrcoef((x @ w).ravel(), y.ravel())[0, 1]

old, new = world(15), world(15)
w = learn(np.zeros((40, 5)), *old)
print(f"old things right after learning:  {recall(w, *old):4.0%} recalled")
plain = learn(w.copy(), *new)
print(f"after new ones, nothing repeated: {recall(plain, *old):4.0%} recalled")
both = [np.concatenate(p) for p in zip(old, new)]
mixed = learn(w.copy(), *both)
print(f"after new ones mixed with old:    {recall(mixed, *old):4.0%} recalled")
```

<pre class="gl-out" markdown="0"><code>old things right after learning:  100% recalled
after new ones, nothing repeated:  29% recalled
after new ones mixed with old:     98% recalled</code></pre>

After the new pairs, little is left of the old ones. If the old are mixed in with the new, almost nothing is lost. The brain seems to do the same. The hippocampus takes a new event in at once, and then it is given to the cortex in small portions, mixed with the old.

## What a night gives

People learn pairs of words in the evening. Those who have slept recall more of them than those who have been awake for the same time. The first half of the night, rich in deep sleep, helps with words and events most of all.

One can even give the brain a hint. If a smell was in the room during learning and is brought back in deep sleep, people remember better. In REM sleep or when awake the smell doesn’t help.

This doesn’t mean that you can learn a language in your sleep with headphones on. Sleep strengthens what you learned during the day. It hardly brings in anything new.

## It takes years

People with a damaged hippocampus usually lose the last years before the injury, while their childhood stays. So the transfer to the cortex takes a very long time. Whether vivid memories ever become fully independent of the hippocampus is still being argued about.
