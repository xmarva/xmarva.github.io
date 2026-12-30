---
layout: term
permalink: /glossary/cerebellum/
term: cerebellum
title: "Cerebellum"
aka: "Little brain"
seo_title: "Cerebellum, how the brain learns from its own misses"
seo_description: "The cerebellum holds most of the brain’s neurons and makes movements exact. A test with prism glasses in Python, tickling, and a woman born without one."
answer: "The cerebellum is a part of the brain at the back of the head, under the cortex. It compares what you intended with what came out and corrects the next movement a little. Thanks to it, movements become smooth and exact. It holds about four fifths of all the neurons of the brain."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How a living nerve cell differs from an artificial one"
sources:
  - "Martin, T. A., Keating, J. G., Goodkin, H. P., et al. (1996). [Throwing while looking through prisms. I. Focal olivocerebellar lesions impair adaptation](https://doi.org/10.1093/brain/119.4.1183). Brain, 119 ( Pt 4), 1183–1198."
  - "Marr, D. (1969). [A theory of cerebellar cortex](https://doi.org/10.1113/jphysiol.1969.sp008820). Journal of Physiology, 202(2), 437–470."
  - "Blakemore, S. J., Wolpert, D. M., & Frith, C. D. (1998). [Central cancellation of self-produced tickle sensation](https://doi.org/10.1038/2870). Nature Neuroscience, 1(7), 635–640."
  - "Yu, F., Jiang, Q. J., Sun, X. Y., & Zhang, R. W. (2015). [A new case of complete primary cerebellar agenesis: clinical and imaging findings in a living patient](https://doi.org/10.1093/brain/awu239). Brain, 138(Pt 6), e353."
  - "Schmahmann, J. D., & Sherman, J. C. (1998). [The cerebellar cognitive affective syndrome](https://doi.org/10.1093/brain/121.4.561). Brain, 121 ( Pt 4), 561–579."
near: [motor-cortex, procedural-memory, predictive-coding, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-cerebellum.png
og_image_alt: "Cerebellum, how the brain learns from its own misses"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/cerebellum.liquid %}

## Four fifths of the neurons

The cerebellum weighs about 150 grams, a tenth of the brain. Yet 69 of the 86 billion neurons are in it. Most of them are tiny granule cells, the smallest in the brain.

Its name means “little brain” in Latin. For a long time it was thought to deal only with movement and balance. When it is damaged, people walk unsteadily and miss the cup when they reach for it.

## The glasses that shift the world

Put on glasses with prisms that shift everything to the side, and throw a ball at a target. The first throw will miss. After a dozen or two you will be hitting it. Take the glasses off, and you will miss again, but in the other direction. You notice nothing special about it. The brain has corrected your aim by itself.

In 1996 Tom Thach’s group repeated this with people whose cerebellum was damaged. Many of them went on missing for as long as they wore the glasses. When the glasses were taken off, they hit the target straight away, because there was nothing to undo.

```python
def throws(learning):
    """Where a ball lands, in centimetres from the target; the glasses shift everything by 30."""
    correction, landed = 0, []
    for shift, times in ((0, 3), (30, 15), (0, 15)):    # without glasses, with glasses, without again
        for _ in range(times):
            miss = shift + correction
            landed.append(round(miss))
            correction -= learning * miss               # the next throw is corrected by a share of the miss
    return landed

for name, learning in (("healthy cerebellum", 0.25), ("damaged cerebellum", 0.0)):
    t = throws(learning)
    print(name)
    print("  glasses on: ", *t[3:18])
    print("  glasses off:", *t[18:])
```

<pre class="gl-out" markdown="0"><code>healthy cerebellum
  glasses on:  30 22 17 13 9 7 5 4 3 2 2 1 1 1 1
  glasses off: -30 -22 -17 -12 -9 -7 -5 -4 -3 -2 -2 -1 -1 -1 -1
damaged cerebellum
  glasses on:  30 30 30 30 30 30 30 30 30 30 30 30 30 30 30
  glasses off: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</code></pre>

Each number is how many centimetres a throw lands from the target. A healthy cerebellum corrects the aim by a quarter of each miss. With the damaged one nothing is corrected. In real people the throws are scattered more, but the pattern is the same.

## A teacher inside the head

In 1969 David Marr suggested how this may work. Each large cell of the cerebellum, a Purkinje cell, receives signals from about 200,000 fibres. One special fibre comes to it from another place and reports on a miss. After its signal the contacts that were just active change.

This resembles supervised learning. There is an input, an output and an error, and the weights are changed so that the error becomes smaller. Whether it all works exactly like this is still being argued about.

## Why you can’t tickle yourself

The cerebellum also predicts what you will feel from your own movement. In 1998 Sarah-Jayne Blakemore and her colleagues tickled people’s palms with a foam rubber tip inside a scanner. When a person moved the tip themselves, it tickled less, and the activity suggested that the cerebellum had predicted the touch in advance. What has been predicted feels weaker.

## Life without a cerebellum

In 2014 doctors in China examined a woman of 24 who complained of dizziness. In place of the cerebellum there was fluid. She had learned to walk late and unsteadily and spoke slightly unclearly, yet she was married and had a child. If a part of the brain has been missing from birth, other parts can take over some of its work.

The cerebellum helps with more than movement. People with damage to it often find it harder to plan, to choose words and to control their emotions.
