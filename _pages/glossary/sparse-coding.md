---
layout: term
permalink: /glossary/sparse-coding/
term: sparse-coding
title: "Sparse coding"
aka: "Sparse code, sparse representation"
seo_title: "Sparse coding, why most neurons in the brain stay silent"
seo_description: "In sparse coding only a few cells of many are active at a time. It saves energy, keeps memories apart, and explains the cells of the visual cortex."
answer: "Sparse coding is a way to store information in which only a small part of all the cells is active at any moment. One picture is a few active cells, another picture is a few others. It saves energy, and different memories get in each other’s way less. In AI the same idea helps to understand what is going on inside language models."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Why silence costs the brain less than activity"
sources:
  - "Olshausen, B. A., & Field, D. J. (1996). [Emergence of simple-cell receptive field properties by learning a sparse code for natural images](https://doi.org/10.1038/381607a0). Nature, 381(6583), 607–609."
  - "Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822(03)00135-0). Current Biology, 13(6), 493–497."
  - "Quiroga, R. Q., Reddy, L., Kreiman, G., et al. (2005). [Invariant visual representation by single neurons in the human brain](https://doi.org/10.1038/nature03687). Nature, 435(7045), 1102–1107."
near: [population-coding, visual-cortex, receptive-field, mixture-of-experts]
og_image: https://modelsofmind.com/assets/img/glossary/card-sparse-coding.png
og_image_alt: "Sparse coding, why most neurons in the brain stay silent"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/sparse-coding.liquid %}

## A letter made of three strokes

Look at the picture above. There are 24 strokes in the set, and the letter A needs three of them. For another letter other strokes will be needed. If every cell is responsible for its own stroke, almost all of them are silent almost all the time.

There are two extremes. One is a cell for every object. It is simple, but there won’t be enough cells for everything in the world. The other is when half of the cells are active at every moment. A huge number of patterns can be stored in this way, but they get mixed up with one another, and it costs a lot.

```python
from math import comb

cells = 1000
print("active  patterns possible   cells shared by two patterns")
for active in (1, 20, 500):
    patterns = comb(cells, active)
    size = len(str(patterns)) - 1
    print(f"{active:5d}   about 10^{size:<3d}          {active * active / cells:g}")
```

<pre class="gl-out" markdown="0"><code>active  patterns possible   cells shared by two patterns
    1   about 10^3            0.001
   20   about 10^41           0.4
  500   about 10^299          250</code></pre>

Take a thousand cells. If one is active at a time, there will be only a thousand different patterns. If twenty are active, there are already about 10^41, a one with 41 zeros, far more than anyone needs. Two such patterns share less than one cell on average, so they are hard to confuse. With five hundred active cells any two patterns share 250.

## The bill for electricity

A pulse is expensive. In 2003 Peter Lennie calculated how many cells of the human cortex can work hard at the same time with the energy it gets. His result was perhaps less than 1%. The brain simply doesn’t get enough energy for a code in which half of the cells are active.

## Strokes that the program found by itself

In 1996 Bruno Olshausen and David Field gave a program photographs of nature cut into small squares. It had to describe each square with as few details from a common set as possible, and to choose the set itself.

It came up with short strokes, each in its own place and at its own angle. Cells in the [visual cortex](/glossary/visual-cortex/) of cats and monkeys respond to just such strokes. Nobody had told the program about the brain. It turned out that this is a good way to describe the world we see.

## The Jennifer Aniston cell

In 2005 Rodrigo Quian Quiroga and his colleagues recorded single cells in people who were waiting for an operation for epilepsy. One cell responded to different photographs of the actress Jennifer Aniston and stayed almost silent at pictures of other people, animals and places.

This doesn’t mean that only one cell knows her. There are millions of cells there, and finding it by chance would have been a miracle. Most likely thousands respond to her, and each of them responds to something else too.

## Inside language models

Inside a language model it is the other way round. Almost all the numbers are in use at once, and hundreds of concepts are mixed up in each of them. To take them apart, researchers train a sparse autoencoder, which describes the state of the model by a few active features of many thousands. Then one can see that one feature stands for the Golden Gate Bridge, and another one for errors in code.
