---
layout: term
permalink: /glossary/myelin/
term: myelin
title: "Myelin"
aka: "Myelin sheath"
seo_title: "Myelin, the sheath that lets nerve signals leap"
seo_description: "Myelin wraps nerve fibres, and signals run dozens of times faster. Why a fibre would otherwise be a centimetre thick, and what multiple sclerosis does."
answer: "Myelin is a fatty sheath that is wound around nerve fibres. With it a signal runs dozens of times faster, up to 120 metres a second. It leaves small gaps along the fibre, and the signal leaps from one to the next. Because of myelin a part of the brain looks white, and this part is called white matter. When the sheath is damaged, as in multiple sclerosis, signals are delayed or lost."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How one living neuron passes a signal to its ending"
sources:
  - "Hartline, D. K., & Colman, D. R. (2007). [Rapid conduction and the evolution of giant axons and myelinated fibers](https://doi.org/10.1016/j.cub.2006.11.042). Current Biology, 17(1), R29–35."
  - "Scholz, J., Klein, M. C., Behrens, T. E., & Johansen-Berg, H. (2009). [Training induces changes in white-matter architecture](https://doi.org/10.1038/nn.2412). Nature Neuroscience, 12(11), 1370–1371."
  - "McKenzie, I. A., Ohayon, D., Li, H., et al. (2014). [Motor skill learning requires active central myelination](https://doi.org/10.1126/science.1254960). Science, 346(6207), 318–322."
near: [action-potential, glia, neuron, neuroplasticity]
og_image: https://modelsofmind.com/assets/img/glossary/card-myelin.png
og_image_alt: "Myelin, the sheath that lets nerve signals leap"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/myelin.liquid %}

## First the bump, then the pain

You stub your toe on the leg of a table. At first you feel only the blow, and a second later the real pain comes. The two signals left the toe together but ran along different fibres.

Touch goes along fibres with myelin, dull pain along thin bare ones.

```python
bare = lambda width: 25 * (width / 500) ** 0.5     # metres a second; the squid's axon, 500 µm wide, gives 25
wrapped = lambda width: 6 * width                  # with myelin, 6 metres a second for every µm

print("fibre 20 µm wide with myelin  ", wrapped(20), "m/s")
print("the same fibre without it     ", bare(20), "m/s")
print("width needed without myelin   ", round(500 * (wrapped(20) / 25) ** 2 / 1000, 1), "mm")

for name, speed in (("touch", 60), ("dull pain", 1)):
    print(f"{name:9} from toe to head     {1.6 / speed:.2f} s")
```

<pre class="gl-out" markdown="0"><code>fibre 20 µm wide with myelin   120 m/s
the same fibre without it      5.0 m/s
width needed without myelin    11.5 mm
touch     from toe to head     0.03 s
dull pain from toe to head     1.60 s</code></pre>

Over 1.6 metres the first needs three hundredths of a second, and the second more than a second and a half.

## Why not just make the fibre thick

A signal can be made faster without myelin too. The thicker a fibre, the faster the current flows in it. The squid chose this way. The axon that starts its flight from danger is half a millimetre thick and conducts at 25 metres a second.

But in a bare fibre the speed grows only as the square root of the width. The middle of the output shows what this leads to. A fibre with myelin that is 20 thousandths of a millimetre wide gives 120 metres a second. A bare one would have to be more than a centimetre thick for that. There are over a million fibres in the optic nerve. They are thinner and slower, yet without myelin they too would have to be dozens of times thicker, and such a nerve wouldn’t fit into the eye socket.

## How it works

The sheath is made by [glial cells](/glossary/glia/). Such a cell winds its membrane around the axon up to a hundred times, like tape on a wire.

An [action potential](/glossary/action-potential/) has to be renewed on its way, and each renewal takes time. In a bare fibre this happens at every point. Under the sheath current hardly leaks, so the signal reaches the next gap almost at once and is renewed only there. The gaps come about every millimetre. It also saves energy. Sodium enters the cell only in the gaps, so the pumps that push it out again have less work.

## Myelin and learning

A child is born with few such sheaths. The last to get them are the frontal areas, and it goes on until after the age of twenty.

They change in adults too. In 2009 people learned to juggle for six weeks, and in the white matter under the areas of vision and movement the structure had changed. In 2014 mice were deprived of the ability to form new myelin, and they couldn’t master a wheel with unevenly spaced rungs. Perhaps practice also adjusts how quickly a signal comes, so that everything arrives on time.

## When it breaks down

In multiple sclerosis the immune system attacks myelin. The signal slows down or stops halfway. Depending on the place, vision becomes blurred, a hand goes numb or walking becomes difficult. Sometimes the sheath is partly restored, and the symptoms ease for a while.
