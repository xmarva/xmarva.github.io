---
layout: post
title: "Vision models and the ventral stream, from tuning curves to shape bias"
date: 2026-12-24 09:04:00
description: "Vision models vs the ventral stream in Python: tuning curves, face units and lesions, monkey IT neurons, RSA, shape bias, and twenty models from AlexNet to ViT-H."
tags: [cognitive-science, ventral-stream, inferior-temporal-cortex, vision-models, brain-score, representational-similarity-analysis, shape-bias, convolutional-networks, vision-transformers]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/04/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/04/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Computational Cognitive Science</strong> · lesson 4 of 21 · <a href="/teaching/computational-cognitive-science/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-04-the-ventral-stream">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c04_ventral_stream.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">code on GitHub</a></p>

David Hubel and Torsten Wiesel spent the late 1950s showing spots of light to cells in the visual cortex of cats, and the cells mostly ignored them.

One day, after hours with a cell that answered nothing, they were sliding a glass slide with a black spot into their ophthalmoscope *"when suddenly over the audiomonitor the cell went off like a machine gun."* The spot had nothing to do with it.

The edge of the slide was casting *"a faint but sharp shadow, a straight dark line on a light background. That was what the cell wanted, and it wanted it, moreover, in just one narrow range of orientations"*<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Hubel, D. H. (1981). Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account. Nobel Lecture, 8 December 1981.">1</a>]</sup>.

That cell and thousands after it gave neuroscience its picture of vision as a hierarchy, and Hubel and Wiesel a Nobel Prize.

In 1980 Kunihiko Fukushima wired the picture into a network, the neocognitron, with layers of "S-cells" and "C-cells" modelled on Hubel and Wiesel's simple and complex cells<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Fukushima, K. (1980). Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. Biological Cybernetics, 36(4), 193–202.">2</a>]</sup>. Its descendants, convolutional networks, won ImageNet in 2012, and two years later they paid the debt back.

Dan Yamins, Jim DiCarlo and colleagues trained networks to recognise objects, never showing them a neuron, and the top layer of their best one predicted 48.5% of the explainable variance of neurons in the monkey's inferior temporal cortex, nearly twice as much as the models neuroscientists had built for the purpose<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., &amp; DiCarlo, J. J. (2014). Performance-optimized hierarchical models predict neural responses in higher visual cortex. PNAS, 111(23), 8619–8624.">3</a>]</sup>.

Across models, the better a network recognised objects, the better it predicted the neurons, with a correlation of 0.87.

That looked like a law, and the field built a leaderboard on it, Brain-Score. Then the networks kept improving and the law ran out. In the first Brain-Score paper the correlation between ImageNet accuracy and similarity to the brain was 0.92 for models below 70% top-1 accuracy and not significant above it<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). Brain-Score: which artificial neural network for object recognition is most brain-like? bioRxiv, 407007.">4</a>]</sup>.

Five years later Drew Linsley, Thomas Serre and colleagues fitted 135 networks to recordings from monkey IT and titled their paper *"Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex"*<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

Meanwhile Robert Geirhos and colleagues had shown a ResNet-50 the outline of a cat filled with the skin of an elephant<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>. People say cat. The network says elephant.

This lesson rebuilds these findings on the original data: the monkey recordings of DiCarlo's lab, human and monkey
IT on Kriegeskorte's 92 images, Geirhos's cats with elephant skin, and twenty vision models from AlexNet to a vision
transformer with 632 million parameters.

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

A network trained to recognise objects grows the parts of the ventral stream on its own: units tuned to orientation, with the brain's preference for horizontal and vertical; a hierarchy in which middle layers predict V4 and deeper layers predict IT; units for each category whose loss costs the network that category and little else, and units for faces that let it find faces without telling them apart.

Its likeness to the brain stopped growing with its accuracy. From AlexNet to ViT-H, ImageNet accuracy rose by 29 points and the share of IT activity the models predict stayed within a few points.

People decide by shape and networks mostly by texture, and the networks taught to see shape are no better models of IT.

<div class="stats">
<div class="stat"><span class="stat-value">0.53–0.59</span><span class="stat-label">of IT's explainable variance predicted by sixteen ImageNet networks, from AlexNet at 56.5% top-1 to ViT-H at 85.7%</span></div>
<div class="stat"><span class="stat-value">21%</span><span class="stat-label">of ResNet-50's answers on cue-conflict images follow the shape, against 96% of people's</span></div>
<div class="stat"><span class="stat-value">81%</span><span class="stat-label">shape bias of a ResNet-50 trained on Stylized-ImageNet, which predicts IT no better than the original, 0.570 against 0.575</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/hero-light.png" width="760" alt="The ventral visual stream of the macaque and a convolutional network side by side. Above, four cortical areas in a row, V1, V2, V4 and the inferior temporal cortex, IT: V1 cells answer to oriented edges, V2 to natural textures, V4 to curves and parts of shapes, IT to whole objects such as faces and hands, and the receptive field, the patch of the image a cell looks at, grows at every step. Below, the five stages of a ResNet-50 trained on ImageNet, conv1 to layer4, whose units also look at larger and larger patches. Dashed lines join V4 to layer2 and IT to layer3, the stages that predict each area best in this lesson" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/hero-dark.png" width="760" alt="The ventral visual stream of the macaque and a convolutional network side by side. Above, four cortical areas in a row, V1, V2, V4 and the inferior temporal cortex, IT: V1 cells answer to oriented edges, V2 to natural textures, V4 to curves and parts of shapes, IT to whole objects such as faces and hands, and the receptive field, the patch of the image a cell looks at, grows at every step. Below, the five stages of a ResNet-50 trained on ImageNet, conv1 to layer4, whose units also look at larger and larger patches. Dashed lines join V4 to layer2 and IT to layer3, the stages that predict each area best in this lesson" loading="lazy">

**What you'll do**

1. Measure how much of the image each stage of a ResNet-50 looks at, the network's version of the ventral stream.
2. Repeat Hubel and Wiesel's experiment on its units with gratings, and find the cortex's preference for horizontal
   and vertical edges in a network.
3. Open the recordings of 168 IT and 88 V4 sites in two monkeys, and predict them from the network with a ridge
   regression written from scratch.
4. Find face units in a network that was never taught faces, and lesion them.
5. Compare how the network and human and monkey IT arrange 92 objects.
6. Pit shape against texture on Geirhos's cue-conflict images, in people and in the network.
7. Put twenty models through the same tests, and see what accuracy buys.

**What you need**: a GPU. On Kaggle, *Settings → Accelerator → GPU*; on Colab, *Runtime → Change runtime type → T4 GPU*.

The notebook downloads the recordings, the images and the human responses from their original sources, about 450 MB, and the weights of twenty models, about 7 GB in all, deleting each after use. The run takes about 20 minutes on a T4.

## Setup

One small helper package, `tfs`, draws the course's plots and token chips and knows where the notebook runs
(Kaggle, Colab or your own machine). Everything the lesson teaches is written out in the notebook itself.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import io
import math
import re
import tarfile
import time
import urllib.request
import warnings
import zipfile

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from IPython.display import display
from PIL import Image
from scipy.io import loadmat
from scipy.stats import spearmanr
from torchvision.models import convnext, efficientnet, mobilenetv3, regnet, resnet
from torchvision.models import vision_transformer

warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c04"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=600) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. The ventral stream

Light that reaches the eye travels through the thalamus to the primary visual cortex, V1, at the back of the head, and from there along two routes.

Leslie Ungerleider and Mortimer Mishkin described them in 1982 as two cortical visual systems: a dorsal stream into the parietal lobe that works out where things are, and a ventral stream into the temporal lobe that works out what they are<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Ungerleider, L. G., &amp; Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, &amp; R. J. W. Mansfield (Eds.), Analysis of Visual Behavior (pp. 549–586). MIT Press. Summary: NIH Intramural Research Program.">7</a>]</sup>.

Ten years later Melvyn Goodale and David Milner recast the dorsal stream as vision for action ([Goodale & Milner, 1992](https://doi.org/10.1016/0166-2236(92)90344-8)), but the ventral stream kept its job: recognising objects.

It runs from V1 through V2 and V4 to the inferior temporal cortex, IT. At every step cells look at a larger patch of the visual field and answer to more complex things. V1 cells want oriented edges.

Most V2 cells answer more to natural textures than to noise with the same mix of edges, which V1 cells can't tell apart<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., &amp; Movshon, J. A. (2013). A functional and perceptual signature of the second visual area in primates. Nature Neuroscience, 16(7), 974–981.">8</a>]</sup>. V4 cells care about the curvature of a shape's outline at a particular place on it<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Reference 9: Pasupathy, A., &amp; Connor, C. E. (2001). Shape representation in area V4: position-specific tuning for boundary conformation. Journal of Neurophysiology, 86(5), 2505–2519.">9</a>]</sup>.

In IT, Charles Gross and colleagues found cells with large receptive fields that preferred the silhouette of a hand<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Reference 10: Gross, C. G., Rocha-Miranda, C. E., &amp; Bender, D. B. (1972). Visual properties of neurons in inferotemporal cortex of the Macaque. Journal of Neurophysiology, 35(1), 96–111.">10</a>]</sup>, Robert Desimone and colleagues found cells for faces<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Reference 11: Desimone, R., Albright, T. D., Gross, C. G., &amp; Bruce, C. (1984). Stimulus-selective properties of inferior temporal neurons in the macaque. Journal of Neuroscience, 4(8), 2051–2062.">11</a>]</sup>, and in a patch of macaque IT found with fMRI, Doris Tsao and colleagues found that 97% of the visually responsive cells were face-selective<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Reference 12: Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., &amp; Livingstone, M. S. (2006). A cortical region consisting entirely of face-selective cells. Science, 311(5761), 670–674.">12</a>]</sup>. People have a face patch too, the fusiform face area<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Reference 13: Kanwisher, N., McDermott, J., &amp; Chun, M. M. (1997). The fusiform face area: a module in human extrastriate cortex specialized for face perception. Journal of Neuroscience, 17(11), 4302–4311.">13</a>]</sup>.

The whole stream is fast. People shown a photograph for 20 ms can tell whether it holds an animal, and their brains have made the decision within about 150 ms<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Reference 14: Thorpe, S., Fize, D., &amp; Marlot, C. (1996). Speed of processing in the human visual system. Nature, 381, 520–522.">14</a>]</sup>.

In the monkey, the identity of an object can be read out of IT about 100 ms after the image appears<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Reference 15: DiCarlo, J. J., Zoccolan, D., &amp; Rust, N. C. (2012). How does the brain solve visual object recognition? Neuron, 73(3), 415–434.">15</a>]</sup>.

DiCarlo calls this *core object recognition*, and 100 ms leaves time for little more than one sweep up the hierarchy, which is why networks that compute in one sweep, layer after layer, looked like a fair model from the start.

A convolutional network repeats the plan. Each layer looks at a small window of the layer below, and strides and
pooling halve the map now and then, so a unit deeper in the network sees a larger part of the image. We'll use a
ResNet-50 trained on ImageNet throughout, the workhorse of the field, and start by measuring its receptive fields:
the window of the image that can reach a unit at the end of each stage. A $$k \times k$$ convolution adds
$$(k - 1)\,j$$ pixels to the window, where $$j$$ is the stride accumulated so far.

```python
def weights_of(chosen):
    path = fetch(chosen.url, chosen.url.split("/")[-1])
    return torch.load(path, map_location="cpu", weights_only=True)


def resnet50(weights="IMAGENET1K_V1"):
    model = torchvision.models.resnet50()
    if weights:
        model.load_state_dict(weights_of(torchvision.models.ResNet50_Weights[weights]))
    return model.eval().to(device)


net = resnet50()
field, jump, fields = 1, 1, {}
for name, module in net.named_modules():
    if isinstance(module, (nn.Conv2d, nn.MaxPool2d)) and "downsample" not in name:
        kernel = module.kernel_size
        stride = module.stride
        if isinstance(kernel, tuple):
            kernel, stride = kernel[0], stride[0]
        field = field + (kernel - 1) * jump
        jump = jump * stride
        fields[name.split(".")[0]] = field  # the stage this layer belongs to

shapes = {}
hooks = []
for stage in ["conv1", "layer1", "layer2", "layer3", "layer4"]:

    def remember(module, inputs, output, stage=stage):
        shapes[stage] = tuple(output.shape[1:])

    hooks.append(dict(net.named_modules())[stage].register_forward_hook(remember))
with torch.no_grad():
    net(torch.zeros(1, 3, 224, 224, device=device))
for hook in hooks:
    hook.remove()

rows = []
for stage, shape in shapes.items():
    rows.append(
        {
            "stage": stage,
            "output, channels × height × width": " × ".join(str(s) for s in shape),
            "receptive field, pixels": fields[stage],
            "degrees, if 224 pixels are 8°": round(fields[stage] * 8 / 224, 1),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">stage</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">output, channels × height × width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">receptive field, pixels</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">degrees, if 224 pixels are 8°</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">conv1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64 × 112 × 112</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">256 × 56 × 56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">512 × 28 × 28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1024 × 14 × 14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2048 × 7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">427</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.20</td></tr></tbody></table></div>

Stage by stage the map shrinks from 112 × 112 positions to 7 × 7 and the number of features grows from 64 to 2,048: the network trades *where* for *what*.

The window grows from 7 pixels to 427, wider than the image itself. That's the theoretical window; the pixels near its edge pass through few paths and barely matter, so the effective field is smaller.

The last column converts pixels into degrees of the visual field for the setup we'll use with the monkey data, where every image filled 8°.

## 2. Hubel and Wiesel's experiment on a network

The first layer of the ResNet is 64 filters of 7 × 7 pixels in three colours, learned from ImageNet's photographs.
Each is a template the layer slides over the image.

```python
filters = net.conv1.weight.detach().cpu()
low = filters.amin(dim=(1, 2, 3), keepdim=True)
high = filters.amax(dim=(1, 2, 3), keepdim=True)
filters = (filters - low) / (high - low)
fig, axes = plt.subplots(4, 16, figsize=(9, 2.5))
for ax, one in zip(axes.flat, filters):
    ax.imshow(one.permute(1, 2, 0).numpy())
    ax.set_axis_off()
fig.suptitle("The 64 filters of ResNet-50's first layer", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-01.png" alt="The 64 filters ResNet-50&#x27;s first layer learned. Four rows of sixteen squares of 7 × 7 pixels; most are light and dark stripes in various orientations, and the rest are blobs of colour" loading="lazy">

Most of them are stripes at one orientation, light next to dark, some at a fine scale and some coarse; the rest are blobs of colour.

Nobody asked for stripes. They are the same receptive fields Hubel and Wiesel mapped by hand, and AlexNet's authors saw the same thing in its first layer: *"a variety of frequency- and orientation-selective kernels, as well as various colored blobs"*<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Reference 16: Krizhevsky, A., Sutskever, I., &amp; Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. Advances in Neural Information Processing Systems, 25.">16</a>]</sup>.

To get a cell's tuning curve, a physiologist shows it gratings, stripes at one orientation after another, and plots the firing. We'll do the same to the network's units.

A grating has an orientation (0° for horizontal stripes, 90° for vertical), a width of the stripes, given here as the number of cycles across the image, and a phase, where the stripes start.

```python
ORIENTATIONS = np.arange(0, 180, 7.5)
CYCLES = [4, 8, 16, 32, 64]  # light-dark cycles across the 224 pixels
PHASES = np.arange(4) * np.pi / 2


def grating(orientation, cycles, phase, size=224):
    y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
    angle = np.radians(orientation)
    across = -x * np.sin(angle) + y * np.cos(angle)  # distance across the stripes
    wave = np.cos(np.pi * cycles * across + phase)
    return np.uint8(np.round(127.5 + 127.5 * wave))


stack = []
for orientation in ORIENTATIONS:
    for cycles in CYCLES:
        for phase in PHASES:
            stack.append(grating(orientation, cycles, phase))
gratings = torch.from_numpy(np.stack(stack))[:, None].expand(-1, 3, -1, -1).contiguous()
print("gratings:", tuple(gratings.shape))

fig, axes = plt.subplots(1, 5, figsize=(8, 1.9))
examples = [(0, 8), (45, 8), (90, 8), (90, 32), (135, 64)]
for ax, (orientation, cycles) in zip(axes, examples):
    ax.imshow(grating(orientation, cycles, 0), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{orientation}°, {cycles} cycles", fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>gratings: (480, 3, 224, 224)</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-02.png" alt="Five of the gratings the network will see. Black and white stripes at 0°, 45° and 90° with 8 cycles per image, at 90° with 32 and at 135° with 64, so fine that they almost melt into grey" loading="lazy">

The network expects its input standardised by ImageNet's mean and spread of each colour, and it computes faster in batches.

Two small functions do the bookkeeping for the whole lesson: `normalise` turns stored 8-bit pictures into the network's input, and `centre_units` records what the units at the centre of a layer's map do, one value per feature channel, the way an electrode records the cell at its tip.

```python
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def normalise(pictures):
    return (pictures.to(device).float() / 255 - MEAN) / STD


@torch.no_grad()
def centre_units(model, pictures, layers, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def record(module, inputs, output, name=name):
            middle = output[:, :, output.shape[2] // 2, output.shape[3] // 2]
            found[name].append(middle.float().cpu())

        hooks.append(modules[name].register_forward_hook(record))
    for start in range(0, len(pictures), batch):
        model(normalise(pictures[start : start + batch]))
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}


TUNED = [
    "relu",
    "layer1.0",
    "layer2.3",
    "layer3.5",
]  # the stem's output, then one block per stage
responses = centre_units(net, gratings, TUNED)
print({name: tuple(r.shape) for name, r in responses.items()})
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;relu&#x27;: (480, 64), &#x27;layer1.0&#x27;: (480, 256), &#x27;layer2.3&#x27;: (480, 512), &#x27;layer3.5&#x27;: (480, 1024)}</code></pre>

Each unit now has a response to 480 gratings. To turn that into a tuning curve we average over the four phases, keep the stripe width the unit likes best and read the response across orientations. Then two numbers summarise the curve.

Orientation runs round a circle of 180°, so we double every angle to make it a full circle and add up the responses as arrows pointing at their doubled angles,

$$z = \sum_\theta r(\theta)\, e^{\,2i\theta}, \qquad \text{preferred orientation} = \tfrac{1}{2}\arg z, \qquad
\text{selectivity} = \frac{|z|}{\sum_\theta r(\theta)}.$$

A unit that answers to one orientation only has selectivity 1; a unit that answers to all of them equally has 0.
Physiologists use the same measure under the name of one minus the circular variance<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Reference 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>.

```python
def tuning(r):
    r = r.clamp(min=0).view(len(ORIENTATIONS), len(CYCLES), len(PHASES), -1).mean(2)
    best = r.mean(0).argmax(0)  # each unit's favourite stripe width
    curves = r[:, best, torch.arange(r.shape[2])]  # orientations × units
    doubled = torch.from_numpy(np.radians(2 * ORIENTATIONS)).float()
    x = (curves * torch.cos(doubled)[:, None]).sum(0)
    y = (curves * torch.sin(doubled)[:, None]).sum(0)
    total = curves.sum(0)
    selectivity = torch.hypot(x, y) / total.clamp(min=1e-9)
    preferred = torch.rad2deg(torch.atan2(y, x)) / 2 % 180
    return curves.numpy(), preferred.numpy(), selectivity.numpy(), total.numpy() > 0


sharp = torch.zeros(len(ORIENTATIONS) * len(CYCLES) * len(PHASES), 2)
sharp.view(len(ORIENTATIONS), len(CYCLES), len(PHASES), 2)[6, :, :, 0] = 1  # only 45°
sharp[:, 1] = 1  # everything equally
_, check_preferred, check_selectivity, _ = tuning(sharp)
print("a unit for 45° only:", check_preferred[0].round(1), check_selectivity[0].round(2))
print("a unit for everything:", check_selectivity[1].round(2))
```

<pre class="tfs-printed" markdown="0"><code>a unit for 45° only: 45.0 1.0
a unit for everything: 0.0</code></pre>

```python
curves, preferred, selectivity, alive = tuning(responses["layer1.0"])
typical = np.where(alive & (selectivity > 0.3) & (selectivity < 0.8))[0]
by_orientation = typical[
    np.argsort(preferred[typical])
]  # six typical units, spread over angles
picked = by_orientation[np.linspace(0, len(by_orientation) - 1, 6).round().astype(int)]
fig, axes = plt.subplots(1, 6, figsize=(9.5, 2.0), sharey=True)
for ax, unit in zip(axes, picked):
    ax.plot(ORIENTATIONS, curves[:, unit] / curves[:, unit].max(), color=COLORS["enc"])
    ax.set_title(f"unit {unit}, {preferred[unit]:.0f}°", fontsize=9)
    ax.set_xticks([0, 90, 180])
axes[0].set_ylabel("response")
fig.supxlabel("orientation of the grating, °", fontsize=10)
fig.suptitle("Tuning curves of six units in layer1", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-03.png" alt="Tuning curves of six units of layer1. The response against the orientation of the grating, from 0° to 180°; almost all have a single peak and fall to zero far from it, and unit 211 has two peaks" loading="lazy">

Most have one peak and fall to nothing at the orthogonal orientation, as in Hubel and Wiesel's recordings; a few, like unit 211, answer to two. Now the whole population.

If the units preferred all orientations equally, a quarter of them would fall within 11.25° of horizontal or vertical, and a quarter within 11.25° of the two diagonals.

We count the orientation-selective units, those with selectivity above 0.2, in each layer of the trained network and of the same network before training, with random weights.

```python
torch.manual_seed(SEED)
blank = resnet50(weights=None)
blank_responses = centre_units(blank, gratings, TUNED)


def preference_counts(r):
    _, preferred, selectivity, alive = tuning(r)
    chosen = preferred[alive & (selectivity > 0.2)]
    distance = np.minimum(
        chosen % 90, 90 - chosen % 90
    )  # degrees from the nearest cardinal
    return {
        "units": len(preferred),
        "mean selectivity": round(float(selectivity[alive].mean()), 2),
        "orientation-selective": len(chosen),
        "near horizontal or vertical, %": round(100 * np.mean(distance < 11.25), 1),
        "near a diagonal, %": round(100 * np.mean(np.abs(distance - 45) < 11.25), 1),
    }


rows = []
for name in TUNED:
    rows.append(
        {"layer": name, "network": "trained", **preference_counts(responses[name])}
    )
    rows.append(
        {
            "layer": name,
            "network": "untrained",
            **preference_counts(blank_responses[name]),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">units</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">mean selectivity</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">orientation-selective</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near horizontal or vertical, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">near a diagonal, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">relu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">135</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">334</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">730</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">175</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.00</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8), sharey=True)
bins = np.arange(0, 181, 15) - 7.5
for ax, (name, source) in zip(
    axes, [("trained", responses), ("untrained", blank_responses)]
):
    _, preferred, selectivity, alive = tuning(source["layer3.5"])
    chosen = preferred[alive & (selectivity > 0.2)]
    chosen = np.where(chosen >= 172.5, chosen - 180, chosen)
    ax.hist(
        chosen, bins=bins, color=COLORS["enc"] if name == "trained" else COLORS["muted"]
    )
    ax.set_title(f"{name}, layer3")
    ax.set_xticks([0, 45, 90, 135])
    ax.set_xlabel("preferred orientation, °")
axes[0].set_ylabel("units")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-04.png" alt="The trained network prefers horizontal and vertical. The preferred orientation of layer3&#x27;s units. In the trained network, left, one tall peak is at 0° and another at 90°; the untrained one has far fewer selective units, and they don&#x27;t gather at those two orientations" loading="lazy">

Training tilted the network towards horizontal and vertical. In every layer the trained ResNet has more of its orientation-selective units near the cardinals than the same architecture with random weights, and in layer3 the tilt is strong: 48.8% of its selective units sit within 11.25° of horizontal or vertical, where an even spread would put 25%, and only 13.4% near a diagonal.

The untrained network, with the same pixels, gratings and arithmetic, leans the other way in every layer, so the tilt is learned. Training also sharpens the units: in layer3 their mean selectivity is 0.52, against 0.17 with random weights.

Cells in V1 sit in the same range. The average macaque V1 cell has a circular variance of 0.60, a selectivity of 0.40 on our scale<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Reference 17: Ringach, D. L., Shapley, R. M., &amp; Hawken, M. J. (2002). Orientation selectivity in macaque V1: diversity and laminar dependence. Journal of Neuroscience, 22(13), 5639–5651.">17</a>]</sup>, between the network's layer1 at 0.38 and layer2 at 0.42.

The cortex has the same lean. Russell De Valois and colleagues found more cells preferring horizontal and vertical than oblique orientations among V1 cells of the macaque's fovea and among those tuned to fine detail ([De Valois et al., 1982](https://doi.org/10.1016/0042-6989(82)90112-2)), and people see horizontal and vertical lines more sharply than diagonal ones, the *oblique effect*<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Reference 18: Appelle, S. (1972). Perception and discrimination as a function of stimulus orientation: the &quot;oblique effect&quot; in man and animals. Psychological Bulletin, 78(4), 266–278.">18</a>]</sup>.

In the previous lesson the photographs themselves held more horizontal and vertical edges than diagonal ones. A network that learns from photographs inherits their statistics: Margaret Henderson and John Serences trained VGG-16 on ImageNet rotated by 22.5° and 45°, and its preferred orientations rotated by the same amount<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Reference 19: Henderson, M., &amp; Serences, J. T. (2021). Biased orientation representations can be explained by experience with nonuniform training set statistics. Journal of Vision, 21(8), 10.">19</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">For neuroscientists</p>

These are the units at the centre of each map, one per feature channel, probed with
full-field gratings that cover their whole receptive field. A model's "cell" is a channel at one position, and a
physiologist's cell has a receptive field that the grating may only partly cover, so the tuning widths here aren't
a like-for-like match to V1. The cardinal excess is the part that transfers: it comes from training, since the same
architecture with random weights doesn't have it.
</div>

## 3. Inside the monkey's IT

Tuning curves come from one unit at a time. To compare a network with a brain on the brain's own terms we need many neurons responding to many images, and the most used dataset of that kind comes from DiCarlo's lab.

Najib Majaj, Ha Hong and colleagues recorded from two macaques with arrays of electrodes in V4 and IT while each monkey fixated a dot and images flashed at the centre of its gaze, 8° wide, for 100 ms each<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Reference 20: Majaj, N. J., Hong, H., Solomon, E. A., &amp; DiCarlo, J. J. (2015). Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance. Journal of Neuroscience, 35(39), 13402–13418. Data: the public half, through Brain-Score.">20</a>]</sup>.

Each electrode records a *site*, the summed spikes of the few neurons near its tip, counted from 70 to 170 ms after the image appeared, and normalised by the site's spread.

The images are renderings of 64 objects in 8 categories, pasted onto unrelated natural backgrounds, most of them at random positions, sizes and poses, so that nothing but the object itself tells the category.

Brain-Score made about half of the images public, with the responses of all 168 IT sites and 88 of the 128 V4 sites, and that half is what we download.

```python
BRAINSCORE = "https://brainscore-storage.s3.amazonaws.com/brainio-brainscore/"
recording = fetch(BRAINSCORE + "assy_dicarlo_MajajHong2015_public.nc", "majajhong2015.nc")
stimuli = pd.read_csv(fetch(BRAINSCORE + "stimulus_hvm-public.csv", "hvm.csv"))
if SMOKE:  # a quick check: three images of each object at each variation level
    stimuli = stimuli.groupby(["object_name", "variation"]).head(3).reset_index(drop=True)
with h5py.File(recording) as f:
    spikes = f["dicarlo.MajajHong2015.public"][:, :, 0].T  # presentations × sites
    shown = f["image_id"][:].astype(str)
    repetition = f["repetition"][:]
    region = f["region"][:].astype(str)
    animal = f["animal"][:].astype(str)
print("presentations × sites:", spikes.shape)
print("sites:", pd.crosstab(region, animal).to_dict())
print("images:", len(stimuli), "objects:", stimuli["object_name"].nunique())
print("variation levels:", stimuli["variation"].value_counts().to_dict())
```

<pre class="tfs-printed" markdown="0"><code>presentations × sites: (148480, 256)
sites: {&#x27;Chabo&#x27;: {&#x27;IT&#x27;: 58, &#x27;V4&#x27;: 70}, &#x27;Tito&#x27;: {&#x27;IT&#x27;: 110, &#x27;V4&#x27;: 18}}
images: 3200 objects: 64
variation levels: {3: 2560, 0: 640}</code></pre>

Two variation levels are public: 640 images with the object at its standard place, size and pose, and 2,560 with
moderate variation. Here are four images of each category, two of each kind.

```python
with zipfile.ZipFile(fetch(BRAINSCORE + "stimulus_hvm-public.zip", "hvm.zip")) as z:
    hvm_images = [
        Image.open(io.BytesIO(z.read(n))).convert("RGB") for n in stimuli["filename"]
    ]
CATEGORIES = sorted(stimuli["category_name"].unique())
category = stimuli["category_name"].values
obj = stimuli["object_name"].values

fig, axes = plt.subplots(4, 8, figsize=(9, 4.8))
rng = np.random.default_rng(SEED)
for column, name in enumerate(CATEGORIES):
    for row, level in enumerate([0, 0, 3, 3]):
        options = np.where((category == name) & (stimuli["variation"].values == level))[0]
        axes[row, column].imshow(hvm_images[rng.choice(options)])
        axes[row, column].set_axis_off()
    axes[0, column].set_title(name, fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-05.png" alt="Thirty-two of the images the monkeys saw. Eight columns, one per category: animals, boats, cars, chairs, faces, fruits, planes and tables. In the two upper rows the object is in its normal pose; in the two lower ones it is rotated, shifted or of another size. All are black and white, on landscapes that have nothing to do with the object" loading="lazy">

Each image was shown 28 to 51 times. We average the repetitions of each image into one response per site, and split them in two, even and odd repetitions, to measure how reliable a site is: if the two halves agree, the site's response to an image is signal; if they don't, it's noise.

The Spearman–Brown formula turns the agreement $$r$$ of two halves into the reliability of the full average, $$2r / (1 + r)$$. This number is the ceiling for any model: no model can predict the noise.

```python
image_of = pd.Index(stimuli["image_id"]).get_indexer(shown)
known = image_of >= 0  # every presentation, unless a quick check dropped its image


def mean_response(keep):
    keep = keep & known
    total = np.zeros((len(stimuli), spikes.shape[1]))
    count = np.zeros(len(stimuli))
    np.add.at(total, image_of[keep], spikes[keep])
    np.add.at(count, image_of[keep], 1)
    return total / count[:, None]


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


rates = mean_response(repetition >= 0)

# four fifths of every object's images train the models, one fifth tests them
test = np.zeros(len(stimuli), bool)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    held_out = rng.choice(rows_of_object, size=len(rows_of_object) // 5, replace=False)
    test[held_out] = True
train = ~test

halves = correlation(
    mean_response(repetition % 2 == 0)[test], mean_response(repetition % 2 == 1)[test]
)
reliability = 2 * halves / (1 + halves)
reliable = reliability > 0.5
for area in ["V4", "IT"]:
    sites = region == area
    print(
        f"{area}: {sites.sum()} sites, "
        f"median reliability {np.median(reliability[sites]):.2f}, "
        f"{(reliable & sites).sum()} above 0.5"
    )
print("training images:", train.sum(), "test images:", test.sum())
```

<pre class="tfs-printed" markdown="0"><code>V4: 88 sites, median reliability 0.89, 80 above 0.5
IT: 168 sites, median reliability 0.82, 148 above 0.5
training images: 2560 test images: 640</code></pre>

The sites are reliable: after the Spearman–Brown correction the two halves of the trials agree at a median of 0.89
in V4 and 0.82 in IT. We keep the 80 V4 sites and 148 IT sites above 0.5, and hold out a fifth of every object's
images for testing.

What do IT sites care about? Averaging each site's responses over the 50 images of each object and sorting the
sites by the category they like best gives a picture of IT in one matrix.

```python
it_sites = np.where((region == "IT") & reliable)[0]
objects = sorted(
    stimuli["object_name"].unique(), key=lambda o: (category[obj == o][0], o)
)
by_object = np.stack(
    [rates[obj == o][:, it_sites].mean(0) for o in objects]
)  # objects × sites
favourite = np.array(
    [CATEGORIES.index(category[obj == objects[i]][0]) for i in by_object.argmax(0)]
)
order = np.lexsort((-by_object.max(0), favourite))
liked = pd.Series(np.array(CATEGORIES)[favourite]).value_counts()
print("IT sites by favourite category:", liked.to_dict())
fig, ax = plt.subplots(figsize=(9, 3.6))
image = ax.imshow(by_object[:, order], aspect="auto", cmap="magma")
ax.set_yticks(np.arange(4, 64, 8), CATEGORIES, fontsize=8)
for edge in np.arange(8, 64, 8):
    ax.axhline(edge - 0.5, color="white", lw=0.6)
ax.set_xlabel("IT sites, sorted by their favourite category")
ax.set_ylabel("")
ax.grid(False)
plt.colorbar(image, label="normalised response")
ax.set_title("Mean response of every IT site to every object")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>IT sites by favourite category: {&#x27;Chairs&#x27;: 36, &#x27;Fruits&#x27;: 29, &#x27;Faces&#x27;: 22, &#x27;Animals&#x27;: 17, &#x27;Tables&#x27;: 17, &#x27;Cars&#x27;: 12, &#x27;Boats&#x27;: 11, &#x27;Planes&#x27;: 4}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-06.png" alt="Mean response of every IT site to every object" loading="lazy">

The sites split by what they like best: 36 prefer a chair, 29 a fruit, 22 a face, 17 an animal, 17 a table, 12 a car, 11 a boat and 4 a plane.

The face sites stand apart. They answer to all eight faces, in every pose and position, and to little else: the bright block in the middle of the matrix.

The other sites are less committed. Most have a favourite category, with bright cells spread over several of its objects, and many answer to objects of two or three categories at once.

What tells one object from another is the pattern across the whole population, and Majaj and colleagues showed that a weighted sum of that pattern predicts how well people recognise each object in the same images.

## 4. Predicting neurons from a network

Yamins's question was whether a network's features can predict every site's response to images the fit has never
seen. The answer is an *encoding model*: for each site, a linear combination of the network's features, fitted on
the training images and tested on the held-out fifth.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/04/compare-light.png" width="760" alt="Two ways to compare a network with the brain. On the left, an encoding model: the network&#x27;s features for 3,200 images feed a ridge regression, one set of weights for each recorded neural site, trained on four fifths of the images; its predictions for the other fifth are correlated with the recorded firing, and the squared correlation is divided by the site&#x27;s reliability, the share of its variance that repeats from one half of the trials to the other. On the right, representational similarity analysis: for 92 images, the network and the brain each give a 92 by 92 matrix of how different every pair of images looks to them, and the two matrices are compared by a rank correlation over the 4,186 pairs, without fitting anything" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/04/compare-dark.png" width="760" alt="Two ways to compare a network with the brain. On the left, an encoding model: the network&#x27;s features for 3,200 images feed a ridge regression, one set of weights for each recorded neural site, trained on four fifths of the images; its predictions for the other fifth are correlated with the recorded firing, and the squared correlation is divided by the site&#x27;s reliability, the share of its variance that repeats from one half of the trials to the other. On the right, representational similarity analysis: for 92 images, the network and the brain each give a 92 by 92 matrix of how different every pair of images looks to them, and the two matrices are compared by a rank correlation over the 4,186 pairs, without fitting anything" loading="lazy">

First the features. A layer's output is a stack of maps, 256 channels of 56 × 56 positions at the end of the first stage.

We average each map over a grid of 7 × 7 cells, which keeps where in the image a feature fired, coarsely, and makes every layer a manageable vector: at most 2,048 × 49 = 100,352 numbers per image.

For a vision transformer the grid comes from its patch tokens. The function `features` runs the images through a network and returns these vectors for the layers we name, plus the network's output.

```python
def pool(output, grid):
    if (
        output.dim() == 3
    ):  # a transformer's tokens: drop the class token, lay the rest out
        tokens = output[:, 1:]
        side = math.isqrt(tokens.shape[1])
        output = tokens.transpose(1, 2).reshape(len(output), -1, side, side)
    if output.dim() == 4 and output.shape[-1] > grid:
        output = F.adaptive_avg_pool2d(output.float(), grid)
    return output.flatten(1).half()


@torch.no_grad()
def features(model, pictures, layers, grid=7, batch=64):
    modules = dict(model.named_modules())
    found = {name: [] for name in layers}
    hooks = []
    for name in layers:

        def keep(module, inputs, output, name=name):
            found[name].append(pool(output, grid))

        hooks.append(modules[name].register_forward_hook(keep))
    outputs = []
    for start in range(0, len(pictures), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            outputs.append(
                model(normalise(pictures[start : start + batch])).float().cpu()
            )
    for hook in hooks:
        hook.remove()
    return {name: torch.cat(found[name]) for name in layers}, torch.cat(outputs)


def as_pictures(images):
    arrays = [np.asarray(im.resize((224, 224), Image.BICUBIC)) for im in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


hvm = as_pictures(hvm_images)
BLOCKS = [name for name, m in net.named_modules() if isinstance(m, resnet.Bottleneck)]
found, _ = features(net, hvm[:8], ["layer1.0", "layer4.2"])
print("images:", tuple(hvm.shape))
print("8 images, layer1.0 →", tuple(found["layer1.0"].shape))
print("8 images, layer4.2 →", tuple(found["layer4.2"].shape))
print(len(BLOCKS), "blocks:", ", ".join(BLOCKS[:3]), "...", BLOCKS[-1])
```

<pre class="tfs-printed" markdown="0"><code>images: (3200, 3, 224, 224)
8 images, layer1.0 → (8, 12544)
8 images, layer4.2 → (8, 100352)
16 blocks: layer1.0, layer1.1, layer1.2 ... layer4.2</code></pre>

Now the regression. For one site with responses $$y$$ to $$n$$ training images, and the features of those images as
the rows of $$X$$ ($$n \times d$$), ridge regression finds the weights

$$\hat w = \arg\min_w \|y - Xw\|^2 + \lambda \|w\|^2 = (X^\top X + \lambda I)^{-1} X^\top y = X^\top (XX^\top +
\lambda I)^{-1} y .$$

The penalty $$\lambda$$ keeps the weights small, which matters when there are 100,352 features and 2,560 images. The last form is the one we use. It needs only $$K = XX^\top$$, the $$n \times n$$ matrix of dot products between images, and the predictions for new images with features $$X_*$$ are $$X_*\hat w = K_*(K + \lambda I)^{-1}y$$, where $$K_* = X_*X^\top$$.

However many features a layer has, the fit works with 2,560 × 2,560 numbers. Features and responses are centred on their training means first, which gives the fit a free intercept.

One eigendecomposition $$K = U \Sigma U^\top$$ serves every site and every $$\lambda$$, because $$(K + \lambda I)^{-1} = U(\Sigma + \lambda I)^{-1}U^\top$$. It also gives the leave-one-out error for free.

The error on image $$i$$ of a fit made without image $$i$$ is $$e_i / (1 - h_i)$$, where $$e_i$$ is the residual of the full fit and $$h_i$$ the diagonal of the matrix that maps $$y$$ to its fit: $$h_i = 1/n + \sum_k U_{ik}^2\, \sigma_k / (\sigma_k + \lambda)$$, the $$1/n$$ coming from the intercept.

We use it to pick $$\lambda$$ for each site from 13 values spread over six orders of magnitude, without touching the test images.

```python
LAMBDAS = 10.0 ** np.arange(-3, 3.5, 0.5)  # times the mean eigenvalue of K


def gram(x, rows, precision=torch.float32):
    x = x.to(device, precision)
    x = x - x[torch.as_tensor(np.where(rows)[0], device=x.device)].mean(0)
    return (x @ x.T).double()


def ridge(K, Y, train, test):
    fit_on = torch.as_tensor(np.where(train)[0], device=K.device)
    new = torch.as_tensor(np.where(test)[0], device=K.device)
    s, U = torch.linalg.eigh(K[fit_on][:, fit_on])
    s = s.clamp(min=0)
    Y_train = torch.from_numpy(Y[train]).to(K)
    mean = Y_train.mean(0)
    UtY = U.T @ (Y_train - mean)
    best_error = torch.full((Y.shape[1],), float("inf"), dtype=K.dtype, device=K.device)
    weights = torch.zeros_like(UtY)
    for lam in LAMBDAS * s.mean().item():
        shrink = s / (s + lam)
        leverage = 1 / len(fit_on) + (U**2) @ shrink
        fitted = U @ (shrink[:, None] * UtY)
        error = (((Y_train - mean - fitted) / (1 - leverage)[:, None]) ** 2).mean(0)
        better = error < best_error
        best_error[better] = error[better]
        weights[:, better] = (UtY / (s + lam)[:, None])[:, better]
    prediction = K[new][:, fit_on] @ (U @ weights) + mean
    return prediction.cpu().numpy(), (best_error / Y_train.var(0)).cpu().numpy()
```

Before trusting it with neurons, a check on a problem small enough to solve the slow way: 60 points with 300 random
features, 50 for fitting and 10 for testing. scikit-learn's `Ridge` refits the model 50 times for every $$\lambda$$ to
get the leave-one-out error the long way round, then predicts the test points with the best $$\lambda$$. Our shortcut
should land on the same $$\lambda$$ and the same predictions.

```python
from sklearn.linear_model import Ridge

small = np.random.default_rng(0)
X_small = small.standard_normal((60, 300))
y_small = X_small[:, :5].sum(1, keepdims=True) + small.standard_normal((60, 1))
fit_rows, test_rows = np.arange(60) < 50, np.arange(60) >= 50
K_small = gram(torch.from_numpy(X_small), fit_rows, precision=torch.float64)
ours, _ = ridge(K_small, y_small, fit_rows, test_rows)

X_fit, y_fit = X_small[fit_rows], y_small[fit_rows, 0]
centred = X_fit - X_fit.mean(0)
mean_eigenvalue = np.linalg.eigvalsh(centred @ centred.T).clip(min=0).mean()
slow_errors = []
for lam in LAMBDAS * mean_eigenvalue:
    squared = []
    for i in range(50):
        others = np.arange(50) != i
        one = Ridge(alpha=lam).fit(X_fit[others], y_fit[others])
        squared.append((one.predict(X_fit[i : i + 1])[0] - y_fit[i]) ** 2)
    slow_errors.append(np.mean(squared))
best_lam = LAMBDAS[np.argmin(slow_errors)] * mean_eigenvalue
theirs = Ridge(alpha=best_lam).fit(X_fit, y_fit).predict(X_small[test_rows])
print("largest difference from scikit-learn:", float(np.abs(ours[:, 0] - theirs).max()))
```

<pre class="tfs-printed" markdown="0"><code>largest difference from scikit-learn: 4.884981308350689e-15</code></pre>

Computed in 64-bit arithmetic, the two agree to the last digits a double holds, so the shortcut is the same model computed faster.

On the real data we build $$K$$ in 32-bit arithmetic, four times faster on a T4; that is accurate enough for the penalties we allow, the smallest a thousandth of the mean eigenvalue.

Now the score. For each site we correlate the predictions with the recorded responses to the 640 test images, square the correlation and divide by the site's reliability.

The result is the share of the *explainable* variance the model predicts: 1 means the model predicts everything that repeats from trial to trial. Yamins's 48.5% is this number, the median over IT sites.

```python
def brain_scores(K):
    prediction, error = ridge(K, rates, train, test)
    r = correlation(prediction, rates[test])
    explained = r**2 / reliability
    scores = {}
    for area in ["V4", "IT"]:
        sites = (region == area) & reliable
        scores[area] = float(np.median(explained[sites]))
        scores[area + " error"] = float(
            error[sites].mean()
        )  # leave-one-out, training images
    return scores, explained


layers = BLOCKS + ["avgpool"]
profile = []
for source, model, grid in [
    ("7 × 7", net, 7),
    ("1 × 1", net, 1),
    ("untrained", blank, 7),
]:
    found, _ = features(model, hvm, layers, grid=grid)
    for depth, name in enumerate(layers):
        scores, _ = brain_scores(gram(found[name], train))
        profile.append({"features": source, "layer": name, "depth": depth, **scores})
    del found
profile = pd.DataFrame(profile)
trained = profile[profile["features"] == "7 × 7"].set_index("layer")
best_rows = []
for source in ["7 × 7", "1 × 1", "untrained"]:
    rows = profile[profile["features"] == source].set_index("layer")
    for area in ["V4", "IT"]:
        best_rows.append(
            {
                "features": source,
                "area": area,
                "best layer": rows[area].idxmax(),
                "explainable variance predicted, %": round(100 * rows[area].max(), 1),
            }
        )
table(pd.DataFrame(best_rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">features</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">area</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">best layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">explainable variance predicted, %</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer2.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 × 7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer3.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1 × 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer4.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">V4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">IT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer1.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.80</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
styles = {
    "7 × 7": dict(color=COLORS["enc"], ls="-"),
    "1 × 1": dict(color=COLORS["enc"], ls="--"),
    "untrained": dict(color=COLORS["muted"], ls="-"),
}
for ax, area in zip(axes, ["V4", "IT"]):
    for source, style in styles.items():
        rows = profile[profile["features"] == source]
        ax.plot(rows["depth"], rows[area], marker="o", ms=3, label=source, **style)
    ax.set_title(f"{area}, {((region == area) & reliable).sum()} sites")
    ticks = [
        layers.index(n)
        for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
    ]
    ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"], fontsize=8)
axes[0].set_ylabel("explainable variance predicted")
axes[0].legend(title="features", fontsize=8, title_fontsize=8)
fig.suptitle("Which layer of ResNet-50 predicts which area", x=0.02, ha="left")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-07.png" alt="Which layer of ResNet-50 predicts which area. The explainable variance predicted from each layer, V4 on the left and IT on the right. With features on a 7 × 7 grid (solid green) V4 peaks at layer2 and IT at the end of layer3. With one number per channel (1 × 1, dashed) the prediction is worse, most of all in V4. The untrained network (grey) predicts V4 fairly well from its first layers and IT much worse" loading="lazy">

Four things stand out. The hierarchy is there: V4 is predicted best by a block in layer2 and IT by the last block of layer3, as Yamins found with his own network, where V4 peaked at the third of four layers and IT at the top.

The level is high: 57.6% of V4's explainable variance and 57.5% of IT's, against Yamins's 48.5% a decade and many better networks ago. Position matters, and for V4 most: averaged to one number per channel, the best layer predicts 24.9% of V4 and 48.9% of IT.

And the untrained network predicts 42.6% of V4, three quarters of what training gives, but only 32.8% of IT, and its curve for IT falls with depth while the trained one rises. Random filters and pooling already make features good enough for V4; IT takes learning.

The position effect has a twin in the brain. Ha Hong and
colleagues decoded the position, size and pose of objects from the same recordings and found more of each in IT
than in V4<sup class="cite">[<a href="#ref-21" id="cite-22" data-ref="21" aria-label="Reference 21: Hong, H., Yamins, D. L. K., Majaj, N. J., &amp; DiCarlo, J. J. (2016). Explicit information for category-orthogonal object properties increases along the ventral stream. Nature Neuroscience, 19(4), 613–622.">21</a>]</sup>: the stream that says *what* also keeps track of
*where*, and a model that throws positions away loses part of IT.

Here is the best predicted IT site, image by image.

```python
found, _ = features(net, hvm, [trained["IT"].idxmax()])
prediction, _ = ridge(gram(found[trained["IT"].idxmax()], train), rates, train, test)
del found
r_site = correlation(prediction, rates[test])
site = it_sites[np.argmax(r_site[it_sites])]
fig, ax = plt.subplots(figsize=(4.6, 3.8))
palette = plt.get_cmap("tab10")
for k, name in enumerate(CATEGORIES):
    shown_here = category[test] == name
    x, y = prediction[shown_here, site], rates[test][shown_here, site]
    ax.scatter(x, y, s=10, color=palette(k), label=name)
ax.set_xlabel("predicted by ResNet-50")
ax.set_ylabel("recorded")
ax.set_title(f"IT site {site}, test images, r = {r_site[site]:.2f}")
ax.legend(fontsize=7, ncol=2, markerscale=1.5)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-08.png" alt="One IT site predicted image by image. Horizontally, ResNet-50&#x27;s prediction for site 10 on each test image; vertically, what was recorded, with a colour per category and r = 0.85. The dots stretch along the diagonal, and the upper right corner holds mostly faces and fruits" loading="lazy">

This site likes faces and fruits best, and the regression, fitted on other images, ranks the held-out faces and
fruits highest too. Across the 640 test images its predictions follow the recording with a correlation of 0.85.

<div class="callout" markdown="1">
<p class="callout-label">For engineers</p>

Every number in this section depends on choices that look like plumbing: how features are
pooled, how the layer is chosen, what the regression may do. Pooling each channel to one number cut V4's share
from 57.6% to 24.9%. A flexible enough regression can fit almost anything, and Conwell and colleagues warn that
the standard linking methods "may be too flexible" to tell models apart<sup class="cite">[<a href="#ref-22" id="cite-23" data-ref="22" aria-label="Reference 22: Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., &amp; Konkle, T. (2024). A large-scale examination of inductive biases shaping high-level visual representation in brains and machines. Nature Communications, 15, 9383.">22</a>]</sup>. Here the penalty is always chosen on training images, and in
section 8 so is the layer; the profile above shows every layer's test score, so its best point is a slightly
optimistic one.
</div>

## 5. Face units in a network that never learned faces

ImageNet's thousand classes include grooms, scuba divers and ballplayers, and no class for faces. Yet faces appear in many of its photographs, and the network may have learned something about them anyway.

A neuroscientist looking for face cells uses a *localiser*: show faces and other things, and keep the cells that answer more to faces. We do the same with the images the monkeys saw, which include eight 3D faces among the other seven categories.

For each channel of the first block of the last stage, averaged over its 7 × 7 map, we compute $$d'$$, the difference between its mean response to one category and to all the rest, in units of their pooled spread. The localiser knows only categories, so it can use all 3,200 images.

```python
LESION_LAYER = "layer4.0"
found, _ = features(net, hvm, [LESION_LAYER, "avgpool"], grid=1)
channels = found[LESION_LAYER].float().cpu().numpy()  # images × 2,048 channels
intact = found["avgpool"]  # what the network's classifier reads: 2,048 numbers per image

selectivity = {}
for name in CATEGORIES:
    inside = channels[category == name]
    outside = channels[category != name]
    spread = np.sqrt((inside.var(0) + outside.var(0)) / 2) + 1e-9
    selectivity[name] = (inside.mean(0) - outside.mean(0)) / spread
summary = []
for name in CATEGORIES:
    summary.append(
        {
            "category": name,
            "channels with d′ above 1": int((selectivity[name] > 1).sum()),
            "highest d′": round(float(selectivity[name].max()), 2),
        }
    )
table(pd.DataFrame(summary))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">category</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">channels with d′ above 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">highest d′</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.38</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.75</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.66</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.41</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.57</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(2, 8, figsize=(9, 2.7))
for row, name in enumerate(["Faces", "Cars"]):
    unit = int(np.argmax(selectivity[name]))
    favourites = np.argsort(channels[:, unit])[::-1][:8]
    for ax, i in zip(axes[row], favourites):
        ax.imshow(hvm_images[i])
        ax.set_axis_off()
    axes[row, 0].set_title(
        f"channel {unit}, the most {name[:-1].lower()}-selective", loc="left", fontsize=9
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-09.png" alt="A face channel in a network nobody taught faces. Above, the eight favourite images of channel 1848, the most selective for faces, and all eight are faces; below, those of channel 670, the most selective for cars, and all eight are cars" loading="lazy">

Faces get the most selective channels of any category: 72 channels with $$d'$$ above 1 and the highest $$d'$$ of all, 2.86. The favourite images of the top face channel are faces, rotated, shrunk and pasted onto hills and rooms, and the car channel's favourites are cars in every pose.

A $$d'$$ near 3 is selective, though nothing like the middle face patch, where 97% of the visually responsive cells answered to faces at least twice as strongly as to other objects.

A lesion tells more than a localiser, because it asks what the units are *for*. Patients with prosopagnosia can't recognise faces after damage to the fusiform gyrus, and the patient CK of Morris Moscovitch and colleagues had the opposite problem: he couldn't recognise objects or read, yet recognised faces normally<sup class="cite">[<a href="#ref-23" id="cite-24" data-ref="23" aria-label="Reference 23: Moscovitch, M., Winocur, G., &amp; Behrmann, M. (1997). What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition. Journal of Cognitive Neuroscience, 9(5), 555–604.">23</a>]</sup>.

We can lesion the network precisely. First a decoder learns to name the 64 objects from the intact network's last layer, the 2,048 numbers its classifier reads: the same ridge regression as before, now predicting which object is in the image, trained on four fifths of the images and tested on the fifth, five times over.

Then we silence the 2% most selective channels of one category, 41 of 2,048, set them to zero on every image, and ask the same decoder to name the objects. It isn't retrained, as a patient's brain isn't rewired the next morning. Each category gets its own lesion, and five lesions of 41 random channels are the control.

```python
OBJECTS = sorted(set(obj))
which = np.array([OBJECTS.index(o) for o in obj])
one_hot = np.eye(len(OBJECTS))[which]  # the decoder predicts these, one column per object
fold = np.zeros(len(stimuli), int)
for rows_of_object in stimuli.groupby("object_name").indices.values():
    fold[rng.permutation(rows_of_object)] = np.arange(len(rows_of_object)) % 5


def identity_accuracy(readout):
    correct = np.zeros(len(stimuli), bool)
    for k in range(5):
        held = fold == k
        # fit on the intact network's four fifths, read the held-out fifth from `readout`
        mixed = torch.where(
            torch.as_tensor(held, device=device)[:, None], readout, intact
        )
        scores, _ = ridge(gram(mixed, ~held), one_hot, ~held, held)
        correct[held] = scores.argmax(1) == which[held]
    return pd.Series(correct).groupby(category).mean()


def lesioned(units):
    units = torch.as_tensor(np.asarray(units), device=device)

    def silence(module, inputs, output):
        output[:, units] = 0
        return output

    hook = dict(net.named_modules())[LESION_LAYER].register_forward_hook(silence)
    found, _ = features(net, hvm, ["avgpool"], grid=1)
    hook.remove()
    return found["avgpool"]


COUNT = round(0.02 * channels.shape[1])
accuracy = {"intact": identity_accuracy(intact)}
for name in CATEGORIES:
    most_selective = np.argsort(selectivity[name])[-COUNT:]
    accuracy[name] = identity_accuracy(lesioned(most_selective))
random_lesions = []
for _draw in range(5):
    units = rng.choice(channels.shape[1], COUNT, replace=False)
    random_lesions.append(identity_accuracy(lesioned(units)))
accuracy["random"] = pd.concat(random_lesions, axis=1).mean(axis=1)
accuracy = pd.DataFrame(accuracy).T  # rows: what was silenced; columns: objects named
print(f"chance: {1 / 8:.1%} within a category")
shown_accuracy = (100 * accuracy).round(1)
display(table(shown_accuracy.rename_axis("silenced").reset_index()))
```

<pre class="tfs-printed" markdown="0"><code>chance: 12.5% within a category</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">silenced</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Animals</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Boats</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Cars</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Chairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Faces</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Fruits</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Planes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Tables</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Animals</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Boats</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cars</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">94.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Chairs</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Faces</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Fruits</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Planes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">79.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tables</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.60</td></tr></tbody></table></div>

```python
change = 100 * (accuracy.drop(index="intact") - accuracy.loc["intact"])
fig, ax = plt.subplots(figsize=(6.2, 4.4))
limit = np.abs(change.values).max()
image = ax.imshow(change.values, cmap="RdBu", vmin=-limit, vmax=limit)
ax.set_xticks(range(8), CATEGORIES, rotation=40, ha="right", fontsize=8)
row_names = [f"{n.lower()} channels" for n in change.index]
ax.set_yticks(range(len(change)), row_names, fontsize=8)
ax.set_xlabel("objects the decoder names")
ax.set_ylabel("channels silenced")
ax.grid(False)
for i in range(len(change)):
    for j in range(8):
        value = change.values[i, j]
        ink = "white" if abs(value) > 0.6 * limit else "black"
        ax.text(j, i, f"{value:+.0f}", ha="center", va="center", fontsize=7, color=ink)
plt.colorbar(image, label="change in accuracy, points")
ax.set_title("A lesion of 41 channels and what it costs")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-10.png" alt="A lesion of 41 channels and what it costs" loading="lazy">

The diagonal is the result. Silencing the 41 channels of one category costs the network that category: planes lose
17.6 points, cars 15.2, tables 14.0, fruits 11.0, chairs 9.5, boats 8.0 and animals 3.7. The other categories lose
3.6 points at worst and usually less than one, and random lesions of the same size cost at most 2.4. This is a
double dissociation, the pattern neuropsychologists can find only in rare patients, and in a network it takes a few
minutes.

Faces are the exception, and it tells the most. The network has more face-selective channels than for any other category, yet names the eight faces correctly only 15.8% of the time, where guessing gives 12.5%.

It finds faces and can barely tell one from another, so the face lesion has little to take: the drop to 5.5%, below chance, is the decoder misreading features it was never trained on.

Katharina Dobs, Nancy Kanwisher and colleagues needed a network trained on face identities as well as objects to find face filters whose lesion costs face recognition and spares objects<sup class="cite">[<a href="#ref-24" id="cite-25" data-ref="24" aria-label="Reference 24: Dobs, K., Martinez, J., Kell, A. J. E., &amp; Kanwisher, N. (2022). Brain-like functional specialization emerges spontaneously in deep neural networks. Science Advances, 8(11), eabl8913.">24</a>]</sup>.

Face-selective units turn up even in networks with random weights<sup class="cite">[<a href="#ref-25" id="cite-26" data-ref="25" aria-label="Reference 25: Baek, S., Song, M., Jang, J., Kim, G., &amp; Paik, S.-B. (2021). Face detection in untrained deep neural networks. Nature Communications, 12, 7328.">25</a>]</sup>, and face cells in monkeys respond to non-face objects in a graded way that networks trained on objects predict<sup class="cite">[<a href="#ref-26" id="cite-27" data-ref="26" aria-label="Reference 26: Vinken, K., Prince, J. S., Konkle, T., &amp; Livingstone, M. S. (2023). The neural code for &quot;face cells&quot; is not face-specific. Science Advances, 9(35), eadg1736.">26</a>]</sup>. In networks, at least, selectivity for faces comes cheap, and recognising one face from another takes training on faces.

## 6. How the network and the cortex arrange objects

An encoding model fits weights, and a flexible enough fit can make many models look alike. Representational similarity analysis, the method Nikolaus Kriegeskorte introduced, fits nothing.

It describes a brain area, or a layer, by how different every pair of images looks to it, $$1 - $$ the correlation of the two activity patterns, and compares the resulting matrices directly<sup class="cite">[<a href="#ref-27" id="cite-28" data-ref="27" aria-label="Reference 27: Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., &amp; Bandettini, P. A. (2008). Matching categorical object representations in inferior temporal cortex of man and monkey. Neuron, 60(6), 1126–1141. Data: rsagroup/rsatoolbox, MIT.">27</a>]</sup>.

Its classic data are 92 photographs of faces, bodies, animals, objects and places, seen by four people in an fMRI scanner, two sessions each, and by two monkeys with 674 IT neurons recorded between them<sup class="cite">[<a href="#ref-28" id="cite-29" data-ref="28" aria-label="Reference 28: Kiani, R., Esteky, H., Mirpour, K., &amp; Tanaka, K. (2007). Object category structure in response patterns of neuronal population in monkey inferior temporal cortex. Journal of Neurophysiology, 97(6), 4296–4309.">28</a>]</sup>. The matrices and the images ship with the RSA toolbox.

```python
TOOLBOX = "https://raw.githubusercontent.com/rsagroup/rsatoolbox/main/demos/92imageData/"
supplement = loadmat(
    fetch(TOOLBOX + "Kriegeskorte_Neuron2008_supplementalData.mat", "k2008.mat")
)
brain_rdms = loadmat(fetch(TOOLBOX + "92_brainRDMs.mat", "brain_rdms.mat"))["RDMs"]
model_rdms = loadmat(fetch(TOOLBOX + "92_modelRDMs.mat", "model_rdms.mat"))["Models"][0]
images92 = [Image.fromarray(s["image"]) for s in supplement["stimuli_92objs"][0]]
kinds92 = [str(s["category"][0]) for s in supplement["stimuli_92objs"][0]]
print(pd.Series(kinds92).value_counts().to_dict())

fig, axes = plt.subplots(4, 23, figsize=(10, 2.0))
for ax, picture in zip(axes.flat, images92):
    ax.imshow(picture)
    ax.set_axis_off()
plt.subplots_adjust(wspace=0.05, hspace=0.05)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;natural inanimate&#x27;: 23, &#x27;artificial inanimate&#x27;: 21, &#x27;human face&#x27;: 12, &#x27;human bodypart&#x27;: 12, &#x27;nonhuman face&#x27;: 12, &#x27;nonhuman bodypart&#x27;: 12}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-11.png" alt="Kriegeskorte&#x27;s 92 images. Four rows of small photos on grey, with hands, ears and other body parts, human faces, animals, fruits and vegetables, buildings, landscapes and man-made objects" loading="lazy">

We compare matrices with Kendall's $$\tau_A$$, the share of pairs of pairs that two matrices put in the same order minus the share they put in opposite order. Hamed Nili and colleagues recommend it over Spearman's correlation because it doesn't flatter simple categorical models, which predict many ties<sup class="cite">[<a href="#ref-29" id="cite-30" data-ref="29" aria-label="Reference 29: Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &amp; Kriegeskorte, N. (2014). A toolbox for representational similarity analysis. PLoS Computational Biology, 10(4), e1003553.">29</a>]</sup>.

The people's agreement with each other sets the *noise ceiling*: each person against the average of all four is an upper bound for what a true model could reach, each person against the average of the other three a lower bound.

```python
pairs = np.triu_indices(92, 1)
people_rdms = np.zeros((4, 92, 92))
for person in range(4):
    for session in range(2):
        people_rdms[person] += brain_rdms[0, person, session]["RDM"] / 2
human_it = people_rdms.mean(0)[pairs]
named = {str(m["name"][0]): m["RDM"][pairs] for m in model_rdms}
monkey_it = named["monkeyIT"]


def tau_a(a, b):
    a = torch.as_tensor(a, dtype=torch.float32, device=device)
    b = torch.as_tensor(b, dtype=torch.float32, device=device)
    agree = 0.0
    for rows in torch.arange(len(a), device=device).split(1024):
        agree += (
            (torch.sign(a[rows, None] - a) * torch.sign(b[rows, None] - b)).sum().item()
        )
    return agree / (len(a) * (len(a) - 1))


upper = np.mean([tau_a(people_rdms[p][pairs], human_it) for p in range(4)])
lower = np.mean(
    [
        tau_a(people_rdms[p][pairs], np.delete(people_rdms, p, 0).mean(0)[pairs])
        for p in range(4)
    ]
)
print(f"noise ceiling of human IT: {lower:.3f} to {upper:.3f}")
for name in ["monkeyIT", "animacy", "V1", "HMAX"]:
    print(f"{name} against human IT: τA = {tau_a(named[name], human_it):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>noise ceiling of human IT: 0.258 to 0.476
monkeyIT against human IT: τA = 0.304
animacy against human IT: τA = 0.340
V1 against human IT: τA = 0.026
HMAX against human IT: τA = 0.149</code></pre>

The four people agree with one another at $$\tau_A$$ between 0.258 and 0.476, the band where a true model of human IT should land. Monkey IT, recorded with electrodes in another species, scores 0.304 against them, inside the band: Kriegeskorte's headline, the same category structure in man and monkey.

A model that knows only whether each object is alive scores 0.340, also inside. A model of V1 scores 0.026, and HMAX, a hierarchical model of the ventral stream built by hand<sup class="cite">[<a href="#ref-30" id="cite-31" data-ref="30" aria-label="Reference 30: Riesenhuber, M., &amp; Poggio, T. (1999). Hierarchical models of object recognition in cortex. Nature Neuroscience, 2(11), 1019–1025.">30</a>]</sup>, 0.149. Now the network, layer by layer.

```python
def rdm(x):
    x = x.float()
    x = x - x.mean(1, keepdim=True)
    x = F.normalize(x, dim=1)
    return (1 - x @ x.T).cpu().numpy()


pictures92 = as_pictures(images92)
found, _ = features(net, pictures92, layers)
rsa = []
for depth, name in enumerate(layers):
    layer_rdm = rdm(found[name])[pairs]
    rsa.append(
        {
            "layer": name,
            "depth": depth,
            "human IT": tau_a(layer_rdm, human_it),
            "monkey IT": tau_a(layer_rdm, monkey_it),
        }
    )
rsa = pd.DataFrame(rsa)
for area in ["human IT", "monkey IT"]:
    best = rsa.loc[rsa[area].idxmax()]
    print(f"best layer against {area}: {best['layer']}, τA = {best[area]:.3f}")

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.axhspan(
    lower, upper, color=COLORS["data"], alpha=0.15, lw=0, label="noise ceiling, human IT"
)
ax.plot(
    rsa["depth"],
    rsa["human IT"],
    marker="o",
    ms=3,
    color=COLORS["enc"],
    label="against human IT",
)
ax.plot(
    rsa["depth"],
    rsa["monkey IT"],
    marker="o",
    ms=3,
    color=COLORS["att"],
    label="against monkey IT",
)
ax.axhline(
    tau_a(named["animacy"], human_it),
    color=COLORS["dec"],
    ls="--",
    lw=1.2,
    label="animate or not, against human IT",
)
ticks = [
    layers.index(n) for n in ["layer1.0", "layer2.0", "layer3.0", "layer4.0", "avgpool"]
]
ax.set_xticks(ticks, ["layer1", "layer2", "layer3", "layer4", "pool"])
ax.set_ylabel("Kendall's τA")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("ResNet-50 against the cortex, 92 images")
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>best layer against human IT: layer4.2, τA = 0.198
best layer against monkey IT: layer4.2, τA = 0.217</code></pre>

<img class="tfs-output" src="/assets/posts/cog/04/output-12.png" alt="ResNet-50 against the cortex, 92 images" loading="lazy">

```python
best_layer = rsa.loc[rsa["human IT"].idxmax(), "layer"]
shown_rdms = [
    ("human IT", human_it),
    ("monkey IT", monkey_it),
    (f"ResNet-50, {best_layer}", rdm(found[best_layer])[pairs]),
    ("animate or not", named["animacy"]),
]
del found
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, (title, vector) in zip(axes, shown_rdms):
    full = np.zeros((92, 92))
    full[pairs] = (
        pd.Series(vector).rank(pct=True).values
    )  # ranks, which is what RSA compares
    ax.imshow(full + full.T, cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-13.png" alt="How different 92 images are to people, to monkeys and to a network. Four matrices: human IT, monkey IT, ResNet-50&#x27;s layer4.2 and a model that only tells the living from the lifeless. The more intense the cell, the more alike the two images" loading="lazy">

ResNet-50 stays below the band at every depth and rises only at the end of layer4, where it reaches 0.198 against human IT and 0.217 against monkey IT, less than the model that knows only what's alive. The matrices show why.

In human and monkey IT, faces cluster together whether they're human or animal: the two dark squares on the diagonal and their twins off it. The network groups human faces tightly, leaves animal faces among the other animals, and draws the line between animate and inanimate faintly.

Seyed-Mahdi Khaligh-Razavi and Kriegeskorte found the same with AlexNet: none of its layers reached the noise ceiling until they remixed the last one with three linear classifiers, animate against inanimate, face against non-face and body against non-body, and then it did <sup class="cite">[<a href="#ref-31" id="cite-32" data-ref="31" aria-label="Reference 31: Khaligh-Razavi, S.-M., &amp; Kriegeskorte, N. (2014). Deep supervised, but not unsupervised, models may explain IT cortical representation. PLoS Computational Biology, 10(11), e1003915.">31</a>]</sup>. The network has the information; it weighs it differently from the cortex.

## 7. Shape or texture

People sort objects by shape: a cat-shaped thing is a cat, whatever it's made of. Geirhos and colleagues asked whether networks do.

They took images of 16 kinds of objects and repainted each with the texture of another by style transfer, a cat with the skin of an elephant among them, 1,280 images in all, and asked ten people and several networks what they saw<sup class="cite">[<a href="#ref-6" id="cite-33" data-ref="6" aria-label="Reference 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>.

The *shape bias* is the share of answers that named the shape, among the answers that named either the shape or the texture.

```python
MVH = "https://github.com/bethgelab/model-vs-human/"
RAW = "https://raw.githubusercontent.com/bethgelab/model-vs-human/master/"
archive = fetch(MVH + "releases/download/v0.1/cue-conflict.tar.gz", "cue-conflict.tar.gz")
cue_names, cue_images = [], []
with tarfile.open(archive) as tar:
    for member in sorted(tar.getmembers(), key=lambda m: m.name):
        if member.name.endswith(".png"):
            cue_names.append(member.name.split("/")[-1])
            cue_images.append(
                Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            )
cue = pd.DataFrame(
    {
        "shape": [re.sub(r"\d+", "", n.split("-")[0]) for n in cue_names],
        "texture": [
            re.sub(r"\d+", "", n.split("-")[1].removesuffix(".png")) for n in cue_names
        ],
    },
    index=cue_names,
)
print(len(cue), "images,", (cue["shape"] != cue["texture"]).sum(), "with a conflict")

people = []
for person in range(1, 11):
    name = f"cue-conflict_subject-{person:02d}_session_1.csv"
    people.append(pd.read_csv(fetch(RAW + "raw-data/cue-conflict/" + name, name)))
people = pd.concat(people, ignore_index=True)
people["image"] = people["imagename"].str.split("_").str[-1]
print(len(people), "answers from", people["subj"].nunique(), "people")


def shape_bias(images, answers):
    shape = cue.loc[images, "shape"].values
    texture = cue.loc[images, "texture"].values
    conflict = shape != texture
    said_shape = ((np.asarray(answers) == shape) & conflict).sum()
    said_texture = ((np.asarray(answers) == texture) & conflict).sum()
    return said_shape / (said_shape + said_texture)


per_person = {}
for person, answers in people.groupby("subj"):
    per_person[person] = shape_bias(answers["image"], answers["object_response"])
per_person = pd.Series(per_person)
print(
    f"people's shape bias: {per_person.mean():.1%}, "
    f"from {per_person.min():.1%} to {per_person.max():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>1280 images, 1200 with a conflict
12800 answers from 10 people
people&#x27;s shape bias: 95.8%, from 91.9% to 98.7%</code></pre>

A network trained on ImageNet answers with one of a thousand classes. Geirhos's toolbox maps them onto the 16
categories, all the dog breeds to dog, all the tabbies and Siamese to cat, and averages the probabilities within each
category. We read the mapping from their code.

```python
source = fetch(
    RAW + "modelvshuman/helper/human_categories.py", "human_categories.py"
).read_text()
SIXTEEN = {}
for name, listed in re.findall(r"(\w+)_indices = (\[[^\]]*\])", source):
    SIXTEEN[name] = [int(i) for i in re.findall(r"\d+", listed)]
print({name: len(indices) for name, indices in SIXTEEN.items()})


def decide(logits):
    probabilities = logits.softmax(1).numpy()
    names = sorted(SIXTEEN)
    scores = np.stack([probabilities[:, SIXTEEN[n]].mean(1) for n in names], axis=1)
    return np.array(names)[scores.argmax(1)]


cue_pictures = as_pictures(cue_images)
if SMOKE:
    cue_names, cue_images, cue_pictures = (
        cue_names[::8],
        cue_images[::8],
        cue_pictures[::8],
    )
_, logits = features(net, cue_pictures, [])
resnet_answers = decide(logits)
print(f"ResNet-50's shape bias: {shape_bias(cue_names, resnet_answers):.1%}")
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;airplane&#x27;: 1, &#x27;bear&#x27;: 4, &#x27;bicycle&#x27;: 2, &#x27;bird&#x27;: 49, &#x27;boat&#x27;: 5, &#x27;bottle&#x27;: 7, &#x27;car&#x27;: 3, &#x27;cat&#x27;: 6, &#x27;chair&#x27;: 4, &#x27;clock&#x27;: 3, &#x27;dog&#x27;: 109, &#x27;elephant&#x27;: 2, &#x27;keyboard&#x27;: 2, &#x27;knife&#x27;: 1, &#x27;oven&#x27;: 1, &#x27;truck&#x27;: 8}
ResNet-50&#x27;s shape bias: 21.5%</code></pre>

```python
votes = people.groupby("image")["object_response"].agg(
    lambda a: a.value_counts().index[0]
)
agree = people.groupby("image")["object_response"].agg(lambda a: a.value_counts().iloc[0])
said = pd.Series(resnet_answers, index=cue_names)
examples = []
for n in cue_names:
    conflict = cue.loc[n, "shape"] != cue.loc[n, "texture"]
    people_saw_shape = votes[n] == cue.loc[n, "shape"]
    if conflict and people_saw_shape and said[n] == cue.loc[n, "texture"]:
        examples.append(n)
picked = rng.choice(examples, size=6, replace=False)
fig, axes = plt.subplots(1, 6, figsize=(10, 2.4))
for ax, n in zip(axes, picked):
    ax.imshow(cue_images[cue_names.index(n)])
    ax.set_title(f"people: {votes[n]} ({agree[n]}/10)\nResNet-50: {said[n]}", fontsize=8)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-14.png" alt="Six images in which people saw the shape and ResNet-50 the texture. In order, what people said and what the network said: bird and bottle; bird and bicycle; bicycle and truck; knife and bird; boat and clock; chair and bottle" loading="lazy">

Ten people chose the shape 95.8% of the time, from 91.9% to 98.7%, close to the 95.9% of the paper. ResNet-50 chose it 21.5% of the time, in line with the 22.1% Geirhos and colleagues reported.

To ResNet-50 a bird with the texture of bottles is a bottle, a bicycle with the texture of a truck is a truck, a knife with the texture of a bird is a bird.

Bigger models have closed part of the gap: a vision transformer with 22 billion parameters, fine-tuned on ImageNet, reached a shape bias of 87%<sup class="cite">[<a href="#ref-32" id="cite-34" data-ref="32" aria-label="Reference 32: Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). Scaling vision transformers to 22 billion parameters. Proceedings of the 40th International Conference on Machine Learning, PMLR 202, 7480–7512.">32</a>]</sup>, and across 17 kinds of distorted images the best models now match people's accuracy while still making different errors from theirs<sup class="cite">[<a href="#ref-33" id="cite-35" data-ref="33" aria-label="Reference 33: Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2021). Partial success in closing the gap between human and machine vision. Advances in Neural Information Processing Systems, 34, 23885–23899.">33</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">For psychologists</p>

The name comes from developmental psychology. Barbara Landau, Linda Smith and Susan Jones
showed 2- and 3-year-olds a new object with a new name and asked which other objects had the same name: children
and adults *"weight shape more heavily than they do size or texture"*, and the bias grows with age ([Landau et al.,
1988](https://doi.org/10.1016/0885-2014(88)90014-7)). In people, the shape bias is tied to learning words for
things; nothing in ImageNet training asks a network for it.
</div>

## 8. Twenty networks against the brain

Everything so far was one network. Now the question of the hook: does a network that recognises objects better resemble the ventral stream more?

We run the same three tests on twenty networks: IT and V4 predicted from the layer chosen by its leave-one-out error on the training images, the arrangement of the 92 objects in that same layer against human and monkey IT, and the shape bias of the network's answers.

Sixteen networks come from torchvision with their published ImageNet accuracy, from AlexNet of 2012 to ConvNeXt and vision transformers.

Some isolate one change each: ResNet-50 with its original training and with a newer recipe that adds nearly 5 points of accuracy to the same architecture; transformers trained on ImageNet alone, and a RegNet and two transformers pretrained on 3.6 billion Instagram images and read out with a linear layer, the SWAG weights<sup class="cite">[<a href="#ref-34" id="cite-36" data-ref="34" aria-label="Reference 34: Singh, M., Gustafson, L., Adcock, A., et al. (2022). Revisiting weakly supervised pre-training of visual perception models. CVPR 2022. (The SWAG weights.)">34</a>]</sup>.

Three more are ResNet-50s fed a different diet: Stylized-ImageNet, where every photo is repainted in the style of a random painting so that texture tells nothing<sup class="cite">[<a href="#ref-6" id="cite-37" data-ref="6" aria-label="Reference 6: Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., &amp; Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. ICLR 2019. Data: rgeirhos/texture-vs-shape, CC BY 4.0; bethgelab/model-vs-human.">6</a>]</sup>; Stylized-ImageNet and ImageNet together; and ImageNet with adversarial training, which teaches the network to ignore small perturbations<sup class="cite">[<a href="#ref-35" id="cite-38" data-ref="35" aria-label="Reference 35: Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., &amp; Madry, A. (2020). Do adversarially robust ImageNet models transfer better? Advances in Neural Information Processing Systems, 33, 3533–3545. Weights: madrylab/robust-imagenet-models, MIT.">35</a>]</sup>. The untrained ResNet-50 completes the set.

```python
ZOO = [
    ("AlexNet", "alexnet", "IMAGENET1K_V1"),
    ("VGG-16", "vgg16", "IMAGENET1K_V1"),
    ("ResNet-18", "resnet18", "IMAGENET1K_V1"),
    ("ResNet-50", "resnet50", "IMAGENET1K_V1"),
    ("ResNet-50, new recipe", "resnet50", "IMAGENET1K_V2"),
    ("ResNet-152, new recipe", "resnet152", "IMAGENET1K_V2"),
    ("MobileNetV3-L", "mobilenet_v3_large", "IMAGENET1K_V2"),
    ("EfficientNet-B0", "efficientnet_b0", "IMAGENET1K_V1"),
    ("EfficientNet-B4", "efficientnet_b4", "IMAGENET1K_V1"),
    ("ConvNeXt-T", "convnext_tiny", "IMAGENET1K_V1"),
    ("ConvNeXt-L", "convnext_large", "IMAGENET1K_V1"),
    ("RegNetY-16GF, SWAG", "regnet_y_16gf", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-B/32", "vit_b_32", "IMAGENET1K_V1"),
    ("ViT-B/16", "vit_b_16", "IMAGENET1K_V1"),
    ("ViT-L/16, SWAG", "vit_l_16", "IMAGENET1K_SWAG_LINEAR_V1"),
    ("ViT-H/14, SWAG", "vit_h_14", "IMAGENET1K_SWAG_LINEAR_V1"),
]
GEIRHOS = "https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/"
MADRY = "https://huggingface.co/madrylab/robust-imagenet-models/resolve/main/"
DIETS = [  # ResNet-50 on other diets, with the ImageNet accuracy their authors report
    (
        "ResNet-50, Stylized-ImageNet",
        GEIRHOS
        + "6f41d2e86fc60566f78de64ecff35cc61eb6436f/"
        + "resnet50_train_60_epochs-c8e5653e.pth.tar",
        60.18,
    ),
    (
        "ResNet-50, Stylized + ImageNet",
        GEIRHOS + "60b770e128fffcbd8562a3ab3546c1a735432d03/"
        "resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar",
        74.59,
    ),
    ("ResNet-50, adversarial training", MADRY + "resnet50_l2_eps3.ckpt", 62.83),
]
BLOCK_TYPES = (
    resnet.BasicBlock,
    resnet.Bottleneck,
    vision_transformer.EncoderBlock,
    convnext.CNBlock,
    efficientnet.MBConv,
    efficientnet.FusedMBConv,
    regnet.ResBottleneckBlock,
    mobilenetv3.InvertedResidual,
)


def candidate_layers(model, most=10):
    names = [n for n, m in model.named_modules() if isinstance(m, BLOCK_TYPES)]
    if not names:  # AlexNet and VGG: the output of every convolution
        names = [
            f"features.{i}"
            for i, m in enumerate(model.features)
            if isinstance(m, nn.ReLU)
        ]
    spaced = np.linspace(0, len(names) - 1, min(most, len(names))).round().astype(int)
    return [names[i] for i in sorted(set(spaced))]


def load_torchvision(arch, weights):
    chosen = torchvision.models.get_model_weights(arch)[weights]
    model = torchvision.models.get_model(arch)
    model.load_state_dict(weights_of(chosen))
    (DATA / chosen.url.split("/")[-1]).unlink()  # a few of them weigh gigabytes
    return model.eval().to(device), chosen.meta["_metrics"]["ImageNet-1K"]["acc@1"]


def load_resnet50_checkpoint(url):
    path = fetch(url, url.split("/")[-1])
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )  # the authors' files
    path.unlink()
    state = (
        checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint["model"]
    )
    clean = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key.startswith(
            ("attacker.", "normalizer.")
        ):  # the adversarial training machinery
            continue
        clean[key.removeprefix("model.")] = value
    model = torchvision.models.resnet50()
    model.load_state_dict(clean)
    return model.eval().to(device)


def evaluate(model):
    layers = candidate_layers(model)
    found, _ = features(model, hvm, layers)
    scores = {}
    for name in layers:
        scores[name], _ = brain_scores(gram(found[name], train))
    del found
    chosen = {}
    for area in ["V4", "IT"]:
        chosen[area] = layers[0]
        for name in layers:
            if scores[name][area + " error"] < scores[chosen[area]][area + " error"]:
                chosen[area] = name
    found, _ = features(model, pictures92, [chosen["IT"]])
    layer_rdm = rdm(found[chosen["IT"]])[pairs]
    _, logits = features(model, cue_pictures, [])
    return {
        "V4": scores[chosen["V4"]]["V4"],
        "IT": scores[chosen["IT"]]["IT"],
        "human IT, τA": tau_a(layer_rdm, human_it),
        "monkey IT, τA": tau_a(layer_rdm, monkey_it),
        "shape bias": shape_bias(cue_names, decide(logits)),
        "IT layer": f"{layers.index(chosen['IT']) + 1} of {len(layers)}",
    }
```

Each network takes between some ten seconds and a few minutes on a T4, most of it spent passing the 3,200 images through
it.

```python
if SMOKE:
    ZOO, DIETS = ZOO[2:3], DIETS[:1]
results = []
for label, arch, weights in ZOO:
    start = time.time()
    model, top1 = load_torchvision(arch, weights)
    family = "transformer" if arch.startswith("vit") else "CNN"
    scores = evaluate(model)
    results.append({"network": label, "kind": family, "ImageNet top-1": top1, **scores})
    del model
    torch.cuda.empty_cache()
    seconds = time.time() - start
    print(
        f"{label}: IT {scores['IT']:.3f}, "
        f"shape bias {scores['shape bias']:.2f}, {seconds:.0f} s"
    )
for label, url, top1 in DIETS:
    scores = evaluate(load_resnet50_checkpoint(url))
    results.append(
        {"network": label, "kind": "other diet", "ImageNet top-1": top1, **scores}
    )
    torch.cuda.empty_cache()
    print(f"{label}: IT {scores['IT']:.3f}, shape bias {scores['shape bias']:.2f}")
results.append(
    {
        "network": "ResNet-50, untrained",
        "kind": "untrained",
        "ImageNet top-1": 0.1,
        **evaluate(blank),
    }
)
results = pd.DataFrame(results)
shown_results = results.sort_values("ImageNet top-1").round(3)
table(shown_results.rename(columns={"ImageNet top-1": "ImageNet top-1, %"}))
```

<pre class="tfs-printed" markdown="0"><code>AlexNet: IT 0.535, shape bias 0.24, 8 s
VGG-16: IT 0.561, shape bias 0.08, 29 s
ResNet-18: IT 0.569, shape bias 0.21, 10 s
ResNet-50: IT 0.575, shape bias 0.21, 20 s
ResNet-50, new recipe: IT 0.567, shape bias 0.17, 20 s
ResNet-152, new recipe: IT 0.571, shape bias 0.24, 29 s
MobileNetV3-L: IT 0.574, shape bias 0.20, 14 s
EfficientNet-B0: IT 0.570, shape bias 0.24, 13 s
EfficientNet-B4: IT 0.572, shape bias 0.38, 20 s
ConvNeXt-T: IT 0.578, shape bias 0.22, 20 s
ConvNeXt-L: IT 0.579, shape bias 0.28, 51 s
RegNetY-16GF, SWAG: IT 0.585, shape bias 0.32, 47 s
ViT-B/32: IT 0.527, shape bias 0.61, 19 s
ViT-B/16: IT 0.564, shape bias 0.38, 29 s
ViT-L/16, SWAG: IT 0.549, shape bias 0.50, 94 s
ViT-H/14, SWAG: IT 0.542, shape bias 0.50, 200 s
ResNet-50, Stylized-ImageNet: IT 0.570, shape bias 0.81
ResNet-50, Stylized + ImageNet: IT 0.583, shape bias 0.35
ResNet-50, adversarial training: IT 0.574, shape bias 0.65</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">network</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kind</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ImageNet top-1, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">V4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">IT</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">human IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">monkey IT, τA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shape bias</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">IT layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">AlexNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 of 5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized-ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, adversarial training</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">69.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">VGG-16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">71.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, Stylized + ImageNet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other diet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MobileNetV3-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">76.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-50, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-B/16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ResNet-152, new recipe</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-T</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">9 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EfficientNet-B4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RegNetY-16GF, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">7 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ConvNeXt-L</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CNN</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">84.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-L/16, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4 of 10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ViT-H/14, SWAG</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">transformer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 of 10</td></tr></tbody></table></div>

```python
imagenet = results[results["kind"].isin(["CNN", "transformer"])]
marks = {
    "CNN": dict(marker="o", color=COLORS["enc"]),
    "transformer": dict(marker="s", color=COLORS["att"]),
    "other diet": dict(marker="D", color=COLORS["data"]),
}
untrained = results[results["kind"] == "untrained"].iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, column in zip(axes, ["IT", "V4", "human IT, τA"]):
    for kind, mark in marks.items():
        rows = results[results["kind"] == kind]
        ax.scatter(rows["ImageNet top-1"], rows[column], s=26, label=kind, **mark)
    ax.axhline(untrained[column], color=COLORS["muted"], ls="--", lw=1, label="untrained")
    rho = spearmanr(imagenet["ImageNet top-1"], imagenet[column])[0]
    ax.set_title(f"{column}, Spearman ρ = {rho:+.2f}", fontsize=10)
    ax.set_xlabel("ImageNet top-1 accuracy, %")
    for name in ["AlexNet", "ViT-H/14, SWAG"]:
        row = results[results["network"] == name]
        if len(row):
            x, y = row["ImageNet top-1"].iloc[0], row[column].iloc[0]
            ax.annotate(
                name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7
            )
axes[0].set_ylabel("explainable variance predicted")
axes[2].set_ylabel("τA")
axes[0].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()

for column in ["IT", "V4", "human IT, τA", "monkey IT, τA", "shape bias"]:
    rho, p = spearmanr(imagenet["ImageNet top-1"], imagenet[column])
    print(
        f"accuracy against {column}: ρ = {rho:+.2f}, p = {p:.3f}, {len(imagenet)} networks"
    )
```

<img class="tfs-output" src="/assets/posts/cog/04/output-15.png" alt="More accuracy on ImageNet brings no more likeness to the brain. Three plots with top-1 accuracy horizontally and, vertically, the explainable variance predicted in IT, in V4, and the τA with human IT. Spearman&#x27;s correlations are +0.27, −0.29 and −0.16. Green circles are convolutional networks, violet squares Transformers, diamonds ResNet-50 on another diet, and the dashed line the untrained network" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>accuracy against IT: ρ = +0.27, p = 0.305, 16 networks
accuracy against V4: ρ = -0.29, p = 0.284, 16 networks
accuracy against human IT, τA: ρ = -0.16, p = 0.542, 16 networks
accuracy against monkey IT, τA: ρ = -0.33, p = 0.208, 16 networks
accuracy against shape bias: ρ = +0.58, p = 0.019, 16 networks</code></pre>

This is the lesson's main result. From AlexNet at 56.5% top-1 to ViT-H/14 at 85.7%, the share of IT's explainable variance the networks predict stays between 0.53 and 0.59, and its rank correlation with accuracy across the sixteen ImageNet networks is +0.27, which for sixteen networks is no evidence of a relation at all (p = 0.31). Linsley and colleagues saw their 135 networks get worse at IT as they got more accurate. Ours don't: the line stays flat.

V4 drifts slightly the other way (ρ = −0.29), and so does the match to the arrangement of objects in human and monkey IT (ρ = −0.16 and −0.33).

No network reaches the lower bound of the human noise ceiling, 0.258; the best reach 0.24. Our sample starts about where Brain-Score's correlation ended: only AlexNet is far below 70%.

The paired comparisons say the same thing at a finer grain. The newer training recipe adds 4.7 points of accuracy to ResNet-50 and moves its IT score from 0.575 to 0.567.

Pretraining a vision transformer on 3.6 billion Instagram images makes it the most accurate network here and leaves it among the weaker models of IT, 0.542 for ViT-H/14 and 0.549 for ViT-L/16, below every convolutional network but AlexNet.

The three diets that change what ResNet-50 sees move its IT score by less than a point. Training of any kind matters a great deal, 0.33 for the untrained network against 0.53 to 0.59 for the trained ones; which training, how much and how accurate, hardly at all.

The last test is behaviour. If accuracy doesn't buy brain-likeness, does a human-like shape bias?

```python
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for kind, mark in marks.items():
    rows = results[results["kind"] == kind]
    axes[0].scatter(rows["ImageNet top-1"], rows["shape bias"], s=26, label=kind, **mark)
    axes[1].scatter(rows["shape bias"], rows["IT"], s=26, label=kind, **mark)
DIET_LABELS = {
    "ResNet-50, Stylized-ImageNet": "Stylized-ImageNet",
    "ResNet-50, Stylized + ImageNet": "Stylized + ImageNet",
    "ResNet-50, adversarial training": "adversarial",
}
for name, short in DIET_LABELS.items():
    row = results[results["network"] == name].iloc[0]
    for ax, (x, y) in zip(
        axes, [(row["ImageNet top-1"], row["shape bias"]), (row["shape bias"], row["IT"])]
    ):
        ax.annotate(short, (x, y), xytext=(5, -3), textcoords="offset points", fontsize=7)
axes[0].axhline(per_person.mean(), color=COLORS["dec"], lw=1.4, label="people")
axes[0].set_ylim(0, 1)
axes[0].set_xlabel("ImageNet top-1 accuracy, %")
axes[0].set_ylabel("shape bias")
axes[0].legend(fontsize=7, loc="center left")
axes[1].set_xlabel("shape bias")
axes[1].set_ylabel("IT, explainable variance predicted")
trained_only = results[results["kind"] != "untrained"]
rho = spearmanr(trained_only["shape bias"], trained_only["IT"])[0]
axes[1].set_title(f"Shape bias against IT, ρ = {rho:+.2f}", fontsize=10)
axes[0].set_title("Shape bias of networks and people", fontsize=10)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/04/output-16.png" alt="The shape bias of networks and people. Left, against top-1 accuracy on ImageNet: the line of people is almost at the top, convolutional networks stay under 0.4, Transformers reach 0.6 and the ResNet-50 trained on Stylized-ImageNet 0.8. Right, the explainable variance predicted in IT against the shape bias, with ρ = −0.14 and no clear trend" loading="lazy">

Accuracy does buy shape bias, ρ = +0.58 (p = 0.019), mostly through the transformers, which reach 0.38 to 0.61, while the convolutional networks stay between 0.08 and 0.39.

Diets buy more: Stylized-ImageNet lifts ResNet-50 to 0.81, Geirhos's own number, and adversarial training to 0.65. None comes near people's 0.96. And shape bias doesn't make a better model of IT.

Across the trained networks its correlation with the IT score is −0.14, and the ResNet-50 that learned to see shape predicts IT as well as the one that reads textures, 0.570 against 0.575. Behaviour and neurons measure different things, and a network can move one without the other.

Linsley and colleagues found a way to move both: training networks to rely on the parts of images that people rely on made them better models of IT, though even then they explained *"only 50-60% of the variance in neuronal activity"*<sup class="cite">[<a href="#ref-5" id="cite-39" data-ref="5" aria-label="Reference 5: Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., &amp; Serre, T. (2023). Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex. Advances in Neural Information Processing Systems, 36, 28873–28891.">5</a>]</sup>.

## What this lesson adds to the map of the mind

The claim under test: the ventral stream is a deep network trained to recognise objects, and a network trained for
the same job becomes a model of it<sup class="cite">[<a href="#ref-36" id="cite-40" data-ref="36" aria-label="Reference 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>.

The evidence for it is broad. A network trained only to name photographs grows the parts of the ventral stream on its own: units tuned to orientation, with a learned preference for horizontal and vertical; a hierarchy in which a middle stage predicts V4 and a later one IT, at 57.5% of IT's explainable variance; category-selective units whose loss costs their own category and spares the rest.

Training lifts the IT score from 0.33 to 0.57, and models like these are good enough to steer real neurons: Pouya Bashivan, Kohitij Kar and DiCarlo synthesised images with one that drove 68% of the V4 sites they tested beyond their natural maximum<sup class="cite">[<a href="#ref-37" id="cite-41" data-ref="37" aria-label="Reference 37: Bashivan, P., Kar, K., &amp; DiCarlo, J. J. (2019). Neural population control via deep image synthesis. Science, 364(6439), eaav9436.">37</a>]</sup>.

The evidence against is just as clear. Past AlexNet, better recognition stopped buying a better model: nineteen trained networks spanning 29 points of ImageNet accuracy, two architectures, Instagram-scale pretraining and three diets land within six points of each other on IT, and none arranges objects the way human IT does as well as a model that knows only what's alive.

The network sees faces and can barely tell them apart. People decide by shape and networks by texture, and fixing the behaviour leaves the fit to neurons where it was.

About four tenths of IT's explainable variance stays unexplained by every network here, and some of it may need what feedforward networks lack: for the images that networks find hard, IT's answer arrives about 30 ms later, the mark of recurrent processing<sup class="cite">[<a href="#ref-38" id="cite-42" data-ref="38" aria-label="Reference 38: Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., &amp; DiCarlo, J. J. (2019). Evidence that recurrent circuits are critical to the ventral stream&#x27;s execution of core object recognition behavior. Nature Neuroscience, 22(6), 974–983.">38</a>]</sup>.

For today's AI the status is *in part*. Vision models are the best models of the ventral stream anyone has, and the progress that made them better at ImageNet stopped making them better models of it.

Whatever closes the remaining gap will come from somewhere other than accuracy: other data, other objectives, recurrence, or constraints taken from the brain itself.

Jean-Rémi King's group, testing self-supervised DINOv3 models against human fMRI and MEG, found that size, amount of training and the kind of images all matter, and the largest models trained on the most *"human-centric"* images came closest to the brain<sup class="cite">[<a href="#ref-39" id="cite-43" data-ref="39" aria-label="Reference 39: Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., &amp; King, J.-R. (2025). Disentangling the factors of convergence between brains and computer vision models. arXiv.">39</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">For philosophers</p>

A network whose features nobody designed predicts more of IT than any model built by hand, and nobody can
say in words what the 2,048 features of its last stage stand for. If a model predicts the neurons and is as opaque
as they are, what has it explained? Yamins and DiCarlo's answer moves the explanation up a level, to the goal, the
architecture and the learning rule that produced the features<sup class="cite">[<a href="#ref-36" id="cite-44" data-ref="36" aria-label="Reference 36: Yamins, D. L. K., &amp; DiCarlo, J. J. (2016). Using goal-driven deep learning models to understand sensory cortex. Nature Neuroscience, 19(3), 356–365.">36</a>]</sup>. This lesson puts pressure on that answer: nineteen networks with different goals, architectures and diets gave nearly the same fit, so the fit alone can't tell us which of them the brain uses.
</div>

The next lesson moves from recognising one object to looking at many: attention, working memory and the binding
problem, in people and in vision language models.

## References

1. {:#ref-1} Hubel, D. H. (1981). [Evolution of ideas on the primary visual cortex, 1955–1978: a biased historical account](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf). Nobel Lecture, 8 December 1981. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Fukushima, K. (1980). [Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position](https://doi.org/10.1007/BF00344251). *Biological Cybernetics*, 36(4), 193–202. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Yamins, D. L. K., Hong, H., Cadieu, C. F., Solomon, E. A., Seibert, D., & DiCarlo, J. J. (2014). [Performance-optimized hierarchical models predict neural responses in higher visual cortex](https://doi.org/10.1073/pnas.1403112111). *PNAS*, 111(23), 8619–8624. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Schrimpf, M., Kubilius, J., Hong, H., et al. (2018). [Brain-Score: which artificial neural network for object recognition is most brain-like?](https://doi.org/10.1101/407007) *bioRxiv*, 407007. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Linsley, D., Rodriguez Rodriguez, I. F., Fel, T., Arcaro, M., Sharma, S., Livingstone, M., & Serre, T. (2023). [Performance-optimized deep neural networks are evolving into worse models of inferotemporal visual cortex](https://arxiv.org/abs/2306.03779). *Advances in Neural Information Processing Systems*, 36, 28873–28891. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). *ICLR 2019*. Data: [rgeirhos/texture-vs-shape](https://github.com/rgeirhos/texture-vs-shape), CC BY 4.0; [bethgelab/model-vs-human](https://github.com/bethgelab/model-vs-human). <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Ungerleider, L. G., & Mishkin, M. (1982). Two cortical visual systems. In D. J. Ingle, M. A. Goodale, & R. J. W. Mansfield (Eds.), *Analysis of Visual Behavior* (pp. 549–586). MIT Press. Summary: [NIH Intramural Research Program](https://irp.nih.gov/accomplishments/anatomy-of-perception-identifying-two-visual-streams-in-the-brain). <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Freeman, J., Ziemba, C. M., Heeger, D. J., Simoncelli, E. P., & Movshon, J. A. (2013). [A functional and perceptual signature of the second visual area in primates](https://doi.org/10.1038/nn.3402). *Nature Neuroscience*, 16(7), 974–981. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Pasupathy, A., & Connor, C. E. (2001). [Shape representation in area V4: position-specific tuning for boundary conformation](https://doi.org/10.1152/jn.2001.86.5.2505). *Journal of Neurophysiology*, 86(5), 2505–2519. <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Gross, C. G., Rocha-Miranda, C. E., & Bender, D. B. (1972). [Visual properties of neurons in inferotemporal cortex of the Macaque](https://doi.org/10.1152/jn.1972.35.1.96). *Journal of Neurophysiology*, 35(1), 96–111. <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Desimone, R., Albright, T. D., Gross, C. G., & Bruce, C. (1984). [Stimulus-selective properties of inferior temporal neurons in the macaque](https://doi.org/10.1523/JNEUROSCI.04-08-02051.1984). *Journal of Neuroscience*, 4(8), 2051–2062. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Tsao, D. Y., Freiwald, W. A., Tootell, R. B. H., & Livingstone, M. S. (2006). [A cortical region consisting entirely of face-selective cells](https://doi.org/10.1126/science.1119983). *Science*, 311(5761), 670–674. <a class="ref-back" href="#cite-12" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Kanwisher, N., McDermott, J., & Chun, M. M. (1997). [The fusiform face area: a module in human extrastriate cortex specialized for face perception](https://doi.org/10.1523/JNEUROSCI.17-11-04302.1997). *Journal of Neuroscience*, 17(11), 4302–4311. <a class="ref-back" href="#cite-13" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Thorpe, S., Fize, D., & Marlot, C. (1996). [Speed of processing in the human visual system](https://doi.org/10.1038/381520a0). *Nature*, 381, 520–522. <a class="ref-back" href="#cite-14" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} DiCarlo, J. J., Zoccolan, D., & Rust, N. C. (2012). [How does the brain solve visual object recognition?](https://doi.org/10.1016/j.neuron.2012.01.010) *Neuron*, 73(3), 415–434. <a class="ref-back" href="#cite-15" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). *Advances in Neural Information Processing Systems*, 25. <a class="ref-back" href="#cite-16" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Ringach, D. L., Shapley, R. M., & Hawken, M. J. (2002). [Orientation selectivity in macaque V1: diversity and laminar dependence](https://doi.org/10.1523/JNEUROSCI.22-13-05639.2002). *Journal of Neuroscience*, 22(13), 5639–5651. <a class="ref-back" href="#cite-17" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Appelle, S. (1972). [Perception and discrimination as a function of stimulus orientation: the "oblique effect" in man and animals](https://doi.org/10.1037/h0033117). *Psychological Bulletin*, 78(4), 266–278. <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Henderson, M., & Serences, J. T. (2021). [Biased orientation representations can be explained by experience with nonuniform training set statistics](https://doi.org/10.1167/jov.21.8.10). *Journal of Vision*, 21(8), 10. <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} Majaj, N. J., Hong, H., Solomon, E. A., & DiCarlo, J. J. (2015). [Simple learned weighted sums of inferior temporal neuronal firing rates accurately predict human core object recognition performance](https://doi.org/10.1523/JNEUROSCI.5181-14.2015). *Journal of Neuroscience*, 35(39), 13402–13418. Data: the public half, through [Brain-Score](https://github.com/brain-score/vision). <a class="ref-back" href="#cite-21" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} Hong, H., Yamins, D. L. K., Majaj, N. J., & DiCarlo, J. J. (2016). [Explicit information for category-orthogonal object properties increases along the ventral stream](https://doi.org/10.1038/nn.4247). *Nature Neuroscience*, 19(4), 613–622. <a class="ref-back" href="#cite-22" aria-label="Back to the text">&#8617;</a>
22. {:#ref-22} Conwell, C., Prince, J. S., Kay, K. N., Alvarez, G. A., & Konkle, T. (2024). [A large-scale examination of inductive biases shaping high-level visual representation in brains and machines](https://doi.org/10.1038/s41467-024-53147-y). *Nature Communications*, 15, 9383. <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
23. {:#ref-23} Moscovitch, M., Winocur, G., & Behrmann, M. (1997). [What is special about face recognition? Nineteen experiments on a person with visual object agnosia and dyslexia but normal face recognition](https://doi.org/10.1162/jocn.1997.9.5.555). *Journal of Cognitive Neuroscience*, 9(5), 555–604. <a class="ref-back" href="#cite-24" aria-label="Back to the text">&#8617;</a>
24. {:#ref-24} Dobs, K., Martinez, J., Kell, A. J. E., & Kanwisher, N. (2022). [Brain-like functional specialization emerges spontaneously in deep neural networks](https://doi.org/10.1126/sciadv.abl8913). *Science Advances*, 8(11), eabl8913. <a class="ref-back" href="#cite-25" aria-label="Back to the text">&#8617;</a>
25. {:#ref-25} Baek, S., Song, M., Jang, J., Kim, G., & Paik, S.-B. (2021). [Face detection in untrained deep neural networks](https://doi.org/10.1038/s41467-021-27606-9). *Nature Communications*, 12, 7328. <a class="ref-back" href="#cite-26" aria-label="Back to the text">&#8617;</a>
26. {:#ref-26} Vinken, K., Prince, J. S., Konkle, T., & Livingstone, M. S. (2023). [The neural code for "face cells" is not face-specific](https://doi.org/10.1126/sciadv.adg1736). *Science Advances*, 9(35), eadg1736. <a class="ref-back" href="#cite-27" aria-label="Back to the text">&#8617;</a>
27. {:#ref-27} Kriegeskorte, N., Mur, M., Ruff, D. A., Kiani, R., Bodurka, J., Esteky, H., Tanaka, K., & Bandettini, P. A. (2008). [Matching categorical object representations in inferior temporal cortex of man and monkey](https://doi.org/10.1016/j.neuron.2008.10.043). *Neuron*, 60(6), 1126–1141. Data: [rsagroup/rsatoolbox](https://github.com/rsagroup/rsatoolbox), MIT. <a class="ref-back" href="#cite-28" aria-label="Back to the text">&#8617;</a>
28. {:#ref-28} Kiani, R., Esteky, H., Mirpour, K., & Tanaka, K. (2007). [Object category structure in response patterns of neuronal population in monkey inferior temporal cortex](https://doi.org/10.1152/jn.00024.2007). *Journal of Neurophysiology*, 97(6), 4296–4309. <a class="ref-back" href="#cite-29" aria-label="Back to the text">&#8617;</a>
29. {:#ref-29} Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., & Kriegeskorte, N. (2014). [A toolbox for representational similarity analysis](https://doi.org/10.1371/journal.pcbi.1003553). *PLoS Computational Biology*, 10(4), e1003553. <a class="ref-back" href="#cite-30" aria-label="Back to the text">&#8617;</a>
30. {:#ref-30} Riesenhuber, M., & Poggio, T. (1999). [Hierarchical models of object recognition in cortex](https://doi.org/10.1038/14819). *Nature Neuroscience*, 2(11), 1019–1025. <a class="ref-back" href="#cite-31" aria-label="Back to the text">&#8617;</a>
31. {:#ref-31} Khaligh-Razavi, S.-M., & Kriegeskorte, N. (2014). [Deep supervised, but not unsupervised, models may explain IT cortical representation](https://doi.org/10.1371/journal.pcbi.1003915). *PLoS Computational Biology*, 10(11), e1003915. <a class="ref-back" href="#cite-32" aria-label="Back to the text">&#8617;</a>
32. {:#ref-32} Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://proceedings.mlr.press/v202/dehghani23a.html). *Proceedings of the 40th International Conference on Machine Learning*, PMLR 202, 7480–7512. <a class="ref-back" href="#cite-34" aria-label="Back to the text">&#8617;</a>
33. {:#ref-33} Geirhos, R., Narayanappa, K., Mitzkus, B., Thieringer, T., Bethge, M., Wichmann, F. A., & Brendel, W. (2021). [Partial success in closing the gap between human and machine vision](https://arxiv.org/abs/2106.07411). *Advances in Neural Information Processing Systems*, 34, 23885–23899. <a class="ref-back" href="#cite-35" aria-label="Back to the text">&#8617;</a>
34. {:#ref-34} Singh, M., Gustafson, L., Adcock, A., et al. (2022). [Revisiting weakly supervised pre-training of visual perception models](https://arxiv.org/abs/2201.08371). *CVPR 2022*. (The SWAG weights.) <a class="ref-back" href="#cite-36" aria-label="Back to the text">&#8617;</a>
35. {:#ref-35} Salman, H., Ilyas, A., Engstrom, L., Kapoor, A., & Madry, A. (2020). [Do adversarially robust ImageNet models transfer better?](https://arxiv.org/abs/2007.08489) *Advances in Neural Information Processing Systems*, 33, 3533–3545. Weights: [madrylab/robust-imagenet-models](https://huggingface.co/madrylab/robust-imagenet-models), MIT. <a class="ref-back" href="#cite-38" aria-label="Back to the text">&#8617;</a>
36. {:#ref-36} Yamins, D. L. K., & DiCarlo, J. J. (2016). [Using goal-driven deep learning models to understand sensory cortex](https://doi.org/10.1038/nn.4244). *Nature Neuroscience*, 19(3), 356–365. <a class="ref-back" href="#cite-40" aria-label="Back to the text">&#8617;</a>
37. {:#ref-37} Bashivan, P., Kar, K., & DiCarlo, J. J. (2019). [Neural population control via deep image synthesis](https://doi.org/10.1126/science.aav9436). *Science*, 364(6439), eaav9436. <a class="ref-back" href="#cite-41" aria-label="Back to the text">&#8617;</a>
38. {:#ref-38} Kar, K., Kubilius, J., Schmidt, K., Issa, E. B., & DiCarlo, J. J. (2019). [Evidence that recurrent circuits are critical to the ventral stream's execution of core object recognition behavior](https://doi.org/10.1038/s41593-019-0392-5). *Nature Neuroscience*, 22(6), 974–983. <a class="ref-back" href="#cite-42" aria-label="Back to the text">&#8617;</a>
39. {:#ref-39} Raugel, J., Szafraniec, M., Vo, H. V., Couprie, C., Labatut, P., Bojanowski, P., Wyart, V., & King, J.-R. (2025). [Disentangling the factors of convergence between brains and computer vision models](https://arxiv.org/abs/2508.18226). *arXiv*. <a class="ref-back" href="#cite-43" aria-label="Back to the text">&#8617;</a>
40. {:#ref-40} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148(3), 574–591.
41. {:#ref-41} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160(1), 106–154.
42. {:#ref-42} Goodale, M. A., & Milner, A. D. (1992). [Separate visual pathways for perception and action](https://doi.org/10.1016/0166-2236(92)90344-8). *Trends in Neurosciences*, 15(1), 20–25.
43. {:#ref-43} Landau, B., Smith, L. B., & Jones, S. S. (1988). [The importance of shape in early lexical learning](https://doi.org/10.1016/0885-2014(88)90014-7). *Cognitive Development*, 3(3), 299–321.
44. {:#ref-44} De Valois, R. L., Yund, E. W., & Hepler, N. (1982). [The orientation and direction selectivity of cells in macaque visual cortex](https://doi.org/10.1016/0042-6989(82)90112-2). *Vision Research*, 22(5), 531–544.
{: .tfs-refs}





{% endraw %}
