---
layout: post
title: "A single biological neuron computes like a deep neural network"
date: 2026-12-23 09:02:00
description: "Biological neuron vs artificial neuron in Python: fit a human cell, copy a cortical neuron with a seven-layer network, learn with random feedback and Hebb."
tags: [cognitive-science, neuroscience, neurons, dendrites, nmda, integrate-and-fire, temporal-convolutional-network, backpropagation, feedback-alignment, hebbian-learning, sparse-coding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/02/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/02/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Computational Cognitive Science</strong> · lesson 2 of 21 · <a href="/teaching/computational-cognitive-science/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-02-a-neuron-as-a-deep-network">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c02_biological_neuron.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">code on GitHub</a></p>

In 2021 three neuroscientists in Jerusalem, David Beniaguev, Idan Segev and Michael London, tried to replace one brain cell with an artificial neural network. The cell was a detailed computer model of a pyramidal neuron from the cortex of a rat, built from a large body of recordings of real cells.

It took spikes from 1,278 synapses and answered with spikes of its own. The question was how large a network has to be to give the same answer, millisecond by millisecond.

It took seven layers. A temporal convolutional network with 128 channels in each layer reproduced the cell's spikes
and voltage to the millisecond. Then the authors switched off one kind of receptor in the model's dendrites, the NMDA
receptor, and a network with a single hidden layer was enough<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

Every artificial network you have used, from the perceptron to GPT, is built mostly from one unit: inputs multiplied by weights, summed in one place, passed through a threshold.

McCulloch and Pitts proposed it as a model of a nerve cell in 1943. The Jerusalem result says the real cell does the work of a whole stack of those units, and it names the part of the cell responsible.

This lesson takes both neurons apart. You'll fit the textbook model of a neuron to a real human cell and see the specific way it fails.

You'll open the simulated cell, watch NMDA spikes run along its branches, load the Jerusalem network into PyTorch and measure what its depth buys. Then the other half of the analogy, learning.

Backpropagation hands every synapse its exact share of the error, and no wiring known in the brain could deliver it. Two cheaper rules, random feedback and Hebb's, still learn, and you'll see how far each one gets.

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

An artificial neuron sums its inputs at one point; a cortical neuron computes in its dendrites. The textbook integrate-and-fire model fires 7 to 15 times too often for a real human neuron until it gets an adaptation current.

A simulated cortical pyramidal cell takes a seven-layer temporal convolutional network to copy millisecond by millisecond, because NMDA receptors make its branches nonlinear; without them one hidden layer does nearly as well.

The brain can't run backpropagation as written, yet random feedback trains a network almost as well, and Hebbian rules find the structure of photographs.

<div class="stats">
<div class="stat"><span class="stat-value">0.9917</span><span class="stat-label">AUC of the seven-layer network that stands in for one cortical neuron, millisecond by millisecond</span></div>
<div class="stat"><span class="stat-value">5 layers</span><span class="stat-label">bring the cell with NMDA receptors to the error one layer reaches without them</span></div>
<div class="stat"><span class="stat-value">85.7%</span><span class="stat-label">on Fashion-MNIST with random feedback in place of backprop, which gets 86.6%</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/hero-light.png" width="760" alt="One neuron, one deep network. On the left, the layer 5 pyramidal cell of the simulation, with a dot for every third of its 639 dendritic segments, each segment receiving one excitatory and one inhibitory synapse: 1,278 inputs. On the right, the temporal convolutional network that Beniaguev, Segev and London trained to reproduce what this cell does, seven layers of 128 channels that look 153 milliseconds back and predict the cell&#x27;s somatic voltage and spikes millisecond by millisecond" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/hero-dark.png" width="760" alt="One neuron, one deep network. On the left, the layer 5 pyramidal cell of the simulation, with a dot for every third of its 639 dendritic segments, each segment receiving one excitatory and one inhibitory synapse: 1,278 inputs. On the right, the temporal convolutional network that Beniaguev, Segev and London trained to reproduce what this cell does, seven layers of 128 channels that look 153 milliseconds back and predict the cell&#x27;s somatic voltage and spikes millisecond by millisecond" loading="lazy">

**What you'll do**

1. Download a human neuron from the Allen Cell Types Database, its shape and its spikes, and fit a leaky
   integrate-and-fire model to it from scratch.
2. Open a detailed simulation of a cortical pyramidal cell and watch NMDA spikes light up its dendrites.
3. Fit a linear model of the dendritic tree and see how far a weighted sum of inputs gets.
4. Write the temporal convolutional network of Beniaguev, Segev and London in PyTorch, load their trained weights
   into it and match their published accuracy.
5. Compare 174 networks the authors trained on cells with and without NMDA receptors, and train two of your own.
6. Train one network with backpropagation, feedback alignment and direct feedback alignment, and watch its forward
   weights turn towards random feedback.
7. Let Hebbian rules find the principal components of photographs, and sparse coding find receptive fields like
   those of the visual cortex.

**What you need**: a GPU. On Kaggle, *Settings → Accelerator → GPU*; the simulation data is attached to the Kaggle notebook.

On Colab, *Runtime → Change runtime type → T4 GPU*, and add your Kaggle API token as the secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`: the notebook downloads the files it needs, about 2.5 GB compressed and 6 GB on disk. The run takes about 15 minutes on a T4.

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
import gzip
import json
import os
import pickle
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import h5py
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score, roc_curve

SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c02"
DATA.mkdir(parents=True, exist_ok=True)
for name in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:  # Colab and laptops: kagglehub reads these
    if env.secret(name):
        os.environ[name] = env.secret(name)
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. A biological neuron and an artificial neuron

The artificial neuron is a weighted sum and a threshold. McCulloch and Pitts wrote it down in 1943 as a logical model of a nerve cell, on the grounds that *"because of the 'all-or-none' character of nervous activity, neural events and the relations among them can be treated by means of propositional logic"*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5(4), 115–133.">2</a>]</sup>.

Their units couldn't learn: one of their five assumptions was that *"the structure of the net does not change with time."* Rosenblatt made the weights trainable in 1958, and with a smooth function in place of the hard threshold the same unit fills every layer of a modern network.

The biological neuron is a cell, and a strange one. For the engineers, here is the minimum of anatomy the lesson needs. A neuron receives its inputs at **synapses**, contact points where another cell's axon releases a chemical transmitter.

Most synapses sit on the **dendrites**, a branching tree that grows out of the cell body, the **soma**. Each input nudges the voltage across the cell's membrane, up for an excitatory synapse and down for an inhibitory one.

When the voltage near the soma crosses a threshold, the cell fires an **action potential**, a spike: a pulse of about a hundred millivolts and a millisecond that runs down the **axon** to the next cells. Spikes are all or none, so the information is in when they happen and how often.

The point neuron of machine learning treats the dendrites as passive wires that bring every input to one summing point. They are far busier than that. Excitatory synapses in the cortex release glutamate, which opens two kinds of receptor.

**AMPA** receptors let current in right away, at any voltage. **NMDA** receptors have a magnesium ion sitting in their pore, and it only leaves when the membrane around it is already depolarised<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Jahr, C. E., &amp; Stevens, C. F. (1990). Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics. Journal of Neuroscience, 10(9), 3178–3182.">3</a>]</sup>.

An NMDA receptor passes current when its own glutamate arrives *and* its neighbourhood is already excited, which is a multiplication of two signals at one spot of the membrane.

Enough active synapses close together on a thin branch ignite a local **NMDA spike**, a plateau of tens of milliseconds, whether or not the soma fires<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Schiller, J., Major, G., Koester, H. J., &amp; Schiller, Y. (2000). NMDA spikes in basal dendrites of cortical pyramidal neurons. Nature, 404, 285–289.">4</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/point-vs-cell-light.png" width="760" alt="Two models of a neuron. On the left, the unit of artificial networks since McCulloch and Pitts: inputs are weighted, summed in one place and passed through a threshold. On the right, a layer 5 pyramidal cell from a cortex simulation, with its basal dendrites near the cell body and a long apical dendrite reaching up. Its 639 dendritic segments each receive excitatory and inhibitory synapses, and NMDA receptors make the dendrites themselves nonlinear: as the membrane depolarises, magnesium leaves the receptor&#x27;s pore and the current grows, so a branch can fire a local spike of its own" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/point-vs-cell-dark.png" width="760" alt="Two models of a neuron. On the left, the unit of artificial networks since McCulloch and Pitts: inputs are weighted, summed in one place and passed through a threshold. On the right, a layer 5 pyramidal cell from a cortex simulation, with its basal dendrites near the cell body and a long apical dendrite reaching up. Its 639 dendritic segments each receive excitatory and inhibitory synapses, and NMDA receptors make the dendrites themselves nonlinear: as the membrane depolarises, magnesium leaves the receptor&#x27;s pore and the current grows, so a branch can fire a local spike of its own" loading="lazy">

<div class="callout" markdown="1">
<p class="callout-label">For neuroscientists</p>

Nothing in this section will surprise you. What the lesson adds is a measurement of
the gap in units an engineer accepts: how many layers of artificial neurons one cell is worth.
</div>

## 2. A human neuron, recorded

Human neurons for research come from surgery. When neurosurgeons operate on epilepsy or a tumour, they sometimes have to remove healthy cortex that lies on the way, and some patients donate it. The Allen Institute for Brain Science keeps such tissue alive in thin slices for hours.

A glass pipette is sealed onto the membrane of one neuron, steps of current are injected through it, and the voltage is recorded 50,000 times a second. Afterwards the cell is filled with a dye, imaged and traced in three dimensions. Everything goes into the public [Allen Cell Types Database](https://celltypes.brain-map.org).

We take one cell, [specimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210): a
pyramidal neuron from layer 5 of the middle temporal gyrus of a 34-year-old patient. The recordings and the shape
take 13 MB together, and the database's API hands both out by file id.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # servers drop a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                part.write_bytes(response.read())
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


ALLEN = "https://api.brain-map.org/api/v2"
CELL = 562381210
query = (
    f"{ALLEN}/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,"
    f"rma::criteria,%5Bspecimen__id$eq{CELL}%5D"
)
info = json.loads(urllib.request.urlopen(query, timeout=60).read())["msg"][0]
for key in [
    "donor__species",
    "donor__age",
    "structure__name",
    "structure__layer",
    "tag__dendrite_type",
    "tag__apical",
    "nr__reconstruction_type",
]:
    print(f"{key:24} {info[key]}")
nwb = fetch(f"{ALLEN}/well_known_file_download/{info['erwkf__id']}", DATA / "cell.nwb")
swc = fetch(f"{ALLEN}/well_known_file_download/{info['nrwkf__id']}", DATA / "cell.swc")
print(
    f"recordings {nwb.stat().st_size / 1e6:.1f} MB, shape {swc.stat().st_size / 1e6:.2f} MB"
)
```

<pre class="tfs-printed" markdown="0"><code>donor__species           Homo Sapiens
donor__age               34 yrs
structure__name          &quot;middle temporal gyrus&quot;
structure__layer         5
tag__dendrite_type       spiny
tag__apical              intact
nr__reconstruction_type  full
recordings 12.8 MB, shape 0.56 MB</code></pre>

The shape comes as an SWC file, the plain format neuroanatomists use for traced cells. Each row is one point of the tracing: its type (soma, axon, basal dendrite, apical dendrite), its x, y and z in micrometres, its radius, and the row of its parent point, so the rows link into a tree.

Slicing cuts every neuron somewhere, and the axon, which travels far, suffers most; this cell's dendrites are traced in full and its apical dendrite is intact.

```python
shape = pd.read_csv(
    swc,
    sep=r"\s+",
    comment="#",
    header=None,
    names=["id", "kind", "x", "y", "z", "radius", "parent"],
)
KINDS = {1: "soma", 2: "axon", 3: "basal dendrite", 4: "apical dendrite"}
print(shape["kind"].map(KINDS).value_counts().to_dict())
xy = shape.set_index("id")[["x", "y"]]
links = shape[shape["parent"].isin(xy.index)]
segments = np.stack(
    [xy.loc[links["parent"]].to_numpy(), links[["x", "y"]].to_numpy()], axis=1
)
role = {2: COLORS["line"], 3: COLORS["att"], 4: COLORS["dec"]}
colours = [role.get(kind, COLORS["ink"]) for kind in links["kind"]]
widths = [0.5 if kind == 2 else 1.1 for kind in links["kind"]]
length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
for kind in [3, 4]:
    print(
        f"{KINDS[kind]:16} "
        f"{length[links['kind'].to_numpy() == kind].sum() / 1000:.1f} mm of cable"
    )

fig, ax = plt.subplots(figsize=(6, 7.2))
ax.add_collection(LineCollection(segments, colors=colours, linewidths=widths))
ax.autoscale()
# the tracing's y grows away from the brain's surface: flip it, apical dendrite up
ax.invert_yaxis()
ax.set_aspect("equal")
ax.set_axis_off()
for k, (label, colour) in enumerate(
    [
        ("apical dendrite", COLORS["dec"]),
        ("basal dendrites", COLORS["att"]),
        ("axon, as far as the slice kept it", COLORS["muted"]),
    ]
):
    ax.text(1.0, 0.12 - 0.045 * k, label, color=colour, transform=ax.transAxes, ha="right")
ax.set_title("A pyramidal neuron from a human temporal lobe")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;axon&#x27;: 6771, &#x27;apical dendrite&#x27;: 3514, &#x27;basal dendrite&#x27;: 1994, &#x27;soma&#x27;: 1}
basal dendrite   2.2 mm of cable
apical dendrite  3.9 mm of cable</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/output-01.png" alt="A pyramidal neuron from a human temporal lobe" loading="lazy">

Six millimetres of dendrite, 2.2 of them basal and 3.9 apical, fit into this one cell. The apical dendrite climbs
towards the surface of the cortex, and the basal dendrites spread around the soma. The cell's thousands of
synapses are scattered over all of it.

The recordings are an NWB file, an HDF5 container for neurophysiology. Each **sweep** is one trial: a stimulus current and the voltage it produced.

The protocols have names. *Long Square* is a one-second step of constant current, *Short Square* a 3 ms pulse, *Ramp* a slowly rising current, *Noise* a fluctuating one.

```python
recording = h5py.File(nwb, "r")
stimuli = recording["stimulus/presentation"]


def text(value):
    value = value[()]
    return value.decode() if isinstance(value, bytes) else str(value)


sweeps = pd.DataFrame(
    [
        {
            "sweep": name,
            "stimulus": text(stimuli[name]["aibs_stimulus_name"]),
            "pA": round(float(stimuli[name]["aibs_stimulus_amplitude_pa"][()])),
        }
        for name in stimuli
    ]
)
print(sweeps["stimulus"].value_counts().to_dict())
RATE = float(
    recording["acquisition/timeseries"][sweeps["sweep"][0]]["starting_time"].attrs["rate"]
)
print(f"{RATE:,.0f} samples per second")


def sweep(name):
    """Voltage in mV and current in pA of one sweep: the step and the 200 ms before it."""
    voltage = (
        recording["acquisition/timeseries"][name]["data"][:] * 1000
    )  # volts to millivolts
    current = (
        recording["stimulus/presentation"][name]["data"][:] * 1e12
    )  # amperes to picoamperes
    t = np.arange(len(voltage)) / RATE
    on = np.nonzero((np.abs(current) > 1) & (t > 0.5))[
        0
    ]  # the test pulse at the start is skipped
    start, stop = on[0], on[-1] + 1
    return (
        voltage[start - int(0.2 * RATE) : stop],
        current[start - int(0.2 * RATE) : stop],
        int(0.2 * RATE),
    )


def spike_times(voltage, onset):
    """Times of upward crossings of 0 mV, in seconds from the start of the step."""
    above = voltage > 0
    return (np.nonzero(above[1:] & ~above[:-1])[0] - onset) / RATE


steps = []
for row in sweeps[sweeps["stimulus"] == "Long Square"].sort_values("pA").itertuples():
    v, i, onset = sweep(row.sweep)
    steps.append(
        {
            "sweep": row.sweep,
            "pA": row.pA,
            "v": v,
            "onset": onset,
            "spikes": spike_times(v, onset),
            "rest": np.median(v[:onset]),
        }
    )
table(
    pd.DataFrame(
        [
            {
                "sweep": s["sweep"],
                "current, pA": s["pA"],
                "spikes in 1 s": len(s["spikes"]),
                "rest, mV": round(s["rest"], 1),
            }
            for s in steps
        ]
    )
)
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;Short Square&#x27;: 25, &#x27;Long Square&#x27;: 17, &#x27;Ramp&#x27;: 3, &#x27;Noise 1&#x27;: 2, &#x27;Square - 0.5ms Subthreshold&#x27;: 2, &#x27;Noise 2&#x27;: 1, &#x27;Test&#x27;: 1}
50,000 samples per second</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">sweep</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes in 1 s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">rest, mV</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-59.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-61.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sweep_57</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-60.20</td></tr></tbody></table></div>

```python
shown = [s for s in steps if s["pA"] in (50, 110, 210)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, s, colour in zip(axes, shown, [COLORS["att"], COLORS["dec"], COLORS["data"]]):
    t = (np.arange(len(s["v"])) - s["onset"]) / RATE * 1000
    ax.plot(t, s["v"], color=colour, lw=0.7)
    ax.set_title(f"{s['pA']} pA, {len(s['spikes'])} spikes")
    ax.set_xlabel("ms from the start of the step")
axes[0].set_ylabel("mV")
fig.suptitle("The same cell under three steps of current", y=1.02)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-02.png" alt="The same cell at three steps of current. At 50 pA the voltage rises and stays up without a single spike. At 110 pA there are 11 spikes in a second, further and further apart. At 210 pA there are 24, crowded at first and more spread out later" loading="lazy">

Below 60 pA the cell only charges up and holds. At 110 pA it fires, and the gaps between its spikes grow as the second goes on.

At 210 pA the first two spikes come 12 ms apart and the last ones about 50 ms apart. The cell slows itself down. Neurophysiologists call it **spike-frequency adaptation**, and it is the first thing the textbook model will get wrong.

```python
spike = [s for s in steps if s["pA"] == 110][0]
dvdt = np.gradient(spike["v"], 1000 / RATE)  # mV per ms
before, after = int(0.003 * RATE), int(0.02 * RATE)
thresholds, troughs, peaks, widths = [], [], [], []
for t_spike in spike["spikes"]:
    j = int(t_spike * RATE) + spike["onset"]  # where the voltage crosses 0 mV on the way up
    rising = np.nonzero(dvdt[j - before : j] > 20)[0]
    thresholds.append(spike["v"][j - before + rising[0]])
    troughs.append(spike["v"][j : j + after].min())
    shape_of = spike["v"][j - before : j + before]
    half = thresholds[-1] + (shape_of.max() - thresholds[-1]) / 2
    peaks.append(shape_of.max())
    widths.append((shape_of > half).sum() / RATE * 1000)
print(f"peak {np.mean(peaks):+.0f} mV, width at half height {np.mean(widths):.1f} ms")
print(
    "threshold, where the voltage starts rising faster than 20 mV/ms: "
    f"{np.mean(thresholds):.1f} mV"
)
print(f"after each spike the voltage falls to {np.mean(troughs):.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code>peak +38 mV, width at half height 0.8 ms
threshold, where the voltage starts rising faster than 20 mV/ms: -34.7 mV
after each spike the voltage falls to -52.3 mV</code></pre>

## 3. The leaky integrate-and-fire model

The simplest model that spikes treats the membrane as a capacitor with a leak. Injected current charges it. The leak pulls the voltage back towards rest with a time constant τ.

When the voltage reaches a threshold θ, the model records a spike and resets the voltage to $$u_\text{reset}$$:

$$\tau \frac{du}{dt} = -(u - u_\text{rest}) + R\,I(t), \qquad u \ge \theta \;\Rightarrow\; \text{spike},\; u \leftarrow u_\text{reset}.$$

$$R$$ is the membrane's resistance: a current $$I$$ held long enough moves the voltage by $$R I$$. The leaky capacitor is
Louis Lapicque's, from experiments on frog nerve in 1907. His paper has no spike and no reset; those were attached
to his name decades later, along with the name "integrate-and-fire"<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Brunel, N., &amp; van Rossum, M. C. W. (2007). Lapicque&#x27;s 1907 paper: from frogs to integrate-and-fire. Biological Cybernetics, 97, 337–339.">5</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/lif-light.png" width="760" alt="The leaky integrate-and-fire neuron. Under a step of current the voltage rises along a charging curve towards a threshold; at the threshold the model emits a spike and the voltage resets, and the charging starts again. Four spikes in 160 milliseconds" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/lif-dark.png" width="760" alt="The leaky integrate-and-fire neuron. Under a step of current the voltage rises along a charging curve towards a threshold; at the threshold the model emits a spike and the voltage resets, and the charging starts again. Four spikes in 160 milliseconds" loading="lazy">

Every parameter can be read off the recordings. The resistance comes from small steps that don't make the cell
fire, and τ from the shape of the voltage as it charges.

```python
quiet = [s for s in steps if len(s["spikes"]) == 0 and abs(s["pA"]) <= 50]
shift = [np.median(s["v"][-int(0.1 * RATE) :]) - s["rest"] for s in quiet]
R = np.polyfit([s["pA"] for s in quiet], shift, 1)[0]  # mV per pA, i.e. GΩ
small = [s for s in quiet if s["pA"] == -30][0]
t = np.arange(int(0.3 * RATE)) / RATE
charge = small["v"][small["onset"] : small["onset"] + len(t)] - small["rest"]
(amplitude, TAU), _ = curve_fit(
    lambda t, a, tau: a * (1 - np.exp(-t / tau)), t, charge, p0=[-5, 0.02]
)
REST = float(np.median([s["rest"] for s in steps]))
for s, d in zip(quiet, shift):
    print(f"{s['pA']:>4} pA moves the voltage by {d:+5.1f} mV")
print(f"R = {R * 1000:.0f} MΩ, τ = {TAU * 1000:.1f} ms, rest = {REST:.1f} mV")
```

<pre class="tfs-printed" markdown="0"><code> -50 pA moves the voltage by -10.1 mV
 -30 pA moves the voltage by  -6.3 mV
  10 pA moves the voltage by  +3.4 mV
  50 pA moves the voltage by +14.8 mV
R = 250 MΩ, τ = 24.1 ms, rest = -60.4 mV</code></pre>

The membrane isn't quite a resistor. Drawing 30 pA out of the cell moves its voltage by 6.3 mV, putting 50 pA in moves it by 14.8 mV, about 40% more per picoampere, because the membrane's ion channels open and close with the voltage.

A straight line through the four steps gives 250 MΩ. The charging curve gives τ = 24 ms, the time the membrane takes to cover 63% of the way to its new voltage.

The threshold is trickier. Set it where the real spikes start, near −35 mV, and the model would need about 100 pA to fire, far above the 60 pA the cell needs.

So we set the model's θ from the current where the cell starts firing, its **rheobase**: $$\theta = u_\text{rest} + R \cdot 60$$ pA. The reset goes to the trough after each spike, and a 2 ms refractory period keeps the model silent right after it fires.

```python
def simulate(
    current,
    b=0.0,
    tau_w=0.1,
    theta=None,
    reset=-52.0,
    seconds=1.0,
    dt=1e-4,
    refractory=0.002,
    record=False,
):
    """Leaky integrate-and-fire neurons under steps of current, many at once.

    The arguments broadcast together, and the spike trains come back as a flat list in
    the broadcast order. b adds an adaptation current: each spike raises w by b pA, w
    decays with time constant tau_w and is subtracted from the input; b = 0 is the
    plain model."""
    current, b, tau_w = np.broadcast_arrays(
        np.asarray(current, float), np.asarray(b, float), np.asarray(tau_w, float)
    )
    current, b, tau_w = current.ravel(), b.ravel(), tau_w.ravel()
    theta = REST + R * 60 if theta is None else theta
    u, w, last = (
        np.full(current.size, REST),
        np.zeros(current.size),
        np.full(current.size, -1.0),
    )
    spikes, trace = [[] for _ in range(current.size)], []
    for k in range(int(seconds / dt)):
        now = k * dt
        free = now - last >= refractory
        u = np.where(free, u + dt / TAU * (-(u - REST) + R * (current - w)), u)
        w = w - dt * w / tau_w
        fired = u >= theta
        for j in np.flatnonzero(fired):
            spikes[j].append(now)
        if record:
            trace.append(np.where(fired, 30.0, u))  # draw a spike as a line up to +30 mV
        u, w, last = np.where(fired, reset, u), w + fired * b, np.where(fired, now, last)
    return [np.array(s) for s in spikes], np.array(trace)


reset = float(
    np.median(
        [
            s["v"][int(t * RATE) + s["onset"] :][: int(0.02 * RATE)].min()
            for s in steps
            for t in s["spikes"]
        ]
    )
)
firing = [s for s in steps if s["pA"] >= 70]
currents = np.array([s["pA"] for s in firing])
plain, _ = simulate(currents, reset=reset)
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "leaky integrate-and-fire": [len(s) for s in plain],
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">leaky integrate-and-fire</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td></tr></tbody></table></div>

The plain model fires far too often at every current: 31 spikes against the cell's 2 at 70 pA, 177 against 24 at 210 pA. Its rhythm never changes either.

At 210 pA it fires about every 6 ms from the first spike to the last, while the cell's intervals stretch from 12 ms to about 50. The parameters explain it.

After a spike the model resets to −52 mV, a few millivolts under its threshold of −45 mV, and nothing in it remembers that it has just fired, so it climbs back at once.

Real neurons carry the missing piece in their membrane. Each spike lets calcium in, and calcium opens potassium channels that pull the voltage down for a while after; other potassium channels open slowly with depolarisation itself.

One extra variable captures the effect. Each spike adds $$b$$ to an adaptation current $$w$$, which decays with a time constant $$\tau_w$$ and is subtracted from the input:

$$\tau \frac{du}{dt} = -(u - u_\text{rest}) + R\,(I - w), \qquad \tau_w \frac{dw}{dt} = -w, \qquad \text{at a spike } w \leftarrow w + b.$$

The Allen Institute has fitted a family of models of this kind to many cells in the database, generalised leaky integrate-and-fire models whose after-spike currents play the role of $$w$$<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Teeter, C., Iyer, R., Menon, V., et al. (2018). Generalized leaky integrate-and-fire models classify multiple neuron types. Nature Communications, 9, 709.">6</a>]</sup>.

We fit our two numbers by brute force: 31 values of $$b$$ times 6 values of $$\tau_w$$, every current at once, and keep the pair whose spike counts and intervals come closest to the cell's.

```python
B = np.linspace(0, 60, 31)
TAU_W = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
grid, _ = simulate(
    currents[None, None, :], b=B[:, None, None], tau_w=TAU_W[None, :, None], reset=reset
)


def mismatch(model, cell):
    """Squared error of the spike count, plus the error of the shared log intervals."""
    error = (len(model) - len(cell)) ** 2
    n = min(len(model), len(cell)) - 1
    if n >= 2:
        error += 20 * np.mean((np.log(np.diff(model)[:n]) - np.log(np.diff(cell)[:n])) ** 2)
    return error


errors = np.array(
    [
        sum(
            mismatch(grid[g * len(currents) + k], firing[k]["spikes"])
            for k in range(len(currents))
        )
        for g in range(len(B) * len(TAU_W))
    ]
).reshape(len(B), len(TAU_W))
i, j = np.unravel_index(errors.argmin(), errors.shape)
b_best, tau_w_best = B[i], TAU_W[j]
adaptive, _ = simulate(currents, b=b_best, tau_w=tau_w_best, reset=reset)
print(f"best: b = {b_best:.0f} pA per spike, τ_w = {tau_w_best * 1000:.0f} ms")
table(
    pd.DataFrame(
        {
            "current, pA": currents,
            "the cell": [len(s["spikes"]) for s in firing],
            "plain model": [len(s) for s in plain],
            "with adaptation": [len(s) for s in adaptive],
        }
    )
)
```

<pre class="tfs-printed" markdown="0"><code>best: b = 36 pA per spike, τ_w = 200 ms</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">current, pA</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">the cell</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">plain model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with adaptation</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">110</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">109</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">146</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">163</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">210</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">177</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(
    currents,
    [len(s["spikes"]) for s in firing],
    "o-",
    color=COLORS["dec"],
    label="the cell",
)
axes[0].plot(
    currents, [len(s) for s in plain], "o--", color=COLORS["muted"], label="plain model"
)
axes[0].plot(
    currents, [len(s) for s in adaptive], "o-", color=COLORS["enc"], label="with adaptation"
)
axes[0].set_xlabel("current, pA")
axes[0].set_ylabel("spikes in one second")
axes[0].set_yscale("log")
axes[0].legend()
axes[0].set_title("How fast each fires")
top = firing[-1]["spikes"]
axes[1].plot(
    np.arange(1, len(top)), np.diff(top) * 1000, "o-", color=COLORS["dec"], label="the cell"
)
axes[1].plot(
    np.arange(1, len(plain[-1])),
    np.diff(plain[-1]) * 1000,
    "--",
    color=COLORS["muted"],
    label="plain model",
)
axes[1].plot(
    np.arange(1, len(adaptive[-1])),
    np.diff(adaptive[-1]) * 1000,
    "o-",
    color=COLORS["enc"],
    label="with adaptation",
)
axes[1].set_xlim(0, len(top) + 1)
axes[1].set_xlabel("interval number")
axes[1].set_ylabel("ms between spikes")
axes[1].set_title(f"How the rhythm slows at {currents[-1]} pA")
axes[1].legend()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-03.png" alt="The simple model fires without a brake, and the model with adaptation follows the cell. Left, the spikes per second each current produces, on a log scale. Right, the time from one spike to the next at 210 pA, from the first interval to the last. Red is the cell, dashed grey the simple model and green the model with adaptation" loading="lazy">

```python
step = [s for s in firing if s["pA"] == 130][0]
_, trace = simulate(np.array([130.0]), b=b_best, tau_w=tau_w_best, reset=reset, record=True)
fig, ax = plt.subplots(figsize=(12, 3.4))
t = (np.arange(len(step["v"])) - step["onset"]) / RATE * 1000
ax.plot(t, step["v"], color=COLORS["dec"], lw=0.7, label="the cell")
ax.plot(
    np.arange(len(trace)) / 10,
    trace[:, 0],
    color=COLORS["enc"],
    lw=0.8,
    alpha=0.9,
    label="the model",
)
ax.set_xlim(-50, 1000)
ax.set_ylim(-68, 62)
ax.set_xlabel("ms from the start of the step")
ax.set_ylabel("mV")
ax.legend(loc="upper right", ncol=2)
ax.set_title("The adapting model and the cell under 130 pA")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-04.png" alt="The adapting model and the cell under 130 pA" loading="lazy">

With 36 pA added per spike and a decay time of 200 ms, the model fires within two spikes of the cell at every current from 70 to 210 pA, and its rhythm slows the way the cell's does. It slows a little late.

At 210 pA its first intervals are 7, 8 and 12 ms where the cell's are 12, 30 and 37, and then both settle in the forties. On the voltage trace, at 130 pA, the two drift apart by some twenty milliseconds per spike and keep roughly the same pace.

<div class="callout" markdown="1">
<p class="callout-label">For engineers</p>

The adaptation current is a recurrent state with a time constant of 200 ms, long
compared with a spike. The cell's answer to the present depends on how much it fired in the last few hundred
milliseconds. A point neuron in a feed-forward network has no such memory at all.
</div>

A model with two state variables now gets one human cell's firing right under steps of current injected at the
soma. That is the friendliest test a neuron model can face. In the brain, input comes as thousands of tiny pulses
spread over a millimetre of dendrite, and what the dendrites do with them is where the real gap opens.

## 4. A cortical neuron in a computer

Nobody can record every synapse of a living neuron at once, so Beniaguev and colleagues used a cell whose every synapse is known: a simulation.

The model is Etay Hay's layer 5 pyramidal cell from the rat somatosensory cortex <sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Hay, E., Hill, S., Schürmann, F., Markram, H., &amp; Segev, I. (2011). Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties. PLoS Computational Biology, 7(7), e1002107.">7</a>]</sup>, a reconstructed morphology whose dendrites are cut into 639 compartments with a dozen kinds of ion channel each, tuned to reproduce recordings from the soma and the dendrites of real cells.

The NEURON simulator solves its equations, much as Hodgkin and Huxley solved theirs for the squid axon, at a fraction of a millisecond per step.

Each of the 639 dendritic segments gets one excitatory synapse, with AMPA and NMDA receptors, and one inhibitory synapse: 1,278 inputs. They are driven by random spike trains whose total rate matches about 8,000 excitatory synapses firing at 1 Hz and 2,000 inhibitory ones at 4 Hz.

The simulation records what the cell does at its soma, the voltage and the spikes, once per millisecond. The authors put tens of hours of it on Kaggle under CC BY-SA 4.0. We use two test files, 256 simulations of six seconds each, the network the authors trained, and ten training files.

Two large folders ship with this data, and the notebook reads only what it needs. On Kaggle they are attached to
the notebook; elsewhere `kagglehub` downloads single files of them.

```python
TEST_SET = "selfishgene/single-neurons-as-deep-nets-nmda-test-data"
TRAIN_SET = "selfishgene/single-neurons-as-deep-nets-nmda-train-data"
TEST_FILES = [
    f"Data_test/sim__saved_InputSpikes_DVTs__{name}__128_simulationRuns"
    f"__6_secDuration__randomSeed_{seed}.p"
    for name, seed in [("561_outSpikes", 100520), ("596_outSpikes", 100511)]
]
TRAIN_FILES = [
    f"full_ergodic_train_batch_1/L5PC_sim__Output_spikes_{name}"
    f"_per100ms__simXsec_128x6_randseed_{seed}.p"
    for name, seed in [
        ("0722__Input_ranges_Exc_[0124,1128]_Inh_[0055,1287]", 600041),
        ("0729__Input_ranges_Exc_[0119,1138]_Inh_[0041,1296]", 800102),
        ("0732__Input_ranges_Exc_[0118,1157]_Inh_[0035,1293]", 500147),
        ("0740__Input_ranges_Exc_[0134,1145]_Inh_[0060,1285]", 500201),
        ("0741__Input_ranges_Exc_[0146,1184]_Inh_[0060,1352]", 400102),
        ("0748__Input_ranges_Exc_[0112,1126]_Inh_[0036,1288]", 800130),
        ("0769__Input_ranges_Exc_[0123,1149]_Inh_[0039,1301]", 1110116),
        ("0771__Input_ranges_Exc_[0121,1162]_Inh_[0047,1308]", 1110273),
        ("0774__Input_ranges_Exc_[0134,1156]_Inh_[0061,1303]", 700135),
        ("0775__Input_ranges_Exc_[0118,1098]_Inh_[0051,1220]", 1110308),
    ]
]
if SMOKE:
    TEST_FILES, TRAIN_FILES = TEST_FILES[1:], TRAIN_FILES[:1]


def dataset_file(handle, path):
    """A file of a Kaggle dataset: from the inputs on Kaggle, or downloaded once."""
    slug = handle.split("/")[1]
    for root in [Path("/kaggle/input") / slug, Path("/kaggle/input/datasets") / handle]:
        if (root / path).exists():
            return root / path
    local = Path(kagglehub.dataset_download(handle, path=path))
    with open(local, "rb") as f:
        zipped = f.read(4) == b"PK\x03\x04"
    if not zipped:
        return local
    unpacked = DATA / Path(path).name  # some files arrive still zipped: unpack them once
    if not unpacked.exists():
        with zipfile.ZipFile(local) as archive, archive.open(archive.namelist()[0]) as src:
            with open(unpacked, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return unpacked


N_SEG, T_SIM = 639, 6000  # dendritic segments; milliseconds in one simulation


def load_simulations(path, keep_dendrites=()):
    """Every simulation of a file: input spikes, output spikes, somatic voltage.

    Input spikes come as (channel, ms) lists. Channels 0-638 are the excitatory
    synapses of the segments, 639-1277 the inhibitory ones."""
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    sims = []
    for k, s in enumerate(data["Results"]["listOfSingleSimulationDicts"]):
        channel, ms = [], []
        for offset, key in [(0, "exInputSpikeTimes"), (N_SEG, "inhInputSpikeTimes")]:
            for segment, times in s[key].items():
                channel.append(np.full(len(times), offset + segment, np.int16))
                ms.append(np.asarray(times, float).astype(np.int16))
        spikes = np.zeros(T_SIM, np.float32)
        spikes[(np.asarray(s["outputSpikeTimes"], float) - 0.5).astype(int)] = (
            1  # spike times sit at x.5 ms
        )
        sim = {
            "channel": np.concatenate(channel),
            "ms": np.concatenate(ms),
            "spikes": spikes,
            "soma": s["somaVoltageLowRes"].astype(np.float32),
        }
        if k in keep_dendrites:
            sim["dendrites"] = s["dendriticVoltagesLowRes"].astype(np.float32)
        sims.append(sim)
    return sims


start = time.time()
test = []
for k, name in enumerate(TEST_FILES):
    sims = load_simulations(
        dataset_file(TEST_SET, name),
        keep_dendrites=(5,) if k == len(TEST_FILES) - 1 else (),
    )
    test += sims[:16] if SMOKE else sims
EXAMPLE = (
    len(test) - (16 if SMOKE else 128) + 5
)  # a simulation with a dozen output spikes, the one the pictures show
example = test[EXAMPLE]
print(
    f"{len(test)} test simulations, "
    f"{sum(s['spikes'].sum() for s in test):.0f} output spikes, "
    f"{np.mean([len(s['ms']) for s in test]):,.0f} input spikes per simulation, "
    f"{time.time() - start:.0f} s"
)
with open(dataset_file(TEST_SET, "Morphology/morphology_dict.pickle"), "rb") as f:
    morphology = pickle.load(f, encoding="latin1")
kind = np.array(morphology["all_segments_type"])
distance = np.array(morphology["all_segments_distance_from_soma"])
print({k: int((kind == k).sum()) for k in ["basal", "apical"]}, "segments")
```

<pre class="tfs-printed" markdown="0"><code>256 test simulations, 1157 output spikes, 81,418 input spikes per simulation, 24 s
{&#x27;basal&#x27;: 262, &#x27;apical&#x27;: 377} segments</code></pre>

```python
def dense(sims, start=0, length=T_SIM, device=device):
    """Input spikes of some simulations as a (batch, 1278, length) tensor of 0s and 1s."""
    b, c, t = [], [], []
    for i, s in enumerate(sims):
        keep = (s["ms"] >= start) & (s["ms"] < start + length)
        b.append(np.full(keep.sum(), i))
        c.append(s["channel"][keep].astype(np.int64))
        t.append(s["ms"][keep].astype(np.int64) - start)
    x = torch.zeros(len(sims), 2 * N_SEG, length, device=device)
    x[tuple(torch.from_numpy(np.concatenate(a)).to(device) for a in (b, c, t))] = 1
    return x


order = np.lexsort(
    (distance, kind == "apical")
)  # basal segments by distance from the soma, then apical
x = dense([example], 1000, 2000, "cpu")[0].numpy()
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
for offset, colour in [(0, COLORS["data"]), (N_SEG, COLORS["att"])]:
    rows, ms = np.nonzero(x[offset + order])
    axes[0].scatter(ms + 1000, rows + offset, s=0.4, color=colour, lw=0)
axes[0].set_ylim(2 * N_SEG, 0)
axes[0].set_yticks([N_SEG / 2, 1.5 * N_SEG], ["excitatory", "inhibitory"])
axes[0].set_title("Two seconds of input to 1,278 synapses, and the cell's answer")
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-05.png" alt="Two seconds of input to 1,278 synapses, and the cell&#x27;s answer" loading="lazy">

Every dot is one presynaptic spike. Amber dots excite their segment, violet ones inhibit it; within each band the basal segments come first, sorted by distance from the soma, then the apical ones.

The input looks like noise, and statistically it is: random spikes at rates that drift slowly over the six seconds. The cell turns it into a dozen spikes.

The test files also store the voltage inside each of the 639 segments, which no experiment could record. This is the
view the simulation is for.

```python
dendrites = example["dendrites"]
voltage_map = LinearSegmentedColormap.from_list(
    "voltage", [COLORS["line"], COLORS["att"], COLORS["dec"], COLORS["data"]]
)
fig, axes = plt.subplots(
    2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
)
image = axes[0].imshow(
    dendrites[order, 1000:3000],
    aspect="auto",
    cmap=voltage_map,
    vmin=-80,
    vmax=0,
    extent=(1000, 3000, N_SEG, 0),
    interpolation="nearest",
)
basal = int((kind == "basal").sum())
axes[0].axhline(basal, color=COLORS["ink"], lw=0.6)
axes[0].set_yticks([basal / 2, basal + (N_SEG - basal) / 2], ["basal", "apical"])
axes[0].grid(False)
axes[0].set_title("Voltage in every segment of the dendrites")
fig.colorbar(image, ax=axes, label="mV", fraction=0.02, pad=0.01)
axes[1].plot(np.arange(1000, 3000), example["soma"][1000:3000], color=COLORS["dec"], lw=0.9)
axes[1].set_ylabel("soma, mV")
axes[1].set_xlabel("ms")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-06.png" alt="Voltage in every segment of the dendrites" loading="lazy">

Most of the time the dendrites idle between −70 and −60 mV, a violet haze. Three kinds of event break through it.

Short bright dashes, scattered over thin branches in both bands, are NMDA spikes: one branch jumps to −30 mV or so for tens of milliseconds while its neighbours stay put, and the soma barely notices.

Thin vertical stripes through every segment at once are the cell's own spikes, running back from the soma into the dendrites. And just before 1,270 ms a broad wave starts in the most distant apical branches, at the bottom of the band, and climbs towards the soma; when it arrives, the cell fires a burst of three spikes.

The same moments look clearer on the tree itself. The morphology in the dataset gives the coordinates of every
segment, so we can colour the cell by its voltage, frame by frame, around one of its spikes.

```python
lines, which = [], []
basal_sections = 1 + max(sec for sec, _ in morphology["all_basal_segment_coords"])
section = np.array(morphology["all_segments_section_index"])
within = np.array(morphology["all_segments_segment_index_within_section_index"])
index_of = {
    (kind[k], section[k] - (basal_sections if kind[k] == "apical" else 0), within[k]): k
    for k in range(N_SEG)
}
for k_name, key in [
    ("basal", "all_basal_segment_coords"),
    ("apical", "all_apical_segment_coords"),
]:
    for (sec, seg), coords in morphology[key].items():
        if (k_name, sec, seg) in index_of:
            lines.append(np.c_[coords["x"], coords["y"]])
            which.append(index_of[(k_name, sec, seg)])
which = np.array(which)
peak = int(np.nonzero(example["spikes"])[0][len(np.nonzero(example["spikes"])[0]) // 2])
frames = [-40, -20, -10, -4, 0, 10, 30]
fig, axes = plt.subplots(1, len(frames), figsize=(13, 4.6))
for ax, lag in zip(axes, frames):
    tree = LineCollection(
        lines, cmap=voltage_map, norm=plt.Normalize(-80, 0), linewidths=1.2
    )
    tree.set_array(dendrites[which, peak + lag])
    ax.add_collection(tree)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"{lag:+d} ms" if lag else "spike")
fig.suptitle(f"The cell around its spike at {peak} ms, coloured by voltage", y=0.98)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-07.png" alt="The cell around one spike, coloured by voltage. Seven frames, from 40 milliseconds before the spike to 30 after it. First several branches of the tuft light up, at the top; at the spike the area of the soma glows; ten milliseconds later the whole apical trunk is lit, and by thirty the tree has gone almost completely dark" loading="lazy">

Forty milliseconds before the spike the tree is calm. Twenty milliseconds before, several branches of the tuft at the top are already near −20 mV: their synapses have ignited NMDA spikes, a millimetre away from the soma, and the soma doesn't feel them yet.

At the spike the voltage peaks around the soma and the action potential floods back into the basal dendrites. Ten milliseconds later it is the long apical trunk's turn, and thirty milliseconds after the spike the whole tree is calm again.

Hay's model was built to reproduce this kind of conversation between the two ends of the cell.

In real layer 5 neurons Matthew Larkum and colleagues found that a spike running back from the soma, arriving within a few milliseconds of input to the tuft, sets off a calcium spike near the top of the trunk and a burst of output spikes <sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Larkum, M. E., Zhu, J. J., &amp; Sakmann, B. (1999). A new cellular mechanism for coupling inputs arriving at different cortical layers. Nature, 398, 338–341.">8</a>]</sup>.

Input to the top and the bottom of the cell that arrives together gets an answer of its own, a burst, which neither gives alone.

<div class="callout" markdown="1">
<p class="callout-label">For psychologists</p>

A single neuron already decides something: whether enough of the right inputs arrived
close enough together, in the right places. A spike at the soma is the end of a vote taken branch by branch.
</div>

## 5. How far a weighted sum of inputs gets

Before reaching for a deep network, give the simplest model its fair chance. A passive dendrite smooths each input spike into a small bump of voltage that rises and decays over a few milliseconds.

So we filter every synapse's spike train with two decaying exponentials, a fast one of 3 ms and a slow one of 15 ms, and let ridge regression find one weight per filtered input: 2,556 weights and a constant. This is a linear model of the tree, a point neuron with synapses that remember a little of their past.

The target is the somatic voltage with the spikes cut off at −55 mV, as in the paper; a spike's shape is the same
every time, and leaving the peaks in would let them dominate the error. The spike prediction is then simply the
predicted voltage: the higher it climbs, the likelier a spike.

Two scores judge every model from here on. The **explained variance** of the voltage is the share of its variance the prediction accounts for.

For the spikes, the **AUC** is the probability that a random millisecond with a spike gets a higher score than a random millisecond without one, so 0.5 is chance and 1 is perfect.

Since spikes are rare, about one millisecond in a thousand, we also count the **share of spikes caught at 0.1% false alarms**: the share of real spikes above a threshold set so high that only one spike-free millisecond in a thousand crosses it.

```python
CAP, OFFSET, IGNORE = (
    -55.0,
    -67.7,
    500,
)  # the voltage is capped at -55 mV and shifted; the first 500 ms are dropped
TAUS = [3.0, 15.0]
taps = torch.arange(100, dtype=torch.float32)
KERNELS = (
    torch.stack([torch.exp(-taps / tau) for tau in TAUS]).flip(1)[:, None].to(device)
)  # (2, 1, 100)


def smoothed(x):
    """(batch, 1278, T) -> (batch, 2556, T): each synapse through a fast and slow decay."""
    batch, channels, length = x.shape
    y = F.conv1d(F.pad(x.reshape(batch * channels, 1, length), (99, 0)), KERNELS)
    return (
        y.reshape(batch, channels, 2, length)
        .transpose(1, 2)
        .reshape(batch, 2 * channels, length)
    )


def target(sims):
    return np.stack([np.minimum(s["soma"], CAP) - OFFSET for s in sims])


S_TRUE = np.stack([s["spikes"] for s in test])[:, IGNORE:].ravel()
V_TRUE = target(test)[:, IGNORE:].ravel()


def score(spike_score, voltage):
    """Spikes: AUC, share caught at 0.1% false alarms. Voltage: explained variance."""
    spike_score, voltage = spike_score[:, IGNORE:].ravel(), voltage[:, IGNORE:].ravel()
    fpr, tpr, _ = roc_curve(S_TRUE, spike_score)
    return {
        "spikes AUC": round(float(roc_auc_score(S_TRUE, spike_score)), 4),
        "spikes caught at 0.1% false alarms": round(float(np.interp(0.001, fpr, tpr)), 3),
        "voltage explained": round(float(1 - np.var(V_TRUE - voltage) / np.var(V_TRUE)), 3),
    }
```

```python
train = []
start = time.time()
for name in TRAIN_FILES:
    train += load_simulations(dataset_file(TRAIN_SET, name))
print(
    f"{len(train)} training simulations, "
    f"{len(train) * T_SIM / 3.6e6:.1f} hours of the cell's life, "
    f"{time.time() - start:.0f} s"
)

fit_sims, check_sims = (train[:16], train[16:24]) if SMOKE else (train[:64], train[64:96])
n_features = 2 * 2 * N_SEG
xx = torch.zeros(n_features, n_features, dtype=torch.float64, device=device)
xy, x_sum = (
    torch.zeros(n_features, dtype=torch.float64, device=device),
    torch.zeros(n_features, dtype=torch.float64, device=device),
)
y_sum, y_sq, rows = 0.0, 0.0, 0
for k in range(0, len(fit_sims), 8):
    batch = fit_sims[k : k + 8]
    a = smoothed(dense(batch))[:, :, IGNORE::2].transpose(1, 2).reshape(-1, n_features)
    y = torch.from_numpy(target(batch)[:, IGNORE::2].ravel()).to(device)
    xx += (a.T @ a).double()
    xy += (a.T @ y).double()
    x_sum += a.sum(0).double()
    y_sum, rows = y_sum + y.sum().item(), rows + len(y)
mean_x, mean_y = x_sum / rows, y_sum / rows
cov = xx / rows - torch.outer(mean_x, mean_x)
cross = xy / rows - mean_x * mean_y
scale = cov.diagonal().clamp_min(1e-12).sqrt()
corr, cross_scaled = cov / torch.outer(scale, scale), cross / scale
eigval, eigvec = torch.linalg.eigh(corr)
projected = eigvec.T @ cross_scaled


@torch.no_grad()
def linear_predict(sims, weights, batch=8):
    out = []
    for k in range(0, len(sims), batch):
        a = smoothed(dense(sims[k : k + batch])).transpose(1, 2)
        out.append(((a - mean_x.float()) @ weights.float() + mean_y).cpu().numpy())
    return np.concatenate(out)


check_true = target(check_sims)[:, IGNORE:].ravel()
best = None
for penalty in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
    weights = (eigvec @ (projected / (eigval + penalty))) / scale
    v = linear_predict(check_sims, weights)[:, IGNORE:].ravel()
    explained = 1 - np.var(check_true - v) / np.var(check_true)
    print(f"penalty {penalty:g}: {explained:.3f} of held-out training voltage explained")
    if best is None or explained > best[0]:
        best = (explained, weights)
linear_weights = best[1]
linear_voltage = linear_predict(test, linear_weights)
results = {"linear model of the tree": score(linear_voltage, linear_voltage)}
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>1280 training simulations, 2.1 hours of the cell&#x27;s life, 80 s
penalty 0.001: 0.717 of held-out training voltage explained
penalty 0.01: 0.718 of held-out training voltage explained
penalty 0.1: 0.722 of held-out training voltage explained
penalty 1: 0.710 of held-out training voltage explained
penalty 10: 0.590 of held-out training voltage explained</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr></tbody></table></div>

The weighted sum does respectably on the voltage, 73% of its variance, and poorly on the spikes. An AUC of 0.94 sounds high, but at one false alarm per thousand spike-free milliseconds the model catches only 4% of the spikes.

Its trace in the next figure shows why: it follows the slow rises and falls of the voltage and flattens every peak, and the peaks are where the spikes come from.

## 6. The deep network that stands in for the cell

Beniaguev and colleagues searched over fully connected and temporal convolutional networks of many depths and widths. Their best model for the full cell is a **temporal convolutional network** (TCN): a stack of one-dimensional convolutions over time, where each output may only look at the past, as a real cell can.

The first layer looks at all 1,278 synapses over the last 45 ms through 128 filters; six more layers each look 19 ms back over the 128 channels below them.

Seven layers together see 153 ms of input. Two heads read the top layer: one predicts the probability of a spike in this millisecond, the other the somatic voltage.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/tcn-light.png" width="760" alt="The receptive field of the seven-layer temporal convolutional network. The first layer&#x27;s newest output depends on the last 45 milliseconds of synaptic input; each of the six layers above it adds 18 milliseconds, so the top layer sees 153 milliseconds of input. The convolutions are causal: no output depends on the future" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/tcn-dark.png" width="760" alt="The receptive field of the seven-layer temporal convolutional network. The first layer&#x27;s newest output depends on the last 45 milliseconds of synaptic input; each of the six layers above it adds 18 milliseconds, so the top layer sees 153 milliseconds of input. The convolutions are causal: no output depends on the future" loading="lazy">

The authors trained it in Keras and published the weights. Their code carries no license, so we write the network
ourselves in PyTorch and move the weights over. Keras stores a 1-D convolution's kernel as (time, input, output),
PyTorch as (output, input, time), and in their model each batch normalisation comes after the ReLU.

```python
class TCN(nn.Module):
    """Causal temporal convolutional network over the 1,278 synaptic inputs.

    Returns spike logits and the somatic voltage, one per millisecond."""

    def __init__(self, depth=7, width=128, first=45, rest=19):
        super().__init__()
        self.sizes = [first] + [rest] * (depth - 1)
        channels = [2 * N_SEG] + [width] * depth
        self.convs = nn.ModuleList(
            [nn.Conv1d(channels[i], channels[i + 1], k) for i, k in enumerate(self.sizes)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(width, eps=1e-3) for _ in self.sizes])
        self.spikes, self.soma = nn.Conv1d(width, 1, 1), nn.Conv1d(width, 1, 1)
        self.window = (
            sum(self.sizes) - len(self.sizes) + 1
        )  # how many ms of input one output sees

    def forward(self, x):
        for conv, norm, k in zip(self.convs, self.norms, self.sizes):
            x = norm(
                F.relu(conv(F.pad(x, (k - 1, 0))))
            )  # pad the past only: the output never sees the future
        return self.spikes(x)[:, 0], self.soma(x)[:, 0]


keras = h5py.File(dataset_file(TEST_SET, "Models/NMDA_TCN__DWT_7_128_153__model.h5"), "r")


def weight(layer, name):
    group = keras["model_weights"][layer]
    return torch.from_numpy(np.array(group[list(group)[0]][name]))


tcn = TCN(depth=7)
with torch.no_grad():
    for k in range(7):
        tcn.convs[k].weight.copy_(weight(f"layer_{k + 1}", "kernel:0").permute(2, 1, 0))
        tcn.convs[k].bias.copy_(weight(f"layer_{k + 1}", "bias:0"))
        for attr, name in [
            ("weight", "gamma:0"),
            ("bias", "beta:0"),
            ("running_mean", "moving_mean:0"),
            ("running_var", "moving_variance:0"),
        ]:
            getattr(tcn.norms[k], attr).copy_(weight(f"layer_{k + 1}_BN", name))
    for head, name in [(tcn.spikes, "spikes"), (tcn.soma, "somatic")]:
        head.weight.copy_(weight(name, "kernel:0").permute(2, 1, 0))
        head.bias.copy_(weight(name, "bias:0"))
tcn = tcn.to(device).eval()
print(
    f"{sum(p.numel() for p in tcn.parameters()):,} parameters, "
    f"{tcn.window} ms of input per output"
)


@torch.no_grad()
def predict(model, sims, batch=8):
    model.eval()
    spikes, voltage = [], []
    for k in range(0, len(sims), batch):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(dense(sims[k : k + batch]))
        spikes.append(torch.sigmoid(s.float()).cpu().numpy())
        voltage.append(v.float().cpu().numpy())
    return np.concatenate(spikes), np.concatenate(voltage)


start = time.time()
tcn_spikes, tcn_voltage = predict(tcn, test)
seconds = time.time() - start
results["the authors' network, 7 layers"] = score(tcn_spikes, tcn_voltage)
print(f"{len(test) * T_SIM / 1000:,.0f} s of the cell's life predicted in {seconds:.1f} s")
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>9,232,002 parameters, 153 ms of input per output
1,536 s of the cell&#x27;s life predicted in 12.0 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr></tbody></table></div>

```python
k = EXAMPLE
span = slice(2000, 3500)
ms = np.arange(T_SIM)[span]
fig, axes = plt.subplots(
    2, 1, figsize=(12, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)
axes[0].plot(
    ms,
    target(test[k : k + 1])[0, span] + OFFSET,
    color=COLORS["dec"],
    lw=1.2,
    label="the simulated cell",
)
axes[0].plot(
    ms, tcn_voltage[k, span] + OFFSET, color=COLORS["enc"], lw=1, label="the network"
)
axes[0].plot(
    ms,
    linear_voltage[k, span] + OFFSET,
    color=COLORS["muted"],
    lw=0.8,
    ls="--",
    label="linear model",
)
axes[0].set_ylabel("mV, capped at −55")
axes[0].legend(loc="upper left", ncol=3)
axes[1].plot(ms, tcn_spikes[k, span], color=COLORS["enc"], lw=1)
for t_spike in np.nonzero(test[k]["spikes"][span])[0]:
    axes[1].axvline(ms[0] + t_spike, color=COLORS["dec"], lw=1, alpha=0.6)
axes[1].set_ylabel("spike probability")
axes[1].set_xlabel("ms")
axes[0].set_title("The network predicts the cell millisecond by millisecond")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-08.png" alt="The network predicts the cell millisecond by millisecond" loading="lazy">

The transplant works. On our 256 test simulations the PyTorch copy of the authors' network scores an AUC of 0.9917 and explains 94.4% of the voltage, where the paper's preprint reports 0.9911 and 94.6%. It catches 18% of the spikes at 0.1% false alarms, four times as many as the linear model.

On the trace it rides the peaks the linear model flattens, and its spike probability jumps at the real spikes, and once more near the end, where there is none. It is fast too: 1,536 seconds of the cell's life take 12 seconds on a T4.

## 7. Where the depth comes from

A good fit by a big network proves little by itself; a big enough network fits a great many things. The paper's real argument is a comparison.

The authors trained networks of every depth on two versions of the same cell: the full one, and one whose excitatory synapses have AMPA receptors only. They published the best results of 174 such networks with the dataset.

Since all the AUCs crowd near 1, the plot shows what's left to explain, 1 − AUC, on a log scale.

```python
runs = pd.read_csv(dataset_file(TEST_SET, "Auxiliary/best_results_test_174_models.csv"))
runs = runs[runs["biophysical_model_type"].isin(["AMPA", "NMDA"])]
best_runs = runs.loc[
    runs.groupby(["biophysical_model_type", "NN_model_type", "NN_depth"])[
        "spikes AUC"
    ].idxmax()
]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
styles = {
    ("NMDA", "TCN"): (COLORS["dec"], "-"),
    ("NMDA", "FCN"): (COLORS["dec"], ":"),
    ("AMPA", "TCN"): (COLORS["att"], "-"),
    ("AMPA", "FCN"): (COLORS["att"], ":"),
}
for (cell, net), group in best_runs.groupby(["biophysical_model_type", "NN_model_type"]):
    colour, style = styles[(cell, net)]
    receptors = "with NMDA" if cell == "NMDA" else "AMPA only"
    label = f"{receptors}, {'temporal conv' if net == 'TCN' else 'fully connected'}"
    ax.plot(
        group["NN_depth"],
        1 - group["spikes AUC"],
        style,
        marker="o",
        color=colour,
        label=label,
    )
one_layer = (
    1
    - best_runs.query(
        "biophysical_model_type == 'AMPA' and NN_model_type == 'FCN' and NN_depth == 1"
    )["spikes AUC"].item()
)
ax.axhline(one_layer, color=COLORS["att"], lw=0.8, ls="--")
ax.text(
    2.6,
    one_layer * 0.97,
    "AMPA only, one hidden layer",
    color=COLORS["att"],
    va="top",
    fontsize=9,
)
ax.set_yscale("log")
ax.set_xlabel("layers")
ax.set_ylabel("1 − AUC of the spikes")
ax.legend()
ax.set_title("The cell with NMDA receptors needs depth")
plt.show()
table(
    best_runs.pivot_table(
        index="NN_depth",
        columns=["biophysical_model_type", "NN_model_type"],
        values="spikes AUC",
    ),
    digits=4,
)
```

<img class="tfs-output" src="/assets/posts/cog/02/output-09.png" alt="The cell with NMDA receptors needs depth" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;AMPA&#x27;, &#x27;TCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;FCN&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;NMDA&#x27;, &#x27;TCN&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9802</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9946</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9884</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9873</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9899</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9876</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9902</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9945</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9961</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9956</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9898</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9960</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9926</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9964</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9924</td></tr></tbody></table></div>

With AMPA receptors only, a fully connected network with one hidden layer already reaches an AUC of 0.9913, and extra layers buy little. Put the NMDA receptors back and the same one-layer network misses more than twice as often (0.9802).

The error only falls to the AMPA cell's one-layer level with five layers of temporal convolution. Even the best network for the full cell, with seven layers (0.9926), does worse than a two-layer one on the cell without NMDA. The receptor that multiplies signals in the dendrites is what the depth is for.

Their networks trained for days. We can afford minutes, so the next experiment is a fair race: the same data, the same five minutes of a T4, one network with a single layer and one with seven.

Both start from random weights, see the same ten training files, 2.1 hours of the cell's life, and learn with AdamW and a cosine schedule. The loss is the paper's: binary cross-entropy on the spikes plus 0.02 times the squared error of the voltage.

```python
def train_tcn(model, sims, minutes, lr=3e-3, batch=64, length=500):
    """Train on random 500 ms windows of the training simulations for a fixed time."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    budget, start, steps, curve = minutes * 60, time.time(), 0, []
    model.train()
    while (elapsed := time.time() - start) < budget:
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * elapsed / budget))
        chosen = [sims[i] for i in np.random.randint(0, len(sims), batch)]
        t0 = np.random.randint(0, T_SIM - length)
        x = dense(chosen, t0, length)
        spikes = torch.from_numpy(
            np.stack([s["spikes"][t0 : t0 + length] for s in chosen])
        ).to(device)
        voltage = torch.from_numpy(target(chosen)[:, t0 : t0 + length]).to(device)
        w = (
            model.window
        )  # the first outputs of a window see zeros where the past should be: skip them
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            s, v = model(x)
        loss = F.binary_cross_entropy_with_logits(
            s.float()[:, w:], spikes[:, w:]
        ) + 0.02 * F.mse_loss(v.float()[:, w:], voltage[:, w:])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        steps += 1
        if steps % 25 == 0:
            curve.append((elapsed / 60, loss.item()))
    return steps, np.array(curve)


MINUTES = 0.2 if SMOKE else 5
curves = {}
for depth in [1, 7]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = TCN(depth=depth).to(device)
    steps, curves[depth] = train_tcn(model, train, MINUTES)
    results[f"trained here, {depth} layer{'s' if depth > 1 else ''}"] = score(
        *predict(model, test)
    )
    print(
        f"depth {depth}: {steps} steps, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )
    del model
table(pd.DataFrame(results).T, digits=4)
```

<pre class="tfs-printed" markdown="0"><code>depth 1: 3499 steps, 7,361,922 parameters
depth 7: 2690 steps, 9,232,002 parameters</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes AUC</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spikes caught at 0.1% false alarms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">voltage explained</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0420</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.7310</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9917</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1830</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9440</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0340</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8360</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9507</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9180</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for depth, colour in [(1, COLORS["muted"]), (7, COLORS["enc"])]:
    c = curves[depth]
    if len(c) < 9:  # a smoke run trains for seconds only
        continue
    smooth = np.convolve(c[:, 1], np.ones(8) / 8, mode="valid")
    ax.plot(
        c[7:, 0], smooth, color=colour, label=f"{depth} layer{'s' if depth > 1 else ''}"
    )
ax.set_xlabel("minutes of training")
ax.set_ylabel("training loss")
ax.legend()
ax.set_title("Two networks race on the same minutes")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-10.png" alt="Two networks race on the same minutes" loading="lazy">

Depth wins the race. After five minutes the seven-layer network reaches an AUC of 0.951 and catches 12% of the spikes at 0.1% false alarms, and its loss is still falling at the end, while the one-layer network's has hovered at the same level since the second minute.

The one-layer network has 7.4 million weights against the deep one's 9.2 million. It learns the voltage better than the linear model (84% against 73%) and still can't tell when the cell will fire: its spike AUC of 0.83 is below the linear model's.

The paper's networks trained for days, and its one-layer networks reach 0.98 on this cell. What the race shows is
how much easier the cell's rules are to find for a network with depth: from the same data and the same budget, the
deep network gets most of the way while the shallow one is still searching.

## 8. What the first layer learned

The first layer of the authors' network holds 128 filters, each a pattern over all 1,278 synapses and the last 45 ms. Each filter's output is high when the recent input looks like its pattern.

Below are three of the strongest filters, each split into its excitatory and its inhibitory half; rows are dendritic segments in the order of the raster above, columns are milliseconds into the past.

```python
kernel = (
    tcn.convs[0].weight.detach().float().cpu().numpy()
)  # (128 filters, 1278 synapses, 45 ms)
strength = np.abs(kernel).sum((1, 2))
print("the eight strongest filters:", np.argsort(-strength)[:8])
chosen = [89, 4, 66]  # three of them with the clearest structure
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
pattern_map = LinearSegmentedColormap.from_list(
    "weights", [COLORS["att"], COLORS["card"], COLORS["data"]]
)
for col, f in enumerate(chosen):
    limit = np.abs(kernel[f]).max()
    for row, (offset, label) in enumerate([(0, "excitatory"), (N_SEG, "inhibitory")]):
        ax = axes[row, col]
        ax.imshow(
            kernel[f, offset + order, ::-1],
            aspect="auto",
            cmap=pattern_map,
            vmin=-limit,
            vmax=limit,
            extent=(0, 45, N_SEG, 0),
            interpolation="nearest",
        )
        ax.axhline(basal, color=COLORS["ink"], lw=0.5)
        ax.grid(False)
        if col == 0:
            ax.set_ylabel(f"{label}\nbasal ↑  apical ↓")
        if row == 0:
            ax.set_title(f"filter {f}")
        if row == 1:
            ax.set_xlabel("ms into the past")
fig.suptitle("Three spatiotemporal templates of the first layer", y=1.0)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>the eight strongest filters: [  8 114  85  66   6   4  89 116]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/output-11.png" alt="Three spatiotemporal templates of the first layer. In columns, filters 89, 4 and 66; above, the excitatory synapses, below, the inhibitory ones. From left to right run the milliseconds into the past, from top to bottom the dendritic segments, basal above the black line and apical below it. Amber is a positive weight and violet a negative one" loading="lazy">

Each template is a pattern across the whole tree. Filter 89 weighs recent excitation up and recent inhibition down, and how far back it looks depends on where the synapse sits.

Near the soma only the last few milliseconds count; far out in the apical dendrite, input from 30 or 40 ms ago still matters, which is what you'd expect from a long cable that delays and smears what arrives at its far end.

Filters 4 and 66 mostly read inhibition, each with its own weighting over the tree, and leave excitation nearly alone. The authors read the first layer this way as a whole: synaptic integration in dendritic branches *"could be conceptualized as pattern matching from a set of spatiotemporal templates"*<sup class="cite">[<a href="#ref-1" id="cite-9" data-ref="1" aria-label="Reference 1: Beniaguev, D., Segev, I., &amp; London, M. (2021). Single cortical neurons as deep artificial neural networks. Neuron, 109(17), 2727–2739. Preprint: bioRxiv 613141. Data: NMDA test data and NMDA train data, CC BY-SA 4.0.">1</a>]</sup>.

## 9. Learning without backpropagation

So far the networks were trained by backpropagation, the algorithm behind every modern network. It computes, for
each weight, how much the error would change if that weight changed, by sending the error backwards through the
network layer by layer. On the way back each layer multiplies the error by the transpose of its own forward weights.

That last step is where biology objects. A synapse in the brain carries signals one way, and the neuron upstream has no access to the strengths of the synapses its axon makes downstream.

For backprop to run in the brain, a separate backward pathway would need to mirror every forward connection with the same strength, and keep the two equal as learning changes them. Stephen Grossberg called it the **weight transport problem** in 1987.

Two years later Francis Crick pointed out that backprop, taken at face value, needs information to travel back along axons <sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Reference 9: Crick, F. (1989). The recent excitement about neural networks. Nature, 337, 129–132.">9</a>]</sup>, and such retrograde signalling is far too slow for the job. The cortex has no point-to-point reciprocal wiring of the kind backprop requires<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Reference 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>.

In 2016 Timothy Lillicrap and colleagues tried the bluntest replacement. Send the error back through a *fixed random* matrix $$B$$ in place of $$W^\top$$, and never learn $$B$$. They called it **feedback alignment**, and it worked: on MNIST it reached 2.1% test error against backprop's 2.4%<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Reference 11: Lillicrap, T. P., Cownden, D., Tweed, D. B., &amp; Akerman, C. J. (2016). Random synaptic feedback weights support error backpropagation for deep learning. Nature Communications, 7, 13276.">11</a>]</sup>.

Arild Nøkland pushed it further the same year with **direct feedback alignment**, which sends the output error straight to every hidden layer through its own random matrix, with no layer-by-layer chain at all<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Reference 12: Nøkland, A. (2016). Direct feedback alignment provides learning in deep neural networks. NeurIPS 2016.">12</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/02/transport-light.png" width="760" alt="Three ways to send the error back through a network with two hidden layers. Backpropagation sends it down through the transposes of the forward weights, which requires the backward path to know the forward weights. Feedback alignment sends it down through fixed random matrices B. Direct feedback alignment sends the output error to each hidden layer directly, through its own fixed random matrix D1 or D2" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/02/transport-dark.png" width="760" alt="Three ways to send the error back through a network with two hidden layers. Backpropagation sends it down through the transposes of the forward weights, which requires the backward path to know the forward weights. Feedback alignment sends it down through fixed random matrices B. Direct feedback alignment sends the output error to each hidden layer directly, through its own fixed random matrix D1 or D2" loading="lazy">

Why would random feedback teach anything? Lillicrap's answer is geometric. Any feedback works as long as the signal it delivers points within 90° of the signal backprop would deliver, so that the update still goes downhill on average.

At first a random $$B$$ sits at about 90°. But the forward weights learn from that signal, and they come to align with $$B$$, until the feedback is close enough to the true gradient to be useful.

We write all four learning rules by hand, with no autograd, on a network with two hidden layers of 256 tanh units
trained on Fashion-MNIST, 70,000 small photos of clothes in ten classes. The fourth rule is a control: it trains
only the output layer and leaves both hidden layers random, which shows how much the hidden layers' learning adds.

```python
FASHION = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"


def idx_file(name, offset):
    """One of the four gzipped files of Fashion-MNIST: a short header, then bytes."""
    raw = gzip.decompress(fetch(f"{FASHION}/{name}.gz", DATA / f"{name}.gz").read_bytes())
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


x_train = idx_file("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_train = idx_file("train-labels-idx1-ubyte", 8).long()
x_test = idx_file("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
y_test = idx_file("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    x_train, y_train = x_train[:6000], y_train[:6000]
SIZES = [784, 256, 256, 10]


def angle(a, b):
    """The angle between two arrays, read as long vectors, in degrees."""
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


@torch.no_grad()
def learn(rule, epochs=20, lr=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    b = [torch.zeros(SIZES[i + 1], device=device) for i in range(3)]
    B = [
        (torch.randn(SIZES[i + 1], SIZES[i], generator=g) / SIZES[i] ** 0.5).to(device)
        for i in range(3)
    ]
    D = [
        (torch.randn(10, SIZES[i + 1], generator=g) / 10**0.5).to(device) for i in range(2)
    ]
    history = []
    for epoch in range(epochs):
        signal = []
        for k, batch in enumerate(torch.randperm(len(x_train), device=device).split(128)):
            h0 = x_train[batch]
            h1 = torch.tanh(h0 @ W[0].T + b[0])
            h2 = torch.tanh(h1 @ W[1].T + b[1])
            error = (
                torch.softmax(h2 @ W[2].T + b[2], 1) - F.one_hot(y_train[batch], 10).float()
            ) / len(batch)
            true_signal = (error @ W[2]) * (
                1 - h2**2
            )  # what backprop sends to the last hidden layer
            if rule == "backprop":
                d2 = true_signal
                d1 = (d2 @ W[1]) * (1 - h1**2)
            elif rule == "feedback alignment":
                d2 = (error @ B[2]) * (1 - h2**2)
                d1 = (d2 @ B[1]) * (1 - h1**2)
            elif rule == "direct feedback alignment":
                d2 = (error @ D[1]) * (1 - h2**2)
                d1 = (error @ D[0]) * (1 - h1**2)
            else:  # output layer only
                d2 = d1 = None
            if rule in ("feedback alignment", "direct feedback alignment") and k % 50 == 0:
                signal.append(angle(d2, true_signal))
            W[2] -= lr * error.T @ h2
            b[2] -= lr * error.sum(0)
            if d2 is not None:
                W[1] -= lr * d2.T @ h1
                b[1] -= lr * d2.sum(0)
                W[0] -= lr * d1.T @ h0
                b[0] -= lr * d1.sum(0)
        logits = (
            torch.tanh(torch.tanh(x_test @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]
        )
        feedback = {"feedback alignment": B[2], "direct feedback alignment": D[1]}.get(rule)
        history.append(
            {
                "epoch": epoch + 1,
                "accuracy": (logits.argmax(1) == y_test).float().mean().item(),
                "forward vs feedback, °": angle(W[2], feedback)
                if feedback is not None
                else np.nan,
                "signal vs backprop, °": np.mean(signal) if signal else np.nan,
            }
        )
    return pd.DataFrame(history)


RULES = ["backprop", "feedback alignment", "direct feedback alignment", "output layer only"]
histories = {rule: learn(rule, epochs=2 if SMOKE else 20) for rule in RULES}
final = pd.DataFrame({rule: h.iloc[-1] for rule, h in histories.items()}).T.drop(
    columns="epoch"
)
final["accuracy"] *= 100
table(final.rename(columns={"accuracy": "test accuracy, %"}), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">test accuracy, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">forward vs feedback, °</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">signal vs backprop, °</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">87.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">—</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
palette = dict(zip(RULES, [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["muted"]]))
for rule, h in histories.items():
    axes[0].plot(h["epoch"], h["accuracy"] * 100, color=palette[rule], label=rule)
    if rule in ("feedback alignment", "direct feedback alignment"):
        axes[1].plot(
            h["epoch"],
            h["forward vs feedback, °"],
            color=palette[rule],
            label=f"{rule}, weights",
        )
        axes[1].plot(
            h["epoch"],
            h["signal vs backprop, °"],
            color=palette[rule],
            ls="--",
            label=f"{rule}, teaching signal",
        )
for ax in axes:
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("test accuracy, %")
axes[0].legend()
axes[0].set_title("Four learning rules on Fashion-MNIST")
axes[1].axhline(90, color=COLORS["line"], lw=1)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("degrees")
axes[1].legend(fontsize=8)
axes[1].set_title("Random feedback and the forward weights align")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/02/output-12.png" alt="Four learning rules on Fashion-MNIST. Left, the test accuracy epoch by epoch: green for backpropagation, violet for feedback alignment, amber for the direct version and grey for the control, which trains only the output layer. Right, in degrees, the angle between the forward weights and the feedback matrix (solid) and the angle between the teaching signal and the one backpropagation would have sent (dashed). All four angles close over time" loading="lazy">

The three rules that train the hidden layers end close together after 20 epochs: backprop at 86.6%, feedback
alignment at 85.7%, direct feedback alignment at 87.7%. Training only the output layer on top of random
hidden layers stops at 81.2%, so the hidden layers do learn something from random feedback.

The angles show how. Two random matrices of this size start at about 90° to each other. After one epoch the output layer's forward weights are at 71° to the feedback matrix for feedback alignment and 63° for the direct version, and after twenty at 56° and 48°.

The teaching signal that reaches the last hidden layer turns with them: it ends at 52° and 47° to the signal backprop would have sent, well inside the 90° that learning needs. The network bends its own forward weights until the fixed random feedback becomes a usable approximation of the gradient.

The trick has limits. Lillicrap's group, reviewing the idea four years later, warned that *"random feedback weights may be insufficient for learning in deeper networks"*.

They proposed that feedback connections could change the activity of neurons, and that differences in that activity, computed locally, could carry backprop-like error signals<sup class="cite">[<a href="#ref-10" id="cite-14" data-ref="10" aria-label="Reference 10: Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., &amp; Hinton, G. (2020). Backpropagation and the brain. Nature Reviews Neuroscience, 21, 335–346.">10</a>]</sup>. How the cortex assigns credit to its synapses is still an open question.

## 10. Hebb's rule finds the structure of the input

Feedback alignment still needs an error signal, delivered by some feedback pathway. The oldest learning rule in neuroscience needs none.

Donald Hebb wrote it in 1949: *"When an axon of cell A is near enough to excite a cell B and repeatedly or persistently takes part in firing it, some growth process or metabolic change takes place in one or both cells such that A's efficiency, as one of the cells firing B, is increased"* (Hebb, 1949, p. 62).

The slogan "cells that fire together wire together" came 43 years later, from Löwel and Singer and then Carla Shatz <sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Reference 13: Löwel, S., &amp; Singer, W. (1992). Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity. Science, 255, 209–212.">13</a>, <a href="#ref-14" id="cite-16" data-ref="14" aria-label="Reference 14: Shatz, C. J. (1992). The developing brain. Scientific American, 267(3), 60–67.">14</a>]</sup>. Experiments have since found the rule in synapses, with a twist of timing.

In cultured hippocampal neurons, an input that fired within about 20 ms before the cell's spike grew stronger, and one that fired within 20 ms after it grew weaker<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Reference 15: Bi, G., &amp; Poo, M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. Journal of Neuroscience, 18(24), 10464–10472.">15</a>]</sup>.

In its plain form, $$\Delta w = \eta\, x\, y$$ for an input $$x$$ and an output $$y$$, the rule makes weights grow without
limit. Erkki Oja added a forgetting term that keeps them bounded, and proved that a single linear neuron trained with
it finds the first principal component of its input<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Reference 16: Oja, E. (1982). Simplified neuron model as a principal component analyzer. Journal of Mathematical Biology, 15, 267–273.">16</a>]</sup>, the
direction in which the input varies most.

$$\Delta w = \eta\, y\,(x - y\,w), \qquad y = w^\top x.$$

Every quantity in it is local: the synapse needs its own input, the cell's output and its own weight. We feed it
12×12-pixel patches of the 24 Kodak test photographs, which the page hosting them describes as released by Kodak
for unrestricted use; the notebook downloads them from there.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    path = fetch(
        f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", DATA / f"kodim{n:02d}.png"
    )
    kodak.append(np.asarray(Image.open(path).convert("L"), np.float32) / 255)
rng = np.random.default_rng(SEED)
P = 12


def patches(images, n=60000):
    rows = []
    for _ in range(n):
        image = images[rng.integers(len(images))]
        y, x = rng.integers(0, image.shape[0] - P), rng.integers(0, image.shape[1] - P)
        rows.append(image[y : y + P, x : x + P].ravel())
    return torch.from_numpy(np.stack(rows)).to(device)


raw = patches(kodak)
raw = raw - raw.mean(1, keepdim=True)  # each patch loses its mean brightness
raw = raw / raw.std()
components = torch.linalg.svd(raw, full_matrices=False)
share = (components.S**2 / (components.S**2).sum()).cpu().numpy()
print("variance share of the first eight components:", share[:8].round(3))

torch.manual_seed(SEED)
w = torch.randn(P * P, device=device)
w /= w.norm()
plane = components.Vh[:2]  # the first two principal components
track = []
for k in range(20000 if SMOKE else 120000):
    x = raw[k % len(raw)]
    y = x @ w
    w += 0.0002 / (1 + k / 20000) * y * (x - y * w)
    if k % 1000 == 0:
        unit = w / w.norm()
        track.append(
            (k, abs(float(plane[0] @ unit)), float((plane @ unit).norm()), float(w.norm()))
        )
track = np.array(track)
print(f"after {k + 1:,} patches the weights have length {track[-1, 3]:.3f}")
print(
    f"cosine with the first component {track[-1, 1]:.2f}, "
    f"with the plane of the first two {track[-1, 2]:.2f}"
)

fig, axes = plt.subplots(
    1, 4, figsize=(12, 3), gridspec_kw={"width_ratios": [2.4, 1, 1, 1]}
)
axes[0].plot(
    track[:, 0] / 1000,
    track[:, 2],
    color=COLORS["enc"],
    label="in the plane of components 1 and 2",
)
axes[0].plot(
    track[:, 0] / 1000, track[:, 1], color=COLORS["muted"], label="along component 1 alone"
)
axes[0].set_xlabel("thousands of patches")
axes[0].set_ylabel("cosine")
axes[0].set_ylim(0, 1.05)
axes[0].legend(loc="lower right", fontsize=8)
for ax, image, name in zip(
    axes[1:], [w, plane[0], plane[1]], ["Oja's neuron", "component 1", "component 2"]
):
    limit = image.abs().max().item()
    ax.imshow(
        image.reshape(P, P).cpu().numpy(),
        cmap="gray",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    ax.set_axis_off()
    ax.set_title(name)
fig.suptitle("One Hebbian neuron finds the first principal component", y=1.04)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>variance share of the first eight components: [0.177 0.157 0.064 0.057 0.042 0.033 0.031 0.023]
after 120,000 patches the weights have length 1.003
cosine with the first component 0.99, with the plane of the first two 1.00</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/output-13.png" alt="A single Hebbian neuron finds the first principal component. Left, as thousands of patches go by, the weights approach the plane of components 1 and 2 (green, the cosine with that plane) and the first component alone (grey). Right, the weights of Oja&#x27;s neuron and the first two components drawn as images; the neuron looks like a negative of component 1" loading="lazy">

Within a thousand or two patches the neuron's weights fall into the plane of the first two components, and by about ten thousand they point along the first one, with a few wobbles on the way.

After 120,000 patches the weights have length 1.003, with no normalisation anywhere in the rule, and their cosine with the first principal component is 0.99. The neuron's picture is the component with its sign flipped, the same direction for a linear neuron.

The first component is a smooth gradient of brightness from the top of the patch to the bottom. The second, the same
gradient turned through 90°, is almost as strong: 15.7% of the variance against 17.7%. The two compete for the
neuron, and the first wins because it holds a little more.

Oja's neuron finds only the first component. Terence Sanger's rule from 1989 trains a row of such neurons at once,
each one subtracting what the neurons before it already explain, and the row finds the components in order
<sup class="cite">[<a href="#ref-17" id="cite-19" data-ref="17" aria-label="Reference 17: Sanger, T. D. (1989). Optimal unsupervised learning in a single-layer linear feedforward neural network. Neural Networks, 2(6), 459–473.">17</a>]</sup>. It is still local: each neuron needs its input,
its own output and the outputs of the neurons before it.

```python
K = 16
torch.manual_seed(SEED)
W_hebb = torch.randn(K, P * P, device=device) * 0.05
for k in range(6000):
    X = raw[torch.randint(0, len(raw), (128,), device=device)]
    Y = X @ W_hebb.T
    W_hebb += 0.02 / (1 + k / 1500) * (Y.T @ X - torch.tril(Y.T @ Y) @ W_hebb) / 128
match = (W_hebb * components.Vh[:K]).sum(1).abs() / W_hebb.norm(dim=1)
print("cosine of each neuron with its principal component:", match.cpu().numpy().round(2))
print("variance share of each component, %:", (share[:K] * 100).round(1))


def tiles(filters, columns, title, size=0.9):
    filters = filters.reshape(len(filters), P, P)
    rows = int(np.ceil(len(filters) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * size, rows * size + 0.6))
    for ax, f in zip(np.ravel(axes), filters):
        limit = np.abs(f).max()
        ax.imshow(f, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    for ax in np.ravel(axes):
        ax.set_axis_off()
    fig.suptitle(title, y=1.0)
    plt.show()


tiles(
    np.concatenate([W_hebb.cpu().numpy(), components.Vh[:K].cpu().numpy()]),
    K,
    "Sixteen Hebbian neurons above, the principal components below",
)
```

<pre class="tfs-printed" markdown="0"><code>cosine of each neuron with its principal component: [0.99 1.   0.99 0.99 1.   1.   0.99 0.99 1.   0.99 0.99 0.98 0.97 0.69
 0.68 1.  ]
variance share of each component, %: [17.7 15.7  6.4  5.7  4.2  3.3  3.1  2.3  2.2  2.1  2.   1.5  1.5  1.4
  1.3  1.3]</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/output-14.png" alt="Sixteen Hebbian neurons above and the principal components below. Almost all pairs agree, some with the sign flipped; only the fourteenth and the fifteenth differ" loading="lazy">

Sixteen neurons with sixteen local rules reproduce the first sixteen principal components, fourteen of them with a cosine of 0.97 or more. The fourteenth and fifteenth components carry nearly the same share of the variance, 1.4% and 1.3%, and their two neurons share the pair between them, at 0.69 and 0.68.

The components are the familiar ones of natural images: gradients first, then stripes of rising frequency, each spread over the whole patch. Sanger's network compresses its input as well as any linear code can, in the least-squares sense, which is the "optimal" in his title.

Neurons in the primary visual cortex look nothing like these. David Hubel and Torsten Wiesel found in the cat that a typical cell there responds to an edge or a bar at one place and one orientation<sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Reference 18: Hubel, D. H., &amp; Wiesel, T. N. (1959). Receptive fields of single neurones in the cat&#x27;s striate cortex. Journal of Physiology, 148, 574–591.">18</a>, <a href="#ref-19" id="cite-21" data-ref="19" aria-label="Reference 19: Hubel, D. H., &amp; Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat&#x27;s visual cortex. Journal of Physiology, 160, 106–154.">19</a>]</sup>.

In 1996 Bruno Olshausen and David Field asked what learning goal would produce such cells, and found an answer in one sentence: describe each patch well with as few active neurons as possible. Their learning algorithm *"will develop a complete family of localized, oriented, bandpass receptive fields, similar to those found in the primary visual cortex"* <sup class="cite">[<a href="#ref-20" id="cite-22" data-ref="20" aria-label="Reference 20: Olshausen, B. A., &amp; Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. Nature, 381, 607–609.">20</a>]</sup>.

The goal is a sparse code. Each patch $$x$$ is written as a sum of dictionary elements, $$x \approx \Phi a$$, and the
coefficients $$a$$ pay a price for every nonzero one:

$$\min_{a}\; \tfrac12 \lVert x - \Phi a\rVert^2 + \lambda \lVert a\rVert_1 .$$

For each batch of patches we find the sparse coefficients with ISTA, a gradient step followed by shrinking every coefficient towards zero, and then move the dictionary a little towards a better reconstruction.

That update, residual times activity, is a Hebbian product too. Following the paper, the photographs are first whitened, which flattens their spectrum so that the slow, large-scale variations stop dominating.

```python
whitened = []
for image in kodak:
    fy, fx = np.meshgrid(
        np.fft.fftfreq(image.shape[0]), np.fft.fftfreq(image.shape[1]), indexing="ij"
    )
    f = np.sqrt(fx**2 + fy**2)
    flat = np.real(
        np.fft.ifft2(np.fft.fft2(image - image.mean()) * f * np.exp(-((f / 0.4) ** 4)))
    )
    whitened.append((flat / flat.std()).astype(np.float32))
white = patches(whitened)
ATOMS, LAMBDA = 144, 0.5
torch.manual_seed(SEED)
Phi = torch.randn(P * P, ATOMS, device=device)
Phi /= Phi.norm(dim=0, keepdim=True)
for k in range(200 if SMOKE else 2000):
    x = white[torch.randint(0, len(white), (256,), device=device)]
    a = torch.zeros(256, ATOMS, device=device)
    step = 1 / torch.linalg.matrix_norm(Phi, 2) ** 2
    for _ in range(60):  # ISTA: a gradient step, then shrink towards zero
        a = a - step * (a @ Phi.T - x) @ Phi
        a = torch.sign(a) * torch.clamp(a.abs() - LAMBDA * step, min=0)
    Phi += 0.2 / (1 + k / 1000) * (x - a @ Phi.T).T @ a / 256
    Phi /= Phi.norm(dim=0, keepdim=True)
active = (a.abs() > 1e-6).float().mean().item()
residual = ((x - a @ Phi.T).pow(2).sum() / x.pow(2).sum()).item()
print(
    f"{active:.0%} of the {ATOMS} coefficients active per patch, "
    f"{residual:.1%} of the patch left unexplained"
)
tiles(
    Phi.T.cpu().numpy(),
    18,
    "A sparse code for photographs, 144 learned elements",
    size=0.62,
)
```

<pre class="tfs-printed" markdown="0"><code>17% of the 144 coefficients active per patch, 7.8% of the patch left unexplained</code></pre>

<img class="tfs-output" src="/assets/posts/cog/02/output-15.png" alt="A sparse code for photographs, with 144 learned elements. Almost every cell holds a short edge or a bar, each with its own place and tilt, and a few hold only a soft blob" loading="lazy">

With λ = 0.5, about 17% of the 144 coefficients are active for a typical patch, and the reconstruction leaves 8% of the patch unexplained. The dictionary is the result.

Almost every element is a short edge or bar, confined to one part of the patch, at one orientation, light on one side and dark on the other, the localized, oriented, bandpass receptive fields of the paper.

The algorithm knows nothing about edges; they come out of the photographs and the demand that few units describe each one. A few elements stay smooth blobs and carry the slow variations the whitening left behind.

## 11. Twenty watts

Sparse codes matter for a reason the brain can't ignore: spikes cost energy. The human brain is 2% of the body's weight and burns about 20% of its energy, around 20 W<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Reference 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

In the cortex, half of the energy spent on signalling goes to postsynaptic glutamate receptors, 21% to action potentials and 20% to keeping the resting potential<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Reference 22: Howarth, C., Gleeson, P., &amp; Attwell, D. (2012). Updated energy budgets for neural computation in the neocortex and cerebellum. Journal of Cerebral Blood Flow &amp; Metabolism, 32(7), 1222–1232.">22</a>]</sup>.

Peter Lennie estimated that the cost of a spike limits, *"possibly to fewer than 1%, the number of neurons that can be substantially active concurrently"*<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Reference 23: Lennie, P. (2003). The cost of cortical computation. Current Biology, 13(6), 493–497.">23</a>]</sup>. A dense code, with most neurons busy most of the time, is beyond the budget.

Our replacement for one neuron gives a sense of scale. Here is what it costs to run.

```python
macs_per_ms = sum(
    conv.in_channels * conv.out_channels * conv.kernel_size[0] for conv in tcn.convs
)
speed = len(test) * T_SIM / 1000 / seconds
cortex = 0.19 * 86.1e9  # neurons in the human cerebral cortex (Azevedo et al., 2009)
print(f"one neuron, one millisecond: {macs_per_ms / 1e6:.1f} million multiply-adds")
print(f"this GPU runs the network {speed:,.0f} times faster than the cell lives")
print(
    f"a cortex of {cortex / 1e9:.1f} billion such neurons: "
    f"{cortex * macs_per_ms * 1000 * 2:.1e} operations per second"
)
```

<pre class="tfs-printed" markdown="0"><code>one neuron, one millisecond: 9.2 million multiply-adds
this GPU runs the network 128 times faster than the cell lives
a cortex of 16.4 billion such neurons: 3.0e+20 operations per second</code></pre>

One millisecond of one neuron costs the network 9.2 million multiply-adds, and a T4 runs it 128 times faster than the cell lives.

Now scale up to the 16 billion neurons of the human cortex, assuming each is as complex as this layer 5 cell and no more. The bill comes to about 3 × 10²⁰ operations a second.

A T4 is rated at 65 trillion half-precision operations a second at its very best, so the cortex would need some five million of them, drawing over 300 megawatts. The cortex itself runs on about 3 of the brain's 20 watts<sup class="cite">[<a href="#ref-21" id="cite-26" data-ref="21" aria-label="Reference 21: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">21</a>]</sup>.

The comparison is rough in both directions. The network is far from the cheapest model of a neuron, and many cortical cells are simpler than a layer 5 pyramid; on the other side, a real cortex also learns while it runs.

The gap is still about eight orders of magnitude. Part of it is in how the two spend energy. The GPU pays for every multiply-add of every unit at every millisecond.

The cortex pays per spike and per active synapse, and keeps most of its neurons quiet: in Lennie's estimate, fewer than 1% are substantially active at once, while our sparse code for photographs still uses 17% of its units per patch.

## What this lesson adds to the map of the mind

The claim under test was that the units and the learning rule of artificial networks are models of the brain's
neurons and of how the brain learns.

The evidence against the claim fills most of this lesson. The point neuron has no dendrites, and the dendrites are where a cortical cell does much of its computing: NMDA spikes in single branches, the tuft and the soma detecting that their inputs coincided, an adaptation current that gives the cell a memory of its last few hundred milliseconds.

Copying one simulated cell took a network of seven layers, and the NMDA receptors are what the depth is for. Backpropagation, the rule that trained every network that imitates the cell, needs a mirrored backward pathway the cortex doesn't have.

The evidence for the claim is real and narrower. A deep enough artificial network is an excellent model of a neuron, which is why the transplant works.

Learning rules the brain could run learn real things: random feedback came within a point or two of backprop on Fashion-MNIST, and Hebbian rules found the structure of photographs. On deep networks they still fall behind, as their own authors warn.

So the status is *lacks*. The networks of today's AI are built from units far simpler than a neuron and trained by
a rule the brain couldn't run as written. The resemblance in the name "neural network" lives at the level of
networks of units; inside a single cell, the two have little in common.

<div class="callout" markdown="1">
<p class="callout-label">For philosophers</p>

The seven-layer network predicts the cell almost perfectly, and on its own it explains
little: a model can reproduce a system without saying why the system behaves as it does. The understanding in
this story came from a comparison. The authors removed one part of the cell, the NMDA receptors, and watched the
required depth collapse.
</div>

The next lesson moves from one cell to what the cortex makes of its input. To perceive, the brain combines what the
senses report with what it already expects, and visual illusions show the expectations at work.

## References

1. {:#ref-1} Beniaguev, D., Segev, I., & London, M. (2021). [Single cortical neurons as deep artificial neural networks](https://doi.org/10.1016/j.neuron.2021.07.002). *Neuron*, 109(17), 2727–2739. Preprint: [bioRxiv 613141](https://doi.org/10.1101/613141). Data: [NMDA test data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-test-data) and [NMDA train data](https://www.kaggle.com/datasets/selfishgene/single-neurons-as-deep-nets-nmda-train-data), CC BY-SA 4.0. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics*, 5(4), 115–133. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Jahr, C. E., & Stevens, C. F. (1990). [Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics](https://doi.org/10.1523/JNEUROSCI.10-09-03178.1990). *Journal of Neuroscience*, 10(9), 3178–3182. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Schiller, J., Major, G., Koester, H. J., & Schiller, Y. (2000). [NMDA spikes in basal dendrites of cortical pyramidal neurons](https://doi.org/10.1038/35005094). *Nature*, 404, 285–289. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque's 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Hay, E., Hill, S., Schürmann, F., Markram, H., & Segev, I. (2011). [Models of neocortical layer 5b pyramidal cells capturing a wide range of dendritic and perisomatic active properties](https://doi.org/10.1371/journal.pcbi.1002107). *PLoS Computational Biology*, 7(7), e1002107. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Larkum, M. E., Zhu, J. J., & Sakmann, B. (1999). [A new cellular mechanism for coupling inputs arriving at different cortical layers](https://doi.org/10.1038/18686). *Nature*, 398, 338–341. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Crick, F. (1989). [The recent excitement about neural networks](https://doi.org/10.1038/337129a0). *Nature*, 337, 129–132. <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Lillicrap, T. P., Santoro, A., Marris, L., Akerman, C. J., & Hinton, G. (2020). [Backpropagation and the brain](https://doi.org/10.1038/s41583-020-0277-3). *Nature Reviews Neuroscience*, 21, 335–346. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Lillicrap, T. P., Cownden, D., Tweed, D. B., & Akerman, C. J. (2016). [Random synaptic feedback weights support error backpropagation for deep learning](https://doi.org/10.1038/ncomms13276). *Nature Communications*, 7, 13276. <a class="ref-back" href="#cite-12" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Nøkland, A. (2016). [Direct feedback alignment provides learning in deep neural networks](https://arxiv.org/abs/1609.01596). *NeurIPS 2016*. <a class="ref-back" href="#cite-13" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Löwel, S., & Singer, W. (1992). [Selection of intrinsic horizontal connections in the visual cortex by correlated neuronal activity](https://doi.org/10.1126/science.1372754). *Science*, 255, 209–212. <a class="ref-back" href="#cite-15" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Shatz, C. J. (1992). [The developing brain](https://doi.org/10.1038/scientificamerican0992-60). *Scientific American*, 267(3), 60–67. <a class="ref-back" href="#cite-16" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} Bi, G., & Poo, M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). *Journal of Neuroscience*, 18(24), 10464–10472. <a class="ref-back" href="#cite-17" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Oja, E. (1982). [Simplified neuron model as a principal component analyzer](https://doi.org/10.1007/BF00275687). *Journal of Mathematical Biology*, 15, 267–273. <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Sanger, T. D. (1989). [Optimal unsupervised learning in a single-layer linear feedforward neural network](https://doi.org/10.1016/0893-6080%2889%2990044-0). *Neural Networks*, 2(6), 459–473. <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Hubel, D. H., & Wiesel, T. N. (1959). [Receptive fields of single neurones in the cat's striate cortex](https://doi.org/10.1113/jphysiol.1959.sp006308). *Journal of Physiology*, 148, 574–591. <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Hubel, D. H., & Wiesel, T. N. (1962). [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837). *Journal of Physiology*, 160, 106–154. <a class="ref-back" href="#cite-21" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} Olshausen, B. A., & Field, D. J. (1996). [Emergence of simple-cell receptive field properties by learning a sparse code for natural images](https://doi.org/10.1038/381607a0). *Nature*, 381, 607–609. <a class="ref-back" href="#cite-22" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} Balasubramanian, V. (2021). [Brain power](https://doi.org/10.1073/pnas.2107022118). *PNAS*, 118(32), e2107022118. <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
22. {:#ref-22} Howarth, C., Gleeson, P., & Attwell, D. (2012). [Updated energy budgets for neural computation in the neocortex and cerebellum](https://doi.org/10.1038/jcbfm.2012.35). *Journal of Cerebral Blood Flow & Metabolism*, 32(7), 1222–1232. <a class="ref-back" href="#cite-24" aria-label="Back to the text">&#8617;</a>
23. {:#ref-23} Lennie, P. (2003). [The cost of cortical computation](https://doi.org/10.1016/S0960-9822%2803%2900135-0). *Current Biology*, 13(6), 493–497. <a class="ref-back" href="#cite-25" aria-label="Back to the text">&#8617;</a>
24. {:#ref-24} Allen Institute for Brain Science (2015). Allen Cell Types Database, human morphology and electrophysiology. [celltypes.brain-map.org](https://celltypes.brain-map.org/data). Cell shown: [specimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210). Image credit for the figures built from it: Allen Institute.
25. {:#ref-25} Berg, J., Sorensen, S. A., Ting, J. T., et al. (2021). [Human neocortical expansion involves glutamatergic neuron diversification](https://doi.org/10.1038/s41586-021-03813-8). *Nature*, 598, 151–158.
26. {:#ref-26} Rosenblatt, F. (1958). [The perceptron: a probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386–408.
27. {:#ref-27} Major, G., Larkum, M. E., & Schiller, J. (2013). [Active properties of neocortical pyramidal neuron dendrites](https://doi.org/10.1146/annurev-neuro-062111-150343). *Annual Review of Neuroscience*, 36, 1–24.
28. {:#ref-28} Lapicque, L. (1907). Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635.
29. {:#ref-29} Gerstner, W., Kistler, W. M., Naud, R., & Paninski, L. (2014). [*Neuronal Dynamics*](https://neuronaldynamics.epfl.ch/online/). Cambridge University Press.
30. {:#ref-30} Grossberg, S. (1987). [Competitive learning: from interactive activation to adaptive resonance](https://doi.org/10.1111/j.1551-6708.1987.tb00862.x). *Cognitive Science*, 11(1), 23–63.
31. {:#ref-31} Xiao, H., Rasul, K., & Vollgraf, R. (2017). [Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms](https://arxiv.org/abs/1708.07747). *arXiv*.
32. {:#ref-32} Hebb, D. O. (1949). *The Organization of Behavior: A Neuropsychological Theory*. Wiley.
33. {:#ref-33} Azevedo, F. A. C., Carvalho, L. R. B., Grinberg, L. T., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology*, 513(5), 532–541.
{: .tfs-refs}

The figures and plots built from the simulations of Beniaguev et al. (the hero figure, the cell in section 1, the cover and the outputs of sections 4 to 8) are adapted from their CC BY-SA 4.0 data and shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The plots of sections 2 and 3 show data of the Allen Cell Types Database; image credit, Allen Institute.





{% endraw %}
