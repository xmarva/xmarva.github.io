---
layout: post
title: "Perception as Bayesian inference, from optical illusions to hallucinations"
date: 2026-12-23 09:03:00
description: "The Bayesian brain in Python: why optical illusions work, what the dress shows about priors, and how a predictive coding network starts to hallucinate."
tags: [cognitive-science, bayesian-brain, perception, optical-illusions, predictive-coding, hallucinations, psychophysics, vision-language-models]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/03/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/03/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Computational Cognitive Science</strong> · lesson 3 of 21 · <a href="/teaching/computational-cognitive-science/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-03-the-bayesian-brain">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c03_bayesian_brain.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">code on GitHub</a></p>

On 26 February 2015 a photograph of a striped dress split the internet. Some people saw it white and gold, others blue and black, and each side found the other baffling. The pixels were the same for everyone.

When Rosa Lafer-Sousa, Katherine Hermann and Bevil Conway asked 1,401 people what they saw, 57% said blue and black, 30% white and gold, 11% blue and brown<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Lafer-Sousa, R., Hermann, K. L., &amp; Conway, B. R. (2015). Striking individual differences in color perception uncovered by &#x27;the dress&#x27; photograph. Current Biology, 25(13), R545–R546. Data: rlaferso/-TheDress, MIT.">1</a>]</sup>. The photograph itself is [on Wikipedia](https://en.wikipedia.org/wiki/The_dress); it belongs to Cecilia Bleasdale, so this lesson links to it and works with the survey.

The split has a simple explanation. A photo gives the colour of the light reflected by the dress, which is the colour of the fabric times the colour of the light falling on it, and this photo gives almost no clue about the light.

To see the fabric, the brain has to divide the light out, and it has to guess what the light was. Guess a bluish daylight in shade, and the dress turns white and gold. Guess a warm indoor lamp, and it turns blue and black.

Hermann von Helmholtz described perception this way in the 1860s, as *"unconscious conclusions"* about the causes of what reaches the eye. Today the idea has a name, the **Bayesian brain**, and a formula: what we see is what we expected, corrected by what the senses report, each weighted by how reliable it is.

Optical illusions are the cases where good expectations meet unusual images. Hallucinations, on one well-supported account, are what happens when the expectations win too easily.

This lesson tests that idea on six sets of real data from people, from the dress survey to 447 people who heard tones
that were never played, and builds a network that hallucinates digits on demand.

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

Perception combines what the brain expects with what the senses report, each weighted by its reliability. With a hint about the light, nine people in ten see the dress in the colours that light implies; short glimpses pull estimates towards the expected mean; a prior for slow motion can be read out of speed judgments.

The plain model fails on orientation until the prior also shapes how the eye measures. People who expect a tone hear one in silence, and a predictive coding network built from scratch starts seeing digits in noise when its expectations get too strong. A vision language model has illusions of its own, unlike ours.

<div class="stats">
<div class="stat"><span class="stat-value">88.5%</span><span class="stat-label">see the dress white and gold once the scene shows a cool light, against 35% in the original photo</span></div>
<div class="stat"><span class="stat-value">+0.92</span><span class="stat-label">correlation of human orientation biases with an efficient-coding Bayesian observer, against −0.90 for the plain one</span></div>
<div class="stat"><span class="stat-value">14.6%</span><span class="stat-label">of silent trials on which 447 people heard a tone they had learned to expect</span></div>
</div>

</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/hero-light.png" width="760" alt="Perception as a weighted guess, in two panels. In each, a violet curve is the prior, what the brain expects before looking; an amber curve is the likelihood, what the senses report; and a rose curve is the posterior, what the person sees, their product. On the left the evidence is weak, a wide amber curve, and the percept lands close to the expectation. On the right the evidence is sharp, and the percept follows the senses. The weight of each source is its precision, one over its variance" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/hero-dark.png" width="760" alt="Perception as a weighted guess, in two panels. In each, a violet curve is the prior, what the brain expects before looking; an amber curve is the likelihood, what the senses report; and a rose curve is the posterior, what the person sees, their product. On the left the evidence is weak, a wide amber curve, and the percept lands close to the expectation. On the right the evidence is sharp, and the percept follows the senses. The weight of each source is its precision, one over its variance" loading="lazy">

**What you'll do**

1. Reanalyse the dress survey: the colours people matched, the light they assumed, and what a hint about the light
   does to the percept.
2. Fit a Bayesian observer to 71,000 estimates of the number of dots, and see where it holds and where it fails.
3. Recover the brain's prior for slow motion from Stocker and Simoncelli's speed judgments.
4. Combine two senses the way Ernst and Banks found people do.
5. Measure the prior for orientations in photographs, and find out why the plain Bayesian observer gets human
   orientation errors backwards.
6. Put the same optical illusions to people and to a vision language model.
7. Count the tones 447 people heard when none was played, and build a predictive coding network that sees digits in
   noise once its expectations are strong enough.

**What you need**: a GPU for the last two parts. On Kaggle, *Settings → Accelerator → GPU*; on Colab, *Runtime → Change runtime type → T4 GPU*.

All data are downloaded by the notebook from their original sources, about 300 MB, and the vision language model adds about 5 GB from the Hugging Face Hub. The run takes about 12 minutes on a T4.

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
import importlib.util
import subprocess
import sys
import time
import urllib.request
import warnings

for package, spec in [
    ("pyreadr", "pyreadr"),
    ("openpyxl", "openpyxl"),
    ("pyllusion", "pyllusion==1.2"),
]:
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])

import PIL.Image

PIL.Image.ANTIALIAS = (
    PIL.Image.LANCZOS
)  # Pyllusion 1.2, the version of the human study, predates Pillow 10
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyllusion
import pyreadr
import torch
import torch.nn.functional as F
from IPython.display import display
from PIL import Image
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

warnings.filterwarnings(
    "ignore", module="openpyxl"
)  # the dress spreadsheets have harmless extensions
warnings.filterwarnings(
    "ignore", category=FutureWarning
)  # library deprecations, not the lesson
SMOKE = env.smoke()  # a quick check runs the lesson on a slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
DATA = WORK_DIR / "c03"
DATA.mkdir(parents=True, exist_ok=True)


def fetch(url, name, attempts=5):
    """Download a file once into the lesson's folder; servers drop connections at times."""
    path = DATA / name
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Seeing is inference

Helmholtz's rule fits in one sentence of his *Treatise on Physiological Optics*: we always see *"such objects … as would have to be there in order to produce the same impression on the nervous mechanism, the eyes being used under ordinary normal conditions."*

One of his demonstrations takes two seconds. Close one eye and press gently on the outer corner of the other, through the eyelid. You'll see a patch of light *"in the direction of the bridge of the nose"*, on the opposite side from your finger ([Helmholtz, 1925](https://archive.org/details/helmholtzstreati0003jame), pp. 2–3).

Pressure excites the receptors at the edge of the retina, and under ordinary conditions only light from the far side of the visual field reaches them, so that is where the brain puts the light. The illusion is the correct answer to the usual question.

Bayes' rule turns the idea into arithmetic. Call the thing in the world $$s$$ (the height of a bar, the speed of a car,
the colour of a dress) and what the senses deliver $$m$$. The brain wants $$p(s \mid m)$$, how likely each state of the
world is given the measurement:

$$p(s \mid m) \;\propto\; p(m \mid s)\,p(s).$$

The **likelihood** $$p(m \mid s)$$ says how the senses respond to each possible world, noise included. The **prior**
$$p(s)$$ says how common each world is. Their product, the **posterior**, is what perception reports. When both are
Gaussian, with the prior centred on $$\mu_p$$ with spread $$\sigma_p$$ and the measurement $$m$$ with noise $$\sigma_m$$, the
posterior mean is a weighted average:

$$\hat s = w\,m + (1 - w)\,\mu_p, \qquad w = \frac{1/\sigma_m^2}{1/\sigma_m^2 + 1/\sigma_p^2}.$$

Each source counts in proportion to its **precision**, one over its variance. Sharp evidence wins; vague evidence
defers to expectation. Every experiment in this lesson is a test of that weighting.

```python
for name, sigma_m in [("weak evidence", 2.4), ("strong evidence", 0.6)]:
    mu_p, sigma_p, m = 0.0, 1.0, 3.0  # the prior expects 0, the senses report 3
    w = (1 / sigma_m**2) / (1 / sigma_m**2 + 1 / sigma_p**2)
    print(f"{name:16} weight on the senses {w:.2f}, percept {w * m + (1 - w) * mu_p:.2f}")
```

<pre class="tfs-printed" markdown="0"><code>weak evidence    weight on the senses 0.15, percept 0.44
strong evidence  weight on the senses 0.74, percept 2.21</code></pre>

## 2. The dress in numbers

Lafer-Sousa and Conway published their raw survey with an MIT licence. We take the 1,074 people they recruited online through Amazon Mechanical Turk.

Each of them described the dress in their own words, picked the colours of four regions of the photo with a colour picker while looking at it, and rated the light falling on the dress from 1 (cool) to 5 (warm).

They also saw two edited versions of the photo, with the dress placed in a scene lit by a cool, bluish light or a warm, yellowish one.

```python
DRESS = "https://raw.githubusercontent.com/rlaferso/-TheDress/master/RAW%20DATA/"
orders = [("TURK_MAIN_DATA_orderA.xlsx", "all data"), ("TURK_MAIN_DATA_orderB.xlsx", "all")]
dress = pd.concat(
    [pd.read_excel(fetch(DRESS + name, name), sheet_name=sheet) for name, sheet in orders],
    ignore_index=True,
)
PERCEPTS = {1: "blue/black", 2: "white/gold", 3: "blue/brown", 4: "other"}
dress["percept"] = dress["NEUTRAL_ASSIGNMENT"].map(PERCEPTS)
shares = dress["percept"].value_counts()
table(pd.DataFrame({"people": shares, "share, %": (100 * shares / len(dress)).round(1)}))
light = dress.groupby("percept")["Answer.lightTempDress_N"].agg(["mean", "count"]).round(2)
table(
    light.rename(
        columns={"mean": "light on the dress, 1 cool to 5 warm", "count": "people"}
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">light on the dress, 1 cool to 5 warm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">people</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">593</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">121</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">338</td></tr></tbody></table></div>

In this sample 55% saw blue and black, 31% white and gold and 11% blue and brown, close to the full study's shares. The light ratings already separate the two big groups.

People who saw white and gold rated the light on the dress cooler, 2.33 on the five-point scale, against 2.87 for blue and black. Those two numbers carry the Bayesian reading: assume a bluish light, divide the blue out, and the fabric turns white and gold.

Which side is the majority depends on who you ask. Among 13,417 readers of Pascal Wallisch's online survey, 56–59% saw
white and gold, and the strongest predictor of the percept was whether people believed the dress was in shadow, which
means lit by bluish skylight<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Wallisch, P. (2017). Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain. Journal of Vision, 17(4), 5.">2</a>]</sup>.

The colour matches show what each group saw. Each person matched four regions; we take the median colour of each
region for the two big groups.

```python
def hex_to_rgb(code):
    code = str(code).strip().lstrip("#")
    if len(code) != 6:
        return [np.nan] * 3
    try:
        return [int(code[i : i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return [np.nan] * 3


fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
swatches = {}
for ax, group in zip(axes, ["blue/black", "white/gold"]):
    rows = dress[dress["percept"] == group]
    swatch = np.zeros((1, 4, 3))
    for k, region in enumerate("BCAD"):
        rgb = np.array(
            [hex_to_rgb(c) for c in rows[f"Answer.pickedColorName{region}_N"]], float
        )
        swatch[0, k] = np.nanmedian(rgb, 0) / 255
    swatches[group] = swatch[0]
    ax.imshow(swatch, aspect="auto")
    ax.set_xticks(range(4), ["body", "body", "lace", "lace"])
    ax.set_yticks([])
    ax.set_title(f"matched by people who saw {group}")
    ax.grid(False)
plt.tight_layout()
plt.show()
ratio = swatches["white/gold"] / swatches["blue/black"]  # red, green, blue
print("white/gold matches divided by blue/black ones, red green blue:")
print(f"  body {ratio[:2].mean(0).round(2)}, lace {ratio[2:].mean(0).round(2)}")
```

<img class="tfs-output" src="/assets/posts/cog/03/output-01.png" alt="The same pixels, two sets of colours. Left, what people who saw the dress as blue and black picked: two strong blues for the fabric and two dark tones for the lace, a brown and an almost grey one. Right, what people who saw it as white and gold picked: two lilac-tinted whites for the fabric and two ochres for the lace" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>white/gold matches divided by blue/black ones, red green blue:
  body [1.79 1.55 1.1 ], lace [2.2  1.89 1.22]</code></pre>

Looking at the same pixels, the two groups picked different colours. Blue-and-black viewers matched the body with a saturated blue and the lace with a dark brown. White-and-gold viewers matched the body with a pale, slightly lilac white and the lace with ochre.

Divided channel by channel, the white-and-gold matches are lighter everywhere, and least of all in the blue channel, as if a blue cast had been taken out of the picture.

If the percept depends on a guess about the light, a hint about the light should move it. That is what the two edited
photos do. The free descriptions were classified by the researchers only for the original photo, so we classify all
three with a keyword rule and check the rule against the researchers' labels first.

```python
def classify(text):
    text = str(text).lower()
    white_gold = "white" in text or "gold" in text
    blue_black = "blue" in text and ("black" in text or "brown" in text)
    if white_gold and not blue_black:
        return "white/gold"
    if blue_black and not white_gold:
        return "blue/black"
    return "other"


def described(version):
    words = (
        dress[f"Answer.description1_{version}"].astype(str)
        + " "
        + dress[f"Answer.description2_{version}"].astype(str)
    )
    return words.map(classify)


both = dress["percept"].isin(["blue/black", "white/gold"])
agree = (described("N")[both] == dress.loc[both, "percept"]).mean()
print(
    f"the keyword rule agrees with the researchers on {agree:.1%} "
    "of the original descriptions"
)
table(
    pd.DataFrame(
        {
            version: described(code).value_counts(normalize=True).mul(100).round(1)
            for version, code in [
                ("original photo", "N"),
                ("cool light in the scene", "B"),
                ("warm light in the scene", "Y"),
            ]
        }
    ).T
)
```

<pre class="tfs-printed" markdown="0"><code>the keyword rule agrees with the researchers on 98.6% of the original descriptions</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">blue/black</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">other</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">white/gold</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.40</td></tr></tbody></table></div>

The rule agrees with the researchers on 98.6% of the original descriptions, good enough to use on the edited photos. There the light decides the dress. With a cool light in the scene, 88.5% of the same people see white and gold; with a warm light, 88.6% see blue and black.

Nothing about the dress changed between the versions, only the evidence about the light, and with it the work the prior has to do. The original photo gives no such evidence, so the guess is left to each person's expectations, and the crowd splits.

<div class="callout" markdown="1">
<p class="callout-label">For psychologists</p>

The keyword rule is crude: it counts a description as white/gold if it mentions white or
gold and no blue with black or brown. Its 98.6% agreement on the original photo is the check that it is good
enough here; on a subtler question you'd code the free text by hand, as the authors did.
</div>

## 3. Weak evidence leans on the prior

The pull towards expectation is old news in psychology. In 1910 Harry Hollingworth noted that judgments of *"time, weight, force, brightness, extent of movement, length, area, size of angles, have all shown the same tendency to gravitate toward a mean magnitude"*<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Hollingworth, H. L. (1910). The central tendency of judgment. Journal of Philosophy, Psychology and Scientific Methods, 7(17), 461–469.">3</a>]</sup>.

A century later Mehrdad Jazayeri and Michael Shadlen showed that a Bayesian observer accounts for this pull in the timing of intervals, bias and variability together<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Jazayeri, M., &amp; Shadlen, M. N. (2010). Temporal context calibrates interval timing. Nature Neuroscience, 13(8), 1020–1026.">4</a>]</sup>.

The Bayesian claim is quantitative: the weight on expectation should rise as the evidence gets worse. Yang Xiang, Thomas Graeber, Benjamin Enke and Samuel Gershman tested it on 300 people who estimated the number of dots on a screen, 240 times each<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Xiang, Y., Graeber, T., Enke, B., &amp; Gershman, S. J. (2021). Confidence and central tendency in perceptual judgment. Attention, Perception, &amp; Psychophysics, 83(7), 3024–3034.">5</a>]</sup>.

Their design builds the prior in. Each block of 40 trials had its own average number of dots, between 30 and 50, and the participants were told it at the start of the block; the arrays in the block varied within ±15 of that average.

Each array stayed on screen for either 100 ms or 2,000 ms, mixed at random. The data are in the Confidence Database under CC0<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). The Confidence Database. Nature Human Behaviour, 4, 317–325. Data: OSF s46pr, CC0.">6</a>]</sup>.

```python
dots = pd.read_csv(fetch("https://osf.io/download/u6vbe/", "data_Xiang_2021.csv"))
dots = dots[
    (dots["Response"] >= 0) & (dots["Response"] <= 150)
].copy()  # a few typed answers are impossible
dots["offset"] = (
    dots["Stimulus"] - dots["AveStim"]
)  # how far the array was from the block's announced mean
dots["answer"] = dots["Response"] - dots["AveStim"]
print(f"{dots['Subj_idx'].nunique()} people, {len(dots):,} estimates")
SIGMA_PRIOR = dots["offset"].std()  # the spread of the arrays around the announced mean
print(f"prior spread {SIGMA_PRIOR:.2f} dots")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for duration, colour in [(100, COLORS["data"]), (2000, COLORS["dec"])]:
    g = dots[dots["Duration"] == duration]
    means = g.groupby("offset")["answer"].mean()
    slope, intercept = np.polyfit(g["offset"], g["answer"], 1)
    ax.plot(means.index, means.values, "o", color=colour, ms=4)
    ax.plot(
        [-15, 15],
        [intercept - 15 * slope, intercept + 15 * slope],
        color=colour,
        label=f"{duration} ms on screen, slope {slope:.2f}",
    )
ax.plot([-15, 15], [-15, 15], color=COLORS["line"], ls="--", label="perfect estimates")
ax.axhline(0, color=COLORS["att"], lw=0.8)
ax.set_xlabel("dots shown, relative to the block's mean")
ax.set_ylabel("dots reported, relative to the mean")
ax.legend()
ax.set_title("Short glimpses are pulled harder towards the mean")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>300 people, 71,384 estimates
prior spread 8.94 dots</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/output-02.png" alt="Short glimpses are pulled harder towards the mean" loading="lazy">

Both lines are flatter than the diagonal, so on average the estimates are pulled towards the announced mean, and the pull is much stronger for the 100 ms glimpse: a slope of 0.53, against 0.74 for two seconds.

With a slope of 0.53, ten more dots on the screen add only about 5 to the answer. Both lines also sit a little below zero. People underestimate numbers, more so at a glance.

A Bayesian observer makes a sharper prediction than "more pull when the view is short". The slope is the weight $$w$$, and $$w$$ fixes the noise of the measurement, $$\sigma_m = \sigma_p\sqrt{(1-w)/w}$$.

That noise in turn fixes how much the answers should scatter around the line: $$w\,\sigma_m$$. We can fit $$w$$ for every person and both durations and check the scatter it implies against the scatter they produced.

```python
rows = []
for (person, duration), g in dots.groupby(["Subj_idx", "Duration"]):
    w, c = np.polyfit(g["offset"], g["answer"], 1)
    residual = g["answer"] - (w * g["offset"] + c)
    rows.append({"person": person, "duration": duration, "w": w, "scatter": residual.std()})
fits = pd.DataFrame(rows)
fits = fits[
    (fits["w"] > 0.02) & (fits["w"] < 1)
].copy()  # weights outside (0, 1) have no Bayesian reading
fits["noise"] = SIGMA_PRIOR * np.sqrt((1 - fits["w"]) / fits["w"])
fits["predicted scatter"] = fits["w"] * fits["noise"]
table(
    fits.groupby("duration")[["w", "noise", "predicted scatter", "scatter"]]
    .median()
    .round(2)
)
paired = fits.pivot(index="person", columns="duration", values="w").dropna()
print(
    f"{(paired[100] < paired[2000]).mean():.0%} of {len(paired)} people "
    "lean harder on the mean at 100 ms"
)
for duration, g in fits.groupby("duration"):
    rho = spearmanr(g["w"], g["scatter"]).correlation
    print(
        f"{duration} ms: correlation between a person's weight and their scatter {rho:+.2f}"
    )
```

<pre class="tfs-printed" markdown="0"><code>93% of 274 people lean harder on the mean at 100 ms
100 ms: correlation between a person&#x27;s weight and their scatter +0.11
2000 ms: correlation between a person&#x27;s weight and their scatter +0.19</code></pre>

The direction holds person by person. Of the 274 people with usable fits at both durations, 93% lean harder on the mean when the view is short. The arithmetic holds less well.

At 100 ms the median weight of 0.52 implies a measurement noise of 8.7 dots and a scatter of 4.4 dots around the line, but the real scatter is 6.3. At 2,000 ms the theory says 4.0, the data 5.6. People are noisier than their pull towards the mean predicts, as they would be if some of the noise were added after the inference, in the act of typing a number.

The individual test fails. A Bayesian observer who is noisier should lean on the mean more, so across people the weight and the scatter should be negatively correlated, at least among those who trust their eyes more than the announced mean, and with two seconds to look most people do. They are slightly positively correlated, +0.11 and +0.19.

The observer describes the average person well and tells us little about who leans on the prior most. Xiang and colleagues found a better individual signal in the data: people's own confidence, collected on every trial, tracked how strongly they regressed to the mean.

## 4. A prior for slow motion

Speed is a cleaner case. Nobody announces the prior, so it has to come from a lifetime of seeing things move.

Yair Weiss, Eero Simoncelli and Edward Adelson proposed in 2002 that the visual system assumes *"slower motions are more likely to occur than faster ones"*, and showed that this one assumption explains a long list of motion illusions <sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Weiss, Y., Simoncelli, E. P., &amp; Adelson, E. H. (2002). Motion illusions as optimal percepts. Nature Neuroscience, 5(6), 598–604.">7</a>]</sup>.

Its best-known prediction is that a faint, low-contrast pattern looks slower than a bright one moving at the same speed: weak evidence, more weight on the slow prior. Peter Thompson had measured exactly that in 1982, for slow drifts ([Thompson, 1982](https://doi.org/10.1016/0042-6989(82)90153-5)).

Alan Stocker and Eero Simoncelli then turned the argument around and measured the prior itself from behaviour <sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Stocker, A. A., &amp; Simoncelli, E. P. (2006). Noise characteristics and prior expectations in human visual speed perception. Nature Neuroscience, 9(4), 578–585.">8</a>]</sup>. Five people watched two drifting patterns side by side, a reference and a test at different contrasts, and said which moved faster, 24,480 times in all.

The Stocker lab put the raw trials on GitHub with a later paper<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Reference 9: Zhang, L.-Q., &amp; Stocker, A. A. (2022). Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT. Journal of Neuroscience, 42(14), 2951–2962. Data: cpc-lab-stocker/SpeedPrior2021.">9</a>]</sup>; the repository has no licence, so the notebook downloads the files and keeps them to itself.

```python
STOCKER = "https://raw.githubusercontent.com/cpc-lab-stocker/Speed_Prior_2021/main"
SPEED = STOCKER + "/behavior/NN2006/"


def speed_trials(subject):
    mat = loadmat(fetch(SPEED + f"SUB{subject}.mat", f"speed_SUB{subject}.mat"))
    m = np.asarray(mat[[k for k in mat if not k.startswith("__")][0]], float)
    m = m if m.shape[0] == 11 else m.T
    t = pd.DataFrame(
        {"v_ref": m[0], "c_ref": m[1], "v_test": m[2], "c_test": m[3], "faster": m[8]}
    )
    return t[(t["v_ref"] > 0) & (t["v_test"] > 0) & np.isfinite(t).all(1)].reset_index(
        drop=True
    )


SUBJECTS = [
    1,
    2,
    4,
    5,
]  # subject 3 ran only two contrasts and is left out, as in Zhang and Stocker
speed = {s: speed_trials(s) for s in SUBJECTS}
print({s: len(t) for s, t in speed.items()}, "trials")
t = speed[1]
near = t[(t["c_ref"] == 0.5) & (np.abs(np.log(t["v_test"] / t["v_ref"])) < 0.15)]
table(
    near.groupby("c_test")["faster"]
    .mean()
    .rename("share 'test looked faster'")
    .to_frame()
    .round(3)
)
```

<pre class="tfs-printed" markdown="0"><code>{1: 5760, 2: 5759, 4: 5760, 5: 6240} trials</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share &#x27;test looked faster&#x27;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.44</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.48</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td></tr></tbody></table></div>

The effect is visible before any model. For the first person, with the reference at contrast 0.5 and a test at about
the same speed, the test was called faster 39% of the time at the lowest test contrast and 51% at the highest. A faint
test looks slower.

The observer model works in log speed, where the noise of the visual system is roughly constant. A pattern at contrast
$$c$$ gives a noisy measurement with spread $$\sigma(c)$$, lower contrast meaning more noise. Near a reference speed the
log of the prior is close to a straight line with slope $$a$$; for a slow-motion prior $$a < 0$$. The posterior then
shifts each estimate by $$a\,\sigma(c)^2$$, so the noisier pattern is pulled further towards slow. The chance that the
test looks faster is

$$P(\text{faster}) = \Phi\!\left(\frac{\log v_t - \log v_r + a\,(\sigma_t^2 - \sigma_r^2)}{\sqrt{\sigma_t^2 + \sigma_r^2}}\right).$$

We fit one noise level per contrast and one prior slope per reference speed, for each person, by maximum likelihood,
and then integrate the slopes back into the prior.

```python
def fit_speed(t):
    refs, contrasts = np.unique(t["v_ref"]), np.unique(np.r_[t["c_ref"], t["c_test"]])
    i_ref = np.searchsorted(refs, t["v_ref"])
    i_cr, i_ct = (
        np.searchsorted(contrasts, t["c_ref"]),
        np.searchsorted(contrasts, t["c_test"]),
    )
    shift = np.log(t["v_test"].to_numpy()) - np.log(t["v_ref"].to_numpy())
    faster = t["faster"].to_numpy()

    def nll(p):
        sigma, slope = np.exp(p[: len(contrasts)]), p[len(contrasts) :]
        st, sr = sigma[i_ct], sigma[i_cr]
        prob = norm.cdf((shift + slope[i_ref] * (st**2 - sr**2)) / np.sqrt(st**2 + sr**2))
        prob = np.clip(prob, 1e-4, 1 - 1e-4)
        return -(faster * np.log(prob) + (1 - faster) * np.log(1 - prob)).sum()

    start = np.r_[np.full(len(contrasts), np.log(0.3)), np.full(len(refs), -1.0)]
    p = minimize(nll, start, method="L-BFGS-B").x
    return refs, contrasts, np.exp(p[: len(contrasts)]), p[len(contrasts) :]


speed_fits = {s: fit_speed(t) for s, t in speed.items()}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for s, (refs, contrasts, sigma, slope) in speed_fits.items():
    axes[0].plot(contrasts, sigma, "o-", label=f"person {s}")
    log_v = np.log(refs)
    log_prior = np.concatenate(
        [[0], np.cumsum(np.diff(log_v) * (slope[1:] + slope[:-1]) / 2)]
    )
    axes[1].plot(refs, log_prior - log_prior.max(), "o-", label=f"person {s}")
axes[0].set_xscale("log")
axes[0].set_xlabel("contrast")
axes[0].set_ylabel("noise in log speed")
axes[0].set_title("Fainter patterns give noisier measurements")
axes[1].set_xscale("log")
axes[1].set_xlabel("speed, degrees per second")
axes[1].set_ylabel("log prior, relative")
axes[1].set_title("The prior recovered from the judgments")
axes[1].legend()
plt.tight_layout()
plt.show()
table(
    pd.DataFrame(
        {
            f"person {s}": pd.Series(slope, index=refs)
            for s, (refs, _, _, slope) in speed_fits.items()
        }
    )
    .rename_axis("reference speed")
    .round(2)
)
```

<img class="tfs-output" src="/assets/posts/cog/03/output-03.png" alt="The fainter the pattern, the noisier the measurement. Left, the noise in the logarithm of speed against contrast, one curve per person; all of them fall, and person 4&#x27;s climbs back a little at high contrast. Right, the logarithm of the recovered prior against speed, which falls for all four people" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">person 5</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-6.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.61</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-10.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-5.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-9.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-7.33</td></tr></tbody></table></div>

The fitted noise falls with contrast for all four people, with a slight rise at the end for one of them: a faint pattern is measured less precisely. The prior's slopes are negative at nearly every speed, so the recovered prior falls as speed rises, and slow motion is what the visual system expects.

For three of the four people the slope is steepest at the lowest speeds and flattens as speed grows, a prior with heavier tails than a Gaussian, as Stocker and Simoncelli reported; the fourth keeps steepening almost to the end.

This is the textbook account of why fog is dangerous: low contrast, slower-looking motion, drivers who speed up without noticing<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Reference 10: Snowden, R. J., Stimpson, N., &amp; Ruddle, R. A. (1998). Speed perception fogs up as visibility drops. Nature, 392, 450.">10</a>]</sup>. The road turned out to be more interesting.

Paolo Pretto and colleagues put drivers in a simulator and found the textbook effect only when contrast fell equally at every distance, as through a fogged-up windscreen: drivers then went 101 km/h, against 85 in clear weather.

In realistic fog, where contrast falls with distance, the world looked faster, and they slowed to 71 km/h<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Reference 11: Pretto, P., Bresciani, J.-P., Rainer, G., &amp; Bülthoff, H. H. (2012). Foggy perception slows us down. eLife, 1, e00031.">11</a>]</sup>. The prior was the same in both; what changed was the shape of the evidence.

## 5. Two senses, one estimate

The same weighting works across the senses. In 2002 Marc Ernst and Martin Banks had people judge the height of a raised bar that they saw in a stereo display and felt with their thumb and finger through force-feedback robots <sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Reference 12: Ernst, M. O., &amp; Banks, M. S. (2002). Humans integrate visual and haptic information in a statistically optimal fashion. Nature, 415, 429–433.">12</a>]</sup>.

The trick was a conflict nobody noticed: the bar seen and the bar felt differed by up to 6 mm. To vary the reliability of vision, they added depth noise to the display, from 0% to 200% of the bar's 3 cm step.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/cue-light.png" width="760" alt="Combining vision and touch, after Ernst and Banks (2002). Vision reports the height of a bar with some noise, touch with more noise, and the brain&#x27;s estimate is their average weighted by precision. The combined estimate lies between the two, closer to the more reliable sense, and its spread is narrower than either sense alone" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/cue-dark.png" width="760" alt="Combining vision and touch, after Ernst and Banks (2002). Vision reports the height of a bar with some noise, touch with more noise, and the brain&#x27;s estimate is their average weighted by precision. The combined estimate lies between the two, closer to the more reliable sense, and its spread is narrower than either sense alone" loading="lazy">

Their raw data aren't public, but their thresholds are in the paper, and they are enough to compute the prediction the
experiment tested. Touch had a discrimination threshold of about 0.085 times the bar's height of 55 mm. Vision went
from 0.04 times the height without noise to 0.2 times at 200% noise. Thresholds are proportional to the noise
$$\sigma$$, so the weights follow directly.

```python
height = 55.0
touch = 0.085 * height
vision = np.linspace(0.04, 0.2, 4) * height  # the four noise levels, 0% to 200%
weight_vision = (1 / vision**2) / (1 / vision**2 + 1 / touch**2)
combined = np.sqrt(1 / (1 / vision**2 + 1 / touch**2))
table(
    pd.DataFrame(
        {
            "visual noise, %": [0, 67, 133, 200],
            "vision, mm": vision.round(1),
            "touch, mm": round(touch, 1),
            "weight on vision": weight_vision.round(2),
            "both senses, mm": combined.round(1),
        }
    )
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">visual noise, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vision, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">touch, mm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">weight on vision</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">both senses, mm</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">133</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.30</td></tr></tbody></table></div>

With clean vision, an optimal observer gives vision 82% of the weight. At 200% noise it gives vision only 15%, and touch takes over.

The combined estimate is always at least as sharp as the better sense alone, and the gain is largest where the senses are about equally good: at 67% noise, two senses bring the threshold from about 5 mm to 3.5. Ernst and Banks measured exactly this pattern.

As the noise rose, the weight their observers gave vision fell, and the thresholds with both senses sat close to these predictions. There were four observers, and none of them noticed that what they saw and what they felt disagreed.

## 6. Priors from the world, and a twist

Where would the brain get its priors? The obvious answer is from the statistics of the world it lives in. Take orientation.

Photographs, of cities and of forests alike, contain more vertical and horizontal edges than oblique ones, and Ahna Girshick, Michael Landy and Eero Simoncelli showed that people's orientation judgments carry a prior that matches the orientation statistics of photographs<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Reference 13: Girshick, A. R., Landy, M. S., &amp; Simoncelli, E. P. (2011). Cardinal rules: visual orientation perception reflects knowledge of environmental statistics. Nature Neuroscience, 14(7), 926–932.">13</a>]</sup>.

We can measure that statistic ourselves on the 24 Kodak test photographs, which the page hosting them describes as released by Kodak for unrestricted use.

```python
kodak = []
for n in range(1, 4 if SMOKE else 25):
    image = Image.open(
        fetch(f"https://r0k.us/graphics/kodak/kodak/kodim{n:02d}.png", f"kodim{n:02d}.png")
    )
    kodak.append(np.asarray(image.convert("L"), float) / 255)
counts = np.zeros(180)
for image in kodak:
    smooth = ndimage.gaussian_filter(image, 1.0)
    gx, gy = ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0)
    strength = np.hypot(gx, gy)
    angle = (
        np.degrees(np.arctan2(gy, gx)) + 90
    ) % 180  # the edge runs perpendicular to the gradient
    strong = strength > np.quantile(strength, 0.9)
    counts += np.histogram(
        angle[strong], bins=180, range=(0, 180), weights=strength[strong]
    )[0]
prior = ndimage.gaussian_filter1d(counts / counts.sum(), 4, mode="wrap")
prior /= prior.sum()
theta = np.arange(180) + 0.5
cardinal = np.abs(((theta + 45) % 90) - 45) < 10
print(
    f"{prior[cardinal].sum():.1%} of edge energy within 10° of vertical or horizontal, "
    "against "
    f"{cardinal.mean():.1%} if all orientations were equal"
)
```

<pre class="tfs-printed" markdown="0"><code>43.3% of edge energy within 10° of vertical or horizontal, against 22.2% if all orientations were equal</code></pre>

A plain Bayesian observer with this prior and noisy measurements should pull every orientation towards the nearest cardinal one, the way the dots were pulled to their mean. Human data say otherwise.

When people see a single bar and reproduce its orientation, their errors push *away* from vertical and horizontal<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Reference 14: Taylor, R., &amp; Bays, P. M. (2018). Efficient coding in visual working memory accounts for stimulus-specific variations in recall. Journal of Neuroscience, 38(32), 7132–7142. Data: OSF 2ghms, GPL-3.0.">14</a>]</sup>. We use the data of Bays (2014), which Taylor and Bays shared under GPL-3.0: eight people, about 1,800 single-bar trials.

```python
bars = pd.read_csv(fetch("https://osf.io/download/xsuhz/", "Bays_2014_data.csv"))
bars = bars[bars["n_items"] == 1].copy()
bars["orientation"] = (
    np.degrees(bars["target"]) / 2 % 180
)  # angles are stored doubled, in radians
bars["error"] = np.degrees(np.angle(np.exp(1j * bars["error"]))) / 2
bins = np.arange(0, 181, 10)
human_bias = bars.groupby(pd.cut(bars["orientation"], bins), observed=False)["error"].mean()
print(f"{len(bars):,} trials, error spread {bars['error'].std():.1f}°")


def von_mises(d, kappa):  # for a 180°-periodic variable, d in degrees
    return np.exp(kappa * np.cos(np.radians(2 * d)))


OFFSETS = np.linspace(-90, 90, 361)[:-1]  # measurement noise, integrated on a grid


def observer_bias(efficient, kappa):
    """Mean error at each orientation of a Bayesian observer with the photographs' prior.

    efficient=False: noise is the same at every orientation. efficient=True: the
    observer spends its precision where orientations are common (Wei & Stocker, 2015),
    measuring in a space where the prior is flat."""
    sensory = np.cumsum(prior) * 180 if efficient else theta
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    out = []
    for t in theta:
        measured = np.interp(t, theta, sensory) + OFFSETS
        posterior = von_mises(sensory[None, :] - measured[:, None], kappa) * prior[None, :]
        estimate = np.degrees(np.angle((posterior * np.exp(2j * np.radians(theta))).sum(1)))
        error = np.degrees(np.angle(np.exp(1j * np.radians(estimate - 2 * t)))) / 2
        out.append((weights * error).sum())
    return np.array(out)


def noise_sd(kappa):  # the spread of a measurement, in degrees of orientation
    weights = von_mises(OFFSETS, kappa) / von_mises(OFFSETS, kappa).sum()
    return np.sqrt((weights * OFFSETS**2).sum())


# no fitting to the biases: the noise is set to match the spread of people's errors
KAPPA = min(np.arange(2, 20.5, 0.5), key=lambda k: abs(noise_sd(k) - bars["error"].std()))
print(
    f"measurement noise {noise_sd(KAPPA):.1f}° (kappa {KAPPA:g}), "
    f"people's errors spread {bars['error'].std():.1f}°"
)
plain, efficient = observer_bias(False, KAPPA), observer_bias(True, KAPPA)
centres = (bins[:-1] + bins[1:]) / 2
for name, model in [("plain observer", plain), ("efficient coding", efficient)]:
    predicted = np.interp(centres, theta, model)
    r = np.corrcoef(predicted, human_bias.values)[0, 1]
    slope = np.polyfit(predicted, human_bias.values, 1)[0]
    print(
        f"{name:17} correlation with people's biases {r:+.2f}, people = {slope:.2f} × model"
    )
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(theta, prior * 180, color=COLORS["att"])
axes[0].axhline(1, color=COLORS["line"], ls="--")
axes[0].set_xlabel("orientation, degrees (0 and 180 horizontal, 90 vertical)")
axes[0].set_ylabel("density relative to uniform")
axes[0].set_title("Edge orientations in 24 photographs")
centres = (bins[:-1] + bins[1:]) / 2
axes[1].plot(
    centres, human_bias.values, "o", color=COLORS["dec"], label="people (Bays, 2014)"
)
axes[1].plot(theta, plain, color=COLORS["muted"], ls="--", label="plain Bayesian observer")
axes[1].plot(
    theta, efficient, color=COLORS["enc"], label="efficient coding, the same prior"
)
axes[1].axhline(0, color=COLORS["line"], lw=0.8)
axes[1].set_xlabel("orientation shown, degrees")
axes[1].set_ylabel("mean error, degrees")
axes[1].set_title("Errors push away from vertical and horizontal")
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>1,798 trials, error spread 10.2°
measurement noise 10.2° (kappa 8.5), people&#x27;s errors spread 10.2°
plain observer    correlation with people&#x27;s biases -0.90, people = -1.44 × model
efficient coding  correlation with people&#x27;s biases +0.92, people = 1.11 × model</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/output-04.png" alt="Edges in photographs crowd at the horizontal and the vertical, and people&#x27;s errors point away from them. Left, the density of each orientation in 24 photographs next to a uniform one, with peaks at 0, 90 and 180 degrees. Right, the mean error by the orientation shown: people&#x27;s dots (Bays, 2014) follow the curve of efficient coding, and the dashed curve of the simple Bayesian observer goes the other way" loading="lazy">

In the photographs, 43.3% of the edge energy lies within 10° of vertical or horizontal, against 22% if every orientation were equally common, and horizontal edges are the commonest of all.

The plain Bayesian observer does what its arithmetic says and pulls each orientation towards the nearest cardinal one: just past horizontal its errors are negative, just short of vertical they are positive. People do the opposite.

A bar tilted 15° from horizontal is reported about 6° further from it, and one 5° short of vertical about 4° further short. The plain observer's predictions correlate with the human biases at −0.90.

A naive reading would call the Bayesian brain refuted here. Xue-Xin Wei and Alan Stocker showed in 2015 that it survives, once the measurements themselves are shaped by the prior<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Reference 15: Wei, X.-X., &amp; Stocker, A. A. (2015). A Bayesian observer model constrained by efficient coding can explain &#x27;anti-Bayesian&#x27; percepts. Nature Neuroscience, 18(10), 1509–1517.">15</a>]</sup>.

A visual system that sees many vertical and horizontal edges devotes more neurons to those orientations and measures them more finely, a principle called **efficient coding**.

Its noise is then uneven: around a cardinal orientation the likelihood is narrow on the cardinal side and wide on the far side, and the posterior is pushed away from the prior's peak.

Give the observer that encoding, with the same prior from the same photographs and a noise level set from the spread of people's errors alone, and its biases flip sign. They correlate with the human ones at +0.92, and their size comes out close to right: people's biases are 1.11 times the model's.

<div class="callout" markdown="1">
<p class="callout-label">For engineers</p>

The prior shows up twice in this observer: once in how the measurement is made, once in how it
is read out. A model that learns its input statistics in the encoder as well as in the decoder can make errors
that look "anti-Bayesian" from the outside and are optimal from the inside.
</div>

## 7. Optical illusions in people and in a machine

Classic optical illusions fit the same scheme. In the Ponzo illusion two equal lines sit between converging rails, and
the upper one looks longer, because converging lines usually mean depth and an object further away that casts the same
image must be bigger. The prior about the world's geometry, excellent in a corridor, misleads on a flat page.

Dominique Makowski and colleagues turned ten such illusions into a game<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Reference 16: Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., &amp; Chen, S. H. A. (2023). A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates. Scientific Reports, 13, 6594. Data: RealityBending/IllusionGameValidation.">16</a>]</sup>. Their Python library Pyllusion draws each illusion at any strength, helping or misleading, and with any true difference between the targets<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Reference 17: Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., &amp; Chen, S. H. A. (2021). A parametric framework to generate visual illusions using Python. Perception, 50(11), 950–965.">17</a>]</sup>.

People said as fast as they could which line was longer or which circle bigger. The trial-level data, from 256 people, are on GitHub without a licence, so the notebook downloads them and shows only summaries.

```python
GAME = "https://raw.githubusercontent.com/RealityBending/IllusionGameValidation/main/data/"
game = pd.concat(
    [
        pd.read_csv(fetch(GAME + name, name))
        for name in ["study2_part1.csv", "study2_part2.csv"]
    ],
    ignore_index=True,
)
ILLUSIONS = ["Müller-Lyer", "Ponzo", "Ebbinghaus"]
game = game[game["Illusion_Type"].isin(ILLUSIONS)]
print(
    f"{game['Participant'].nunique()} people, {len(game):,} trials "
    f"on {len(ILLUSIONS)} illusions"
)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for name, colour in zip(ILLUSIONS, [COLORS["dec"], COLORS["data"], COLORS["att"]]):
    g = game[game["Illusion_Type"] == name]
    strength = g["Illusion_Strength"] / g["Illusion_Strength"].abs().max()
    errors = g.groupby(strength)["Error"].mean()
    ax.plot(errors.index, errors.values * 100, "o-", color=colour, label=name)
ax.axvline(0, color=COLORS["line"], lw=0.8)
ax.set_xlabel(
    "strength of the illusion (negative: it helps, positive: it misleads), scaled to ±1"
)
ax.set_ylabel("errors, %")
ax.set_title("People err more as the illusion misleads harder")
ax.legend()
plt.show()
extremes = game.assign(
    strength=game["Illusion_Strength"]
    / game.groupby("Illusion_Type")["Illusion_Strength"].transform(lambda v: v.abs().max())
)
table(
    extremes[extremes["strength"].isin([-1, 0, 1])]
    .pivot_table(index="Illusion_Type", columns="strength", values="Error")
    .mul(100)
    .round(1)
    .rename(columns={-1: "helps most", 0: "neutral", 1: "misleads most"})
)
```

<pre class="tfs-printed" markdown="0"><code>256 people, 98,088 trials on 3 illusions</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/output-05.png" alt="People err more as the illusion misleads harder" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">helps most</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">neutral</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">misleads most</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.20</td></tr></tbody></table></div>

When the context helps, people almost never err: 3–5% of the time at full strength. When it misleads, errors climb with its strength, to 60% for the Ebbinghaus circles, 73% for Ponzo and 82% for Müller-Lyer at full strength, averaged over all the true differences.

People with good priors about depth and size are fooled in a lawful way, and the harder the context argues, the more often they believe it.

Does a machine that has learned from billions of images share these priors? We put the same pictures to Qwen2-VL-7B, an open vision language model<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Reference 18: Wang, P., Bai, S., Tan, S., et al. (2024). Qwen2-VL: enhancing vision-language model&#x27;s perception of the world at any resolution. arXiv. Weights: Qwen/Qwen2-VL-7B-Instruct, Apache 2.0.">18</a>]</sup>, compressed to 4 bits so it fits a T4.

For each image we ask the same question people answered and read how strongly the model leans towards each answer, the difference between the logits of its two possible first words. We use the four largest true differences, where people were nearly always right without the illusion, at all fifteen strengths.

```python
# the images the people saw: every strength, the four largest differences, both sides
FUNCS = {
    "Müller-Lyer": (pyllusion.MullerLyer, {}),
    "Ponzo": (pyllusion.Ponzo, {}),
    "Ebbinghaus": (pyllusion.Ebbinghaus, {"distance": 0.9}),
}  # Ebbinghaus as in the study's script
cells = game.groupby(
    ["Illusion_Type", "Illusion_Strength", "Illusion_Side", "Illusion_Difference"],
    as_index=False,
)["Error"].mean()
largest = cells.groupby("Illusion_Type")["Illusion_Difference"].transform(
    lambda d: d >= sorted(d.unique())[-4]
)
cells = cells[largest].reset_index(drop=True)
QUESTIONS = {
    "Müller-Lyer": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ponzo": (
        "Which red line is longer, the top one or the bottom one? "
        "Answer with one word: top or bottom.",
        "top",
        "bottom",
    ),
    "Ebbinghaus": (
        "Which red circle is bigger, the left one or the right one? "
        "Answer with one word: left or right.",
        "left",
        "right",
    ),
}
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, name in zip(axes, ILLUSIONS):
    func, kwargs = FUNCS[name]
    ax.imshow(
        func(
            illusion_strength=cells.loc[
                cells["Illusion_Type"] == name, "Illusion_Strength"
            ].max(),
            difference=0,
            **kwargs,
        ).to_image(width=400, height=400)
    )
    ax.set_title(f"{name}, equal targets")
    ax.set_axis_off()
plt.tight_layout()
plt.show()

if device == "cuda":
    if importlib.util.find_spec("bitsandbytes") is None:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"]
        )
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2VLForConditionalGeneration,
    )

    VLM = "Qwen/Qwen2-VL-7B-Instruct"  # Apache-2.0; 4-bit weights fit a T4
    processor = AutoProcessor.from_pretrained(
        VLM, min_pixels=256 * 28 * 28, max_pixels=256 * 28 * 28
    )
    vlm = Qwen2VLForConditionalGeneration.from_pretrained(
        VLM,
        device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
    ).eval()

    @torch.no_grad()
    def leaning(image, question, first, second):
        """How much more the model wants to answer `first` than `second`, in logits."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": question}],
            }
        ]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        logits = vlm(**inputs).logits[0, -1].float()
        ids = [
            processor.tokenizer(w, add_special_tokens=False).input_ids[0]
            for w in (first, second)
        ]
        return (logits[ids[0]] - logits[ids[1]]).item()

    start = time.time()
    answers = []
    for row in cells.itertuples():
        func, kwargs = FUNCS[row.Illusion_Type]
        signed = (
            row.Illusion_Difference * row.Illusion_Side
        )  # > 0: the top line or the left circle is larger
        image = (
            func(illusion_strength=row.Illusion_Strength, difference=signed, **kwargs)
            .to_image(width=800, height=800)
            .convert("RGB")
        )
        answers.append(leaning(image, *QUESTIONS[row.Illusion_Type]))
    cells["leaning"] = answers
    print(f"{len(cells)} images in {time.time() - start:.0f} s")
    del vlm
    torch.cuda.empty_cache()
else:
    print("the vision language model needs a GPU; the rest of the lesson runs without one")
```

<img class="tfs-output" src="/assets/posts/cog/03/output-06.png" alt="Three illusions whose red shapes are equal. In Müller-Lyer&#x27;s two red lines have the same length; the fins of the upper one fold in over it, those of the lower one open outwards. In Ponzo&#x27;s two equal red lines lie between rails that converge upwards. In Ebbinghaus&#x27;s one of two equal red circles is surrounded by small black circles and the other by large ones" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>192 images in 433 s</code></pre>

```python
if "leaning" in cells:
    cells["truth"] = np.sign(cells["Illusion_Difference"] * cells["Illusion_Side"])
    by_illusion = cells.groupby("Illusion_Type")["leaning"]
    print(
        "the model's mean leaning towards the first option:",
        by_illusion.mean().round(2).to_dict(),
    )
    # judge the model like a psychophysicist: subtract its response bias before scoring it
    cells["model correct"] = (
        np.sign(cells["leaning"] - by_illusion.transform("median")) == cells["truth"]
    )
    cells["people correct"] = 1 - cells["Error"]
    cells["context"] = np.select(
        [cells["Illusion_Strength"] < 0, cells["Illusion_Strength"] > 0],
        ["helps", "misleads"],
        "neutral",
    )
    compare = (
        cells[cells["context"] != "neutral"]
        .pivot_table(
            index="Illusion_Type",
            columns="context",
            values=["people correct", "model correct"],
        )
        .mul(100)
        .round(1)
    )
    display(table(compare))
    for name, g in cells.groupby("Illusion_Type"):
        rho = spearmanr(g["leaning"], g["truth"]).correlation
        print(
            f"{name:12} correlation of the model's leaning with the true answer {rho:+.2f}"
        )
```

<pre class="tfs-printed" markdown="0"><code>the model&#x27;s mean leaning towards the first option: {&#x27;Ebbinghaus&#x27;: 2.66, &#x27;Müller-Lyer&#x27;: 1.77, &#x27;Ponzo&#x27;: 1.41}</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;model correct&#x27;, &#x27;misleads&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;helps&#x27;)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">(&#x27;people correct&#x27;, &#x27;misleads&#x27;)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">92.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">86.50</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">85.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">97.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.60</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>Ebbinghaus   correlation of the model&#x27;s leaning with the true answer +0.86
Müller-Lyer  correlation of the model&#x27;s leaning with the true answer +0.53
Ponzo        correlation of the model&#x27;s leaning with the true answer +0.09</code></pre>

Two things before any comparison. First, the model has a strong habit of naming the first option it was offered: its average leaning towards "top" or "left" is 1.4–2.7 logits whatever the picture shows.

A psychophysicist would call that a response bias and remove it before scoring, so we score the model by whether it leans more or less than its own median.

Second, the leaning does track the truth, strongly for the Ebbinghaus circles (correlation +0.86), less for Müller-Lyer (+0.53) and hardly at all for Ponzo (+0.09).

On the largest differences, people are right 97% of the time when the context helps and 61% (Müller-Lyer) to 87%
(Ebbinghaus) of the time when it misleads. The model, scored without its bias, is right 93% of the time when the
Ebbinghaus context helps and 100% when it misleads; 39% and 96% on Müller-Lyer; 86% and 11% on Ponzo.

Fooled by context, the model is fooled differently from people. It is immune to the Ebbinghaus illusion. It falls for Müller-Lyer backwards: it picks the wrong line mostly when the fins point the way that *helps* people.

And the Ponzo context, which costs people about one answer in seven at these differences, takes over the model's answers almost completely, because the model barely reads the lines themselves. The model has priors of its own, and they differ from the ones people use.

A recent benchmark found the same gap from the other side: when illusions are edited so that their usual answer is wrong, five large vision language models gave the answer they knew from the textbook 78% of the time<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Reference 19: Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). Vision language models are biased. arXiv.">19</a>]</sup>.

## 8. Hearing what isn't there

In 2001 Harald Merckelbach and Vincent van de Ven asked 44 students to listen to white noise and press a button if they heard Bing Crosby's *White Christmas*, which, they said, might be playing faintly underneath. It never was.

Fourteen students, 32%, pressed the button at least once ([Merckelbach & van de Ven, 2001](https://doi.org/10.1016/S0005-7916(01)00029-5)). A strong expectation and weak, noisy evidence: on the Bayesian account, the recipe for a hallucination.

Albert Powers, Christoph Mathys and Philip Corlett turned the recipe into a laboratory task<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Reference 20: Powers, A. R., Mathys, C., &amp; Corlett, P. R. (2017). Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors. Science, 357, 596–600.">20</a>]</sup>. People learn that a checkerboard on the screen comes with a faint tone, the tone is tuned to their detection threshold, and then it starts being left out.

People who hear voices in daily life reported more of these conditioned hallucinations, whatever their diagnosis. We use the large online version of the task by Martin, Fisher, Eckert, Powers and Sterzer, shared under CC BY 4.0: 447 people, 360 trials each <sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Reference 21: Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., &amp; Sterzer, P. (2026). Individual threat-relevance accelerates belief-updating in conditioned hallucinations. Scientific Reports, 16, 19557. Data: OSF srhqd, CC BY 4.0.">21</a>]</sup>.

```python
heard = pyreadr.read_r(
    fetch("https://osf.io/download/r2ytx/", "conditioned_hallucinations.rds")
)
heard = (
    list(heard.values())[0]
    .sort_values(["participant_id", "block_number", "trial_number"])
    .reset_index(drop=True)
)
heard["tone"] = (
    heard["quest_level"] > 0
)  # 0: no tone; 1, 2, 3: tones heard 25%, 50%, 75% of the time
print(f"{heard['participant_id'].nunique()} people, {len(heard):,} trials")
table(
    heard.groupby("quest_level")["response"]
    .mean()
    .rename("share answering 'yes, a tone'")
    .to_frame()
    .rename(index={0: "no tone", 1: "faint", 2: "medium", 3: "clear"})
    .round(3)
)
absent = heard[~heard["tone"]]
print(f"'yes' on trials without a tone: {absent['response'].mean():.1%}")
print(
    "confidence (1 to 5) in a 'yes' without a tone "
    f"{absent.loc[absent['response'] == 1, 'confidence'].mean():.2f}, with a tone "
    f"{heard.loc[heard['tone'] & (heard['response'] == 1), 'confidence'].mean():.2f}"
)
```

<pre class="tfs-printed" markdown="0"><code>447 people, 160,920 trials
&#x27;yes&#x27; on trials without a tone: 14.6%
confidence (1 to 5) in a &#x27;yes&#x27; without a tone 2.44, with a tone 3.32</code></pre>

Clear tones get a "yes" 86% of the time and faint ones 34%. Without any tone at all, people still said "yes" on 14.6%
of the trials. These phantom tones are reported with less confidence than real ones, 2.44 against 3.32 on the
five-point scale, but they are reported.

The Bayesian reading says a phantom tone should be likelier when the person has just been hearing many tones: their expectation of a tone is high. To keep that apart from the plain fact that some people say "yes" more than others, we compare each person with themselves.

For every trial without a tone we take the share of "yes" in that person's previous 15 trials, subtract their own average, and sort the trials by it.

```python
heard["recent_yes"] = heard.groupby("participant_id", observed=True)["response"].transform(
    lambda r: r.astype(float).shift(1).rolling(15, min_periods=10).mean()
)
absent = heard[~heard["tone"]].dropna(subset=["recent_yes"]).copy()
absent["recent_vs_own"] = absent["recent_yes"] - absent.groupby(
    "participant_id", observed=True
)["recent_yes"].transform("mean")
absent["bin"] = pd.qcut(
    absent["recent_vs_own"], 5, labels=["much less", "less", "usual", "more", "much more"]
)
phantom = absent.groupby("bin", observed=True)["response"].mean() * 100
print(phantom.round(1).to_dict())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(phantom.index.astype(str), phantom.values, color=COLORS["dec"])
ax.set_xlabel("'yes' in the person's last 15 trials, compared with their own average")
ax.set_ylabel("'yes' on trials without a tone, %")
ax.set_title("Phantom tones follow recent experience")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;much less&#x27;: 11.1, &#x27;less&#x27;: 11.9, &#x27;usual&#x27;: 13.4, &#x27;more&#x27;: 15.6, &#x27;much more&#x27;: 21.0}</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/output-07.png" alt="Phantom tones follow recent experience" loading="lazy">

Phantom tones follow the person's recent experience. After a stretch in which they heard much less than usual, they
reported a tone that wasn't there on 11.1% of the silent trials; after a stretch in which they heard much more, on
21.0%. A recent history of tones is a stronger expectation of a tone, and the expectation fills the silence.

<div class="callout" markdown="1">
<p class="callout-label">For neuroscientists</p>

Martin and colleagues fitted the Hierarchical Gaussian Filter, the model of Powers et al.,
to these data and found that trait anxiety and hallucination-proneness went *with fewer* conditioned
hallucinations in this healthy online sample. Powers et al. found the opposite in people who hallucinate daily. The
strong-prior account is one well-supported story; reviews of psychosis also document *weakened* priors at some
levels of the hierarchy<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Reference 22: Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). The predictive coding account of psychosis. Biological Psychiatry, 84(9), 634–643.">22</a>, <a href="#ref-23" id="cite-23" data-ref="23" aria-label="Reference 23: Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., &amp; Powers, A. R. (2019). Hallucinations and strong priors. Trends in Cognitive Sciences, 23(2), 114–127.">23</a>]</sup>.
</div>

Strong expectations are also part of a common, harmless condition. About one in five people with low vision aged 40 and over have Charles Bonnet syndrome: they see things that aren't there, often vivid and detailed, and know they aren't<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Reference 24: Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., &amp; Singh, A. (2022). Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis. Annals of Eye Science, 7, 12.">24</a>]</sup>.

On the predictive account, with little input from the eyes, the visual system's own predictions have less to answer to.

## 9. A network that hallucinates

The account is easier to trust once you can turn its dial yourself. Rajesh Rao and Dana Ballard proposed in 1999 that the cortex works by **predictive coding**: *"feedback connections from a higher- to a lower-order visual cortical area carry predictions of lower-level neural activities, whereas the feedforward connections carry the residual errors"* <sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Reference 25: Rao, R. P. N., &amp; Ballard, D. H. (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. Nature Neuroscience, 2(1), 79–87.">25</a>]</sup>.

Perception is the state in which the predictions explain the input as well as they can, and each prediction error is weighted by its precision, exactly like the two sources in section 1.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/03/predictive-coding-light.png" width="760" alt="A predictive coding network with three levels: the category of a digit at the top, hidden causes in the middle, pixels at the bottom. Each level sends a prediction down to the level below, and each level sends the prediction error, what the prediction failed to explain, back up. Two precisions set the balance: how much the network trusts its input, and how much it trusts its own expectation. With the expectation&#x27;s precision turned up, the network settles on what it expects, whatever the input says" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/03/predictive-coding-dark.png" width="760" alt="A predictive coding network with three levels: the category of a digit at the top, hidden causes in the middle, pixels at the bottom. Each level sends a prediction down to the level below, and each level sends the prediction error, what the prediction failed to explain, back up. Two precisions set the balance: how much the network trusts its input, and how much it trusts its own expectation. With the expectation&#x27;s precision turned up, the network settles on what it expects, whatever the input says" loading="lazy">

We build one from scratch on handwritten digits, with three levels: the digit, 256 hidden causes and the 784 pixels.
The hidden causes predict the pixels through weights $$W_1$$; the digit predicts the hidden causes through $$W_2$$.
Perception minimises the precision-weighted squared prediction errors

$$E = \frac{\pi_x}{2}\,\lVert x - W_1 \tanh(z)\rVert^2 + \frac{\pi_z}{2}\,\lVert z - W_2\,y\rVert^2$$

by gradient steps on the hidden causes $$z$$, and learning nudges the weights to shrink the errors that remain. Every
update uses only the error and the activity at the two ends of a connection, so nothing in it needs backpropagation.
$$\pi_x$$ is the precision of the senses, $$\pi_z$$ the precision of the expectation.

```python
def mnist(name, offset):
    raw = gzip.decompress(
        fetch(
            f"https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz", f"{name}.gz"
        ).read_bytes()
    )
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=offset).copy()).to(device)


images = mnist("train-images-idx3-ubyte", 16).view(-1, 784).float() / 255
labels = mnist("train-labels-idx1-ubyte", 8).long()
test_images = mnist("t10k-images-idx3-ubyte", 16).view(-1, 784).float() / 255
test_labels = mnist("t10k-labels-idx1-ubyte", 8).long()
if SMOKE:
    images, labels = images[:6000], labels[:6000]
HIDDEN = 256
torch.manual_seed(SEED)
W1 = torch.randn(784, HIDDEN, device=device) * 0.01
b1 = torch.zeros(784, device=device)
W2 = torch.randn(HIDDEN, 10, device=device) * 0.01
b2 = torch.zeros(HIDDEN, device=device)


def settle(x, y, pi_x=1.0, pi_z=1.0, steps=40, rate=0.2, mask=None):
    """Perception: move the hidden causes z down the gradient of the prediction errors.

    The digit y is given; mask marks the pixels the network can see (1) or not (0)."""
    z = torch.zeros(len(x), HIDDEN, device=device)
    seen = 1.0 if mask is None else mask
    for _ in range(steps):
        error_x = (
            x - torch.tanh(z) @ W1.T - b1
        ) * seen  # what the prediction of the pixels missed
        error_z = z - (y @ W2.T + b2)  # how far the causes are from what the digit predicts
        z = z + rate / (pi_x + pi_z) * (
            pi_x * (error_x @ W1) * (1 - torch.tanh(z) ** 2) - pi_z * error_z
        )
    error_x = (x - torch.tanh(z) @ W1.T - b1) * seen
    error_z = z - (y @ W2.T + b2)
    energy = 0.5 * pi_x * (error_x**2).sum(1) + 0.5 * pi_z * (error_z**2).sum(1)
    return z, torch.tanh(z) @ W1.T + b1, error_x, error_z, energy


ONE_HOT = torch.eye(10, device=device)
start = time.time()
for _epoch in range(1 if SMOKE else 3):
    for batch in torch.randperm(len(images), device=device).split(256):
        x, y = images[batch], ONE_HOT[labels[batch]]
        z, _, error_x, error_z, _ = settle(x, y)
        W1 += 0.05 * error_x.T @ torch.tanh(z) / len(batch)  # local: error times activity
        b1 += 0.05 * error_x.mean(0)
        W2 += 0.05 * error_z.T @ y / len(batch)
        b2 += 0.05 * error_z.mean(0)
print(f"trained in {time.time() - start:.0f} s")


def perceive(x, pi_z=1.0, steps=200, mask=None):
    """Try every digit, settle, keep the one whose explanation leaves the least error."""
    n = len(x)
    xs, ys = x.repeat_interleave(10, 0), ONE_HOT.repeat(n, 1)
    masks = None if mask is None else mask.repeat_interleave(10, 0)
    _, seen, _, _, energy = settle(xs, ys, pi_z=pi_z, steps=steps, mask=masks)
    best = energy.view(n, 10).argmin(1)
    return best, seen.view(n, 10, 784)[torch.arange(n, device=device), best]


digit, _ = perceive(test_images[:2000])
print(
    "digits recognised by explaining them: "
    f"{(digit == test_labels[:2000]).float().mean():.1%}"
)
```

<pre class="tfs-printed" markdown="0"><code>trained in 8 s
digits recognised by explaining them: 73.7%</code></pre>

After three passes over the 60,000 training digits, which take seconds on a GPU, the network recognises 73.7% of new
digits by finding the explanation that leaves the least prediction error. A classifier trained with backprop does far
better, near 99%; this network was never asked to classify, only to explain.

First the useful side of strong expectations. We hide the bottom half of each digit, give that half zero precision,
and let the network settle.

```python
shown = test_images[:10].clone()
mask = torch.ones_like(shown)
mask.view(-1, 28, 28)[:, 14:, :] = 0
digit, completed = perceive(shown * mask, mask=mask)
print(f"recognised from the top half: {(digit == test_labels[:10]).sum().item()} of 10")
fig, axes = plt.subplots(3, 10, figsize=(10, 3.3))
for j in range(10):
    for row, picture in enumerate([shown[j], (shown * mask)[j], completed[j]]):
        axes[row, j].imshow(picture.view(28, 28).clamp(0, 1).cpu(), cmap="gray")
        axes[row, j].set_axis_off()
for row, name in enumerate(["the digit", "what it sees", "what it perceives"]):
    axes[row, 0].set_title(name, loc="left", fontsize=9)
plt.tight_layout()
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>recognised from the top half: 10 of 10</code></pre>

<img class="tfs-output" src="/assets/posts/cog/03/output-08.png" alt="The network draws the half it doesn&#x27;t see. Three rows of ten images: the whole digit, the digit with its lower half covered, and what the network perceives, which fills in the missing part with softer strokes" loading="lazy">

From the top half alone it recognises all ten digits and draws the missing halves, blurred where the guess is
uncertain. With zero precision on the hidden pixels, the network fills them with its expectation, the way you see a
whole cat behind a fence.

Now the other side. We show the network smooth random noise, the kind of blotches in which people see faces and
animals, and turn up the precision of its expectation step by step.

```python
rng = np.random.default_rng(SEED)
blotches = np.stack(
    [ndimage.gaussian_filter(rng.standard_normal((28, 28)), 2.0) for _ in range(300)]
)
blotches = (blotches - blotches.mean()) / blotches.std()
noise = (
    torch.from_numpy((0.13 + 0.35 * blotches).clip(0, 1).reshape(300, 784))
    .float()
    .to(device)
)
prototypes = torch.stack([torch.tanh(W2[:, c] + b2) @ W1.T + b1 for c in range(10)])


def similarity(a, b):
    return (
        F.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True), dim=1)
        .mean()
        .item()
    )


LEVELS = [0.03, 0.3, 1, 3, 10, 30]
dial, seen_at = [], {}
for pi_z in LEVELS:
    digit, seen = perceive(noise, pi_z=pi_z)
    seen_at[pi_z] = seen
    dial.append(
        {
            "precision of the expectation": pi_z,
            "like the input": similarity(seen, noise),
            "like a digit's prototype": similarity(seen, prototypes[digit]),
            "digits seen": np.bincount(digit.cpu().numpy(), minlength=10).tolist(),
        }
    )
dial = pd.DataFrame(dial)
display(table(dial.round(3)))

fig, axes = plt.subplots(len(LEVELS) + 1, 8, figsize=(8, 8.4))
for j in range(8):
    axes[0, j].imshow(noise[j].view(28, 28).cpu(), cmap="gray")
for r, pi_z in enumerate(LEVELS, 1):
    for j in range(8):
        axes[r, j].imshow(seen_at[pi_z][j].view(28, 28).clamp(0, 1).cpu(), cmap="gray")
    axes[r, 0].set_title(f"precision {pi_z:g}", loc="left", fontsize=9)
for ax in axes.ravel():
    ax.set_axis_off()
axes[0, 0].set_title("the noise", loc="left", fontsize=9)
fig.suptitle("The same noise, perceived with stronger and stronger expectations", y=1.0)
plt.tight_layout()
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">precision of the expectation</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like the input</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">like a digit&#x27;s prototype</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">digits seen</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[41, 34, 27, 39, 24, 21, 32, 28, 23, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[34, 35, 27, 23, 17, 38, 32, 29, 34, 31]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14, 64, 24, 12, 12, 70, 21, 34, 1, 48]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[10, 9, 36, 12, 35, 145, 9, 26, 4, 14]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 20, 34, 12, 42, 139, 8, 22, 4, 10]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[9, 29, 35, 9, 49, 131, 9, 23, 2, 4]</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/cog/03/output-09.png" alt="The same noise perceived with stronger and stronger expectations. On top, eight samples of blotchy noise; below, six rows with what the network perceives as the precision of its expectation rises from 0.03 to 30. The first rows show blotches and the last one digits, 5, 7, 5, 5, 6, 7, 2 and 4" loading="lazy">

At low precision the network perceives the noise as noise: its percept is more like the input (similarity 0.56) than like any digit's prototype (0.24).

As the precision of the expectation rises, the input's share falls and the prototype's grows, until at precision 30 the percept matches the prototype of a digit at 0.98 and the input at only 0.13.

Each blotch becomes a particular digit, and different blotches become different ones: here a 5, a 7, a 6, a 2 and a 4. Nothing in the input changed. Only the balance between what the network expects and what it is told did.

This is the arithmetic of section 1 in a network, and it is close to what Pang and colleagues saw in a deep predictive coding network: turn up the weight of feedback and the network sees the edges of an illusory Kanizsa square; turn it off and the square disappears<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Reference 26: Pang, Z., O&#x27;May, C. B., Choksi, B., &amp; VanRullen, R. (2021). Predictive coding feedback results in perceived illusory contours in a recurrent neural network. Neural Networks, 144, 164–175.">26</a>]</sup>.

David Reichert, Peggy Seriès and Amos Storkey proposed the same mechanism for Charles Bonnet syndrome: a generative model whose input fades raises its own gain and starts producing images<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Reference 27: Reichert, D. P., Seriès, P., &amp; Storkey, A. J. (2013). Charles Bonnet syndrome: evidence for a generative model in the cortex? PLoS Computational Biology, 9(7), e1003134.">27</a>]</sup>.

## What this lesson adds to the map of the mind

The claim under test: perception is Bayesian inference. The brain combines what it expects with what the senses
report, each weighted by its reliability, and illusions and hallucinations are what this combination produces at its
edges.

The evidence for it is broad. Given a hint about the light, nine people in ten see the dress in the colours that light implies. Estimates lean on the prior more when the evidence is weak, for 93% of the people the model could be fitted to.

A prior for slow motion can be read out of speed judgments, and the brain weights vision against touch by their reliability. Phantom tones follow a person's recent expectation, and a network built on the same arithmetic completes what it can't see and hallucinates when its expectations are too strong.

The evidence against is specific. The observer that fits the average person tells little about individuals: noisier people don't lean on the prior more. The plain observer gets orientation errors backwards and needs efficient coding to recover.

For hallucinations, strong priors are one well-supported account, and reviews find weak priors in psychosis too. A Bayesian story can be fitted to almost any result after the fact, which is its weakness as much as its strength.

The tests that count are the ones where the numbers come out before any fitting, like the orientation biases here, predicted from 24 photographs and the spread of people's errors.

For today's AI the status is *in part*. Generative models complete inputs much as the network here does, and their
hallucinations look like over-weighted priors. But the vision language model we tested doesn't weigh the image against
its expectations the way people do: it was blind to one illusion, fooled backwards by another and swamped by a third.

<div class="callout" markdown="1">
<p class="callout-label">For philosophers</p>

Helmholtz called perception a conclusion, and Bayes' rule makes the conclusion precise. It
also makes it uncomfortable: if what you see is partly what you expected, two people can look at the same photo
and both be seeing correctly, given different priors. The dress showed that, and the cool and warm versions showed
how a single cue about the light can bring them back to agreement.
</div>

The next lesson follows the visual signal further into the brain, to the ventral stream that recognises objects, and
asks which of today's vision models resembles it best.

## References

1. {:#ref-1} Lafer-Sousa, R., Hermann, K. L., & Conway, B. R. (2015). [Striking individual differences in color perception uncovered by 'the dress' photograph](https://doi.org/10.1016/j.cub.2015.04.053). *Current Biology*, 25(13), R545–R546. Data: [rlaferso/-TheDress](https://github.com/rlaferso/-TheDress), MIT. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Wallisch, P. (2017). [Illumination assumptions account for individual differences in the perceptual interpretation of a profoundly ambiguous stimulus in the color domain](https://doi.org/10.1167/17.4.5). *Journal of Vision*, 17(4), 5. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Hollingworth, H. L. (1910). [The central tendency of judgment](https://doi.org/10.2307/2012819). *Journal of Philosophy, Psychology and Scientific Methods*, 7(17), 461–469. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Jazayeri, M., & Shadlen, M. N. (2010). [Temporal context calibrates interval timing](https://doi.org/10.1038/nn.2590). *Nature Neuroscience*, 13(8), 1020–1026. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Xiang, Y., Graeber, T., Enke, B., & Gershman, S. J. (2021). [Confidence and central tendency in perceptual judgment](https://doi.org/10.3758/s13414-021-02300-6). *Attention, Perception, & Psychophysics*, 83(7), 3024–3034. <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Rahnev, D., Desender, K., Lee, A. L. F., et al. (2020). [The Confidence Database](https://doi.org/10.1038/s41562-019-0813-1). *Nature Human Behaviour*, 4, 317–325. Data: [OSF s46pr](https://osf.io/s46pr/), CC0. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Weiss, Y., Simoncelli, E. P., & Adelson, E. H. (2002). [Motion illusions as optimal percepts](https://doi.org/10.1038/nn858). *Nature Neuroscience*, 5(6), 598–604. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Stocker, A. A., & Simoncelli, E. P. (2006). [Noise characteristics and prior expectations in human visual speed perception](https://doi.org/10.1038/nn1669). *Nature Neuroscience*, 9(4), 578–585. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Zhang, L.-Q., & Stocker, A. A. (2022). [Prior expectations in visual speed perception predict encoding characteristics of neurons in area MT](https://doi.org/10.1523/JNEUROSCI.1920-21.2022). *Journal of Neuroscience*, 42(14), 2951–2962. Data: [cpc-lab-stocker/Speed_Prior_2021](https://github.com/cpc-lab-stocker/Speed_Prior_2021). <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Snowden, R. J., Stimpson, N., & Ruddle, R. A. (1998). [Speed perception fogs up as visibility drops](https://doi.org/10.1038/33049). *Nature*, 392, 450. <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Pretto, P., Bresciani, J.-P., Rainer, G., & Bülthoff, H. H. (2012). [Foggy perception slows us down](https://doi.org/10.7554/eLife.00031). *eLife*, 1, e00031. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Ernst, M. O., & Banks, M. S. (2002). [Humans integrate visual and haptic information in a statistically optimal fashion](https://doi.org/10.1038/415429a). *Nature*, 415, 429–433. <a class="ref-back" href="#cite-12" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Girshick, A. R., Landy, M. S., & Simoncelli, E. P. (2011). [Cardinal rules: visual orientation perception reflects knowledge of environmental statistics](https://doi.org/10.1038/nn.2831). *Nature Neuroscience*, 14(7), 926–932. <a class="ref-back" href="#cite-13" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Taylor, R., & Bays, P. M. (2018). [Efficient coding in visual working memory accounts for stimulus-specific variations in recall](https://doi.org/10.1523/JNEUROSCI.1018-18.2018). *Journal of Neuroscience*, 38(32), 7132–7142. Data: [OSF 2ghms](https://osf.io/2ghms/), GPL-3.0. <a class="ref-back" href="#cite-14" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} Wei, X.-X., & Stocker, A. A. (2015). [A Bayesian observer model constrained by efficient coding can explain 'anti-Bayesian' percepts](https://doi.org/10.1038/nn.4105). *Nature Neuroscience*, 18(10), 1509–1517. <a class="ref-back" href="#cite-15" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Makowski, D., Te, A. S., Kirk, S., Liang, N. Z., & Chen, S. H. A. (2023). [A novel visual illusion paradigm provides evidence for a general factor of illusion sensitivity and personality correlates](https://doi.org/10.1038/s41598-023-33148-5). *Scientific Reports*, 13, 6594. Data: [RealityBending/IllusionGameValidation](https://github.com/RealityBending/IllusionGameValidation). <a class="ref-back" href="#cite-16" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Makowski, D., Lau, Z. J., Pham, T., Boyce, W. P., & Chen, S. H. A. (2021). [A parametric framework to generate visual illusions using Python](https://doi.org/10.1177/03010066211057347). *Perception*, 50(11), 950–965. <a class="ref-back" href="#cite-17" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model's perception of the world at any resolution](https://arxiv.org/abs/2409.12191). *arXiv*. Weights: [Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct), Apache 2.0. <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Vo, A., Nguyen, K.-N., Taesiri, M. R., et al. (2025). [Vision language models are biased](https://arxiv.org/abs/2505.23941). *arXiv*. <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} Powers, A. R., Mathys, C., & Corlett, P. R. (2017). [Pavlovian conditioning-induced hallucinations result from overweighting of perceptual priors](https://doi.org/10.1126/science.aan3458). *Science*, 357, 596–600. <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} Martin, F., Fisher, V. L., Eckert, A.-L., Powers, A. R., & Sterzer, P. (2026). [Individual threat-relevance accelerates belief-updating in conditioned hallucinations](https://doi.org/10.1038/s41598-026-52299-9). *Scientific Reports*, 16, 19557. Data: [OSF srhqd](https://osf.io/srhqd/), CC BY 4.0. <a class="ref-back" href="#cite-21" aria-label="Back to the text">&#8617;</a>
22. {:#ref-22} Sterzer, P., Adams, R. A., Fletcher, P., et al. (2018). [The predictive coding account of psychosis](https://doi.org/10.1016/j.biopsych.2018.05.015). *Biological Psychiatry*, 84(9), 634–643. <a class="ref-back" href="#cite-22" aria-label="Back to the text">&#8617;</a>
23. {:#ref-23} Corlett, P. R., Horga, G., Fletcher, P. C., Alderson-Day, B., Schmack, K., & Powers, A. R. (2019). [Hallucinations and strong priors](https://doi.org/10.1016/j.tics.2018.12.001). *Trends in Cognitive Sciences*, 23(2), 114–127. <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
24. {:#ref-24} Subhi, Y., Nielsen, M. A., Scott, D. A. R., Holm, L. S., & Singh, A. (2022). [Prevalence of Charles Bonnet syndrome in low vision: a systematic review and meta-analysis](https://doi.org/10.21037/aes-21-37). *Annals of Eye Science*, 7, 12. <a class="ref-back" href="#cite-24" aria-label="Back to the text">&#8617;</a>
25. {:#ref-25} Rao, R. P. N., & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580). *Nature Neuroscience*, 2(1), 79–87. <a class="ref-back" href="#cite-25" aria-label="Back to the text">&#8617;</a>
26. {:#ref-26} Pang, Z., O'May, C. B., Choksi, B., & VanRullen, R. (2021). [Predictive coding feedback results in perceived illusory contours in a recurrent neural network](https://doi.org/10.1016/j.neunet.2021.08.024). *Neural Networks*, 144, 164–175. <a class="ref-back" href="#cite-26" aria-label="Back to the text">&#8617;</a>
27. {:#ref-27} Reichert, D. P., Seriès, P., & Storkey, A. J. (2013). [Charles Bonnet syndrome: evidence for a generative model in the cortex?](https://doi.org/10.1371/journal.pcbi.1003134) *PLoS Computational Biology*, 9(7), e1003134. <a class="ref-back" href="#cite-27" aria-label="Back to the text">&#8617;</a>
28. {:#ref-28} Lafer-Sousa, R., & Conway, B. R. (2017). [#TheDress: categorical perception of an ambiguous color image](https://doi.org/10.1167/17.12.25). *Journal of Vision*, 17(12), 25.
29. {:#ref-29} von Helmholtz, H. (1925). [*Treatise on Physiological Optics*, vol. III](https://archive.org/details/helmholtzstreati0003jame), trans. J. P. C. Southall from the 3rd German edition (1910). Optical Society of America. First edition 1867.
30. {:#ref-30} Knill, D. C., & Pouget, A. (2004). [The Bayesian brain: the role of uncertainty in neural coding and computation](https://doi.org/10.1016/j.tins.2004.10.007). *Trends in Neurosciences*, 27(12), 712–719.
31. {:#ref-31} Kersten, D., Mamassian, P., & Yuille, A. (2004). [Object perception as Bayesian inference](https://doi.org/10.1146/annurev.psych.55.090902.142005). *Annual Review of Psychology*, 55, 271–304.
32. {:#ref-32} Thompson, P. (1982). [Perceived rate of movement depends on contrast](https://doi.org/10.1016/0042-6989(82)90153-5). *Vision Research*, 22(3), 377–380.
33. {:#ref-33} Bays, P. M. (2014). [Noise in neural populations accounts for errors in working memory](https://doi.org/10.1523/JNEUROSCI.3204-13.2014). *Journal of Neuroscience*, 34(10), 3632–3645.
34. {:#ref-34} Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of 'hallucinatory experiences' in undergraduate students](https://doi.org/10.1016/S0005-7916(01)00029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144.
35. {:#ref-35} Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience*, 11, 127–138.
36. {:#ref-36} LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791). *Proceedings of the IEEE*, 86(11), 2278–2324.
{: .tfs-refs}





{% endraw %}
