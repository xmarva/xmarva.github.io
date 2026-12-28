---
layout: post
title: "fMRI encoding models predict brain activity from GPT-2"
date: 2026-12-23 09:01:00
description: "Build a voxelwise fMRI encoding model in Python: GPT-2 features, ridge regression and a noise ceiling predict the brain of a person listening to stories."
tags: [cognitive-science, fmri, encoding-models, neuroscience, gpt-2, language, ridge-regression, brain-decoding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/01/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/01/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Computational Cognitive Science</strong> · lesson 1 of 21 · <a href="/teaching/computational-cognitive-science/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-01-fmri-encoding-models">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c01_fmri_encoding.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">code on GitHub</a></p>

In May 2023 a lab at the University of Texas at Austin showed a decoder that turned fMRI recordings back into the stories people had been listening to. One listener heard *"i don't have my driver's license yet and i just jumped out right when i needed to"*.

The decoder, which saw nothing but the blood flow in that person's brain, wrote *"she is not ready she has not even started to learn to drive yet i had to push her out of the car"*<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Tang, J., LeBel, A., Jain, S., &amp; Huth, A. G. (2023). Semantic reconstruction of continuous language from non-invasive brain recordings. Nature Neuroscience, 26, 858–866.">1</a>]</sup>. The news called it mind reading.

It got the gist and lost most of the words. It had learned from about sixteen hours of that same person in the
scanner, and on other people's brains it was barely above chance. When a listener silently named animals instead
of following the story, it recovered almost nothing.

Still, it found the meaning of stories it had never seen in a signal that lags seconds behind the words and is measured once every two seconds.

What made it possible was an **encoding model**, a model that goes the other way: from the words a person hears to the activity of every small cube of their brain, every **voxel**.

The decoder guessed words with a language model, asked the encoding model what brain response each guess would cause, and kept the guesses whose prediction looked most like the measurement.

This lesson builds that encoding model from scratch on the lab's public recordings: one listener, about sixteen hours of stories, 81,126 voxels and GPT-2's activations for every word they heard.

On the way it settles four arguments of the field with your own numbers: which layer of a language model is the most brain-like, whether a bigger model is a better model of the brain, how much of a "brain score" is just the rhythm of speech, and how much one person's brain gives away once you have their sixteen hours.

<aside class="tldr" markdown="1">
<p class="tldr-label">In short</p>

An encoding model predicts the fMRI response of every voxel from what a person hears. Fitted to sixteen hours of one listener, the middle layers of GPT-2 predict much of the cortex a story drives, well beyond what word rate or a classic word embedding reach, and tell which twenty seconds of a new story the person heard.

A model twelve times larger adds a few percent; more hours of the same brain add far more.

<div class="stats">
<div class="stat"><span class="stat-value">16.5 h</span><span class="stat-label">of one person's fMRI while listening to 84 stories</span></div>
<div class="stat"><span class="stat-value">27%</span><span class="stat-label">of the explainable variance of the reliable voxels, explained by one layer of GPT-2</span></div>
<div class="stat"><span class="stat-value">97%</span><span class="stat-label">of 20-second pieces of a new story found from one listening, against 3.4% by chance</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/hero-light.png" width="760" alt="An encoding model in one picture. A person in the scanner hears a story; every word has its time in the recording. GPT-2 turns each word, with the words before it, into a vector. The vectors are resampled to the scanner&#x27;s clock, one volume every 2 seconds, and copied with delays of 2 to 8 seconds, because blood flow answers neurons seconds late. A separate ridge regression for each of 81,126 voxels learns weights that map these features to the voxel&#x27;s measured response, and is judged by how well it predicts the response to a story it has never seen" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/hero-dark.png" width="760" alt="An encoding model in one picture. A person in the scanner hears a story; every word has its time in the recording. GPT-2 turns each word, with the words before it, into a vector. The vectors are resampled to the scanner&#x27;s clock, one volume every 2 seconds, and copied with delays of 2 to 8 seconds, because blood flow answers neurons seconds late. A separate ridge regression for each of 81,126 voxels learns weights that map these features to the voxel&#x27;s measured response, and is judged by how well it predicts the response to a story it has never seen" loading="lazy">

**What you'll do**

1. Download sixteen hours of one person's fMRI, recorded while they listened to 84 stories, and the exact time
   of every word they heard.
2. Measure how much of each voxel's signal is repeatable at all, from ten listenings of the same story, and draw
   it on a flat map of the cortex.
3. Put words on the scanner's clock with a Lanczos filter, and check it against the lab's own code.
4. Write ridge regression for 81,126 voxels at once, with a penalty chosen per voxel, and let it learn the shape
   of the haemodynamic response from word rate alone.
5. Predict the brain from every layer of GPT-2, a random GPT-2 and a classic word embedding, and find where each
   one works.
6. Vary the context GPT-2 sees, the size of the model and the hours of training data.
7. Tell which twenty seconds of a new story the person was hearing, from their brain alone.

**What you need**: a GPU. On Kaggle, *Settings → Accelerator → GPU*; on Colab, *Runtime → Change runtime type → T4 GPU*.

The notebook downloads about 20 GB of fMRI responses from OpenNeuro and reads them one story at a time, so it needs about 8 GB of memory; GPT-2 in four sizes and Qwen2.5 come from the Hugging Face Hub.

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
import concurrent.futures
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for package in ["h5py", "nibabel"]:  # both preinstalled on Kaggle; Colab may lack nibabel
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import h5py
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoModel, AutoTokenizer, GPT2Config, GPT2Model

SMOKE = env.smoke()  # CI runs the lesson on a few stories; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
torch.set_grad_enabled(False)  # nothing in this lesson trains a network
DATA = WORK_DIR / "ds003020"
S3 = "https://s3.amazonaws.com/openneuro.org/ds003020"
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Encoding and decoding in fMRI

An encoding model and a decoding model answer opposite questions. In the definitions of the Gallant lab's review,
voxel-based encoding models *"predict activity in single voxels that is evoked by different sensory, cognitive or
task conditions"*, and a decoding model is one *"that uses voxel activity to predict sensory, cognitive, or motor
information"*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Naselaris, T., Kay, K. N., Nishimoto, S., &amp; Gallant, J. L. (2011). Encoding and decoding in fMRI. NeuroImage, 56(2), 400–410.">2</a>]</sup>.

The same review explains why the field builds encoding models first: an optimal decoder follows from a good encoding model, while the reverse is much harder. The first famous result was a decoder made exactly this way.

Kay and colleagues fitted encoding models of the visual cortex to 1,750 photographs, then used them to tell which of 120 new photos a person was looking at.

For one of the two people they named the right photo for 92% of the images, where chance is 0.8%<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Kay, K. N., Naselaris, T., Prenger, R. J., &amp; Gallant, J. L. (2008). Identifying natural images from human brain activity. Nature, 452, 352–355.">3</a>]</sup>. The two people in the scanner were two of the paper's authors.

Tang's decoder does the same for language, with one more piece: a language model proposes the candidate words, since
nobody can list every possible sentence the way you can list 120 photos. The top row of this picture is what we build.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/encode-decode-light.png" width="760" alt="Encoding and decoding with the same model. Encoding goes from the stimulus to the brain: the words become features, and learned weights predict each voxel&#x27;s response. Decoding goes the other way. The semantic decoder of Tang and colleagues (2023) did it by running an encoding model inside a search: a language model proposes continuations of the text decoded so far, the encoding model predicts the brain response each continuation would cause, and the candidates whose prediction is closest to the measured response are kept" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/encode-decode-dark.png" width="760" alt="Encoding and decoding with the same model. Encoding goes from the stimulus to the brain: the words become features, and learned weights predict each voxel&#x27;s response. Decoding goes the other way. The semantic decoder of Tang and colleagues (2023) did it by running an encoding model inside a search: a language model proposes continuations of the text decoded so far, the encoding model predicts the brain response each continuation would cause, and the candidates whose prediction is closest to the measured response are kept" loading="lazy">

## 2. Sixteen hours of stories heard in a scanner

The recordings are the Huth lab's public dataset, released on OpenNeuro under a CC0 licence<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. People lay in a 3 T scanner and listened to autobiographical stories from *The Moth Radio Hour* and *Modern Love*, five to fifteen minutes each, with nothing to do but listen.

Eight of them heard 27 stories, about six hours each. Three came back for fifteen sessions in all and heard 82 stories, close to sixteen hours, which is the amount Tang's decoder was trained on. The release has since grown to ten participants.

We take one of those three, UTS01. The scanner recorded the whole brain once every 2 seconds, in voxels 2.6 mm
across.

One story, `wheretheressmoke` in the dataset, was played ten times over the sessions. It is our test story,
never used to fit anything, and its ten listenings will tell us how much of the signal is repeatable at all.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # S3 drops a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                with open(part, "wb") as f:
                    shutil.copyfileobj(response, f, length=1 << 22)
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


respdict_path = fetch(f"{S3}/derivatives/respdict.json", DATA / "respdict.json")
respdict = json.loads(respdict_path.read_text())  # volumes in every scan
TEST = "wheretheressmoke"  # the story heard ten times
stories = sorted(respdict)
if SMOKE:
    stories = ["adollshouse", "againstthewind", "avatar", "buck", "legacy", TEST]
hours = sum(respdict[s] for s in stories) * 2 / 3600  # one volume every 2 seconds
print("stories:", len(stories))
print(f"scanner time with the stories: {hours:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>stories: 84
scanner time with the stories: 16.5 hours</code></pre>

Every story comes with a transcript aligned to the audio, in the TextGrid format of Praat, the phonetics program: the
start and end of every word and every phoneme. That alignment is what lets us put words and brain
volumes on one clock.

```python
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    grids = {}
    urls = [f"{S3}/derivatives/TextGrids/{s}.TextGrid" for s in stories]
    paths = [DATA / "TextGrids" / f"{s}.TextGrid" for s in stories]
    for story, path in zip(stories, pool.map(fetch, urls, paths)):
        grids[story] = path.read_text(encoding="utf-8", errors="replace")
formats = {}
for text in grids.values():
    first = text.lstrip().split("\n")[0]
    if "chronological" in first:
        kind = "chronological"
    else:
        kind = "long" if "item [" in text else "short"
    formats[kind] = formats.get(kind, 0) + 1
print("transcripts by format:", formats)
```

<pre class="tfs-printed" markdown="0"><code>transcripts by format: {&#x27;long&#x27;: 81, &#x27;chronological&#x27;: 2, &#x27;short&#x27;: 1}</code></pre>

Almost all the transcripts use Praat's long text format, with a `xmin = …` line for every number.

The others were saved in two other formats Praat can write, the short one and the "chronological" one, and a reader that only knows the first silently returns nothing for them. This one knows all three. Silences, breaths and the aligner's markers are dropped, as the lab's own code drops them.

```python
LONG = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"')


def chronological(lines):  # "tier start end" on one line, the label on the next
    names = []
    i = 3
    while lines[i].startswith('"IntervalTier"'):
        names.append(lines[i].split('"')[3])
        i += 1
    tiers = {name: [] for name in names}
    while i + 1 < len(lines) and lines[i]:
        number, start, end = lines[i].split()[:3]
        label = lines[i + 1].strip('"')
        tiers[names[int(number) - 1]].append((float(start), float(end), label))
        i += 2
    return tiers


def short(lines):  # bare values: a tier's name, its span and size, then start, end, label
    tiers, i = {}, 0
    while i < len(lines):
        if lines[i] != '"IntervalTier"':
            i += 1
            continue
        name, n = lines[i + 1].strip('"'), int(lines[i + 4])
        i += 5
        tiers[name] = []
        for _ in range(n):
            label = lines[i + 2].strip('"')
            tiers[name].append((float(lines[i]), float(lines[i + 1]), label))
            i += 3
    return tiers


def read_textgrid(text):
    text = text.replace("\r", "")
    lines = [line.strip() for line in text.split("\n")]
    if lines[0].startswith('"Praat chronological'):
        return chronological(lines)
    if "item [" not in text:
        return short(lines)
    tiers = {}  # the long format: "xmin = ", "xmax = ", "text = " for every interval
    for part in text.split('class = "IntervalTier"')[1:]:
        name = re.search(r'name = "(.*)"', part).group(1)
        tiers[name] = [(float(a), float(b), c) for a, b, c in LONG.findall(part)]
    return tiers


# silences, breaths, laughter and the aligner's own markers are not words
SKIP = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", ""}
words, phones = {}, {}
for story, text in grids.items():
    tiers = read_textgrid(text)
    words[story] = []
    for start, end, label in tiers["word"]:
        if label.lower().strip("{}").strip() not in SKIP:
            words[story].append((start, end, label.lower()))
    phones[story] = []
    for start, end, label in tiers["phone"]:
        if label.lower().strip("{}").strip() not in SKIP:
            phones[story].append((start, end, label))
print("words heard:", sum(len(w) for w in words.values()))
first = pd.DataFrame(words[TEST][:10], columns=["start, s", "end, s", "word"])
table(first.round(2))
```

<pre class="tfs-printed" markdown="0"><code>words heard: 158502</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">start, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">end, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">i</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">reached</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">secretly</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">undid</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">my</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seatbelt</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">when</td></tr></tbody></table></div>

The responses come preprocessed. Each scan was corrected for head motion, aligned to the others, detrended with a
two-minute Savitzky–Golay filter, cut by 10 volumes at each end and z-scored voxel by voxel<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Reference 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. A story is one HDF5 file, volumes by voxels; the test story's
file also keeps its ten listenings apart.

Twenty gigabytes is more than a free notebook should keep on disk, so the loader reads each file, keeps it in memory
as 16-bit floats and deletes it. For z-scored data the lost precision is a few thousandths of a standard deviation.

```python
SUBJECT = "UTS01"


def load_response(story):
    url = f"{S3}/derivatives/preprocessed_data/{SUBJECT}/{story}.hf5"
    path = fetch(url, DATA / SUBJECT / f"{story}.hf5")
    size = path.stat().st_size
    with h5py.File(path, "r") as f:
        data = f["data"][:]
        repeats = f["individual_repeats"][:] if story == TEST else None
    path.unlink()  # keep the disk free: 20 GB would not fit twice
    missing = np.isnan(data).any(0)
    data = np.nan_to_num(data).astype(np.float16)  # z-scored: 0 is the voxel's mean
    if repeats is not None:
        repeats = np.nan_to_num(repeats).astype(np.float16)
    return data, repeats, size, missing


start = time.time()
responses, downloaded, missing = {}, 0, 0
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    loaded = pool.map(load_response, stories)
    for story, (data, repeats, size, gaps) in zip(stories, loaded):
        responses[story] = data
        downloaded += size
        missing = missing | gaps
        if repeats is not None:
            test_repeats = repeats
minutes = (time.time() - start) / 60
print(f"downloaded {downloaded / 1e9:.1f} GB in {minutes:.1f} minutes")
n_voxels = responses[TEST].shape[1]
print("voxels:", n_voxels)
print("volumes of the test story:", responses[TEST].shape[0])
print("its ten listenings:", test_repeats.shape)
print("voxels with missing values in some story, set to zero:", int(np.sum(missing)))
```

<pre class="tfs-printed" markdown="0"><code>downloaded 20.1 GB in 1.4 minutes
voxels: 81126
volumes of the test story: 291
its ten listenings: (10, 291, 81126)
voxels with missing values in some story, set to zero: 10</code></pre>

## 3. What fMRI measures, the BOLD signal and the haemodynamic response

fMRI measures blood. When neurons in a patch of cortex work harder, the blood flow to that patch
rises more than their oxygen use does, so the blood there becomes more oxygenated.

Oxygenated and deoxygenated haemoglobin differ in how they distort the scanner's magnetic field, and the local signal rises by a few percent at most. That is the **BOLD** signal, *blood-oxygen-level dependent*.

It was first shown in anaesthetised rats at 7 T in 1990<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Reference 5: Ogawa, S., Lee, T. M., Kay, A. R., &amp; Tank, D. W. (1990). Brain magnetic resonance imaging with contrast dependent on blood oxygenation. PNAS, 87(24), 9868–9872.">5</a>]</sup>, and three groups published the first maps of the working human brain with it in 1992<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Reference 6: Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation. PNAS, 89(12), 5675–5679.">6</a>, <a href="#ref-7" id="cite-8" data-ref="7" aria-label="Reference 7: Ogawa, S., Tank, D. W., Menon, R., et al. (1992). Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging. PNAS, 89(13), 5951–5955.">7</a>, <a href="#ref-8" id="cite-9" data-ref="8" aria-label="Reference 8: Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., &amp; Hyde, J. S. (1992). Time course EPI of human brain function during task activation. Magnetic Resonance in Medicine, 25(2), 390–397.">8</a>]</sup>.

The signal is slow. After a brief burst of activity, BOLD peaks 4 to 6 seconds later and then dips below baseline for
a while<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Reference 9: Polimeni, J. R., &amp; Lewis, L. D. (2021). Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response. Progress in Neurobiology, 207, 102174.">9</a>, <a href="#ref-10" id="cite-11" data-ref="10" aria-label="Reference 10: Buxton, R. B. (2013). The physics of functional magnetic resonance imaging (fMRI). Reports on Progress in Physics, 76, 096601.">10</a>]</sup>.

The shape of that answer is the **haemodynamic response
function**. A story brings two or three words a second, so at any moment a voxel's signal is the sum of its answers to
the last dozen or more of them.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/bold-light.png" width="760" alt="What fMRI measures. A brief burst of neural activity at time zero is followed, after a delay, by a rise in oxygenated blood in that place, the BOLD signal. The canonical haemodynamic response peaks about 5 seconds after the event and dips below baseline around 16 seconds before it returns. The scanner samples it once every 2 seconds. Twelve seconds of a story are 31 such events, one per word, and the response is their sum" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/bold-dark.png" width="760" alt="What fMRI measures. A brief burst of neural activity at time zero is followed, after a delay, by a rise in oxygenated blood in that place, the BOLD signal. The canonical haemodynamic response peaks about 5 seconds after the event and dips below baseline around 16 seconds before it returns. The scanner samples it once every 2 seconds. Twelve seconds of a story are 31 such events, one per word, and the response is their sum" loading="lazy">

The voxels are coarse too. Logothetis estimated that *"a typical unfiltered fMRI voxel of 55 μl in size thus contains 5.5 million neurons, 2.2–5.5 × 10^10 synapses, 22 km of dendrites and 220 km of axons"*<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Reference 11: Logothetis, N. K. (2008). What we can do and what we cannot do with fMRI. Nature, 453, 869–878.">11</a>]</sup>.

Ours are a third of that volume. Whatever an encoding model finds, it finds in the pooled blood supply of a crowd.

So a model of fMRI during a story has two extra problems. The brain answers seconds late, and
every answer is smeared over the next ten seconds.

Before any of that, though, a simpler question. How much of what
the scanner records is the story at all?

```python
def correlation(a, b):  # Pearson's r of every column of a with the same column of b
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0) + 1e-8)


repeats = torch.from_numpy(test_repeats).to(device).float()  # (listenings, volumes, voxels)
rng = np.random.default_rng(SEED)
split_half = torch.zeros(n_voxels, device=device)
for _ in range(50):
    order = rng.permutation(len(repeats))
    half_a = repeats[order[:5]].mean(0)
    half_b = repeats[order[5:]].mean(0)
    split_half += correlation(half_a, half_b) / 50
split_half = split_half.cpu().numpy()
best = int(np.argmax(split_half))
print("most repeatable voxel:", best, f"split-half r = {split_half[best]:.2f}")
print(f"median voxel: r = {np.median(split_half):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>most repeatable voxel: 37233 split-half r = 0.85
median voxel: r = 0.061</code></pre>

```python
seconds = 11 + 2 * np.arange(test_repeats.shape[1])  # the volume's time in the story
fig, ax = plt.subplots(figsize=(11, 3.2))
for k in range(len(test_repeats)):
    ax.plot(seconds, test_repeats[k, :, best], color=COLORS["dec"], lw=0.7, alpha=0.25)
mean_of_ten = test_repeats[:, :, best].astype(np.float32).mean(0)
ax.plot(seconds, mean_of_ten, color=COLORS["dec"], lw=2, label="mean of ten")
ax.set_xlabel("seconds into the story")
ax.set_ylabel("response, z-score")
ax.set_xlim(seconds[0], seconds[-1])
ax.legend(loc="upper right")
ax.set_title("One voxel, ten listenings of the same story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-01.png" alt="One voxel, ten listenings of the same story" loading="lazy">

The pale lines are the ten listenings, the dark one is their mean. The voxel answers the story the same way each time, and each time with a different wobble on top.

The part that repeats is the brain's response to the story. The wobble, for any model of the story, is noise.

## 4. How much of the signal is noise

A model of the story can't predict the wobble, so the wobble caps the correlation any model can reach on the test
story. The cap is the **noise ceiling**, and it differs from voxel to voxel. Without it, an r of 0.3 means nothing:
excellent in a voxel whose ceiling is 0.35, poor in one whose ceiling is 0.9.

We estimate it the standard way. Split the ten listenings into two halves of five, correlate the halves' means, and average over 50 random splits.

That gives the reliability of a mean of five listenings, but the test uses the mean of all ten, which is more reliable. The correction is the Spearman–Brown formula, from two papers of 1910 on measuring mental abilities<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Reference 12: Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology, 3(3), 271–295.">12</a>, <a href="#ref-13" id="cite-14" data-ref="13" aria-label="Reference 13: Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology, 3(3), 296–322.">13</a>]</sup>:

$$\rho_{k} = \frac{k\,r}{1 + (k - 1)\,r}$$

Here $$r$$ is the reliability of one part, the correlation between the two halves; $$k$$ is how many such parts the final
average pools, two halves in our case; and $$\rho_k$$ is the reliability of the full average. With $$k = 2$$ the formula is
$$2r / (1 + r)$$.


The ceiling is the square root of that reliability. A model's prediction can at best equal the repeatable part of the
response, and the correlation of the repeatable part with the measured mean is $$\sqrt{\rho_k}$$<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Reference 14: Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., &amp; Schnupp, J. W. H. (2016). Measuring the performance of neural models. Frontiers in Computational Neuroscience, 10.">14</a>, <a href="#ref-15" id="cite-16" data-ref="15" aria-label="Reference 15: van Bree, S., Styrnal, M., &amp; Hebart, M. N. (2026). How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings. PLOS Computational Biology, 22(12), e1014999.">15</a>]</sup>.

Rather than trust the formula, try it on a voxel we invent, whose true signal we know.

```python
toy = np.random.default_rng(0)
signal = toy.standard_normal(300)
listenings = signal + 2.0 * toy.standard_normal((10, 300))  # noise twice as strong
half_r = np.corrcoef(listenings[:5].mean(0), listenings[5:].mean(0))[0, 1]
predicted = 2 * half_r / (1 + half_r)  # Spearman-Brown, from 5 listenings to 10
truth = np.corrcoef(signal, listenings.mean(0))[0, 1] ** 2
print(f"split-half r: {half_r:.3f}")
print(f"reliability of the mean of ten, predicted: {predicted:.3f}")
print(f"the same, measured against the true signal: {truth:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>split-half r: 0.569
reliability of the mean of ten, predicted: 0.725
the same, measured against the true signal: 0.735</code></pre>

The prediction from five-and-five halves and the reliability measured against the true signal agree, up to the
noise of 300 samples. Now the same for 81,126 real voxels.

```python
reliability = 2 * split_half / (1 + split_half)
ceiling = np.sqrt(np.clip(reliability, 0, None))  # the best r any model can reach
test_mean = test_repeats.astype(np.float32).mean(0)
print(f"ceiling of the median voxel: {np.median(ceiling):.2f}")
for threshold in [0.3, 0.5, 0.7]:
    print(f"voxels with a ceiling above {threshold}: {(ceiling > threshold).mean():.1%}")
```

<pre class="tfs-printed" markdown="0"><code>ceiling of the median voxel: 0.34
voxels with a ceiling above 0.3: 58.5%
voxels with a ceiling above 0.5: 17.7%
voxels with a ceiling above 0.7: 3.0%</code></pre>

The median voxel's ceiling is modest, and only a minority of voxels have a ceiling above 0.5. From here on those are the **reliable voxels**, and the average over them is our main number. The set is chosen from the ten listenings
alone, before any model exists, so no model can pick the voxels it happens to predict well.

### Putting voxels on a map of the cortex

A list of voxel numbers tells a reader nothing; a map of the cortex does.

The cortex is a folded sheet, and the lab reconstructed this person's sheet from an anatomical scan: a mesh along the boundary with the white matter, another along the outer, pial surface, and a version of the same mesh cut and flattened onto a plane. Every vertex of the mesh exists in all three.

For each vertex, we walk the straight line from its white-matter point to its pial point, look up the voxel at 16 even steps, and average what we find.

That puts every voxel's value on the sheet; drawing the flat mesh then shows the whole cortex of both hemispheres on a page. The lab's pycortex library does this with more care; the core of it fits in a few lines.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/surface-light.png" width="760" alt="From voxels to a flat map of the cortex. The cortex is a folded sheet a few millimetres thick between the white matter surface and the pial surface. For each point of the surface mesh, the lesson samples the line between the two surfaces at evenly spaced points, finds the voxel each point falls in, and averages their values. The same mesh, cut and flattened, gives a map of the whole cortex of one hemisphere on a page" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/surface-dark.png" width="760" alt="From voxels to a flat map of the cortex. The cortex is a folded sheet a few millimetres thick between the white matter surface and the pial surface. For each point of the surface mesh, the lesson samples the line between the two surfaces at evenly spaced points, finds the voxel each point falls in, and averages their values. The same mesh, cut and flattened, gives a map of the whole cortex of one hemisphere on a page" loading="lazy">

```python
DB = f"{S3}/derivatives/pycortex-db/{SUBJECT}"
XFM = f"transforms/{SUBJECT}_auto"
files = [f"{XFM}/mask_thick.nii.gz", f"{XFM}/matrices.xfm", "surface-info/curvature.npz",
         "overlays.svg"]
for hemi in ["lh", "rh"]:
    files += [f"surfaces/{kind}_{hemi}.gii" for kind in ["wm", "pia", "flat"]]
for name in files:
    fetch(f"{DB}/{name}", DATA / "pycortex" / name)
CORTEX = DATA / "pycortex"
mask = nib.load(CORTEX / XFM / "mask_thick.nii.gz").get_fdata().T > 0  # (z, y, x)
voxel_number = np.full(mask.shape, -1)
voxel_number[mask] = np.arange(mask.sum())
assert mask.sum() == n_voxels  # the responses are the voxels of this mask, in this order
coord = np.array(json.loads((CORTEX / XFM / "matrices.xfm").read_text())["coord"])
print("surface millimetres to voxel indices:")
print(coord.round(3))
```

<pre class="tfs-printed" markdown="0"><code>surface millimetres to voxel indices:
[[-3.8000e-01  3.7000e-02  3.0000e-03  4.3721e+01]
 [-3.7000e-02 -3.8000e-01 -1.8000e-02  3.5814e+01]
 [ 1.0000e-03 -1.8000e-02  3.8400e-01  2.2627e+01]
 [ 0.0000e+00  0.0000e+00  0.0000e+00  1.0000e+00]]</code></pre>

```python
def read_surface(kind, hemi):
    gifti = nib.load(CORTEX / "surfaces" / f"{kind}_{hemi}.gii")
    return gifti.darrays[0].data.astype(float), gifti.darrays[1].data


def line_samples(hemi, n_points=16):
    wm, _ = read_surface("wm", hemi)
    pia, _ = read_surface("pia", hemi)
    depth = np.linspace(0, 1, n_points)[:, None, None]
    points = wm[None] * (1 - depth) + pia[None] * depth  # (depth, vertex, xyz)
    ijk = np.rint(points @ coord[:3, :3].T + coord[:3, 3]).astype(int)
    x, y, z = ijk[..., 0], ijk[..., 1], ijk[..., 2]
    inside = (x >= 0) & (y >= 0) & (z >= 0)
    inside &= (x < mask.shape[2]) & (y < mask.shape[1]) & (z < mask.shape[0])
    x, y, z = np.where(inside, x, 0), np.where(inside, y, 0), np.where(inside, z, 0)
    return np.where(inside, voxel_number[z, y, x], -1)  # -1: outside the mask


curvature = np.load(CORTEX / "surface-info" / "curvature.npz")
hemis = {}
for hemi, side in [("lh", "left"), ("rh", "right")]:
    flat, faces = read_surface("flat", hemi)
    hemis[hemi] = dict(samples=line_samples(hemi), x=flat[:, 0], y=flat[:, 1], faces=faces,
                       folds=curvature[side])
hemis["lh"]["x"] -= hemis["lh"]["x"].max()  # the left hemisphere ends at x = 0
hemis["rh"]["x"] -= hemis["rh"]["x"].min()  # and the right one starts there, as in pycortex
for hemi in hemis:
    seen = (hemis[hemi]["samples"] >= 0).any(0).mean()
    print(f"{hemi}: {len(hemis[hemi]['x']):,} vertices, {seen:.1%} of them see a voxel")
```

<pre class="tfs-printed" markdown="0"><code>lh: 134,483 vertices, 100.0% of them see a voxel
rh: 134,326 vertices, 100.0% of them see a voxel</code></pre>

The flat map comes with landmarks: regions the dataset's authors outlined on this person's cortex, saved as an
Inkscape drawing on top of the flat map.

The drawing's page spans the flat cortex exactly, so its paths convert to
flat coordinates with a scale and a flip. Its paths use four SVG commands, and the reader below handles exactly those
four.

```python
TOKEN = re.compile(r"[MmLlCcZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def bezier(points, t):
    while len(points) > 1:  # de Casteljau: mix neighbours until one point is left
        points = [(1 - t) * points[k] + t * points[k + 1] for k in range(len(points) - 1)]
    return points[0]


def step(kind, relative, x, y, values):
    if relative:  # every number of a lowercase command is an offset from the current point
        values = [v + (x if k % 2 == 0 else y) for k, v in enumerate(values)]
    if kind == "C":  # a cubic curve: two control points and an end, drawn as 8 points
        controls = [np.array([x, y])] + [np.array(values[k:k + 2]) for k in (0, 2, 4)]
        points = [tuple(bezier(controls, t)) for t in np.linspace(0, 1, 9)[1:]]
    else:
        points = [(values[0], values[1])]
    return points[-1][0], points[-1][1], points
```

```python
def svg_path(d):
    tokens = TOKEN.findall(d)
    shapes, line = [], []
    x, y, start, command, i = 0.0, 0.0, (0.0, 0.0), "M", 0
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command in "Zz":
                shapes.append(line + [start])
                line = []
                x, y = start
                continue
        kind = command.upper()
        n = 6 if kind == "C" else 2
        values = [float(t) for t in tokens[i:i + n]]
        i += n
        x, y, points = step(kind, command.islower(), x, y, values)
        if kind == "M":
            if line:
                shapes.append(line)
            line, start = [], (x, y)
            command = "l" if command == "m" else "L"  # pairs after a move are lines
        line += points
    if line:
        shapes.append(line)
    return shapes
```

```python
overlay = (CORTEX / "overlays.svg").read_text(encoding="utf-8")
page_w = float(re.search(r'\swidth="([\d.]+)"', overlay).group(1))
page_h = float(re.search(r'\sheight="([\d.]+)"', overlay).group(1))


def read_layer(layer):
    part = overlay.split(f'inkscape:label="{layer}"', 1)[1]
    part = part.split('inkscape:label="labels"')[0]
    found = {}
    for name, body in re.findall(r'inkscape:label="([^"]+)"[^>]*>(.*?)</g>', part, re.S):
        for d in re.findall(r'\sd="([^"]+)"', body):
            found[name] = found.get(name, []) + svg_path(d)
    return found


all_x = np.concatenate([hemis["lh"]["x"], hemis["rh"]["x"]])
all_y = np.concatenate([hemis["lh"]["y"], hemis["rh"]["y"]])


def page_to_flat(points):  # the page spans the flat cortex exactly, with y pointing down
    points = np.array(points)
    x = all_x.min() + points[:, 0] / page_w * (all_x.max() - all_x.min())
    y = all_y.max() - points[:, 1] / page_h * (all_y.max() - all_y.min())
    return x, y


regions = read_layer("rois")
regions.pop("shapes", None)
print("regions outlined by the dataset's authors:", ", ".join(sorted(regions)))
```

<pre class="tfs-printed" markdown="0"><code>regions outlined by the dataset&#x27;s authors: AC, Broca, EBA, FEF, FFA, FO, IFSFP, IPS, M1F, M1H, OFA, PMvh, PPA, RSC, S1F, S1H, S1M, S2F, S2H, S2M, SMFA, TOS, hMT, sPMv</code></pre>

We draw a few as landmarks. AC is the auditory cortex, Broca is Broca's area and sPMv a speech region of ventral premotor cortex.

FEF, the frontal eye fields, and IPS, the intraparietal sulcus, are attention and eye-movement areas. PPA, FFA and RSC are visual regions that answer to places, faces and scenes.

```python
GAP = 14  # millimetres of page between the hemispheres
SHOWN = ["AC", "Broca", "sPMv", "IPS", "FEF", "PPA", "FFA", "RSC"]


def hex_rgb(code):
    return np.array([int(code[k:k + 2], 16) / 255 for k in (1, 3, 5)])


def course_colormap(color):  # from the page's background to one of the course's colours
    return LinearSegmentedColormap.from_list("course", [COLORS["card"], color])


def mean_of_valid(x, axis):  # NaN where nothing is valid, without numpy's warning
    valid = np.isfinite(x)
    total = np.where(valid, x, 0).sum(axis)
    count = valid.sum(axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def vertex_values(hemi, values):  # each vertex: the mean of the voxels its line passes
    samples = hemis[hemi]["samples"]
    picked = np.where(samples >= 0, values[np.maximum(samples, 0)], np.nan)
    return mean_of_valid(picked, 0)


def paint(ax, values, vmin, vmax, color):
    gyrus, sulcus = hex_rgb(COLORS["card_alt"]), hex_rgb(COLORS["grid"])
    ink = hex_rgb(color)
    for hemi, shift in [("lh", -GAP / 2), ("rh", GAP / 2)]:
        h = hemis[hemi]
        face = mean_of_valid(vertex_values(hemi, values)[h["faces"]], 1)
        strength = np.nan_to_num(np.clip((face - vmin) / (vmax - vmin), 0, 1))[:, None]
        folded = (h["folds"][h["faces"]].mean(1) > 0)[:, None]  # sulci a shade darker
        rgb = np.where(folded, sulcus, gyrus) * (1 - strength) + ink * strength
        corners = np.stack([h["x"][h["faces"]] + shift, h["y"][h["faces"]]], -1)
        ax.add_collection(PolyCollection(corners, facecolors=rgb, edgecolors=rgb, lw=0.2))
```

```python
def outline(ax, names):
    for name in names:
        for points in regions.get(name, []):
            x, y = page_to_flat(points)
            x = x + np.where(x < 0, -GAP / 2, GAP / 2)
            ax.plot(x, y, color=COLORS["ink"], lw=0.6, alpha=0.6)
            ax.text(x.mean(), y.mean(), name, fontsize=7.5, ha="center", va="center",
                    color=COLORS["ink"])


def colour_bar(ax, vmin, vmax, color, label):
    bar = ax.inset_axes([0.41, -0.05, 0.18, 0.035])
    ramp = np.linspace(0, 1, 64)[None, :, None]
    bar.imshow(hex_rgb(COLORS["card_alt"]) * (1 - ramp) + hex_rgb(color) * ramp,
               aspect="auto", extent=(vmin, vmax, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([vmin, vmax])
    bar.tick_params(labelsize=8)
    bar.grid(False)
    for spine in bar.spines.values():
        spine.set_visible(False)
    bar.set_title(label, fontsize=8.5, color=COLORS["muted"], loc="center", pad=3)
```

```python
def cortex_map(values, title, vmin, vmax, color, label, ax=None, names=SHOWN):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.2))
    paint(ax, values, vmin, vmax, color)
    outline(ax, names)
    x = np.concatenate([hemis["lh"]["x"] - GAP / 2, hemis["rh"]["x"] + GAP / 2])
    left, right = np.quantile(x, [0.0001, 0.9999])  # a few stray triangles lie far out
    ax.set_xlim(left - 4, right + 4)
    ax.set_ylim(all_y.min() - 4, all_y.max() + 4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    ax.text(left, all_y.min(), "left hemisphere", fontsize=9, color=COLORS["muted"])
    ax.text(right, all_y.min(), "right hemisphere", fontsize=9, color=COLORS["muted"],
            ha="right")
    colour_bar(ax, vmin, vmax, color, label)
    return ax


cortex_map(ceiling, "How well a perfect model of the story could predict each voxel", 0.2,
           0.8, COLORS["dec"], "noise ceiling, r")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-02.png" alt="How far a perfect model of the story could predict each voxel. On the flat maps of the left and right hemispheres, the redder the colour, the higher the noise ceiling. The auditory cortex (AC) is among the strongest, and the red patches spread far beyond it" loading="lazy">

This is a map of how strongly a story drives the cortex, before any model. The auditory cortex is brightest, as it should be: it follows the sound itself.

But the reliable patches spread far beyond it, along the temporal lobe, into the parietal cortex behind it and into the frontal lobe, in both hemispheres. Listening to a story keeps a large part of the cortex busy.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Key point</p>

A correlation between a model and a voxel means something only next to that voxel's ceiling. Most
papers report it; check that the ceiling was computed for the same data the model was tested on.
</div>

## 5. Words and brain volumes run on different clocks

The words keep their own clock: two or three a second, at irregular moments. The brain keeps another, one volume
every 2 seconds. A regression needs one row of features per volume, so the word features have to be moved onto the
scanner's clock first.

The obvious way is to sum the words that fall into each 2-second bin. It works, and it throws away *when* inside the bin a word came, so a word at the edge of a bin jumps from one volume to the next.

The Huth lab uses a smooth version: each volume takes a weighted sum of the words around its centre, with weights from a **Lanczos filter**, the ideal low-pass filter (a sinc) cut down to three lobes.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/resample-light.png" width="760" alt="Resampling words to the scanner&#x27;s clock. Words arrive at irregular times, several per second; the scanner takes a volume every 2 seconds. For each volume, a Lanczos filter, a windowed sinc with three lobes and a cutoff at the scanner&#x27;s rate, weighs the words around that moment: words near its centre count most, words a few seconds away count a little, some with negative weight, and words more than 6 seconds away not at all. The features of a volume are the weighted sum of its words&#x27; vectors" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/resample-dark.png" width="760" alt="Resampling words to the scanner&#x27;s clock. Words arrive at irregular times, several per second; the scanner takes a volume every 2 seconds. For each volume, a Lanczos filter, a windowed sinc with three lobes and a cutoff at the scanner&#x27;s rate, weighs the words around that moment: words near its centre count most, words a few seconds away count a little, some with negative weight, and words more than 6 seconds away not at all. The features of a volume are the weighted sum of its words&#x27; vectors" loading="lazy">

$$L(t) = \frac{a \sin(\pi f t)\,\sin(\pi f t / a)}{\pi^2 f^2 t^2}, \qquad L(0) = 1, \qquad L(t) = 0 \text{ for } \lvert f t\rvert > a$$

$$t$$ is the time from the volume's centre to the word, in seconds; $$f$$ is the cutoff, one cycle per volume, $$1/2$$ Hz,
so the filter's zeros fall on the centres of the neighbouring volumes; $$a = 3$$ is the number of lobes kept, so words
more than 6 seconds away get no weight.

The weights aren't normalised, and that matters: a volume where the speaker
talks fast gets a larger sum than one with a pause.

```python
TR = 2.0  # seconds between volumes


def lanczos(t, window=3, cutoff=1 / TR):
    t = np.asarray(t, dtype=np.float64) * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        w = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi ** 2 * t ** 2)
    w[t == 0] = 1.0
    w[np.abs(t) > window] = 0.0
    return w


offsets = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 7])
print("seconds from the volume:", offsets)
print("weight of a word there: ", lanczos(offsets).round(3))
```

<pre class="tfs-printed" markdown="0"><code>seconds from the volume: [0.  0.5 1.  2.  3.  4.  5.  6.  7. ]
weight of a word there:  [ 1.     0.89   0.608  0.    -0.135 -0.     0.024  0.     0.   ]</code></pre>

A word at the volume's centre counts fully, a word 2 or 4 seconds away counts nothing. In between the weight falls off, and past 2 seconds it is small and sometimes negative. Now one matrix per story: a row per volume, a column per word.

```python
def volume_times(story):  # the centre of every volume, in seconds from the story's start
    return np.arange(respdict[story]) * TR - 10 + TR / 2  # the story starts 10 s in


def middles(events):
    return np.array([(start + end) / 2 for start, end, _ in events])


TRIM = slice(10, -10)  # the lab cut 10 volumes at each end of every scan; we cut them too
resampler, phone_resampler = {}, {}
for story in stories:
    times = volume_times(story)
    resampler[story] = lanczos(times[:, None] - middles(words[story])[None, :])
    resampler[story] = resampler[story].astype(np.float32)  # half the memory of float64
    phone_resampler[story] = lanczos(times[:, None] - middles(phones[story])[None, :])
    assert resampler[story][TRIM].shape[0] == responses[story].shape[0]
print("volumes x words, the test story:", resampler[TEST].shape)
```

<pre class="tfs-printed" markdown="0"><code>volumes x words, the test story: (311, 1839)</code></pre>

The lab published its code, so we can check ours against it the way the architecture lessons check a model against
its real weights. The file is read from a fixed commit.

```python
HUTH = "https://raw.githubusercontent.com/HuthLab/deep-fMRI-dataset"
COMMIT = "eaaa5cd186e0222c374f58adf29ed13ab66cc02a"
path = fetch(f"{HUTH}/{COMMIT}/encoding/ridge_utils/interpdata.py", DATA / "interpdata.py")
spec = importlib.util.spec_from_file_location("interpdata", path)
interpdata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interpdata)
probe = np.random.default_rng(1).standard_normal((len(words[TEST]), 5))
times, mids = volume_times(TEST), middles(words[TEST])
theirs = interpdata.lanczosinterp2D(probe, mids, times, window=3)
ours = lanczos(times[:, None] - mids[None, :]) @ probe
print(f"largest difference from the lab's code: {np.abs(theirs - ours).max():.1e}")
assert np.allclose(theirs, ours, atol=1e-6)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the lab&#x27;s code: 0.0e+00</code></pre>

## 6. A first encoding model, from the rate of words

The simplest feature of speech is how much of it there is. Feed the filter a 1 for every word and it returns the word
rate at every volume, in words per volume; the same for phonemes gives the phoneme rate. Before any model, see how
the most repeatable voxel follows the word rate at different delays.

```python
word_rate = {s: (resampler[s] @ np.ones(len(words[s])))[TRIM, None] for s in stories}
phone_rate = {}
for s in stories:
    phone_rate[s] = (phone_resampler[s] @ np.ones(len(phones[s])))[TRIM, None]
low_level = {s: np.hstack([word_rate[s], phone_rate[s]]) for s in stories}
lag_r = []
for lag in range(8):  # the most repeatable voxel against the word rate, 0 to 14 s later
    x = word_rate[TEST][: len(test_mean) - lag, 0]
    y = test_mean[lag:, best]
    lag_r.append(np.corrcoef(x, y)[0, 1])
print("lag, s:      ", [2 * k for k in range(8)])
print("correlation: ", np.round(lag_r, 2))
```

<pre class="tfs-printed" markdown="0"><code>lag, s:       [0, 2, 4, 6, 8, 10, 12, 14]
correlation:  [-0.07  0.16  0.62  0.27 -0.1  -0.02  0.08 -0.01]</code></pre>

At no delay the correlation is close to zero. It peaks two volumes, about four seconds, after the words, and fades
by eight: the haemodynamic delay, read off one voxel with nothing but a word count.

### Delays instead of a fixed haemodynamic response

The correlation peaks a few seconds after the words, as the haemodynamic response says it should. One way to use that is to convolve the features with a standard response shape.

The Huth lab uses a more forgiving way: give the model several copies of the features, delayed by 1, 2, 3 and 4 volumes, and let each voxel weigh the delays itself. This is a **finite impulse response** model, and it lets voxels whose blood answers faster or slower fit their own lag.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/delays-light.png" width="760" alt="Delays instead of a fixed response shape. The features of each volume are copied four times, shifted by one to four volumes, 2 to 8 seconds, and put side by side. A voxel&#x27;s response at time t is then a weighted sum of what was heard 2, 4, 6 and 8 seconds before. Ridge regression learns the four sets of weights together, so every voxel finds its own lag, and the weights over the delays trace its haemodynamic response" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/delays-dark.png" width="760" alt="Delays instead of a fixed response shape. The features of each volume are copied four times, shifted by one to four volumes, 2 to 8 seconds, and put side by side. A voxel&#x27;s response at time t is then a weighted sum of what was heard 2, 4, 6 and 8 seconds before. Ridge regression learns the four sets of weights together, so every voxel finds its own lag, and the weights over the delays trace its haemodynamic response" loading="lazy">

```python
DELAYS = [1, 2, 3, 4]  # volumes: 2, 4, 6 and 8 seconds


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def delayed(x, delays=DELAYS):
    copies = []
    for d in delays:
        shifted = np.zeros_like(x)
        shifted[d:] = x[:len(x) - d]  # the response at t sees the words of t - d
        copies.append(shifted)
    return np.hstack(copies)


print(delayed(np.arange(1, 7, dtype=float)[:, None], [1, 2]))
```

<pre class="tfs-printed" markdown="0"><code>[[0. 0.]
 [1. 0.]
 [2. 1.]
 [3. 2.]
 [4. 3.]
 [5. 4.]]</code></pre>

### Ridge regression for 81,126 voxels at once

GPT-2's features will have 768 numbers per volume, 3,072 with the four delays. Least squares with that many weights
would fit some of the noise. **Ridge regression** adds a penalty $$\alpha$$ on the size of the weights,
which shrinks them toward zero, and the closed form barely changes:

$$\hat W = \left(X^\top X + \alpha I\right)^{-1} X^\top Y$$

$$X$$ is the features, volumes by features (3,072 columns for GPT-2); $$Y$$ is the responses, volumes by voxels (81,126
columns); $$\hat W$$ is the weights, one column per voxel. A larger $$\alpha$$ means smaller weights and a smoother,
more cautious prediction. The right $$\alpha$$ differs between voxels: a noisy voxel needs more shrinkage than a clean
one.

Solving that system separately for 81,126 voxels and 19 values of $$\alpha$$ would be slow. The eigendecomposition of
$$X^\top X$$ makes it cheap:

$$X^\top X = V \Lambda V^\top \quad\Rightarrow\quad \hat W = V\,(\Lambda + \alpha I)^{-1}\,V^\top X^\top Y$$

$$V$$ holds the eigenvectors of $$X^\top X$$ and $$\Lambda$$ its eigenvalues. Changing $$\alpha$$ changes only the diagonal
$$(\Lambda + \alpha I)^{-1}$$, a division of each row. So the expensive parts, one eigendecomposition and one product
$$V^\top X^\top Y$$, are computed once per model and serve every voxel and every $$\alpha$$.

Rather than trust the algebra, compare three ways of solving the same small problem.

```python
from sklearn.linear_model import Ridge

toy = np.random.default_rng(0)
X = toy.standard_normal((200, 6))
Y = X @ toy.standard_normal((6, 3)) + toy.standard_normal((200, 3))
alpha = 10.0
direct = np.linalg.solve(X.T @ X + alpha * np.eye(6), X.T @ Y)
lam, V = np.linalg.eigh(X.T @ X)
eigen = V @ ((V.T @ X.T @ Y) / (lam + alpha)[:, None])
library = Ridge(alpha=alpha, fit_intercept=False).fit(X, Y).coef_.T
print(f"normal equations vs eigenvectors: {np.abs(direct - eigen).max():.1e}")
print(f"normal equations vs scikit-learn: {np.abs(direct - library).max():.1e}")
assert np.allclose(direct, eigen) and np.allclose(direct, library)
```

<pre class="tfs-printed" markdown="0"><code>normal equations vs eigenvectors: 1.0e-15
normal equations vs scikit-learn: 4.4e-16</code></pre>

Each voxel picks its own $$\alpha$$ on ten training stories held out for the purpose, the **validation** stories. The weights are then refitted on all training stories with that $$\alpha$$, and the model is judged once, on the test story.

Whole stories go to each side, never shuffled volumes: neighbouring volumes are strongly correlated, and a shuffled split lets a model score by remembering its neighbours<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Reference 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

The responses are stacked once into chunks of voxels, the size the GPU takes at a time.

```python
train = [s for s in stories if s != TEST]
VALIDATION = train[::8][:10]  # these pick each voxel's alpha; the test story stays unseen
row_story = np.concatenate([[s] * responses[s].shape[0] for s in train])
on_validation = np.isin(row_story, VALIDATION)
CHUNK = 12288  # voxels on the GPU at a time
Y_train = []
for c in range(0, n_voxels, CHUNK):
    Y_train.append(np.vstack([responses[s][:, c:c + CHUNK] for s in train]))
del responses  # every story now lives in Y_train, about 4.6 GB in float16
print("training volumes:", len(row_story), "of which validation:", on_validation.sum())
print(f"that is {len(row_story) * TR / 3600:.1f} hours of listening")
ALPHAS = np.logspace(0, 6, 19)  # from 1 to a million, three steps per factor of ten
```

<pre class="tfs-printed" markdown="0"><code>training volumes: 27797 of which validation: 3202
that is 15.4 hours of listening</code></pre>

```python
def design(features, delays):
    xs = {s: delayed(zscore(features[s]), delays).astype(np.float32) for s in features}
    X = torch.from_numpy(np.vstack([xs[s] for s in train])).to(device)
    return X, torch.from_numpy(xs[TEST]).to(device)


def eigen(X):
    lam, V = torch.linalg.eigh(X.T @ X)
    return lam.clamp(min=0), V


def choose_alpha(lam, V, X_val, XtY, Y_val):  # per voxel: the alpha with the best val. r
    Z = V.T @ XtY
    XvV = X_val @ V
    best_r = torch.full((Y_val.shape[1],), -2.0, device=device)
    best_a = torch.zeros(Y_val.shape[1], dtype=torch.long, device=device)
    for i, alpha in enumerate(ALPHAS):
        r = correlation((XvV / (lam + alpha)) @ Z, Y_val)
        better = r > best_r
        best_r = torch.where(better, r, best_r)
        best_a = torch.where(better, i, best_a)
    return best_a, best_r
```

```python
def fit(features, delays=DELAYS, only=None, keep_prediction=False, keep_weights=False):
    X, X_test = design(features, delays)
    used = np.ones(len(row_story), bool) if only is None else np.isin(row_story, only)
    rows_fit = torch.from_numpy(used & ~on_validation).to(device)
    rows_val = torch.from_numpy(on_validation).to(device)
    rows_all = torch.from_numpy(used if only is not None else np.ones_like(used)).to(device)
    lam, V = eigen(X[rows_fit])
    lam2, V2 = eigen(X[rows_all])
    XteV = X_test @ V2
    alphas = torch.tensor(ALPHAS, dtype=torch.float32, device=device)
    out = {"r": [], "r_val": [], "alpha": [], "prediction": [], "weights": []}
    for c, chunk in enumerate(Y_train):
        Y = torch.from_numpy(chunk).to(device).float()
        XtY = X[rows_fit].T @ Y[rows_fit]
        best_a, best_r = choose_alpha(lam, V, X[rows_val], XtY, Y[rows_val])
        Z = V2.T @ (X[rows_all].T @ Y[rows_all])
        Z = Z / (lam2[:, None] + alphas[best_a][None, :])  # each voxel with its own alpha
        prediction = XteV @ Z
        truth = torch.from_numpy(test_mean[:, c * CHUNK:(c + 1) * CHUNK]).to(device)
        out["r"].append(correlation(prediction, truth).cpu())
        out["r_val"].append(best_r.cpu())
        out["alpha"].append(alphas[best_a].cpu())
        if keep_prediction:
            out["prediction"].append(prediction.cpu())
        if keep_weights:
            out["weights"].append((V2 @ Z).cpu())
    return {k: torch.cat(v, 1 if k in ("prediction", "weights") else 0).numpy()
            for k, v in out.items() if v}
```

```python
RELIABLE = ceiling > 0.5  # voxels with something to predict, chosen without any model
results = {}


def report(name, result):
    results[name] = result
    r = result["r"]
    top = np.sort(r)[-n_voxels // 100:].mean()
    print(f"{name}: mean r {r.mean():.3f}, on reliable voxels {r[RELIABLE].mean():.3f}, "
          f"best 1% of voxels {top:.3f}")


start = time.time()
report("word rate", fit(word_rate))
report("word and phoneme rate", fit(low_level))
print(f"two fits in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>word rate: mean r 0.033, on reliable voxels 0.077, best 1% of voxels 0.408
word and phoneme rate: mean r 0.042, on reliable voxels 0.106, best 1% of voxels 0.449
two fits in 5 s</code></pre>

Averaged over all 81,126 voxels the correlations are small, because most voxels have nothing a word count could predict. On the reliable voxels they are larger, and in the best one percent, which follow the rhythm of the story, word rate alone does respectably.

Phonemes add a little. Neither number knows a single word's meaning, and that is why they are the floor every richer model has to clear.


Now the delays themselves. Give the model eleven of them, 0 to 20 seconds, and look at the weights it learns for
word rate in the voxels it predicts best on the validation stories.

```python
long_delays = list(range(11))  # 0 to 20 seconds
fir = fit(word_rate, delays=long_delays, keep_weights=True)
voxels = np.argsort(-fir["r_val"])[:500]  # the best by validation, not by the test story
kernel = fir["weights"][:, voxels].mean(1)
kernel = kernel / np.abs(kernel).max()
t = np.arange(0, 20.1, 0.1)
canonical = t ** 5 * np.exp(-t) / 120 - t ** 15 * np.exp(-t) / (6 * 1307674368000)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(t, canonical / canonical.max(), color=COLORS["muted"], lw=1.5, ls="--",
        label="SPM's canonical response")
ax.plot([2 * d for d in long_delays], kernel, color=COLORS["att"], marker="o",
        label="learned from word rate")
ax.axhline(0, color=COLORS["grid"], lw=1)
ax.set_xlabel("seconds after a word")
ax.set_title("The model finds the haemodynamic response on its own")
ax.legend()
plt.show()
peak = 2 * long_delays[int(np.argmax(kernel))]
print("learned peak:", peak, "s")
```

<img class="tfs-output" src="/assets/posts/cog/01/output-03.png" alt="The model finds the haemodynamic response on its own" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>learned peak: 4 s</code></pre>

Nobody told the model about blood. Given eleven delays, it puts the largest weight 4 seconds after the word, a second
before SPM's curve peaks, and swings below zero sooner, though that curve was fitted to entirely different
experiments. With four delays, 2 to 8 seconds, every voxel has room for its own version of this shape.

```python
title = "Word and phoneme rate predict the auditory cortex and little else"
cortex_map(results["word and phoneme rate"]["r"], title, 0.05, 0.5, COLORS["att"],
           "r on the test story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-04.png" alt="Word and phoneme rate predict the auditory cortex and little else" loading="lazy">

Word and phoneme rate light up the auditory cortex of both hemispheres and almost nothing else. These regions follow the sound of speech, and they set the bar for everything that follows.

<div class="callout" markdown="1">
<p class="callout-label">For engineers</p>

This is the whole engine behind "brain scores". One eigendecomposition per set of features
serves all 81,126 voxels and all 19 penalties, because the voxels share $$X$$ and differ only in $$Y$$ and in
$$\alpha$$. Two fits of the whole cortex take seconds on a free GPU.
</div>

## 7. GPT-2's features predict the language network

Now the features that made encoding models famous. GPT-2 came out of OpenAI in February 2019<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Reference 17: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., &amp; Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.">17</a>]</sup>.

The smallest version has 12 layers of 768 numbers and about 124 million parameters; the paper says 117 million, and OpenAI later admitted that its counts were wrong. Every layer gives a vector for every token, and every vector has seen all the tokens before it.

A word becomes the vector of its last token, at one layer.

The transcripts have no capital letters and no
punctuation, so GPT-2 reads the story the way the aligner wrote it down: lowercase words separated by spaces.

```python
def word_tokens(tokenizer, story):  # token ids of the story, and where each word ends
    ids, ends = [], []
    for i, (_, _, w) in enumerate(words[story]):
        first_word_bare = i == 0 and tokenizer.bos_token_id is None
        text = w if first_word_bare else " " + w
        ids += tokenizer(text, add_special_tokens=False).input_ids
        ends.append(len(ids) - 1)
    return ids, np.array(ends)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
ids, ends = word_tokens(tokenizer, TEST)
shown = ids[:16]
last_of_word = set(ends.tolist())
token_chips([[tokenizer.decode([i]) for i in shown]], ids=[shown],
            strong=lambda row, col, token: col in last_of_word, max_width=700)
print("tokens per word in the test story:", round(len(ids) / len(ends), 2))
```

<pre class="tfs-printed" markdown="0"><code>tokens per word in the test story: 1.07</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-05.png" alt="The first sixteen tokens of the test story. Under each is the token&#x27;s number, and the last token of every word is filled: undid splits into und and id, and seatbelt into seat and belt" loading="lazy">

Most words are a single token; a long or rare one splits into two. The word's vector is taken at its last token,
the highlighted chip, the first point where the model has read the whole word.

```python
def batch_of(sequences):  # right-padded ids and the mask that hides the padding
    n = max(len(x) for x in sequences)
    ids = torch.zeros((len(sequences), n), dtype=torch.long)
    mask = torch.zeros((len(sequences), n), dtype=torch.long)
    for j, x in enumerate(sequences):
        ids[j, :len(x)] = torch.tensor(x)
        mask[j, :len(x)] = 1
    return ids.to(device), mask.to(device)


def windows(n_tokens, body, stride):  # (start, first kept, end) of every window
    starts = list(range(0, max(1, n_tokens - (body - stride)), stride))
    spans = []
    for k, s in enumerate(starts):
        keep = 0 if k == 0 else body - stride  # later windows keep only their last tokens
        spans.append((s, s + keep, min(s + body, n_tokens)))
    return spans


print(windows(1200, 511, 256))
```

<pre class="tfs-printed" markdown="0"><code>[(0, 0, 511), (256, 511, 767), (512, 767, 1023), (768, 1023, 1200)]</code></pre>

A story is longer than GPT-2's window of 1,024 tokens, and a word near its end should still see what came before. So the story goes through in overlapping windows of 511 tokens plus GPT-2's start token, one every 256 tokens.

Each window after the first keeps only its last 256 positions, so every word, except near the start of the story, sees at least 255 tokens before it, a couple of hundred words.

```python
def story_states(model, tokenizer, story, layers, body=511, stride=256, batch=8, half=True):
    ids, ends = word_tokens(tokenizer, story)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    states = np.zeros((len(layers), len(ids), model.config.hidden_size), np.float32)
    spans = windows(len(ids), body, stride)
    for b in range(0, len(spans), batch):
        group = spans[b:b + batch]
        inputs, mask = batch_of([bos + ids[s:e] for s, _, e in group])
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, (s, k, e) in enumerate(group):
            for li, layer in enumerate(layers):
                h = hidden.hidden_states[layer][j, len(bos) + k - s:len(bos) + e - s]
                states[li, k:e] = h.float().cpu().numpy()
    return states[:, ends]  # one vector per word: the state at its last token


def features(name, layers, model=None, half=True):
    tokenizer = AutoTokenizer.from_pretrained("gpt2" if model is not None else name)
    if model is None:
        model = AutoModel.from_pretrained(name).to(device).eval()
    out = {layer: {} for layer in layers}
    for story in stories:
        states = story_states(model, tokenizer, story, layers, half=half)
        assert np.isfinite(states).all(), f"{name} overflowed in float16 on {story}"
        for li, layer in enumerate(layers):
            out[layer][story] = (resampler[story] @ states[li])[TRIM]
    return out


start = time.time()
gpt2 = features("gpt2", list(range(13)))
print(f"GPT-2's 13 layers for every word of every story: {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2&#x27;s 13 layers for every word of every story: 37 s</code></pre>

```python
start = time.time()
for layer in gpt2:
    report(f"GPT-2 layer {layer}", fit(gpt2[layer]))
print(f"13 models of 81,126 voxels in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 0: mean r 0.114, on reliable voxels 0.254, best 1% of voxels 0.586
GPT-2 layer 1: mean r 0.122, on reliable voxels 0.263, best 1% of voxels 0.584
GPT-2 layer 2: mean r 0.126, on reliable voxels 0.271, best 1% of voxels 0.594
GPT-2 layer 3: mean r 0.117, on reliable voxels 0.269, best 1% of voxels 0.589
GPT-2 layer 4: mean r 0.117, on reliable voxels 0.274, best 1% of voxels 0.588
GPT-2 layer 5: mean r 0.113, on reliable voxels 0.275, best 1% of voxels 0.590
GPT-2 layer 6: mean r 0.112, on reliable voxels 0.276, best 1% of voxels 0.587
GPT-2 layer 7: mean r 0.114, on reliable voxels 0.283, best 1% of voxels 0.594
GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587
GPT-2 layer 9: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 10: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 11: mean r 0.106, on reliable voxels 0.273, best 1% of voxels 0.572
GPT-2 layer 12: mean r 0.102, on reliable voxels 0.265, best 1% of voxels 0.562
13 models of 81,126 voxels in 244 s</code></pre>

Every layer of GPT-2 beats the word rate by a wide margin. To see which layer does best, and against what, draw them all with two references. One is the same network with random weights, never trained on any text.

The other is English1000, the word embedding behind the semantic maps that Huth and colleagues drew in 2016: each word described by how often it occurs near 985 common English words<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Reference 18: Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., &amp; Gallant, J. L. (2016). Natural speech reveals the semantic maps that tile human cerebral cortex. Nature, 532, 453–458.">18</a>]</sup>.

```python
torch.manual_seed(SEED)
random_gpt2 = GPT2Model(GPT2Config()).to(device).eval()  # the architecture, never trained
UNTRAINED = [0, 2, 4, 6, 8, 10, 12]  # every second layer is enough to see the shape
untrained = features("gpt2-untrained", UNTRAINED, model=random_gpt2)
for layer in untrained:
    report(f"untrained layer {layer}", fit(untrained[layer]))
del random_gpt2, untrained
```

<pre class="tfs-printed" markdown="0"><code>untrained layer 0: mean r 0.067, on reliable voxels 0.163, best 1% of voxels 0.468
untrained layer 2: mean r 0.074, on reliable voxels 0.156, best 1% of voxels 0.493
untrained layer 4: mean r 0.073, on reliable voxels 0.152, best 1% of voxels 0.502
untrained layer 6: mean r 0.074, on reliable voxels 0.148, best 1% of voxels 0.502
untrained layer 8: mean r 0.074, on reliable voxels 0.142, best 1% of voxels 0.488
untrained layer 10: mean r 0.076, on reliable voxels 0.144, best 1% of voxels 0.486
untrained layer 12: mean r 0.075, on reliable voxels 0.141, best 1% of voxels 0.479</code></pre>

```python
path = fetch(f"{S3}/derivatives/english1000sm.hf5", DATA / "english1000sm.hf5")
with h5py.File(path, "r") as f:
    table_1000 = f["data"][:].T.astype(np.float32)  # (words, 985)
    vocab = {w.decode(): i for i, w in enumerate(f["vocab"][:])}
english1000 = {}
for story in stories:
    vectors = np.zeros((len(words[story]), table_1000.shape[1]), np.float32)
    for i, (_, _, w) in enumerate(words[story]):
        if w in vocab:  # a word outside the 10,470 of the vocabulary stays a zero vector
            vectors[i] = table_1000[vocab[w]]
    english1000[story] = (resampler[story] @ vectors)[TRIM]
report("English1000", fit(english1000))
```

<pre class="tfs-printed" markdown="0"><code>English1000: mean r 0.077, on reliable voxels 0.220, best 1% of voxels 0.500</code></pre>

```python
layers = list(range(13))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(layers, [results[f"GPT-2 layer {k}"]["r"][RELIABLE].mean() for k in layers],
        color=COLORS["enc"], marker="o", label="GPT-2")
random_scores = [results[f"untrained layer {k}"]["r"][RELIABLE].mean() for k in UNTRAINED]
ax.plot(UNTRAINED, random_scores, color=COLORS["muted"], marker="o", ls="--",
        label="the same network, untrained")
baselines = [("English1000", COLORS["data"]), ("word and phoneme rate", COLORS["dec"])]
for name, color in baselines:
    ax.axhline(results[name]["r"][RELIABLE].mean(), color=color, lw=1.5, label=name)
ax.set_xticks(layers)
ax.set_xlabel("layer (0 is the embedding)")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Which layer of GPT-2 predicts the brain best")
ax.legend(fontsize=9, ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-06.png" alt="Which layer of GPT-2 predicts the brain best" loading="lazy">

Three things in one picture. The embedding layer alone, a lookup table that knows nothing of context, already beats English1000. The middle layers beat both, and the last layers fall back: the network is most like the cortex halfway through its depth.

Caucheteux and King found the same in 100 people reading sentences in Dutch: *"the best brain-mapping are obtained from the middle layers"*<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Reference 19: Caucheteux, C., &amp; King, J.-R. (2022). Brains and algorithms partially converge in natural language processing. Communications Biology, 5, 134.">19</a>]</sup>. A common reading is that the last layers specialise in guessing the next token, while the middle ones keep more of what the text is about.

The untrained network is the surprise. It has never read a word, and it still clears the word and phoneme rates,
because even random layers mix each word with its neighbours, and that mix carries the rhythm of the speech and
which words come back.

Schrimpf and colleagues saw this across 43 models: *"untrained GPT2-xl achieves an average
predictivity of ∼51%, only ∼20% lower than the trained network"*<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Reference 20: Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). The neural architecture of language: integrative modeling converges on predictive processing. PNAS, 118(45), e2105646118.">20</a>]</sup>. Here the gap is larger, and the trained layers win clearly. Training on text adds a lot, and the untrained curve shows how much of the score comes without any.

The best layer is picked on the validation stories, so the test story still chooses nothing.

```python
scores = {k: results[f"GPT-2 layer {k}"]["r_val"][RELIABLE].mean() for k in layers}
BEST = max(scores, key=scores.get)  # chosen on validation stories, never on the test one
best_fit = fit(gpt2[BEST], keep_prediction=True)
report(f"GPT-2 layer {BEST}", best_fit)
cortex_map(best_fit["r"], f"GPT-2's layer {BEST} predicts most of the cortex a story moves",
           0.05, 0.5, COLORS["att"], "prediction r on the test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-07.png" alt="GPT-2&#x27;s layer 8 predicts a large part of the cortex that responds to the story. On the flat maps of the two hemispheres violet is the correlation on the test story: it surrounds the auditory cortex (AC) and spreads over the temporal, parietal and frontal lobes" loading="lazy">

Where word rate lit up the auditory cortex alone, GPT-2 predicts a large part of the cortex the ceiling map showed
responding to the story: around the auditory cortex, along the temporal lobe, into the parietal cortex and the
frontal lobe, in both hemispheres. That is the territory of language and meaning that many labs have mapped with
very different methods.

```python
low_r = results["word and phoneme rate"]["r"]
candidates = np.nonzero(RELIABLE)[0]
auditory = candidates[np.argmax(low_r[candidates])]  # where word rate alone does best
semantic = candidates[np.argmax(best_fit["r"][candidates] - low_r[candidates])]
fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for ax, voxel, name in [(axes[0], auditory, "a voxel word rate predicts well"),
                        (axes[1], semantic, "a voxel only GPT-2 predicts")]:
    ax.plot(seconds, zscore(test_mean[:, voxel]), color=COLORS["dec"], lw=1.6,
            label="measured")
    ax.plot(seconds, zscore(best_fit["prediction"][:, voxel]), color=COLORS["enc"], lw=1.6,
            label="GPT-2's prediction")
    ax.set_title(f"{name}: r = {best_fit['r'][voxel]:.2f}, ceiling {ceiling[voxel]:.2f}")
axes[0].legend(loc="upper right", ncol=2)
axes[1].set_xlabel("seconds into the test story")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-08.png" alt="One voxel lives on the rhythm of speech and the other on the content of the story. Red is the response measured during the test story, green GPT-2&#x27;s prediction. Above, a voxel the word and phoneme rates predict well, with r = 0.71 and a ceiling of 0.94; below, one only GPT-2 predicts, with r = 0.54 and a ceiling of 0.73" loading="lazy">

Two voxels from the map. The first is the reliable voxel that word and phoneme rates predict best, and GPT-2 follows it closely: its job is the sound of the words.

The second is the voxel where GPT-2 gains the most over the rates, and its response follows the model's prediction where the rates had little to say. Something in what the story says drives it.

```python
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.hexbin(ceiling, best_fit["r"], gridsize=60, bins="log", mincnt=1,
          cmap=course_colormap(COLORS["att"]))
ax.plot([0, 1], [0, 1], color=COLORS["muted"], lw=1, ls="--")
ax.set_xlim(0, 1)
ax.set_ylim(-0.2, 1)
ax.set_xlabel("noise ceiling")
ax.set_ylabel("GPT-2's r on the test story")
ax.set_title("How close the model gets to the ceiling")
plt.show()
share = (best_fit["r"][RELIABLE] ** 2).sum() / (ceiling[RELIABLE] ** 2).sum()
print(f"explainable variance of the reliable voxels that GPT-2 explains: {share:.0%}")
```

<img class="tfs-output" src="/assets/posts/cog/01/output-09.png" alt="How close the model gets to the ceiling" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>explainable variance of the reliable voxels that GPT-2 explains: 27%</code></pre>

Each hexagon counts voxels. Almost none of the reliable ones rise above the diagonal, as none should, and in the best voxels the model gets close to it. On the left, where the ceiling is low, quite a few do, because there both the ceiling and r are measured with a large error. The printed share sums over the reliable voxels: of the variance a perfect model of the story could
explain there, this is how much one layer of the smallest GPT-2 explains.

## 8. How much of the score is the rate of words

A high correlation still has one check to pass. Feghhi and colleagues took a popular dataset of sentences and found that most of what GPT2-XL predicted there was explained by sentence length, position in the passage and plain word embeddings<sup class="cite">[<a href="#ref-16" id="cite-22" data-ref="16" aria-label="Reference 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

Our stories have their own trivial features, and the first of them is the tempo of speech, which GPT-2's vectors partly encode.

The check is **variance partitioning**. Fit the rates alone, GPT-2 alone and both together. What the joint model
explains beyond the rates is the part only GPT-2 contributes:

$$R^2_{\text{GPT-2 only}} = R^2_{\text{both}} - R^2_{\text{rates}}$$

```python
joint = {s: np.hstack([gpt2[BEST][s], low_level[s]]) for s in stories}
report("GPT-2 and the rates together", fit(joint))
del joint


def r2(name):  # signed: a model worse than a constant gets a negative share
    r = results[name]["r"]
    return np.sign(r) * r ** 2


unique = r2("GPT-2 and the rates together") - r2("word and phoneme rate")
both = r2("GPT-2 and the rates together")
shared = r2("word and phoneme rate") + r2(f"GPT-2 layer {BEST}") - both
print(f"reliable voxels, variance explained only by GPT-2: {unique[RELIABLE].mean():.3f}")
print(f"reliable voxels, variance the rates and GPT-2 share: {shared[RELIABLE].mean():.3f}")
cortex_map(unique, "What GPT-2 explains beyond the rate of words and phonemes", 0.0, 0.2,
           COLORS["att"], "unique R², test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 and the rates together: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.589
reliable voxels, variance explained only by GPT-2: 0.075
reliable voxels, variance the rates and GPT-2 share: 0.027</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-10.png" alt="What GPT-2 explains beyond the rates of words and phonemes. On the flat maps of the two hemispheres violet is the variance only GPT-2 explains: it surrounds the auditory cortex (AC), almost empty inside, and appears again in the parietal cortex and in the frontal one, near Broca&#x27;s area" loading="lazy">

The rates and GPT-2 share only a small part of the variance. Most of what GPT-2 explains on the reliable voxels, nearly three times the shared part, it explains alone.

On the map, that part lies around the auditory cortex: along the temporal lobe, in the parietal cortex and in the frontal lobe near Broca's area. Inside the auditory cortex the rates had already done most of the work.

On this dataset, then, the tempo of speech accounts for a small part of GPT-2's score. That holds for these stories and this listener. On the sentences Feghhi studied the answer was the opposite, so the check belongs in every study.

## 9. Longer context helps the regions further from the ear

GPT-2's vector for a word depends on the words before it. How many of them matter to the brain?

Here GPT-2 sees $$n$$ words, from 1 to 64, the word itself included, by running once per word, and the sliding window above stands for the longest context, a couple of hundred words. The layer is the best one from before.

Context in the brain has a known geography. Lerner and colleagues played people a story scrambled at the level of words, sentences and paragraphs and found that *"in early auditory cortices (A1+), brain responses were driven mainly by the momentary incoming input"*, while parietal and frontal areas *"responded reliably only when intact paragraphs were heard in a meaningful sequence"*<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Reference 21: Lerner, Y., Honey, C. J., Silbert, L. J., &amp; Hasson, U. (2011). Topographic mapping of a hierarchy of temporal receptive windows using a narrated story. Journal of Neuroscience, 31(8), 2906–2915.">21</a>]</sup>.

Jain and Huth saw the same with a language model's context: *"voxels in low-level language areas (AC) prefer short context, while voxels in higher-level language areas prefer long"*<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Reference 22: Jain, S., &amp; Huth, A. G. (2018). Incorporating context into language encoding models for fMRI. NeurIPS 2018.">22</a>]</sup>.

```python
def window_states(model, tokenizer, story, layer, n_words, batch=512):
    pieces = []
    for _, _, w in words[story]:
        pieces.append(tokenizer(" " + w, add_special_tokens=False).input_ids)
    sequences = []
    for i in range(len(pieces)):
        sequence = [tokenizer.bos_token_id]
        for j in range(max(0, i - n_words + 1), i + 1):  # the word and the n - 1 before it
            sequence += pieces[j]
        sequences.append(sequence)
    states = np.zeros((len(sequences), model.config.hidden_size), np.float32)
    for b in range(0, len(sequences), batch):
        group = sequences[b:b + batch]
        inputs, mask = batch_of(group)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, sequence in enumerate(group):
            last = hidden.hidden_states[layer][j, len(sequence) - 1]  # the word's end
            states[b + j] = last.float().cpu().numpy()
    return states


model = AutoModel.from_pretrained("gpt2").to(device).eval()
CONTEXTS = [1, 4, 16, 64] if not SMOKE else [1, 4]
for n_words in CONTEXTS:
    context = {s: (resampler[s] @ window_states(model, tokenizer, s, BEST, n_words))[TRIM]
               for s in stories}
    report(f"context of {n_words} words", fit(context))
del model, context
```

<pre class="tfs-printed" markdown="0"><code>context of 1 words: mean r 0.082, on reliable voxels 0.230, best 1% of voxels 0.536
context of 4 words: mean r 0.091, on reliable voxels 0.250, best 1% of voxels 0.537
context of 16 words: mean r 0.098, on reliable voxels 0.262, best 1% of voxels 0.545
context of 64 words: mean r 0.102, on reliable voxels 0.269, best 1% of voxels 0.561</code></pre>

```python
names = [f"context of {n} words" for n in CONTEXTS] + [f"GPT-2 layer {BEST}"]
labels = [str(n) for n in CONTEXTS] + ["≥ 256"]
by_context = np.stack([results[name]["r"] for name in names])  # (contexts, voxels)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(range(len(names)), by_context[:, RELIABLE].mean(1), color=COLORS["enc"], marker="o")
ax.set_xticks(range(len(names)), labels)
ax.set_xlabel("words of context GPT-2 sees, ≥ 256 tokens for the sliding window")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("More context, better predictions")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-11.png" alt="More context, better predictions" loading="lazy">

Every step up in context helps: one word, four, sixteen, sixty-four, and the sliding window with a couple of hundred words behind each one beats them all. Jain and Huth's LSTM stopped gaining after 10 to 15 words of context.

GPT-2 keeps gaining far beyond that: the brain's responses still carry information about words heard a minute or more earlier, and a model that keeps those words predicts the brain better.

## 10. Bigger models and more hours of data

Two dials are left, the size of the model and the amount of data. Antonello, Vaidya and Huth turned both on this dataset's long-scanned listeners.

Going from 125 million to 30 billion parameters raised encoding performance by about 15%, roughly 4.4% for every tenfold increase in size, with a plateau beyond about 30 billion. Every tenfold increase in the number of training stories raised it by 122%<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Reference 23: Antonello, R., Vaidya, A., &amp; Huth, A. G. (2023). Scaling laws for language encoding models in fMRI. NeurIPS 2023.">23</a>]</sup>.

Our budget is a free T4, so the sizes stop at GPT-2 XL, 1.5 billion parameters. Each larger model gets two layers,
at a half and at two thirds of its depth, where the best layers of the small one lie.

A model of 2024, Qwen2.5 with
half a billion parameters, stands in for the generation after GPT-2.

To fit them on a T4 in reasonable time, the GPT-2
models run in 16-bit floats; Qwen2.5 runs in 32-bit.

```python
# two layers per model, at a half and two thirds of its depth, where GPT-2's best layers lie
SIZES = {"gpt2": (124e6, None), "gpt2-medium": (355e6, [12, 16]),
         "gpt2-large": (774e6, [18, 24]), "gpt2-xl": (1558e6, [24, 32]),
         "Qwen/Qwen2.5-0.5B": (494e6, [12, 16])}
best_by_size = {"gpt2": results[f"GPT-2 layer {BEST}"]["r"][RELIABLE].mean()}
for name, (_, chosen) in SIZES.items():
    if chosen is None or SMOKE:
        continue
    start = time.time()
    model_features = features(name, chosen, half=name.startswith("gpt2"))  # Qwen: float32
    for layer in chosen:
        report(f"{name} layer {layer}", fit(model_features[layer]))
    tried = [results[f"{name} layer {k}"]["r"][RELIABLE].mean() for k in chosen]
    best_by_size[name] = max(tried)
    print(f"{name}: {time.time() - start:.0f} s")
    del model_features
    shutil.rmtree(Path.home() / ".cache" / "huggingface" / "hub", ignore_errors=True)
```

<pre class="tfs-printed" markdown="0"><code>gpt2-medium layer 12: mean r 0.118, on reliable voxels 0.290, best 1% of voxels 0.588
gpt2-medium layer 16: mean r 0.120, on reliable voxels 0.297, best 1% of voxels 0.597
gpt2-medium: 92 s
gpt2-large layer 18: mean r 0.131, on reliable voxels 0.303, best 1% of voxels 0.605
gpt2-large layer 24: mean r 0.128, on reliable voxels 0.303, best 1% of voxels 0.600
gpt2-large: 140 s
gpt2-xl layer 24: mean r 0.124, on reliable voxels 0.303, best 1% of voxels 0.606
gpt2-xl layer 32: mean r 0.119, on reliable voxels 0.298, best 1% of voxels 0.602
gpt2-xl: 213 s
Qwen/Qwen2.5-0.5B layer 12: mean r 0.117, on reliable voxels 0.293, best 1% of voxels 0.596
Qwen/Qwen2.5-0.5B layer 16: mean r 0.117, on reliable voxels 0.296, best 1% of voxels 0.591
Qwen/Qwen2.5-0.5B: 174 s</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.5, 3.4))
gpt2_family = [n for n in ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
               if n in best_by_size]
ax.plot([SIZES[n][0] for n in gpt2_family], [best_by_size[n] for n in gpt2_family],
        color=COLORS["enc"], marker="o", label="GPT-2, best of the layers tried")
for name in best_by_size:
    if name.startswith("Qwen"):
        ax.plot(SIZES[name][0], best_by_size[name], color=COLORS["att"], marker="D", ls="",
                label="Qwen2.5-0.5B, trained in 2024")
ax.set_xscale("log")
ax.set_xlabel("parameters")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Bigger language models predict the brain a little better")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-12.png" alt="Bigger language models predict the brain a little better" loading="lazy">

A model twelve times larger predicts the brain a little better, and the gain stops between GPT-2 Large and XL. Qwen2.5,
trained on far more text, lands where a GPT-2 of its size does. The gains are real and small, in line with
Antonello's few percent per tenfold increase.

The other dial is data. The same features from the smallest GPT-2, the same penalties, and training sets of 5 to
73 stories, drawn at random from the stories that are neither validation nor test.

```python
pool = [s for s in train if s not in VALIDATION]
order = list(np.random.default_rng(SEED).permutation(pool))
amounts = [5, 10, 20, 40, len(pool)] if not SMOKE else [2]
by_amount = []
for k in amounts:
    result = fit(gpt2[BEST], only=order[:k])
    hours_used = np.isin(row_story, order[:k]).sum() * TR / 3600
    by_amount.append((hours_used, result["r"][RELIABLE].mean()))
    print(f"{k} stories, {hours_used:.1f} h: r, reliable voxels {by_amount[-1][1]:.3f}")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(*zip(*by_amount), color=COLORS["enc"], marker="o")
ax.set_xscale("log")
ax.set_xlabel("hours of one person's fMRI in training")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Every doubling of the data still helps")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>5 stories, 1.1 h: r, reliable voxels 0.205
10 stories, 2.0 h: r, reliable voxels 0.229
20 stories, 3.8 h: r, reliable voxels 0.255
40 stories, 7.3 h: r, reliable voxels 0.262
73 stories, 13.7 h: r, reliable voxels 0.279</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-13.png" alt="Every doubling of the data still helps" loading="lazy">

This is the steepest curve in the lesson. Every doubling of the hours of one person's fMRI still raised the score,
and the curve bends without stopping. Thirteen times more data did several times more for the model than twelve times
more parameters.

<div class="callout" markdown="1">
<p class="callout-label">For psychologists</p>

An encoding model is fitted to one brain. The decoder of Tang and colleagues needed about
sixteen hours per person, and on other people's brains it was barely above chance. The curve above is why the
field keeps scanning the same few people for longer instead of more people for less.
</div>

## 11. Which twenty seconds of the story were they hearing?

Back to the question from the start. Cut the test story into pieces of 10 or 20 seconds.

For every piece the person heard, compare their measured response with the response the model predicts for every piece, and pick the closest. Chance is one in the number of pieces.

Two details keep it honest. The voxels are the 5,000 best predicted on the validation stories, so the test story
chooses nothing. And the brain data is either the mean of ten listenings or a single listening, which is all a real
decoder would ever get.

```python
chosen = np.argsort(-best_fit["r_val"])[:5000]  # picked on validation stories, not the test


def pieces(x, length):
    n = len(x) // length
    cut = x[:n * length, chosen]
    return [cut[k * length:(k + 1) * length].ravel() for k in range(n)]


def identify(measured, predicted, length):  # every heard piece against every predicted one
    heard, guessed = pieces(measured, length), pieces(predicted, length)
    similarity = np.zeros((len(heard), len(guessed)))
    for i in range(len(heard)):
        for j in range(len(guessed)):
            similarity[i, j] = np.corrcoef(heard[i], guessed[j])[0, 1]
    accuracy = (similarity.argmax(1) == np.arange(len(heard))).mean()
    return similarity, accuracy


rates_fit = fit(low_level, keep_prediction=True)
single = test_repeats[0].astype(np.float32)  # the first listening only
rows = []
for length in [5, 10]:  # 10 and 20 seconds
    n = len(test_mean) // length
    row = {"piece": f"{length * TR:.0f} s", "candidates": n, "chance": f"{1 / n:.1%}"}
    for name, model_fit in [("rates", rates_fit), ("GPT-2", best_fit)]:
        for heard, response in [("one listening", single), ("ten", test_mean)]:
            _, accuracy = identify(response, model_fit["prediction"], length)
            row[f"{name}, {heard}"] = f"{accuracy:.0%}"
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">candidates</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">chance</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, ten</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, ten</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">29%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">38%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">79%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">81%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">20 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.4%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">55%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">69%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td></tr></tbody></table></div>

```python
similarity, accuracy = identify(single, best_fit["prediction"], 10)
fig, ax = plt.subplots(figsize=(5.4, 4.8))
ax.imshow(similarity, cmap=course_colormap(COLORS["att"]))
ax.scatter(similarity.argmax(1), range(len(similarity)), s=14, color=COLORS["dec"],
           label="the model's choice")
ax.set_xlabel("predicted piece")
ax.set_ylabel("piece the person heard")
ax.set_title(f"One listening, 20-second pieces: {accuracy:.0%} found")
ax.grid(False)
ax.legend(loc="lower left", fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/output-14.png" alt="From a single listening the model recognises almost every 20-second fragment. Rows are the fragments the person heard, columns the predicted ones, and the red dot is the model&#x27;s choice. All dots but the one in the last row lie on the diagonal, 97% correct" loading="lazy">

From one listening, GPT-2's predictions find the right twenty seconds out of 29 almost every time, and the right ten seconds out of 58 most of the time.

The rates do far better than chance too, since the tempo of a story is a fingerprint of its own, but GPT-2 leaves them well behind on the short pieces. Averaging ten listenings barely helps it: a single listening already holds most of what the model can use.

This is identification, a choice among pieces that are known in advance, and it is much easier than writing down
what someone heard. Tang's decoder had to generate the candidates itself. Both rest on the same thing, though: an
encoding model fitted to one person's sixteen hours, which is also why the privacy experiments came out as they did.

<div class="callout" markdown="1">
<p class="callout-label">Privacy</p>

Cooperation is built into the method. The model needs many hours of a person lying still and
listening, it is fitted to that person's brain alone, and in Tang's experiments a listener who silently named
animals brought decoding down to almost nothing. The authors' own caveat is the line worth remembering.
</div>

<blockquote class="pull" markdown="1">
future developments might enable decoders to bypass these requirements.

<cite>Tang et al., 2023</cite>
</blockquote>

## What this lesson adds to the map of the mind

The course ends every lesson with the same card: the claim it tested, the evidence for and against it, and where the
claim stands. For this one the claim is that language models are good models of the brain's language system.

The evidence for it is strong and now reproduced on your screen. Features from a network trained only to predict the next word predict a large part of the cortex a story drives, far better than word rate or a classic word embedding, and they are good enough to tell which moment of a new story a person heard.

Bigger and newer models do a little better, which is what you'd expect if the resemblance is real.

The evidence against is just as concrete. A network with random weights gets a fair share of the score. Part of what GPT-2 predicts it shares with the tempo of speech.

Each model is fitted to one person, from hours of that person's data. And a good fit says nothing about *how* the brain computes what it computes: two systems can predict each other's outputs and work nothing alike.

The fair status is *in part*: language models capture much of what the language cortex responds to, and we don't yet know how much of how it does it.

<div class="callout" markdown="1">
<p class="callout-label">For philosophers</p>

An encoding model tests a hypothesis about what information a voxel carries. When GPT-2's best
layer predicts a voxel, the voxel carries information that GPT-2's features carry. How the voxel computes it is a
separate question: a thermometer predicts ice cream sales well and tells you nothing about appetite.
</div>

The map of the mind gets its first entry. The map itself is the shelf below, where the colour under a lesson says how much of that ability today's AI has.

The next lesson goes inside a single voxel's crowd. One cortical neuron turns out to compute like a small deep network
of its own, and the brain learns without the exact gradients that backpropagation needs. How it gets away with that
is the lesson.

## References

1. {:#ref-1} Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). *Nature Neuroscience*, 26, 858–866. <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Naselaris, T., Kay, K. N., Nishimoto, S., & Gallant, J. L. (2011). [Encoding and decoding in fMRI](https://doi.org/10.1016/j.neuroimage.2010.07.073). *NeuroImage*, 56(2), 400–410. <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). *Nature*, 452, 352–355. <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} LeBel, A., Wagner, L., Jain, S., et al. (2023). [A natural language fMRI dataset for voxelwise encoding models](https://doi.org/10.1038/s41597-023-02437-z). *Scientific Data*, 10, 555. Data: [OpenNeuro ds003020](https://openneuro.org/datasets/ds003020), CC0; code: [HuthLab/deep-fMRI-dataset](https://github.com/HuthLab/deep-fMRI-dataset), MIT. <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Ogawa, S., Lee, T. M., Kay, A. R., & Tank, D. W. (1990). [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). *PNAS*, 87(24), 9868–9872. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). [Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation](https://doi.org/10.1073/pnas.89.12.5675). *PNAS*, 89(12), 5675–5679. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Ogawa, S., Tank, D. W., Menon, R., et al. (1992). [Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging](https://doi.org/10.1073/pnas.89.13.5951). *PNAS*, 89(13), 5951–5955. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., & Hyde, J. S. (1992). [Time course EPI of human brain function during task activation](https://doi.org/10.1002/mrm.1910250220). *Magnetic Resonance in Medicine*, 25(2), 390–397. <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Polimeni, J. R., & Lewis, L. D. (2021). [Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response](https://doi.org/10.1016/j.pneurobio.2021.102174). *Progress in Neurobiology*, 207, 102174. <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} Buxton, R. B. (2013). [The physics of functional magnetic resonance imaging (fMRI)](https://doi.org/10.1088/0034-4885/76/9/096601). *Reports on Progress in Physics*, 76, 096601. <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Logothetis, N. K. (2008). [What we can do and what we cannot do with fMRI](https://doi.org/10.1038/nature06976). *Nature*, 453, 869–878. <a class="ref-back" href="#cite-12" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Spearman, C. (1910). [Correlation calculated from faulty data](https://doi.org/10.1111/j.2044-8295.1910.tb00206.x). *British Journal of Psychology*, 3(3), 271–295. <a class="ref-back" href="#cite-13" aria-label="Back to the text">&#8617;</a>
13. {:#ref-13} Brown, W. (1910). [Some experimental results in the correlation of mental abilities](https://doi.org/10.1111/j.2044-8295.1910.tb00207.x). *British Journal of Psychology*, 3(3), 296–322. <a class="ref-back" href="#cite-14" aria-label="Back to the text">&#8617;</a>
14. {:#ref-14} Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016). [Measuring the performance of neural models](https://doi.org/10.3389/fncom.2016.00010). *Frontiers in Computational Neuroscience*, 10. <a class="ref-back" href="#cite-15" aria-label="Back to the text">&#8617;</a>
15. {:#ref-15} van Bree, S., Styrnal, M., & Hebart, M. N. (2026). [How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings](https://doi.org/10.1371/journal.pcbi.1014999). *PLOS Computational Biology*, 22(12), e1014999. <a class="ref-back" href="#cite-16" aria-label="Back to the text">&#8617;</a>
16. {:#ref-16} Feghhi, E., Hadidi, N., Song, B., Blank, I. A., & Kao, J. C. (2024). [What are large language models mapping to in the brain? A case against over-reliance on brain scores](https://arxiv.org/abs/2406.01538). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Back to the text">&#8617;</a>
17. {:#ref-17} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. <a class="ref-back" href="#cite-18" aria-label="Back to the text">&#8617;</a>
18. {:#ref-18} Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). *Nature*, 532, 453–458. <a class="ref-back" href="#cite-19" aria-label="Back to the text">&#8617;</a>
19. {:#ref-19} Caucheteux, C., & King, J.-R. (2022). [Brains and algorithms partially converge in natural language processing](https://doi.org/10.1038/s42003-022-03036-1). *Communications Biology*, 5, 134. <a class="ref-back" href="#cite-20" aria-label="Back to the text">&#8617;</a>
20. {:#ref-20} Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). *PNAS*, 118(45), e2105646118. <a class="ref-back" href="#cite-21" aria-label="Back to the text">&#8617;</a>
21. {:#ref-21} Lerner, Y., Honey, C. J., Silbert, L. J., & Hasson, U. (2011). [Topographic mapping of a hierarchy of temporal receptive windows using a narrated story](https://doi.org/10.1523/JNEUROSCI.3684-10.2011). *Journal of Neuroscience*, 31(8), 2906–2915. <a class="ref-back" href="#cite-23" aria-label="Back to the text">&#8617;</a>
22. {:#ref-22} Jain, S., & Huth, A. G. (2018). [Incorporating context into language encoding models for fMRI](https://doi.org/10.1101/327601). *NeurIPS 2018*. <a class="ref-back" href="#cite-24" aria-label="Back to the text">&#8617;</a>
23. {:#ref-23} Antonello, R., Vaidya, A., & Huth, A. G. (2023). [Scaling laws for language encoding models in fMRI](https://arxiv.org/abs/2305.11863). *NeurIPS 2023*. <a class="ref-back" href="#cite-25" aria-label="Back to the text">&#8617;</a>
24. {:#ref-24} Qwen Team (2024). [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115). *arXiv*. Weights: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), Apache 2.0.
{: .tfs-refs}





{% endraw %}
