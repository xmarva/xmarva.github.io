---
layout: post
title: "Making a small translator better with distillation and more data"
date: 2027-01-01 09:10:00
description: "Train a small translator on two million translations of a bigger one: sequence-level and word-level distillation, synthetic data, ensembles, checkpoint averaging, and the mistakes a student inherits."
tags: [transformers-from-scratch, knowledge-distillation, synthetic-data, machine-translation, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/10/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/10/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers: from scratch to production</strong> · lesson 10 of 10 · <a href="/teaching/transformers-from-scratch/">all lessons</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-10-model-distillation">run on Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/10_distillation.ipynb">open in Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">code on GitHub</a></p>

Firefox translates web pages without sending them anywhere. The translator sits on your own device, and for English and Portuguese it was a file of 17 MB when Mozilla described it in 2022. It learned to translate from another translator, 47 times its size.

The big one translated a huge pile of sentences, and the small one was trained on those translations<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Reference 1: Pavlov, E. (2022). Training efficient neural network models for Firefox Translations. Mozilla Hacks. The pipeline today: mozilla/translations.">1</a>]</sup>. (By the number of weights it's only twelve times. The rest comes from storing each of them in 8 bits.)

This is called **distillation**. The big model is the **teacher**, the small one is the **student**.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/hero-light.png" width="760" alt="Mozilla&#x27;s English to Portuguese teacher and student, drawn to scale by the size of their files. The teacher is a square of 798 megabytes and scores 52.5 BLEU, the student a small square of 17 megabytes that scores 50.7. In between, the teacher translates sentences and the student learns from them" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/hero-dark.png" width="760" alt="Mozilla&#x27;s English to Portuguese teacher and student, drawn to scale by the size of their files. The teacher is a square of 798 megabytes and scores 52.5 BLEU, the student a small square of 17 megabytes that scores 50.7. In between, the teacher translates sentences and the student learns from them" loading="lazy">

Our own translator could use a teacher. Lesson 5 rebuilt its architecture, lesson 6 spent an hour on its hyperparameters, and each time COMET moved by a few thousandths.

The model still has 9.6 million weights. Give it *Carrots are good for the eyesight*, and it writes «Морковь полезна для землетрясения», carrots are good for the earthquake.

People who want a better small model have a standard list of things to try: train longer, make it bigger, average the
last checkpoints, run several models at once. Or get more data, and if there is none, let a bigger model write it.

Most of them cost GPU hours, and the list doesn't say which one to start with. So we'll try them all on one translator
and one test set, and see what each of them is worth.

**What you'll do**

1. Give the teacher some sentences and read its translations before anybody learns from them.
2. Find out why one English sentence has nineteen Russian translations, and what happens when it has one.
3. Train the same small model on people's pairs, then add the teacher's versions of the same sentences, then 1.63
   million new ones.
4. Write distillation with soft targets and a temperature, with the course's own three models as the teacher.
5. Put ensembles, averaged checkpoints and a bigger student next to it.
6. Compare the result with its teacher, NLLB and Qwen2.5, and time it against the teacher on a CPU.
7. Look for what the student has learned from its teacher that you'd rather it hadn't.

**What you need**: a GPU. On Kaggle, *Settings → Accelerator → GPU T4 x2*; on Colab, *Runtime → Change runtime type → T4 GPU*.

The notebook runs for an hour and a quarter on Kaggle's two GPUs. On Colab there's one, so count on two hours. It starts from the model of lesson 6, and everything it needs is downloaded.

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
import json
import os
import queue
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
from tfs import decoding, training
from tfs.comet import Comet
from tfs.modern import Seq2Seq
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

if importlib.util.find_spec("sacrebleu") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains several models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Who will be the teacher

A teacher has to translate better than the student, and you have to be allowed to use it.

Ours is [opus-mt-en-ru](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru), which has stood next to our model since lesson 3: a Transformer from Helsinki with 77 million weights, trained on 51 million sentence pairs, under the Apache 2.0 license. Our student has eight times fewer weights and has read a hundred times less.

If your teacher is a commercial API, read its terms first. [OpenAI's](https://openai.com/policies/terms-of-use/), for
one, don't let you use the answers to develop a competing model.

This is how Mozilla does it, from the first step to the last
([their documentation](https://github.com/mozilla/translations/blob/main/docs/training/pipeline-steps.md)):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/pipeline-light.png" width="760" alt="Mozilla&#x27;s training pipeline in six steps. Clean the parallel data; train a small model in the opposite direction and back-translate Portuguese text with it; train big teachers; let them translate the parallel data and more English text; throw out the worst translations; train the student on the rest and store its weights in 8 bits" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/pipeline-dark.png" width="760" alt="Mozilla&#x27;s training pipeline in six steps. Clean the parallel data; train a small model in the opposite direction and back-translate Portuguese text with it; train big teachers; let them translate the parallel data and more English text; throw out the worst translations; train the student on the rest and store its weights in 8 bits" loading="lazy">

Our pairs have been clean since lesson 1, and somebody has already trained the teacher. So we begin with step 4.

The teacher, with lesson 1's normalization on everything it writes, so that its quotes and dashes look like the ones
in our data:

```python
transformers_logging.disable_progress_bar()
TEACHER = "Helsinki-NLP/opus-mt-en-ru"
teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER)
teacher = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).to(device).eval()
if device == "cuda":
    teacher = teacher.half()  # 16-bit weights: faster, and the same translations
print("weights:", round(sum(p.numel() for p in teacher.parameters()) / 1e6, 1), "million")

QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join([char for char in text if unicodedata.category(char) != "Mn"])
    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)
    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    return re.sub(r"\s+", " ", text).strip()


@torch.no_grad()
def ask_teacher(sentences, batch_size=128):
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    translations = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]  # similar lengths in one batch
        batch = teacher_tokenizer([sentences[i] for i in rows], return_tensors="pt",
                                  padding=True).to(device)
        output = teacher.generate(**batch, num_beams=4, max_new_tokens=128)
        texts = teacher_tokenizer.batch_decode(output, skip_special_tokens=True)
        for i, text in zip(rows, texts):
            translations[i] = normalize(text)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>weights: 76.7 million</code></pre>

Before you train on somebody's translations, read a few. Eight sentences. For readers without Russian, the last
column says what the teacher's translation means; I wrote it by hand.

```python
PROBES = {
    "The train had already left when we got to the station.": "the same",
    "You will understand it when you have children of your own.": "the same",
    "My mother is a doctor and she hates hospitals.": "the same",
    "I missed you at the party.": "I was longing for you at the party",
    "Tom is a bit under the weather.": "Tom is a little below the weather",
    "He has a chip on his shoulder.": "there is a microchip on his shoulder",
    "Let me sleep on it.": "allow me to get some sleep",
    "Queen Elizabeth I passed away in 1603.": "Queen Elizabeth Me died in 1603",
}
written = ask_teacher(list(PROBES))
table(pd.DataFrame({"English": list(PROBES), "the teacher": written,
                    "what it means": list(PROBES.values())}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the teacher</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it means</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The train had already left when we got to the station.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поезд уже ушел, когда мы приехали на станцию.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You will understand it when you have children of your own.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты поймешь это, когда у тебя будут собственные дети.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My mother is a doctor and she hates hospitals.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя мать — врач, и она ненавидит больницы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I missed you at the party.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я скучал по тебе на вечеринке.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I was longing for you at the party</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a little below the weather</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He has a chip on his shoulder.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У него чип на плече.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">there is a microchip on his shoulder</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Let me sleep on it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Позволь мне поспать.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">allow me to get some sleep</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета Я умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth Me died in 1603</td></tr></tbody></table></div>

A good translator, then, and a very literal one. Ordinary sentences mostly come out fine, and most sentences are ordinary.

An idiom gets translated word for word. And the queen's number has become a pronoun: the teacher took the numeral for the English word *I*, which is «Я» in Russian. Nobody has told it that queens are counted.

Remember Tom. We'll meet him again at the end, when the student has done its copying.

The other thing to know about a teacher is its speed, since it will have to work a lot:

```python
english = pd.read_parquet(hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/train.parquet",
                                          repo_type="dataset")).en.drop_duplicates()
sample = list(english.sample(40 if SMOKE else 2_000, random_state=SEED))
start = time.perf_counter()
ask_teacher(sample)
speed = len(sample) / (time.perf_counter() - start)
print(f"the teacher translates {speed:.0f} sentences a second")
print(f"two million sentences: {2_000_000 / speed / 3600:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>the teacher translates 259 sentences a second
two million sentences: 2.1 hours</code></pre>

Too long for a lesson. I ran it beforehand on Kaggle, with the same function and the same settings, and its
translations are a dataset on the Hub.

It translated two things. The 360 thousand different English sentences of our training set, which people have translated already. And 1.63 million more from [Tatoeba](https://tatoeba.org), all the English sentences of up to 40 words that are in none of our splits.

No pair was needed for those, only English, and English is easy to find. That's the best thing about distillation. An English sentence without a translation is useless in an ordinary training set, and a teacher turns it into a pair.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/data-light.png" width="760" alt="The three piles of training data, drawn to scale. People translated 508 thousand pairs. The teacher translated the same English sentences once more, which made 360 thousand, and then 1.63 million new ones" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/data-dark.png" width="760" alt="The three piles of training data, drawn to scale. People translated 508 thousand pairs. The teacher translated the same English sentences once more, which made 360 thousand, and then 1.63 million new ones" loading="lazy">

```python
del teacher  # its translations are all we need from now on
torch.cuda.empty_cache()

tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)


def from_hub(repo, name):
    path = hf_hub_download(repo, f"data/{name}.parquet", repo_type="dataset")
    return pd.read_parquet(path)


PAIRS, TEACHER_DATA = "xmarva/tfs-tatoeba-en-ru", "xmarva/tfs-distillation-en-ru"
people = from_hub(PAIRS, "train")
valid, test = from_hub(PAIRS, "validation"), from_hub(PAIRS, "test")
same = from_hub(TEACHER_DATA, "same_sentences")  # people's English, the teacher's Russian
new = from_hub(TEACHER_DATA, "new_sentences")  # new English, the teacher's Russian

held_out = set(valid.en) | set(test.en)
assert not held_out & set(new.en), "a test sentence among the new ones"
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    print(f"{name}: {len(pile):,} pairs")
table(new.sample(6, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>people: 508,093 pairs
same sentences: 359,517 pairs
new sentences: 1,630,968 pairs</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;ll talk about it when I get back.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы поговорим об этом, когда я вернусь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The All Blacks are the best rugby union team in the world.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Все чернокожие — лучшая команда регби в мире.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">That&#x27;s nothing but a lie!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Это не что иное, как ложь!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please speak Berber.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, говорите по-берберски.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom apparently enjoys doing that.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому, очевидно, нравится это делать.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sami lives in a shelter.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Сами живут в приюте.</td></tr></tbody></table></div>

Six pairs picked at random, and read the second one. The All Blacks are New Zealand's rugby team.

The teacher has made them «все чернокожие», all black people. In the last, Sami is a person's name, and the teacher took it for «сами», *they themselves*.

Nobody reads two million pairs, but you can count things in them. Here's one that's easy to count. When the English
has two sentences, how many does the Russian have?

```python
TITLES = r"\b(?:Mr|Mrs|Ms|Dr|St)\."


def count_sentences(texts):
    return texts.str.replace(TITLES, "", regex=True).str.count(r"[.!?…]+(?=[\"')\s]|$)")


rows = []
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    in_english, in_russian = count_sentences(pile.en), count_sentences(pile.ru)
    two_or_more = in_english > 1
    fewer = two_or_more & (in_russian < in_english)
    short = fewer & (pile.ru.str.len() < 0.65 * pile.en.str.len())
    rows.append({"pile": name, "pairs with 2 sentences or more": two_or_more.sum(),
                 "fewer in Russian": fewer.sum() / two_or_more.sum(),
                 "fewer, and a third shorter": short.sum() / two_or_more.sum()})
display(table(pd.DataFrame(rows), digits=2))
table(same[count_sentences(same.ru) < count_sentences(same.en)].sample(6, random_state=0))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs with 2 sentences or more</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer in Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer, and a third shorter</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,481</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">same sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,853</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,501</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">There is no time. Your sword is enough.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Времени нет, достаточно твоего меча.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re going to the beach. Are you coming?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы едем на пляж.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Everything artificial that breaks the laws of nature dies sooner or later anyway. Only nature&#x27;s creations can be eternal.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Всё искусственное, что нарушает законы природы, рано или поздно умирает, только творение природы может быть вечным.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Relax. He&#x27;s just teasing you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Расслабься, он просто дразнит тебя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">No news is good news. If you haven&#x27;t heard from your son it&#x27;s because he&#x27;s doing well.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Если вы не слышали о сыне, то это потому, что у него все хорошо.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He is ill. That is why he is not here.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он болен, поэтому его здесь нет.</td></tr></tbody></table></div>

People keep every sentence nine times out of ten. The teacher writes fewer in two cases out of three. Mostly it joins
them with a comma, as in the first example, and Russian doesn't mind.

But look at the second. The English ends with *Are you coming?*, and the Russian is only «Мы едем на пляж», we're
going to the beach. In the fifth, *No news is good news* is gone.

When the translation is also a third shorter than the English, something has usually been lost, and that's one pair in
five.

In two million pairs there are few with a sentence missing, one in sixty, and that's counting the harmless commas. Is
it worth throwing them out? I didn't know either, so one student will get a pile without them:

```python
def lost_a_sentence(pile):
    return count_sentences(pile.ru) < count_sentences(pile.en)


thrown_out = lost_a_sentence(same).sum() + lost_a_sentence(new).sum()
print(f"thrown out: {thrown_out:,} pairs of {len(same) + len(new):,}")
```

<pre class="tfs-printed" markdown="0"><code>thrown out: 31,263 pairs of 1,990,485</code></pre>

## 2. Nineteen translations or one

In the training set, *You did that on purpose* occurs nineteen times, with nineteen different translations:

```python
SENTENCE = "You did that on purpose."
theirs = list(people[people.en == SENTENCE].ru)
print(f"people, {len(theirs)} times:")
for translation in theirs:
    print("   ", translation)
print("the teacher:")
print("   ", same[same.en == SENTENCE].ru.iloc[0])
```

<pre class="tfs-printed" markdown="0"><code>people, 19 times:
    Ты это нарочно сделал.
    Ты сделал это специально.
    Вы сделали это нарочно.
    Ты сделала это нарочно.
    Ты сделал это нарочно.
    Вы сделали это намеренно.
    Ты сделал это намеренно.
    Ты сделала это намеренно.
    Ты сделала это специально.
    Вы сделали это специально.
    Ты нарочно это сделал.
    Вы нарочно это сделали.
    Ты специально это сделал.
    Вы специально это сделали.
    Вы это нарочно сделали.
    Ты нарочно это сделала.
    Ты специально это сделала.
    Ты это специально сделала.
    Вы это специально сделали.
the teacher:
    Ты сделал это нарочно.</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/modes-light.png" width="760" alt="One English sentence and its translations. People on Tatoeba translated &#x27;You did that on purpose&#x27; into Russian in nineteen ways: to a friend or politely, to a man or to a woman, with three different words for on purpose. The teacher always writes the same one" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/modes-dark.png" width="760" alt="One English sentence and its translations. People on Tatoeba translated &#x27;You did that on purpose&#x27; into Russian in nineteen ways: to a friend or politely, to a man or to a woman, with three different words for on purpose. The teacher always writes the same one" loading="lazy">

All nineteen are right. English doesn't say whether you're talking to a friend, to a stranger or to several people, to a man or to a woman, and Russian insists on knowing.

So people wrote every version down, and during training our model sees the same English with one translation now and with another one later. The best it can do is to give each of them a bit of probability.

The teacher writes down only the one it finds most probable, and that's the same translation every time.

```python
versions = people.groupby("en").ru.nunique()
ambiguous = versions[versions > 1].index
share = people.en.isin(ambiguous).mean()
print(f"English sentences with several translations: {len(ambiguous) / len(versions):.0%}")
print(f"training pairs that belong to them: {share:.0%}")

FRIEND = r"\b(?:ты|тебя|тебе|тобой|тво[йяеёи]|твоего|твоей|твоих|твоим|твою)\b"
STRANGER = r"\b(?:вы|вас|вам|вами|ваш[аеи]?|вашего|вашей|ваших|вашим|вашу)\b"


def friendly(texts):  # of the sentences that say "you", the share that say it to a friend
    texts = pd.Series(list(texts))
    to_friend = texts.str.contains(FRIEND, case=False).sum()
    to_stranger = texts.str.contains(STRANGER, case=False).sum()
    return to_friend / max(1, to_friend + to_stranger)


print('"you" said as to a friend:')
print(f"people {friendly(people.ru):.0%}, the teacher {friendly(same.ru):.0%}")
```

<pre class="tfs-printed" markdown="0"><code>English sentences with several translations: 28%
training pairs that belong to them: 49%
&quot;you&quot; said as to a friend:
people 57%, the teacher 84%</code></pre>

Half of our training pairs belong to sentences like this one. And the last line shows what the teacher does about it.

People write «ты», *you* to a friend, a little more often than «вы», *you* to a stranger or to several people. The teacher has a favourite.

Is one translation better than nineteen? For a small model there's a good argument that it is.

Yoon Kim and Alexander Rush, who introduced this way of distilling translators in 2016, suspected that the student no longer wastes its few parameters on modelling every possible translation and can spend them on one good one <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Reference 2: Kim, Y., Rush, A. M. (2016). Sequence-Level Knowledge Distillation. EMNLP. Training a translator on a bigger translator&#x27;s output.">2</a>]</sup>. Their small model translated nearly as well as the big one, and it did so without beam search.

Not everybody agrees about the reason. Mitchell Gordon and Kevin Duh later tested the idea that the data simply gets
easier, found it unlikely in their case, and proposed that the teacher's sentences work as extra data
<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Reference 3: Gordon, M. A., Duh, K. (2019). Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation.">3</a>]</sup>.

We can test both. If easier data is what helps, then a student that reads *only* the teacher's translations of the
same sentences should do better than one that reads only people's. If it's more data, then the teacher's translations
should help when they're added to people's, and new sentences should help more.

## 3. Same student, different data

A fair comparison needs one start and one budget. Every student begins as a copy of lesson 6's model, takes the same number of steps with the same learning rate, and is scored on the same test set.

Four of them differ only in their data. The fifth reads the same pairs as the first and learns from them in another way, which is section 4.

One of them is there to keep us honest. It gets nothing but the people's pairs, which it has already read twenty
times. Whatever it gains, it gains from the extra steps, and the others have to beat that.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/plan-light.png" width="760" alt="The plan of the lesson. Five students start as copies of lesson 6&#x27;s model and take 8,000 steps each. One reads people&#x27;s pairs again; one also reads the teacher&#x27;s versions of the same sentences; one reads those and 1.63 million new sentences; one reads the same without the pairs that lost a sentence; the last reads people&#x27;s pairs and learns the probabilities of the course&#x27;s three models. All are scored on one test set" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/plan-dark.png" width="760" alt="The plan of the lesson. Five students start as copies of lesson 6&#x27;s model and take 8,000 steps each. One reads people&#x27;s pairs again; one also reads the teacher&#x27;s versions of the same sentences; one reads those and 1.63 million new sentences; one reads the same without the pairs that lost a sentence; the last reads people&#x27;s pairs and learns the probabilities of the course&#x27;s three models. All are scored on one test set" loading="lazy">

These are the names you'll see in the tables:

- *people* gets people's pairs only;
- *people + teacher* gets the teacher's versions of the same sentences as well;
- *+ new sentences* gets 1.63 million new ones on top of that;
- *+ new, checked* gets the same without the pairs that lost a sentence;
- *soft targets* gets people's pairs and the probabilities of three models.

The batches, as in lesson 6. Two and a half million sentences take the tokenizer a minute or two:

```python
VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
BATCH_TOKENS = 6_000
if SMOKE:
    BATCH_TOKENS = 600
    people, same, new = people.head(300), same.head(300), new.head(300)
    valid, test = valid.head(60), test.head(60)


def encode_pile(pile):
    pairs = []
    english = tokenizer.encode_batch(list(pile.en))
    russian = tokenizer.encode_batch(list(pile.ru))
    for en, ru in zip(english, russian):
        if len(en.ids) <= 64 and 0 < len(ru.ids) < 64:
            pairs.append((en.ids, ru.ids))
    return pairs


def make_batches(pairs):
    src, tgt = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    return training.make_batches(src, tgt, range(len(pairs)), BATCH_TOKENS,
                                 pad_id=PAD, bos_id=BOS, eos_id=EOS)


by_people = encode_pile(people)
same_whole = encode_pile(same[~lost_a_sentence(same)])
same_lost = encode_pile(same[lost_a_sentence(same)])
new_whole = encode_pile(new[~lost_a_sentence(new)])
new_lost = encode_pile(new[lost_a_sentence(new)])
by_teacher = same_whole + same_lost
valid_batches = make_batches(encode_pile(valid))
DATA = {
    "people": make_batches(by_people),
    "people + teacher": make_batches(by_people + by_teacher),
    "+ new sentences": make_batches(by_people + by_teacher + new_whole + new_lost),
    "+ new, checked": make_batches(by_people + same_whole + new_whole),
}
for name, batches in DATA.items():
    print(f"{name}: {len(batches):,} batches")
```

<pre class="tfs-printed" markdown="0"><code>people: 814 batches
people + teacher: 1,397 batches
+ new sentences: 4,710 batches
+ new, checked: 4,590 batches</code></pre>

Kaggle gives you two GPUs, and a notebook uses one of them until you tell it otherwise. Ours trains a student on each.
On Colab there is one, so the same jobs run one after another.

```python
if device == "cuda":
    GPUS = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
else:
    GPUS = ["cpu"]
free_gpus = queue.Queue()
for gpu in GPUS:
    free_gpus.put(gpu)


def with_a_gpu(job):  # a job is a function of one argument, the GPU it may use
    gpu = free_gpus.get()
    try:
        return job(gpu)
    finally:
        free_gpus.put(gpu)


def run_all(jobs):
    with ThreadPoolExecutor(len(GPUS)) as pool:
        return list(pool.map(with_a_gpu, jobs))
```

The models of this course are on the Hub, each with the configuration it was built from. Lesson 3's is from before
`tfs.modern` and has no `setup` in its file, so we add the 2017 one:

```python
DESIGN_2017 = {"norm": "post", "ffn": "relu", "pos": "sinusoidal"}


def course_model(name, gpu):
    repo = f"xmarva/{name}"
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    config.setdefault("setup", DESIGN_2017)
    model = Seq2Seq(**config).to(gpu).eval()
    model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors"), device=gpu))
    return model
```

The learning rate climbs for two hundred steps, since the model is trained already and a full-size step on the first
batch would shake it, and then goes down in a straight line to zero. The rest is lesson 3's loop.

```python
START = "tfs-transformer-en-ru-tuned"  # lesson 6's model
STEPS = 8 if SMOKE else 8_000
WARMUP, PEAK = max(1, STEPS // 40), 1e-3
LOOKS = 2 if SMOKE else 8  # how often we stop and measure the validation loss


def learning_rate(step):
    if step < WARMUP:
        return PEAK * step / WARMUP
    return PEAK * (STEPS - step) / (STEPS - WARMUP)


histories, checkpoints = {}, {}


def train_student(name, batches, gpu, loss=None):
    start = time.perf_counter()
    student = course_model(START, gpu)
    optimizer, rng = training.adam(student), random.Random(SEED)
    history, last = [], []
    for look in range(LOOKS):
        training.train_steps(student, optimizer, batches, learning_rate, STEPS // LOOKS,
                             pad_id=PAD, first_step=look * (STEPS // LOOKS) + 1,
                             label_smoothing=0.09,  # lesson 6's value
                             device=gpu, loss=loss, rng=rng)
        measured = training.validation_loss(student, valid_batches, pad_id=PAD, device=gpu)
        history.append({"step": (look + 1) * (STEPS // LOOKS), "validation loss": measured})
        last.append({k: v.detach().cpu().clone() for k, v in student.state_dict().items()})
    histories[name] = history
    checkpoints[name] = last[-4:]  # the last four stops, for section 6
    print(f"{name}: {(time.perf_counter() - start) / 60:.0f} minutes")
    return student.eval()
```

## 4. Soft targets

So far the teacher has told its student one thing, the sentence it would write. It knows more than that. At every
position it has a probability for each token of its vocabulary, and a single sentence keeps only the winner.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/targets-light.png" width="760" alt="What the student is told about the next word after &#x27;Ты сделал это&#x27;, in four ways. A person&#x27;s translation gives one word all the probability. Label smoothing takes a tenth of it and spreads it over all tokens. The three models give 52, 21 and 20 percent to the three words that mean on purpose. At temperature 2 these three keep 6 percent, and 94 percent goes to the other 15,997 tokens" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/targets-dark.png" width="760" alt="What the student is told about the next word after &#x27;Ты сделал это&#x27;, in four ways. A person&#x27;s translation gives one word all the probability. Label smoothing takes a tenth of it and spreads it over all tokens. The three models give 52, 21 and 20 percent to the three words that mean on purpose. At temperature 2 these three keep 6 percent, and 94 percent goes to the other 15,997 tokens" loading="lazy">

A person's translation says «нарочно», and every other word is equally wrong. Lesson 3 softened that with label smoothing, which takes a tenth of the probability and hands it out to everybody, so that *soup* gets as much as *intentionally*.

A model's own probabilities are more sensible. They tell the student which mistakes are almost right.

This is the older kind of distillation. Geoffrey Hinton, Oriol Vinyals and Jeff Dean described it in 2015 with a picture of a BMW: a good model gives a small probability to its being a garbage truck, and that's still many times more than it gives to a carrot<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Reference 4: Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. Soft targets and the temperature.">4</a>]</sup>.

The probabilities of the wrong answers are the interesting part. They called the whole set of probabilities **soft targets**.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/two-ways-light.png" width="760" alt="Two ways to distil a translator. Sequence level: the teacher reads English and writes a whole Russian sentence, and the student learns from it as from a human translation. Word level: teacher and student read the same pair, and at every position the student matches the teacher&#x27;s probabilities for all 16,000 tokens, so both need the same vocabulary" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/two-ways-dark.png" width="760" alt="Two ways to distil a translator. Sequence level: the teacher reads English and writes a whole Russian sentence, and the student learns from it as from a human translation. Word level: teacher and student read the same pair, and at every position the student matches the teacher&#x27;s probabilities for all 16,000 tokens, so both need the same vocabulary" loading="lazy">

For a translator the two kinds have names. Learning from the teacher's sentences is **sequence-level distillation**, learning from its probabilities is **word-level distillation**.

The second has a condition: position by position, teacher and student must mean the same token. opus-mt cuts Russian in its own way, into a vocabulary of 62,518 tokens, and ours has 16,000, so its probabilities are of no use to us.

But we have three models that share our tokens, the ones from lessons 3, 5 and 6. Together they are better than any of
them alone (section 6 checks it). That makes them a teacher.

**The loss.** The teacher has a score $$z^*_k$$ for every token $$k$$ of the vocabulary $$V$$, the student has a score
$$z_k$$. Both become probabilities through a softmax, and both scores are first divided by the same **temperature** $$T$$:

$$q_k = \frac{\exp(z^*_k / T)}{\sum_{j \in V} \exp(z^*_j / T)}$$

$$p_k = \frac{\exp(z_k / T)}{\sum_{j \in V} \exp(z_j / T)}$$

At $$T = 1$$ these are the ordinary probabilities. A higher temperature makes them more alike, so the small ones count
for more. The student is trained with the cross-entropy between the two:

$$\mathcal{L} = -T^2 \sum_{k \in V} q_k \log p_k$$

With a human translation, $$q$$ is one for the right token and zero for the rest, and only one term of the sum is left:
it's the cross-entropy we have used since lesson 3. The $$T^2$$ makes up for the gradients, which shrink roughly as
$$1/T^2$$ when the scores are divided by $$T$$. Hinton needed it because he had a second loss, on the right answers, and
wanted the balance between the two to stay the same whatever the temperature. We have one loss, so for us it changes
little, but you'll need it as soon as you add the second.

Check that claim about the human translation on five made-up scores, with a teacher that is as sure as a person:

```python
def soft_cross_entropy(z_student, z_teacher, T):
    q = (z_teacher / T).softmax(dim=-1)
    log_p = (z_student / T).log_softmax(dim=-1)
    return -(q * log_p).sum(dim=-1) * T * T


z_student = torch.tensor([1.0, 2.0, 0.5, 0.3, 0.0])
certain = torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0])
ordinary = F.cross_entropy(z_student[None], torch.tensor([0]))
print("the ordinary cross-entropy:", round(ordinary.item(), 4))
ours = soft_cross_entropy(z_student, certain, T=1)
print("with the certain teacher:  ", round(ours.item(), 4))
assert torch.isclose(ours, ordinary)
```

<pre class="tfs-printed" markdown="0"><code>the ordinary cross-entropy: 1.6466
with the certain teacher:   1.6466</code></pre>

Now the real teacher. Three models translate together by averaging their probabilities at every step. The class below
makes them look like one model, so that the decoding of lesson 3 and the loss of this lesson can use it unchanged:

```python
class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def encode(self, src):  # the three memories side by side in one tensor
        return torch.cat([model.encode(src) for model in self.models], dim=-1)

    def decode(self, tgt, memory, src):
        total = 0
        for model, part in zip(self.models, memory.chunk(len(self.models), dim=-1)):
            total = total + model.decode(tgt, part, src).float().softmax(dim=-1)
        # logarithms of probabilities can stand in for scores: a softmax turns them back
        return (total / len(self.models)).clamp_min(1e-9).log()

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)


COURSE = ["tfs-transformer-en-ru",  # lesson 3
          "tfs-transformer-en-ru-llama",  # lesson 5
          "tfs-transformer-en-ru-tuned"]  # lesson 6


def three_models(gpu):
    return Ensemble([course_model(name, gpu) for name in COURSE]).eval()


together = three_models(GPUS[0])
src = torch.tensor([tokenizer.encode(SENTENCE).ids], device=GPUS[0])
tgt = torch.tensor([[BOS] + tokenizer.encode("Ты сделал это").ids], device=GPUS[0])
with torch.no_grad():
    z = together(src, tgt)[0, -1]  # what comes after «Ты сделал это»
best = z.topk(3).indices
rows = {"next token": [tokenizer.decode([i]) for i in best.tolist()] + ["all the others"]}
for T in [1, 2, 4]:
    q = (z / T).softmax(dim=-1)
    rows[f"T = {T}"] = q[best].tolist() + [1 - q[best].sum().item()]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">next token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">нарочно</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.521</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.026</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">намер</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.209</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">специально</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.197</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all the others</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.073</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.942</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.996</td></tr></tbody></table></div>

At $$T = 1$$ the teacher is a pleasure to read: three ways to say *on purpose*, the likeliest first, and seven percent
for the rest of the language. (One of them is only «намер», the first token of «намеренно».) No single translation
could have told the student that.

At $$T = 2$$ it's gone. Ninety-four percent of the probability now belongs to tokens that have no business here. Each
of them gets almost nothing, but there are sixteen thousand of them, and our models learned with label smoothing, so
they never say a flat no to anything.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trap</p>

A temperature that works in one paper can ruin your teacher. Hinton's MNIST student learned at $$T = 20$$, with
ten digits to choose from. His speech model had 14,000 outputs, and there $$T = 2$$ was best. Before you copy a
temperature, look at where the probability goes.
</div>

So we stay at $$T = 1$$. Kim and Rush ended up there, too, after trying 1, 1.5 and 2.

Should a future teacher be trained with label smoothing at all? All three of ours were. Rafael Müller, Simon Kornblith and Geoffrey Hinton found that such teachers teach worse: smoothing wipes out just those small differences between wrong answers that a student could have learned from<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Reference 5: Müller, R., Kornblith, S., Hinton, G. (2019). When Does Label Smoothing Help? NeurIPS. And when it gets in the way of distillation.">5</a>]</sup>.

They tested it on images. Two years later another group tested it on translation as well and saw no harm <sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Reference 6: Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study. ICLR.">6</a>]</sup>. If you ever train a model in order to distil it, try both.

## 5. Training the five students

Four of the five learn from sentences, and `train_student` can do that already. The fifth needs its own loss, the
formula above, averaged over the real tokens:

```python
def learn_from_sentences(name):
    return lambda gpu: train_student(name, DATA[name], gpu)


def learn_from_probabilities(gpu):
    teachers = three_models(gpu)

    def loss(student, batch):
        src, tgt_in, tgt_out = [t.to(gpu) for t in batch]
        z_student = student(src, tgt_in).float()
        with torch.no_grad():
            z_teachers = teachers(src, tgt_in)
        real = tgt_out != PAD
        return soft_cross_entropy(z_student[real], z_teachers[real], T=1).mean()

    return train_student("soft targets", DATA["people"], gpu, loss)


start = time.perf_counter()
NAMES = ["people", "people + teacher", "+ new sentences", "+ new, checked"]
# the longest job goes first, so that no GPU stands idle at the end
jobs = [learn_from_probabilities] + [learn_from_sentences(name) for name in NAMES]
students = dict(zip(["soft targets", *NAMES], run_all(jobs)))
print(f"{len(jobs)} students in {(time.perf_counter() - start) / 60:.0f} minutes")
```

<pre class="tfs-printed" markdown="0"><code>people: 11 minutes
people + teacher: 12 minutes
soft targets: 27 minutes
+ new sentences: 11 minutes
+ new, checked: 11 minutes
5 students in 38 minutes</code></pre>

```python
STYLE = {"people": COLORS["data"], "people + teacher": COLORS["enc"],
         "+ new sentences": COLORS["muted"], "+ new, checked": COLORS["dec"],
         "soft targets": COLORS["att"]}
fig, ax = plt.subplots(figsize=(8, 3.4))
for name, history in histories.items():
    curve = pd.DataFrame(history)
    ax.plot(curve.step, curve["validation loss"], marker="o", ms=4,
            color=STYLE[name], label=name)
ax.set_xlabel("training step")
ax.set_ylabel("validation loss")
ax.set_title("Loss on pairs translated by people")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/output-01.png" alt="The loss of the five students on pairs translated by people. The student with the soft targets is lowest from the first stop to the last, and the two with the new sentences are highest." loading="lazy">

The loss here is measured on pairs that people translated, and it makes one student look best, the one with the soft
targets. The 1.63 million new sentences look like a waste of a GPU. If this picture were all I had, I'd publish
the student of the three models and forget the rest.

So let them translate the test set.

```python
comet = Comet(GPUS[0])
sentences = list(dict.fromkeys(test.en))
outputs, scores = {}, {}


def score(name, translations):
    outputs[name] = dict(zip(sentences, translations))
    written = test.en.map(outputs[name])
    test[f"COMET {name}"] = comet.score(test.en, written, test.ru)
    scores[name] = {"COMET": test[f"COMET {name}"].mean(),
                    "BLEU": sacrebleu.corpus_bleu(list(written), [list(test.ru)]).score,
                    "chrF": sacrebleu.corpus_chrf(list(written), [list(test.ru)]).score}


def translate_with(model):
    return lambda gpu: decoding.beam_search(model.to(gpu), tokenizer, sentences)


contestants = {"lesson 6": course_model(START, GPUS[0]), **students}
jobs = [translate_with(model) for model in contestants.values()]
for name, translations in zip(contestants, run_all(jobs)):
    score(name, translations)
results = pd.DataFrame(scores).T.rename_axis("student").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">student</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8979</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.0502</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3731</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.8719</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3314</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4864</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.8968</td></tr></tbody></table></div>

COMET puts them in another order. The student with the best loss gained next to nothing over the one that simply went on reading people's pairs.

The teacher's versions of sentences it already knew gave a bit more. And the new sentences, which did nothing for the loss, gave the most: +0.023 over lesson 6. An hour of tuning in lesson 6 had given +0.002.

The gap between *people* and *+ new sentences* is 0.016. Is that a lot? Tom Kocmi and colleagues compared COMET with people's judgements on thousands of pairs of systems.

When the two were 0.0094 apart, people agreed with COMET about 90% of the time<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Reference 7: Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies. ACL.">7</a>]</sup>.

The loss got it wrong because it measures how well the student predicts what a *person* wrote, and the student with the new sentences has learned to write like opus-mt.

Where the person wrote «вы» it expects «ты», it pays for that in the loss, and the translation is right all the same. BLEU counts the words shared with one person's translation, so it has the same trouble, and it doesn't like our best student either.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Key point</p>

Don't choose between distilled students by their loss on people's translations. You have taught them to
write like somebody else.
</div>

Back to section 2. Both the repeated sentences and the new ones helped, the new ones more, so here Gordon and Duh seem to be right: a teacher is good for more data.

Whether easier data helps by itself is the other half of the question, and for that we need a student that reads only the teacher. It's in the next section.

### What the average doesn't show

The two students at the top are almost level. One of them never saw the 31 thousand pairs with a sentence missing. So
here is the count from section 1 again, this time on the test set:

```python
opus = from_hub("xmarva/tfs-translations-en-ru", "test")  # lesson 4 translated the test set
by_opus = dict(zip(opus.en, opus["opus-mt-en-ru"]))
two_or_more = count_sentences(test.en) > 1
written = {"people": test.ru, "the teacher": test.en.map(by_opus),
           "lesson 6's model": test.en.map(outputs["lesson 6"])}
for name in ["people", "+ new sentences", "+ new, checked"]:
    written[f"student: {name}"] = test.en.map(outputs[name])
rows = []
for name, translations in written.items():
    fewer = count_sentences(translations) < count_sentences(test.en)
    rows.append({"translator": name, "fewer sentences": fewer[two_or_more].mean()})
print(f"pairs with two English sentences or more: {two_or_more.sum():,} of {len(test):,}")
display(table(pd.DataFrame(rows), digits=2))

TWO = ["Who are you? What do you want?", "Can you believe it? We're in Germany!",
       "I don't have much. How about you?"]
rows = {"English": TWO}
for name in ["+ new sentences", "+ new, checked"]:
    rows[name] = decoding.beam_search(students[name], tokenizer, TWO)
table(pd.DataFrame(rows))
```

<pre class="tfs-printed" markdown="0"><code>pairs with two English sentences or more: 1,146 of 36,385</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer sentences</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new, checked</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Who are you? What do you want?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой? Чего ты хочешь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you believe it? We&#x27;re in Germany!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Можешь в это поверить?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты можешь в это поверить? Мы в Германии!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I don&#x27;t have much. How about you?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало. Как насчет тебя?</td></tr></tbody></table></div>

Lesson 6's model wrote fewer sentences than it was given in one case out of five. After two million of the teacher's
pairs the student does so in seven cases out of ten, a little more often than the teacher itself. And the student that
learned from the checked pile does it as rarely as people.

Give *+ new sentences* the questions *Who are you? What do you want?*, and it translates the first and forgets the
second.

So one pair in sixty was enough. Most pairs in the pile have one sentence and say nothing about what to do with a second.

Among those that have it, two out of three came out with fewer, some joined by a harmless comma and some with a sentence gone, and the student couldn't tell which was which. One regular expression was the whole cure.

COMET for the whole test set barely noticed, because hardly any of Tatoeba's sentences come in twos. Messages and
letters do.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Key point</p>

A mistake can be rare in the whole pile and still be the rule for one kind of sentence, and that's
enough to learn it. Count by kind, in the data before training and in the translations after.
</div>

From here on, the student with the checked pile is our student.

```python
BEST = "+ new, checked"
```

## 6. The rest of the list

What is left needs no teacher. Two items on it start from several sets of weights, and they're easy to mix up
with distillation:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/together-light.png" width="760" alt="Three ways to get more out of several models. An ensemble runs all three and averages their probabilities, and costs three times as much. Averaging checkpoints takes the weights from several stops of one run and makes one model that costs the same as one. Distillation runs the three models during training only, and leaves one student" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/together-dark.png" width="760" alt="Three ways to get more out of several models. An ensemble runs all three and averages their probabilities, and costs three times as much. Averaging checkpoints takes the weights from several stops of one run and makes one model that costs the same as one. Distillation runs the three models during training only, and leaves one student" loading="lazy">

**An ensemble** is several models translating together. We have one already, the three that taught the
*soft targets* student.

**Averaged checkpoints** are cheaper. Take the weights at the last few stops of one training run, average them number by number, and you get one model that costs what one model costs. The 2017 paper did it with the last five checkpoints of its base model<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Reference 8: Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.">8</a>]</sup>.

Martin Popel and Ondřej Bojar measured it: usually about 0.2 BLEU, for five minutes of work <sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Reference 9: Popel, M., Bojar, O. (2018). Training Tips for the Transformer Model. Checkpoint averaging, measured.">9</a>]</sup>. We'll average the last four stops of *people*, since that student has nothing else new about it.

```python
def average(states):
    mean = {}
    for key in states[0]:
        mean[key] = sum(state[key].float() for state in states) / len(states)
    return mean


averaged = course_model(START, GPUS[0])
averaged.load_state_dict(average(checkpoints["people"]))
jobs = [translate_with(three_models(GPUS[0])), translate_with(averaged)]
for name, translations in zip(["three models together", "people, averaged"], run_all(jobs)):
    score(name, translations)
compared = ["lesson 6", "three models together", "soft targets",
            "people", "people, averaged"]
results = pd.DataFrame(scores).T.loc[compared].rename_axis("translator").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">three models together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.8020</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.7123</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8914</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2172</td></tr></tbody></table></div>

Three models together are better than lesson 6's model, the best of the three, and they get the best BLEU of anything we trained. They also need three times the work for every sentence.

Their student, the one with the soft targets, has hardly anything to show for them: 0.0004 more than the student that simply went on reading people's pairs.

Averaging did nothing for us. The learning rate goes down to zero at the end of our run, so the last four stops are nearly one and the same model, and there's nothing to average.

In the table below you'll find a run where it did work. That one kept lesson 6's schedule, which never gets to zero, and its last five stops averaged gained 0.004.

**Longer training and a bigger student** need more time than this notebook has. I ran them beforehand, along with a
few models trained from scratch on each pile. Their scores on the same test set are on the Hub, next to the data:

```python
long_runs = from_hub(TEACHER_DATA, "long_runs")
table(long_runs, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">run</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">data</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">started from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">million weights</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9785</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.3982</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.6105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8869</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.6021</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.2387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.1498</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8861</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, 5 stops averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2807</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2679</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9718</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.0612</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.4553</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8962</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only, with the new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3199</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.0047</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.1999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9090</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">twice the steps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9465</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.7320</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9135</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22.7M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.7000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9548</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3227</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.0387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9179</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets, T = 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.2044</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.3193</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8740</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">52.3M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.3000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,560</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.9365</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.9697</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.2672</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8040</td></tr></tbody></table></div>

Start with the first two rows, because they answer the question from section 2. One model learned from people's translations, the other from the teacher's translations of the same sentences, one for each.

Simpler data, same number of steps, same COMET. So the simplicity of the teacher's translations was worth nothing here.

The model of the fifth row has never seen a human translation. Two million of the teacher's were enough to beat every
row above it.

The sixth and the seventh row are what's left of our list, and both learned from the checked pile. Twice as many steps gave our student another 0.006.

The model with 22.7 million weights started from scratch, took 10,000 steps and got to 0.918, the best of everything I trained. I ran the count on both of them: they drop sentences as rarely as people do.

The last two rows are failures, and I've left them in on purpose. One is the temperature from section 4: a student taught at $$T = 2$$ ended up worse than it had been before the lesson.

The other has 52 million weights and a learning rate that lesson 6 had found for a model five times smaller. Its loss blew up. When you change the size of the model, tune the learning rate again.

## 7. Next to the big ones

Now the reference points. The teacher, of course. Then NLLB, Meta's translator for two hundred languages, whose smallest version is itself a student, distilled from a model with 54.5 billion weights <sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Reference 10: NLLB Team (2022). No Language Left Behind.">10</a>]</sup>.

And Qwen2.5, a family of general language models, which aren't translators but will translate if you ask. All of them on the same two thousand English sentences:

```python
picked = random.Random(42).sample(sentences, min(2_000, len(sentences)))
part = test[test.en.isin(picked)].copy()
part_scores = []


def score_part(name, translations):
    written = list(part.en.map(translations))
    marks = comet.score(part.en, written, part.ru)
    part_scores.append({"translator": name, "COMET": sum(marks) / len(marks),
                        "BLEU": sacrebleu.corpus_bleu(written, [list(part.ru)]).score,
                        "chrF": sacrebleu.corpus_chrf(written, [list(part.ru)]).score})


@torch.no_grad()
def ask_nllb(texts, batch_size=64):
    name = "facebook/nllb-200-distilled-600M"
    words = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    russian = words.convert_tokens_to_ids("rus_Cyrl")
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch = words(chunk, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, forced_bos_token_id=russian, num_beams=4,
                                max_new_tokens=128)
        answers = words.batch_decode(output, skip_special_tokens=True)
        for text, translation in zip(chunk, answers):
            written[text] = normalize(translation)
    return written


@torch.no_grad()
def ask_qwen(texts, batch_size=32):
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    words = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    system = "You are a professional translator from English into Russian."
    request = "Translate this sentence into Russian. Reply with the translation only.\n\n"
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        chats = [[{"role": "system", "content": system},
                  {"role": "user", "content": request + text}] for text in chunk]
        prompts = words.apply_chat_template(chats, tokenize=False,
                                            add_generation_prompt=True)
        batch = words(prompts, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, max_new_tokens=96, do_sample=False)
        answers = words.batch_decode(output[:, batch["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
        for text, answer in zip(chunk, answers):
            lines = answer.strip().splitlines() or [""]
            written[text] = normalize(lines[0])
    return written
```

```python
if not SMOKE:  # several gigabytes each, so CI leaves them out
    score_part("NLLB, 600M", ask_nllb(picked))
    torch.cuda.empty_cache()
    score_part("Qwen2.5, 1.5B", ask_qwen(picked))
    torch.cuda.empty_cache()
score_part("opus-mt, the teacher", by_opus)
score_part("lesson 6's model", outputs["lesson 6"])
score_part("our student", outputs[BEST])
table(pd.DataFrame(part_scores), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NLLB, 600M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9278</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.9791</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.6093</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5, 1.5B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8601</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.8990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.6605</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt, the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.0575</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.2004</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8896</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4609</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.8395</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9076</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1430</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.5794</td></tr></tbody></table></div>

The teacher is still ahead of its student, NLLB is close to the teacher, and our 9.6 million weights beat a language
model that has a hundred and sixty times more of them.

Enjoy it, and don't read too much into it. Tatoeba's sentences are short and plain, and our student has read two and a half million of them and nothing else.

Give both models a contract or a poem and it'll be another story. The teacher has an advantage here, too: Tatoeba was the set its authors validated it on.

Quality is half of the question. The other half is why anybody wants a small model at all:

```python
def milliseconds(translate, texts):
    start = time.perf_counter()
    for text in texts:
        translate(text)  # one at a time, as a person types them
    return round(1000 * (time.perf_counter() - start) / len(texts))


few = random.Random(SEED).sample(sentences, 3 if SMOKE else 60)
small = students[BEST].cpu()
big = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).eval()


def small_greedy(text):
    return decoding.greedy(small, tokenizer, [text])


def small_beam(text):
    return decoding.beam_search(small, tokenizer, [text])


def big_greedy(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=1)


def big_beam(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=4)


rows = [{"decoding": "greedy", "student, ms": milliseconds(small_greedy, few),
         "teacher, ms": milliseconds(big_greedy, few)},
        {"decoding": "beam of 4", "student, ms": milliseconds(small_beam, few),
         "teacher, ms": milliseconds(big_beam, few)}]
print("milliseconds per sentence on a CPU, without a cache in the student's decoder")
display(table(pd.DataFrame(rows)))
small = small.to(GPUS[0])
```

<pre class="tfs-printed" markdown="0"><code>milliseconds per sentence on a CPU, without a cache in the student&#x27;s decoder</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">decoding</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">student, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">teacher, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">208</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">beam of 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">398</td></tr></tbody></table></div>

About three times faster than its teacher on a plain processor, and that's with a decoder that recomputes the whole
sentence for every token. The cache of lesson 5 would widen the gap.

Greedy decoding takes little more than half the time of a beam, and Kim and Rush's student lost nothing by it. Does
ours?

```python
rows = []
for name in ["lesson 6", BEST]:
    model = contestants[name].to(GPUS[0])
    greedy = decoding.greedy(model, tokenizer, sentences)
    marks = comet.score(test.en, test.en.map(dict(zip(sentences, greedy))), test.ru)
    rows.append({"model": name, "COMET, greedy": sum(marks) / len(marks),
                 "COMET, beam of 4": scores[name]["COMET"]})
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, beam of 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8721</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9027</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td></tr></tbody></table></div>

It still loses something, but less than half of what lesson 6's model lost. A student that has learned one translation
for most sentences is surer of its next word, so there's less for the beam to look through.

## 8. What else the student learned

Averages hide where a gain comes from. So first, the scores by the length of the sentence:

```python
words = test.en.str.split().str.len()
labels = ["1–4", "5–7", "8–10", "11–15", "over 15"]
bins = pd.cut(words, [0, 4, 7, 10, 15, 100], labels=labels)
by_length = test.groupby(bins, observed=True).agg(
    pairs=("en", "size"),
    before=("COMET lesson 6", "mean"),
    after=(f"COMET {BEST}", "mean"),
)
by_length["gain"] = by_length.after - by_length.before
table(by_length.rename_axis("words").reset_index(), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">after</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gain</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1–4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,332</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.901</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5–7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,067</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.909</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8–10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.874</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.903</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.029</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11–15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.775</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.064</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over 15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">805</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.544</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.675</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.131</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(len(by_length))
ax.bar(x - 0.2, by_length.before, 0.38, color=COLORS["muted"], label="before")
ax.bar(x + 0.2, by_length.after, 0.38, color=COLORS["dec"], label="after")
ax.set_xticks(x, by_length.index)
ax.set_ylim(0.4, 1)
ax.set_xlabel("words in the English sentence")
ax.set_ylabel("COMET")
ax.set_title("The longer the sentence, the more the new data help")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/output-02.png" alt="COMET by the length of the sentence, before and after. Up to seven words the two bars are almost equal, over fifteen words the student is far ahead." loading="lazy">

Short sentences gained little, since there was little to improve. Long ones were lesson 6's weak spot, and that's
where the student gained most. No wonder, when you look at what each pile contains:

```python
rows = []
for name, pile in [("people", people), ("new sentences", new)]:
    long_pairs = pile.en.str.split().str.len() > 15
    rows.append({"pile": name, "pairs over 15 words": long_pairs.sum(),
                 "share": long_pairs.mean()})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs over 15 words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,538</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.009</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64,128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.039</td></tr></tbody></table></div>

People who translate for Tatoeba prefer short sentences, and who can blame them. The teacher translated whatever it
was given, and gave us fourteen times more long examples. Here are the three long test sentences that gained the most:

```python
test["gain"] = test[f"COMET {BEST}"] - test["COMET lesson 6"]
better = test.sort_values("gain", ascending=False).drop_duplicates("en")
long_ones = better[better.en.str.split().str.len() > 12].head(3)
rows = []
for en in long_ones.en:
    rows.append({"English": en, "before": outputs["lesson 6"][en],
                 "after": outputs[BEST][en]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The notion of algorithm forms the core of all of the computation theory.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование экспортированных бланк.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Определение алгоритма формирует центр всей теории вычисления.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Although Tom pretends not to be interested in Maria, he is actually strongly attached to her.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что Мария, он, вообще-то, сильна к ней.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что его не интересует Мария, он на самом деле сильно привязан к ней.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom was holding a bloody knife in his hand when the police entered the room.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке крови в своей руке до крови.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке кровавый нож, когда полиция вошла в комнату.</td></tr></tbody></table></div>

If you don't read Russian, you've lost nothing in the middle column. In the first row lesson 6's model writes *a study of exported form*, without an algorithm in sight.

In the third Tom holds *of blood in his own hand until blood*. The right column says what the English says, all three times.

Back to Tom, who is a bit under the weather, and to the queen. These are the translations of my run. On another GPU
the mistakes may be others.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/mistake-light.png" width="760" alt="How the teacher&#x27;s mistake reaches the student. English sentences with &#x27;under the weather&#x27; occur 12 times in people&#x27;s pairs, and none of the 12 translations says &#x27;under the weather&#x27; literally. The teacher translated 33 such sentences, and 22 of them say it literally. Lesson 6&#x27;s model, which learned from people, writes that Tom is a little unwell. The student, which learned from both, writes that Tom is a little below the weather" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/mistake-dark.png" width="760" alt="How the teacher&#x27;s mistake reaches the student. English sentences with &#x27;under the weather&#x27; occur 12 times in people&#x27;s pairs, and none of the 12 translations says &#x27;under the weather&#x27; literally. The teacher translated 33 such sentences, and 22 of them say it literally. Lesson 6&#x27;s model, which learned from people, writes that Tom is a little unwell. The student, which learned from both, writes that Tom is a little below the weather" loading="lazy">

```python
TOM = ["Tom is a bit under the weather.", "I'm not going to beat around the bush.",
       "Queen Elizabeth I passed away in 1603.", "Carrots are good for the eyesight."]
before = decoding.beam_search(contestants["lesson 6"], tokenizer, TOM)
after = decoding.beam_search(students[BEST], tokenizer, TOM)
table(pd.DataFrame({"English": TOM, "before": before, "after": after}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому немного нездоровится.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m not going to beat around the bush.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь ходить вокруг да около.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь бить по кустам.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета I умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета, которая я умерла в 1603 году.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Carrots are good for the eyesight.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Морковь полезна для землетрясения.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мореоты хороши для здравоохранения.</td></tr></tbody></table></div>

Lesson 6's model knew the idiom. It had learned from people, and with people Tom is unwell. Our student has read more of the teacher's pairs than of people's, and now Tom is below the weather.

It beats around real bushes, too. Lesson 6's model left the queen her number. The student has made it a pronoun, as the teacher does, and the sentence fell apart: *Queen Elizabeth, who I died in 1603*.

And the carrots? They aren't good for the earthquake any more. They're good for public healthcare, and they have stopped being carrots: there's no such word as «мореоты».

It took the model with 22.7 million weights to get them right, «Морковь хороша для зрения».

One more habit, and this one can be counted. In section 2 the teacher had a favourite pronoun, «ты», *you* to a
friend. How often does each of them use it?

```python
both = pd.concat([same.ru, new.ru])
rows = [{"who": "people, test set", "«ты»": friendly(test.ru)},
        {"who": "the teacher", "«ты»": friendly(both)},
        {"who": "lesson 6's model", "«ты»": friendly(outputs["lesson 6"].values())},
        {"who": "our student", "«ты»": friendly(outputs[BEST].values())}]
table(pd.DataFrame(rows), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">who</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">«ты»</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, test set</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr></tbody></table></div>

Don't blame the teacher for all of it. Our model said «ты» four times out of five before it had met one.

Whoever always writes the likeliest translation writes the likeliest pronoun as well. The teacher has only made it worse, and if your users are somebody's customers, they'll notice before COMET does.

## 9. What to try first on your own model

Everything we tried, in one picture:

```python
bars = {name: scores[name]["COMET"] for name in scores}
if not SMOKE:
    longer = long_runs.set_index("run").COMET
    for name in ["twice the steps", "22.7M weights", "soft targets, T = 2"]:
        bars[name] = longer[name]
bars = pd.Series(bars).sort_values()
start_score = scores["lesson 6"]["COMET"]
fig, ax = plt.subplots(figsize=(8, 0.42 * len(bars) + 1))
colors = [COLORS["dec"] if value > start_score else COLORS["muted"] for value in bars]
drawn = ax.barh(bars.index, bars - start_score, color=colors)
ax.bar_label(drawn, fmt="%+.3f", padding=4)
ax.margins(x=0.12)
ax.axvline(0, color=COLORS["ink"], lw=1)
ax.set_xlabel("COMET compared with lesson 6's model")
ax.set_title("What each item on the list was worth")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/output-03.png" alt="How much COMET every item on the list added to lesson 6&#x27;s model. The bigger model, twice the steps and the new sentences are on top, averaging the checkpoints adds nothing to plain extra training, and the temperature of 2 is below zero." loading="lazy">

If you have a small model of your own, I'd go in this order.

1. **Read what your teacher writes before you train on it.** A few random pairs and one simple count took minutes, and
   they saved us from a student that can lose the second sentence when you give it two.
2. **Give it new sentences.** They did more for the small model than anything else on the list. Take them from where the
   model is going to work. If it's for letters to a support desk, those are the letters your teacher should translate.
3. **Make it bigger, if your users can wait.** 22.7 million weights got the best score of all, and every sentence costs
   more than twice the work. Tune the learning rate again.
4. **Train longer.** Dull, and it works, as long as there's enough data.
5. **Average the checkpoints** if your learning rate doesn't end at zero. It costs nothing.
6. **Soft targets and ensembles come last.** An ensemble is paid for with every sentence it translates. Soft targets
   more than doubled the training time and gave nothing here, but our three teachers weren't much better than their student.
   With a strong teacher that shares the student's vocabulary it can be different: that's how the NLLB model above was
   distilled.

One more trick belongs here, and it's the way out of the last section's trouble. Turn everything round. Take text that people wrote in *Russian*, let a model translate it into English, and train on the pairs.

This is **back-translation** <sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Reference 11: Sennrich, R., Haddow, B., Birch, A. (2016). Improving Neural Machine Translation Models with Monolingual Data. ACL. Back-translation.">11</a>]</sup>. Now the machine's mistakes are on the English side, which our student only reads, and the Russian it learns to write is people's Russian, with its idioms and with its «вы».

Mozilla does both. We did only the half for which the data were already there, English sentences by the million. If you have a pile of text in the language you translate *into*, start with the other half.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/back-light.png" width="760" alt="Two ways to make training pairs with a model. Distillation starts from English that people wrote, and a model writes the Russian, so the student learns to write the model&#x27;s Russian. Back-translation starts from Russian that people wrote, and a model writes the English, so the student reads the model&#x27;s English and learns to write people&#x27;s Russian" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/back-dark.png" width="760" alt="Two ways to make training pairs with a model. Distillation starts from English that people wrote, and a model writes the Russian, so the student learns to write the model&#x27;s Russian. Back-translation starts from Russian that people wrote, and a model writes the English, so the student reads the model&#x27;s English and learns to write people&#x27;s Russian" loading="lazy">

## 10. Save and publish

```python
MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(students[BEST].state_dict(), MODEL_DIR / "model.safetensors")
with open(hf_hub_download(f"xmarva/{START}", "config.json")) as f:
    (MODEL_DIR / "config.json").write_text(f.read())  # the same design as lesson 6's
print("saved:", sorted(path.name for path in MODEL_DIR.iterdir()))

MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer, knowledge-distillation]
datasets: [xmarva/tfs-tatoeba-en-ru, xmarva/tfs-distillation-en-ru]
---
# A small English→Russian Transformer, distilled

Built in lesson 10 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- lesson 6's model, trained further on people's translations and on those of opus-mt-en-ru
- COMET on the course's test set: {scores[BEST]["COMET"]:.4f}
- known habits: literal idioms, learned from its teacher, and «ты» to nearly everybody,
  which the teacher made worse
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru-distilled"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md",
                    repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; the course's copy is xmarva/tfs-transformer-en-ru-distilled")
```

<pre class="tfs-printed" markdown="0"><code>saved: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]
not publishing; the course&#x27;s copy is xmarva/tfs-transformer-en-ru-distilled</code></pre>

## References

1. {:#ref-1} Pavlov, E. (2022). [Training efficient neural network models for Firefox Translations](https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/). Mozilla Hacks. The pipeline today: [mozilla/translations](https://github.com/mozilla/translations). <a class="ref-back" href="#cite-1" aria-label="Back to the text">&#8617;</a>
2. {:#ref-2} Kim, Y., Rush, A. M. (2016). [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/). EMNLP. *Training a translator on a bigger translator's output.* <a class="ref-back" href="#cite-2" aria-label="Back to the text">&#8617;</a>
3. {:#ref-3} Gordon, M. A., Duh, K. (2019). [Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation](https://arxiv.org/abs/1912.03334). <a class="ref-back" href="#cite-3" aria-label="Back to the text">&#8617;</a>
4. {:#ref-4} Hinton, G., Vinyals, O., Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). *Soft targets and the temperature.* <a class="ref-back" href="#cite-4" aria-label="Back to the text">&#8617;</a>
5. {:#ref-5} Müller, R., Kornblith, S., Hinton, G. (2019). [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629) NeurIPS. *And when it gets in the way of distillation.* <a class="ref-back" href="#cite-5" aria-label="Back to the text">&#8617;</a>
6. {:#ref-6} Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). [Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study](https://arxiv.org/abs/2104.00676). ICLR. <a class="ref-back" href="#cite-6" aria-label="Back to the text">&#8617;</a>
7. {:#ref-7} Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). [Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies](https://aclanthology.org/2024.acl-long.110/). ACL. <a class="ref-back" href="#cite-7" aria-label="Back to the text">&#8617;</a>
8. {:#ref-8} Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS. <a class="ref-back" href="#cite-8" aria-label="Back to the text">&#8617;</a>
9. {:#ref-9} Popel, M., Bojar, O. (2018). [Training Tips for the Transformer Model](https://arxiv.org/abs/1804.00247). *Checkpoint averaging, measured.* <a class="ref-back" href="#cite-9" aria-label="Back to the text">&#8617;</a>
10. {:#ref-10} NLLB Team (2022). [No Language Left Behind](https://arxiv.org/abs/2207.04672). <a class="ref-back" href="#cite-10" aria-label="Back to the text">&#8617;</a>
11. {:#ref-11} Sennrich, R., Haddow, B., Birch, A. (2016). [Improving Neural Machine Translation Models with Monolingual Data](https://aclanthology.org/P16-1009/). ACL. *Back-translation.* <a class="ref-back" href="#cite-11" aria-label="Back to the text">&#8617;</a>
12. {:#ref-12} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT. *The teacher.*
13. {:#ref-13} Qwen Team (2024). [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), model card.
14. {:#ref-14} [Tatoeba](https://tatoeba.org), whose sentences are published under CC BY 2.0 FR.
{: .tfs-refs}





{% endraw %}
