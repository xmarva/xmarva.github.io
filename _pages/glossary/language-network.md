---
layout: term
permalink: /glossary/language-network/
term: language-network
title: "Language network"
aka: "Language areas of the brain, Broca’s and Wernicke’s areas"
seo_title: "Language network, brain areas for speech and reading"
seo_description: "The language network is a set of brain areas that work when we read, listen and speak. Where it is, why it isn’t the same as thinking, and a check on GPT-2."
answer: "The language network is a set of areas in the brain that switch on when a person listens, reads, speaks or writes. In most people it lies mainly in the left half, on the side of the head above the ear and in front of it. The areas work together and hardly take part in arithmetic, music or solving puzzles. So the ability to speak and the ability to think are joined in the brain less closely than it seems from the inside."
draw:
  label: "How badly GPT-2 predicts a text. The whole model 2.67, without 92 random units 2.74, without 92 language units 3.90."
  rows:
    - { name: "whole model", width: 68, text: "2.67", rest: true }
    - { name: "92 random off", width: 70, text: "2.74", rest: true }
    - { name: "92 for language off", width: 100, text: "3.90" }
  note: "How badly the language model GPT-2 predicts the next word, the lower the better. If we switch off 92 units of 9,216 that answer to sentences more strongly than to nonsense, it gets much worse. If we switch off 92 random ones, almost nothing changes."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What is alike and what is different in language areas and language models"
sources:
  - "Fedorenko, E., Ivanova, A. A., & Regev, T. I. (2024). [The language network as a natural kind within the broader landscape of the human brain](https://doi.org/10.1038/s41583-024-00802-4). Nature Reviews Neuroscience, 25, 289–312."
  - "Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). PNAS, 118(45)."
  - "AlKhamissi, B., Tuckute, G., Bosselut, A., & Schrimpf, M. (2024). [The LLM language network: a neuroscientific approach for identifying causally task-relevant units](https://arxiv.org/abs/2411.02280)."
near: [fmri, encoding-model, ablation, language-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-language-network.png
og_image_alt: "Language network, brain areas for speech and reading"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it was found

In the 1860s the doctor Paul Broca described a patient who understood speech but could say only the syllable “tan”. After the patient’s death damage was found in the front part of the left half of the brain. A little later Carl Wernicke described the opposite case, when a person speaks fluently but the words don’t make sense, and the damage was further back. For a long time people thought that there was one area for speaking and another for understanding.

Today the picture is different. Evelina Fedorenko and colleagues give people in an [fMRI](/glossary/fmri/) scanner ordinary sentences and strings of made-up words like “dap blor fendle”. The areas that answer to sentences more strongly are the language network. By 2022 they had a map from 804 people. Almost all of these areas take part both in listening and in speaking, and both words and grammar matter to them.

## Language and thinking

If language were the same as thinking, these areas would work in any mental task. But they are quiet when a person counts, solves logic puzzles, listens to music or tries to understand what another person is thinking about. Other areas are busy then.

It is seen in patients as well. Some people after a severe stroke hardly understand or speak at all. Yet some of them can still do sums, play chess and find their way in a city.

## The same search in a language model

In 2024 Badr AlKhamissi and colleagues applied this method to neural networks. They looked for units that answer to sentences more strongly than to made-up words, and then switched them off. We’ll do this with GPT-2, using six sentences and six strings of nonsense.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
sentences = ["The old man opened the door and looked at the snow.", "My sister bought a red coat for the winter.",
             "They waited for the train until late in the evening.", "The children were playing near the river.",
             "She wrote a long letter to her best friend.", "The doctor asked him to come back on Monday."]
nonsense = ["Dap blor fendle osh plick marn trobe wux glent.", "Smork treb vand quil nosper gaft lum drine.",
            "Plon grist wabe torm skell fipe dunt yarg.", "Vosh klem prat zindle horp quess blane.",
            "Trull gop fesk marl wint jorb sney clack.", "Brup dorn skay molt grenk fwip tasp hule."]

def activity(texts):                                           # the mean response of every unit of the 12 layers
    out = []
    for text in texts:
        states = model(**tokenizer(text, return_tensors="pt"), output_hidden_states=True).hidden_states[1:]
        out.append(torch.stack([s[0, 1:].abs().mean(0) for s in states]))
    return torch.stack(out)

def surprise(silent, text):                                    # how badly the model predicts the text
    hooks = [block.register_forward_hook(lambda m, i, o, k=k: (o[0] if isinstance(o, tuple) else o).__setitem__((..., silent[k]), 0))
             for k, block in enumerate(model.transformer.h)]
    ids = tokenizer(text, return_tensors="pt").input_ids
    loss = model(ids, labels=ids).loss.item()
    [h.remove() for h in hooks]
    return loss

with torch.no_grad():
    a, b = activity(sentences), activity(nonsense)
    score = (a.mean(0) - b.mean(0)) / (a.var(0) + b.var(0)).sqrt()        # answers to sentences more than to nonsense
    chosen = score >= score.flatten().topk(92).values.min()               # 1% of 9,216 units
    text = ("When the rain stopped, we went out for a walk in the park and met an old friend of my father. "
            "He told us about his new house near the sea. In the evening we had dinner together and talked about the past.")
    print("whole model                     ", round(surprise(torch.zeros_like(chosen), text), 2))
    print("without 92 language units       ", round(surprise(chosen, text), 2))
    others = []
    for seed in range(10):
        some = torch.zeros(chosen.numel(), dtype=torch.bool)
        some[torch.randperm(chosen.numel(), generator=torch.Generator().manual_seed(seed))[:92]] = True
        others.append(surprise(some.view_as(chosen), text))
    print("without 92 random units         ", round(sum(others) / 10, 2), "  from", round(min(others), 2), "to", round(max(others), 2))
```

<pre class="gl-out" markdown="0"><code>whole model                      2.67
without 92 language units        3.9
without 92 random units          2.74   from 2.68 to 2.96</code></pre>

The number shows how badly the model predicts the next word, the lower the better. Without 92 language units, 1% of all, it rises from 2.67 to 3.90. Without the same number of random ones it stays almost the same, 2.74 on average and from 2.68 to 2.96 in ten tries. So this 1% matters to the model far more than its size suggests.

This is a small check on one text. AlKhamissi and colleagues did it on many models, and the result was similar.

## What is alike and what isn’t

The numbers from inside language models predict quite well how the language network will answer to a sentence. In 2021 Martin Schrimpf and colleagues compared 43 models, and those that guessed the next word better also predicted the brain better.

It doesn’t follow that the brain works like GPT. The prediction rests mostly on what the text is about. In later experiments the words of a sentence were shuffled, and the prediction became worse only by 8–24%. The largest models of today also read thousands of times more text than a person hears in a lifetime.

These studies also suggest one more thing. A model that speaks smoothly doesn’t necessarily think well. In a person these are different abilities, and they are worth checking separately in a model too.
