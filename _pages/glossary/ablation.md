---
layout: term
permalink: /glossary/ablation/
term: ablation
title: "Ablation study"
aka: "Ablation, ablation test"
seo_title: "Ablation study, finding out what a part is for"
seo_description: "An ablation study removes one part of a model at a time and measures what gets worse. How it is done, a test on GPT-2, and how to read the results."
answer: "An ablation study is a test in which one part of a system is removed and one looks at how much worse the system works without it. If the result hardly changes, the system can do without this part as long as the others are in place. In machine learning, new models usually have several new details at once, and this test helps to find out which of them really helped. The word came from medicine and biology, where ablation means the removal of tissue."
draw:
  label: "The error of GPT-2 without one of its layers. All 12 layers 3.41, without layer 1 7.46, without layer 6 3.47, without layer 12 4.51."
  rows:
    - { name: "all layers", width: 46, text: "3.41", rest: true }
    - { name: "without 1", width: 100, text: "7.46" }
    - { name: "without 6", width: 47, text: "3.47", rest: true }
    - { name: "without 12", width: 60, text: "4.51" }
  note: "The error of the whole language model GPT-2 and of the same model without one of its twelve layers, that is, stages of processing. It is measured on a short story. The smaller the error, the better it predicts the next word."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "A ladder of ablations on the way from the first transformer to Llama"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How the same question is answered for settings, such as the learning rate"
sources:
  - "Veit, A., Wilber, M., & Belongie, S. (2016). [Residual networks behave like ensembles of relatively shallow networks](https://arxiv.org/abs/1605.06431). NeurIPS."
  - "Newell, A. (1975). A tutorial on speech understanding systems. In D. R. Reddy (Ed.), Speech recognition (pp. 3–54). Academic Press."
near: [residual-connection, learning-rate, logit-lens, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-ablation.png
og_image_alt: "Ablation study, finding out what a part is for"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Twelve layers, removed one at a time

GPT-2 is a small language model of 2019. It passes a text through twelve layers, that is, twelve stages of processing, and predicts what comes next. Let us see which of them it can do without. We take a short story, remove one layer, measure the error, put the layer back and remove the next one.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

text = ("The harbour was quiet that morning. Three boats had gone out before dawn, "
        "and nobody expected them back until evening. An old man sat on the wall and "
        "mended a net. When the wind changed, he looked at the sky, put the net down "
        "and walked to the lighthouse to warn the keeper. By noon the sea was white "
        "with foam, and the first boat came home.")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(text, return_tensors="pt").input_ids
layers = list(gpt2.transformer.h)

def error(chosen):  # the error in guessing the next token, with these layers only
    gpt2.transformer.h = torch.nn.ModuleList(chosen)
    with torch.no_grad():
        return gpt2(ids, labels=ids, use_cache=False).loss.item()

print(f"all 12 layers       error {error(layers):.2f}")
for number in range(12):
    left = layers[:number] + layers[number + 1:]
    print(f"without layer {number + 1:2}    error {error(left):.2f}")
print(f"without layers 4-8  error {error(layers[:3] + layers[8:]):.2f}")
```

<pre class="gl-out" markdown="0"><code>all 12 layers       error 3.41
without layer  1    error 7.46
without layer  2    error 3.40
without layer  3    error 3.52
without layer  4    error 3.50
without layer  5    error 3.49
without layer  6    error 3.47
without layer  7    error 3.52
without layer  8    error 3.54
without layer  9    error 3.52
without layer 10    error 3.56
without layer 11    error 3.45
without layer 12    error 4.51
without layers 4-8  error 4.50</code></pre>

The error is [cross-entropy](/glossary/cross-entropy/). It gets larger when the model gives less probability to the word that really came next.

The whole model has an error of 3.41. Without the first layer it is 7.46, so the model hardly understands the text. Without the last it is 4.51. Without any of the other ten the error is between 3.40 and 3.56, almost the same as before.

So is the first layer the most important and are the middle ones unnecessary? This doesn’t follow yet. In the last line five middle layers are removed at once, from the fourth to the eighth, and the error grows to 4.50. The model can do without any one of them, but without all five it makes about as many mistakes as without the last layer. So their work is needed after all.

Andreas Veit and colleagues found the same in networks for photos in 2016. They removed single layers from a trained network with [residual connections](/glossary/residual-connection/), where each layer adds its result to what it has received, and the network worked almost as well as before. The more layers they removed, the more mistakes it made.

## Two ways to do it

In our example the part was removed from a finished model. This is fast and shows what the model relies on now.

When people want to know whether a detail is worth having at all, they train the model again without it. This takes longer, but the answer is more honest, because the other parts have had a chance to take over the work.

In our [lesson about Llama](/blog/2026/transformers-from-scratch-05-llama/#10-the-ablation-ladder), a family of language models from Meta, the models are also trained anew, but in the opposite direction. We start from the transformer, the network of 2017 on which today’s language models are built, and add modern details one by one. After each addition the model is trained from the beginning, and one can see what this detail gave.

## How to read the results

| What to look at | Why |
|---|---|
| Was only one thing changed | otherwise it isn’t clear what helped |
| Was training repeated from another random start | training begins with random numbers, so a difference of a tenth of a percentage point may be chance |
| Were the settings chosen again | with a new part the model may need another [learning rate](/glossary/learning-rate/), that is, another size of corrections, and with the old one the part will look useless |
| Are there tests with several parts removed | two parts may replace one another |

The last row of the table is about an easy mistake to make. If two parts do the same job, removing either of them changes nothing, and one may decide that neither is needed.

## Where the word comes from

In AI the term is credited to Allen Newell, who used it in the 1970s when he wrote about programs that recognise speech. He compared these studies with experiments in biology, where a part of an organism is removed to find out what it does.
