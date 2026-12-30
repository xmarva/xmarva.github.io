---
layout: term
permalink: /glossary/ia3/
term: ia3
title: "(IA)³"
aka: "IA3, Infused Adapter by Inhibiting and Amplifying Inner Activations"
seo_title: "IA3, fine-tuning with a few thousand multipliers"
seo_description: "(IA)³ teaches a finished model a new task by multiplying some of its inner numbers. How it works, how few numbers it trains, and how it compares with LoRA."
answer: "(IA)³, or IA3, is a very economical way of teaching a finished model a new task. The model itself isn’t changed. Some of the numbers it computes on the way to the answer are multiplied by factors, and only these factors are trained. A factor above 1 makes its number stronger, below 1 weaker, and zero switches it off. In BERT, a model that reads texts, there are 55 thousand factors for 110 million numbers of its own."
draw:
  label: "Numbers trained by three ways of teaching BERT a new task. All weights 110 million, LoRA 294,912, IA3 55,296."
  rows:
    - { name: "all weights", width: 100, text: "110 million", rest: true }
    - { name: "LoRA", width: 2, text: "294,912" }
    - { name: "IA3", width: 1, text: "55,296" }
  note: "How many numbers have to be trained to teach BERT, a model that reads texts, a new task. In the first case it is all the numbers of the model, in the other two only small additions to it."
lessons:
  - url: /blog/2025/adapters/
    why: "How to add the factors to BERT in Python, with a comparison of ten methods"
sources:
  - "Liu, H., Tam, D., Muqeeth, M., et al. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). NeurIPS."
near: [lora, adapter, prompt-tuning, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ia3.png
og_image_alt: "IA3, fine-tuning with a few thousand multipliers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Four numbers and four factors

A neural network consists of layers, that is, stages of processing. Each of them receives a list of numbers, multiplies it by a table of weights, the numbers it has learned, and passes a new list on. In (IA)³ this new list is multiplied by factors, one for each number.

```python
import torch
from torch import nn

torch.manual_seed(0)
key = nn.Linear(4, 4, bias=False)        # a part of a finished model
key.weight.requires_grad = False         # it isn't trained
scale = nn.Parameter(torch.ones(4))      # one number for each output

x = torch.randn(1, 4)
print("before ", [round(v, 2) for v in key(x)[0].tolist()])
with torch.no_grad():
    scale.copy_(torch.tensor([1.0, 0.0, 2.0, 1.0]))  # as if training had found it
print("after  ", [round(v, 2) for v in (key(x) * scale)[0].tolist()])

layers, width = 12, 768                  # the sizes of bert-base
trained = layers * (width + width + 4 * width)  # keys, values, feed-forward network
print(f"numbers to train {trained:,}, that is {trained / 110e6:.2%} of the model")
```

<pre class="gl-out" markdown="0"><code>before  [0.07, 0.16, 0.05, 0.6]
after   [0.07, 0.0, 0.1, 0.6]
numbers to train 55,296, that is 0.05% of the model</code></pre>

The factors here are 1, 0, 2 and 1. The first number hasn’t changed, the second has become zero, the third has doubled, and the fourth is the same. We set these factors by hand. In real training they start from ones, which change nothing, and training moves them up or down.

This is where the long name comes from, *Infused Adapter by Inhibiting and Amplifying Inner Activations*. *Activations* are the numbers inside a network, *inhibiting* means making them weaker, and *amplifying* means making them stronger. The initials I and A occur in the name three times, hence the ³.

## Where the factors stand

In a [transformer](/glossary/transformer/), the kind of network behind today’s language models, they are put in three places of each layer. Two are in [attention](/glossary/query-key-value/), the part where words exchange information. There the factors multiply the keys, by which words are found, and the values, which are passed on. The third place is in the middle of the [feed-forward network](/glossary/feed-forward/), the part that processes each word separately.

For BERT this gives 768 + 768 + 3,072 = 4,608 factors in each layer. There are 12 layers, so 55,296 in all. This is the number in the last line of the program, 0.05% of the model.

## How well it works

In [our comparison](/blog/2025/adapters/#the-same-task-ten-ways) BERT learned to tell good film reviews from bad ones in ten ways.

| Way | Numbers trained | Right answers |
|---|---|---|
| All the weights | 110 million | 91.4% |
| [LoRA](/glossary/lora/) | 294,912 | 90.9% |
| (IA)³ | 55,296 | 89.6% |
| Only the last layer, which gives the answer | none inside the model | 85.9% |

(IA)³ is 1.8 percentage points behind the training of all the weights, though it trains two thousand times fewer numbers. LoRA, which trains two narrow tables of numbers beside some of the large ones, stands between them.

## When it is useful

Haokun Liu, Colin Raffel and colleagues proposed the method in 2022 for cases where there are very few examples, a few dozen. Before that people often put such examples right into the request to a large model. The authors showed that training with (IA)³ gave more right answers and cost much less computation for each new question.

After the training the factors can be multiplied into the model’s weights. Then the model has as many numbers as before and works at the same speed.

If there are many examples or the task is difficult, LoRA is usually chosen. It has more numbers and can change the model more.
