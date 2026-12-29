---
layout: term
permalink: /glossary/lora/
term: lora
title: LoRA
aka: Low-rank adaptation
seo_title: LoRA, the formula, the code and the rank
seo_description: "How LoRA fine-tunes a large model without changing its weights. The formula W + BA, code in PyTorch and in peft, which rank to choose and what r and alpha mean."
answer: LoRA is a way to fine-tune a finished model, that is to go on training it for a new task, while leaving its weights as they are. Two narrow matrices are placed beside a large matrix of weights. Only they are trained, and their product serves as a correction to the large one.
play:
  rank: Rank
  trained: Trained numbers
  share: Share of the matrix W
  accuracy: Accuracy on reviews (SST-2)
  start: ["12,288", "2.1%", "90.9%"]
  note: Everything is drawn to one scale. The tall narrow B and the wide flat A multiply into a correction the size of W. The accuracy was measured on the model bert-base. In each of its twelve layers the correction was added to two matrices of attention, the ones that turn words into queries and values. Full fine-tuning gives 91.4%. At rank 384 the two narrow matrices would hold as many numbers as the large one, and there would be no point in them.
lessons:
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Why two narrow matrices are enough, with formulas and experiments"
  - url: /blog/2025/adapters/
    why: "LoRA next to the other ways to fine-tune on a budget"
sources:
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Kalajdzievski, D. (2023). [A rank stabilization scaling factor for fine-tuning with LoRA](https://arxiv.org/abs/2312.03732). arXiv."
near: [qlora, adapter, ia3, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-lora.png
og_image_alt: LoRA, the formula, the code and the rank
last_modified_at: 2026-12-29
---

{% include glossary/lora.liquid %}

## The LoRA formula

$$W' = W + \frac{\alpha}{r}\, B A$$

- $$W$$ is the large matrix, and it is frozen.
- $$A$$ squeezes the input down to $$r$$ numbers, and $$B$$ expands them again. The number $$r$$ is the rank.
- $$B$$ is filled with zeros at first. The correction $$BA$$ is then zero too, and before the first step of training the model answers just as it did.
- $$\alpha$$ sets the strength of the correction. Dividing by $$r$$ spares you a new search for the learning rate, the size of the step by which the weights change, each time you change the rank.

## In PyTorch

```python
import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)  # the old weights stay as they are
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # so W + BA starts as W
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


layer = LoRA(nn.Linear(768, 768))
trained = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(trained, "of", layer.base.weight.numel())

x = torch.randn(4, 768)
print(torch.equal(layer(x), layer.base(x)))  # nothing has changed yet

nn.init.normal_(layer.B, std=0.01)  # as if it had been trained
before = layer(x)
with torch.no_grad():
    layer.base.weight += layer.scale * layer.B @ layer.A  # merge
print(torch.allclose(before, layer.base(x), atol=1e-4))
```

<pre class="gl-out" markdown="0"><code>12288 of 589824
True
True</code></pre>

There are 12,288 numbers to train, and the large matrix has 589,824. The first True means that before training the layer answers exactly as it did.

After training, the correction is added to the large matrix. The second True shows that the answers don’t change because of it. There are no extra multiplications any more, and the model runs as fast as before.

## In the peft library

```python
from peft import LoraConfig, get_peft_model
from transformers import BertConfig, BertForSequenceClassification

model = BertForSequenceClassification(BertConfig(num_labels=2))  # bert-base, untrained
config = LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"])
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

<pre class="gl-out" markdown="0"><code>trainable params: 294,912 || all params: 109,778,690 || trainable%: 0.2686</code></pre>

| Parameter | Default | What it does |
|---|---|---|
| `r` | 8 | the rank, the width of the two new matrices |
| `lora_alpha` | 8 | the strength of the correction |
| `target_modules` | depends on the model | which matrices get LoRA. Here `query` and `value` compute the [queries and values](/glossary/query-key-value/) of attention, and `"all-linear"` takes every matrix of the linear layers |
| `lora_dropout` | 0 | what share of the input numbers is set to zero at random in training |
| `use_rslora` | False | divide $$\alpha$$ by $$\sqrt{r}$$ instead of $$r$$ |

If peft answers “Please specify target_modules”, it doesn’t know your architecture. Name the layers yourself, `print(model)` shows what they are called.

## Which rank to choose

We taught the small model bert-base to tell a good film review from a bad one. The set of such reviews is called SST-2. The table gives the accuracy in percent, the mean of three runs. In the first row $$\alpha$$ was divided by $$r$$, in the second by $$\sqrt{r}$$. Full fine-tuning gives 91.4%.

| Rank | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Divided by $$r$$ | 90.3 | 90.7 | 90.9 | 90.6 | 90.9 | 90.6 |
| Divided by $$\sqrt{r}$$ | 90.5 | 90.6 | 90.9 | 90.9 | 91.4 | 91.4 |

On a simple task eight is enough. If you go higher, switch on `use_rslora`. With the usual division by $$r$$ the factor $$\alpha / r$$ shrinks as the rank grows, and the correction gets weaker.

## What it saves

- To fine-tune the whole of Llama 3.1 8B, the weights, the corrections to them (the gradients) and the optimizer’s records of past steps alone take 128 GB. With LoRA it is about 17 GB. With QLoRA, where the large model is also compressed to 4 bits per weight, it is less than five.
- For GPT-3, ten thousand times fewer weights were trained, and the file with the result shrank from 350 GB to 35 MB.
