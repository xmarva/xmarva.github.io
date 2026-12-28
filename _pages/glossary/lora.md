---
layout: term
permalink: /glossary/lora/
term: lora
title: LoRA
aka: Low-rank adaptation
seo_title: LoRA, the formula, the code and the rank
seo_description: "How LoRA fine-tunes a large model without changing its weights. The formula W + BA, code in PyTorch and in peft, which rank to choose and what r and alpha mean."
answer: LoRA fine-tunes a model while leaving its weights as they are. Two narrow matrices are placed beside a large one, only they are trained, and their product serves as a correction to it.
play:
  rank: Rank
  trained: Trained numbers
  share: Share of the matrix W
  accuracy: Accuracy on SST-2
  start: ["12,288", "2.1%", "90.9%"]
  note: Everything is drawn to one scale. The tall narrow B and the wide flat A multiply into a correction the size of W. The accuracy was measured on bert-base with LoRA on the queries and values of all twelve layers. Full fine-tuning gives 91.4%. At rank 384 the two narrow matrices would equal the large one, and there would be no point in them.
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
last_modified_at: 2026-12-28
---

{% include glossary/lora.liquid %}

## The LoRA formula

$$W' = W + \frac{\alpha}{r}\, B A$$

- $$W$$ is the large matrix, and it is frozen.
- $$A$$ squeezes the input down to $$r$$ numbers, and $$B$$ expands them again. The number $$r$$ is the rank.
- $$B$$ starts at zero, so the model takes its first step exactly from where it stood.
- $$\alpha$$ sets the strength of the correction. Dividing by $$r$$ spares you a new search for the learning rate each time you change the rank.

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

After training, the correction is poured into the large matrix, and the model runs as fast as before.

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
| `target_modules` | depends on the model | which layers get LoRA, `"all-linear"` takes every linear one |
| `lora_dropout` | 0 | the share of the input switched off in training |
| `use_rslora` | False | divide $$\alpha$$ by $$\sqrt{r}$$ instead of $$r$$ |

If peft answers “Please specify target_modules”, it doesn’t know your architecture. Name the layers yourself, `print(model)` shows what they are called.

## Which rank to choose

Accuracy of bert-base on SST-2 in percent, the mean of three runs. Full fine-tuning gives 91.4%.

| Rank | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Divided by $$r$$ | 90.3 | 90.7 | 90.9 | 90.6 | 90.9 | 90.6 |
| Divided by $$\sqrt{r}$$ | 90.5 | 90.6 | 90.9 | 90.9 | 91.4 | 91.4 |

On a simple task eight is enough. If you go higher, switch on `use_rslora`, or the division by $$r$$ will eat up what you added.

## What it saves

- To fine-tune the whole of Llama 3.1 8B, the weights, gradients and optimizer state alone take 128 GB. With LoRA it is about 17 GB, with QLoRA less than five.
- For GPT-3, ten thousand times fewer weights were trained, and the file with the result shrank from 350 GB to 35 MB.
