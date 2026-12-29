---
layout: term
permalink: /glossary/rmsnorm/
term: rmsnorm
title: "RMSNorm"
aka: "Root mean square normalization"
seo_title: "RMSNorm, a simpler LayerNorm in Llama and Qwen"
seo_description: "How RMSNorm differs from LayerNorm, why a model can do without subtracting the mean, what happens in 16 bits, and a check on GPT-2 with code."
answer: "RMSNorm brings a list of numbers inside a neural network to a standard size. Every number is divided by the same value, which shows how large the numbers in the list are. Without this the numbers grow from layer to layer until the calculation breaks down. LayerNorm, the older method, also subtracts the mean first. RMSNorm skips this step, so it is quicker to compute, and the quality of the model stays about the same. The language models Llama, Qwen, Mistral and DeepSeek use it."
draw:
  label: "The list 2, 4, 6, 8. After RMSNorm it is 0.37, 0.73, 1.10, 1.46. After LayerNorm it is minus 1.34, minus 0.45, 0.45, 1.34."
  cells:
    - { name: "list", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "RMSNorm", cells: ["+0.37", "+0.73", "+1.10", "+1.46"] }
    - { name: "LayerNorm", cells: ["-−1.34", "-−0.45", "-0.45", "-1.34"] }
  note: "One list of numbers after RMSNorm and after LayerNorm. RMSNorm only made the numbers smaller, and the last is still four times the first. LayerNorm also moved them, so that their mean became zero."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "RMSNorm in code and its place in Llama"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Which normalization the small models of today use"
sources:
  - "Zhang, B., & Sennrich, R. (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). NeurIPS."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [layernorm, swiglu, number-formats, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-rmsnorm.png
og_image_alt: "RMSNorm, a simpler LayerNorm in Llama and Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}$$

Here $$x$$ is a list of $$d$$ numbers, for example the vector that describes one token. Below the line is their root mean square, hence the letters RMS. Each number is squared, the mean of the squares is taken, and then the root of it. This gives the typical size of the numbers, whatever their signs. The tiny number $$\epsilon$$ is there so that we never divide by zero.

The letter $$\gamma$$ stands for a list of learned numbers, one for each number in $$x$$. With it the model chooses the scale it needs. The sign $$\odot$$ means that the lists are multiplied number by number.

```python
import torch
from torch import nn

def rms_norm(x, scale, eps=1e-6):
    size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)
    return scale * x / size

show = lambda v: [round(n, 2) for n in v.tolist()]
for x in (torch.tensor([2., 4., 6., 8.]), torch.tensor([3., -5., 4., -2.])):
    print("vector   ", show(x))
    print("RMSNorm  ", show(rms_norm(x, torch.ones(4))))
    print("PyTorch  ", show(nn.RMSNorm(4, eps=1e-6)(x)))
    print("LayerNorm", show(nn.LayerNorm(4)(x)))
```

<pre class="gl-out" markdown="0"><code>vector    [2.0, 4.0, 6.0, 8.0]
RMSNorm   [0.37, 0.73, 1.1, 1.46]
PyTorch   [0.37, 0.73, 1.1, 1.46]
LayerNorm [-1.34, -0.45, 0.45, 1.34]
vector    [3.0, -5.0, 4.0, -2.0]
RMSNorm   [0.82, -1.36, 1.09, -0.54]
PyTorch   [0.82, -1.36, 1.09, -0.54]
LayerNorm [0.82, -1.36, 1.09, -0.54]</code></pre>

Our function gives the same as the one in PyTorch. For the first list RMSNorm and [LayerNorm](/glossary/layernorm/) give different results. The mean of the second list is zero, there is nothing to subtract, and the results are the same.

## Why the mean can be left alone

Biao Zhang and Rico Sennrich proposed RMSNorm in 2019. They assumed that LayerNorm helps because it keeps the size of the numbers in check, and that subtracting the mean isn’t needed.

Let us check this on the language model GPT-2. It was trained with LayerNorm. We stop subtracting the mean, without any further training.

```python
import torch
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

means = []

class NoMean(nn.Module):  # LayerNorm that no longer subtracts the mean
    def __init__(self, old):
        super().__init__()
        self.old = old

    def forward(self, x):
        means.append((x.mean(dim=-1).abs() / x.std(dim=-1)).median().item())
        size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        return self.old.weight * x / size + self.old.bias

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)
body = gpt2.transformer
with torch.no_grad():
    print(f"LayerNorm      error {gpt2(ids, labels=ids).loss:.2f}")
    for layer in body.h:
        layer.ln_1, layer.ln_2 = NoMean(layer.ln_1), NoMean(layer.ln_2)
    body.ln_f = NoMean(body.ln_f)
    print(f"without mean   error {gpt2(ids, labels=ids).loss:.2f}")
print(f"the mean is {min(means):.3f} to {max(means):.3f} of the spread")
```

<pre class="gl-out" markdown="0"><code>LayerNorm      error 3.05
without mean   error 3.18
the mean is 0.010 to 0.023 of the spread</code></pre>

The error shows how badly the model guesses the next token in a long text. It grew from 3.05 to 3.18, so the model works almost as before. For comparison, if the [activation function](/glossary/gelu/) of the same model is replaced, the error on the same text rises above 5.

The last line explains why. In the vectors inside GPT-2 the mean is only 1 or 2% of the spread, that is, of how far the numbers usually lie from their mean. It is so close to zero that subtracting it changes little.

The small loss here comes from the fact that the weights of GPT-2 were fitted to LayerNorm. A model trained with RMSNorm from the start fits its weights to RMSNorm. In 2021 Sharan Narang and colleagues tested dozens of changes to the transformer, and RMSNorm was among the few that improved the results. It also made training faster.

The authors of RMSNorm measured the gain in time too. With it a transformer for translation trained about 7% faster.

## Squares don’t fit into 16 bits

To save memory, models often set aside 16 bits for each number, that is, 16 zeros and ones. The fewer the bits, the smaller the largest number that can be written down. In one of these [formats](/glossary/number-formats/), float16, it is 65,504. RMSNorm squares the numbers, and the square of 300 is already 90,000.

```python
import torch

x = torch.tensor([300., -200., 100., 50.])
print("16 bits", (x.half() ** 2).mean().sqrt().item())
print("32 bits", round((x ** 2).mean().sqrt().item(), 1))
```

<pre class="gl-out" markdown="0"><code>16 bits inf
32 bits 188.7</code></pre>

In 16 bits the result is `inf`, infinity, and in 32 bits it is correct. So in published models the numbers are converted to 32 bits for RMSNorm and back again after it. Do the same if you write it yourself.

## Where it is used

RMSNorm is used in Llama, Qwen, Mistral and DeepSeek. You can recognise it by the file with the model’s settings, `config.json`, which has a line `rms_norm_eps`. It holds the $$\epsilon$$ of the formula. PyTorch has a ready function, `nn.RMSNorm`.
