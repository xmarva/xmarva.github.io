---
layout: term
permalink: /glossary/layernorm/
term: layernorm
title: "LayerNorm"
aka: "Layer normalization"
seo_title: "LayerNorm, how a language model keeps numbers in range"
seo_description: "What LayerNorm does to the numbers inside a model, what happens to GPT-2 without it, where it stands in a layer, and how it differs from BatchNorm."
answer: "LayerNorm brings a list of numbers inside a neural network to a standard form. It subtracts their mean and divides them by their spread. After that the mean is zero and the typical size of a number is one. In a language model this is done in every layer. Without it the numbers grow from layer to layer until the calculation breaks down."
draw:
  label: "Two lists of numbers, 2, 4, 6, 8 and 200, 400, 600, 800. After LayerNorm both become minus 1.34, minus 0.45, 0.45, 1.34."
  cells:
    - { name: "list", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "100 times larger", cells: ["-200", "-400", "-600", "-800"] }
    - { name: "after LayerNorm", cells: ["+−1.34", "+−0.45", "+0.45", "+1.34"] }
  note: "Two lists, the second a hundred times larger than the first. After LayerNorm both turn into the same one, shown in the bottom row."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "LayerNorm in a transformer written from scratch"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Normalization before a layer or after it, a comparison"
sources:
  - "Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer normalization](https://arxiv.org/abs/1607.06450). arXiv."
  - "Ioffe, S., & Szegedy, C. (2015). [Batch normalization: accelerating deep network training by reducing internal covariate shift](https://arxiv.org/abs/1502.03167). ICML."
  - "Xiong, R., Yang, Y., He, D., et al. (2020). [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745). ICML."
  - "Zhu, J., Chen, X., He, K., LeCun, Y., & Liu, Z. (2025). [Transformers without normalization](https://arxiv.org/abs/2503.10622). CVPR."
near: [rmsnorm, residual-connection, warmup, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-layernorm.png
og_image_alt: "LayerNorm, how a language model keeps numbers in range"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

Here $$x$$ is a list of numbers, for example the vector that describes one token. $$\mu$$ is the mean of these numbers and $$\sigma^2$$ is their variance, the mean square of the distance from $$\mu$$. The square root of the variance is the spread, also called the standard deviation. It shows how far the numbers usually lie from their mean. The tiny number $$\epsilon$$ is there so that we never divide by zero.

The letters $$\gamma$$ and $$\beta$$ stand for two lists of learned numbers. After the normalization each number is multiplied by its own $$\gamma$$ and shifted by its own $$\beta$$, so the model can choose a scale that suits it. The sign $$\odot$$ means that the lists are multiplied number by number.

```python
import torch
from torch import nn

def layer_norm(x, scale, shift, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return scale * (x - mean) / torch.sqrt(variance + eps) + shift

x = torch.tensor([[2., 4., 6., 8.]])
norm = nn.LayerNorm(4)  # at the start the scale is 1 and the shift is 0
show = lambda v: [round(n, 2) for n in v[0].tolist()]
print("by hand  ", show(layer_norm(x, norm.weight, norm.bias)))
print("PyTorch  ", show(norm(x)))
print("100 times", show(norm(100 * x)))
print("plus 50  ", show(norm(x + 50)))
```

<pre class="gl-out" markdown="0"><code>by hand   [-1.34, -0.45, 0.45, 1.34]
PyTorch   [-1.34, -0.45, 0.45, 1.34]
100 times [-1.34, -0.45, 0.45, 1.34]
plus 50   [-1.34, -0.45, 0.45, 1.34]</code></pre>

In the first two lines our function gives the same as the one in PyTorch. In the next two we made all the numbers a hundred times larger or added 50 to each. The result didn’t change.

## What happens without it

Every layer of a language model adds its result to the vector of a token, and the numbers in the vector gradually grow. Let us measure this in the language model GPT-2 and then switch LayerNorm off inside the layers.

```python
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "Ada Lovelace wrote the first program for a machine never built."
ids = tokenizer(text, return_tensors="pt").input_ids

sizes = []  # the mean size of a number in the last vector, signs ignored
for layer in gpt2.transformer.h:
    layer.register_forward_pre_hook(lambda module, given:
        sizes.append(given[0][0, -1].abs().mean().item()))
with torch.no_grad():
    print("with LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.1f}" for size in sizes])
    sizes.clear()
    for layer in gpt2.transformer.h:
        layer.ln_1 = layer.ln_2 = nn.Identity()  # does nothing
    print("without LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.0e}" for size in sizes])
```

<pre class="gl-out" markdown="0"><code>with LayerNorm
error 4.45
sizes 0.1 0.7 0.7 0.8 0.9 1.0 1.2 1.5 1.8 2.2 2.7 3.5
without LayerNorm
error nan
sizes 8e-02 5e+01 9e+03 7e+06 1e+09 1e+12 8e+13 2e+16 4e+18 nan nan nan</code></pre>

The *error* shows how badly the model guesses each next token. *Sizes* are the mean size of the numbers, signs ignored, in the vector of the last token before each of the twelve layers.

With LayerNorm the numbers grew from 0.1 to 3.5. Before every calculation LayerNorm brings them back to the same scale, so this growth does no harm.

Without it each layer receives larger numbers than usual and gives back larger ones still. Before the ninth layer the size is already 4e+18, which is a four with eighteen zeros. Further multiplications give numbers that no longer fit into the memory set aside for them. The result is `nan`, *not a number*, and there is no answer.

GPT-2 was trained with LayerNorm and depends on it. A model can also be trained without it if something else holds the numbers back. In 2025 Jiachen Zhu and colleagues replaced the normalization with the hyperbolic tangent, a simple curve that turns any number into one between −1 and 1, and the quality didn’t fall.

## Before the calculation or after it

Language models are built on the transformer. In the first one, in 2017, LayerNorm stood after the addition, where the result of a layer is added to the vector. This is called post-norm. The model BERT is built the same way.

GPT-2 and most later models normalize the numbers before the calculation. This is called pre-norm. In 2020 Ruibin Xiong and colleagues showed what is gained by it. With post-norm the weights may be changed only a little at the beginning of training, otherwise it fails. This is called [warm-up](/blog/2026/transformers-from-scratch-05-llama/#first-warm-up). With pre-norm the training can do without it.

## LayerNorm and BatchNorm

BatchNorm is an older normalization, common in networks for images. The two differ in which numbers the mean is taken over.

| | LayerNorm | BatchNorm |
|---|---|---|
| What is averaged | all the numbers of one list | the numbers in the same place of the list, over all examples processed together |
| Does the result depend on the other examples? | no | yes, in training |
| When the model is in use | works as in training | uses means saved in training |
| Where it is found | language models | networks for images, such as ResNet |

Texts differ in length, and only a few of them reach the far places. A mean over several examples is unreliable there, so a normalization that doesn’t need other examples suits language models better.

Many new models use [RMSNorm](/glossary/rmsnorm/), a simpler version that doesn’t subtract the mean.
