---
layout: term
permalink: /glossary/qlora/
term: qlora
title: "QLoRA"
aka: "Quantized LoRA, 4-bit fine-tuning"
seo_title: "QLoRA, fine-tuning a large model on one graphics card"
seo_description: "QLoRA squeezes the weights of a model to 4 bits and trains a small addition beside them. How much memory it saves and what 4-bit numbers look like, in Python."
answer: "QLoRA is a way of teaching a finished large model a new task on one graphics card. The numbers of the model itself, its weights, are squeezed from the usual 16 bits to 4, so they take up four times less space, and they are no longer changed. A small addition with ordinary numbers is put beside them, and only it is trained. In this way a model with 65 billion weights was trained on a card with 48 GB of memory."
draw:
  label: "Memory needed to train a model with 70 billion weights. All weights 847 GB, LoRA 142 GB, QLoRA 38 GB."
  rows:
    - { name: "all weights", width: 100, text: "847 GB", rest: true }
    - { name: "LoRA", width: 17, text: "142 GB", rest: true }
    - { name: "QLoRA", width: 5, text: "38 GB" }
  note: "About how much memory it takes to train a model with 70 billion weights further. In the first case all of them are changed, in the second only a small addition, and in the third the model itself is squeezed to 4 bits as well."
lessons:
  - url: /blog/2025/adapters/
    why: "QLoRA beside other ways to train only a small part of a model"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "LoRA, the small addition that QLoRA trains"
sources:
  - "Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). NeurIPS."
  - "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
near: [lora, quantization, number-formats, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-qlora.png
og_image_alt: "QLoRA, fine-tuning a large model on one graphics card"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Where the memory goes

Extra training of a finished model is called [fine-tuning](/glossary/fine-tuning/). In the ordinary way it needs four things for every weight. These are the weight itself, the gradient that shows how to correct it, and two averages that the training method [Adam](/glossary/adam/) keeps. The first two take 2 bytes each and the averages 4 bytes each, together 12 bytes for each weight.

[LoRA](/glossary/lora/) leaves the model alone and trains two narrow tables of numbers beside some of the large ones. There are few numbers in them, so gradients and averages take almost nothing. The model’s weights remain, 2 bytes each.

QLoRA goes one step further and stores these weights in half a byte, 4 bits. Such squeezing is called [quantization](/glossary/quantization/), hence the letter Q in the name.

```python
for name, billions, layers, width in (("8 billion", 8.03, 32, 4096),
                                      ("70 billion", 70.55, 80, 8192)):
    # LoRA of rank 16 on the four square tables of attention (a rough count)
    lora = layers * 4 * 2 * width * 16 / 1e9
    full = billions * (2 + 2 + 8)            # weights, gradients, two averages of Adam
    adapter = billions * 2 + lora * 16       # frozen weights, everything for LoRA
    squeezed = billions * 4.127 / 8 + lora * 16
    print(f"{name:10}  all weights {full:4.0f} GB   LoRA {adapter:4.0f} GB",
          f"  QLoRA {squeezed:3.0f} GB")
```

<pre class="gl-out" markdown="0"><code>8 billion   all weights   96 GB   LoRA   16 GB   QLoRA   4 GB
70 billion  all weights  847 GB   LoRA  142 GB   QLoRA  38 GB</code></pre>

For a model with 70 billion weights this is 38 GB in place of 847 (GB means gigabytes). This is a rough count. The numbers computed on the way through the network also take memory, and they aren’t included.

## Sixteen values

With 4 bits one can write only 16 different numbers. So the weights are divided into groups of 64, and each group stores its largest size, one ordinary number. Every weight in the group is divided by it and replaced with the nearest of the 16 values. When the model works, the values are multiplied back. Together with this number a weight takes 4.127 bits, as one can see in the program above.

Which 16 values should be chosen? In a neural network most weights are close to zero, and large ones are rare. So it is worth placing the values more densely near zero. This set is called NF4, from *normal float*, because the weights are spread roughly along the normal distribution, the bell curve.

```python
import torch
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
weights = gpt2.transformer.h[5].mlp.c_fc.weight.detach().T.reshape(-1, 64)
largest = weights.abs().amax(dim=1, keepdim=True)  # one number for 64 weights

# sixteen values placed evenly, and sixteen placed where the weights are
even = torch.linspace(-1, 1, 16)
nf4 = torch.tensor([-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1])

for name, values in (("even", even), ("NF4", nf4)):
    code = (weights / largest).unsqueeze(-1).sub(values).abs().argmin(dim=-1)
    restored = values[code] * largest
    print(f"{name:5} mean error {(weights - restored).abs().mean():.4f}")
print(f"mean size of a weight {weights.abs().mean():.4f}")
print("the first codes", code[0, :10].tolist())
```

<pre class="gl-out" markdown="0"><code>even  mean error 0.0107
NF4   mean error 0.0091
mean size of a weight 0.0996
the first codes [6, 8, 6, 5, 12, 4, 3, 10, 1, 5]</code></pre>

We take one table of weights from the small language model GPT-2, squeeze it and restore it. With 16 evenly spaced values (*even*) a restored weight differs from the real one by 0.0107 on average, and with NF4 by 0.0091. The mean size of a weight is about 0.1, so a weight is off by about a tenth.

The last line shows what is stored. For each weight it is the place of its value in the list of sixteen, counted from 0 to 15.

## Why the model still works

An error of a tenth in each weight sounds large. But the errors go in both directions and partly cancel out when thousands of numbers are added up. And the addition is trained on top of the squeezed model, so it can make up for some of what was lost.

Tim Dettmers and colleagues published the method in 2023. They trained a family of models called Guanaco, and the best of them reached 99.3% of ChatGPT’s score in a comparison of answers. The training took one day on one graphics card. The score was given by GPT-4, and the authors themselves advised caution with such comparisons.

## What to keep in mind

The training is slower than with LoRA, because the weights have to be turned back into ordinary numbers at each step.

The addition stays separate. It takes tens or hundreds of megabytes, and one can keep several additions for different tasks beside one model.

If the model and LoRA fit into memory without squeezing, QLoRA isn’t needed. It is useful when without it the model doesn’t fit.
