---
layout: term
permalink: /glossary/awq/
term: awq
title: "AWQ"
aka: "Activation-aware weight quantization"
seo_title: "AWQ, compressing a model by sparing its key weights"
seo_description: "AWQ compresses a language model to 4 bits, treating with care the few weights that affect the answer most. How they are found, with a check on GPT-2 in Python."
answer: "AWQ is a method of compressing a finished language model to about four bits per weight. The weights are the numbers the model learned. AWQ rests on the observation that a small part of them, about one percent, affects the answers far more than the rest. These weights can be recognised by their inputs, the numbers they are multiplied by. The inputs of important weights are much larger than those of the rest. AWQ protects them from rough rounding, so the quality hardly falls."
draw:
  label: "Perplexity of GPT-2 with weights rounded to 3 bits. Nothing kept 127, 1% kept at random 124, 1% with the largest weights 114, 1% with the largest inputs 82.5."
  rows:
    - { name: "nothing kept", width: 100, text: "127", rest: true }
    - { name: "1% at random", width: 98, text: "124", rest: true }
    - { name: "1% by weights", width: 89, text: "114", rest: true }
    - { name: "1% by inputs", width: 65, text: "82.5" }
  note: "Perplexity of the language model GPT-2 after its weights were rounded to three bits. The smaller, the better. One percent of the inputs of each layer kept its exact weights, and what matters is how this percent was chosen."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "What four bits per weight give when a model is running"
sources:
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [gptq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-awq.png
og_image_alt: "AWQ, compressing a model by sparing its key weights"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Which weights matter

A network multiplies its inputs by the weights and adds up the products. If a weight is off by 0.1 and its input is 0.2, the sum is off by 0.02. If the input is 50, the sum is off by 5. So the harm depends on the size of the input as well as on the error of the weight.

In language models a few inputs are regularly many times larger than the others, whatever the text. The weights that belong to them are the ones to be protected. The inputs are also called activations, hence the full name of the method, activation-aware weight quantization.

## A check on GPT-2

Let us test this on GPT-2, a small language model from 2019. AWQ usually leaves four bits, but we round all the weights more roughly, to three, so that the harm is easy to see, and measure the quality by [perplexity](/glossary/perplexity/). It shows between how many equally likely words the model hesitates, and the smaller it is, the better.

Then we let one percent of the inputs in each layer keep their exact weights. This percent is chosen in three ways, at random, by the size of the weights and by the size of the inputs.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def rounded(w, bits=3, group=128):      # every 128 weights share one scale
    parts = w.reshape(-1, group)
    scale = parts.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return ((parts / scale).round() * scale).reshape(w.shape)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("\n".join(topics.values())[:24000], return_tensors="pt").input_ids[0, :5000].view(10, 500)
look, check = ids[:4], ids[4:]

layers = [m for name, m in gpt2.named_modules() if name.endswith(("c_attn", "c_proj", "c_fc"))]
size = {}                               # the average size of each input of a layer
hooks = [m.register_forward_hook(lambda m, i, o: size.__setitem__(m, i[0].abs().mean((0, 1)))) for m in layers]
with torch.no_grad():
    gpt2(look)
for hook in hooks:
    hook.remove()
first = {m: m.weight.detach().clone() for m in layers}    # inputs in rows, outputs in columns

def perplexity(choose):
    with torch.no_grad():
        for m in layers:
            w = first[m]
            packed = rounded(w.T).T.contiguous()
            keep = choose(m, w)         # these inputs keep their exact weights
            packed[keep] = w[keep]
            m.weight.copy_(packed)
        return gpt2(check, labels=check).loss.exp().item()

torch.manual_seed(0)
one = lambda w: max(1, len(w) // 100)   # one percent of the inputs
print("nothing kept          ", round(perplexity(lambda m, w: []), 1))
print("1% kept at random     ", round(perplexity(lambda m, w: torch.randperm(len(w))[:one(w)]), 1))
print("1% with largest weight", round(perplexity(lambda m, w: w.abs().mean(1).topk(one(w)).indices), 1))
print("1% with largest input ", round(perplexity(lambda m, w: size[m].topk(one(w)).indices), 1))
with torch.no_grad():
    for m in layers:
        m.weight.copy_(first[m])
    print("no rounding at all    ", round(gpt2(check, labels=check).loss.exp().item(), 1))
```

<pre class="gl-out" markdown="0"><code>nothing kept           127.3
1% kept at random      124.1
1% with largest weight 113.7
1% with largest input  82.5
no rounding at all     30.9</code></pre>

Without rounding perplexity is 30.9, and after it 127.3. One percent of exact weights chosen at random changes almost nothing. If the inputs with the largest weights are chosen, it helps a little, 113.7. And if the largest inputs are chosen, it comes to 82.5. Nearly half of the damage is gone, though 99% of the weights are as rough as before.

## How AWQ does it

To store one percent of the weights in a different format is inconvenient, because a graphics card works fast only with uniform tables. So AWQ uses a trick.

A weight can be made twice as large and its input twice as small, and the product won’t change, $$w \cdot x = (2w) \cdot (x/2)$$. Weights are rounded in groups. The step, the distance between neighbouring allowed values, depends on the largest weight of the group, so it usually stays almost the same. But next to the enlarged weight it is now half as large, and this weight is rounded twice as precisely.

AWQ enlarges the weights of important inputs, picks a suitable factor for each and then rounds everything in the ordinary way. To find out which inputs are large, it is enough to pass about a hundred ordinary texts through the model.

## AWQ and GPTQ

Both compress a finished model, need no training and give similar quality at four bits.

| | [GPTQ](/glossary/gptq/) | AWQ |
|---|---|---|
| Idea | the remaining weights make up for the error | important weights are rounded more precisely |
| What it needs to know | how all the inputs are connected with each other | how large each input is |
| Depends on the texts it was tuned on | more | less |

Ji Lin and colleagues from Song Han’s laboratory at MIT published AWQ in 2023. Ready models with AWQ in the name can be found on Hugging Face, a site where models are shared, and they are started on a graphics card with [vLLM](/glossary/vllm/), a program for servers, or the library Transformers. For a laptop the [GGUF](/glossary/gguf/) format suits better. How rounding itself works is described on the page about [quantization](/glossary/quantization/).
