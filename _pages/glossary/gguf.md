---
layout: term
permalink: /glossary/gguf/
term: gguf
title: GGUF
aka: Q4_K_M, Q8_0, llama.cpp, model files
seo_title: GGUF and Q4_K_M, which model file to download
seo_description: "What GGUF is, what Q4_K_M and Q8_0 mean and whether a model fits into your memory. A size calculator for Llama 3.1, and GGUF next to GPTQ and AWQ."
answer: GGUF is a file that holds a whole model at once, with its weights, vocabulary and settings. The letters and digits in its name say how hard it was squeezed.
play:
  level: Compression
  file: Size of the file
  bits: Bits per weight
  less: Smaller than the original
  size: "{size} GB"
  times: "{times} times"
  over: doesn’t fit
  machines:
    - { name: "Laptop, 16 GB", memory: 16 }
    - { name: "RTX 4090, 24 GB", memory: 24 }
    - { name: "Mac, 64 GB", memory: 64 }
    - { name: "H100, 80 GB", memory: 80 }
    - { name: "Eight H100s, 640 GB", memory: 640 }
  note: The bits per weight were measured on Llama 3.1 8B by the authors of llama.cpp, the program that runs such files. Besides the file, the operating system and the KV cache, where the model keeps the text it has read, have to fit into memory, so leave some room.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Why fewer bytes per weight mean more tokens per second"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "What lies in the files of a language model"
sources:
  - "ggml-org. [llama.cpp, quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)."
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [quantization, number-formats, vllm, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-gguf.png
og_image_alt: GGUF and Q4_K_M, which model file to download
last_modified_at: 2026-12-29
---

{% include glossary/gguf.liquid %}

## How to read the name

Q4 means about four bits per weight. K marks the method by which the weights are compressed. Weights are cut into blocks, and each block holds small whole numbers and one common factor, the scale, by which they are multiplied to get the weights back. In formats with a K the scales are compressed too. The last letter gives the size, S small, M medium, L large. In the M version the most sensitive layers keep more bits, and so Q4_K_M comes to 4.9 bits per weight on average.

The size of the file comes out in bytes. There are eight bits in a byte, hence the division by 8.

$$\text{size} = \frac{\text{parameters} \times \text{bits per weight}}{8}$$

## What is lost

```python
import numpy as np
from gguf import GGMLQuantizationType as Q, quants
from transformers import AutoModelForCausalLM

W = AutoModelForCausalLM.from_pretrained("gpt2").transformer.h[5].mlp.c_fc.weight.detach().numpy()
for q in (Q.F16, Q.Q8_0, Q.Q5_0, Q.Q4_0):
    packed = quants.quantize(W, q)
    back = quants.dequantize(packed, q)
    print(f"{q.name:5} {8 * packed.nbytes / W.size:4.1f} bits per weight, error {np.linalg.norm(back - W) / np.linalg.norm(W):.2%}")
```

<pre class="gl-out" markdown="0"><code>F16 16.0 bits per weight, error 0.02%
Q8_0 8.5 bits per weight, error 0.56%
Q5_0 5.5 bits per weight, error 4.46%
Q4_0 4.5 bits per weight, error 8.96%</code></pre>

This is a layer of GPT-2 in the simple formats. They have a zero where the K would be, as in Q8_0, and their scales aren’t compressed. F16 is the usual record with 16 bits per weight. The error shows how far the compressed weights are from the original ones. Every bit taken away roughly doubles it. In practice quality usually holds well down to four bits and falls apart fast below three. That is why Q4_K_M is usually the first to try.

## GPTQ and AWQ {#gptq-and-awq}

These are other ways to squeeze weights, and they live mostly on GPUs. GPTQ rounds the weights in turn and after each one corrects those that are left, to make up for the error. AWQ first finds the weights that affect the answer most and compresses them more carefully than the rest. These influential weights make up about one percent.

| | Where it runs | With what |
|---|---|---|
| GGUF | laptop, Mac, processor, GPU | llama.cpp, Ollama, LM Studio |
| GPTQ and AWQ | GPU | vLLM, Transformers |
| MLX, a format for Apple computers | Mac with Apple silicon | mlx-lm |
