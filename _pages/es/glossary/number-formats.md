---
layout: term
permalink: /es/glossary/number-formats/
term: number-formats
title: Formatos numéricos
aka: FP32, BF16, FP16, FP8, NVFP4
seo_title: BF16, FP16 y FP8, formatos numéricos en redes neuronales
seo_description: "De qué está hecho un número en la memoria de una GPU y qué pierden BF16, FP16, FP8 y NVFP4. Bits que se pueden cambiar, una tabla y código en PyTorch."
answer: Un número en memoria es un signo, un exponente y una mantisa. El exponente le da alcance, la mantisa precisión, y los bits son pocos para los dos. Los formatos se distinguen por cómo los reparten.
play:
  values:
    - { name: π, value: "3.14159265" }
    - { name: "0,1", value: "0.1" }
    - { name: "0,00001", value: "0.00001" }
    - { name: 70 000, value: "70000" }
  sign: signo
  exponent: exponente
  mantissa: mantisa
  kept: Lo que quedó
  error: Error
  most: El número más grande
  none: casi ninguno
  much: no cupo
  note: Presione un bit para cambiarlo. FP8 aparece aquí como E4M3, y FP4 es el ladrillo de NVFP4. Por sí solo conoce ocho magnitudes, de cero a seis, y sin una escala común no sirve.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Entrenamiento en media precisión, donde FP16 tropezaría con los gradientes pequeños"
  - url: /blog/2025/inference-optimization/
    why: "Por qué la velocidad de generación depende de los bytes por peso"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "NVIDIA (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
  - "NVIDIA (2025). [Introducing NVFP4 for efficient and accurate low-precision inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [quantization, mixed-precision, gguf, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-number-formats.png
og_image_alt: BF16, FP16 y FP8, formatos numéricos en redes neuronales
last_modified_at: 2026-12-28
---

{% include glossary/number-formats.liquid %}

## Cuánto vale un bit

```python
import torch

x = torch.tensor([3.14159265, 1e-5, 70_000.0, 0.1])
for name in ("float32", "bfloat16", "float16"):
    t = getattr(torch, name)
    i = torch.finfo(t)
    print(f"{name:9} max {i.max:<9.4g} smallest normal {i.smallest_normal:<9.3g}", x.to(t).float().tolist())
for t in (torch.float8_e4m3fn, torch.float8_e5m2):
    print(t, "max", torch.finfo(t).max, x.to(t).float().tolist())
```

<pre class="gl-out" markdown="0"><code>float32 max 3.403e+38 smallest normal 1.18e-38 [3.1415927410125732, 9.999999747378752e-06, 70000.0, 0.10000000149011612]
bfloat16 max 3.39e+38 smallest normal 1.18e-38 [3.140625, 1.0013580322265625e-05, 70144.0, 0.10009765625]
float16 max 6.55e+04 smallest normal 6.1e-05 [3.140625, 1.0013580322265625e-05, inf, 0.0999755859375]
torch.float8_e4m3fn max 448.0 [3.25, 0.0, 448.0, 0.1015625]
torch.float8_e5m2 max 57344.0 [3.0, 1.52587890625e-05, inf, 0.09375]</code></pre>

| Formato | Exponente | Mantisa | Para qué |
|---|---|---|---|
| FP32 | 8 | 23 | la referencia, las sumas largas |
| BF16 | 8 | 7 | entrenar y ejecutar |
| FP16 | 5 | 10 | ejecutar, imágenes |
| FP8 | 4 | 3 | entrenar y ejecutar modelos grandes |
| FP4 | 2 | 1 | ejecutar, dentro de NVFP4 |

## BF16 {#bf16}

BF16 es FP32 con dos tercios de la mantisa recortados. El alcance quedó igual, así que nada explota, y π se convirtió en 3,140625. FP16 es más preciso, pero en él 70 000 ya es infinito y los gradientes pequeños se vuelven cero. BF16 nació en Google Brain, y de ahí viene la letra B.

## FP8 {#fp8}

El byte tiene dos versiones. E4M3 es más precisa y guarda pesos y activaciones. E5M2 tiene más alcance y se deja para los gradientes. Los números hay que multiplicarlos por una escala para que caigan en esa ventana estrecha. DeepSeek-V3 se entrenó en FP8.

## NVFP4 {#nvfp4}

Cuatro bits por sí solos casi no recuerdan nada. Por eso cada dieciséis números reciben una escala común en FP8, y el tensor entero recibe otra más. Salen 4,5 bits por número. Las GPU de NVIDIA calculan en este formato desde Blackwell, y en 2025 NVIDIA entrenó en NVFP4 un modelo de 12 mil millones de parámetros.
