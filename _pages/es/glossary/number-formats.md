---
layout: term
permalink: /es/glossary/number-formats/
term: number-formats
title: Formatos numéricos
aka: FP32, BF16, FP16, FP8, NVFP4
seo_title: BF16, FP16 y FP8, formatos numéricos en redes neuronales
seo_description: "De qué está hecho un número en la memoria de una GPU y qué pierden BF16, FP16, FP8 y NVFP4. Bits que se pueden cambiar, una tabla y código en PyTorch."
answer: Un número se guarda en la memoria en tres partes, un signo, un exponente y una mantisa. La mantisa contiene las cifras del número y le da precisión. El exponente es una potencia de dos, y de él depende lo grande o lo pequeño que puede ser el número. Hay pocos bits, y los formatos se distinguen por cómo los reparten entre las partes.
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
  note: Presione un bit para cambiarlo. FP8 aparece aquí en la versión E4M3, con cuatro bits de exponente y tres de mantisa. FP4 es el número de cuatro bits con el que se construye el formato NVFP4. Sin contar el signo tiene solo ocho valores, de cero a seis, y por eso un grupo de esos números se multiplica por un número común, la escala.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Entrenamiento con números de 16 bits, y por qué los gradientes pequeños serían cero en FP16"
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
last_modified_at: 2026-12-29
---

{% include glossary/number-formats.liquid %}

## Qué pierde cada formato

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

Entre corchetes está lo que quedó de los números π, 0,00001, 70 000 y 0,1. La palabra max va delante del número más grande del formato, y smallest normal, delante del más pequeño que todavía guarda con toda la precisión. La indicación inf significa que el número no cupo. En la versión e4m3 no hay infinito, y en lugar de 70 000 quedó su número más grande, 448.

| Formato | Exponente, bits | Mantisa, bits | Para qué |
|---|---|---|---|
| FP32 | 8 | 23 | resultados exactos con los que se comparan los demás, y sumas largas, donde los errores pequeños se acumulan |
| BF16 | 8 | 7 | entrenar y ejecutar |
| FP16 | 5 | 10 | ejecutar modelos, también los que generan imágenes |
| FP8 | 4 | 3 | entrenar y ejecutar modelos grandes |
| FP4 | 2 | 1 | ejecutar, dentro de NVFP4 |

## BF16 {#bf16}

BF16 es FP32 con dos tercios de la mantisa recortados. El exponente quedó igual, así que los números grandes siguen cabiendo en BF16. La precisión bajó, y π se convirtió en 3,140625. FP16 es más preciso, pero 70 000 ya no cabe en él y se convierte en infinito, y los [gradientes](/glossary/gradient-descent/) pequeños se vuelven cero. BF16 nació en Google Brain, y de ahí viene la letra B.

## FP8 {#fp8}

FP8 tiene dos versiones. E4M3 tiene cuatro bits de exponente y tres de mantisa. Es más precisa y guarda los pesos y las activaciones, los números que unas capas pasan a otras. E5M2 tiene cinco bits de exponente y dos de mantisa. En ella caben números mayores, y se deja para los gradientes.

Las dos tienen un rango estrecho, así que los números se multiplican antes por una escala para que quepan. DeepSeek-V3 se entrenó en FP8.

## NVFP4 {#nvfp4}

Cuatro bits por sí solos casi no recuerdan nada. Por eso cada dieciséis números reciben un factor común, una escala escrita en FP8. La matriz entera tiene otra escala más. Los ocho bits de la escala se reparten entre dieciséis números, y salen 4,5 bits por número. Las GPU de NVIDIA calculan en NVFP4 desde la generación Blackwell, y en 2025 NVIDIA entrenó en NVFP4 un modelo de 12 mil millones de parámetros.
