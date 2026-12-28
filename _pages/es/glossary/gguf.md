---
layout: term
permalink: /es/glossary/gguf/
term: gguf
title: GGUF
aka: Q4_K_M, Q8_0, llama.cpp, archivos de modelos
seo_title: GGUF y Q4_K_M, qué archivo de modelo descargar
seo_description: "Qué es GGUF, qué significan Q4_K_M y Q8_0 y si un modelo cabe en su memoria. Calculadora de tamaño para Llama 3.1 y comparación con GPTQ y AWQ."
answer: GGUF es un archivo que guarda el modelo entero, con sus pesos, su vocabulario y sus ajustes. Las letras y cifras de su nombre dicen cuánto lo comprimieron.
play:
  level: Compresión
  file: Tamaño del archivo
  bits: Bits por peso
  less: Menor que el original
  size: "{size} GB"
  times: "{times} veces"
  over: no cabe
  machines:
    - { name: "Portátil, 16 GB", memory: 16 }
    - { name: "RTX 4090, 24 GB", memory: 24 }
    - { name: "Mac, 64 GB", memory: 64 }
    - { name: "H100, 80 GB", memory: 80 }
    - { name: "Ocho H100, 640 GB", memory: 640 }
  note: Los bits por peso los midieron los autores de llama.cpp en Llama 3.1 8B. Además del archivo, en la memoria tienen que caber la caché KV y el propio sistema, así que deje margen.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Por qué menos bytes por peso son más tokens por segundo"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Qué hay en los archivos de un modelo de lenguaje"
sources:
  - "ggml-org. [llama.cpp, quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)."
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [quantization, number-formats, vllm, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gguf.png
og_image_alt: GGUF y Q4_K_M, qué archivo de modelo descargar
last_modified_at: 2026-12-28
---

{% include glossary/gguf.liquid %}

## Cómo leer el nombre

Q4 significa unos cuatro bits por peso. K es el método. Los pesos se cortan en bloques, cada bloque tiene su escala, y las escalas también se comprimen. La última letra da el tamaño, S pequeño, M mediano, L grande. En la versión M las capas más sensibles conservan más bits, y por eso Q4_K_M llega a 4,9.

$$\text{tamaño} = \frac{\text{parámetros} \times \text{bits por peso}}{8}$$

## Qué se pierde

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

Es una capa de GPT-2 comprimida con los formatos sencillos. Cada bit que se quita más o menos duplica el error. En la práctica la calidad suele aguantar bien hasta los cuatro bits y se desmorona rápido por debajo de tres. Por eso Q4_K_M suele ser lo primero que se prueba.

## GPTQ y AWQ {#gptq-and-awq}

Son otras maneras de comprimir los pesos, y viven sobre todo en las GPU. GPTQ redondea los pesos por turno y corrige los que quedan. AWQ mira primero qué pesos influyen más en la respuesta y los cuida. Son cerca del uno por ciento.

| | Dónde se ejecuta | Con qué |
|---|---|---|
| GGUF | portátil, Mac, procesador, GPU | llama.cpp, Ollama, LM Studio |
| GPTQ y AWQ | GPU | vLLM, Transformers |
| MLX | Mac con chip de Apple | mlx-lm |
