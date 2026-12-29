---
layout: term
permalink: /es/glossary/kv-cache/
term: kv-cache
title: Caché KV
aka: KV cache, caché de claves y valores
seo_title: Caché KV, cómo funciona y cuánta memoria ocupa
seo_description: "Qué es la caché KV y por qué sin ella un modelo escribe cuatro veces más lento. La fórmula de la memoria, una medición en GPT-2 y un dibujo paso a paso."
answer: La caché KV guarda las claves y los valores de los tokens ya leídos, es decir, de las palabras y los trozos de palabras. La clave y el valor son dos vectores que la atención calcula para cada token, para que los siguientes puedan tomar de él lo que necesitan. Por eso en cada paso el modelo calcula un solo token nuevo y saca todo lo demás de la memoria. A cambio, paga con la memoria de la tarjeta gráfica.
play:
  words: [Había, una, vez, un, modelo, que, escribía, "…"]
  without: Sin caché
  with: Con caché
  step: Paso
  counted: Tokens calculados
  kept: Guardados en memoria
  long: Para una respuesta de 1000 tokens
  note: Cada fila es un paso de la escritura. El modelo calcula las celdas violetas y saca las grises de la memoria.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Memoria, velocidad y todo lo que se inventó alrededor de la caché"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "Cómo se achica la caché cuatro veces, y más todavía"
sources:
  - "Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Levskaya, A., Heek, J., Xiao, K., Agrawal, S., & Dean, J. (2022). [Efficiently scaling transformer inference](https://arxiv.org/abs/2211.05102). MLSys 2023."
  - "Shazeer, N. (2019). [Fast transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv."
  - "Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). EMNLP."
  - "DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv."
near: [causal-mask, grouped-query-attention, latent-attention, prefill]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-kv-cache.png
og_image_alt: Caché KV, cómo funciona y cuánta memoria ocupa
last_modified_at: 2026-12-29
---

{% include glossary/kv-cache.liquid %}

## Cuánto tiempo ahorra

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Once upon a time", return_tensors="pt")

answers = []
for cache in (True, False):
    start = time.time()
    answers.append(model.generate(**prompt, max_new_tokens=400, min_new_tokens=400,
                                  do_sample=False, use_cache=cache, pad_token_id=50256))
    print(f"use_cache={cache}: {time.time() - start:.1f} s")
print("same text:", torch.equal(*answers))
```

<pre class="gl-out" markdown="0"><code>use_cache=True: 9.4 s
use_cache=False: 39.7 s
same text: True</code></pre>

La respuesta es la misma hasta el último token, y llegó cuatro veces antes. En una tarjeta T4, el modelo Qwen2.5 de mil quinientos millones de parámetros escribe 1024 tokens en 38 segundos con la caché y en 160 sin ella. Cuanto más larga la respuesta, mayor la diferencia.

## Cuánto pesa

$$\text{bytes por token} = 2 \cdot L \cdot H_{kv} \cdot d_{\text{head}} \cdot b$$

El 2 es por las claves y los valores, $$L$$ es el número de capas, $$H_{kv}$$ el número de [cabezas de atención](/glossary/multi-head-attention/) con [claves y valores](/glossary/query-key-value/) propios, $$d_{\text{head}}$$ cuántos números tiene cada una de esas claves o valores y $$b$$ los bytes por número. En Llama 3.1 70B son $$2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327\,680$$ bytes, o sea, 320 KiB por cada token. Una conversación de 128 mil tokens ocupa 40 GiB, la mitad de la memoria de una tarjeta gráfica H100. Para otros modelos está la [calculadora de caché KV](/tools/kv-cache-calculator/).

## Cómo se achica

| Método | En qué consiste |
|---|---|
| [Consultas agrupadas](/glossary/grouped-query-attention/), GQA | varias cabezas comparten las mismas claves y valores |
| [Atención latente](/glossary/latent-attention/), MLA | por cada token se guarda un vector comprimido, y de él salen las claves y los valores |
| [Ventana deslizante](/glossary/sliding-window-attention/) | los tokens lejanos se olvidan |
| Cuantización | cada número ocupa menos bytes |

## Por qué no hace falta recalcular el pasado

Todo se apoya en la [máscara causal](/glossary/causal-mask/). Un token temprano no ve los que vienen después, así que su clave y su valor no dependen de lo que se escriba luego. En BERT, un modelo que lee el texto en las dos direcciones a la vez, cada token mira a todos los demás, y allí el truco no serviría. Una palabra nueva cambiaría todo lo anterior.
