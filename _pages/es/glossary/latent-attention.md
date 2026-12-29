---
layout: term
permalink: /es/glossary/latent-attention/
term: latent-attention
title: "Atención latente"
aka: "Multi-head latent attention, MLA"
seo_title: "Multi-head latent attention (MLA), la caché de DeepSeek"
seo_description: "Cómo guarda DeepSeek 576 números por token donde la atención común necesitaría 32 768. La atención latente en palabras sencillas, con fórmulas y código."
answer: "La atención latente guarda un solo vector corto por cada token (una palabra o un trozo de palabra) y obtiene de él las claves y los valores de todas las cabezas. Por eso DeepSeek-V3, un modelo enorme de 128 cabezas, necesita más o menos la mitad de memoria por token que el pequeño Llama 3.1 8B."
draw:
  label: "Caché por token. DeepSeek 67B guarda 380 KiB, Llama 3.1 8B 128, DeepSeek-V3 69, MiniCPM3 4B 35."
  rows:
    - { name: "DeepSeek 67B", width: 100, text: "380 KiB" }
    - { name: "Llama 3.1 8B", width: 33.7, text: "128 KiB" }
    - { name: "DeepSeek-V3", width: 18, text: "69 KiB" }
    - { name: "MiniCPM3 4B", width: 9.2, text: "35 KiB" }
  note: "Cuánta memoria añade el modelo por cada token que lee, según los archivos de configuración. DeepSeek-V3 y MiniCPM3 usan atención latente. En los otros dos, cada grupo de cabezas comparte claves y valores. Un KiB son 1024 bytes."
lessons:
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "La atención latente en código, con el modelo MiniCPM3"
  - url: /blog/2026/hybrid-attention/
    why: "Modelos que usan la atención latente junto con la lineal"
sources:
  - "DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
  - "Meng, F., Tang, P., Tang, X., Yao, Z., Sun, X., & Zhang, M. (2025). [TransMLA: multi-head latent attention is all you need](https://arxiv.org/abs/2502.07864). arXiv."
near: [grouped-query-attention, kv-cache, rope, lora]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-latent-attention.png
og_image_alt: "Multi-head latent attention (MLA), la caché de DeepSeek"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un resumen para 128 lectores

Cuando un modelo escribe, necesita en cada paso las claves y los valores de todas las palabras anteriores. Por eso los guarda en una memoria llamada [caché KV](/glossary/kv-cache/). Cada cabeza de atención tiene los suyos, y cuantas más cabezas hay, más hay que guardar.

Imagine una clase cuyo contenido necesitan 128 personas, y a cada una le interesa algo distinto. Se puede imprimir un texto para cada una. Se puede imprimir un texto para cada ocho, y así funciona [la atención de consultas agrupadas](/glossary/grouped-query-attention/). O se puede escribir un solo resumen corto, del que cada persona obtenga lo que necesita.

La atención latente hace esto último. Las personas son las [cabezas](/glossary/multi-head-attention/) del modelo. El resumen es un vector $$c$$ de 512 números, que la capa guarda para cada token. Cuando una cabeza necesita [la clave o el valor](/glossary/query-key-value/) de ese token, multiplica $$c$$ por su propia matriz, $$W^{UK}$$ para la clave y $$W^{UV}$$ para el valor. Las matrices se aprenden durante el entrenamiento.

$$k = c\,W^{UK} \qquad v = c\,W^{UV}$$

Una capa de DeepSeek-V3 tiene 128 cabezas, y cada una tiene una clave y un valor de 128 números. Para guardarlos todos harían falta 128 × 128 × 2, es decir, 32 768 números por token. Con la atención latente, la capa guarda 576, los 512 números del vector $$c$$ y otros 64 de los que se habla más abajo.

## Cómo evitar trabajo extra

Parece que el ahorro de memoria habría que pagarlo con tiempo, porque para cada palabra nueva habría que calcular otra vez las claves de todas las anteriores. Eso se puede evitar. Para comparar una consulta $$q$$ con una clave, la atención las multiplica, y los paréntesis de un producto se pueden mover.

$$q\,(c\,W^{UK})^\top = (q\,W^{UK\top})\,c^\top$$

A la izquierda se calcula primero la clave de cada palabra anterior y después se compara con la consulta. A la derecha se aplica la matriz a la consulta, una sola vez, y el resultado se compara directamente con los vectores cortos. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas.

```python
import torch

torch.manual_seed(0)
heads, size, small = 128, 128, 512              # the numbers of DeepSeek-V3
latent = torch.randn(10, small)                 # what the cache keeps for ten tokens
W_uk = torch.randn(small, size) / size          # unpacks the keys of one head
query = torch.randn(size)

unpacked = (latent @ W_uk) @ query              # rebuild every key, then compare
direct = latent @ (W_uk @ query)                # turn the query round, then compare
print(torch.allclose(unpacked, direct, atol=1e-4))
print("numbers per token and layer:", 2 * heads * size, "or", small + 64)
```

<pre class="gl-out" markdown="0"><code>True
numbers per token and layer: 32768 or 576</code></pre>

`True` significa que las dos formas dan el mismo resultado. La segunda línea indica cuántos números por token tendría que guardar una capa con la atención común y cuántos guarda con la latente.

Con los valores se hace algo parecido. Primero se suman los vectores cortos en las proporciones necesarias, y después la suma se multiplica una sola vez por $$W^{UV}$$.

## Por qué 576 y para qué sirven los otros 64

El vector corto tiene 512 números, y la capa guarda 576. Los otros 64 conservan el orden de las palabras.

Normalmente la posición de una palabra se escribe en su clave con [RoPE](/blog/2026/transformers-from-scratch-05-llama/#8-rotary-position-embeddings), que gira la clave un ángulo que depende de la posición. En la atención latente ese giro quedaría entre la consulta y el vector corto, distinto para cada posición, y los paréntesis ya no se podrían mover. Por eso DeepSeek guarda la posición aparte, en una clave pequeña de 64 números, común a todas las cabezas.

## Cuánta memoria ahorra

| Modelo | Cabezas | Números por token en una capa | Capas |
|---|---|---|---|
| DeepSeek 67B | 64 en ocho grupos | 2048 | 95 |
| Llama 3.1 8B | 32 en ocho grupos | 2048 | 32 |
| DeepSeek-V3 | 128 | 576 | 61 |
| MiniCPM3 4B | 40 | 288 | 62 |

Para obtener la memoria de un token, la cantidad de números se multiplica por la cantidad de capas y por los dos bytes que ocupa cada número. Para DeepSeek-V3 son 576 × 61 × 2, unos 69 KiB. La imagen del comienzo de la página muestra esos mismos valores.

Para arreglarse con tan poca memoria usando grupos, DeepSeek-V3 tendría que dividir sus 128 cabezas en solo dos grupos. Y en los experimentos de sus autores, la calidad con la atención latente fue incluso mejor que con la común, donde cada cabeza tiene sus propias claves y valores.

## Qué modelos la usan

Tienen atención latente DeepSeek-V2, V3 y R1, Kimi K2 y MiniCPM3. En la mayoría de los demás modelos, las claves y los valores se comparten dentro de grupos de cabezas, porque es más simple y casi todos los programas para ejecutar modelos lo admiten. En 2025 Fanxu Meng y sus colegas mostraron cómo convertir un modelo ya entrenado con grupos en uno con atención latente.
