---
layout: term
permalink: /es/glossary/padding-mask/
term: padding-mask
title: "Máscara de relleno"
aka: "Padding mask, attention_mask, key_padding_mask"
seo_title: "Padding mask y attention_mask, qué ocultan"
seo_description: "Qué oculta la máscara de relleno, de qué lado van los tokens vacíos y cómo cambia la respuesta de GPT-2 sin la máscara. Código para transformers y PyTorch."
answer: "La tarjeta gráfica procesa las frases por lotes. Un lote es una tabla con una frase en cada fila, y todas las filas de una tabla deben tener la misma longitud. Por eso las frases cortas se completan con tokens vacíos. La máscara de relleno indica cuáles están vacíos, y la atención les asigna exactamente cero."
draw:
  label: "Tres frases de un lote. La primera tiene dos tokens y cinco vacíos, la segunda cuatro y tres, y la tercera ocupa los siete lugares."
  cells:
    - { cells: ["+Sí", "+!", "-", "-", "-", "-", "-"] }
    - { cells: ["+Te", "+veo", "+a", "+las 6", "-", "-", "-"] }
    - { cells: ["+El", "+gato", "+está", "+en", "+mi", "+silla", "+."] }
  note: "Tres frases en un mismo lote. Las celdas vacías son tokens vacíos, añadidos para que todas las filas tengan la misma longitud. La máscara le indica al modelo que no los tenga en cuenta."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La máscara de relleno y la causal, en código y con pruebas"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo se agrupan las frases en lotes al entrenar un traductor"
sources:
  - "Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021). [Efficient sequence packing without cross-contamination: accelerating large language models without impacting performance](https://arxiv.org/abs/2107.02027). arXiv."
  - "Hugging Face. [Padding and truncation](https://huggingface.co/docs/transformers/pad_truncation). Transformers documentation."
  - "PyTorch. [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html). Documentation."
near: [causal-mask, token, special-tokens, continuous-batching]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-padding-mask.png
og_image_alt: "Padding mask y attention_mask, qué ocultan"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué responde GPT-2 sin la máscara

Enviamos a GPT-2 dos frases juntas. La primera tiene cinco tokens y la segunda diecisiete, así que delante de la primera se ponen doce tokens vacíos.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

prompts = ["The capital of France is",
           "My grandmother kept her recipes in a tin box, and the first card in it said"]
batch = tokenizer(prompts, return_tensors="pt", padding=True)
print(batch.attention_mask[0].tolist())

def write(**inputs):
    ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:]))

print("alone        ", write(**tokenizer(prompts[0], return_tensors="pt")))
print("with the mask", write(**batch))
print("without it   ", write(input_ids=batch.input_ids, attention_mask=torch.ones_like(batch.input_ids)))
```

<pre class="gl-out" markdown="0"><code>[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
alone         ' the capital of the French Republic, and'
with the mask ' the capital of the French Republic, and'
without it    " now home to the world's largest concentration"</code></pre>

La primera línea es la máscara de la primera frase. Los ceros corresponden a los tokens vacíos y los unos a los reales. Debajo hay tres continuaciones de “The capital of France is” (“La capital de Francia es”). La primera se obtuvo enviando la frase sola (alone); la segunda, en un lote con la máscara (with the mask); la tercera, en un lote sin ella (without it).

Con la máscara, la continuación es la misma que la de la frase sola. Sin la máscara, GPT-2 toma los doce tokens vacíos por parte del texto y escribe otra cosa. El programa no avisa de ningún error, y la respuesta equivocada parece un texto normal, así que es fácil no darse cuenta.

## Cómo funciona

La [atención](/glossary/self-attention/) es la parte del modelo con la que cada palabra reúne información sobre las demás. Primero da una puntuación a cada token, y después [softmax](/glossary/softmax/) convierte las puntuaciones en proporciones de atención. Entre esos dos pasos, las puntuaciones de los tokens vacíos se reemplazan por menos infinito. Softmax eleva el número *e* a la puntuación, y con menos infinito el resultado es cero.

```python
import torch

scores = torch.tensor([2.0, 0.5, 1.0, 1.0])              # the last two are blanks
hide = torch.tensor([False, False, True, True])
print(scores.softmax(0))
print(scores.masked_fill(hide, float("-inf")).softmax(0))
```

<pre class="gl-out" markdown="0"><code>tensor([0.5105, 0.1139, 0.1878, 0.1878])
tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

Aquí hay cuatro tokens, y los dos últimos están vacíos. La primera línea muestra las proporciones sin la máscara y la segunda con ella. Los tokens vacíos reciben cero, y su parte pasa a los reales.

## A la izquierda o a la derecha

Cuando el modelo escribe, continúa el texto desde la última posición. Si allí hay un token vacío, tiene que continuar un token vacío. Por eso, para generar texto, los tokens vacíos se ponen delante. En `transformers` se hace con `padding_side="left"`.

En el entrenamiento suelen ponerse al final. Allí el modelo aprende a predecir la palabra siguiente en cada posición, y las posiciones vacías simplemente no se cuentan al calcular el error. En PyTorch se pone allí el número −100 en lugar de la respuesta correcta, y la función que calcula el error las omite.

GPT-2 y Llama no tienen un token vacío propio. En su lugar se usa el token que marca el final de un texto. En el código se escribe `tokenizer.pad_token = tokenizer.eos_token`. Desde ese momento, el mismo token significa tanto el final del texto como un lugar vacío, y solo la máscara permite distinguirlos. Por eso hay que pasarla siempre al modelo.

## Cada función marca los tokens a su manera

| Función | Argumento | Cómo se marca un token real |
|---|---|---|
| los modelos de `transformers` | `attention_mask` | 1 |
| `nn.MultiheadAttention` | `key_padding_mask` | False |
| `nn.Transformer` | `src_key_padding_mask`, `tgt_key_padding_mask` | False |
| `F.scaled_dot_product_attention` | `attn_mask` | True |

Las dos últimas filas son de la misma biblioteca, PyTorch, y aun así significan lo contrario. Es fácil pasar la máscara al revés y ocultar las palabras reales. En la página sobre [la máscara causal](/glossary/causal-mask/) se explica con más detalle.

## Los tokens vacíos cuestan tiempo

Gracias a la máscara, los tokens vacíos no influyen en la respuesta, pero la tarjeta gráfica sigue gastando tiempo en ellos. Mario Krell y sus colegas lo midieron con los textos de Wikipedia que se usaron para entrenar el modelo de lenguaje BERT. Los textos se dispusieron en filas de 512 tokens, y la mitad de todos los tokens resultó estar vacía. Cuando se pusieron varios textos cortos en cada fila, el entrenamiento fue el doble de rápido.

También hay un modo más simple. Si se ordenan las frases por longitud, cada lote reúne frases casi igual de largas y hacen falta pocos tokens vacíos.
