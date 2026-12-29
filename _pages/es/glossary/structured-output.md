---
layout: term
permalink: /es/glossary/structured-output/
term: structured-output
title: Salida estructurada
aka: Structured output, constrained decoding, JSON schema
seo_title: Salida estructurada, cómo pedir a un modelo JSON válido
seo_description: "Cómo una gramática prohíbe tokens y por qué el JSON siempre sale válido, aunque el contenido no. Probabilidades reales de GPT-2 paso a paso y código."
answer: La salida estructurada obliga al modelo a responder en un formato dado, por ejemplo en JSON. En cada paso se le prohíben todos los tokens (palabras y trozos de palabras) que romperían el formato, y elige entre los que quedan. Por eso el JSON siempre es válido en su forma, pero lo que dice puede ser incorrecto.
play:
  without: Sin ejemplo
  with: Con un ejemplo
  token: Token
  under: menos del 0,01%
  says: "Tokens que permite la gramática: {allowed} de 50 257. El modelo toma {pick}, aunque por su cuenta le daba {chance}."
  note: Los tokens tachados son los que el modelo querría escribir y la gramática no deja pasar. Solo se permiten tres respuestas, positive, negative y neutral. Las probabilidades son reales, de GPT-2 con 124 millones de parámetros.
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Un modelo pequeño aprende a convertir órdenes de voz en JSON"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Cómo escribe un GPT, token tras token"
sources:
  - "Willard, B. T., & Louf, R. (2023). [Efficient guided generation for large language models](https://arxiv.org/abs/2307.09702). arXiv."
  - "Dong, Y., Ruan, C. F., Cai, Y., et al. (2024). [XGrammar: flexible and efficient structured generation engine for large language models](https://arxiv.org/abs/2411.15100). MLSys 2025."
near: [softmax, greedy-decoding, mcp, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-structured-output.png
og_image_alt: Salida estructurada, cómo pedir a un modelo JSON válido
last_modified_at: 2026-12-29
---

{% include glossary/structured-output.liquid %}

## Cómo funciona

Primero se describe cómo debe ser la respuesta, qué campos tiene y qué valores pueden tomar. Esa descripción se llama esquema. Un programa convierte el esquema en un conjunto de reglas estrictas, llamado gramática. En cada paso las reglas indican qué caracteres pueden venir ahora. Los tokens que no cumplen las reglas reciben probabilidad cero.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
vocabulary = [tokenizer.decode([i]) for i in range(50_257)]
valid = [' {"sentiment": "%s"}' % word for word in ("positive", "negative", "neutral")]

def write(prompt):
    text = ""
    while text not in valid:
        rest = [v[len(text):] for v in valid if v.startswith(text)]
        allowed = torch.tensor([t != "" and any(r.startswith(t) for r in rest) for t in vocabulary])
        ids = tokenizer(prompt + text, return_tensors="pt").input_ids
        logits = model(ids).logits[0, -1].masked_fill(~allowed, -torch.inf)
        text += vocabulary[logits.argmax()]
    return text

question = "Review: The soup was cold and the waiter was rude.\nSentiment as JSON:"
example = 'Review: I loved every minute of this film.\nSentiment as JSON: {"sentiment": "positive"}\n'
print("no example: ", write(question))
print("one example:", write(example + question))
```

<pre class="gl-out" markdown="0"><code>no example: {"sentiment": "positive"}
one example: {"sentiment": "negative"}</code></pre>

## Forma y contenido

La reseña se queja de una sopa fría y un mesero grosero, y aun así, sin un ejemplo en el prompt, GPT-2 escribió positive. El JSON es impecable. El modelo ni pensaba escribir JSON, y a la llave de apertura le daba un 0,02%. La gramática le impuso todos los tokens anteriores a la palabra positive, y esa palabra la eligió casi al azar.

Bastó mostrarle una respuesta lista para que la llave recibiera el 94%, y la reseña la entendió bien. Por eso primero se explica el formato en el prompt, y la gramática queda como seguro.

| Manera | JSON roto | Campos que no están en el esquema |
|---|---|---|
| Pedirlo en el prompt | ocurre | ocurren |
| Modo JSON (JSON mode), que solo comprueba la forma | nunca | ocurren |
| Esquema y gramática | nunca | nunca |

Aun con gramática la respuesta puede cortarse a la mitad si llega al límite de longitud, que se fija en tokens. Por eso hay que comprobar aparte si la respuesta está completa.
