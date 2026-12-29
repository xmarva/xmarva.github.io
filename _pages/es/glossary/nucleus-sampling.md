---
layout: term
permalink: /es/glossary/nucleus-sampling/
term: nucleus-sampling
title: Muestreo top-p
aka: Top-p, nucleus sampling, muestreo por núcleo
seo_title: "Top-p, top-k y min-p, en qué se diferencian"
seo_description: "Qué hace el parámetro top_p, por qué el texto sale más vivo y en qué se distingue de top-k y de la temperatura. Probabilidades reales de GPT-2 y algo de código."
answer: Top-p se queda con las palabras más probables hasta que juntas suman p, y descarta las demás. Entre las que quedaron, el modelo sortea. Cuando está seguro, la elección se reduce a una sola palabra, y cuando duda, entran cientos.
play:
  other: todas las demás
  kept: Tokens que quedan
  cut: Tokens descartados
  note: La palabra siguiente según GPT-2, que tiene 50 257 tokens en su vocabulario. Las probabilidades de los que quedan se recalculan para que vuelvan a sumar 100%. Compare el café y Hamlet con el mismo p.
draw:
  label: "Después de To be, or not to top-p deja una palabra y top-k cinco. Después de Every morning I drink a cup of top-k corta en la quinta, y top-p llega hasta la número 149."
  hamlet: "To be, or not to…"
  cup: "…drink a cup of…"
  far: "hasta el n.º 149"
  note: "Los doce tokens más probables de GPT-2 después de dos frases. Top-k cuenta cinco en cualquier lugar. Top-p toma una palabra donde todo está claro, y ciento cuarenta y nueve donde hay de dónde escoger."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Tres maneras de elegir la palabra en el mismo modelo traductor, la más probable, top-k y top-p"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 desde cero, y cómo conversa con distintos ajustes"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
  - "Fan, A., Lewis, M., & Dauphin, Y. (2018). [Hierarchical neural story generation](https://arxiv.org/abs/1805.04833). ACL."
  - "Nguyen, M. N., Baker, A., Neo, C., Roush, A., et al. (2025). [Turning up the heat: min-p sampling for creative and coherent LLM outputs](https://arxiv.org/abs/2407.01082). ICLR."
near: [softmax, greedy-decoding, beam-search, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-nucleus-sampling.png
og_image_alt: "Top-p, top-k y min-p, en qué se diferencian"
last_modified_at: 2026-12-29
---

{% include glossary/nucleus-sampling.liquid %}

## Para qué cortar la cola

Un modelo nunca dice que no. Después de “Every morning I drink a cup of” les da alguna probabilidad a los 50 257 tokens, incluidos un paréntesis, un pedazo de apellido ajeno y el nombre de un político. La larga lista de tokens tan poco probables se llama cola. A cada uno le tocan migajas, pero son decenas de miles.

En GPT-2, con esta frase, el 6,6% de la probabilidad es de tokens que tienen menos de una centésima de punto porcentual cada uno. Una vez cada quince palabras el sorteo sacará algo de ahí. En una página de texto eso pasa unas veinte veces, y el modelo pierde el hilo, porque después continúa fielmente sus propias rarezas.

## Cómo se calcula

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def top_p(probs, p):
    probs, ids = probs.sort(descending=True)
    keep = probs.cumsum(0) - probs < p      # those before the pile reaches p
    return ids[keep], probs[keep] / probs[keep].sum()

for text in ("Every morning I drink a cup of", "To be, or not to"):
    logits = model(**tokenizer(text, return_tensors="pt")).logits[0, -1]
    for p in (0.5, 0.9, 0.95):
        ids, shares = top_p(logits.softmax(-1), p)
        best = tokenizer.decode(ids[0]).strip()
        print(f"{text}… p={p}: keeps {len(ids)}, “{best}” {shares[0]:.0%}")

story = "The old lighthouse keeper opened the door and"
prompt = tokenizer(story, return_tensors="pt")
for p in (1.0, 0.9, 0.5):
    torch.manual_seed(1)
    out = model.generate(**prompt, do_sample=True, top_k=0, top_p=p,
                         max_new_tokens=22, pad_token_id=50256)
    told = tokenizer.decode(out[0, prompt.input_ids.shape[1]:])
    print(f"p={p}", told.replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>Every morning I drink a cup of… p=0.5: keeps 2, “coffee” 71%
Every morning I drink a cup of… p=0.9: keeps 149, “coffee” 52%
Every morning I drink a cup of… p=0.95: keeps 566, “coffee” 49%
To be, or not to… p=0.5: keeps 1, “be” 100%
To be, or not to… p=0.9: keeps 1, “be” 100%
To be, or not to… p=0.95: keeps 1, “be” 100%
p=1.0 up came Sir Ben, principal London burglar. Even though he'd been teased, the young burglar so
p=0.9 up came Sir Ben, and Joseph Renaddal, with trembling fingers, and began to add his credentials to
p=0.5 gave a loud scream. "This is the lighthouse," the man said, as the lighthouse keeper put</code></pre>

Las palabras se ordenan de la más probable a la menos, y sus probabilidades se van sumando hasta llegar a $$p$$. Después de “To be, or not to” basta una palabra, porque *be* tiene una probabilidad del 96%. En la salida aparece con 100%, porque las probabilidades de las palabras que quedan se calculan de nuevo. Después de la frase sobre la taza de la mañana, con $$p = 0{,}9$$ quedan 149.

Abajo hay tres continuaciones de una misma frase, sobre el guardián de un faro que abrió la puerta. Con 1,0 sube Sir Ben, el principal ladrón de Londres. Con 0,9 Sir Ben trae consigo a Joseph Renaddal, de dedos temblorosos. Con 0,5 se calman las pasiones: un grito, y luego alguien explica que esto es un faro. Cuál cuento es mejor, decídalo usted.

## En qué se distingue de sus vecinos

{% include glossary/nucleus-sampling-cut.liquid %}

| Parámetro | Con qué se queda | Cuándo falla |
|---|---|---|
| Temperatura | con todas las palabras, aunque cambia la distancia entre sus probabilidades | cuando es alta, las palabras improbables salen más a menudo |
| Top-k | con las k palabras más probables | con k = 50, después de “To be, or not to” conserva 49 palabras de sobra |
| Top-p | con las que hagan falta para sumar p | deja pasar demasiadas si la temperatura es alta |
| Min-p | con las palabras cuya probabilidad no es mucho menor que la de la más probable | es nuevo y no está en todas partes |

Se suele aconsejar mover una sola perilla, la [temperatura](/glossary/softmax/) o top-p. Si se mueven las dos, cuesta saber cuál echó a perder el texto.

## Qué valores poner

- **Código, extracción de datos, respuestas a partir de documentos.** Temperatura baja, y top-p se puede dejar como está.
- **Conversación común.** De 0,9 a 0,95.
- **Poemas y lluvia de ideas.** Más cerca de uno.

Algunos [modelos de razonamiento](/glossary/test-time-compute/#reasoning-models) ni siquiera aceptan estos parámetros.

## De dónde salió

Ari Holtzman y sus colegas de la Universidad de Washington notaron algo extraño. Si uno toma siempre la palabra más probable, el texto da vueltas y se repite. La gente no escribe así, de vez en cuando elige una palabra que el modelo no esperaba. Pero la libertad total produce delirios. Su artículo de 2019 se llama “El curioso caso de la degeneración del texto neuronal”, y en un par de años su top-p se extendió a casi todos los modelos.
