---
layout: term
permalink: /es/glossary/quantization/
term: quantization
title: "Cuantización"
aka: "Quantization, int8, modelos de 4 bits"
seo_title: "Cuantización, cómo aligerar varias veces un modelo de IA"
seo_description: "La cuantización guarda los pesos de un modelo en 8 o 4 bits en lugar de 16 o 32. Cómo se redondean y cuánta calidad se pierde, medido en GPT-2 con código."
answer: "La cuantización es una forma de aligerar una red neuronal guardando sus pesos con menos precisión. Los pesos son los números que la red ha aprendido, y hay miles de millones. Normalmente cada uno ocupa 16 o 32 bits. Si se dejan 8 o 4, el modelo ocupa varias veces menos memoria, arranca en una computadora normal y a menudo contesta más rápido. Los números se vuelven más toscos, pero hasta unos cuatro bits las respuestas casi no empeoran."
draw:
  label: "Tamaño de GPT-2 con distinta precisión. 32 bits 494 MB, 8 bits 131, 4 bits 89, 3 bits 78 MB."
  rows:
    - { name: "32 bits", width: 100, text: "494 MB", rest: true }
    - { name: "8 bits", width: 27, text: "131 MB" }
    - { name: "4 bits", width: 18, text: "89 MB" }
    - { name: "3 bits", width: 16, text: "78 MB", rest: true }
  note: "Cuánta memoria ocupa el pequeño modelo de lenguaje GPT-2 con pesos de distinta precisión. La tabla de palabras se guarda siempre con 8 bits como mínimo. Con 8 y 4 bits el modelo funciona casi como antes, con 3 su calidad cae mucho."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué se ahorra con menos bytes por peso y qué métodos hay"
  - url: /blog/2026/transformers-from-scratch-08-serving/
    why: "Cómo un modelo de traducción pasó a 8 bits y qué resultó"
sources:
  - "Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). [LLM.int8(): 8-bit matrix multiplication for transformers at scale](https://arxiv.org/abs/2208.07339). NeurIPS."
  - "Dettmers, T., & Zettlemoyer, L. (2022). [The case for 4-bit precision: k-bit inference scaling laws](https://arxiv.org/abs/2212.09720). ICML 2023."
near: [gguf, gptq, awq, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-quantization.png
og_image_alt: "Cuantización, cómo aligerar varias veces un modelo de IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se aligera un número

Tomemos cinco pesos: 0,31; −0,08; 0,52; 0,02 y −0,44. Con cuatro bits solo se pueden escribir dieciséis valores distintos. Tomamos quince de ellos, los números enteros de −7 a 7.

Por eso los pesos se dividen entre un número común, la escala. Se elige de modo que el peso mayor, 0,52, se convierta en 7. La escala es 0,52 / 7 = 0,0743. Tras la división los pesos se redondean, y quedan 4, −1, 7, 0 y −6. El modelo guarda estos números pequeños y la escala, y al trabajar los multiplica de vuelta.

$$q = \text{round}\!\left(\frac{w}{s}\right), \qquad w' = q \cdot s$$

Aquí $$w$$ es el peso original, $$s$$ es la escala, $$q$$ es el número entero pequeño que se guarda y $$w'$$ es el peso que el modelo recupera. La palabra round significa «redondear». El peso nuevo difiere del original en la mitad de la escala como máximo.

## Qué le pasa a un modelo entero

Redondeemos todos los pesos de GPT-2, un modelo de lenguaje pequeño de 2019, y veamos cómo se las arregla. Cada 32 pesos tienen su propia escala. La tabla de palabras, donde cada palabra que el modelo conoce tiene su fila, nunca baja de 8 bits, porque es la más sensible. Si también se redondea a cuatro bits, el modelo deja de funcionar.

La calidad se mide en unas páginas del manual que viene con Python, con la [perplejidad](/glossary/perplexity/). Muestra entre cuántas palabras igual de probables duda el modelo cuando continúa un texto. Cuanto menor es, mejor.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def rounded(weights, bits, group=32):  # every 32 weights share one scale
    top = 2 ** (bits - 1) - 1
    parts = weights.reshape(-1, group)
    scale = parts.abs().amax(1, keepdim=True) / top
    whole = (parts / scale.clamp(min=1e-9)).round()     # small whole numbers, these are stored
    return (whole * scale).reshape(weights.shape), whole

row = torch.tensor([0.31, -0.08, 0.52, 0.02, -0.44])
back, whole = rounded(row, bits=4, group=5)
print("before", [round(x, 2) for x in row.tolist()])
print("stored", whole[0].int().tolist(), "and the scale", round(0.52 / 7, 4))
print("after ", [round(x, 2) for x in back.tolist()])

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = tokenizer("\n".join(topics.values())[:16000], return_tensors="pt").input_ids[:, :3000].view(6, 500)
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
tables = [p for name, p in model.named_parameters() if p.dim() == 2 and "wpe" not in name]
original = [p.clone() for p in tables]
for bits in (32, 8, 6, 5, 4, 3):
    size = 0
    with torch.no_grad():
        for p, first in zip(tables, original):
            own = max(bits, 8) if len(p) == 50257 else bits      # the table of words keeps 8 bits
            if own < 32:
                p.copy_(rounded(first, own)[0])
            size += p.numel() * (own + (0 if own == 32 else 16 / 32)) / 8   # a 16-bit scale for every 32
        loss = model(text, labels=text).loss
    print(f"{bits:2} bits   {size / 1e6:4.0f} MB   perplexity {loss.exp():5.1f}")
```

<pre class="gl-out" markdown="0"><code>before [0.31, -0.08, 0.52, 0.02, -0.44]
stored [4, -1, 7, 0, -6] and the scale 0.0743
after  [0.3, -0.07, 0.52, 0.0, -0.45]
32 bits    494 MB   perplexity  26.0
 8 bits    131 MB   perplexity  26.0
 6 bits    110 MB   perplexity  25.7
 5 bits     99 MB   perplexity  27.7
 4 bits     89 MB   perplexity  29.1
 3 bits     78 MB   perplexity 141.6</code></pre>

Arriba está nuestro ejemplo con cinco pesos, antes (*before*), en la memoria (*stored*, junto a la escala, *scale*) y después (*after*). El 0,31 quedó en 0,3, y el 0,02 se convirtió en cero.

Debajo están los bits, el tamaño del modelo y su perplejidad (*perplexity*). Con 8 bits el modelo es casi cuatro veces más ligero y funciona como antes, 26,0. Con 6 bits salió 25,7, pero eso no significa que redondear ayude. En un texto corto una diferencia tan pequeña es casualidad. Con 4 bits la perplejidad subió a 29,1, una pérdida pequeña. Con 3 bits es 141,6, y tras un redondeo tan sencillo este modelo pequeño ya no sirve. Los modelos grandes y los métodos más ingeniosos aguantan mejor los tres bits.

## Para qué hacen falta los grupos

Un solo peso grande estropea el redondeo de todos los que comparten escala con él. Añadamos a nuestros cinco pesos un sexto que vale 5. La escala crece de 0,07 a 0,71. Ahora 0,31; −0,08 y 0,02 se convierten en ceros, y 0,52 y −0,44 pasan a 0,71 y −0,71.

Por eso los pesos se dividen en grupos pequeños, normalmente de 32 a 128, y cada uno tiene su escala. En 2022 Tim Dettmers y Luke Zettlemoyer hicieron más de 35 000 experimentos con modelos de distinto tamaño. De todas las mejoras que probaron solo ayudaron dos, los grupos pequeños y un formato de números adecuado, y cuatro bits resultaron la mejor opción cuando la memoria es limitada.

También hay métodos más ingeniosos. [GPTQ](/glossary/gptq/) corrige los pesos aún no redondeados para compensar el error. [AWQ](/glossary/awq/) encuentra los pesos más importantes y los redondea con más cuidado.

## Qué elegir

| Bits | Cuándo |
|---|---|
| 16 | hay memoria suficiente y la calidad es lo primero |
| 8 | se necesita la mitad de memoria casi sin pérdida |
| 4 | un modelo grande tiene que caber en una computadora doméstica |
| 2–3 | solo si no hay otro remedio |

Un modelo con 8000 millones de pesos ocupa 16 GB con 16 bits y unos 4,5 GB con 4 bits, de los que medio gigabyte son las escalas. Esos archivos para computadoras domésticas suelen estar en el formato [GGUF](/glossary/gguf/).

Un modelo mayor con 4 bits suele ser mejor que uno menor con 16 si ocupan lo mismo. Antes de elegir, hágales preguntas suyas y compare las respuestas, porque los promedios esconden errores en lenguas raras y en cálculos largos.
