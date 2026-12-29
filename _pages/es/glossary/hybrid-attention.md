---
layout: term
permalink: /es/glossary/hybrid-attention/
term: hybrid-attention
title: "Atención híbrida"
aka: "Hybrid attention, atención lineal y común en un mismo modelo"
seo_title: "Hybrid attention en Qwen3-Next, Kimi Linear y Jamba"
seo_description: "Por qué los nuevos modelos de lenguaje conservan la atención común en una capa de cada cuatro. Qwen3-Next, Kimi Linear y Jamba, y la memoria que ahorran."
answer: "En un modelo con atención híbrida, la mayoría de las capas guarda lo leído en una memoria de tamaño constante, y unas pocas usan la atención común, que recuerda cada palabra. Así el modelo procesa textos largos a menor costo y todavía puede encontrar en ellos un nombre o un número exacto."
draw:
  label: "Las capas de tres modelos híbridos. Qwen3-Next tiene 48 capas y atención común en una de cada cuatro; Kimi Linear, 27 capas, siete de ellas con atención común; Jamba, 32 capas, cuatro de ellas con atención común."
  strips:
    - { name: "Qwen3-Next", cells: ["-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+"] }
    - { name: "Kimi Linear", cells: ["-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "+"] }
    - { name: "Jamba", cells: ["-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-"] }
  note: "Cada celda es una capa del modelo, de la primera a la última. Las celdas violetas son capas con atención común; las pálidas, capas con una memoria de tamaño constante. La distribución está tomada de los archivos de configuración de los modelos."
lessons:
  - url: /blog/2026/hybrid-attention/
    why: "Cómo están hechos los modelos híbridos, con experimentos y nueve modelos comparados"
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, la capa que forma la mayor parte del modelo Jamba"
sources:
  - "Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv."
  - "Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv."
  - "Qwen Team (2025). [Qwen3-Next: towards ultimate training & inference efficiency](https://www.alibabacloud.com/blog/602580). Alibaba Cloud blog."
  - "Arora, S., Eyuboglu, S., Timalsina, A., et al. (2024). [Zoology: measuring and improving recall in efficient language models](https://arxiv.org/abs/2312.04927). ICLR."
  - "MiniMax (2025). [Why did MiniMax M2 end up as a full attention model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) Hugging Face blog."
near: [linear-attention, mamba, sliding-window-attention, latent-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hybrid-attention.png
og_image_alt: "Hybrid attention en Qwen3-Next, Kimi Linear y Jamba"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué mezclar dos tipos de capas

Después de leer una novela, uno recuerda de qué trata. Si necesita las palabras exactas de una carta del capítulo cinco, tiene que volver a abrir el libro.

Un modelo híbrido tiene las dos formas de recordar. La mayoría de sus capas comprime lo leído en una memoria de tamaño constante, con [atención lineal](/glossary/linear-attention/) o con [Mamba](/blog/2026/transformer-architectures-10-mamba/#3-selectivity). Esa memoria ocupa el mismo espacio pequeño con un texto de cualquier longitud y conserva bien el sentido general, pero puede confundir las cifras de un número de teléfono. Unas pocas capas usan [la atención común](/glossary/self-attention/). Guarda cada palabra y encontrará el número, pero cuanto más largo es el texto, más memoria necesita.

¿Por qué bastan unas pocas capas? Simran Arora y sus colegas compararon modelos con atención común y modelos sin ella. El 82% de la diferencia de calidad se debía a una sola cosa. A los modelos sin atención les costaba más repetir algo que ya se había mencionado en el texto. Unas pocas capas capaces de hacerlo compensan la mayor parte de la diferencia.

## Cuánta memoria ahorra

```python
def cache(attention_layers, kv_heads, head, tokens=128_000):
    return 2 * attention_layers * kv_heads * head * 2 * tokens / 2**30     # GiB, 16-bit numbers

print(f"Qwen3-32B, 64 layers of attention: {cache(64, 8, 128):.1f} GiB")
print(f"Qwen3-Next, 12 of 48: {cache(12, 2, 256):.1f} GiB")
```

<pre class="gl-out" markdown="0"><code>Qwen3-32B, 64 layers of attention: 31.2 GiB
Qwen3-Next, 12 of 48: 2.9 GiB</code></pre>

Es la memoria que necesitan dos modelos para recordar las palabras de una conversación de 128 000 tokens. Qwen3-32B tiene atención común en sus 64 capas. Qwen3-Next la tiene en 12 de 48, y cada una de esas capas guarda la mitad de números por palabra. Las otras 36 capas ocupan juntas 36 MiB, menos de cuatro centésimas de GiB, sea cual sea la longitud del texto.

## El orden de las capas también importa

En [el artículo sobre la atención híbrida](/blog/2026/hybrid-attention/) entrenamos modelos pequeños de cuatro capas en una tarea sencilla. El modelo lee 32 pares, y en cada uno la primera mitad sirve de pregunta y la segunda, de respuesta. Después recibe solo las preguntas y tiene que recordar las respuestas. Las capas sin atención común usan Gated DeltaNet, un tipo de [atención lineal](/glossary/linear-attention/).

| Dónde está la atención común | Respuestas correctas |
|---|---|
| en las cuatro capas | 100% |
| solo en la segunda | 100% |
| solo en la cuarta, la última | 12% |
| en ninguna | 2% |

Los modelos de la segunda y la tercera fila tienen las mismas capas y se distinguen solo por el orden. Con la atención en la segunda capa, el modelo respondió todo; con la atención en la última, casi nada. No sabemos con certeza por qué. En el tiempo dado para el entrenamiento, el modelo con la atención en la última capa no aprendió a encontrar el par correcto.

Son modelos diminutos y una tarea artificial, así que los números no se pueden trasladar a los modelos reales. Pero muestran que no basta con contar las capas con atención. También importa dónde están.

## No todos se han pasado a los híbridos

El modelo de lenguaje MiniMax-Text-01 tenía atención común en una capa de cada ocho. En el siguiente, MiniMax-M2, los desarrolladores la devolvieron a las 62 capas. Explicaron que los híbridos pequeños obtenían en las pruebas los mismos resultados que los modelos comunes, pero que los grandes resultaron más débiles en los problemas que exigen varios pasos de razonamiento.

Los equipos de Qwen y Kimi siguieron con los híbridos, con atención común en más o menos una capa de cada cuatro. Todavía no hay consenso. Un híbrido conviene cuando lo más importante es procesar textos largos a bajo costo. La atención común es mejor cuando importa más la precisión.
