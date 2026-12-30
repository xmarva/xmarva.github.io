---
layout: term
permalink: /es/glossary/vllm/
term: vllm
title: "vLLM"
aka: "Servidor para modelos de lenguaje, LLM inference server"
seo_title: "vLLM, un programa para servir un modelo de lenguaje"
seo_description: "vLLM es un programa gratuito que ejecuta un modelo de lenguaje en un servidor y atiende a muchos a la vez. Qué lo hace rápido, cómo iniciarlo y alternativas."
answer: "vLLM es un programa gratuito que ejecuta un modelo de lenguaje en un servidor y contesta a mucha gente al mismo tiempo. Se le da el nombre de un modelo abierto, lo carga en una tarjeta gráfica y acepta peticiones por la red. Su mayor mérito es que casi no deja memoria vacía y mantiene la tarjeta siempre ocupada. Por eso una computadora atiende a varias veces más gente que con un programa sencillo que contesta de uno en uno."
draw:
  label: "Cuántas veces más peticiones atendía vLLM con el mismo tiempo de espera. Sistemas anteriores 1, vLLM de 2 a 4."
  rows:
    - { name: "sistemas previos", width: 25, text: "1×", rest: true }
    - { name: "vLLM, mínimo", width: 50, text: "2×" }
    - { name: "vLLM, máximo", width: 100, text: "4×" }
  note: "Cuántas veces más peticiones atendía vLLM en 2023 que los mejores sistemas de entonces, con el mismo tiempo de espera. La ganancia dependía del modelo y de la longitud de los textos, entre dos y cuatro veces."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué hace vLLM con la memoria y las peticiones, y qué ajustes tiene"
sources:
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
  - "[vLLM documentation](https://docs.vllm.ai/)."
near: [paged-attention, continuous-batching, gguf, time-to-first-token]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vllm.png
og_image_alt: "vLLM, un programa para servir un modelo de lenguaje"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Para qué hace falta

Un modelo de lenguaje descargado es solo un archivo con pesos, los números que aprendió. Para obtener respuestas hace falta un programa que los cargue, acepte una pregunta y escriba el texto palabra por palabra.

A una persona le basta uno sencillo. Pero si llegan cien a la vez, un programa sencillo les contesta de uno en uno, y la número cien espera a las otras noventa y nueve. vLLM escribe las respuestas de todas juntas.

## Qué lo hace rápido

**Reparte la memoria en páginas pequeñas.** Para cada conversación un modelo guarda una [caché KV](/glossary/kv-cache/), números sobre todo lo dicho. Antes se les reservaba espacio para la conversación más larga posible, y casi todo quedaba vacío. vLLM entrega el espacio por trozos, a medida que el texto crece. Eso es [PagedAttention](/glossary/paged-attention/), y el programa se creó para usarlo.

**No espera a los lentos.** Cuando una respuesta termina, su lugar lo ocupa enseguida la siguiente petición. Son los [lotes continuos](/glossary/continuous-batching/).

**No lee dos veces lo mismo.** Si muchas peticiones empiezan con una misma instrucción, sus números se calculan una vez y se usan para todas.

Los autores del programa, Woosuk Kwon y sus colegas de la Universidad de California en Berkeley, lo compararon en 2023 con los mejores sistemas del momento. Con el mismo tiempo de espera vLLM atendía entre dos y cuatro veces más peticiones.

## Cómo iniciarlo

Hacen falta dos órdenes en la terminal. `pip install vllm` instala el programa. `vllm serve Qwen/Qwen3-8B` descarga un modelo de Hugging Face, un sitio donde se comparten modelos, e inicia el servidor. Qwen3-8B es un modelo abierto con 8000 millones de pesos y necesita una tarjeta gráfica con unos 24 GB de memoria.

Cuando el servidor está en marcha, se le puede preguntar algo con este programa en Python.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

El programa hace la pregunta «¿por qué el cielo es azul?» e imprime la respuesta. La dirección *localhost:8000* significa que el servidor funciona en la misma computadora. Un servidor propio no necesita clave, por eso en su lugar está escrito *none*.

vLLM acepta las peticiones en la misma forma que el servicio de OpenAI, y por eso la biblioteca se llama aquí *openai*. Un programa escrito para ese servicio se puede pasar a un modelo propio cambiando la dirección del servidor y el nombre del modelo.

Los ajustes más usados son dos. `--max-model-len` limita la longitud de una conversación. `--gpu-memory-utilization` dice qué parte de la memoria de la tarjeta se puede ocupar.

## Cuándo elegir otra cosa

| Situación | Qué conviene |
|---|---|
| Un servicio para mucha gente, un servidor con tarjeta gráfica | vLLM o SGLang, un programa parecido |
| Una sola persona, una computadora portátil sin tarjeta potente | los programas llama.cpp u Ollama con archivos [GGUF](/glossary/gguf/) |
| Experimentos con un modelo, mirar por dentro | Transformers, una biblioteca de Python |

Para una sola persona vLLM casi no aporta nada, porque su ventaja está en atender a muchos a la vez. Además ocupa desde el principio casi toda la memoria de la tarjeta, para que haya lugar para las conversaciones. Suele sorprender, pero así debe ser, y esa parte se puede reducir con el ajuste mencionado arriba.
