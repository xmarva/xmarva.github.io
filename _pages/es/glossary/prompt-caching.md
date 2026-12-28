---
layout: term
permalink: /es/glossary/prompt-caching/
term: prompt-caching
title: Caché de prompts
aka: Prompt caching, prefix caching, context caching
seo_title: Prompt caching, por qué repetir cuesta diez veces menos
seo_description: "Cómo funciona la caché de prompts, por qué una línea cambiada al comienzo lo borra todo y en qué orden armar el prompt. Una imagen con cuentas y código."
answer: Si dos prompts empiezan igual, el comienzo común se puede calcular una sola vez. La segunda vez se lee de la memoria, y eso es más rápido y más barato. Si cambia una letra, todo lo que viene después se calcula de nuevo.
play:
  parts:
    - { name: Herramientas, about: 3000 tokens, tokens: 3000 }
    - { name: Instrucciones, about: 2000 tokens, tokens: 2000 }
    - { name: Documentos, about: 40 000 tokens, tokens: 40000 }
    - { name: Conversación, about: 5000 tokens, tokens: 5000 }
    - { name: Pregunta nueva, about: 200 tokens, tokens: 200 }
  kept: de la caché
  changed: cambió
  after: se calcula de nuevo
  read: De la caché
  anew: De nuevo
  price: Del precio sin caché
  note: Presione la parte que cambió. Los precios son los de la API de Claude, donde leer de la caché cuesta 0,1 del precio normal y escribir en ella, 1,25.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "De dónde sale la caché KV y cuánta memoria ocupa"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "La caché KV línea por línea, en modelos reales"
sources:
  - "Anthropic. [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Claude API documentation."
  - "vLLM. [Automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)."
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
near: [kv-cache, prefill, time-to-first-token, paged-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prompt-caching.png
og_image_alt: Prompt caching, por qué repetir cuesta diez veces menos
last_modified_at: 2026-12-28
---

{% include glossary/prompt-caching.liquid %}

## Por qué el comienzo lo decide todo

El modelo lee de izquierda a derecha, y las claves y los valores de cada token dependen solo de lo que estaba antes. Entonces se pueden guardar y usar otra vez mientras el comienzo coincida hasta el último carácter. Es la misma caché KV, solo que sobrevivió a un pedido y le sirvió al siguiente.

```python
PRICE = 5.00                      # dollars per million input tokens, put your model's price here
WRITE, READ = 1.25, 0.10          # multipliers for writing to the cache and reading from it

def bill(prefix, question, requests, cached):
    if not cached:
        return requests * (prefix + question) * PRICE / 1e6
    return ((prefix * (WRITE + READ * (requests - 1))) + requests * question) * PRICE / 1e6

for requests in (1, 2, 10, 100):
    print(requests, f"${bill(50_000, 200, requests, False):.2f}", f"${bill(50_000, 200, requests, True):.2f}")
```

<pre class="gl-out" markdown="0"><code>1 $0.25 $0.31
2 $0.50 $0.34
10 $2.51 $0.55
100 $25.10 $2.89</code></pre>

Una escritura cuesta más que una lectura normal, así que para un solo pedido la caché no conviene. El segundo ya la paga, y cien salen casi nueve veces más baratos.

## Cómo armar el prompt

1. Primero lo que no cambia nunca, las herramientas y las instrucciones.
2. Después los documentos.
3. Después la conversación, que solo crece.
4. Al final de todo, la pregunta.

Lo que más arruina la caché es una fecha en la primera línea. Con ella cada pedido empieza de cero y lo guardado se pierde. Lo mismo pasa cuando las herramientas llegan cada vez en otro orden.

## Dónde está

| Dónde | Cómo se activa | Cuánto vive |
|---|---|---|
| API de Claude | se marca un lugar del prompt o se deja en automático | 5 minutos o una hora |
| vLLM | ya viene activada | mientras haya memoria |
