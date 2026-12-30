---
layout: term
permalink: /es/glossary/continuous-batching/
term: continuous-batching
title: "Lotes continuos"
aka: "Continuous batching, in-flight batching"
seo_title: "Lotes continuos, un modelo que atiende a muchos"
seo_description: "Con los lotes continuos una petición nueva entra en cuanto queda un lugar libre. Por qué esto multiplica la velocidad de un servidor, simulado en Python."
answer: "Los lotes continuos, o continuous batching, son una forma de contestar a mucha gente con un solo modelo de lenguaje. El modelo escribe varias respuestas a la vez, una palabra de cada una por paso. En cuanto una termina, su lugar lo ocupa la siguiente petición de la cola. Antes todo el grupo esperaba a la respuesta más larga, y los lugares de las cortas quedaban vacíos. Por eso la misma computadora produce ahora varias veces más texto."
draw:
  label: "Tres lugares y ocho pasos. En un grupo fijo dos lugares quedan vacíos tras las respuestas cortas. Con lotes continuos los ocupan enseguida respuestas nuevas."
  cells:
    - { name: "fijo, 1", cells: ["+A", "+A", "+A", "+A", "+A", "+A", "+A", "+A"] }
    - { name: "fijo, 2", cells: ["+B", "+B", "-", "-", "-", "-", "-", "-"] }
    - { name: "fijo, 3", cells: ["+C", "+C", "+C", "-", "-", "-", "-", "-"] }
    - { name: "continuo, 1", cells: ["+A", "+A", "+A", "+A", "+A", "+A", "+A", "+A"] }
    - { name: "continuo, 2", cells: ["+B", "+B", "+D", "+D", "+D", "+F", "+F", "+F"] }
    - { name: "continuo, 3", cells: ["+C", "+C", "+C", "+E", "+E", "+G", "+G", "+G"] }
  note: "Tres lugares en la memoria de un servidor durante ocho pasos. Una letra significa que allí se escribe una palabra de la respuesta A, B, etcétera. En un grupo fijo dos lugares quedan vacíos hasta que la respuesta A está lista. Con lotes continuos allí se escriben mientras tanto otras respuestas."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Cómo un servidor llena los lugares libres y qué dio esto en sistemas reales"
  - url: /blog/2026/transformers-from-scratch-08-serving/
    why: "La misma idea en un pequeño servicio de traducción, con mediciones"
sources:
  - "Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). [Orca: a distributed serving system for transformer-based generative models](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI."
near: [vllm, paged-attention, time-to-first-token, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-continuous-batching.png
og_image_alt: "Lotes continuos, un modelo que atiende a muchos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué escribir varias respuestas a la vez

Para cada palabra que escribe, un modelo de lenguaje tiene que leer de la memoria de la tarjeta gráfica todos sus pesos, los números que aprendió. En eso se va la mayor parte del tiempo. Si se escriben diez respuestas juntas, los pesos se leen una vez para las diez, y el paso casi no se alarga. Un grupo así se llama lote, en inglés *batch*.

El problema es que las respuestas tienen distinta longitud. Una persona pide traducir una palabra y otra, un ensayo entero. Si el grupo se libera únicamente cuando todas las respuestas están listas, el lugar de la primera queda vacío mientras se escribe el ensayo. Y ella misma puede estar esperando, aunque su respuesta terminó hace rato.

## Una simulación

Imaginemos un servidor con ocho lugares y 200 peticiones que llegan en el mismo momento. Una respuesta tiene 20, 40, 60 o 400 [tokens](/glossary/token/), es decir, palabras o trozos de palabras. En un paso el servidor escribe un token de cada respuesta.

```python
import random

random.seed(0)
seats = 8                                                    # answers written at the same time
lengths = [random.choice([20, 40, 60, 400]) for _ in range(200)]   # tokens in each answer

def fixed(lengths):                     # a group leaves when its longest answer is ready
    steps, done = 0, []
    for i in range(0, len(lengths), seats):
        group = lengths[i:i + seats]
        done += [steps + n for n in group]
        steps += max(group)
    return steps, done

def continuous(lengths):                # a free seat is taken at the next step
    waiting, at_work, steps, done = list(lengths), [], 0, []
    while waiting or at_work:
        while waiting and len(at_work) < seats:
            at_work.append(waiting.pop(0))
        steps += 1
        at_work = [n - 1 for n in at_work]
        done += [steps for n in at_work if n == 0]
        at_work = [n for n in at_work if n]
    return steps, done

for name, way in (("fixed groups", fixed), ("continuous", continuous)):
    steps, done = way(lengths)
    print(f"{name:13} steps {steps:6,}   seats busy {sum(lengths) / (steps * seats):4.0%}"
          f"   an answer is ready after {sum(done) / len(done):5,.0f} steps on average")
```

<pre class="gl-out gl-told" markdown="0"><code>fixed groups  steps  9,320   seats busy  33%   an answer is ready after 4,434 steps on average
continuous    steps  3,300   seats busy  94%   an answer is ready after 1,463 steps on average</code></pre>

*Fixed groups* son los grupos fijos y *continuous*, los lotes continuos. Para cada forma aparecen el número de pasos (*steps*), qué parte del tiempo están ocupados los lugares (*seats busy*) y tras cuántos pasos, de media, está lista una respuesta.

Con grupos fijos el trabajo llevó 9320 pasos, y los lugares estuvieron ocupados solo el 33% del tiempo. En casi todos los grupos había una respuesta de 400 tokens, y el grupo siguiente no podía empezar hasta que estuviera lista.

Con lotes continuos fueron 3300 pasos, casi tres veces menos, y los lugares estuvieron ocupados el 94% del tiempo. Una respuesta estaba lista, de media, tres veces antes. El modelo y la computadora eran los mismos, solo cambió el orden del trabajo.

## Qué resultados dio en la práctica

Propusieron el método en 2022 Gyeong-In Yu y sus colegas de Seúl, en un sistema llamado Orca. Con un modelo del tamaño de GPT-3, de 175 000 millones de pesos, atendía 36,9 veces más peticiones que un programa anterior de NVIDIA con el mismo tiempo de espera. La ganancia depende de cuánto difieran las respuestas en longitud. Si son todas iguales y llegan a la vez, no hay ganancia.

Hoy funcionan así todos los servidores populares para modelos de lenguaje, como [vLLM](/glossary/vllm/), SGLang y TensorRT-LLM. No hace falta activar nada.

## Qué hay que tener en cuenta

**La memoria.** Cada respuesta guarda en memoria su [caché KV](/glossary/kv-cache/), los números que el modelo ha almacenado sobre su texto. Cuantas más respuestas a la vez, más memoria. Cuando se acaba, las peticiones nuevas esperan. [PagedAttention](/glossary/paged-attention/) lo alivia.

**Las preguntas largas.** Una petición nueva primero hay que leerla, y esa etapa se llama [prefill](/glossary/prefill/). Mientras se lee un documento largo, las otras respuestas pueden detenerse un momento. Por eso los servidores lo leen por partes.

**La velocidad para una persona.** Mientras hay pocas respuestas, el paso casi no se alarga. Cuando son decenas o cientos, cada una se escribe bastante más despacio. Si la espera importa más que el número de personas, el tamaño del grupo se limita en los ajustes.
