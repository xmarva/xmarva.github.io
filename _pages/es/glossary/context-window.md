---
layout: term
permalink: /es/glossary/context-window/
term: context-window
title: "Ventana de contexto"
aka: "Context window, longitud de contexto"
seo_title: "Ventana de contexto, cuánto texto ve un modelo de lenguaje"
seo_description: "Qué es la ventana de contexto, qué ocupa lugar en ella, cuántas palabras caben, qué pasa con un chat muy largo y por qué una más grande no lo resuelve todo."
answer: "La ventana de contexto es la cantidad de texto que un modelo de lenguaje puede tener en cuenta a la vez. Se mide en tokens, que son palabras y trozos de palabras. En ella tiene que caber todo junto, es decir, las instrucciones, la conversación completa, los archivos adjuntos y la propia respuesta. Lo que no cupo no existe para el modelo."
draw:
  label: "Tres mensajes de un chat. El primero, «Me llamo Eva», está fuera de la ventana. «¿Qué veo en Praga?» y «¿Cómo me llamo?» están dentro."
  cells:
    - { cells: ["-Me", "-llamo", "-Eva", "-."] }
    - { cells: ["+¿Qué", "+veo", "+en Praga", "+?"] }
    - { cells: ["+¿Cómo", "+me", "+llamo", "+?"] }
  note: "Tres mensajes de una persona a un modelo. Las celdas coloreadas están dentro de la ventana y las vacías ya quedaron fuera. El modelo ya no ve el mensaje con el nombre, así que no puede responder a la última pregunta."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Cómo se enseña a un modelo a leer textos más largos"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "En qué se gasta la memoria con un texto largo"
sources:
  - "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). [Lost in the middle: how language models use long contexts](https://arxiv.org/abs/2307.03172). TACL, 12."
  - "Modarressi, A., Deilamsalehy, H., Dernoncourt, F., Bui, T., Rossi, R. A., Yoon, S., & Schütze, H. (2025). [NoLiMa: long-context evaluation beyond literal matching](https://arxiv.org/abs/2502.05167). ICML."
  - "Anthropic. [Context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows). Claude documentation."
  - "OpenAI. [GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1). API documentation."
near: [token, kv-cache, yarn, needle-in-a-haystack]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-context-window.png
og_image_alt: "Ventana de contexto, cuánto texto ve un modelo de lenguaje"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué ocupa lugar en la ventana

Un modelo de lenguaje no guarda memoria propia entre un mensaje y otro. Cada vez que usted escribe algo, el programa le envía de nuevo toda la conversación desde el principio. Por eso un chat largo ocupa cada vez más lugar, aunque su último mensaje sea una sola palabra.

En la ventana están también las instrucciones que los autores del programa escribieron para el modelo, los archivos que usted adjuntó, las páginas que el modelo encontró en internet y la respuesta que está escribiendo. Si en una ventana de 8000 tokens ya hay 7500 ocupados, para la respuesta quedan solo 500, y esta puede interrumpirse a mitad de una frase.

## Cuántas palabras caben

Depende del idioma. Tomamos un artículo de este blog, el que trata de [Centaur, un modelo que imita a las personas en experimentos de psicología](/blog/2026/centaur/), y contamos sus tokens como lo hace GPT-4o. La ventana de este modelo es de 128 000 tokens.

| Idioma | Palabras | Tokens | Palabras en una ventana de 128 000 tokens |
|---|---|---|---|
| Inglés | 3843 | 5752 | unas 86 mil |
| Español | 4496 | 6935 | unas 83 mil |
| Ruso | 3974 | 7928 | unas 64 mil |

En una ventana así cabe entera una novela corta en cualquiera de los tres idiomas. En ruso caben menos palabras, porque las palabras rusas se [dividen en varios trozos](/glossary/token/) con más frecuencia.

## Qué pasa cuando el texto es demasiado largo

Lo que ocurre entonces depende del modelo y del programa que lo ejecuta. GPT-2, cuya ventana es de 1024 tokens, no puede leer más.

```python
import torch
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
for length in (1024, 1025):
    text = torch.randint(50257, (1, length))
    try:
        print(length, "tokens fit", tuple(gpt2(text).logits.shape))
    except IndexError as error:
        print(length, "tokens fail,", error)
```

<pre class="gl-out" markdown="0"><code>1024 tokens fit (1, 1024, 50257)
1025 tokens fail, index out of range in self</code></pre>

La primera línea dice que un texto de 1024 tokens pasó. Los números entre paréntesis describen la respuesta del modelo, un texto, 1024 lugares en él y, para cada lugar, un puntaje para cada uno de los 50 257 tokens del vocabulario. En la segunda línea el texto tiene un token más, y el programa se detiene con un error.

GPT-2 aprendió una lista de números distinta para cada uno de sus 1024 lugares, y por ella reconoce el lugar. Para el lugar siguiente no hay lista. La mayoría de los modelos nuevos no tiene listas así, y no habrá ningún error. Pero en un texto mucho más largo que los de su entrenamiento predicen mucho peor la palabra siguiente.

Los servicios se comportan de distintas maneras. Si un programa trabaja con los modelos Claude directamente, a través de su API, recibe un error, y no se recorta nada. Los programas de chat normalmente no quieren interrumpir la conversación, así que descartan los mensajes más antiguos o los sustituyen por un resumen breve. Así descarta un programa los mensajes antiguos en el caso más sencillo.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Xenova/gpt-4o")
length = lambda message: len(tokenizer(message).input_ids)

def fit(rules, messages, window, answer):
    # what the rules and the answer leave for the conversation
    room = window - answer - length(rules)
    kept = []
    for message in reversed(messages):  # from the newest to the oldest
        room -= length(message)
        if room < 0:
            break
        kept.insert(0, message)
    return [rules] + kept

talk = ["My name is Eva, I live in Prague.", "Nice to meet you!",
        "What should I see on a rainy day?",
        "Try the Kafka Museum and a long lunch.",
        "Do you remember my name?"]
for window in (100, 60):
    print(f"A window of {window} tokens")
    print(*fit("You are a kind travel guide.", talk, window, answer=20), "", sep="\n")
```

<pre class="gl-out" markdown="0"><code>A window of 100 tokens
You are a kind travel guide.
My name is Eva, I live in Prague.
Nice to meet you!
What should I see on a rainy day?
Try the Kafka Museum and a long lunch.
Do you remember my name?

A window of 60 tokens
You are a kind travel guide.
Nice to meet you!
What should I see on a rainy day?
Try the Kafka Museum and a long lunch.
Do you remember my name?</code></pre>

Aquí una mujer cuenta que se llama Eva y vive en Praga, pregunta adónde ir en un día de lluvia y al final comprueba si el modelo recuerda su nombre. La primera línea de cada lista es la instrucción para el modelo, y el programa siempre la conserva. También deja 20 tokens para la respuesta, y el resto lo llena con mensajes, del más nuevo al más antiguo.

En la ventana de 100 tokens cabe toda la conversación. En la de 60 no hay lugar para el mensaje más antiguo, y el programa lo omite. El modelo recibe la pregunta *Do you remember my name?* («¿Recuerdas mi nombre?») y no ve el nombre en ninguna parte. Parece un olvido, aunque al modelo simplemente no le mostraron esa línea.

Si hay algo que deba recordarse hasta el final, escríbalo en los ajustes del chat, donde se pueden dejar instrucciones permanentes para el modelo, porque se envían con cada mensaje. O repítalo en su último mensaje.

## Por qué la ventana no se hace infinita

La primera razón es la memoria de la computadora. Por cada token leído, el modelo [guarda los números que ya calculó](/glossary/kv-cache/), para no volver a calcularlos con cada palabra nueva. Llama 3.1, con ocho mil millones de parámetros, que son los números que el modelo aprendió, necesita 128 kilobytes por token. Una ventana completa de 131 072 tokens ocupa 16 gigabytes, más o menos lo mismo que el propio modelo.

La segunda razón es el entrenamiento. En textos mucho más largos que los de su entrenamiento, el modelo predice mucho peor la palabra siguiente. Hay métodos que le ayudan a leer textos más largos, por ejemplo [YaRN](/glossary/yarn/), pero también tienen un límite.

La tercera razón es el tiempo y el dinero. Antes de la primera palabra de la respuesta, el modelo tiene que leer todo lo que hay en la ventana. Y quienes conectan un modelo a su propio programa suelen pagar por cada token leído.

## ¿Lee el modelo igual de bien toda la ventana?

No. En 2023, Nelson Liu y sus colegas dieron a varios modelos una pregunta y un grupo de documentos, uno de los cuales contenía la respuesta. Los modelos acertaban más cuando ese documento era el primero o el último. Cuando estaba en medio de veinte documentos, GPT-3.5-Turbo respondía peor que sin ningún documento.

En 2025, los autores de la prueba NoLiMa examinaron trece modelos. El dato había que encontrarlo por su sentido, porque la pregunta y el texto usaban palabras distintas. Con textos de 32 000 tokens, once de los trece modelos obtuvieron menos de la mitad de lo que obtenían con textos cortos.

Así que una ventana grande no significa que haya que meter todo en ella. Dele al modelo solo lo que necesita para la pregunta, y ponga lo más importante al principio o al final. Elegir los fragmentos adecuados entre muchos documentos es la tarea de [RAG](/glossary/rag/), un método en el que un programa busca primero los fragmentos adecuados y le muestra al modelo solo esos. Y cuando pase a un tema nuevo, empiece un chat nuevo.

## Qué tamaño tienen las ventanas

| Modelo | Ventana, tokens | Qué conviene saber |
|---|---|---|
| GPT-2 | 1024 | alrededor de página y media de texto en inglés |
| Llama 2 | 4096 | unas seis páginas |
| Llama 3.1 | 131 072 | primero se entrenó con textos de 8192 tokens y después se amplió la ventana |
| Claude Haiku 5.5 | 1 000 000 | una solicitud más larga recibe un error |
| GPT-4.1 | 1 047 576 | la respuesta no pasa de 32 768 |

El número que figura en la descripción de un modelo dice cuánto texto acepta. Qué tan bien trabaja con un texto de esa longitud tiene que comprobarlo con su propia tarea.
