---
layout: term
permalink: /es/glossary/needle-in-a-haystack/
term: needle-in-a-haystack
title: "La aguja en el pajar"
aka: "Needle in a haystack, NIAH"
seo_title: "La aguja en el pajar, una prueba de textos largos para IA"
seo_description: "En la prueba de la aguja en el pajar se esconde una frase en un texto largo y se pregunta por ella al modelo. Qué muestra, por qué es muy fácil, y código."
answer: "La aguja en el pajar es una prueba que muestra si un modelo de lenguaje puede encontrar una frase en un texto muy largo. En un libro se pone una frase que no tiene nada que ver con él, por ejemplo «Anna irá a Roma», y se le pregunta al modelo adónde irá Anna. La prueba se repite con libros de distinta longitud y con la frase en distintos lugares. Así se ve cuánto texto tiene en cuenta de verdad el modelo. Superar la prueba no garantiza que el modelo entienda bien los documentos largos."
draw:
  label: "Proporción de aciertos de GPT-2 en un texto de 800 tokens. Pregunta con las mismas palabras 100%, tres notas parecidas 69%, pregunta con otras palabras 44%."
  rows:
    - { name: "mismas", width: 100, text: "100%" }
    - { name: "tres notas", width: 69, text: "69%", rest: true }
    - { name: "otras", width: 44, text: "44%", rest: true }
  note: "El pequeño modelo GPT-2 busca una frase escondida entre 800 tokens, es decir, palabras y trozos de palabras. La encuentra siempre cuando la pregunta repite sus mismas palabras. Cuando la pregunta usa otras palabras o hay tres notas parecidas sobre personas distintas, acierta mucho menos."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Cómo busca Qwen3 una frase escondida en un libro entero"
sources:
  - "Kamradt, G. (2023). [Needle in a haystack, code and results](https://github.com/gkamradt/LLMTest_NeedleInAHaystack). GitHub."
  - "Hsieh, C.-P., Sun, S., Kriman, S., et al. (2024). [RULER: what’s the real context size of your long-context language models?](https://arxiv.org/abs/2404.06654). COLM."
near: [context-window, context-engineering, yarn, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-needle-in-a-haystack.png
og_image_alt: "La aguja en el pajar, una prueba de textos largos para IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué hizo falta esta prueba

Los creadores de modelos dicen que su [ventana de contexto](/glossary/context-window/) admite cien mil o un millón de tokens, es decir, palabras y trozos de palabras. La ventana de contexto es la cantidad de texto que se puede poner en una petición. Eso no quiere decir que el modelo tenga en cuenta todo ese texto.

En 2023 el desarrollador Greg Kamradt escondió en una larga colección de ensayos una frase sobre comer un sándwich en San Francisco y preguntó por ella a modelos conocidos. Los resultados se dibujaron en una tabla, con la longitud del texto en un lado y el lugar de la frase en el otro. Los modelos la encontraban en textos cortos, y en los largos la pasaban por alto cuando estaba en ciertos lugares. Desde entonces los creadores de modelos suelen mostrar una tabla así.

## Una prueba pequeña

Tomamos GPT-2, un modelo pequeño de 2019, y escondemos una nota sobre un viaje en un manual del lenguaje de programación Python. La nota dice que Anna irá a una de ocho ciudades. Lo hacemos de tres maneras.

1. La pregunta repite las palabras de la nota, *Anna will go to…*, «Anna irá a…».
2. La pregunta está hecha con otras palabras, *which city is Anna planning to visit?*, «¿qué ciudad piensa visitar Anna?».
3. Hay tres notas, sobre Anna, Peter y Maria, cada una con su ciudad, y la pregunta es otra vez sobre Anna.

```python
import torch
from pydoc_data.topics import topics                      # the manual that comes with Python, our hay
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
encode = lambda text: tokenizer(text).input_ids
hay = encode("\n".join(topics.values())[:60000])
cities = [" Paris", " London", " Berlin", " Rome", " Moscow", " Tokyo", " Boston", " Chicago"]
ids = torch.tensor([encode(c)[0] for c in cities])

def found(length, people, question):
    right = 0
    for t in range(32):
        text = hay[t * 200:][:length]
        notes = [encode(f"\n{name} will go to{cities[(t + 3 * i) % 8]}.\n") for i, name in enumerate(people)]
        places = [(t * 97 + i * length // len(people)) % length for i in range(len(people))]
        for place, note in sorted(zip(places, notes), reverse=True):        # hide the notes from the end to the start
            text = text[:place] + note + text[place:]
        with torch.no_grad():
            answer = model(torch.tensor([text + encode(question)])).logits[0, -1, ids].argmax().item()
        right += answer == t % 8                                            # we ask about the first person
    return right / 32

same, other = "\nAnna will go to", "\nQuestion: which city is Anna planning to visit? Answer:"
print("length of the text     same words   other words   three notes")
for length in (100, 800):
    print(f"{length:9} tokens {found(length, ['Anna'], same):13.0%}{found(length, ['Anna'], other):14.0%}"
          f"{found(length, ['Anna', 'Peter', 'Maria'], same):14.0%}")
```

<pre class="gl-out" markdown="0"><code>length of the text     same words   other words   three notes
      100 tokens          100%           94%           50%
      800 tokens          100%           44%           69%</code></pre>

En la primera columna está la longitud del texto (*length of the text*), y en las demás, la proporción de respuestas correctas en 32 intentos con la nota en distintos lugares. Como respuesta tomamos la ciudad, de las ocho, que el modelo considera más probable, así que al azar acertaría en un 12–13% de los casos. Con las mismas palabras (*same words*) el modelo encuentra siempre la aguja, es decir, la nota escondida, tanto entre 100 tokens como entre 800. Le basta con hallar el mismo comienzo y copiar lo que sigue.

Con otras palabras (*other words*) acierta en el 94% de los casos si el texto es corto y solo en el 44% si es largo. Entre tres notas (*three notes*) confunde a menudo a las personas. Acierta en el 50% de los casos con el texto corto, quizá porque allí las notas están casi juntas, y en el 69% con el largo. Si eligiera al azar una de las tres ciudades, acertaría en el 33%.

## Qué no muestra la prueba

Una sola frase escondida es fácil de encontrar por dos razones. No se parece al texto que la rodea, y la pregunta repite sus palabras. En la práctica es distinto. Un contrato tiene diez cláusulas parecidas, y usted pregunta por una de ellas con sus propias palabras.

Por eso aparecieron pruebas más difíciles. RULER, de NVIDIA, esconde varias agujas, añade agujas falsas y da tareas en las que hay que reunir datos de muchos lugares del texto. Sus autores probaron 17 modelos. Casi todos buscaban bien la aguja sencilla, pero en las tareas difíciles contestaban peor cuanto más largo era el texto.

En nuestra lección probamos el modelo Qwen3-4B, entrenado con textos de hasta 32 mil tokens. En textos de hasta 48 mil tokens encontró la frase escondida en cualquier lugar. Con 64 mil solo la encontraba cerca del final.

## Cómo hacer la prueba con sus propios documentos

Tome uno de sus documentos y añada cinco o seis datos parecidos a los que ya contiene. Coloque cada uno al principio, en el medio y al final, y pregunte por él con otras palabras. Si el modelo los pasa por alto, dele menos texto, solo las partes que tratan de la pregunta. Así funciona [RAG](/glossary/rag/), que primero busca en los documentos y después contesta.
