---
layout: term
permalink: /es/glossary/encoder/
term: encoder
title: "Codificador"
aka: "Encoder, codificador del transformer"
seo_title: "Codificador en un transformer, cómo lee un texto un modelo"
seo_description: "Qué hace un codificador con un texto, en qué se distingue de un decodificador, por qué tiene en cuenta las palabras de ambos lados y dónde se usa."
answer: "Un codificador es una red neuronal que lee un texto entero de una vez y lo convierte en listas de números. Cada palabra tiene su propia lista, y esa lista depende de todas las demás palabras, las anteriores y las posteriores. El codificador no escribe nada. Otra red usa sus listas, por ejemplo para traducir el texto, para encontrar textos parecidos o para ponerle una etiqueta."
draw:
  label: "Las palabras \"The bank was robbed\". Para la palabra bank el codificador tiene en cuenta las cuatro palabras, y el decodificador solo The y bank."
  cells:
    - { name: "codificador", cells: ["+The", "+bank", "+was", "+robbed"] }
    - { name: "decodificador", cells: ["+The", "+bank", "-was", "-robbed"] }
  note: "La frase <em>The bank was robbed</em>, «Robaron el banco». En color están las palabras de las que dependen los números de <em>bank</em>. En un codificador son las cuatro. Un decodificador, la red que escribe texto, solo tiene en cuenta la propia palabra y las anteriores."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "El codificador de BERT, escrito en Python con la biblioteca PyTorch"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "Un codificador y un decodificador que convierten preguntas en consultas a una base de datos"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
near: [decoder, bert, cross-attention, self-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-encoder.png
og_image_alt: "Codificador en un transformer, cómo lee un texto un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

Primero el texto se corta en [tokens](/glossary/token/), es decir, palabras y trozos de palabras. Cada token se convierte en un vector, una lista de números. Al principio el vector de *bank* es el mismo en cualquier texto, aunque en inglés esa palabra puede ser un banco donde se guarda dinero o la orilla de un río.

Después los vectores pasan por varias capas, los pasos sucesivos en los que la red procesa el texto. En cada capa actúa la [atención](/glossary/self-attention/), un mecanismo con el que cada palabra toma información de todas las demás. Así cambia su vector. Tras la última capa describe la palabra en ese texto concreto.

Comprobémoslo. Tomamos dos frases, *The bank was robbed at night* («Robaron el banco de noche») y *The bank was covered with grass* («La orilla estaba cubierta de hierba»), y comparamos en ellas los vectores de la palabra *bank*. Lo hacemos con el codificador de un modelo de traducción y con GPT-2, un modelo de lenguaje que solo lee el texto de izquierda a derecha.

```python
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

def vector(name, model, text, word):
    tokenizer = AutoTokenizer.from_pretrained(name)
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        last = model(ids, output_hidden_states=True).hidden_states[-1]
    tokens = [tokenizer.decode([i]).strip() for i in ids[0].tolist()]
    return last[0, tokens.index(word)]

translator = "Helsinki-NLP/opus-mt-en-ru"
encoder = AutoModelForSeq2SeqLM.from_pretrained(translator).get_encoder().eval()
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
first, second = "The bank was robbed at night", "The bank was covered with grass"
for title, name, model in (("encoder", translator, encoder), ("GPT-2", "gpt2", gpt2)):
    a, b = (vector(name, model, text, "bank") for text in (first, second))
    print(f"{title:8} similarity {torch.cosine_similarity(a, b, dim=0):.3f}")
```

<pre class="gl-out" markdown="0"><code>encoder  similarity 0.959
GPT-2    similarity 1.000</code></pre>

La similitud (*similarity*) es 1 cuando los dos vectores son iguales, y es menor cuanto más se diferencian. En GPT-2 es exactamente 1. Las frases solo se distinguen después de *bank*, y GPT-2 no ve lo que viene después cuando calcula el vector. En el codificador la similitud es 0,959. La diferencia es pequeña, pero existe, porque el final de la frase cambió el vector de *bank*.

## Un codificador junto con un decodificador

El transformer es el tipo de red neuronal en el que se basan los modelos de lenguaje actuales. El primero, de 2017, traducía textos y tenía dos partes. El codificador leía la frase. El [decodificador](/glossary/decoder/) escribía la traducción palabra por palabra y usaba en cada paso los vectores del codificador. Muchos modelos de traducción siguen hechos así.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()

inputs = tokenizer("The cat sleeps on the warm roof.", return_tensors="pt")
notes = model.get_encoder()(**inputs)  # the encoder runs once
print(tokenizer.convert_ids_to_tokens(inputs.input_ids[0]))
print(notes.last_hidden_state.shape)

# from here on the decoder works only with the encoder's vectors
answer = model.generate(encoder_outputs=notes, attention_mask=inputs.attention_mask)
print(tokenizer.decode(answer[0], skip_special_tokens=True))
```

<pre class="gl-out gl-told" markdown="0"><code>['▁The', '▁cat', '▁sleep', 's', '▁on', '▁the', '▁warm', '▁roof', '.', '&lt;/s&gt;']
torch.Size([1, 10, 512])
Кошка спит на теплой крыше.</code></pre>

La primera línea muestra los tokens. El signo `▁` marca el comienzo de una palabra, y `</s>`, el final del texto. La segunda es el tamaño del resultado, una frase, diez tokens y 512 números para cada uno.

El codificador se ejecutó una sola vez. El decodificador recibió únicamente sus números y escribió con ellos, en ruso, «El gato duerme en el tejado cálido».

## Un codificador solo

A menudo basta con los vectores. BERT, publicado por Google en 2018, es solo un codificador. Un año después Google escribió que BERT ayuda a su buscador a entender una de cada diez búsquedas en inglés en Estados Unidos.

| Tarea | Qué se hace con los vectores | Ejemplo |
|---|---|---|
| Búsqueda por significado | los vectores de un texto se unen en uno y se comparan con el vector de la pregunta | modelos de [embeddings](/glossary/embedding/), vectores que sirven para comparar significados |
| Una etiqueta para un texto | una red pequeña convierte los vectores en una etiqueta, como «spam» | BERT |
| Una etiqueta para cada palabra | cada vector recibe una etiqueta, como «nombre» o «ciudad» | BERT |
| Voz a texto | un codificador convierte 30 segundos de sonido en vectores y un decodificador escribe las palabras | Whisper |

## Qué no puede hacer

Un codificador por sí solo no escribe textos. Aprendió a describir un texto que ya existe, y para responder con palabras hace falta un decodificador.

Los codificadores suelen ser pequeños y rápidos. La versión habitual de BERT tiene 110 millones de pesos, es decir, de números aprendidos, mientras que los grandes modelos de lenguaje tienen muchos miles de millones. BERT lee hasta 512 tokens de una vez, y ModernBERT, un codificador publicado en 2024, lee 8192.
