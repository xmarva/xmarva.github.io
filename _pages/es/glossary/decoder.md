---
layout: term
permalink: /es/glossary/decoder/
term: decoder
title: "Decodificador"
aka: "Decoder, decodificador del transformer"
seo_title: "Decodificador en un transformer, cómo escribe un modelo"
seo_description: "Cómo escribe un decodificador token a token, por qué no mira hacia delante, cómo trabaja con un codificador y por qué a GPT le basta con él. Con código."
answer: "Un decodificador es una red neuronal que escribe texto trozo a trozo. En cada paso toma todo lo escrito hasta el momento, da una probabilidad a cada continuación posible, elige una y la añade al texto. Después hace lo mismo con el texto ya más largo. Los modelos de lenguaje GPT, Llama y Qwen son decodificadores."
draw:
  label: "La frase \"El gato duerme\". La palabra El solo se ve a sí misma, gato ve El y gato, duerme ve las tres palabras."
  cells:
    - { name: "El", cells: ["+El", "-gato", "-duerme"] }
    - { name: "gato", cells: ["+El", "+gato", "-duerme"] }
    - { name: "duerme", cells: ["+El", "+gato", "+duerme"] }
  note: "Qué ve cada palabra de «El gato duerme» dentro de un decodificador. Cada fila es una palabra, y en color están las palabras de las que puede tomar información. Son ella misma y las anteriores. Las siguientes están ocultas, porque cuando el modelo escribe todavía no existen."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Cómo es el decodificador de los modelos de lenguaje actuales"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "Un decodificador que escribe la consulta a una base de datos a partir de una pregunta"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Raffel, C., Shazeer, N., Roberts, A., et al. (2020). [Exploring the limits of transfer learning with a unified text-to-text transformer](https://arxiv.org/abs/1910.10683). JMLR."
  - "Wang, T., Roberts, A., Hesslow, D., et al. (2022). [What language model architecture and pretraining objective work best for zero-shot generalization?](https://arxiv.org/abs/2204.05832) ICML."
near: [encoder, causal-mask, cross-attention, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-decoder.png
og_image_alt: "Decodificador en un transformer, cómo escribe un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un token en cada paso

Un decodificador trabaja con [tokens](/glossary/token/), es decir, palabras y trozos de palabras. Aquí GPT-2 continúa una lista de días en inglés, «lunes, martes, miércoles». En cada paso el programa toma el token con la puntuación más alta y lo añade al texto.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("Monday, Tuesday, Wednesday,", return_tensors="pt").input_ids

for step in range(8):
    with torch.no_grad():
        scores = gpt2(ids).logits[0, -1]  # one for every token it knows
    best = scores.argmax()
    # the answer becomes a part of the input
    ids = torch.cat([ids, best.view(1, 1)], dim=1)
    print(step + 1, tokenizer.decode(ids[0]))
```

<pre class="gl-out" markdown="0"><code>1 Monday, Tuesday, Wednesday, Thursday
2 Monday, Tuesday, Wednesday, Thursday,
3 Monday, Tuesday, Wednesday, Thursday, Friday
4 Monday, Tuesday, Wednesday, Thursday, Friday,
5 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday
6 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,
7 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday
8 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday,</code></pre>

Cada línea es un paso, y cada paso añade un token. La coma también es un token, así que cuatro días necesitaron ocho pasos.

Los programas reales hacen dos cosas más. Guardan resultados intermedios para no calcular todo el texto de nuevo en cada paso, lo que se llama [caché KV](/glossary/kv-cache/). Y a menudo eligen al azar entre los tokens probables, para que los textos sean más variados. Una de las formas de hacerlo es el [muestreo de núcleo](/glossary/nucleus-sampling/), que elige al azar solo entre los tokens más probables.

## Por qué no mira hacia delante

En el entrenamiento el modelo recibe textos terminados y en cada posición tiene que acertar el token siguiente. La respuesta correcta está en el mismo texto, una posición más adelante, así que hay que ocultarla. De eso se encarga la [máscara causal](/glossary/causal-mask/), que impide que un token tome información de los siguientes.

Cada posición es un ejercicio, así que un texto de mil tokens da casi mil de una vez.

## Un decodificador que traduce

El transformer es el tipo de red neuronal en el que se basan los modelos de lenguaje actuales. En el primero, de 2017, el decodificador trabajaba junto con un [codificador](/glossary/encoder/). El codificador leía la frase en inglés. El decodificador escribía la traducción, y en cada paso miraba también los vectores del codificador, las listas de números que describen las palabras inglesas. Esto se llama [atención cruzada](/glossary/cross-attention/).

Veamos adónde mira un modelo de traducción cuando traduce al ruso *The black cat sleeps on the roof*, «El gato negro duerme en el tejado».

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"  # translates from English into Russian
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name, attn_implementation="eager")

inputs = tokenizer("The black cat sleeps on the roof.", return_tensors="pt")
with torch.no_grad():
    answer = model.generate(**inputs, num_beams=1)
    out = model(**inputs, decoder_input_ids=answer[:, :-1], output_attentions=True)

english = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
russian = tokenizer.convert_ids_to_tokens(answer[0, 1:])
# attention in the last layer, the mean over its heads
looks = out.cross_attentions[-1][0].mean(dim=0)
for token, row in zip(russian, looks):
    if token.startswith("▁"):  # the first piece of a word
        best = row.argmax()
        print(f"{token[1:]:5} looks at {english[best].strip('▁'):6} {row[best]:.0%}")
```

<pre class="gl-out" markdown="0"><code>Черн  looks at black  66%
к     looks at cat    41%
с     looks at sleep  63%
на    looks at &lt;/s&gt;   55%
крыш  looks at roof   57%</code></pre>

El modelo escribió *Черный кот спит на крыше*. A la izquierda están los comienzos de esas palabras, porque el modelo las corta en trozos, por ejemplo *к* por *кот* y *с* por *спит*. *Looks at* significa «mira». Antes de escribir cada trozo, el decodificador toma información de todos los tokens ingleses, de unos más y de otros menos, y esas partes suman el 100%. A la derecha están el token inglés con la parte más grande y esa parte en porcentaje.

*Черный* es *black* («negro»), *кот* es *cat* («gato»), *спит* es *sleeps* («duerme»), *крыше* es *roof* («tejado»), y el modelo mira cada vez la palabra correcta. Solo con la palabra corta *на*, «en», mira sobre todo `</s>`, la marca del final de la frase. Nadie le dijo al modelo qué palabra corresponde a cuál. Lo aprendió de las traducciones.

## Por qué a GPT le basta un decodificador

GPT no necesita una parte aparte para leer. Para él una pregunta y su respuesta son un solo texto, y el modelo simplemente lo continúa.

| | Codificador | Decodificador | Los dos juntos |
|---|---|---|---|
| Qué ve | todo el texto | el texto ya escrito | todo el texto de origen y lo que él mismo ha escrito |
| Qué da | un vector para cada token | el token siguiente | un texto nuevo a partir del de origen |
| Ejemplos | BERT, ModernBERT | GPT, Llama, Qwen | T5, Whisper, modelos de traducción |

En 2022 Thomas Wang y sus colegas compararon estos diseños en tareas para las que los modelos no se habían entrenado. Cuando habían aprendido solo de textos corrientes, los mejores fueron los decodificadores. Tras un entrenamiento adicional con muchas tareas distintas, los mejores fueron los modelos con codificador, en los que cada palabra de la pregunta ve la pregunta entera.
