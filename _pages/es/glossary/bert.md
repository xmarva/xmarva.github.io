---
layout: term
permalink: /es/glossary/bert/
term: bert
title: "BERT"
aka: "Bidirectional Encoder Representations from Transformers"
seo_title: "BERT, el modelo que aprendió rellenando huecos"
seo_description: "Cómo aprendió BERT un idioma adivinando palabras ocultas, qué entiende y dónde se equivoca, en qué se distingue de GPT y para qué se usa. Con ejemplos."
answer: "BERT es un modelo de lenguaje que Google publicó en 2018. Lee un texto entero y da a cada palabra una lista de números que depende de las palabras de alrededor. Lo aprendió adivinando palabras ocultas en libros y en Wikipedia. BERT no escribe textos. Se usa para buscar documentos, clasificar textos por temas y encontrar en ellos nombres, fechas y otros detalles."
draw:
  label: "Las respuestas de BERT para la palabra oculta en \"You cut bread with a ...\". Knife 72%, stick 8%, fork 4%."
  rows:
    - { name: "knife (cuchillo)", width: 72, text: "72%" }
    - { name: "stick (palo)", width: 8, text: "8%", rest: true }
    - { name: "fork (tenedor)", width: 4, text: "4%", rest: true }
  note: "En la frase <em>You cut bread with a ___</em>, «El pan se corta con un …», hay una palabra oculta. Estas son las tres mejores respuestas de BERT y la probabilidad que da a cada una."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT en PyTorch, entrenado para una tarea real"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "Qué ha cambiado en BERT en seis años"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Liu, Y., Ott, M., Goyal, N., et al. (2019). [RoBERTa: a robustly optimized BERT pretraining approach](https://arxiv.org/abs/1907.11692). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
near: [encoder, gpt, special-tokens, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bert.png
og_image_alt: "BERT, el modelo que aprendió rellenando huecos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se le enseñó

Tomemos un texto, ocultemos algunas palabras y pidamos al modelo que las recupere. Nadie tiene que preparar las respuestas de este ejercicio, porque están en el propio texto. Por eso un modelo puede aprender de miles de millones de palabras.

BERT trabaja con [tokens](/glossary/token/), es decir, palabras y trozos de palabras. En cada texto se elige el 15% de ellos para adivinarlos. La mayoría de los elegidos, el 80%, se sustituye por la marca `[MASK]`. Otro 10% se sustituye por un token al azar, y el último 10% se deja como estaba. Así el modelo aprende a comprobar también las palabras que ve y no espera preguntas solo donde aparece `[MASK]`.

```python
import random
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
text = ("The library closes at six, so Maria took the books home "
        "and read the longest one until midnight.")
tokens = tokenizer.tokenize(text)
random.seed(4)

shown, asked = [], []
for token in tokens:
    if random.random() < 0.15:  # this token has to be guessed
        asked.append(token)
        chance = random.random()
        if chance < 0.8:
            token = "[MASK]"
        elif chance < 0.9:
            token = random.choice(tokenizer.convert_ids_to_tokens(range(1000, 28996)))
    shown.append(token)
print(tokenizer.convert_tokens_to_string(shown))
print("to guess:", asked)
```

<pre class="gl-out gl-told" markdown="0"><code>The [MASK] closes [MASK] six, so Maria took the books [MASK] and read the longest one until midnight.
to guess: ['library', 'at', 'home']</code></pre>

El programa prepara un ejercicio de este tipo con la frase «La biblioteca cierra a las seis, así que María se llevó los libros a casa y leyó el más largo hasta la medianoche». Aquí las tres palabras elegidas se convirtieron en `[MASK]`. La segunda línea, *to guess*, contiene las respuestas. Para adivinar *library*, «biblioteca», hay que seguir leyendo, porque las pistas *closes*, «cierra», y *books*, «libros», vienen después. Para adivinar *home*, «a casa», hacen falta las palabras anteriores. Por eso BERT tiene en cuenta las palabras de ambos lados. La primera letra de su nombre es la de *bidirectional*, «bidireccional».

Había un segundo ejercicio. El modelo recibía dos frases y tenía que decir si la segunda seguía a la primera en un texto real. En 2019 los autores de RoBERTa, una versión mejorada de BERT, mostraron que sin él los resultados son iguales o un poco mejores.

## Qué entiende

En nuestra [lección sobre BERT](/blog/2026/transformer-architectures-01-bert/) le dimos frases con una palabra oculta. Esta es su primera respuesta para cada una y la probabilidad que le da.

| Frase | Respuesta de BERT |
|---|---|
| The capital of Portugal is ___. (La capital de Portugal es …) | Lisbon, «Lisboa», 73% |
| The keys to the old cabinet ___ on the kitchen table. (Las llaves del viejo armario … en la mesa de la cocina) | were, «estaban», 52% |
| The key to the old cabinets ___ on the kitchen table. (La llave de los viejos armarios … en la mesa de la cocina) | was, «estaba», 41% |
| Birds can ___. (Las aves pueden …) | fly, «volar», 19% |
| Birds cannot ___. (Las aves no pueden …) | fly, «volar», 37% |

Conoce la capital de Portugal. Elige «estaban» para las llaves y «estaba» para la llave, aunque haya otro sustantivo más cerca. En cambio, casi no se fija en la palabra «no». Cuando la frase trata de lo que las aves no pueden hacer, responde «volar» con más seguridad todavía, un 37% frente a un 19%.

## BERT y GPT

Los modelos que leen un texto y lo describen con números se llaman codificadores, y los que escriben, decodificadores. GPT, el modelo que hay dentro de ChatGPT, es un decodificador.

| | BERT | [GPT](/glossary/gpt/) |
|---|---|---|
| Qué ve | las palabras de ambos lados | solo las palabras anteriores |
| Cómo aprendió | recuperando palabras ocultas | adivinando la palabra siguiente |
| Qué da | una lista de números para cada palabra | un texto |
| Tipo de modelo | [codificador](/glossary/encoder/) | [decodificador](/glossary/decoder/) |

BERT salió en dos tamaños, con 110 y 340 millones de pesos, es decir, de números aprendidos. Hoy eso es poco, y funciona en una computadora corriente.

## Para qué se usa

Para que BERT haga una tarea concreta, se lo entrena un poco más con ejemplos de ella. Esto se llama [ajuste fino](/glossary/fine-tuning/). En nuestra lección aprendió así a encontrar datos personales en documentos financieros.

En 2018 obtuvo una puntuación media del 80,5% en GLUE, un conjunto de pruebas de comprensión de textos, 7,7 puntos porcentuales más que el mejor modelo anterior. En octubre de 2019 Google escribió que BERT ayuda a su buscador a entender una de cada diez búsquedas en inglés en Estados Unidos.

Tiene un límite incómodo. BERT lee hasta 512 tokens, así que un documento largo hay que cortarlo en partes. ModernBERT, un modelo más nuevo del mismo tipo, lee 8192.
