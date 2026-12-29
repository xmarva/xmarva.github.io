---
layout: term
permalink: /es/glossary/wordpiece/
term: wordpiece
title: "WordPiece"
aka: "Tokenización WordPiece, el tokenizador de BERT"
seo_title: "WordPiece, qué significa ## y cómo corta BERT las palabras"
seo_description: "Cómo corta WordPiece las palabras en trozos, qué significa ##, por qué una palabra entera puede volverse [UNK] y en qué se distingue de BPE. Con Python."
answer: "WordPiece es una forma de cortar las palabras en trozos para un modelo de lenguaje. Se creó en Google y lo usa BERT, el modelo de Google de 2018 que analiza textos ya escritos, por ejemplo, para encontrar nombres en ellos. Una palabra frecuente queda entera, una poco frecuente se divide en varios trozos, y cada trozo que continúa una palabra lleva la marca ##."
draw:
  label: "Tres palabras cortadas por el tokenizador de BERT. Strawberry se vuelve straw y ##berry; unbothered, un, ##bot y ##hered; neuroscience, ne, ##uro y ##science."
  cells:
    - { name: "strawberry", cells: ["+straw", "-##berry"] }
    - { name: "unbothered", cells: ["+un", "-##bot", "-##hered"] }
    - { name: "neuroscience", cells: ["+ne", "-##uro", "-##science"] }
  note: "Tres palabras inglesas tal como las recibe BERT. El trozo coloreado abre la palabra. La marca ## en los demás indica que el trozo continúa la palabra y se une al anterior."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Qué recibe BERT y cómo aprende de ello"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Cómo se forma un vocabulario de trozos, paso a paso"
sources:
  - "Schuster, M., & Nakajima, K. (2012). [Japanese and Korean voice search](https://research.google/pubs/japanese-and-korean-voice-search/). ICASSP, 5149–5152."
  - "Wu, Y., Schuster, M., Chen, Z., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Song, X., Salcianu, A., Song, Y., Dopson, D., & Zhou, D. (2021). [Fast WordPiece tokenization](https://arxiv.org/abs/2012.15524). EMNLP."
  - "Hugging Face. [WordPiece tokenization](https://huggingface.co/learn/llm-course/chapter6/6). LLM course."
near: [byte-pair-encoding, token, special-tokens, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-wordpiece.png
og_image_alt: "WordPiece, qué significa ## y cómo corta BERT las palabras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué significa la marca \#\#

Un modelo tiene un vocabulario, una lista de todos los trozos que conoce. Cada trozo tiene un número, y el modelo recibe esos números en lugar del texto. También necesita saber dónde termina una palabra y empieza la siguiente.

WordPiece lo escribe en el propio trozo. En el vocabulario de BERT, `science` es una palabra independiente con el número 2598, y `##science` es el final de una palabra más larga y tiene el número 22274. Para el modelo son dos [tokens](/glossary/token/) distintos, es decir, dos unidades de texto distintas. BERT tiene varias versiones, y aquí y más abajo tomamos la que conserva las mayúsculas.

Para recuperar el texto, el programa une cada trozo que lleva ## con el anterior y quita la marca. Más de la quinta parte del vocabulario de BERT, 6477 entradas de 28 996, son continuaciones de este tipo.

## Cómo se corta una palabra

El vocabulario se forma de antemano, y más abajo veremos cómo. Cuando el modelo lee un texto, ya no cambia.

El tokenizador, es decir, el programa que corta el texto, busca en el vocabulario el trozo más largo con el que empieza la palabra. Lo separa y hace lo mismo con el resto. Esta es una versión breve de ese programa.

```python
from transformers import AutoTokenizer

bert = AutoTokenizer.from_pretrained("bert-base-cased")
vocab = bert.get_vocab()

def wordpiece(word):
    pieces, start = [], 0
    while start < len(word):
        for end in range(len(word), start, -1):  # the longest first
            piece = ("##" if start else "") + word[start:end]
            if piece in vocab:
                break
        else:  # not even one letter was found
            return ["[UNK]"]
        pieces.append(piece)
        start = end
    return pieces

for word in ["strawberry", "unbothered", "neuroscience", "good", "good🙂"]:
    print(*wordpiece(word), wordpiece(word) == bert.tokenize(word))
```

<pre class="gl-out" markdown="0"><code>straw ##berry True
un ##bot ##hered True
ne ##uro ##science True
good True
[UNK] True</code></pre>

Cada línea muestra los trozos de una palabra, y True indica que el tokenizador de BERT dio los mismos. La palabra *strawberry* (fresa) no está en el vocabulario, y su comienzo más largo es `straw`. Queda *berry*, y como continúa una palabra, el tokenizador busca `##berry`.

El trozo más largo no siempre tiene sentido. Una persona dividiría *neuroscience* en *neuro* y *science*. Pero `neuro` no está en el vocabulario, y por eso la palabra empieza con un `ne` que no significa nada.

## Por qué puede perderse una palabra entera

En la última línea de la salida aparece [UNK], abreviatura de *unknown*, «desconocido». Ese emoji no está en el vocabulario de BERT. Cuando WordPiece no encuentra alguna parte de una palabra, sustituye la palabra completa por esta marca. La palabra *good* sí está en el vocabulario, pero se pierde junto con el emoji.

Esto importa en las reseñas y los mensajes, donde la gente escribe un emoji justo después de una palabra. Si se pone un espacio antes, *good* se conserva y solo el emoji se convierte en [UNK]. Antes de entrenar un modelo, cuente cuántas de estas marcas hay en sus textos.

## Cómo se forma el vocabulario

Al principio el vocabulario contiene solo letras sueltas, y las letras del interior de una palabra ya llevan la marca ##. Después el programa las une en pares una y otra vez, y cada trozo nuevo entra en el vocabulario.

[BPE](/glossary/byte-pair-encoding/), el método que usan GPT y Llama, funciona de la misma manera. Los dos métodos se distinguen en qué par unen primero. BPE toma el que aparece más veces. WordPiece también cuenta el par, y luego divide ese número entre las veces que aparece cada una de sus dos partes.

$$\text{puntaje}(a, b) = \frac{\text{veces}(ab)}{\text{veces}(a) \cdot \text{veces}(b)}$$

Aquí $$a$$ y $$b$$ son dos trozos que están uno al lado del otro, $$\text{veces}(ab)$$ indica cuántas veces aparece el par en los textos, y $$\text{veces}(a)$$ y $$\text{veces}(b)$$, cuántas veces aparece cada trozo. Probémoslo con ocho palabras inglesas. El número que acompaña a cada palabra en el código indica cuántas veces apareció.

```python
from collections import Counter

words = {"the": 12, "that": 10, "to": 9, "hat": 8, "he": 7,
         "sit": 5, "queen": 4, "quiz": 3}
single, pairs = Counter(), Counter()
for word, times in words.items():
    pieces = [word[0]] + ["##" + letter for letter in word[1:]]
    for piece in pieces:
        single[piece] += times
    for pair in zip(pieces, pieces[1:]):
        pairs[pair] += times

score = {(a, b): pairs[a, b] / (single[a] * single[b]) for a, b in pairs}
for pair in [("t", "##h"), ("q", "##u")]:
    print(*pair, pairs[pair], round(score[pair], 3))
print("BPE merges", *max(pairs, key=pairs.get))
print("WordPiece merges", *max(score, key=score.get))
```

<pre class="gl-out" markdown="0"><code>t ##h 22 0.032
q ##u 7 0.143
BPE merges t ##h
WordPiece merges q ##u</code></pre>

Después de cada par hay dos números, cuántas veces aparece y su puntaje. El par *t* y *h* aparece 22 veces, y BPE lo une primero.

El par *q* y *u* aparece solo siete veces, pero estas dos letras van siempre juntas aquí. Su puntaje es 7 / (7 · 7) = 0,143. La letra *t* empieza una palabra 31 veces, y en nueve de ellas le sigue una *o*. Por eso el puntaje de *t* y *h* es más bajo, 22 / (31 · 22) = 0,032, y WordPiece empieza por *q* y *u*.

Google describió la idea en sus artículos, pero nunca publicó el programa que formó el vocabulario de BERT, así que el método exacto no se conoce. Otros autores reconstruyeron la fórmula de arriba a partir de esos artículos. Aparece, por ejemplo, en el curso gratuito de Hugging Face, una empresa que publica modelos y programas para trabajar con ellos.

## WordPiece y BPE

| | WordPiece | BPE |
|---|---|---|
| Qué par se une | el de mayor puntaje | el más frecuente |
| Cómo se corta una palabra nueva | se toma una y otra vez el trozo más largo del vocabulario | se unen los pares en el mismo orden en que se unieron al formar el vocabulario |
| Qué se marca | la continuación de una palabra, con ## | en GPT-2, el espacio antes de una palabra |
| Un carácter que no está en el vocabulario | toda la palabra se vuelve [UNK] | en GPT-2 se divide en bytes, las pequeñas unidades en que lo guarda la computadora, y todas están en el vocabulario |
| Quién lo usa | BERT, DistilBERT, ELECTRA | GPT, Llama 3, Qwen |

## Mayúsculas y acentos

BERT tiene dos versiones principales. La llamada *uncased* convierte todas las letras en minúsculas y quita los acentos antes de cortar, y la llamada *cased* los deja como están. En la [lección sobre BERT](/blog/2026/transformer-architectures-01-bert/), la versión uncased convirtió el final del apellido *Gordillo-Pagès* en la palabra inglesa *pages*, «páginas». Si su tarea es encontrar nombres, use la versión cased.

## De dónde viene

Mike Schuster y Kaisuke Nakajima crearon WordPiece en Google para la búsqueda por voz en japonés y coreano. El japonés se escribe sin espacios entre palabras, así que no había una forma directa de dividir un texto en palabras. En 2016 WordPiece llegó al traductor de Google, y en 2018, a BERT.

Más tarde, investigadores de Google encontraron la manera de cortar una palabra leyéndola una sola vez de principio a fin, sin volver atrás para probar trozos más cortos. Con textos comunes su programa resultó en promedio ocho veces más rápido que el conocido programa de Hugging Face.
