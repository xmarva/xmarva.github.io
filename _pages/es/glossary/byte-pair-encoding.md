---
layout: term
permalink: /es/glossary/byte-pair-encoding/
term: byte-pair-encoding
title: BPE
aka: Byte-pair encoding, codificación por pares de bytes
seo_title: Cómo funciona BPE, la tokenización paso a paso
seo_description: "Cómo forma BPE el vocabulario de un modelo de lenguaje. Fusione pares usted mismo con tres palabras, léalo en Python y compárelo con WordPiece y Unigram."
answer: BPE forma el vocabulario con el que un modelo de lenguaje corta el texto en trozos llamados tokens. Empieza por letras sueltas, fusiona una y otra vez el par de vecinas más frecuente y se detiene cuando el vocabulario alcanza el tamaño deseado.
play:
  words: [[entender, 5], [malentendido, 3], [entendido, 4]]
  merges: 10
  next: El par más frecuente
  done: Quedan pares que aparecen tres veces. Aquí paramos.
  made: Han entrado en el vocabulario
  step: Fusionar el par
  restart: Empezar de nuevo
  note: Tres palabras escritas letra a letra, con el número de veces que aparece cada una. Presione el botón y verá cómo de las letras sale la raíz común. Nadie le habló al algoritmo de raíces ni de sufijos, solo cuenta pares.
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "BPE escrito desde cero y entrenado con medio millón de pares de frases"
sources:
  - "Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2), 23–38."
  - "Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909). ACL."
  - "Kudo, T. (2018). [Subword regularization: improving neural network translation models with multiple subword candidates](https://arxiv.org/abs/1804.10959). ACL."
  - "Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425). NeurIPS."
near: [rope, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-byte-pair-encoding.png
og_image_alt: Cómo funciona BPE, la tokenización paso a paso
last_modified_at: 2026-12-29
---

{% include glossary/byte-pair-encoding.liquid %}

## Cómo se forma el vocabulario

1. Se escribe cada palabra letra a letra. El signo `▁` marca dónde empieza.
2. Se cuenta cuántas veces están juntos los dos símbolos de cada par. Una palabra que salió cinco veces da cinco votos.
3. Se fusiona el par más frecuente en un solo símbolo en todas partes, y ese símbolo entra en el vocabulario.
4. Se repite hasta que el vocabulario alcanza el tamaño deseado. El de GPT-2 tiene 50 257 tokens, y el de GPT-4o, unos doscientos mil.

## En Python

```python
from collections import Counter

words = {"▁entender": 5, "▁malentendido": 3, "▁entendido": 4}
words = {tuple(word): count for word, count in words.items()}


def merge(word, pair):
    pieces = []
    for piece in word:
        if pieces and (pieces[-1], piece) == pair:
            pieces[-1] += piece
        else:
            pieces.append(piece)
    return tuple(pieces)


for step in range(10):
    pairs = Counter()
    for word, count in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += count
    best = max(pairs, key=lambda pair: (pairs[pair], pair))
    words = {merge(word, best): count for word, count in words.items()}

for word in words:
    print(*word)
```

<pre class="gl-out" markdown="0"><code>▁entender
▁ m a l entend ido
▁entendido</code></pre>

El signo ▁ representa el espacio antes de la palabra. Después de diez fusiones, las dos palabras frecuentes ya están enteras, y la rara todavía consta de trozos.

## Cómo se corta una palabra nueva

Ya no hay nada que contar. La palabra se escribe letra a letra y se repiten las fusiones aprendidas en el orden en que se encontraron. Así, cualquier palabra desconocida se deshace en trozos conocidos y, en el peor de los casos, en letras sueltas.

GPT-2 y muchos modelos posteriores empiezan por los bytes. Solo hay 256 bytes distintos, y la computadora escribe con ellos cualquier símbolo, así que se puede cortar cualquier cadena, incluso con emojis.

## Lo que cuesta otro idioma

Tomemos la frase *The researcher said she was exhausted* y su traducción al ruso, *Исследовательница сказала, что вымоталась*. Estos son los tokens que ocupan.

| Modelo | Vocabulario | En inglés | En ruso |
|---|---|---|---|
| GPT-2 | 50 257 | 7 | 46 |
| GPT-4 | 100 263 | 7 | 19 |
| Llama 3 | 128 256 | 7 | 14 |
| DeepSeek-V3 | 128 815 | 7 | 14 |
| GPT-4o | 200 000 | 7 | 11 |

Los vocabularios crecieron, hubo sitio en ellos para las sílabas rusas y la misma frase ocupa ahora la cuarta parte de los tokens. El trabajo del modelo se paga por su número, así que también cuesta cuatro veces menos.

## BPE, WordPiece y Unigram

WordPiece y Unigram son otras dos maneras de formar un vocabulario.

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Empieza | por letras o bytes | por letras | por un vocabulario grande, del que quita lo que sobra |
| Elige | el par más frecuente | el par cuyas partes rara vez se ven por separado | el trozo que es más fácil quitar del vocabulario |
| Lo usan | GPT, Llama 3, DeepSeek-V3 | BERT | T5 |
