---
layout: post
lang: es
permalink: /es/blog/2025/tokenization/
title: "Cómo escribir un tokenizador BPE en Python"
date: 2025-02-14 15:00:00
last_updated: 2026-10-31
description: "El algoritmo BPE paso a paso, probado con frases inglesas y rusas de Tatoeba y comparado con los tokenizadores que ofrece Hugging Face."
tags: [tokenization, bpe, algorithms, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/01/es/cover.png
---
{% raw %}

*Este artículo es de la primera versión de mi curso sobre Transformers. El curso actual recorre el mismo camino desde el principio, con todas las cifras comprobadas y con los tokenizadores de GPT-4o y Llama 3 desmontados pieza a pieza: [Tokenización y BPE desde cero](/blog/2026/transformers-from-scratch-01-tokenization/).*

## Por qué hay que cortar el texto
{: id="tokenization"}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/1-bpe-tokenization-algorithm-eng?scriptVersionId=231677033) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1lmfuMdC8v-lXL_MuyC0uBewdLLCTQzCO?usp=sharing)

El procesamiento del lenguaje natural empieza por las tijeras. Antes de hacer nada con un texto hay que cortarlo en unidades con sentido, los tokens.

Un token puede ser una palabra, un trozo de palabra o una sola letra. Durante mucho tiempo bastaron métodos sencillos, como cortar por los espacios, pescar palabras y signos de puntuación con expresiones regulares o escribir a mano reglas para las abreviaturas. Con las lenguas de morfología rica, como el ruso o el finés, y con las combinaciones complicadas de palabras, no daban abasto.

En los textos reales esos métodos también fallan a menudo. Se atascan con las erratas, con las palabras raras y con los textos en varias lenguas. Un «holaaaa» o una frase escrita mitad en un idioma y mitad en otro bastan para estropearle el día a un tokenizador clásico.

Ahora predominan los algoritmos que cortan en *subpalabras*, y entre ellos [BPE (byte pair encoding, codificación por pares de bytes)](https://arxiv.org/pdf/1508.07909), que busca un equilibrio entre tokens que signifiquen algo y un vocabulario bien aprovechado. En este notebook escribiremos el algoritmo paso a paso y después aprenderemos a manejar los tokenizadores de Hugging Face.

Primero importamos todo lo que nos hará falta:

```python
import io
import re
import zipfile
from urllib.request import urlopen

import spacy
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict

from dataclasses import dataclass
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from itertools import chain
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
```

---

## Las frases de Tatoeba
{: id="loading-data"}

Practicaremos con Tatoeba, un corpus paralelo, en el que cada frase va acompañada de su traducción. Descargaremos el archivo de [OPUS](https://opus.nlpl.eu/), una colección de textos paralelos, y guardaremos las parejas de frases en un objeto de la biblioteca [Hugging Face Datasets](http://huggingface.co/docs/datasets/loading). De esa misma colección sacaron [Artetxe y Schwenk (2019)](https://arxiv.org/abs/1812.10464) las frases de una prueba para modelos multilingües.

[Tatoeba](https://tatoeba.org/en/sentences/index) es una colección gratuita de frases traducidas para quienes estudian idiomas y abarca más de 400 lenguas. El nombre viene del japonés, donde «tatoeba» (例えば) significa «por ejemplo». La escribe y la cuida, a la vista de todos, una comunidad de voluntarios, los tatoebanos.

Solo necesitaremos las frases en inglés y en ruso. Son cortas y cotidianas, como «Let's try something.» («Probemos algo») y su traducción, «Давайте что-нибудь попробуем!».

Un formato así viene bien para entrenar Transformers, que trabajan con secuencias de longitud limitada. De la arquitectura no hablaremos en este notebook, que se ocupa de preparar el texto.

```python
TATOEBA_URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2021-07-22/moses/en-ru.txt.zip"

def load_translation_dataset():
    print("Loading Tatoeba en-ru...")
    with urlopen(TATOEBA_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    def read_sentences(name):
        with io.TextIOWrapper(archive.open(name), encoding="utf-8") as file:
            return [line.strip() for line in file]

    en_sentences = read_sentences("Tatoeba.en-ru.en")
    ru_sentences = read_sentences("Tatoeba.en-ru.ru")
    pairs = [{"en": en, "ru": ru} for en, ru in zip(en_sentences, ru_sentences)]
    dataset = DatasetDict({"train": Dataset.from_dict({"translation": pairs})})

    print("\nDataset structure:")
    print(dataset)

    print("\nData sample:")
    for i in range(2):
        print(f"EN: {dataset['train'][i]['translation']['en']}")
        print(f"RU: {dataset['train'][i]['translation']['ru']}\n")

    return dataset
```

```python
dataset = load_translation_dataset()
```

---

## Un vistazo a los datos
{: id="data-analysis"}

Antes de seguir conviene saber con qué tratamos. No hace falta un análisis a fondo, basta con la estadística más elemental.

Según la función `analyze_dataset`, las frases inglesas tienen en promedio 7,2 palabras y las rusas, 6,2. Las más largas, de 30 y 28 palabras, son casos atípicos que quizá haya que recortar.

Los histogramas tienen la cola larga a la derecha, y la mayoría de las frases no llega a 15 palabras. Observaciones como estas ayudan a elegir los hiperparámetros del modelo. Con `max_length=64`, por ejemplo, sobra sitio, y las frases más cortas se completan con relleno.

```python
def analyze_dataset(dataset, n_samples: int = 1000):
    samples = dataset['train'].select(range(n_samples))

    en_lengths = [len(s['translation']['en'].split()) for s in samples]
    ru_lengths = [len(s['translation']['ru'].split()) for s in samples]

    print(f"Analysis based on first {n_samples} samples:")
    print(f"\nEnglish sentences:")
    print(f"Average length: {np.mean(en_lengths):.1f} words")
    print(f"Max length: {max(en_lengths)} words")
    print(f"Min length: {min(en_lengths)} words")

    print(f"\nRussian sentences:")
    print(f"Average length: {np.mean(ru_lengths):.1f} words")
    print(f"Max length: {max(ru_lengths)} words")
    print(f"Min length: {min(ru_lengths)} words")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    sns.histplot(en_lengths, bins=30)
    plt.title('English Sentence Lengths')
    plt.xlabel('Words')

    plt.subplot(1, 2, 2)
    sns.histplot(ru_lengths, bins=30)
    plt.title('Russian Sentence Lengths')
    plt.xlabel('Words')

    plt.tight_layout()
    plt.show()

    return max(max(en_lengths), max(ru_lengths))
```

```python
max_sentence_length = analyze_dataset(dataset)
```

---

## Un tokenizador sencillo para empezar
{: id="simple-tokenizer"}

Escribamos la clase `BaseTokenizer`, que prepara el texto, monta el vocabulario y cuenta cuántas veces aparece cada token. Sobre ella se construirán después tokenizadores más complejos, que heredarán esa misma estructura.

La declaramos con el decorador [@dataclass](https://docs.python.org/3/library/dataclasses.html), y así el constructor se escribe solo. Los parámetros son cuatro: `language`, la lengua del texto; `vocab_size`, el tamaño máximo del vocabulario; `min_freq`, la frecuencia mínima para que un token entre en él; y `special_tokens`, la lista de tokens especiales.

Si no se indica `special_tokens`, se toman los habituales: `<PAD>` para el relleno, `<UNK>` para lo desconocido, `<BOS>` y `<EOS>` para el principio y el final del texto.

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None
```

El método `__post_init__` se ejecuta en cuanto el objeto está creado. En él preparamos dos diccionarios, `token2id`, que pasa del token a su número, y `id2token`, que hace el viaje de vuelta. Los tokens especiales entran antes que nadie, de modo que a `<PAD>` le toca el número 0, a `<UNK>` el 1, y así sucesivamente.

```python
def __post_init__(self):
    self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
    self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}
```

El método `preprocess_text` prepara el texto. Lo pasa todo a minúsculas y lo corta en tokens con una expresión regular.

El patrón `r"\w+[\w']*|['’][a-z]+|[^\w\s]"` captura:
- palabras, también las que llevan apóstrofo (`don't` → `["don't"]`);
- contracciones que empiezan por apóstrofo (`'s` → `["'s"]`);
- signos de puntuación sueltos (`"!"` → `["!"]`).

Hay casos que se le pueden escapar, como los emojis o los símbolos compuestos, y para tareas concretas habrá que retocarlo.

```python
def preprocess_text(self, text: str) -> List[str]:
    tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
    return tokens
```

El método `get_stats` cuenta las frecuencias. Pasa cada texto de la lista `examples` por `preprocess_text` y va sumando los tokens a un `Counter`.

Con el texto `"Hello, world!"`, por ejemplo, devuelve un contador con las claves `["hello", ",", "world", "!"]` y sus frecuencias. A partir de él se pueden elegir los tokens del vocabulario según `min_freq` y `vocab_size`. Nuestro código, escrito para aprender, recibe los dos parámetros con toda cortesía, pero esa selección no la hace.

```python
def get_stats(self, examples: List[str]) -> Counter:
    counter = Counter()
    for text in examples:
        tokens = self.preprocess_text(text)
        counter.update(tokens)
    return counter
```

Todo junto, en una sola clase:

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None

    def __post_init__(self):
        self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
        self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}

    def preprocess_text(self, text: str) -> List[str]:
        tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
        return tokens

    def get_stats(self, examples: List[str]) -> Counter:
        counter = Counter()
        for text in examples:
            tokens = self.preprocess_text(text)
            counter.update(tokens)
        return counter
```

```python
en_tokenizer = BaseTokenizer(language='en', vocab_size=32000)
ru_tokenizer = BaseTokenizer(language='ru', vocab_size=32000)
```

Un método tan básico tiene muchos inconvenientes. Al pasar a minúsculas puede perderse lo que decían las mayúsculas. Además, no sabe nada de morfología, y eso trae problemas con las palabras raras y con los homónimos.

La función `analyze_token_statistics` cuenta los tokens distintos y sus frecuencias:

```python
def analyze_token_statistics(dataset, tokenizer: BaseTokenizer, n_samples: int = 1000):
    samples = dataset['train'].select(range(n_samples))
    texts = [s['translation'][tokenizer.language] for s in samples]

    stats = tokenizer.get_stats(texts)

    print(f"\nToken statistics for {tokenizer.language}:")
    print(f"Total unique tokens: {len(stats)}")
    print("\nTop 10 most frequent tokens:")
    for token, count in stats.most_common(10):
        print(f"{token}: {count}")

    return stats
```

```python
en_stats = analyze_token_statistics(dataset, en_tokenizer)
ru_stats = analyze_token_statistics(dataset, ru_tokenizer)
```

En inglés salen 1337 tokens distintos y en ruso, 2065. La diferencia viene de las propias lenguas, porque el ruso tiene una morfología más rica, con sus prefijos y terminaciones, y por tanto más formas de cada palabra. En los primeros puestos mandan el punto y la coma, así que quizá convenga filtrar antes la puntuación o tratarla aparte.

Las comillas (`"`), curiosamente, salen más en inglés, 146 veces. Probablemente se deba a las costumbres de los traductores de Tatoeba.

Lo peor es que este tokenizador no parte las palabras. Cada palabra rara ocupa su propio puesto en el vocabulario, que no deja de engordar. Eso lo arregla BPE.

---

## Cómo funciona BPE
{: id="bpe-tokenization-algorithm"}

La idea de **BPE** es buscar una y otra vez la pareja de símbolos o de tokens que más se repite y fundirla en un token nuevo. Así se va formando un vocabulario de subpalabras, y las palabras raras o complicadas se resuelven con piezas conocidas.

### La clase BPETokenizer
{: id="bpetokenizer-class"}

Declaramos la clase, otra vez con el decorador `@dataclass`. Como hereda de `BaseTokenizer`, los parámetros `language`, `vocab_size`, `min_freq` y `special_tokens` ya vienen puestos.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
```

### El estado inicial
{: id="initialization"}

El método `__post_init__` se ejecuta al crearse el objeto y hace tres cosas:
1. Llama al `__post_init__` de la clase madre, que prepara las estructuras comunes, como `token2id`.
2. Añade el diccionario `merges`, donde quedará apuntado en qué se convierte cada pareja de símbolos (`('h', 'e')` → `'he'`).
3. Mete en `vocab` los tokens especiales.

```python
def __post_init__(self):
    super().__post_init__()
    self.merges = {}
    self.vocab = set(self.special_tokens)
```

### Las parejas de vecinos
{: id="generating-character-pairs"}

El método `get_pairs` descompone una palabra en parejas de símbolos vecinos. De `['h', 'e', 'l', 'l', 'o']` salen `[('h', 'e'), ('e', 'l'), ('l', 'l'), ('l', 'o')]`. Entre ellas buscaremos, durante el entrenamiento, la que más se repite.

```python
def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
    return [(word[i], word[i+1]) for i in range(len(word)-1)]
```

---

## El entrenamiento
{: id="training-the-tokenizer"}

Lo principal de BPE ocurre en el método `train`, que trabaja por etapas.

**Estadísticas iniciales**
- Cada token se separa en caracteres y se cuenta cuántas veces aparece esa secuencia. El token `"hello"`, por ejemplo, se convierte en `['h', 'e', 'l', 'l', 'o']` y suma uno al contador de `'h e l l o'`.
- De paso se reúnen todos los caracteres distintos del texto.

```python
word_freqs = defaultdict(int)
all_chars = set()

for text in texts:
    tokens = self.preprocess_text(text)
    for token in tokens:
        chars = list(token)
        word_freqs[' '.join(chars)] += 1
        all_chars.update(chars)
```

**Los caracteres entran en el vocabulario**
- Cada carácter (`'h'`, `'e'`…) se añade a `token2id` y a `vocab`, si no estaba ya. De este modo tienen número hasta los que nunca se fundan con otro.

```python
for char in sorted(all_chars):
    if char not in self.token2id:
        idx = len(self.token2id)
        self.token2id[char] = idx
        self.id2token[idx] = char
        self.vocab.add(char)
```

**El bucle de las fusiones**
- En cada vuelta se cuenta cuántas veces aparece cada pareja de símbolos vecinos en la escritura actual de las palabras. En `'h e l l o'`, por ejemplo, están `('h', 'e')`, `('e', 'l')` y las demás.
- Se elige la pareja más frecuente (supongamos que es `('l', 'l')`, la de `hello`) y se crea el token `'ll'`.
- Se actualizan `merges`, `vocab`, `token2id` e `id2token`.
- Se reescriben las palabras con el token nuevo en el lugar de la pareja y se vuelven a contar las frecuencias. Tras fundir `('l', 'l')`, la palabra `'h e l l o'` queda en `'h e ll o'`.

```python
for step in tqdm(range(num_merges)):
    pair_freqs = defaultdict(int)
    # Count pair frequencies
    for word, freq in word_freqs.items():
        symbols = word.split()
        pairs = self.get_pairs(symbols)
        for pair in pairs:
            pair_freqs[pair] += freq

    if not pair_freqs:
        break  # No pairs left → stop

    best_pair = max(pair_freqs.items(), key=lambda x: x[1])[0]
    new_token = ''.join(best_pair)
    self.merges[best_pair] = new_token
    self.vocab.add(new_token)

    # Update vocabulary
    if new_token not in self.token2id:
        idx = len(self.token2id)
        self.token2id[new_token] = idx
        self.id2token[idx] = new_token

    # Recalculate frequencies with new token
    new_word_freqs = defaultdict(int)
    for word, freq in word_freqs.items():
        symbols = word.split()
        i = 0
        new_symbols = []
        while i < len(symbols):
            if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == best_pair:
                new_symbols.append(new_token)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        new_word = ' '.join(new_symbols)
        new_word_freqs[new_word] += freq

    word_freqs = new_word_freqs
```

Si `num_merges` es demasiado alto y las parejas se agotan antes, el entrenamiento se detiene. Mientras dura, la barra de progreso va contando las fusiones.

---

### Del texto a los tokens
{: id="text-tokenization"}

El método `tokenize` convierte un texto en números de tokens:
1. El texto se corta con `preprocess_text`.
2. Delante se coloca el token especial `<BOS>`.
3. A cada palabra (tomemos `"hello"`) le ocurre lo siguiente:
   - Se separa en caracteres, `['h', 'e', 'l', 'l', 'o']`.
   - Se le aplican, una detrás de otra, las fusiones de `merges`. Si allí está `('l', 'l')`, la lista se convierte en `['h', 'e', 'll', 'o']`, y se pasa a mirar las parejas que quedan.
   - Los caracteres desconocidos (`'#'`, por ejemplo) se sustituyen por `<UNK>`.
4. Al final se añade `<EOS>`.

```python
def tokenize(self, text: str) -> List[int]:
    tokens = self.preprocess_text(text)
    result = [self.token2id['<BOS>']]

    for token in tokens:
        symbols = list(token)

        while len(symbols) > 1:
            pairs = self.get_pairs(symbols)
            # Find first available merge pair
            pair_to_merge = None
            for pair in pairs:
                if pair in self.merges:
                    pair_to_merge = pair
                    break
            if not pair_to_merge:
                break

            # Replace pair with new token
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == pair_to_merge:
                    new_symbols.append(self.merges[pair_to_merge])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        # Add final symbols to result
        for symbol in symbols:
            if symbol in self.token2id:
                result.append(self.token2id[symbol])
            else:
                result.append(self.token2id['<UNK>'])

    result.append(self.token2id['<EOS>'])
    return result
```

La palabra se recorre de izquierda a derecha y se funde la **primera** pareja que figure en `merges`. Si allí están `('h', 'e')` y `('e', 'l')`, gana la que aparece antes en la palabra, aunque se aprendiera después. Por eso el resultado puede no coincidir con los cortes a los que llegó el entrenamiento.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
    def __post_init__(self):
        super().__post_init__()
        self.merges = {}
        self.vocab = set(self.special_tokens)

    def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
        return [(word[i], word[i+1]) for i in range(len(word)-1)]

    def train(self, texts: List[str], num_merges: int):
        word_freqs = defaultdict(int)
        all_chars = set()

        for text in texts:
            tokens = self.preprocess_text(text)
            for token in tokens:
                chars = list(token)
                word_freqs[' '.join(chars)] += 1
                all_chars.update(chars)

        for char in sorted(all_chars):
            if char not in self.token2id:
                idx = len(self.token2id)
                self.token2id[char] = idx
                self.id2token[idx] = char
                self.vocab.add(char)

        word_freqs = defaultdict(int)
        for text in texts:
            tokens = self.preprocess_text(text)
            for token in tokens:
                chars = list(token)
                word = ' '.join(chars)
                word_freqs[word] += 1

        print(f"Training BPE tokenizer for {self.language}...")
        for step in tqdm(range(num_merges)):
            pair_freqs = defaultdict(int)

            for word, freq in word_freqs.items():
                symbols = word.split()
                pairs = self.get_pairs(symbols)
                for pair in pairs:
                    pair_freqs[pair] += freq

            if not pair_freqs:
                break

            best_pair = max(pair_freqs.items(), key=lambda x: x[1])[0]
            new_token = ''.join(best_pair)

            self.merges[best_pair] = new_token
            self.vocab.add(new_token)

            if new_token not in self.token2id:
                idx = len(self.token2id)
                self.token2id[new_token] = idx
                self.id2token[idx] = new_token

            new_word_freqs = defaultdict(int)
            for word, freq in word_freqs.items():
                symbols = word.split()
                i = 0
                new_symbols = []
                while i < len(symbols):
                    if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == best_pair:
                        new_symbols.append(new_token)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                new_word = ' '.join(new_symbols)
                new_word_freqs[new_word] += freq

            word_freqs = new_word_freqs

            if (step + 1) % 1000 == 0:
                print(f"Merges completed: {step+1}/{num_merges}")
                print(f"Current vocabulary size: {len(self.token2id)}")

    def tokenize(self, text: str) -> List[int]:
        tokens = self.preprocess_text(text)
        result = [self.token2id['<BOS>']]

        for token in tokens:
            symbols = list(token)

            while len(symbols) > 1:
                pairs = self.get_pairs(symbols)
                pair_to_merge = None
                for pair in pairs:
                    if pair in self.merges:
                        pair_to_merge = pair
                        break
                if not pair_to_merge:
                    break

                i = 0
                new_symbols = []
                while i < len(symbols):
                    if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == pair_to_merge:
                        new_symbols.append(self.merges[pair_to_merge])
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            for symbol in symbols:
                if symbol in self.token2id:
                    result.append(self.token2id[symbol])
                else:
                    result.append(self.token2id['<UNK>'])

        result.append(self.token2id['<EOS>'])
        return result
```

El tokenizador, pues, deshace el texto en caracteres y los va uniendo con ayuda del diccionario de fusiones, hasta que cada palabra queda escrita como una fila de subpalabras aprendidas en el entrenamiento.

El parámetro `num_merges` fija cuántas veces se funden dos tokens en uno. Con más fusiones salen tokens más grandes y con más contenido, pero si se exagera pueden perderse los detalles finos.

El algoritmo funciona bien con corpus grandes y ayuda a los modelos con las palabras raras o nunca vistas, que se componen con subpalabras más frecuentes. Además, como parte de los caracteres sueltos, sirve para cualquier lengua, por insólito o complicado que sea su alfabeto.

```python
en_bpe = BPETokenizer(language='en', vocab_size=32000)
ru_bpe = BPETokenizer(language='ru', vocab_size=32000)

n_samples = 80000
train_samples = dataset['train'].select(range(n_samples))
en_texts = [s['translation']['en'] for s in train_samples]
ru_texts = [s['translation']['ru'] for s in train_samples]

en_bpe.train(en_texts, num_merges=3000)
ru_bpe.train(ru_texts, num_merges=3000)

print(f"English vocabulary size: {len(en_bpe.token2id)}")
print(f"Russian vocabulary size: {len(ru_bpe.token2id)}")
```

```python
def test_tokenization(text: str, tokenizer: BPETokenizer):
    print(f"\nOriginal text: {text}")

    token_ids = tokenizer.tokenize(text)
    print(f"Token IDs: {token_ids}")

    tokens = [tokenizer.id2token[id] for id in token_ids]
    print(f"Tokens: {tokens}")

    return token_ids
```

```python
en_sample = dataset['train'][0]['translation']['en']
ru_sample = dataset['train'][0]['translation']['ru']

print("English tokenization:")
en_tokens = test_tokenization(en_sample, en_bpe)

print("\nRussian tokenization:")
ru_tokens = test_tokenization(ru_sample, ru_bpe)
```

En general, BPE sale airoso de las palabras raras y complicadas. Mejoran los tokens, y con ellos los modelos que los leen.

Con todo, al tokenizador ya entrenado se le ven las costuras. La palabra «useless» («inútil») se le rompe en «us», «el» y «ess», y su equivalente rusa, «бесполезно», en «бес», «пол», «ез» y «но». Hemos hecho pocas fusiones, y nuestro código no tiene la menor idea de dónde acaba un morfema y empieza otro.

En los tokenizadores profesionales, como los de Hugging Face, esto pasa menos, porque se entrenan con corpus gigantescos y hacen decenas de miles de fusiones.

---

## Los lotes
{: id="batch-preparation"}

La función `prepare_batch` convierte las secuencias de tokens en matrices listas para entrenar. Cada frase se rellena con el token `<PAD>` hasta una longitud fija (`max_length=64`), y una máscara de atención le indica al modelo que no haga caso de esos huecos.

Una frase de 24 tokens, por ejemplo, se convierte en un vector de longitud 64 cuyos últimos 40 elementos son ceros, porque cero es el número de `<PAD>`. Para un Transformer la máscara es imprescindible. Sin ella la atención se tomaría en serio también el relleno, que no significa nada, y los pesos saldrían deformados.

```python
def prepare_batch(batch: List[Dict],
                 src_tokenizer: BPETokenizer,
                 tgt_tokenizer: BPETokenizer,
                 max_length: int):

    src_texts = [item['translation']['en'] for item in batch]
    tgt_texts = [item['translation']['ru'] for item in batch]

    src_tokens = [src_tokenizer.tokenize(text) for text in src_texts]
    tgt_tokens = [tgt_tokenizer.tokenize(text) for text in tgt_texts]

    src_padded = []
    tgt_padded = []
    src_masks = []
    tgt_masks = []

    for src, tgt in zip(src_tokens, tgt_tokens):
        if len(src) > max_length:
            src_pad = src[:max_length]
            src_mask = [1] * max_length
        else:
            src_pad = src + [src_tokenizer.token2id['<PAD>']] * (max_length - len(src))
            src_mask = [1] * len(src) + [0] * (max_length - len(src))

        if len(tgt) > max_length:
            tgt_pad = tgt[:max_length]
            tgt_mask = [1] * max_length
        else:
            tgt_pad = tgt + [tgt_tokenizer.token2id['<PAD>']] * (max_length - len(tgt))
            tgt_mask = [1] * len(tgt) + [0] * (max_length - len(tgt))

        src_padded.append(src_pad)
        tgt_padded.append(tgt_pad)
        src_masks.append(src_mask)
        tgt_masks.append(tgt_mask)

    return {
        'src_tokens': np.array(src_padded),
        'tgt_tokens': np.array(tgt_padded),
        'src_mask': np.array(src_masks),
        'tgt_mask': np.array(tgt_masks)
    }
```

---

## La prueba
{: id="tokenizer-verification"}

```python
test_samples = dataset['train'].select(range(5))
prepared_data = prepare_batch(test_samples, en_bpe, ru_bpe, max_length=64)

print("Prepared batch shapes:")
for key, value in prepared_data.items():
    print(f"{key}: {value.shape}")

print("\nExample source tokens:")
print(prepared_data['src_tokens'][0])
print("\nCorresponding mask:")
print(prepared_data['src_mask'][0])
```

```python
def verify_bpe_tokenization(tokenizer: BPETokenizer, text: str):
    print(f"Original text: {text}")

    base_tokens = tokenizer.preprocess_text(text)
    print(f"\nBase tokenization: {base_tokens}")

    print(f"\nNumber of merges learned: {len(tokenizer.merges)}")
    print("Sample merges (first 5):")
    for pair, merged in list(tokenizer.merges.items())[:5]:
        print(f"{pair} -> {merged}")

    print(f"\nVocabulary size: {len(tokenizer.token2id)}")
    print("Sample vocabulary items (first 10):")
    for token, idx in list(tokenizer.token2id.items())[:10]:
        print(f"{token}: {idx}")

    tokens = tokenizer.tokenize(text)
    decoded = [tokenizer.id2token[id] for id in tokens]

    print(f"\nFinal tokenization:")
    print(f"Token IDs: {tokens}")
    print(f"Decoded tokens: {decoded}")

print("Testing English tokenizer:")
verify_bpe_tokenization(en_bpe, dataset['train'][0]['translation']['en'])
```

---

## Los tokenizadores de Hugging Face
{: id="hugging-face-tokenizers"}

Todo esto da bastante trabajo, y el tokenizador que nos ha salido es lento e imperfecto. Por suerte, a los programadores no les gusta inventar la rueda dos veces. En la práctica es mucho más fácil tomar uno ya hecho, con `AutoTokenizer`, de la biblioteca `transformers`.

El modelo `opus-mt-en-ru` trae un vocabulario de subpalabras pensado para este par de lenguas, aunque construido con otro algoritmo, Unigram, de la biblioteca SentencePiece. Su tokenizador añade por su cuenta los tokens especiales, respeta las mayúsculas y sabe qué hacer con los símbolos raros. La función `map` lo aplica a todo el corpus por lotes, y así se avanza más deprisa.

```python
from transformers import AutoTokenizer

def prepare_data_with_hf(
    dataset,
    model_name: str = "Helsinki-NLP/opus-mt-en-ru",
    max_length: int = 128,
    batch_size: int = 32
):

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess_function(examples):
        source_texts = [item['en'] for item in examples['translation']]
        target_texts = [item['ru'] for item in examples['translation']]

        source_encoding = tokenizer(
            source_texts,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='np'
        )

        target_encoding = tokenizer(
            text_target=target_texts,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='np'
        )

        return {
            'input_ids': source_encoding['input_ids'],
            'attention_mask': source_encoding['attention_mask'],
            'labels': target_encoding['input_ids'],
            'decoder_attention_mask': target_encoding['attention_mask']
        }

    processed_dataset = dataset['train'].map(
        preprocess_function,
        batched=True,
        batch_size=batch_size,
        remove_columns=dataset['train'].column_names
    )

    return processed_dataset, tokenizer
```

```python
processed_data, hf_tokenizer = prepare_data_with_hf(dataset)
```

---

## Los dos tokenizadores, frente a frente
{: id="comparing-tokenizers"}

```python
def print_custom_bpe_data_shape(prepared_data):
    print("\n" + "="*50)
    print("Custom BPE Tokenizer Data Structure:")
    print("Shape of prepared batches:")
    for key, array in prepared_data.items():
        print(f"{key}: {array.shape} (dtype: {array.dtype})")

    print("\nSample data from first batch:")
    print("Source tokens (first example):")
    print(prepared_data['src_tokens'][0])
    print("\nTarget tokens (first example):")
    print(prepared_data['tgt_tokens'][0])
    print("\nSource mask (first example):")
    print(prepared_data['src_mask'][0])
    print("="*50 + "\n")

def print_hf_data_details(processed_dataset, tokenizer):
    print("\n" + "="*50)
    print("Hugging Face Tokenizer Data Structure:")
    print(f"Dataset features: {processed_dataset.features}")
    print(f"Number of examples: {len(processed_dataset)}")

    first_example = processed_dataset[0]
    print("\nFirst example details:")
    print("Input IDs shape:", len(first_example['input_ids']))
    print("Decoded input:", tokenizer.decode(first_example['input_ids'], skip_special_tokens=True))
    print("Labels shape:", len(first_example['labels']))
    print("Decoded labels:", tokenizer.decode(first_example['labels'], skip_special_tokens=True))
    print("Attention mask sample:", first_example['attention_mask'][:10])
    print("="*50 + "\n")
```

```python
test_samples = dataset['train'].select(range(5))
prepared_data = prepare_batch(test_samples, en_bpe, ru_bpe, max_length=64)
print_custom_bpe_data_shape(prepared_data)


processed_data, hf_tokenizer = prepare_data_with_hf(dataset)
print_hf_data_details(processed_data, hf_tokenizer)
```

{% endraw %}
