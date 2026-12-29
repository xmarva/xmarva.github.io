---
layout: term
permalink: /es/glossary/token/
term: token
title: Token
aka: Tokens en IA, tokenización
seo_title: Qué es un token en IA y cuántas palabras son
seo_description: "Qué es un token, por qué el español cuesta más que el inglés y por qué un modelo no sabe contar las letras de una palabra. Corte una frase como lo hace GPT-4o."
answer: Un token es el trozo de texto con que un modelo lee y escribe. Puede ser una palabra entera, una sílaba, un espacio y a veces media letra. Dentro del modelo el token se vuelve un número, y las letras no se ven.
play:
  order: [2, 0, 1, 3, 4, 5, 6]
  names: [Español, Inglés, Ruso, Fresa, Números, ADN, Atracción]
  tokens: Tokens
  signs: Caracteres por token
  size: Tokens en el vocabulario
  note: El signo ␣ ocupa el lugar del espacio, y debajo de cada trozo está su número en el vocabulario. En rojo van los pedazos de letra, dados por sus bytes. El programa que corta el texto se llama tokenizador. Estos son los reales de los modelos, con el tamaño del vocabulario redondeado a miles. “Atracción” es la larga palabra rusa para un sitio turístico.
draw:
  label: "La palabra Strawberry. Usted ve diez letras, el tokenizador la corta en Str, aw y berry, el modelo recibe los números 3504, 1134 y 19772."
  see: "lo que usted ve"
  cut: "lo que corta el tokenizador"
  gets: "lo que recibe el modelo"
  note: "Una misma palabra, tres veces. Al modelo solo le llega la fila de abajo, y en ella ya no hay letras."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Un tokenizador desde cero, primero con tres palabras, luego con cientos de miles de frases"
  - url: /blog/2025/tokenization/
    why: "Breve historia de cómo aprendieron a cortar el texto"
sources:
  - "Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909). ACL."
  - "Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425). NeurIPS."
  - "Rumbelow, J., & Watkins, M. (2023). [SolidGoldMagikarp (plus, prompt generation)](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation). LessWrong."
  - "Land, S., & Bartolo, M. (2024). [Fishing for Magikarp: automatically detecting under-trained tokens in large language models](https://arxiv.org/abs/2405.05417). EMNLP."
near: [byte-pair-encoding, special-tokens, embedding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-token.png
og_image_alt: Qué es un token en IA y cuántas palabras son
last_modified_at: 2026-12-29
---

{% include glossary/token.liquid %}

## Por qué no palabras ni letras

Palabras hay demasiadas. Por grande que sea el diccionario, mañana alguien escribirá “guasapeó” o se equivocará de tecla, y el modelo chocará con una palabra que no conoce.

Letras hay pocas, pero un texto hecho de letras resulta larguísimo, y cada posición de más le cuesta al modelo tiempo y memoria.

Los tokens quedan en medio. La palabra frecuente recibe un número para ella sola, la rara se arma con pedazos. En un sistema así no hay palabras desconocidas, porque en el peor de los casos el texto se deshace en bytes sueltos. El vocabulario lo arma una máquina, casi siempre [con BPE](/glossary/byte-pair-encoding/), pegando lo que suele aparecer junto.

## Un impuesto al idioma

Tomemos una sola frase, la de un gato que se durmió sobre el teclado, y contemos.

```python
from transformers import AutoTokenizer

phrases = ["The cat fell asleep on the keyboard.",
           "Кошка уснула на клавиатуре.",
           "El gato se durmió sobre el teclado."]
for name in ("gpt2", "Xenova/gpt-4", "Xenova/gpt-4o"):
    tokenizer = AutoTokenizer.from_pretrained(name)
    counts = [len(tokenizer.encode(phrase)) for phrase in phrases]
    print(name, len(tokenizer), counts)

berry = tokenizer.encode("Strawberry")
print([tokenizer.decode(k) for k in berry], berry)
```

<pre class="gl-out" markdown="0"><code>gpt2 50257 [8, 29, 14]
Xenova/gpt-4 100263 [8, 17, 12]
Xenova/gpt-4o 200000 [8, 10, 10]
['Str', 'aw', 'berry'] [3504, 1134, 19772]</code></pre>

Las tres primeras líneas indican el nombre del modelo, el tamaño de su vocabulario y, entre corchetes, el número de tokens de la frase en inglés, en ruso y en español. La última muestra cómo corta GPT-4o la palabra Strawberry, y volveremos a ella más abajo. Al gato inglés siempre le bastaron ocho tokens. El español necesitaba catorce en 2019, con GPT-2, y hoy necesita diez. El ruso necesitaba 29, más que caracteres tiene la frase, porque GPT-2 casi no había visto ruso y a veces partía una letra en dos.

La diferencia no tiene nada de académica. Los tokens se pagan, en tokens se mide el [contexto](/glossary/ai-agent/#context), y el modelo escribe de a un token por paso. Aleksandar Petrov y sus colegas revisaron muchos idiomas y hallaron pares en los que el mismo texto era quince veces más largo.

## Por qué no sabe contar letras

Pregúntele a un modelo cuántas erres hay en *strawberry*. Durante mucho tiempo varios contestaban muy seguros que dos.

{% include glossary/token-strawberry.liquid %}

El modelo ve tres números, 3504, 1134 y 19772. No hay letras en ellos, como no las hay en su número de teléfono. Y si la palabra está en medio de una frase, GPT-4o recibe un solo número, 101830. Para responder tiene que acordarse de cómo se escribe la palabra, cuando a nosotros nos basta con mirar.

A la aritmética le pasa algo parecido. Hubo modelos que respondían que 9.11 es mayor que 9.9. El modelo recibe 9.11 como tres tokens, “9”, “.” y “11”, y 9.9 como “9”, “.” y “9”. Once es mayor que nueve, y de ahí puede venir el error.

## Cuántos tokens hay en un texto

| | Más o menos |
|---|---|
| Inglés | cuatro caracteres por token, 750 palabras por cada mil tokens |
| Español | un poco más que en inglés en los vocabularios nuevos, una vez y media en los viejos |
| Ruso | un poco más en los nuevos, dos o tres veces más en los viejos |
| Código | las sangrías y los paréntesis también cuentan |

Es un cálculo a ojo. El número exacto solo lo sabe el tokenizador de cada modelo, porque cada uno tiene su propio vocabulario y la misma frase ocupa un número distinto de tokens en cada modelo.

## Un token que el modelo no aprendió

Con el número 43453 vive en el vocabulario de GPT-2 un tal SolidGoldMagikarp. Es el nombre de un usuario de Reddit que allí contaba hasta el infinito junto con otros entusiastas. Sus mensajes entraron en los textos con que se armó el vocabulario y, al parecer, casi no entraron en los del entrenamiento. El número existe, y el modelo nunca supo qué significa. En 2023 Jessica Rumbelow y Matthew Watkins pidieron a los modelos que repitieran ese nombre, y ellos se escabullían, insultaban o decían otra palabra. Desde entonces hay quien busca esos tokens a propósito.
