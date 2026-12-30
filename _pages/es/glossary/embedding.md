---
layout: term
permalink: /es/glossary/embedding/
term: embedding
title: Embedding
aka: Word embedding, representación vectorial, vector de palabra
seo_title: "Qué es un embedding, con un mapa de palabras de GPT-2"
seo_description: "Qué es un embedding, cómo se mide la cercanía entre palabras y si es cierto que rey menos hombre más mujer da reina. Un mapa de palabras de GPT-2 para explorar."
answer: Un embedding es el lugar de una palabra en un mapa del significado, escrito como una fila de números. Las palabras que viven en frases parecidas quedan cerca. Nadie las puso ahí. El modelo las acomodó solo, mientras aprendía a predecir la palabra siguiente.
play:
  near: Lo más cercano a la palabra
  note: 54 palabras del vocabulario de GPT-2. Presione una y saldrán líneas hacia las cinco más cercanas. El mapa es plano y en el modelo cada palabra tiene 768 coordenadas, así que a veces una línea pasa de largo junto a una vecina y va hasta otra más lejana. La cercanía se calcula con los 768 números, y uno sería una coincidencia perfecta.
draw:
  label: "Siete países y sus capitales en el mapa de GPT-2. Las flechas del país a la capital corren casi paralelas."
  note: "Siete países y sus capitales, vectores de GPT-2. A partir de los 768 números se calcularon los dos en los que más se diferencian estas palabras. Nadie le enseñó geografía, y aun así las flechas apuntan hacia el mismo lado."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La tabla de embeddings en su sitio, a la entrada del transformer"
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo se buscan artículos con embeddings, y en qué superan a las palabras"
sources:
  - "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). [Efficient estimation of word representations in vector space](https://arxiv.org/abs/1301.3781). arXiv."
  - "Mikolov, T., Yih, W., & Zweig, G. (2013). [Linguistic regularities in continuous space word representations](https://aclanthology.org/N13-1090/). NAACL."
  - "Nissim, M., van Noord, R., & van der Goot, R. (2020). [Fair is better than sensational: man is to doctor as woman is to doctor](https://arxiv.org/abs/1905.09866). *Computational Linguistics*, 46(2), 487–497."
  - "Firth, J. R. (1957). A synopsis of linguistic theory, 1930–1955. *Studies in Linguistic Analysis*, 1–32."
near: [token, cosine-similarity, bi-encoder, hnsw, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-embedding.png
og_image_alt: "Qué es un embedding, con un mapa de palabras de GPT-2"
last_modified_at: 2026-12-29
---

{% include glossary/embedding.liquid %}

## Cómo un número adquiere sentido

Con la palabra “café” un modelo no puede hacer nada. Necesita números, así que a cada token, una palabra o un trozo de palabra, se le asigna una fila, de 768 en GPT-2. Antes del entrenamiento son números al azar, y el café está tan a gusto junto al lunes como junto al té.

Después el modelo lee. Cada vez que falla en la palabra siguiente, las filas se mueven un poco. El café y el té aparecen en las mismas frases: se toman, se preparan, se derraman sobre el teclado. Por eso los empujan hacia el mismo lado, y al cabo de cuarenta gigabytes de texto son vecinos.

El lingüista John Firth lo dijo en 1957, cuando nadie soñaba con estas redes: a una palabra se la conoce por las compañías que frecuenta.

## Cómo se mide la cercanía

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

Aquí $$a$$ y $$b$$ son los vectores de dos palabras. El coseno del ángulo entre ellos depende solo de la dirección. La misma dirección da uno, la perpendicular da cero. La longitud del vector no entra en la cuenta, porque a menudo solo dice qué tan común es la palabra.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
table = model.transformer.wte.weight.detach()
print(table.shape)
table = table - table.mean(0)           # take away what all words share
table = table / table.norm(dim=1, keepdim=True)
vector = lambda word: table[tokenizer.encode(" " + word)[0]]

def near(arrow, n=4):
    scores, ids = (table @ (arrow / arrow.norm())).topk(n)
    return [f"{tokenizer.decode(k).strip()} {s:.2f}"
            for s, k in zip(scores, ids)]

print(near(vector("coffee")))
print(near(vector("king") - vector("man") + vector("woman")))
print(near(vector("Berlin") - vector("Germany") + vector("Russia")))
```

<pre class="gl-out" markdown="0"><code>torch.Size([50257, 768])
['coffee 1.00', 'Coffee 0.70', 'espresso 0.53', 'tea 0.52']
['king 0.69', 'queen 0.62', 'Queen 0.49', 'princess 0.48']
['Moscow 0.71', 'Russia 0.65', 'Berlin 0.58', 'Russian 0.57']</code></pre>

## Rey, hombre, mujer

El truco más famoso de los embeddings consiste en tomar al rey, restarle el hombre, sumarle la mujer y obtener a la reina. Mire la última línea de la salida. Lo más cercano a la respuesta sigue siendo el rey, y la reina queda segunda.

Casi siempre es así. En los artículos y en los programas que trabajan con embeddings se acostumbra quitar de la respuesta, sin decirlo, las palabras de la pregunta, y entonces la reina queda en primer lugar. Berlín menos Alemania más Rusia da Moscú sin favores de nadie. En estos números sí hay una dirección que significa “capital”. Solo que el truco suele mostrarse por su mejor lado.

{% include glossary/embedding-capitals.liquid %}

## Una palabra, dos sentidos

La palabra *bank* tiene una sola fila en la tabla y dos significados, el banco y la orilla del río. Sus vecinas son todas de dinero: *banks*, *banking*, *financial*. Del río no hay rastro, porque en internet se escribe más de créditos.

El contexto la rescata. La tabla está solo a la entrada, y después la [autoatención](/glossary/self-attention/) va mezclando a las vecinas de la frase. En la última capa, un *bank* junto a un *river* ya tiene un vector muy distinto.

## A qué se le hace un embedding

| Qué se codifica | Para qué |
|---|---|
| Un token | la entrada de cualquier modelo de lenguaje |
| Una frase o un párrafo | búsqueda por significado, [RAG](/glossary/rag/), hallar duplicados |
| Una imagen | buscar imágenes por su descripción, como en [CLIP](/blog/2026/transformer-architectures-12-clip/) |
| Una persona o un producto | recomendaciones |

Solo se pueden comparar vectores del mismo modelo. Otro modelo tiene su propio mapa, y ahí el norte puede estar en cualquier parte.
