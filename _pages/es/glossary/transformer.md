---
layout: term
permalink: /es/glossary/transformer/
term: transformer
title: Transformer
aka: Arquitectura transformer, la T de GPT
seo_title: "Qué es un transformer, y qué piensa GPT-2 en cada capa"
seo_description: "Cómo funciona un transformer, de qué se compone un bloque y qué piensa GPT-2 después de cada capa. Imagen interactiva, un bloque en PyTorch y algo de historia."
answer: Un transformer es una red neuronal hecha de bloques iguales, apilados uno sobre otro. En cada bloque las palabras primero intercambian información entre sí y luego cada una se procesa por separado. Así están hechos GPT, Llama, Qwen y casi todo lo que hoy escribe y traduce.
play:
  names: [Torre, Mañana, Opuesto]
  block: Bloque
  says:
    - - { from: 1, text: "Por ahora, pura gramática. Después de “of” suele venir “the”, y ahí lo pone." }
      - { from: 6, text: "Asoma la geografía. Inglaterra, Roma, Londres, y París sigue sin aparecer." }
      - { from: 10, text: "Londres va adelante, con París pisándole los talones." }
      - { from: 11, text: "París le gana a Londres por un pelo y ya no cede hasta el final." }
    - - { from: 1, text: "Del desayuno, ni noticia. Solo la costumbre de poner artículos." }
      - { from: 5, text: "Llegan los adjetivos. Seco, ligero, blanco, como si eligieran un vino." }
      - { from: 6, text: "Por fin las bebidas, y primero sirven el té." }
      - { from: 8, text: "El café rebasa al té y ya no suelta la delantera." }
    - - { from: 1, text: "El modelo gana tiempo con palabras que caben en cualquier parte." }
      - { from: 9, text: "Por fin entendió la pregunta. “Cold” y “cooler” van cabeza a cabeza." }
      - { from: 11, text: "Frío, decidido. Aunque en el último bloque le entran dudas." }
  note: Las cinco palabras siguientes más probables si uno detiene a GPT-2 a medio camino y le pregunta qué piensa. Después de cada uno de los doce bloques, el vector de la última palabra se convirtió directamente en las probabilidades de la palabra siguiente. Los números son reales.
draw:
  label: "Un bloque de un transformer. Las palabras pasan por la atención y luego por una red feed-forward, y junto a cada una hay un desvío que la rodea."
  words: palabras
  vectors: vectores
  attention: atención
  together: todas juntas
  network: red
  alone: cada una sola
  next: palabra
  word: siguiente
  times: y así 12 veces
  note: Un bloque. La línea punteada es el desvío, por donde la palabra sigue tal como llegó. La atención y la red solo le agregan algo.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Todas las piezas, una por una, y al final un traductor armado con sus propias manos"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "La GPT-2 verdadera por dentro, con sus pesos y sus doce bloques"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Phuong, M., & Hutter, M. (2022). [Formal algorithms for transformers](https://arxiv.org/abs/2207.09238). arXiv."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
near: [self-attention, feed-forward, residual-connection, positional-encoding, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-transformer.png
og_image_alt: "Qué es un transformer, y qué piensa GPT-2 en cada capa"
last_modified_at: 2026-12-29
---

{% include glossary/transformer.liquid %}

## Qué pasa dentro de un bloque

{% include glossary/transformer-block.liquid %}

La palabra entra al bloque como un vector, una fila de 768 números en el caso de GPT-2. Allí hace dos paradas.

**[La atención](/glossary/self-attention/)** recoge información de las vecinas. El pronombre encuentra su sustantivo, el verbo encuentra al responsable de todo. Es el único lugar del transformer donde las palabras se enteran unas de otras.

**La red feed-forward** trabaja con cada palabra por separado. Ensancha el vector cuatro veces, lo pasa por una [función de activación](/glossary/activation-functions/) y lo vuelve a comprimir. Aquí vive casi la mitad de los pesos de GPT-2 y, por lo visto, buena parte de lo que sabe del mundo.

Ninguna de las dos reemplaza el vector. Cada una le suma una corrección. Por eso una “taza” sigue siendo taza después del bloque doce, solo que por el camino se fue llenando de detalles: de mañana, con algo caliente, lo más seguro que café.

## El bloque completo

Aquí está entero, en unas veinte líneas. Para comprobar que no falta nada, le ponemos los pesos del primer bloque de GPT-2 y comparamos las respuestas.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

class Block(nn.Module):
    def __init__(self, width=768, heads=12):
        super().__init__()
        self.heads = heads
        self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.wide = nn.Linear(width, 4 * width)
        self.back = nn.Linear(4 * width, width)

    def attention(self, x):                 # the words look at each other
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(0, 1)
                   for part in self.qkv(x).chunk(3, -1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(mixed.transpose(0, 1).flatten(-2))

    def network(self, x):                   # each one thinks alone
        return self.back(F.gelu(self.wide(x), approximate="tanh"))

    def forward(self, x):                   # both only add to the word
        x = x + self.attention(self.ln_1(x))
        return x + self.network(self.ln_2(x))

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").transformer
theirs, ours = gpt2.h[0], Block()
pairs = [(ours.ln_1, theirs.ln_1), (ours.ln_2, theirs.ln_2),
         (ours.qkv, theirs.attn.c_attn), (ours.out, theirs.attn.c_proj),
         (ours.wide, theirs.mlp.c_fc), (ours.back, theirs.mlp.c_proj)]
for mine, other in pairs:                   # GPT-2 stores its weight matrices transposed
    mine.weight.data = other.weight.data.t().contiguous()
    mine.bias.data = other.bias.data

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Every morning I drink a cup of"
ids = tokenizer(text, return_tensors="pt").input_ids[0]
with torch.no_grad():
    x = gpt2.wte(ids) + gpt2.wpe(torch.arange(len(ids)))
    a, b = ours(x), theirs(x[None])[0].squeeze(0)
apart = (a - b).abs().max()
print(f"numbers up to {a.abs().max():.0f}, apart by {apart:.0e}")
print(f"weights in a block: {sum(p.numel() for p in ours.parameters()):,}")
```

<pre class="gl-out" markdown="0"><code>numbers up to 83, apart by 8e-06
weights in a block: 7,087,872</code></pre>

Nuestro bloque se comparó con el original. Los números de la respuesta llegan a 83, y las dos respuestas difieren, cuando mucho, en ocho millonésimas. Un bloque tiene algo más de siete millones de pesos.

Doce bloques como este, a la entrada una tabla de [embeddings](/glossary/embedding/) con un vector para cada token y cada posición, un [softmax](/glossary/softmax/) a la salida, y eso es GPT-2.

## Adónde se van los pesos

| Parte de GPT-2 | Pesos, millones | Proporción |
|---|---|---|
| Redes feed-forward | 56,7 | 46% |
| Vectores de los tokens | 38,6 | 31% |
| Atención | 28,3 | 23% |
| Vectores de las posiciones | 0,8 | 1% |

La arquitectura se hizo famosa por la atención y gasta la mayor parte de sus pesos en las capas modestas de al lado. En los modelos grandes la diferencia es aún mayor, y por eso son estas capas las que se dividen en varias redes más pequeñas, llamadas [expertos](/blog/2026/mixture-of-experts/).

## Por qué les ganó a todos

Antes de 2017 los textos los leían redes recurrentes, palabra por palabra, de izquierda a derecha. Al llegar al final de una frase larga, el principio ya se había desvanecido, y la tarjeta gráfica, hecha para hacer mil cosas a la vez, se aburría.

El transformer toma el texto entero de una vez. En el camino pierde el orden de las palabras, y hay que devolvérselo [con una pista aparte](/glossary/positional-encoding/). A cambio, cada palabra puede mirar directamente a cualquier otra y todo se calcula en paralelo. El modelo base de “Attention is all you need”, el artículo que presentó el transformer en 2017, aprendió a traducir en doce horas con ocho tarjetas gráficas, el grande en tres días y medio. Para la época era una velocidad casi indecente.

## Tres familias

| | Qué ve una palabra | A qué se dedica | Ejemplos |
|---|---|---|---|
| Codificador | todo el texto | entiende y busca | BERT |
| Decodificador | solo lo que está a la izquierda | escribe | GPT, Llama |
| Codificador y decodificador | todo el original, y de su propio texto solo lo que está a la izquierda | traduce, resume | T5, Whisper |
