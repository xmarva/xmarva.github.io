---
layout: term
permalink: /es/glossary/linear-attention/
term: linear-attention
title: "Atención lineal"
aka: "Linear attention, transformers lineales"
seo_title: "Linear attention, cómo funciona la atención lineal"
seo_description: "Cómo mover unos paréntesis hace la atención cientos de veces más barata, por qué su memoria es de tamaño fijo y cuántos datos caben en ella. Con código."
answer: "La atención lineal reúne todo lo leído en una sola tabla de tamaño fijo. Por eso cada palabra nueva exige el mismo tiempo, y el tiempo para todo el texto crece en proporción a su longitud, es decir, de forma lineal. El inconveniente es que el espacio de la tabla es limitado, y cuando hay demasiada información el modelo empieza a confundirla."
draw:
  label: "Cuántos de los pares guardados devuelve bien una memoria de 64 por 64 números. Todos con 16 y con 64 pares, el 75% con 256 y el 9% con 1024."
  rows:
    - { name: "16 pares", width: 100, text: "100%" }
    - { name: "64 pares", width: 100, text: "100%" }
    - { name: "256 pares", width: 75, text: "75%" }
    - { name: "1024 pares", width: 9, text: "9%" }
  note: "El modelo guarda cada palabra como un par. La clave ayuda a encontrarla, y el valor es lo que transmite. Guardamos esos pares en una tabla de 64 × 64 números y después pedimos cada valor por su clave. Las barras muestran cuántos valores volvieron correctos. Cuantos más pares hay en la tabla, más cuesta distinguirlos."
lessons:
  - url: /blog/2026/hybrid-attention/
    why: "De la atención lineal a Qwen3-Next y Kimi Linear, con experimentos"
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, otra capa con una memoria de tamaño constante"
sources:
  - "Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive transformers with linear attention](https://arxiv.org/abs/2006.16236). ICML."
  - "Schlag, I., Irie, K., & Schmidhuber, J. (2021). [Linear transformers are secretly fast weight programmers](https://arxiv.org/abs/2102.11174). ICML."
  - "Yang, S., Kautz, J., & Hatamizadeh, A. (2025). [Gated delta networks: improving Mamba2 with delta rule](https://arxiv.org/abs/2412.06464). ICLR."
  - "Choromanski, K., Likhosherstov, V., Dohan, D., et al. (2021). [Rethinking attention with Performers](https://arxiv.org/abs/2009.14794). ICLR."
near: [hybrid-attention, mamba, softmax, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-linear-attention.png
og_image_alt: "Linear attention, cómo funciona la atención lineal"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Mover los paréntesis

El resultado de una multiplicación no depende de dónde estén los paréntesis. Con tablas de números también es así, pero la cantidad de trabajo puede ser cientos de veces distinta.

$$(QK^\top)\,V = Q\,(K^\top V)$$

$$Q$$, $$K$$ y $$V$$ son tablas con [la consulta, la clave y el valor](/glossary/query-key-value/) de cada palabra. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas. A la izquierda se compara primero cada palabra con todas las demás. Para 16 000 palabras resulta una tabla de 256 millones de celdas. A la derecha se calcula primero una tabla pequeña, cuyo tamaño depende solo de cuántos números tienen la clave y el valor. Si tienen 64 cada uno, son 4096 celdas para un texto de cualquier longitud.

```python
import time
import torch

torch.manual_seed(0)
n, d = 16_000, 64
q, k, v = (torch.rand(n, d, dtype=torch.float64) for _ in range(3))    # features, all positive

start = time.time()
slow = (q @ k.T) @ v                           # a table of 16,000 × 16,000 first
middle = time.time()
fast = q @ (k.T @ v)                           # a table of 64 × 64 first
print(f"{middle - start:.2f} s and {time.time() - middle:.4f} s")
print("same answer:", torch.allclose(slow, fast))
```

<pre class="gl-out" markdown="0"><code>1.42 s and 0.0058 s
same answer: True</code></pre>

El primer número es el tiempo con los paréntesis de la izquierda; el segundo, con los de la derecha. La respuesta es la misma, y el cálculo tardó unas 250 veces menos.

En la [atención](/glossary/self-attention/) común, con la que cada palabra reúne información sobre las demás, no se puede hacer, porque entre $$QK^\top$$ y $$V$$ está [softmax](/glossary/softmax/). En 2020 Angelos Katharopoulos y sus colegas lo reemplazaron por una función simple $$\phi$$, que hace positivos todos los números. Se aplica por separado a las consultas y a las claves. Después de eso los paréntesis se pueden mover.

## Una memoria de tamaño constante

La tabla pequeña se puede ir formando palabra por palabra. Llamémosla $$S$$. Por cada palabra nueva se le suma el producto de su clave y su valor.

$$S_t = S_{t-1} + \phi(k_t)\,v_t^\top$$

Aquí $$k_t$$ y $$v_t$$ son la clave y el valor de la palabra número $$t$$, y $$S_t$$ es la tabla después de esa palabra. Para encontrar algo en esa memoria, la consulta se multiplica por $$S$$. No hace falta guardar por separado las palabras anteriores, y un libro entero ocupa lo mismo que una sola frase.

Pero el espacio de $$S$$ tampoco aumenta. Es como un cuaderno de una sola página, donde las anotaciones nuevas se escriben encima de las viejas. Comprobemos cuántos pares se pueden distinguir todavía.

```python
import torch
from torch.nn.functional import normalize

torch.manual_seed(0)
def recall(pairs, d=64, tries=20):
    right = 0
    for _ in range(tries):
        keys, values = (normalize(torch.randn(pairs, d), dim=1) for _ in range(2))
        memory = keys.T @ values                             # every pair in one 64 × 64 matrix
        answers = (keys @ memory) @ values.T                 # ask for each key again
        right += (answers.argmax(1) == torch.arange(pairs)).float().mean().item()
    return right / tries

for pairs in (16, 64, 256, 1024):
    print(pairs, f"{recall(pairs):.0%}")
```

<pre class="gl-out" markdown="0"><code>16 100%
64 100%
256 75%
1024 9%</code></pre>

Cada línea indica el número de pares y la proporción de valores que volvieron correctos. Hasta 64 pares no hay errores. Con 256 falla una respuesta de cada cuatro, y con 1024 solo el 9% es correcto. La atención común los encontraría todos, porque guarda cada par por separado. Lo paga con memoria, que crece junto con el texto.

## Cómo se mejora la memoria

Una forma es reemplazar las anotaciones viejas. Antes de escribir un valor nuevo, la capa mira qué hay guardado bajo esa clave y suma solo la diferencia. Así el valor nuevo ocupa el lugar del anterior. De ese modo funciona DeltaNet, un tipo de atención lineal.

Otra forma es debilitar un poco en cada paso las anotaciones viejas para dejar lugar a las nuevas. Gated DeltaNet hace las dos cosas, y se usa en el modelo de lenguaje Qwen3-Next.

La tercera es dejar en el modelo unas pocas capas de atención común, que lo recuerdan todo con exactitud. Eso se llama [atención híbrida](/glossary/hybrid-attention/).

## En qué se diferencia de métodos parecidos

[FlashAttention](/glossary/flash-attention/) también ahorra memoria, pero calcula la atención común y compara cada palabra con todas las demás. [La ventana deslizante](/glossary/sliding-window-attention/) recuerda con exactitud las últimas palabras y no ve en absoluto las anteriores. La atención lineal conserva algo de todo el texto, pero de forma aproximada. [Mamba](/blog/2026/transformer-architectures-10-mamba/#3-selectivity) se le parece. También tiene una memoria de tamaño constante, organizada de otra manera.
