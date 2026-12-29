---
layout: term
permalink: /es/glossary/scaled-dot-product/
term: scaled-dot-product
title: "Producto escalar escalado"
aka: "Scaled dot-product attention, división entre √d"
seo_title: "Scaled dot-product attention, por qué se divide entre √d"
seo_description: "Por qué la atención divide sus puntuaciones entre la raíz de d. Qué hace softmax sin esa división, una medición, la fórmula y la función de PyTorch."
answer: "El producto escalar indica cuánto se corresponden dos vectores. Cuantos más números tienen los vectores, mayor es el resultado, y con resultados grandes softmax, la función que reparte la atención, la da casi toda a una sola palabra. Por eso la atención los divide entre la raíz de d, donde d es la cantidad de números de un vector."
draw:
  label: "La parte que recibe la mejor de dieciséis claves aleatorias. 43% con vectores de 4 números, 84% con 64, 96% con 1024 y 25% con cualquier longitud después de dividir."
  rows:
    - { name: "4 números", width: 43, text: "43%" }
    - { name: "64 números", width: 84, text: "84%" }
    - { name: "1024 números", width: 96, text: "96%" }
    - { name: "tras dividir", width: 25, text: "25%", rest: true }
  note: "Cuánta atención recibe la mejor de dieciséis claves aleatorias. Las claves son aleatorias, así que ninguna debería destacar. Sin la división, una de ellas recibe de todos modos casi todo, y recibe más cuantos más números tiene el vector. Después de dividir le toca un cuarto, tenga los números que tenga el vector."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "La atención escrita desde cero, con la misma prueba para cinco longitudes"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Cómo se calcula la atención en textos muy largos"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020). [Query-key normalization for transformers](https://arxiv.org/abs/2010.04245). Findings of EMNLP."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
  - "PyTorch. [torch.nn.functional.scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). Documentation."
near: [softmax, query-key-value, self-attention, flash-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-scaled-dot-product.png
og_image_alt: "Scaled dot-product attention, por qué se divide entre √d"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué crecen las puntuaciones

La atención compara [la consulta de una palabra con las claves de las demás](/glossary/query-key-value/). Lo hace con un producto escalar: multiplica por pares los números de los dos vectores y suma los resultados. Esa suma se llama puntuación. Cuanto mayor es, más mira una palabra a la otra.

Cuantos más números hay, más productos se suman y más puede alejarse de cero el resultado. Imagine a un borracho que en cada farol da al azar un paso a la izquierda o a la derecha. Después de 64 pasos estará a unos ocho pasos del comienzo; después de 1024, a unos 32. La distancia crece como la raíz cuadrada del número de pasos. Una suma de productos aleatorios se comporta igual, y de ahí sale la raíz de la fórmula.

Comprobémoslo con consultas y claves aleatorias, que no tienen ningún significado.

```python
import torch

torch.manual_seed(0)
for d in (4, 64, 1024):
    query, keys = torch.randn(2000, 1, d), torch.randn(2000, 16, d)
    scores = (query @ keys.transpose(1, 2)).squeeze(1)      # 2,000 queries, 16 keys each
    top = lambda s: s.softmax(-1).max(-1).values.mean().item()
    print(f"d={d}: spread {scores.std():.1f}, top weight {top(scores):.2f}, "
          f"after division {top(scores / d ** 0.5):.2f}")
```

<pre class="gl-out" markdown="0"><code>d=4: spread 2.0, top weight 0.43, after division 0.24
d=64: spread 8.0, top weight 0.84, after division 0.25
d=1024: spread 32.0, top weight 0.96, after division 0.25</code></pre>

Para cada longitud `d`, el programa muestra la dispersión de las puntuaciones (spread), es decir, cuánto suelen alejarse de cero, la parte que recibe la mejor de dieciséis claves (top weight) y la que recibe después de dividir entre √d (after division). La dispersión es 2, 8 y 32, exactamente √d. Las claves son aleatorias, y esperaríamos que la atención se repartiera más o menos por igual. Pero con 1024 números softmax da el 96% a una de ellas.

Después de dividir, a la mejor clave le toca alrededor de un cuarto. A partes iguales serían un 6% para cada una, pero el programa toma siempre la mejor de las dieciséis, y su parte supera la media. Lo importante es que ya no crece con la cantidad de números.

## Por qué dificulta el entrenamiento

[Softmax](/glossary/softmax/) convierte las puntuaciones en proporciones. Eleva el número *e* a cada puntuación y divide el resultado entre la suma de todas esas potencias. Si una puntuación supera a otra en diez, su proporción es 22 000 veces mayor. Por eso una proporción queda casi en uno, y las demás casi en cero.

Un modelo aprende cambiando un poco sus números en la dirección en que el error disminuye. Cuando una proporción es casi uno, los cambios pequeños en las puntuaciones apenas afectan al resultado, y el modelo no puede saber qué dirección es mejor.

Tomemos puntuaciones aleatorias con la misma dispersión que las de vectores de 1024 números y veamos cómo responde la proporción de una palabra cuando cambian.

```python
import torch

torch.manual_seed(0)
for name, scale in (("raw", 1), ("divided", 1024 ** 0.5)):
    scores = torch.randn(1000, 16) * 1024 ** 0.5 / scale
    scores.requires_grad_()
    scores.softmax(-1)[:, 0].sum().backward()
    print(name, f"{scores.grad.abs().mean():.5f}")
```

<pre class="gl-out" markdown="0"><code>raw 0.00030
divided 0.00698</code></pre>

Estos dos números son el tamaño medio del gradiente, es decir, con qué fuerza reacciona el resultado a cambios pequeños en las puntuaciones. El primero (raw) se obtuvo sin dividir; el segundo (divided), con la división. Al dividir es 23 veces mayor, y el modelo tiene de qué aprender.

## La fórmula

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

$$Q$$, $$K$$ y $$V$$ son las consultas, las claves y los valores de todas las palabras, reunidos en tablas, y $$d_k$$ es la cantidad de números de una consulta. El producto $$QK^\top$$ es una tabla con las puntuaciones de todos los pares de palabras. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas.

En el primer transformer cada [cabeza](/glossary/multi-head-attention/) trabajaba con consultas de 64 números, así que las puntuaciones se dividían entre 8.

## En PyTorch

La función `F.scaled_dot_product_attention(q, k, v)` hace todo el cálculo, incluida la división. También elige un método rápido, como [FlashAttention](/glossary/flash-attention/). Si usted ya dividió las consultas, pase `scale=1`; de lo contrario, PyTorch las dividirá otra vez.

## Cuando la raíz no alcanza

El cálculo con la raíz supone que los números de los vectores se dispersan alrededor de cero más o menos en una unidad. Durante el entrenamiento pueden crecer, y entonces las puntuaciones vuelven a ser demasiado grandes.

Así ocurrió en Google con modelos de imágenes de unos 8000 millones de parámetros. Después de unos miles de pasos de entrenamiento, su error aumentó de golpe. La solución fue igualar las consultas y las claves antes de multiplicarlas, para que sus números tuvieran siempre más o menos el mismo tamaño. Así se pudo entrenar también un modelo de 22 000 millones de parámetros. Esa técnica se llama QK-norm, y también la usan los modelos de lenguaje Qwen3 y Gemma 3.
