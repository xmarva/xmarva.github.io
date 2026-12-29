---
layout: term
permalink: /es/glossary/muon/
term: muon
title: Muon
aka: Muon optimizer, MomentUm Orthogonalized by Newton–Schulz
seo_title: Optimizador Muon, en qué se distingue de AdamW
seo_description: "Cómo Muon iguala las direcciones del gradiente y por qué lo usan en lugar de AdamW. Un gradiente real de GPT-2 en ocho pasos y código en PyTorch."
answer: Muon es un optimizador, es decir, una regla con la que se cambian los pesos del modelo durante el entrenamiento. La corrección de una matriz grande de pesos se puede descomponer en cientos de direcciones, y casi toda su fuerza suele recaer en unas pocas. Antes de cada paso del entrenamiento, Muon iguala la fuerza de las direcciones, y el modelo aprende por todas a la vez.
play:
  loud: direcciones fuertes
  quiet: débiles
  steps: Pasos de igualación
  share: Parte de la fuerza en las diez direcciones más fuertes de 768
  note: La altura de la columna es la fuerza de una dirección, y se muestra una de cada veinticinco. La matriz es real. Es un gradiente de la sexta capa de GPT-2, es decir, la corrección de sus pesos, calculada con un fragmento de un artículo de este blog. El propio Muon repite la igualación cinco veces.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo aprende con Adam el modelo traductor del curso, con pasos que al principio crecen"
sources:
  - "Jordan, K. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)."
  - "Liu, J., Su, J., Yao, X., et al. (2025). [Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982). arXiv."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv."
near: [adam, svd, gradient-descent, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-muon.png
og_image_alt: Optimizador Muon, en qué se distingue de AdamW
last_modified_at: 2026-12-29
---

{% include glossary/muon.liquid %}

## La fórmula

$$X \leftarrow a\,X - b\,X X^{\top} X + c\,(X X^{\top})^2 X$$

Aquí $$a = 3{,}4445$$, $$b = 4{,}7750$$ y $$c = 2{,}0315$$. El signo ⊤ significa que las filas de la tabla se convirtieron en columnas. $$X$$ es la matriz de la corrección dividida por su longitud, es decir, por la raíz de la suma de los cuadrados de todos sus números. Si la fórmula se aplica varias veces seguidas, las direcciones fuertes casi no cambian y las débiles crecen hasta casi alcanzarlas. Las fuerzas quedan iguales solo de forma aproximada, y con eso basta. En la fórmula solo hay multiplicaciones de matrices, y una GPU las hace rápido.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(open("article.txt").read(), return_tensors="pt").input_ids[:, :512]
model(ids, labels=ids).loss.backward()
G = model.transformer.h[5].attn.c_proj.weight.grad            # 768 x 768

def orthogonalize(G, steps=5):
    X = G / G.norm()
    for _ in range(steps):
        X = 3.4445 * X - 4.7750 * X @ X.T @ X + 2.0315 * X @ X.T @ X @ X.T @ X
    return X

for name, M in (("gradient", G), ("after five steps", orthogonalize(G))):
    s = torch.linalg.svdvals(M) ** 2
    print(f"{name}: the ten strongest directions hold {s[:10].sum() / s.sum():.1%}")
```

<pre class="gl-out" markdown="0"><code>gradient: the ten strongest directions hold 87.0%
after five steps: the ten strongest directions hold 4.1%</code></pre>

El gradiente se apoyaba casi por completo en diez direcciones de 768. Después de cinco pasos les queda el 4,1%.

## AdamW {#adamw}

Adam es el optimizador más habitual. De cada peso guarda dos números sobre cómo ha cambiado antes. Los pesos que cambiaron poco los mueve más. AdamW además acerca un poco todos los pesos a cero en cada paso. Esa reducción la calcula aparte de la corrección que da el gradiente. Sigue siendo la opción por defecto casi en todas partes.

| | AdamW | Muon |
|---|---|---|
| Qué mira | cada peso por separado | la matriz entera |
| Cuántos números guarda de cada peso | dos | uno |
| Qué entrena | todo | las matrices dentro de las capas |

Los [embeddings](/glossary/embedding/), las capas de normalización y la capa de salida suelen entrenarse con AdamW, y las matrices de dentro de las capas, con Muon. Así los dos optimizadores trabajan en un mismo modelo.

## Quién entrena con él

Keller Jordan describió Muon en diciembre de 2024, cuando batía récords de velocidad en el entrenamiento de un GPT pequeño. En febrero de 2025 la empresa Moonshot mostró que también sirve para modelos grandes y que gasta cerca de la mitad del cómputo de AdamW. Después se entrenó así Kimi K2, con un billón de parámetros.
