---
layout: term
permalink: /es/glossary/rmsnorm/
term: rmsnorm
title: "RMSNorm"
aka: "Root mean square normalization"
seo_title: "RMSNorm, una LayerNorm más sencilla en Llama y Qwen"
seo_description: "En qué se distingue RMSNorm de LayerNorm, por qué un modelo puede no restar la media, qué pasa en 16 bits y una prueba con GPT-2 y código."
answer: "RMSNorm lleva una lista de números de una red neuronal a un tamaño estándar. Cada número se divide entre un mismo valor, que muestra lo grandes que son los números de la lista. Sin esto, los números crecen de una capa a otra hasta que el cálculo falla. LayerNorm, el método anterior, además les resta antes la media. RMSNorm se salta ese paso, así que se calcula más rápido, y la calidad del modelo queda más o menos igual. La usan los modelos de lenguaje Llama, Qwen, Mistral y DeepSeek."
draw:
  label: "La lista 2, 4, 6, 8. Con RMSNorm queda en 0,37, 0,73, 1,10, 1,46. Con LayerNorm queda en menos 1,34, menos 0,45, 0,45, 1,34."
  cells:
    - { name: "lista", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "RMSNorm", cells: ["+0,37", "+0,73", "+1,10", "+1,46"] }
    - { name: "LayerNorm", cells: ["-−1,34", "-−0,45", "-0,45", "-1,34"] }
  note: "Una lista de números después de RMSNorm y después de LayerNorm. RMSNorm solo hizo los números más pequeños, y el último sigue siendo cuatro veces el primero. LayerNorm además los desplazó para que su media fuera cero."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "RMSNorm en código y su lugar en Llama"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Qué normalización usan los modelos pequeños de hoy"
sources:
  - "Zhang, B., & Sennrich, R. (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). NeurIPS."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [layernorm, swiglu, number-formats, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-rmsnorm.png
og_image_alt: "RMSNorm, una LayerNorm más sencilla en Llama y Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}$$

Aquí $$x$$ es una lista de $$d$$ números, por ejemplo el vector que describe un token. Debajo de la línea está su media cuadrática, en inglés *root mean square*, de ahí las letras RMS. Cada número se eleva al cuadrado, se saca la media de los cuadrados y después su raíz. Así se obtiene el tamaño habitual de los números, sin tener en cuenta el signo. El número diminuto $$\epsilon$$ sirve para no dividir nunca entre cero.

La letra $$\gamma$$ es una lista de números aprendidos, uno por cada número de $$x$$. Con ella el modelo elige la escala que necesita. El signo $$\odot$$ indica que las listas se multiplican número a número.

```python
import torch
from torch import nn

def rms_norm(x, scale, eps=1e-6):
    size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)
    return scale * x / size

show = lambda v: [round(n, 2) for n in v.tolist()]
for x in (torch.tensor([2., 4., 6., 8.]), torch.tensor([3., -5., 4., -2.])):
    print("vector   ", show(x))
    print("RMSNorm  ", show(rms_norm(x, torch.ones(4))))
    print("PyTorch  ", show(nn.RMSNorm(4, eps=1e-6)(x)))
    print("LayerNorm", show(nn.LayerNorm(4)(x)))
```

<pre class="gl-out" markdown="0"><code>vector    [2.0, 4.0, 6.0, 8.0]
RMSNorm   [0.37, 0.73, 1.1, 1.46]
PyTorch   [0.37, 0.73, 1.1, 1.46]
LayerNorm [-1.34, -0.45, 0.45, 1.34]
vector    [3.0, -5.0, 4.0, -2.0]
RMSNorm   [0.82, -1.36, 1.09, -0.54]
PyTorch   [0.82, -1.36, 1.09, -0.54]
LayerNorm [0.82, -1.36, 1.09, -0.54]</code></pre>

Nuestra función da lo mismo que la de PyTorch. Con la primera lista, RMSNorm y [LayerNorm](/glossary/layernorm/) dan resultados distintos. La media de la segunda lista es cero, no hay nada que restar y los resultados son iguales.

## Por qué se puede dejar la media como está

RMSNorm la propusieron en 2019 Biao Zhang y Rico Sennrich. Supusieron que LayerNorm ayuda porque controla el tamaño de los números, y que restar la media no hace falta.

Comprobémoslo con el modelo de lenguaje GPT-2. Se entrenó con LayerNorm. Dejaremos de restar la media, sin entrenar nada más.

```python
import torch
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

means = []

class NoMean(nn.Module):  # LayerNorm that no longer subtracts the mean
    def __init__(self, old):
        super().__init__()
        self.old = old

    def forward(self, x):
        means.append((x.mean(dim=-1).abs() / x.std(dim=-1)).median().item())
        size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        return self.old.weight * x / size + self.old.bias

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)
body = gpt2.transformer
with torch.no_grad():
    print(f"LayerNorm      error {gpt2(ids, labels=ids).loss:.2f}")
    for layer in body.h:
        layer.ln_1, layer.ln_2 = NoMean(layer.ln_1), NoMean(layer.ln_2)
    body.ln_f = NoMean(body.ln_f)
    print(f"without mean   error {gpt2(ids, labels=ids).loss:.2f}")
print(f"the mean is {min(means):.3f} to {max(means):.3f} of the spread")
```

<pre class="gl-out" markdown="0"><code>LayerNorm      error 3.05
without mean   error 3.18
the mean is 0.010 to 0.023 of the spread</code></pre>

El error muestra cuánto se equivoca el modelo al predecir el token siguiente en un texto largo. Creció de 3,05 a 3,18, así que el modelo funciona casi como antes. Para comparar, si a este modelo se le cambia la [función de activación](/glossary/gelu/), el error con el mismo texto pasa de 5.

La última línea explica por qué. En los vectores de GPT-2 la media es solo un 1 o un 2% de la dispersión, es decir, de lo que los números suelen alejarse de su media. Está tan cerca de cero que restarla cambia poco.

La pequeña pérdida se debe a que los pesos de GPT-2 se ajustaron a LayerNorm. Un modelo entrenado con RMSNorm desde el principio ajusta sus pesos a ella. En 2021 Sharan Narang y sus colegas probaron decenas de cambios del transformer, y RMSNorm estuvo entre los pocos que mejoraron los resultados. Además, el entrenamiento fue más rápido.

Los autores de RMSNorm midieron también el ahorro de tiempo. Con ella un transformer de traducción se entrenó cerca de un 7% más rápido.

## Los cuadrados no caben en 16 bits

Para ahorrar memoria, los modelos suelen reservar 16 bits para cada número, es decir, 16 ceros y unos. Cuantos menos bits, menor es el número más grande que se puede escribir. En uno de esos [formatos](/glossary/number-formats/), float16, es 65 504. RMSNorm eleva los números al cuadrado, y el cuadrado de 300 ya es 90 000.

```python
import torch

x = torch.tensor([300., -200., 100., 50.])
print("16 bits", (x.half() ** 2).mean().sqrt().item())
print("32 bits", round((x ** 2).mean().sqrt().item(), 1))
```

<pre class="gl-out" markdown="0"><code>16 bits inf
32 bits 188.7</code></pre>

En 16 bits sale `inf`, infinito, y en 32 bits el resultado es correcto. Por eso en los modelos publicados los números se pasan a 32 bits para RMSNorm y después se devuelven a 16. Haga lo mismo si la escribe usted.

## Dónde se usa

RMSNorm está en Llama, Qwen, Mistral y DeepSeek. Se reconoce por el archivo de ajustes del modelo, `config.json`, que tiene una línea `rms_norm_eps`. En ella está la $$\epsilon$$ de la fórmula. PyTorch tiene una función lista, `nn.RMSNorm`.
