---
layout: term
permalink: /es/glossary/layernorm/
term: layernorm
title: "LayerNorm"
aka: "Layer normalization, normalización de capa"
seo_title: "LayerNorm, qué hace la normalización en un modelo"
seo_description: "Qué hace LayerNorm con los números de un modelo, qué le pasa a GPT-2 sin ella, en qué lugar de la capa está y en qué se distingue de BatchNorm."
answer: "LayerNorm lleva una lista de números de una red neuronal a una forma estándar. Les resta su media y los divide entre su dispersión. Después la media es cero y el tamaño habitual de un número es uno. En un modelo de lenguaje esto se hace en cada capa. Sin ello, los números crecen de una capa a otra hasta que el cálculo falla."
draw:
  label: "Dos listas de números, 2, 4, 6, 8 y 200, 400, 600, 800. Después de LayerNorm las dos quedan en menos 1,34, menos 0,45, 0,45, 1,34."
  cells:
    - { name: "lista", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "100 veces mayor", cells: ["-200", "-400", "-600", "-800"] }
    - { name: "con LayerNorm", cells: ["+−1,34", "+−0,45", "+0,45", "+1,34"] }
  note: "Dos listas, la segunda cien veces mayor que la primera. Después de LayerNorm las dos se convierten en la misma, que está en la fila de abajo."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "LayerNorm en un transformer escrito desde cero"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Normalizar antes del cálculo o después, una comparación"
sources:
  - "Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer normalization](https://arxiv.org/abs/1607.06450). arXiv."
  - "Ioffe, S., & Szegedy, C. (2015). [Batch normalization: accelerating deep network training by reducing internal covariate shift](https://arxiv.org/abs/1502.03167). ICML."
  - "Xiong, R., Yang, Y., He, D., et al. (2020). [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745). ICML."
  - "Zhu, J., Chen, X., He, K., LeCun, Y., & Liu, Z. (2025). [Transformers without normalization](https://arxiv.org/abs/2503.10622). CVPR."
near: [rmsnorm, residual-connection, warmup, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-layernorm.png
og_image_alt: "LayerNorm, qué hace la normalización en un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

Aquí $$x$$ es una lista de números, por ejemplo el vector que describe un token. $$\mu$$ es la media de esos números y $$\sigma^2$$ es su varianza, la media de los cuadrados de la distancia a $$\mu$$. La raíz cuadrada de la varianza es la dispersión, también llamada desviación estándar. Muestra cuánto suelen alejarse los números de su media. El número diminuto $$\epsilon$$ sirve para no dividir nunca entre cero.

Las letras $$\gamma$$ y $$\beta$$ son dos listas de números aprendidos. Después de la normalización, cada número se multiplica por su propia $$\gamma$$ y se desplaza según su propia $$\beta$$, de modo que el modelo puede elegir la escala que le conviene. El signo $$\odot$$ indica que las listas se multiplican número a número.

```python
import torch
from torch import nn

def layer_norm(x, scale, shift, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return scale * (x - mean) / torch.sqrt(variance + eps) + shift

x = torch.tensor([[2., 4., 6., 8.]])
norm = nn.LayerNorm(4)  # at the start the scale is 1 and the shift is 0
show = lambda v: [round(n, 2) for n in v[0].tolist()]
print("by hand  ", show(layer_norm(x, norm.weight, norm.bias)))
print("PyTorch  ", show(norm(x)))
print("100 times", show(norm(100 * x)))
print("plus 50  ", show(norm(x + 50)))
```

<pre class="gl-out" markdown="0"><code>by hand   [-1.34, -0.45, 0.45, 1.34]
PyTorch   [-1.34, -0.45, 0.45, 1.34]
100 times [-1.34, -0.45, 0.45, 1.34]
plus 50   [-1.34, -0.45, 0.45, 1.34]</code></pre>

En las dos primeras líneas nuestra función (*by hand*) da lo mismo que la de PyTorch. En las dos siguientes hicimos todos los números cien veces mayores (*100 times*) o sumamos 50 a cada uno (*plus 50*). El resultado no cambió.

## Qué pasa sin ella

Cada capa de un modelo de lenguaje suma su resultado al vector de un token, y los números del vector crecen poco a poco. Midámoslo en el modelo de lenguaje GPT-2 y luego desactivemos LayerNorm dentro de las capas.

```python
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "Ada Lovelace wrote the first program for a machine never built."
ids = tokenizer(text, return_tensors="pt").input_ids

sizes = []  # the mean size of a number in the last vector, signs ignored
for layer in gpt2.transformer.h:
    layer.register_forward_pre_hook(lambda module, given:
        sizes.append(given[0][0, -1].abs().mean().item()))
with torch.no_grad():
    print("with LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.1f}" for size in sizes])
    sizes.clear()
    for layer in gpt2.transformer.h:
        layer.ln_1 = layer.ln_2 = nn.Identity()  # does nothing
    print("without LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.0e}" for size in sizes])
```

<pre class="gl-out" markdown="0"><code>with LayerNorm
error 4.45
sizes 0.1 0.7 0.7 0.8 0.9 1.0 1.2 1.5 1.8 2.2 2.7 3.5
without LayerNorm
error nan
sizes 8e-02 5e+01 9e+03 7e+06 1e+09 1e+12 8e+13 2e+16 4e+18 nan nan nan</code></pre>

El número *error* muestra cuánto se equivoca el modelo al predecir cada token siguiente. *Sizes* es el tamaño medio de los números, sin tener en cuenta el signo, en el vector del último token antes de cada una de las doce capas.

Con LayerNorm (*with LayerNorm*) los números crecieron de 0,1 a 3,5. LayerNorm los devuelve a la misma escala antes de cada cálculo, así que ese crecimiento no hace daño.

Sin ella (*without LayerNorm*), cada capa recibe números mayores de lo habitual y devuelve otros aún mayores. Antes de la novena capa el tamaño ya es 4e+18, un cuatro con dieciocho ceros. Las multiplicaciones siguientes dan números que ya no caben en la memoria reservada para ellos. En lugar de una respuesta aparece `nan`, *not a number*, «no es un número».

GPT-2 se entrenó con LayerNorm y depende de ella. También se puede entrenar un modelo sin ella si otra cosa contiene los números. En 2025 Jiachen Zhu y sus colegas sustituyeron la normalización por la tangente hiperbólica, una curva sencilla que convierte cualquier número en uno entre −1 y 1, y la calidad no bajó.

## Antes del cálculo o después

Los modelos de lenguaje se basan en el transformer. En el primero, de 2017, LayerNorm estaba después de la suma en la que el resultado de una capa se añade al vector. Esto se llama post-norm. El modelo BERT está hecho igual.

GPT-2 y la mayoría de los modelos posteriores normalizan los números antes del cálculo. Esto se llama pre-norm. En 2020 Ruibin Xiong y sus colegas mostraron qué se gana con ello. Con post-norm, al principio del entrenamiento los pesos solo se pueden cambiar muy poco; si no, el entrenamiento fracasa. Esto se llama [calentamiento](/blog/2026/transformers-from-scratch-05-llama/#first-warm-up). Con pre-norm se puede prescindir de él.

## LayerNorm y BatchNorm

BatchNorm es una normalización más antigua, frecuente en redes para imágenes. Se distinguen en los números de los que se saca la media.

| | LayerNorm | BatchNorm |
|---|---|---|
| Qué se promedia | todos los números de una lista | los números que ocupan el mismo lugar de la lista en todos los ejemplos que se procesan juntos |
| ¿Depende el resultado de los demás ejemplos? | no | sí, en el entrenamiento |
| Cuando el modelo está en uso | funciona como en el entrenamiento | usa medias guardadas del entrenamiento |
| Dónde se encuentra | modelos de lenguaje | redes para imágenes, como ResNet |

Los textos tienen longitudes distintas, y solo unos pocos llegan a los lugares más lejanos. Allí una media de varios ejemplos es poco fiable, así que a los modelos de lenguaje les conviene más una normalización que no necesite otros ejemplos.

Muchos modelos nuevos usan [RMSNorm](/glossary/rmsnorm/), una versión más sencilla que no resta la media.
