---
layout: term
permalink: /es/glossary/adamw/
term: adamw
title: "AdamW"
aka: "Adam con reducción de pesos separada, decoupled weight decay"
seo_title: "AdamW, en qué se diferencia de Adam"
seo_description: "AdamW es Adam con la reducción de pesos hecha aparte, para que todos pierdan la misma proporción. Qué fallaba en Adam, la fórmula y un ejemplo en Python."
answer: "AdamW es una forma de entrenar redes neuronales, una versión ligeramente modificada de Adam, que elige un paso propio para cada peso. Los pesos son los números que la red aprende. En cada paso AdamW reduce además un poquito todos ellos, y los que la red no necesita se acercan a cero. Adam ya podía hacerlo antes, pero los pesos se reducían de forma muy desigual, unos casi hasta cero y otros casi nada. En AdamW todos pierden la misma proporción. Así se entrenaron muchos grandes modelos de lenguaje."
draw:
  label: "Dos pesos que empezaron en 1, después de 5000 pasos. Adam 0,86 y 0,01. AdamW 0,53 y 0,63."
  rows:
    - { name: "Adam, primero", width: 86, text: "0,86", rest: true }
    - { name: "Adam, segundo", width: 1, text: "0,01", rest: true }
    - { name: "AdamW, primero", width: 53, text: "0,53" }
    - { name: "AdamW, segundo", width: 63, text: "0,63" }
  note: "Dos pesos empezaron en 1, y la tarea no les daba motivo para crecer ni para disminuir. La reducción por sí sola los habría llevado a 0,61. Con Adam acabaron muy lejos uno del otro, y con AdamW los dos están cerca de 0,61."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Un GPT pequeño que juega al ajedrez, entrenado con AdamW"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "El paso de Adam en el que se basa este método"
sources:
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [adam, muon, overfitting, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-adamw.png
og_image_alt: "AdamW, en qué se diferencia de Adam"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué es la reducción de pesos

Una red a menudo puede llegar a la misma respuesta con pesos pequeños y con pesos grandes. Los grandes son peligrosos, porque entonces un cambio pequeño en la entrada cambia mucho la respuesta. Por eso, durante el entrenamiento, se tira un poco de todos los pesos hacia cero. En inglés se llama *weight decay*, y en español también se dice «decaimiento de pesos». A los pesos útiles para la tarea el entrenamiento los devuelve a su sitio, y los inútiles se acercan poco a poco a cero. Es una de las formas de combatir el [sobreajuste](/glossary/overfitting/), cuando una red aprende sus ejemplos de memoria y se equivoca con los nuevos.

## Qué fallaba en Adam

Lo habitual era sumar ese tirón hacia cero al gradiente, el número que muestra cómo corregir el peso para la tarea. En el [descenso de gradiente](/glossary/gradient-descent/) simple esto funciona bien.

[Adam](/glossary/adam/) divide cada corrección por su tamaño habitual, para que todos los pesos se muevan a una velocidad parecida. El tirón hacia cero también queda dividido. Si un peso suele recibir gradientes grandes, del tirón no queda casi nada. Si sus gradientes son pequeños, casi toda la corrección consiste en el tirón.

Ilya Loshchilov y Frank Hutter lo observaron en 2017 y propusieron mantener el tirón separado del gradiente.

$$w \leftarrow w - \eta \, \frac{m}{\sqrt{v} + \epsilon} - \eta \lambda w$$

Aquí $$w$$ es el peso, $$m$$ es el promedio de sus gradientes recientes y $$v$$ es el promedio de los cuadrados de estos. El número diminuto $$\epsilon$$ evita dividir por cero. La [tasa de aprendizaje](/glossary/learning-rate/) $$\eta$$ fija el tamaño de todos los pasos. La parte del medio es, pues, el paso normal de Adam.

La última es nueva. En ella $$\lambda$$ (lambda) es la fuerza de la reducción. Ninguna división la toca, así que cada peso pierde la misma proporción.

La letra W del nombre viene de *weight decay*.

## Dos pesos

Tomemos dos pesos iguales a 1. El primero recibe gradientes aleatorios grandes, y el segundo, pequeños. En promedio no tiran ni hacia arriba ni hacia abajo, así que solo la reducción debería cambiar los pesos.

```python
import torch

for name, decay in (("Adam", 0), ("Adam", 0.1), ("AdamW", 0.1)):
    torch.manual_seed(0)
    weights = torch.tensor([1.0, 1.0], requires_grad=True)
    optimizer = getattr(torch.optim, name)([weights], lr=0.001, weight_decay=decay)
    for step in range(5000):
        # gradients that pull nowhere on average, large and small
        weights.grad = torch.randn(2) * torch.tensor([10.0, 0.01])
        optimizer.step()
    first, second = weights.tolist()
    print(f"{name:5} decay {decay:3}   first {first:.2f}   second {second:.2f}")
print(f"the decay alone   1 -> {(1 - 0.001 * 0.1) ** 5000:.2f}")
```

<pre class="gl-out" markdown="0"><code>Adam  decay   0   first 0.91   second 1.02
Adam  decay 0.1   first 0.86   second 0.01
AdamW decay 0.1   first 0.53   second 0.63
the decay alone   1 -&gt; 0.61</code></pre>

*Decay* es la fuerza de la reducción, y *first* y *second* son el primer peso y el segundo. La primera línea es Adam sin reducción. Los gradientes aleatorios por sí solos llevaron los pesos a 0,91 y 1,02. La última línea, *the decay alone*, «solo la reducción», muestra lo que haría ella sola en 5000 pasos. En cada paso un peso pierde 0,001 · 0,1, una diezmilésima parte, así que debería llegar a cerca de 0,61.

En la segunda línea la reducción se añade a Adam a la manera antigua. El primer peso llegó a 0,86, casi igual que sin reducción. Sus gradientes son de unos 10 y el tirón es de 0,1, así que tras la división no queda casi nada de él. El segundo casi llegó a cero, 0,01, porque sus gradientes son de unos 0,01, diez veces menores que el tirón.

Con AdamW los pesos están en 0,53 y 0,63, cerca de lo esperado. La diferencia que queda se debe a los gradientes aleatorios.

## Cómo se usa

En PyTorch se escribe `AdamW` en lugar de `Adam`, y la fuerza de la reducción se indica con `weight_decay`. Si no se indica, es 0,01. GPT-3, un gran modelo de lenguaje de 2020, se entrenó con 0,1.

Por lo general solo se reducen las tablas grandes de pesos. Las listas cortas de números no se tocan, por ejemplo las de la [normalización](/glossary/layernorm/), la operación que lleva los números de la red a una escala común. Son pocos números, y no sirve de nada acercarlos a cero.
