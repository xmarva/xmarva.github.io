---
layout: term
permalink: /es/glossary/qlora/
term: qlora
title: "QLoRA"
aka: "Quantized LoRA, ajuste fino en 4 bits"
seo_title: "QLoRA, ajustar un modelo grande en una sola tarjeta"
seo_description: "QLoRA comprime a 4 bits los pesos de un modelo y entrena junto a ellos un pequeño añadido. Cuánta memoria ahorra y cómo son los números de 4 bits."
answer: "QLoRA es una forma de enseñar una tarea nueva a un modelo grande ya terminado con una sola tarjeta gráfica. Los números del propio modelo, sus pesos, se comprimen de los 16 bits habituales a 4, con lo que ocupan cuatro veces menos, y ya no se cambian. A su lado se pone un pequeño añadido con números normales, y solo se entrena ese añadido. Así se ajustó un modelo de 65 000 millones de pesos en una tarjeta con 48 GB de memoria."
draw:
  label: "Memoria para ajustar un modelo de 70 000 millones de pesos. Todos los pesos 847 GB, LoRA 142 GB, QLoRA 38 GB."
  rows:
    - { name: "todos los pesos", width: 100, text: "847 GB", rest: true }
    - { name: "LoRA", width: 17, text: "142 GB", rest: true }
    - { name: "QLoRA", width: 5, text: "38 GB" }
  note: "Cuánta memoria hace falta, más o menos, para seguir entrenando un modelo de 70 000 millones de pesos. En el primer caso se cambian todos, en el segundo solo un pequeño añadido, y en el tercero además se comprime a 4 bits el propio modelo."
lessons:
  - url: /blog/2025/adapters/
    why: "QLoRA junto a otras formas de entrenar solo una pequeña parte de un modelo"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "LoRA, el pequeño añadido que entrena QLoRA"
sources:
  - "Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). NeurIPS."
  - "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
near: [lora, quantization, number-formats, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-qlora.png
og_image_alt: "QLoRA, ajustar un modelo grande en una sola tarjeta"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## En qué se va la memoria

Seguir entrenando un modelo terminado se llama [ajuste fino](/glossary/fine-tuning/). De la forma habitual hacen falta cuatro números por cada peso. Son el propio peso, el gradiente, que muestra cómo corregirlo, y dos promedios que guarda el método de entrenamiento [Adam](/glossary/adam/). Los dos primeros ocupan 2 bytes cada uno, y los promedios, 4, en total 12 bytes por peso.

[LoRA](/glossary/lora/) no toca el modelo y entrena dos tablas estrechas de números junto a algunas de las grandes. Tienen pocos números, así que los gradientes y los promedios casi no ocupan nada. Quedan los pesos del modelo, de 2 bytes cada uno.

QLoRA da un paso más y guarda esos pesos en medio byte, 4 bits. Esta compresión se llama [cuantización](/glossary/quantization/), y de ahí la letra Q del nombre.

```python
for name, billions, layers, width in (("8 billion", 8.03, 32, 4096),
                                      ("70 billion", 70.55, 80, 8192)):
    # LoRA of rank 16 on the four square tables of attention (a rough count)
    lora = layers * 4 * 2 * width * 16 / 1e9
    full = billions * (2 + 2 + 8)            # weights, gradients, two averages of Adam
    adapter = billions * 2 + lora * 16       # frozen weights, everything for LoRA
    squeezed = billions * 4.127 / 8 + lora * 16
    print(f"{name:10}  all weights {full:4.0f} GB   LoRA {adapter:4.0f} GB",
          f"  QLoRA {squeezed:3.0f} GB")
```

<pre class="gl-out" markdown="0"><code>8 billion   all weights   96 GB   LoRA   16 GB   QLoRA   4 GB
70 billion  all weights  847 GB   LoRA  142 GB   QLoRA  38 GB</code></pre>

En cada línea están el tamaño del modelo (*8 billion* son 8000 millones de pesos) y la memoria en gigabytes de las tres formas, cambiando todos los pesos (*all weights*), con LoRA y con QLoRA. Para un modelo de 70 000 millones de pesos son 38 GB en lugar de 847. Es un cálculo aproximado. También ocupan memoria los números que se obtienen al recorrer la red, y aquí no están incluidos.

## Dieciséis valores

Con 4 bits solo se pueden escribir 16 números distintos. Por eso los pesos se dividen en grupos de 64, y de cada grupo se guarda el tamaño del mayor, un número normal. Cada peso del grupo se divide por él y se sustituye por el más cercano de los 16 valores. Cuando el modelo trabaja, se vuelven a multiplicar. Junto con ese número un peso ocupa 4,127 bits, como se ve en el programa de arriba.

¿Qué 16 valores conviene elegir? En una red neuronal la mayoría de los pesos están cerca de cero, y los grandes son raros. Por eso conviene poner los valores más juntos cerca de cero. Este conjunto se llama NF4, de *normal float*, porque los pesos se reparten más o menos según la distribución normal, la curva en forma de campana.

```python
import torch
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
weights = gpt2.transformer.h[5].mlp.c_fc.weight.detach().T.reshape(-1, 64)
largest = weights.abs().amax(dim=1, keepdim=True)  # one number for 64 weights

# sixteen values placed evenly, and sixteen placed where the weights are
even = torch.linspace(-1, 1, 16)
nf4 = torch.tensor([-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1])

for name, values in (("even", even), ("NF4", nf4)):
    code = (weights / largest).unsqueeze(-1).sub(values).abs().argmin(dim=-1)
    restored = values[code] * largest
    print(f"{name:5} mean error {(weights - restored).abs().mean():.4f}")
print(f"mean size of a weight {weights.abs().mean():.4f}")
print("the first codes", code[0, :10].tolist())
```

<pre class="gl-out" markdown="0"><code>even  mean error 0.0107
NF4   mean error 0.0091
mean size of a weight 0.0996
the first codes [6, 8, 6, 5, 12, 4, 3, 10, 1, 5]</code></pre>

Tomamos una tabla de pesos del pequeño modelo de lenguaje GPT-2, la comprimimos y la restauramos. Con 16 valores repartidos por igual (*even*), un peso restaurado difiere del verdadero en 0,0107 de media (*mean error*), y con NF4, en 0,0091. El tamaño medio de un peso (*mean size of a weight*) es de cerca de 0,1, así que cada peso se desvía alrededor de una décima parte.

La última línea (*the first codes*) muestra lo que se guarda en realidad. Para cada peso es el lugar de su valor en la lista de dieciséis, contado del 0 al 15.

## Por qué el modelo sigue funcionando

Un error de una décima parte en cada peso parece grande. Pero los errores van en las dos direcciones y se anulan en parte cuando se suman miles de números. Además, el añadido se entrena sobre el modelo ya comprimido, así que puede compensar algo de lo perdido.

Tim Dettmers y sus colegas publicaron el método en 2023. Entrenaron una familia de modelos llamada Guanaco, y el mejor alcanzó el 99,3% de la puntuación de ChatGPT en una comparación de respuestas. El entrenamiento duró un día en una sola tarjeta gráfica. Las notas las ponía GPT-4, y los propios autores aconsejaban prudencia con esas comparaciones.

## Qué conviene tener en cuenta

El entrenamiento es más lento que con LoRA, porque en cada paso hay que volver a convertir los pesos en números normales.

El añadido queda aparte. Ocupa decenas o cientos de megabytes, y junto a un mismo modelo se pueden guardar varios para tareas distintas.

Si el modelo y LoRA caben en la memoria sin comprimir, QLoRA no hace falta. Es útil cuando de otro modo el modelo no cabe.
