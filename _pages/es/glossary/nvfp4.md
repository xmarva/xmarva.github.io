---
layout: term
permalink: /es/glossary/nvfp4/
term: nvfp4
title: "NVFP4"
aka: "FP4 de NVIDIA, coma flotante de 4 bits"
seo_title: "NVFP4, cómo le bastan a la IA cuatro bits por número"
seo_description: "NVFP4 es el formato de números de 4 bits de NVIDIA para IA. Ocho tamaños posibles y una escala común para cada dieciséis, probado con pesos de GPT-2."
answer: "NVFP4 es un formato de números de NVIDIA que gasta solo cuatro bits en cada uno. Con ellos se pueden escribir solo ocho tamaños (0; 0,5; 1; 1,5; 2; 3; 4 y 6), con un más o un menos. Por eso los números se toman en grupos de dieciséis, y cada grupo tiene un factor común, una escala. Un modelo en este formato ocupa unas 3,5 veces menos memoria que en 16 bits, y las tarjetas gráficas nuevas calculan con él más rápido."
draw:
  label: "Error de redondear a cuatro bits una tabla de pesos de GPT-2. Una escala para toda la tabla 76%, para una fila 15,9%, para 16 números 8,9%."
  rows:
    - { name: "toda la tabla", width: 100, text: "76%", rest: true }
    - { name: "una fila", width: 21, text: "15,9%", rest: true }
    - { name: "16 números", width: 12, text: "8,9%" }
  note: "Cuánto se alejan de los originales, de media, los pesos del modelo de lenguaje GPT-2 tras redondearlos a cuatro bits. La escala era común a toda la tabla, a una fila o a cada dieciséis números, como en NVFP4."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Por qué un modelo contesta más rápido cuando cada número ocupa menos bytes"
sources:
  - "NVIDIA. (2025). [Pretraining large language models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv."
near: [number-formats, fp8, quantization, awq]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-nvfp4.png
og_image_alt: "NVFP4, cómo le bastan a la IA cuatro bits por número"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Ocho tamaños de número

Uno de los cuatro bits es el signo. Los otros tres dan ocho combinaciones, y en NVFP4 significan 0; 0,5; 1; 1,5; 2; 3; 4 y 6. Cerca de cero estos números están más juntos, y lejos de él, más separados.

Cualquier otro número hay que sustituirlo por el más cercano de estos. Para los pesos de una red, los números que aprendió al entrenarse, eso solo es demasiado tosco, porque los pesos suelen rondar 0,1. Todos se convertirían en ceros.

Por eso primero se estira un grupo de números de modo que el mayor valga 6. Después se redondean, y junto a ellos se guarda la escala, el número por el que se multiplicarán después para devolverles su tamaño.

## Una escala o muchas

Un solo número grande lo estropea todo para sus vecinos. Tomemos ocho números, siete pequeños y uno igual a 0,60. Primero comparten una escala, y después cada cuatro tienen la suya. Luego comprobamos lo mismo con pesos reales de GPT-2, un modelo de lenguaje pequeño de 2019.

```python
import torch
from transformers import AutoModelForCausalLM

levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])  # all that three bits can say, the fourth is the sign

def nearest(x):
    return levels[(x.abs()[..., None] - levels).abs().argmin(-1)] * x.sign()

def fp4(weights, block):  # each block is stretched so that its largest number becomes 6
    parts = weights.reshape(-1, block)
    scale = parts.abs().amax(1, keepdim=True) / 6
    return (nearest(parts / scale) * scale).reshape(weights.shape)

numbers = torch.tensor([0.01, -0.02, 0.05, 0.12, -0.03, 0.08, 0.60, -0.04])
print("numbers      ", [round(x, 3) for x in numbers.tolist()])
print("one scale    ", [round(x, 3) for x in fp4(numbers, 8).tolist()])
print("two scales   ", [round(x, 3) for x in fp4(numbers, 4).tolist()])

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
weights = gpt2.transformer.h[0].mlp.c_fc.weight.detach()   # 768 x 3072 weights of GPT-2
for block in (weights.numel(), 3072, 128, 16):
    error = (fp4(weights, block) - weights).abs().mean() / weights.abs().mean()
    print(f"one scale for {block:9,} numbers   error {error:.1%}   bits per number {4 + 8 / block:.2f}")
```

<pre class="gl-out" markdown="0"><code>numbers       [0.01, -0.02, 0.05, 0.12, -0.03, 0.08, 0.6, -0.04]
one scale     [0.0, -0.0, 0.05, 0.1, -0.05, 0.1, 0.6, -0.05]
two scales    [0.01, -0.02, 0.04, 0.12, -0.05, 0.1, 0.6, -0.05]
one scale for 2,359,296 numbers   error 76.1%   bits per number 4.00
one scale for     3,072 numbers   error 15.9%   bits per number 4.00
one scale for       128 numbers   error 11.9%   bits per number 4.06
one scale for        16 numbers   error 8.9%   bits per number 4.50</code></pre>

Arriba están los números originales (*numbers*), y debajo, lo que quedó con una escala (*one scale*) y con dos (*two scales*). Con una, los dos primeros números, 0,01 y −0,02, se convirtieron en ceros (*-0.0* también es cero), y −0,03 pasó a −0,05. Con dos, los cuatro primeros ya no dependen de 0,60 y se conservaron casi exactos, solo 0,05 pasó a 0,04.

Con los pesos de GPT-2 la diferencia es aún mayor. Si se toma una escala para toda la tabla de 2,4 millones de números, el error (*error*) es del 76%, porque unos pocos pesos muy grandes convierten en ceros el 84% de los demás. Con una escala para cada dieciséis números es del 8,9%.

Las escalas también ocupan espacio. Cada una se escribe con ocho bits, en el formato [FP8](/glossary/fp8/), y se reparte entre dieciséis números. Así que salen 4,5 bits por número (*bits per number*). Nuestro programa no redondeó las escalas, y con FP8 el error es del 9,3%.

## Qué aporta

Un modelo con 8000 millones de pesos ocupa 16 GB con 16 bits y unos 4,5 GB en NVFP4. Los pesos se leen más rápido de la memoria, y en los modelos de lenguaje de eso suele depender la velocidad de la respuesta.

Las tarjetas gráficas de NVIDIA saben multiplicar estos números directamente desde la generación Blackwell, de 2024–2025. En las anteriores primero hay que convertirlos en números de 16 bits, así que allí se ahorra memoria, pero el cálculo no es más rápido.

## Entrenar con cuatro bits

Comprimir un modelo ya hecho es más fácil que entrenarlo en este formato. En el entrenamiento un peso cambia en cantidades diminutas, y cuatro bits no las notan.

En 2025 NVIDIA describió cómo lo resolvió. La copia principal de los pesos se guardaba en un formato preciso, y en NVFP4 se hacían las multiplicaciones de la mayoría de las capas, mientras que alrededor de una sexta parte de ellas se dejó en 16 bits. Los gradientes, los números que dicen cómo corregir los pesos, se redondeaban al azar. Un número entre dos pasos sube o baja, más a menudo hacia el más cercano, de modo que en promedio no hay error. Un modelo con 12 000 millones de pesos entrenado así con 10 billones de tokens, es decir, palabras y trozos de palabras, resultó más o menos tan preciso como uno entrenado en FP8.

## En qué difiere de otros formatos de cuatro bits

| | Qué se guarda | Números por escala |
|---|---|---|
| INT4 | números enteros de −8 a 7, pasos iguales | normalmente 32–128 |
| MXFP4 | los mismos ocho tamaños que en NVFP4 | 32, la escala es una potencia de dos |
| NVFP4 | 0; 0,5; 1; 1,5; 2; 3; 4; 6 | 16, la escala está en FP8 |

MXFP4 es un estándar abierto de varias empresas. Su escala es más tosca y sus grupos, el doble de grandes, así que pierde un poco más. Lo que tienen en común todos estos formatos se cuenta en la página sobre la [cuantización](/glossary/quantization/).
