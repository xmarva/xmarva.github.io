---
layout: term
permalink: /es/glossary/fp8/
term: fp8
title: "FP8"
aka: "Coma flotante de 8 bits, E4M3, E5M2"
seo_title: "FP8, un número en un byte y para qué lo usa la IA"
seo_description: "FP8 escribe un número con decimales en un solo byte. Qué admiten sus versiones E4M3 y E5M2, por qué hacen falta escalas y qué modelos se entrenaron así."
answer: "FP8 es una forma de escribir un número con decimales en un byte, es decir, en ocho bits. En un byte caben solo 256 combinaciones, así que hay muy pocos números. Por ejemplo, de 1 a 2 hay ocho o incluso cuatro, según la versión. Todos los demás se redondean al más cercano. Para las redes neuronales resultó suficiente. En las tarjetas gráficas que lo admiten, los cálculos en FP8 van más o menos el doble de rápido que en 16 bits, y ya se entrenan modelos grandes con él."
draw:
  label: "Cuántos números hay de 1 a 2 en distintos formatos. E5M2 4, E4M3 8, BF16 128."
  rows:
    - { name: "E5M2", width: 3, text: "4" }
    - { name: "E4M3", width: 6, text: "8" }
    - { name: "BF16", width: 100, text: "128", rest: true }
  note: "Cuántos números distintos hay de 1 a 2 en las dos versiones de FP8 y en el formato de 16 bits BF16."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué dan los números más cortos cuando un modelo contesta"
sources:
  - "Micikevicius, P., Stosic, D., Burgess, N., et al. (2022). [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433). arXiv."
  - "DeepSeek-AI. (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [number-formats, bf16, nvfp4, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-fp8.png
og_image_alt: "FP8, un número en un byte y para qué lo usa la IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos versiones de un byte

Un número con decimales se escribe en tres partes, el signo, la potencia de dos, que fija el tamaño, y las cifras. En un byte hay solo ocho bits para todo eso, y se pueden repartir de dos maneras.

Un bit va siempre al signo, y quedan siete. **E4M3** da cuatro de ellos a la potencia y tres a las cifras. Es más preciso, pero su número mayor es 448. **E5M2** da cinco bits a la potencia y dos a las cifras. Admite números hasta 57 344, pero de forma más tosca. La letra E viene de *exponent*, la potencia, y la M, de *mantissa*, las cifras.

Veamos lo que saben hacer estos formatos.

```python
import torch

for name, kind in (("E4M3", torch.float8_e4m3fn), ("E5M2", torch.float8_e5m2)):
    values = torch.arange(256, dtype=torch.uint8).view(kind).float()  # all the 256 bytes
    values = values[values.isfinite()].unique()
    between = values[(values >= 1) & (values < 2)].tolist()
    print(f"{name}: {len(values)} numbers, the largest {values.max():,.0f}, the smallest above zero {values[values > 0].min():.2g}")
    print("   from 1 to 2:", between)
    print("   3.14159 becomes", torch.tensor(3.14159).to(kind).item(), "and 100 becomes", torch.tensor(100.0).to(kind).item())
```

<pre class="gl-out" markdown="0"><code>E4M3: 253 numbers, the largest 448, the smallest above zero 0.002
   from 1 to 2: [1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875]
   3.14159 becomes 3.25 and 100 becomes 96.0
E5M2: 247 numbers, the largest 57,344, the smallest above zero 1.5e-05
   from 1 to 2: [1.0, 1.25, 1.5, 1.75]
   3.14159 becomes 3.0 and 100 becomes 96.0</code></pre>

Para cada formato aparece cuántos números tiene (*numbers*), cuál es el mayor (*the largest*) y cuál es el menor por encima de cero (*the smallest above zero*). La notación `1.5e-05` significa 0,000015. Debajo están todos los números de 1 a 2 y en qué se convierten (*becomes*) 3,14159 y 100.

E4M3 tiene 253 números distintos, y de 1 a 2 hay ocho. Son menos de 256 porque el cero está escrito dos veces, con más y con menos, y algunas combinaciones significan «no es un número» y, en E5M2, infinito. El 3,14159 pasa a 3,25, y el 100, a 96. En E5M2 hay solo cuatro números de 1 a 2, y 3,14159 se convierte en 3.

| | E4M3 | E5M2 |
|---|---|---|
| Mejor en | precisión | rango |
| Número mayor | 448 | 57 344 |
| Se usa para | los pesos y los números dentro de la red | los gradientes, los números que dicen cómo corregir los pesos al entrenar |

## Por qué funciona

Redondear 100 a 96 parece un error terrible. Pero una red suma miles de números así. Unos se redondean hacia arriba y otros hacia abajo, y la mayor parte de los errores se anula.

El rango es más serio. Si todos los números de una tabla rondan 0,0001, en E4M3 se convierten en ceros. Por eso antes de escribirlos la tabla se multiplica por un número adecuado, una escala, y después el resultado se divide entre él. La escala puede ser una para toda la tabla o una para cada fila.

En 2022 ingenieros de NVIDIA, Arm e Intel mostraron que las redes para imágenes y para textos se pueden entrenar en FP8 con la misma calidad que en 16 bits. La mayor tenía 175 000 millones de pesos.

## Dónde se usa

Pueden calcular directamente en FP8 las tarjetas gráficas de NVIDIA a partir de la H100. Un número así ocupa la mitad de memoria que uno de 16 bits, y moverlo lleva la mitad de tiempo.

El ejemplo más conocido es DeepSeek-V3, un modelo de 2024 con 671 000 millones de pesos. Se entrenó en FP8, y sus pesos se publicaron en el mismo formato. Los cálculos más sensibles se dejaron en 16 y 32 bits.

## FP8 e INT8

INT8 también es un byte, pero guarda números enteros de −128 a 127. Los pasos entre ellos son iguales. En FP8 los pasos son pequeños cerca de cero y grandes lejos de él.

Entre los pesos de una red hay muchos números pequeños y unos pocos grandes. Si una sola escala sirve para toda la tabla, FP8 lo maneja mejor, porque los pequeños no se confunden entre sí. En cinco tablas de pesos de GPT-2 su error medio fue del 2,2%, y el de INT8, de entre el 3 y el 12%. Si cada fila tiene su escala, INT8 es más exacto, de entre el 1,1 y el 1,4%. Además es más sencillo y funciona en casi cualquier procesador, así que se elige a menudo para teléfonos y para la [cuantización](/glossary/quantization/) de modelos ya entrenados.

Cuando hasta un byte es demasiado, se baja a cuatro bits. Cómo se hace se cuenta en la página sobre [NVFP4](/glossary/nvfp4/).
