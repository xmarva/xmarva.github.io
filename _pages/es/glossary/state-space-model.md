---
layout: term
permalink: /es/glossary/state-space-model/
term: state-space-model
title: "Modelo de espacio de estados"
aka: "State space model, SSM"
seo_title: "Modelo de espacio de estados, una memoria que se desvanece"
seo_description: "Qué es el estado en un modelo de espacio de estados, a qué velocidad se debilita, por qué se entrena rápido y cómo llevó a S4 y a Mamba. Con código."
answer: "Un modelo de espacio de estados describe algo que cambia con el tiempo mediante unos pocos números, su estado. En cada paso se conserva una parte del estado y se le suma lo nuevo, así que lo antiguo se debilita poco a poco. Los ingenieros usan estos modelos desde los años sesenta, por ejemplo para seguir un avión en vuelo. En los modelos de lenguaje el estado sirve de memoria del texto leído. El modelo de lenguaje más conocido de este tipo es Mamba."
draw:
  label: "Qué queda de una señal en tres memorias. En la rápida, 0,37 tras un paso y nada tras diez. En la lenta, 0,97 tras un paso y 0,55 tras veinte."
  cells:
    - { name: "pasos", cells: ["-1", "-5", "-10", "-20"] }
    - { name: "rápida", cells: ["+0,37", "-0,01", "-0,00", "-0,00"] }
    - { name: "media", cells: ["+0,74", "+0,22", "-0,05", "-0,00"] }
    - { name: "lenta", cells: ["+0,97", "+0,86", "+0,74", "+0,55"] }
  note: "Qué queda de una señal de tamaño 1 tras 1, 5, 10 y 20 pasos en tres memorias que se debilitan a distinta velocidad. Las celdas en color conservan todavía una parte apreciable."
lessons:
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "De la ecuación a una capa de un modelo de lenguaje"
  - url: /blog/2026/hybrid-attention/
    why: "Dónde trabajan estas capas junto a la atención"
sources:
  - "Kalman, R. E. (1960). [A new approach to linear filtering and prediction problems](https://doi.org/10.1115/1.3662552). Journal of Basic Engineering, 82(1), 35–45."
  - "Gu, A., Goel, K., & Ré, C. (2022). [Efficiently modeling long sequences with structured state spaces](https://arxiv.org/abs/2111.00396). ICLR."
  - "Tay, Y., Dehghani, M., Abnar, S., et al. (2021). [Long range arena: a benchmark for efficient transformers](https://arxiv.org/abs/2011.04006). ICLR."
  - "Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv."
near: [mamba, linear-attention, hybrid-attention, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-state-space-model.png
og_image_alt: "Modelo de espacio de estados, una memoria que se desvanece"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## El estado, paso a paso

$$h_t = a\, h_{t-1} + b\, x_t, \qquad y_t = c\, h_t$$

Aquí $$x_t$$ es el número que llegó en el paso $$t$$, $$h_t$$ es el estado después de ese paso y $$y_t$$ es el número que da el modelo en ese paso. El número $$a$$ dice qué parte del estado sobrevive a un paso, $$b$$, con qué fuerza lo cambia el número nuevo, y $$c$$, cómo se convierte el estado en ese resultado. En un modelo de lenguaje estos números se aprenden de los textos.

Un estado suele constar de muchos números, y cada uno se debilita a su propia velocidad. Tomemos tres números así, démosles un uno y después solo ceros. En el programa `keep` es $$a$$, distinto para cada uno de los tres, y $$b$$ es 1.

```python
import math

keep = [math.exp(-rate) for rate in (1.0, 0.3, 0.03)]  # what survives one step
state = [0.0, 0.0, 0.0]
inputs = [1] + [0] * 20  # one signal, then silence

for time, x in enumerate(inputs):
    state = [k * h + x for k, h in zip(keep, state)]
    if time in (0, 1, 5, 10, 20):
        print(f"after {time:2} steps", *(f"{h:.2f}" for h in state))
```

<pre class="gl-out" markdown="0"><code>after  0 steps 1.00 1.00 1.00
after  1 steps 0.37 0.74 0.97
after  5 steps 0.01 0.22 0.86
after 10 steps 0.00 0.05 0.74
after 20 steps 0.00 0.00 0.55</code></pre>

Cada línea muestra qué queda de la señal tras ese número de pasos, y las tres columnas son tres memorias, una rápida, una media y una lenta. En cada paso las tres memorias conservan el 37, el 74 y el 97% de lo que guardan. Tras cinco pasos la primera casi ha olvidado la señal. Tras veinte pasos la tercera todavía guarda más de la mitad. Juntas saben tanto lo que acaba de pasar como lo que pasó hace mucho.

## Todos los pasos a la vez

Ir paso a paso es lento. Las redes neuronales se entrenan en tarjetas gráficas, y estas solo son rápidas cuando pueden hacer muchos cálculos a la vez. En el entrenamiento se conoce el texto entero de antemano, y un modelo de espacio de estados puede calcular todos los pasos a la vez.

Su estado es una suma de todos los números anteriores, cada uno multiplicado por una cantidad que solo depende de cuánto hace que llegó. Los matemáticos llaman convolución a una suma así, y se puede calcular para todos los pasos a la vez.

```python
import torch

torch.manual_seed(0)
keep = torch.exp(-torch.tensor([1.0, 0.3, 0.03], dtype=torch.float64))
read = torch.tensor([0.5, -0.2, 0.7], dtype=torch.float64)
x = torch.randn(1000, dtype=torch.float64)

# the first way, one step after another
state, one_by_one = torch.zeros(3, dtype=torch.float64), []
for value in x:
    state = keep * state + value
    one_by_one.append(read @ state)

# the second way, all steps at once
# echo: how strongly an input is felt after 0, 1, 2... steps
echo = (keep ** torch.arange(1000).view(-1, 1)) @ read
size = 2000
product = torch.fft.rfft(x, size) * torch.fft.rfft(echo, size)
at_once = torch.fft.irfft(product, size)[:1000]
print(f"largest difference {(torch.stack(one_by_one) - at_once).abs().max():.0e}")
```

<pre class="gl-out" markdown="0"><code>largest difference 4e-15</code></pre>

El programa calcula mil pasos de las dos formas. En `echo` guarda con qué fuerza se nota un número después de 0, 1, 2 y más pasos. La suma se calcula con la transformada rápida de Fourier, un método rápido habitual para las convoluciones. Los dos resultados difieren como máximo en 4e-15, es decir, 0,000000000000004, el error de redondeo habitual de una computadora.

Cuando el modelo escribe un texto nuevo, va paso a paso. Ahí el estado pequeño es una ventaja, porque cada paso necesita poca memoria y poco trabajo.

## De los aviones a los textos

Rudolf Kálmán dio a conocer estos modelos en 1960, en un artículo sobre cómo estimar el estado de un sistema que cambia a partir de mediciones imprecisas.

En 2021 Albert Gu, Karan Goel y Christopher Ré construyeron con ellos la red neuronal S4. Trabajaba con secuencias de más de diez mil pasos. S4 resolvió además una tarea llamada Path-X, en la que habían fallado los modelos anteriores. Se da a la red una imagen píxel a píxel, unos 16 000 en total, y tiene que decir si dos puntos de la imagen están unidos por una línea.

En S4 los números $$a$$, $$b$$ y $$c$$ son iguales para todos los tokens de un texto, es decir, para todas las palabras y trozos de palabras. Por eso el modelo no puede decidir que una palabra merece recordarse y otra no. [Mamba](/glossary/mamba/) lo resolvió en 2023. En él esos números dependen del token.

## Comparación con la atención

La atención es el mecanismo con el que GPT y otros modelos parecidos recorren en cada paso todas las palabras leídas.

| | [Atención](/glossary/self-attention/) | Modelo de espacio de estados |
|---|---|---|
| Memoria de lo leído | crece con cada token | siempre la misma |
| Trabajo para un token nuevo | crece con el texto | siempre el mismo |
| Encontrar un detalle exacto muy atrás | lo hace bien | peor, una parte se ha debilitado |
| Ejemplos | GPT, Llama | S4, Mamba |

Muchos modelos nuevos combinan ambas cosas y ponen unas pocas capas con atención entre las capas con estado.
