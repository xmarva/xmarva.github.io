---
layout: term
permalink: /es/glossary/memory-wall/
term: memory-wall
title: "Muro de memoria"
aka: "Memory wall, límite del ancho de banda de memoria"
seo_title: "Muro de memoria, por qué el procesador se queda esperando"
seo_description: "El muro de memoria aparece cuando el procesador calcula más rápido de lo que la memoria le trae números. Por qué limita a los modelos de lenguaje, medido."
answer: "Se llama muro de memoria a la situación en que un procesador calcula mucho más rápido de lo que la memoria alcanza a traerle números. Hace su trabajo en un instante y después espera la siguiente porción. Para los modelos de lenguaje es el límite principal de la velocidad. Para escribir cada palabra, un modelo tiene que leer de la memoria todos sus pesos, los números que aprendió, y son gigabytes. Por eso para escribir antes una respuesta ayuda una memoria más rápida, y un procesador más rápido casi no cambia nada."
draw:
  label: "Operaciones por segundo en una misma computadora. Una tabla de 4 MB 69 000 millones, una de 1600 MB 25 000 millones, la misma tabla y 32 listas a la vez 324 000 millones."
  rows:
    - { name: "tabla pequeña", width: 21, text: "69" }
    - { name: "tabla grande", width: 8, text: "25", rest: true }
    - { name: "grande, 32 listas", width: 100, text: "324" }
  note: "Cuántos miles de millones de operaciones por segundo hace una computadora al multiplicar una tabla por una lista. La tabla pequeña está junto al procesador. La grande hay que traerla de la memoria, y el procesador espera. Si la grande se multiplica por 32 listas a la vez, cada número traído se usa 32 veces."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Cómo se calcula la velocidad de respuesta de un modelo a partir de la velocidad de la memoria"
sources:
  - "Wulf, W. A., & McKee, S. A. (1995). [Hitting the memory wall: implications of the obvious](https://doi.org/10.1145/216585.216588). ACM SIGARCH Computer Architecture News, 23(1), 20–24."
  - "Gholami, A., Yao, Z., Kim, S., Hooper, C., Mahoney, M. W., & Keutzer, K. (2024). [AI and memory wall](https://arxiv.org/abs/2403.14123). IEEE Micro."
near: [quantization, continuous-batching, speculative-decoding, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-memory-wall.png
og_image_alt: "Muro de memoria, por qué el procesador se queda esperando"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo verlo en su propia computadora

Demos a una computadora siempre el mismo tipo de trabajo, multiplicar una tabla de números por una lista. Primero la tabla ocupa 4 megabytes y está entera en una memoria pequeña y rápida, junto al procesador. Después ocupa 1600 megabytes, y cada número hay que traerlo de la memoria grande y lenta. Al final multiplicamos la misma tabla grande por 32 listas a la vez.

```python
import time
import numpy as np

def speed(size, columns, tries=7):      # billions of operations a second, the best of several tries
    table = np.ones((size, size), np.float32)
    lists = np.ones((size, columns), np.float32)
    repeat = max(1, 400_000_000 // (size * size * columns))
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        for _ in range(repeat):
            table @ lists
        times.append((time.perf_counter() - start) / repeat)
    return 2 * size * size * columns / min(times) / 1e9

print(f"table of    4 MB, one list   {speed(1_000, 1):5.0f} billion operations a second")
print(f"table of 1600 MB, one list   {speed(20_000, 1):5.0f} billion operations a second")
print(f"table of 1600 MB, 32 lists   {speed(20_000, 32):5.0f} billion operations a second")
```

<pre class="gl-out" markdown="0"><code>table of    4 MB, one list      69 billion operations a second
table of 1600 MB, one list      25 billion operations a second
table of 1600 MB, 32 lists     324 billion operations a second</code></pre>

En cada línea están el tamaño de la tabla (*table of … MB*), el número de listas (*lists*) y la velocidad en miles de millones de operaciones por segundo (en inglés *billion* son mil millones). Con la tabla pequeña la computadora hace 69 000 millones de multiplicaciones y sumas por segundo. Con la grande hace 25 000 millones, casi tres veces menos, aunque el procesador y el trabajo son los mismos. El resto del tiempo espera los números.

Incluso se puede calcular a qué velocidad llegan. Cada número de la tabla ocupa 4 bytes y participa en dos operaciones. Para 25 000 millones de operaciones hay que traer 50 gigabytes cada segundo.

En la última línea la velocidad subió a 324 000 millones. La tabla se trae una vez, y cada número se usa enseguida para las 32 listas, así que el procesador espera mucho menos.

## Por qué afecta a los modelos de lenguaje

Un modelo de lenguaje escribe [token](/glossary/token/) a token, es decir, por palabras o trozos de palabras. Para cada uno lee todos sus pesos, y cada peso participa solo en dos operaciones, una multiplicación y una suma. Es el mismo caso que el de la tabla grande y una lista.

De ahí se puede calcular un límite de velocidad.

$$\text{tokens por segundo} \le \frac{\text{velocidad de la memoria}}{\text{tamaño del modelo}}$$

El modelo Llama 3.1 con 8000 millones de pesos ocupa 16 gigabytes en números de 16 bits. La NVIDIA H100, una tarjeta gráfica frecuente en los servidores para IA, lee 3350 gigabytes por segundo. Dividimos una cosa entre la otra y salen 209 tokens por segundo. Si para cada token se leen todos los pesos, en esta tarjeta una respuesta no se puede escribir más rápido, por muy deprisa que calcule.

En una computadora portátil normal la memoria da unos 100 gigabytes por segundo, y el mismo cálculo da 6 tokens por segundo.

## De dónde viene el nombre

William Wulf y Sally McKee escribieron sobre el muro en 1995. Observaron que los procesadores se aceleraban cada año mucho más que la memoria, y calcularon que un día la velocidad de los programas dependería solo de la memoria.

Con la IA ocurre lo mismo. En 2024 Amir Gholami y sus colegas compararon los equipos de los veinte años anteriores. El número de operaciones por segundo se triplicaba cada dos años, y la velocidad de la memoria crecía solo 1,6 veces.

## Cómo se esquiva

Hay dos caminos, leer menos o aprovechar mejor lo leído.

- **Acortar los pesos.** Con cuatro bits en lugar de dieciséis el modelo es casi cuatro veces más ligero, y el límite de velocidad sube otro tanto. Eso es la [cuantización](/glossary/quantization/).
- **Escribir varias respuestas a la vez.** Los pesos se leen una vez para todas. Así funcionan los [lotes continuos](/glossary/continuous-batching/).
- **Revisar varias palabras en una ejecución**, como en la [decodificación especulativa](/glossary/speculative-decoding/).
- **Leer solo una parte de los pesos.** En una [mezcla de expertos](/glossary/mixture-of-experts/) trabaja sobre cada palabra una parte pequeña de la red.

Al elegir una computadora para modelos de lenguaje, compruebe primero que el modelo cabe en la memoria, fíjese después en la velocidad de esa memoria, en gigabytes por segundo, y solo entonces en el número de operaciones.
