---
layout: term
permalink: /es/glossary/yarn/
term: yarn
title: "YaRN"
aka: "Yet another RoPE extension method"
seo_title: "YaRN, leer textos más largos que en el entrenamiento"
seo_description: "Por qué un modelo de lenguaje falla en textos más largos que los de su entrenamiento, qué cambia YaRN, cuánto ayuda y cómo activarlo en Qwen3. Con código."
answer: "YaRN permite que un modelo de lenguaje lea textos varias veces más largos que los de su entrenamiento, con poco o ningún entrenamiento adicional. Muchos modelos marcan el lugar de una palabra con un giro. Los números que la describen se giran como las manecillas de un reloj, y cuanto más lejos del comienzo del texto está la palabra, mayor es el ángulo. En un texto muy largo aparecen ángulos que el modelo nunca vio en su entrenamiento. YaRN gira las manecillas más despacio, y así los ángulos siguen siendo conocidos."
draw:
  label: "El error de TinyLlama al adivinar el token siguiente. En los primeros 1024 tokens es 2,25 sin YaRN y 2,36 con él. Después de 8192 tokens es 8,92 sin YaRN y 3,00 con él."
  rows:
    - { name: "Primeros 1024 tokens", width: 25, text: "2,25", rest: true }
    - { name: "lo mismo con YaRN", width: 26, text: "2,36" }
    - { name: "Después de 8192 tokens", width: 100, text: "8,92", rest: true }
    - { name: "lo mismo con YaRN", width: 34, text: "3,00" }
  note: "Cómo lee fragmentos de ocho libros el pequeño modelo de lenguaje TinyLlama. Cada fragmento tiene 16 384 tokens (así se llaman las palabras y los trozos de palabras), y en el entrenamiento el modelo no vio más de 2048 a la vez. Las barras muestran qué tan mal adivina el token siguiente, así que una barra corta es mejor. Al comienzo de un fragmento YaRN no cambia casi nada, y lejos del comienzo reduce el error a un tercio."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "YaRN y otros métodos en código, con una comparación"
sources:
  - "Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). [YaRN: efficient context window extension of large language models](https://arxiv.org/abs/2309.00071). arXiv."
  - "Chen, S., Wong, S., Chen, L., & Tian, Y. (2023). [Extending context window of large language models via positional interpolation](https://arxiv.org/abs/2306.15595). arXiv."
  - "Qwen Team. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Model card."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [rope, context-window, positional-encoding, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-yarn.png
og_image_alt: "YaRN, leer textos más largos que en el entrenamiento"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué falla en un texto largo

La mayoría de los modelos conoce el orden de las palabras gracias a [RoPE](/glossary/rope/). RoPE toma de dos en dos los números que describen una palabra y gira cada par como la manecilla de un reloj. Cuanto más lejos del comienzo está la palabra, mayor es el ángulo. Las manecillas rápidas dan una vuelta cada pocas palabras. Las lentas necesitan decenas de miles de palabras para una vuelta.

Si un modelo se entrenó con textos de 2048 tokens (palabras y trozos de palabras), sus manecillas lentas nunca dieron la vuelta completa. El modelo conoció solo una pequeña parte del recorrido. En un texto más largo estas manecillas siguen avanzando, hacia la parte que nunca vio, y el modelo empieza a adivinar casi al azar.

Comprobémoslo con el pequeño modelo Pythia-160m, que también se entrenó con textos de 2048 tokens. Le daremos a leer la larga ayuda que viene incluida en Python.

```python
import torch
from pydoc_data.topics import topics  # Python's own help, a long text
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

NAME = "EleutherAI/pythia-160m"  # trained on texts of 2,048 tokens
text = "\n".join(topics.values())
ids = AutoTokenizer.from_pretrained(NAME)(
    text, return_tensors="pt").input_ids[:, :8192]

def error(**stretch):
    config = AutoConfig.from_pretrained(NAME)
    config.rope_parameters.update(stretch)
    model = AutoModelForCausalLM.from_pretrained(NAME, config=config)
    with torch.no_grad():
        chances = model(ids).logits[0, :-1].log_softmax(-1)
    loss = -chances.gather(1, ids[0, 1:, None])[:, 0]
    return f"up to 2,048: {loss[:2047].mean():.2f}, after 4,096: {loss[4095:].mean():.2f}"

print("as trained", error())
print("with YaRN", error(rope_type="yarn", factor=4.0,
                         original_max_position_embeddings=2048))
```

<pre class="gl-out" markdown="0"><code>as trained up to 2,048: 2.49, after 4,096: 7.66
with YaRN up to 2,048: 2.70, after 4,096: 2.97</code></pre>

La línea de arriba es el modelo sin cambios, y la de abajo, el mismo modelo con YaRN. El primer número de cada línea es el error medio en los primeros 2048 tokens, y el segundo, el error en todo lo que viene después del 4096.

El error muestra qué tan mal adivina el modelo el token siguiente. Un error de 2,49 significa que duda como si eligiera entre doce tokens igual de probables, y 7,66, como si eligiera entre dos mil. Con YaRN, el error en la parte lejana del texto es 2,97, como si eligiera entre veinte tokens.

Nadie entrenó el modelo para esto. Solo cambiaron los ajustes. `rope_type` activa YaRN, `factor` indica cuántas veces más largos pueden ser los textos, y `original_max_position_embeddings`, qué longitud tenían en el entrenamiento.

## Qué cambia YaRN

No toca las manecillas rápidas. En el entrenamiento dieron muchas vueltas, y el modelo conoce todos sus ángulos. Además, son las que permiten distinguir las palabras vecinas.

Frena las manecillas lentas tantas veces como indica `factor`. Si el factor es ocho, la manecilla llega a la palabra dieciséis mil con el ángulo que antes tenía en la palabra dos mil. Ese ángulo el modelo lo conoce.

A las manecillas intermedias las frena solo en parte, para que la velocidad no cambie de golpe entre una manecilla y la siguiente.

```python
import math
import torch

def yarn(d, base, window, factor, fast=32, slow=1):
    speed = base ** (-torch.arange(0, d, 2) / d)  # radians a token, by pairs
    # the number of the pair that makes so many turns in the window
    pair = lambda turns: (d * math.log(window / (turns * 2 * math.pi))
                          / (2 * math.log(base)))
    first, last = max(math.floor(pair(fast)), 0), min(math.ceil(pair(slow)), d - 1)
    # 0 keeps the speed, 1 slows the pair down by the whole factor
    slowed = ((torch.arange(d // 2) - first) / (last - first)).clamp(0, 1)
    return speed * (1 - slowed) + speed / factor * slowed, 0.1 * math.log(factor) + 1

speed, sharper = yarn(d=64, base=10_000, window=2048, factor=8)
before = 10_000 ** (-torch.arange(0, 64, 2) / 64)
print([round(x, 2) for x in (speed / before).tolist()])
print(f"queries and keys are multiplied by {sharper:.3f}")
```

<pre class="gl-out gl-told" markdown="0"><code>[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.93, 0.87, 0.8, 0.73, 0.66, 0.6, 0.53, 0.46, 0.39, 0.33, 0.26, 0.19, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]
queries and keys are multiplied by 1.208</code></pre>

La lista muestra qué parte de su velocidad anterior conserva cada uno de los 32 pares, del más rápido al más lento. Los nueve primeros giran como antes. Los once últimos giran ocho veces más despacio (un octavo es 0,125, y Python lo redondeó a 0.12). Los números 32 y 1 del código son los límites que eligieron los autores. Un par que daba más de 32 vueltas en un texto de entrenamiento conserva su velocidad, y uno que no llegaba a dar ni una se frena con el factor completo, aquí ocho.

Hay un cambio más. Antes de adivinar el token siguiente, el modelo decide cuáles de las palabras leídas importan ahora y reparte entre ellas su [atención](/glossary/self-attention/). Las partes siempre suman 100%, así que en un texto largo a cada palabra le toca menos.

Las partes se calculan comparando dos listas de números, una consulta y una clave. YaRN multiplica ambas por un número algo mayor que uno, aquí 1,208. La diferencia entre las palabras que importan y las demás crece, y las que importan recuperan su parte.

## ¿Puede el modelo aprovechar un texto tan largo?

Un error pequeño todavía no significa que el modelo vaya a encontrar algo en un texto largo. En la [lección sobre textos largos](/blog/2026/transformer-architectures-09-long/) escondimos en uno un número de cinco cifras y le pedimos a TinyLlama que lo dijera. Con YaRN lo encontró en textos el doble de largos que los del entrenamiento. En textos cuatro veces más largos lo logró en el 30% de los casos, y en textos ocho veces más largos, nunca.

Por eso los autores de los modelos suelen entrenarlos un poco más después de activar YaRN. Con Llama 2, a los autores de YaRN les bastaron 400 pasos. En cada paso el modelo lee una porción de textos y sus números se corrigen un poco. Después pudo leer 64 000 tokens en lugar de 4096.

## En qué se distinguen otros métodos

En la misma lección hicimos que TinyLlama leyera textos ocho veces más largos que los del entrenamiento. Probamos varios métodos sin seguir entrenando el modelo. La tabla muestra su error al adivinar el token siguiente.

| Método | Qué hace | Primeros 1024 tokens | Después de 8192 tokens |
|---|---|---|---|
| Sin cambios | | 2,25 | 8,92 |
| Position interpolation | frena todas las manecillas por igual | 5,46 | 5,67 |
| NTK-aware scaling | cuanto más lenta es la manecilla, más la frena | 2,38 | 7,00 |
| La regla de Llama 3.1 | no toca las manecillas rápidas y frena las lentas | 2,39 | 3,67 |
| YaRN | hace lo mismo y además multiplica las consultas y las claves por un número algo mayor que uno | 2,36 | 3,00 |

Position interpolation empeora incluso el comienzo del texto, porque las palabras vecinas se vuelven difíciles de distinguir. Para que funcione bien, hay que seguir entrenando el modelo.

## Cómo activarlo

DeepSeek-V3 y gpt-oss se entrenaron con textos de 4096 tokens. Después YaRN alargó los textos que pueden leer, 40 veces en DeepSeek-V3 y 32 veces en gpt-oss. En ellos está siempre activo, y no hay que hacer nada.

En Qwen3 decide usted. El modelo Qwen3-8B lee 32 768 tokens. Con YaRN y el factor cuatro lee cuatro veces más, 131 072. Así se inicia en vLLM, un programa que ejecuta modelos de lenguaje en un servidor.

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 131072 --hf-overrides \
  '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "rope_theta": 1000000,
    "original_max_position_embeddings": 32768}}'
```

`rope_theta` es la base de RoPE, el número del que depende la velocidad de todas las manecillas, y en Qwen3 es un millón. La página del modelo todavía da una orden más antigua con el parámetro `--rope-scaling`. Las versiones nuevas de vLLM ya no la aceptan.

Los autores de Qwen3 aconsejan activar YaRN solo si de verdad hay textos largos, porque con los cortos el modelo puede responder algo peor. En nuestro experimento con Pythia el error al comienzo del texto también creció un poco, de 2,49 a 2,70.

## De dónde viene el nombre

YaRN son las siglas de *Yet another RoPE extensioN method*, «otro método más para ampliar RoPE». Lo describieron en 2023 Bowen Peng, Jeffrey Quesnelle, Honglu Fan y Enrico Shippole. Surgió de una discusión en Reddit, donde a mediados de ese año varios aficionados enseñaban a la primera LLaMA a leer textos largos. La palabra *yarn* significa hilo, y en inglés también se llama así a una historia larga.
