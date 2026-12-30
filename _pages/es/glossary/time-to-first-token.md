---
layout: term
permalink: /es/glossary/time-to-first-token/
term: time-to-first-token
title: "Tiempo hasta el primer token"
aka: "Time to first token, TTFT"
seo_title: "Tiempo hasta el primer token, por qué la IA tarda"
seo_description: "El tiempo hasta el primer token es la espera entre la pregunta y la primera palabra de la respuesta. De qué se compone y por qué crece, con una simulación."
answer: "El tiempo hasta el primer token, o TTFT, es cuánto espera una persona desde que envía una petición hasta la primera palabra de la respuesta de un modelo de lenguaje. Un token es una palabra o un trozo de palabra. En ese tiempo la petición espera en la cola, y después el modelo la lee entera. Luego las palabras salen una a una y ya se pueden leer. Por eso la primera palabra es lo que más pesa en la sensación de rapidez, y la duración de toda la respuesta se mide aparte."
draw:
  label: "Cuánto espera la mitad de la gente hasta la primera palabra con distinta carga del servidor. 30% 0,2 segundos, 50% 0,3, 80% 0,7, 95% 2,5 segundos."
  rows:
    - { name: "ocupado 30%", width: 8, text: "0,2 s", rest: true }
    - { name: "ocupado 50%", width: 12, text: "0,3 s", rest: true }
    - { name: "ocupado 80%", width: 28, text: "0,7 s", rest: true }
    - { name: "ocupado 95%", width: 100, text: "2,5 s" }
  note: "Cuánto hay que esperar la primera palabra si leer una petición lleva 0,2 segundos de media y el servidor está ocupado el 30, 50, 80 o 95% del tiempo. La mitad de la gente espera menos de lo indicado, y la otra mitad, más."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué hace un modelo antes de la primera palabra y después de ella"
sources:
  - "Nielsen, J. (1993). [Response times: the 3 important limits](https://www.nngroup.com/articles/response-times-3-important-limits/). In Usability engineering. Academic Press."
near: [prefill, prompt-caching, continuous-batching, reasoning-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-time-to-first-token.png
og_image_alt: "Tiempo hasta el primer token, por qué la IA tarda"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De qué se compone

**La cola.** Si el servidor está ocupado con las peticiones de otras personas, la suya espera.

**La lectura.** El modelo lee la petición entera, y esa etapa se llama [prefill](/glossary/prefill/). Una pregunta corta se lee en unas centésimas de segundo, y un documento largo puede llevar varios segundos.

**La primera palabra y el camino hasta usted.** Escribir la primera palabra y enviarla por internet suele llevar unas décimas de segundo como mucho.

Los modelos que escriben un borrador antes de contestar tienen una parte más. El tiempo hasta la primera palabra del borrador y hasta la primera de la respuesta puede diferir en minutos, así que fíjese en cuál de los dos indica el servicio.

## Por qué un servidor ocupado es tan lento

Se podría pensar que un servidor ocupado el 95% del tiempo es solo un poco más lento que uno ocupado el 80%. Comprobémoslo con una simulación. Las peticiones llegan en momentos al azar, el servidor las lee de una en una y cada una lleva 0,2 segundos de media.

```python
import random

def first_words(load, requests=200_000):    # how long people wait for the first word, in seconds
    random.seed(0)
    clock = free = 0.0
    waits = []
    for _ in range(requests):
        reading = random.expovariate(1 / 0.2)       # reading a prompt takes 0.2 s on average
        clock += random.expovariate(load / 0.2)     # when the next request comes
        start = max(clock, free)                    # the server reads one prompt at a time
        free = start + reading
        waits.append(free - clock)
    waits.sort()
    return waits[len(waits) // 2], waits[len(waits) * 95 // 100]

print("server busy   half wait less than   5% wait more than")
for load in (0.3, 0.5, 0.8, 0.95):
    half, unlucky = first_words(load)
    print(f"{load:11.0%} {half:18.1f} s {unlucky:17.1f} s")
```

<pre class="gl-out" markdown="0"><code>server busy   half wait less than   5% wait more than
        30%                0.2 s               0.8 s
        50%                0.3 s               1.2 s
        80%                0.7 s               3.0 s
        95%                2.5 s              12.4 s</code></pre>

A la izquierda está la carga del servidor (*server busy*). Después, el tiempo que le basta a la mitad de la gente (*half wait less than*) y el tiempo que superan cinco personas de cada cien (*5% wait more than*).

Con un 30% la mitad de la gente recibe la primera palabra en 0,2 segundos. Con un 80% son 0,7, y con un 95%, unos 2,5 segundos, aunque cada petición se lee en el mismo tiempo que antes. Cinco personas de cada cien esperan más de 12 segundos.

Las peticiones llegan de forma desigual. Cuando llegan varias a la vez se forma una cola, y un servidor ocupado casi no tiene momentos libres para resolverla. Por eso se mantiene a propósito una reserva de potencia, y se encienden computadoras nuevas antes de que las anteriores estén del todo ocupadas.

## Qué se considera bueno

Jakob Nielsen, especialista en interfaces, señaló tres límites en 1993, y todavía se usan. Una respuesta en 0,1 segundos parece instantánea. Un retraso de hasta 1 segundo se nota, pero no interrumpe el hilo del pensamiento. A partir de 10 segundos la gente empieza a hacer otra cosa.

En un chat se suele apuntar a un segundo. Para sugerencias mientras se escribe, hasta eso es demasiado.

## Cómo se mide el resto de la respuesta

Después de la primera palabra la velocidad se mide con el tiempo por token. Se llama TPOT, *time per output token*. Si un modelo escribe 20 tokens por segundo, son 0,05 segundos por token, más rápido de lo que lee la mayoría de la gente.

El tiempo de toda la respuesta es fácil de calcular.

$$T = T_1 + (n - 1)\, t$$

Aquí $$T_1$$ es el tiempo hasta el primer token, $$n$$ es el número de tokens de la respuesta y $$t$$ es el tiempo por token. Por ejemplo, 0,5 segundos antes de la primera palabra y 300 tokens a 0,05 segundos dan 0,5 + 299 · 0,05 ≈ 15,5 segundos.

## Cómo acortar la espera

- **Acorte la petición.** Los ejemplos y documentos que no hacen falta cuestan tiempo en cada pregunta.
- **Ponga al principio lo que se repite.** Si mil peticiones empiezan con la misma instrucción, se lee una vez, y eso se llama [caché de prompts](/glossary/prompt-caching/).
- **Muestre las palabras a medida que aparecen**, sin esperar al final de la respuesta.
- **Compruebe el resultado también en las peticiones más lentas.** Con una carga del 80% la mitad de la gente espera menos de 0,7 segundos, pero una de cada veinte personas espera más de tres.
