---
layout: term
permalink: /es/glossary/beam-search/
term: beam-search
title: Búsqueda en haz
aka: Beam search, búsqueda por haces
seo_title: Beam search, por qué le gana a la decodificación voraz
seo_description: "Cómo funciona beam search, para qué llevar varias versiones a la vez y por qué los chatbots no lo usan. Cinco pasos de GPT-2, uno por uno, y el código."
answer: La búsqueda en haz lleva varias frases a medias al mismo tiempo y en cada paso se queda con las más probables. Una palabra que al principio parecía peor que las demás gana tiempo para mostrar adónde lleva.
play:
  widths: [Un haz, Dos, Tres]
  step: Paso
  note: Todos los candidatos que GPT-2 evaluó en este paso. A la derecha está la probabilidad de la frase entera, y en color van los que siguen adelante. Un haz es una de las frases que el modelo desarrolla al mismo tiempo. Con un solo haz toma cada vez la palabra más probable, y eso se llama decodificación voraz.
draw:
  label: "Dos caminos después de Nobody knows what. El voraz pasa por the hell is going y termina en 0,028%, el otro por 's going to happen y termina en 0,46%."
  whole: "frase completa"
  note: "El número junto a cada línea es la probabilidad del siguiente token. En la bifurcación <em lang=en>the</em> es apenas un poco más probable que <em lang=en>’s</em>, y la búsqueda voraz lo elige. La otra rama termina en una frase mucho más probable."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Decodificación voraz, haces y corrección por longitud en el modelo traductor del curso"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Qué le dan los haces al reconocimiento del habla"
sources:
  - "Lowerre, B. T. (1976). *The Harpy speech recognition system* [Doctoral dissertation, Carnegie Mellon University]."
  - "Stahlberg, F., & Byrne, B. (2019). [On NMT search errors and model errors: cat got your tongue?](https://arxiv.org/abs/1908.10090) EMNLP."
  - "Koehn, P., & Knowles, R. (2017). [Six challenges for neural machine translation](https://arxiv.org/abs/1706.03872). First Workshop on Neural Machine Translation."
  - "Wu, Y., Schuster, M., Chen, Z., Le, Q. V., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
near: [greedy-decoding, nucleus-sampling, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-beam-search.png
og_image_alt: Beam search, por qué le gana a la decodificación voraz
last_modified_at: 2026-12-29
---

{% include glossary/beam-search.liquid %}

## Cómo apurarse y perder

GPT-2 tiene que continuar “Nobody knows”. La palabra más probable es *what*, luego *the*, luego *hell*, y después de cinco palabras tiene “Nobody knows what the hell is going”. En cada paso tomó la palabra más probable.

Ahora permitámosle desarrollar dos frases a la vez, es decir, démosle un segundo haz. Guarda una versión de repuesto con *’s*, que se ve peor, y llega a “Nobody knows what’s going to happen”. Esta frase es dieciséis veces más probable.

{% include glossary/beam-search-tree.liquid %}

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Nobody knows", return_tensors="pt").input_ids

def chance(ids):               # the product of the chances of the new words
    logs = model(ids[None]).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[1:, None])[prompt.shape[1] - 1:].sum().exp()

def search(beams, n):
    return model.generate(prompt, num_beams=beams, do_sample=False,
                          max_new_tokens=n, pad_token_id=50256)[0]

for beams in (1, 2, 3):
    ids = search(beams, 5)
    print(beams, tokenizer.decode(ids), f"{chance(ids):.3%}")

for beams in (1, 5):
    ids = search(beams, 40)
    print(beams, tokenizer.decode(ids).replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>1 Nobody knows what the hell is going 0.028%
2 Nobody knows what's going to happen 0.463%
3 Nobody knows what's going to happen 0.463%
1 Nobody knows what the hell is going on. "I'm not going to tell you what I'm going to do. I'm not going to tell you what I'm going to do. I'm
5 Nobody knows what's going to happen next, but it's going to be interesting to see what happens next," he said. "It's going to be interesting to see what happens next."</code></pre>

Cada línea empieza con el número de haces, y las tres primeras terminan con la probabilidad de la frase.

En el ajedrez pasa lo mismo. La primera jugada que parece mejor no siempre lleva a la mejor partida.

## Por qué no probarlo todo

Cinco palabras de un vocabulario de 50 257 tokens dan $$3 \cdot 10^{23}$$ versiones. La búsqueda en haz no promete hallar la mejor. Solo mira más a lo ancho que la decodificación voraz. Las frases terminadas las compara con este puntaje.

$$\text{puntaje}(y) = \frac{1}{\lvert y \rvert^{\alpha}} \sum_{t} \log p(y_t \mid y_{<t}, x)$$

Aquí $$p$$ es la probabilidad que el modelo da a un token, $$y$$ es la frase terminada, $$y_t$$ es su token número $$t$$, $$y_{<t}$$ es todo lo que hay antes y $$x$$ es el texto de origen. Se suman logaritmos porque la computadora redondearía a cero el producto de cien números pequeños. Y se divide entre la longitud $$\lvert y \rvert$$ elevada a $$\alpha$$ para que las frases largas no pierdan solo por ser largas. El número $$\alpha$$ se elige probando, y cuanto mayor es, más fuerte es la corrección. Cada palabra nueva solo puede bajar la probabilidad, así que sin corrección ganarían las respuestas más cortas.

## Cuántos haces usar

| Haces | Qué se obtiene |
|---|---|
| 1 | decodificación voraz, rápida |
| 4 o 5 | lo habitual en traducción y reconocimiento del habla |
| 50 o más | a menudo peor que con cinco |

La última fila parece un error, pero es correcta. En 2019 Felix Stahlberg y Bill Byrne llevaron la búsqueda hasta el final y encontraron, para cada frase, la traducción más probable de todas. En más de la mitad de los casos era una línea vacía. El subtítulo de su artículo le pregunta al modelo si le comieron la lengua los ratones.

Resulta que una búsqueda incompleta salva al modelo de sus propias preferencias.

## Por qué los chatbots no la usan

Mire las dos últimas líneas de la salida. La decodificación voraz empieza a dar vueltas al cabo de un par de frases. Cinco haces hallaron un texto más probable, y da vueltas exactamente igual. En una conversación libre, la continuación más probable suele ser también la más aburrida, y buenas respuestas hay varias. Por eso los chatbots eligen la palabra siguiente al azar entre las más probables, casi siempre [con top-p](/glossary/nucleus-sampling/).

Los haces sirven donde la respuesta correcta es casi única: una traducción, una transcripción, el pie de una foto. Además son caros. Con cinco haces el modelo escribe cinco textos a la vez, y cada uno necesita su propia [caché KV](/glossary/kv-cache/), es decir, su memoria de lo leído.

## De dónde salió

Del reconocimiento del habla. En 1976 Bruce Lowerre defendió en Carnegie Mellon una tesis sobre Harpy, un sistema que entendía unas mil palabras. La máquina no alcanzaba a revisar todas las frases posibles, y Lowerre le dejó un haz angosto con las mejores.
