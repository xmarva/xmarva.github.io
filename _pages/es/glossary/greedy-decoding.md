---
layout: term
permalink: /es/glossary/greedy-decoding/
term: greedy-decoding
title: "Decodificación voraz"
aka: "Greedy decoding, búsqueda voraz"
seo_title: "Decodificación voraz, tomar siempre lo más probable"
seo_description: "La decodificación voraz toma en cada paso la palabra más probable. Por qué es cómoda, por qué cae en bucles y pierde frases mejores, con código en GPT-2."
answer: "La decodificación voraz, o greedy decoding, es la forma más sencilla de obtener un texto de un modelo de lenguaje. En cada paso el modelo da una probabilidad a cada continuación posible, y se toma la más probable. La elección ya no se cambia después. Por eso la misma pregunta da normalmente la misma respuesta, lo que es cómodo en cálculos y código. En los textos largos suele caer en un bucle y repetir una frase."
draw:
  label: "Dos continuaciones de She put the letter in. La forma voraz encuentra the mail, con una probabilidad del 3,3%, y front of tiene un 5,4%."
  rows:
    - { name: "the mail", width: 62, text: "3,3%", rest: true }
    - { name: "front of", width: 100, text: "5,4%" }
  note: "Dos continuaciones de <em>She put the letter in</em> («puso la carta…») y sus probabilidades para el modelo GPT-2. La forma voraz elige <em>the mail</em> («en el correo»), aunque <em>front of</em> («delante de») es más probable en conjunto."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La forma voraz junto a una búsqueda que guarda varias opciones"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR 2020."
near: [beam-search, nucleus-sampling, softmax, speculative-decoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-greedy-decoding.png
og_image_alt: "Decodificación voraz, tomar siempre lo más probable"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

Un modelo de lenguaje escribe el texto trozo a trozo. Esos trozos se llaman [tokens](/glossary/token/), y cada uno es una palabra o parte de una palabra. Antes de cada paso el modelo da una probabilidad a cada token que conoce. GPT-2, un modelo de lenguaje pequeño de 2019, conoce unos 50 000.

La decodificación voraz toma el token con la mayor probabilidad, lo añade al texto y pasa al paso siguiente. Se llama voraz porque en cada paso toma lo mejor que ve en ese momento y no piensa en lo que viene después.

## Dónde se pierde la mejor frase

Comprobemos si la primera palabra más probable lleva a la frase más probable. Tomamos el comienzo de una oración, miramos el par de tokens voraz y lo comparamos con el mejor par, que hallamos recorriendo los 300 primeros tokens más probables.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def chances(texts):  # the probabilities of the next token
    with torch.no_grad():
        return gpt2(texts).logits[:, -1].softmax(-1)

for start in ("The nicest thing about the house is", "She put the letter in",
              "In the morning he went to", "The dog ran after"):
    ids = tokenizer(start, return_tensors="pt").input_ids
    first = chances(ids)[0]
    values, tokens = first.topk(300)                    # 300 likeliest first tokens
    texts = torch.cat([ids.repeat(300, 1), tokens[:, None]], dim=1)
    second, following = chances(texts).max(-1)          # the best second one for each
    both = values * second
    best = both.argmax()
    pair = lambda i: tokenizer.decode([tokens[i], following[i]])
    print(f"{start} ...")
    print(f"   greedy {pair(0)!r:18} {values[0]:.1%} x {second[0]:.1%} = {both[0]:.2%}")
    print(f"   best   {pair(best)!r:18} {values[best]:.1%} x {second[best]:.1%} = {both[best]:.2%}")
```

<pre class="gl-out" markdown="0"><code>The nicest thing about the house is ...
   greedy ' that it'         30.3% x 33.3% = 10.10%
   best   ' that it'         30.3% x 33.3% = 10.10%
She put the letter in ...
   greedy ' the mail'        18.0% x 18.6% = 3.34%
   best   ' front of'        5.4% x 99.5% = 5.41%
In the morning he went to ...
   greedy ' the house'       24.2% x 3.2% = 0.79%
   best   ' bed and'         7.7% x 24.3% = 1.86%
The dog ran after ...
   greedy ' the dog'         29.5% x 14.0% = 4.12%
   best   ' him,'            16.1% x 32.0% = 5.14%</code></pre>

La probabilidad de un par es el producto de dos números, la del primer token y la del segundo después de él. En *She put the letter in* («puso la carta…») la forma voraz (*greedy*) toma *the*, que tiene un 18,0%. Después pueden venir muchas palabras distintas, y la más probable, *mail* («correo»), tiene solo un 18,6%. El par obtiene un 3,34%.

La palabra *front* parecía peor en el primer paso, con un 5,4%. Pero después de ella casi siempre viene *of*, con un 99,5%, juntas significan «delante de», y el par obtiene un 5,41%. El programa multiplica los números antes de redondearlos para imprimirlos. Es el mejor par (*best*). La forma voraz no puede hallarlo, porque ya eligió *the* y nunca vuelve atrás.

En las dos últimas oraciones, «por la mañana él fue a…» y «el perro corrió tras…», la forma voraz también dejó escapar un par mejor. En la primera, «lo más agradable de la casa es…», las dos dieron el mismo. Así que una elección voraz no siempre se equivoca, solo que no garantiza nada.

Para que estos fallos sean más raros se pueden guardar varias opciones a la vez. Eso se llama [búsqueda en haz](/glossary/beam-search/).

## Los bucles

El segundo problema se ve en los textos largos. Aquí GPT-2 continúa dos veces la frase «El viejo abrió la puerta y…», primero de forma voraz (*greedy*) y después eligiendo cada token al azar (*random*) entre los más probables, los que juntos suman el 90% de la probabilidad.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("The old man opened the door and", return_tensors="pt").input_ids

for name, choice in (("greedy", dict(do_sample=False)),
                     ("random", dict(do_sample=True, top_p=0.9))):
    torch.manual_seed(1)
    out = gpt2.generate(ids, max_new_tokens=60, pad_token_id=50256, **choice)
    print(name, "|", " ".join(tokenizer.decode(out[0]).split()))
```

<pre class="gl-out gl-told" markdown="0"><code>greedy | The old man opened the door and saw the man in the black suit and the man in the white suit. He said, "I am the man who has been sent to you. I am the man who has been sent to you by the Lord. I am the man who has been sent to you by the Lord. I am
random | The old man opened the door and said, "Come in, you little old man, I am afraid we are going to be in trouble at the moment." I laughed and said, "Surely you are kidding me. You don't really want us to be in trouble, do you?" He said, "No,</code></pre>

El texto voraz se quedó atascado en *I am the man who has been sent to you by the Lord*, «soy el hombre que el Señor le ha enviado». Cada repetición hace la frase aún más probable para el modelo, porque ya está en el texto, y no hay salida. El texto al azar tampoco tiene mucho sentido, pero no repite una y otra vez la misma frase.

En 2019 Ari Holtzman y sus colegas mostraron que los textos humanos no son así. La gente elige a menudo palabras que no eran las más probables, y un texto hecho solo de las más probables suena aburrido y se repite. Propusieron elegir al azar entre las palabras probables, y eso se llama [nucleus sampling](/glossary/nucleus-sampling/).

## Cuándo elegirla

| Tarea | Qué usar |
|---|---|
| Sacar una fecha o un importe de un documento | la forma voraz |
| Clasificar correos por tema | la forma voraz |
| Escribir código o resolver un problema en un intento | la forma voraz o una temperatura baja |
| Un cuento, una carta, una conversación | la elección al azar |

En los ajustes de los modelos de lenguaje la forma voraz suele activarse poniendo la [temperatura](/glossary/softmax/) en cero. Este número fija cuánto se deja al azar. Incluso así, las respuestas de un servicio grande pueden diferir a veces un poco, porque allí los números se suman en un orden variable, y el redondeo da sumas algo distintas.
