---
layout: term
permalink: /es/glossary/surprisal/
term: surprisal
title: "Sorpresa"
aka: "Surprisal, autoinformación, sorpresa en bits"
seo_title: "Sorpresa en bits, cómo se mide lo inesperado"
seo_description: "La sorpresa convierte la probabilidad de un suceso en un número. Cuanto más raro, mayor es. La fórmula, un ejemplo con GPT-2 y el tiempo de lectura."
answer: "La sorpresa es un número que muestra lo inesperado que fue un suceso. Si algo iba a ocurrir casi con seguridad, es cercana a cero, y cuanto más raro es el suceso, mayor es. Suele medirse en bits. Un bit es la sorpresa de que salga cara al lanzar una moneda, y diez bits corresponden a un suceso que ocurre más o menos una vez de cada mil. El número depende de quién hace el pronóstico. Lo que para un recién llegado es una novedad puede no sorprender nada a quienes viven allí."
draw:
  label: "Sorpresa de la última palabra para el modelo GPT-2. Pan con mantequilla 4,3 bits, con miel 9,7, con calcetines 13,9."
  rows:
    - { name: "mantequilla", width: 31, text: "4,3 bits", rest: true }
    - { name: "miel", width: 70, text: "9,7 bits" }
    - { name: "calcetines", width: 100, text: "13,9 bits" }
  note: "Cuánto sorprendió al modelo de lenguaje GPT-2 la última palabra de la frase inglesa «En la cocina untó el pan caliente con…». Cuantos más bits, más inesperada es la palabra."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Por qué Friston cree que los seres vivos evitan la sorpresa"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Kutas, M., & Hillyard, S. A. (1980). [Reading senseless sentences: brain potentials reflect semantic incongruity](https://doi.org/10.1126/science.7350657). Science, 207, 203–205."
  - "Smith, N. J., & Levy, R. (2013). [The effect of word predictability on reading time is logarithmic](https://doi.org/10.1016/j.cognition.2013.02.013). Cognition, 128(3), 302–319."
near: [cross-entropy, perplexity, free-energy-principle, brier-score]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-surprisal.png
og_image_alt: "Sorpresa en bits, cómo se mide lo inesperado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De la probabilidad a los bits

$$S = -\log_2 p$$

$$p$$ es la probabilidad del suceso, y $$S$$, su sorpresa en bits. El logaritmo cuenta cuántas veces hay que reducir 1 a la mitad para llegar a esa probabilidad. Cada vez suma un bit.

| Suceso | Probabilidad | Sorpresa |
|---|---|---|
| mañana saldrá el sol | casi 1 | casi 0 |
| sale cara al lanzar una moneda | 1/2 | 1 bit |
| sale un seis al tirar un dado | 1/6 | 2,6 bits |
| diez caras seguidas | 1/1024 | 10 bits |

¿Para qué hace falta el logaritmo? Con él las sorpresas se suman. Las probabilidades de sucesos independientes habría que multiplicarlas, y sus bits simplemente se suman. Diez monedas dan diez bits.

En 1948 Claude Shannon construyó sobre esta idea la teoría de la información. Cuanto más inesperado es un mensaje, más bits hacen falta para transmitirlo, y lo que ya se sabe de antemano no hace falta transmitirlo.

## Pan con calcetines

En 1980 Marta Kutas y Steven Hillyard dieron a unas personas frases con un final extraño, «Untó el pan caliente con calcetines». Unos 0,4 segundos después de la palabra extraña aparecía una onda grande en la actividad eléctrica del cerebro. Hoy se conoce como N400.

Veamos cuánto sorprende una frase parecida a un modelo de lenguaje. Está en inglés y dice «Era su primer día de trabajo. En la cocina untó el pan caliente con…».

```python
import math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def bits(text):                                              # the surprise of every word in bits
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logp = model(ids).logits.log_softmax(-1)
    words = []
    for i in range(1, ids.shape[1]):
        piece, s = tokenizer.decode(ids[0, i]), -logp[0, i - 1, ids[0, i]].item() / math.log(2)
        if piece.startswith(" "): words.append([piece.strip(), s])
        else: words[-1][0] += piece; words[-1][1] += s       # a word of several pieces, the surprise adds up
    return words

for last in ("butter", "honey", "socks"):
    word, s = bits(f"It was his first day at work. In the kitchen he spread the warm bread with {last}")[-1]
    print(f"{word:8} {s:5.1f} bits   one time in {2 ** s:,.0f}")
```

<pre class="gl-out" markdown="0"><code>butter     4.3 bits   one time in 20
honey      9.7 bits   one time in 822
socks     13.9 bits   one time in 15,014</code></pre>

*Butter*, «mantequilla», da 4,3 bits, el modelo la escribiría una vez de cada 20 (*one time in 20*). *Honey*, «miel», da 9,7, y *socks*, «calcetines», 13,9, una vez de cada quince mil (en *15,014* la coma separa los miles). El modelo nunca ha visto pan ni calcetines. Todo lo que sabe viene de los textos con los que se entrenó.

## Dónde se usa

**En los estudios sobre la lectura.** Las personas se detienen más en las palabras inesperadas. En 2013 Nathaniel Smith y Roger Levy mostraron que cada bit adicional suma más o menos el mismo tiempo. Con los bits de un modelo de lenguaje se puede predecir dónde se frenará la mirada de quien lee.

**En el entrenamiento de modelos de lenguaje.** La sorpresa media de la palabra siguiente es el [error](/glossary/cross-entropy/) que se reduce al entrenar. Si esos bits se convierten en un número de opciones igual de probables entre las que duda el modelo, se obtiene la [perplejidad](/glossary/perplexity/).

**En las teorías del cerebro.** Según el [principio de energía libre](/glossary/free-energy-principle/), los seres vivos procuran quedarse en estados que para ellos son esperables. Para un pez eso significa estar en el agua.

## Qué no significa

La sorpresa en bits y el sentimiento de sorpresa son cosas distintas. Cualquier mano de 13 cartas tiene una sorpresa enorme, unos 39 bits, pero no nos asombramos en cada reparto, porque no esperábamos nada concreto. Según una hipótesis, para el sentimiento importa si tuvimos que cambiar nuestra idea del mundo.

Tampoco dice nada de la importancia ni de la verdad. Un conjunto de letras al azar es muy inesperado para un modelo, y no tiene ningún sentido.
