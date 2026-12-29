---
layout: term
permalink: /es/glossary/perplexity/
term: perplexity
title: Perplejidad
aka: Perplexity
seo_title: Perplejidad de un modelo de lenguaje y cómo se calcula
seo_description: "Qué es la perplejidad, cómo calcularla en PyTorch y por qué no se compara entre modelos distintos. La fórmula y tres frases que sorprendieron a GPT-2."
answer: La perplejidad muestra cuánto sorprende un texto al modelo. Si es 13, es como si en cada paso hubiera elegido entre trece tokens (palabras o trozos de palabras) igual de probables. Cuanto más bajo el número, mejor sabía el modelo lo que venía.
play:
  kinds:
    - { id: famous, name: Hamlet }
    - { id: plain, name: Un gato en la alfombra }
    - { id: mixed, name: Las mismas palabras revueltas }
  says: "A «{token}» GPT-2 le daba una probabilidad del {p}. Por su cuenta habría puesto «{best}»."
  same: "GPT-2 adivinó «{token}». Le daba un {p}."
  value: Perplejidad
  read: Como si eligiera entre
  note: Cuanto más intenso el color, más sorprendió el token a GPT-2. Presione cualquiera. A Hamlet lo leyó, está claro, a un gato en la alfombra se lo puede imaginar, y las palabras revueltas lo desesperan.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La perplejidad de un traductor entrenado desde cero"
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "Con qué se juzga una traducción además de la pérdida"
sources:
  - "Jelinek, F., Mercer, R. L., Bahl, L. R., & Baker, J. K. (1977). [Perplexity, a measure of the difficulty of speech recognition tasks](https://doi.org/10.1121/1.2016299). *Journal of the Acoustical Society of America*, 62(S1), S63."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [cross-entropy, label-smoothing, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-perplexity.png
og_image_alt: Perplejidad de un modelo de lenguaje y cómo se calcula
last_modified_at: 2026-12-29
---

{% include glossary/perplexity.liquid %}

## La fórmula

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \ln p(w_i \mid w_1, \dots, w_{i-1})\right)$$

Aquí $$w_i$$ es el token número $$i$$, $$N$$ es el número de tokens y $$p$$ es la probabilidad que el modelo dio a ese token cuando conocía todo lo anterior. En el exponente queda la penalización media por token. Se llama entropía cruzada, y es la misma pérdida que se reduce al entrenar un modelo de lenguaje. Por eso no hay que calcular nada más, basta con aplicar la exponencial a la pérdida.

En nuestro curso hay un [modelo traductor](/blog/2026/transformers-from-scratch-03-training/). Su pérdida es 1,063, y su perplejidad, 2,9.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def perplexity(text):
    ids = tokenizer(tokenizer.bos_token + text, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss  # mean of −ln p
    return math.exp(loss)

print(f"{perplexity('To be, or not to be, that is the question.'):.1f}")
print(f"{perplexity('The cat sat on the mat and fell asleep.'):.1f}")
print(f"{perplexity('mat the asleep on and cat sat fell The.'):,.0f}")
```

<pre class="gl-out" markdown="0"><code>12.8
46.6
5,768</code></pre>

Son las perplejidades de tres frases, por orden, Hamlet, el gato en la alfombra y las mismas palabras desordenadas. El último número es mayor que cinco mil; su coma separa los miles.

## Cómo leer el número

| Perplejidad | Qué significa |
|---|---|
| 1 | el modelo sabía cada token de antemano |
| 12,8 | Hamlet, a ojos de GPT-2 |
| 50 257 | todos los tokens del vocabulario de GPT-2 le parecen igual de probables, y adivina a ciegas |

Se puede hacer peor que a ciegas, si el modelo apuesta con firmeza por el token equivocado.

## Cuándo no se puede comparar

- **Los vocabularios son distintos.** Un modelo corta la palabra en tres tokens y otro la toma entera. El primero promedia por trozos y el segundo por palabras enteras, y esos promedios no se pueden comparar.
- **Los textos son distintos.** Un parte meteorológico es más previsible que un poema, sea cual sea el modelo.
- **Le interesa la calidad de las respuestas.** Los autores del transformer usaron el [suavizado de etiquetas](/blog/2026/transformers-from-scratch-03-training/#4-the-loss-smoothed), que acostumbra al modelo a no estar nunca del todo seguro de una palabra. La perplejidad empeoró y las traducciones mejoraron. Un modelo puede adivinar palabras de maravilla y no decir la verdad.

## De dónde salió

La inventaron en 1977 en IBM, donde Frederick Jelinek y sus colegas enseñaban a las máquinas a reconocer el habla. Necesitaban un número que dijera qué tan difícil es la tarea misma. Un vocabulario de mil palabras puede ser fácil, si la siguiente es casi siempre evidente.
