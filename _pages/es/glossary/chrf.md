---
layout: term
permalink: /es/glossary/chrf/
term: chrf
title: "chrF"
aka: "chrF++, métrica chrF"
seo_title: "chrF, una nota de traducción que cuenta letras"
seo_description: "chrF puntúa una traducción automática por los trozos de palabra que comparte con una humana. Por qué conviene a lenguas con muchas terminaciones, y código."
answer: "chrF es una puntuación de la traducción automática que se fija en las letras que comparte con una traducción humana. Un programa toma todos los trozos de una a seis letras y mira cuántos están en los dos textos. Si la palabra correcta lleva una terminación equivocada, chrF quita poco, mientras que un conteo por palabras lo considera un fallo completo. Por eso se usa con lenguas en las que las palabras cambian mucho, como el ruso, el alemán, el finés o el turco."
draw:
  label: "La nota de una frase alemana con una terminación equivocada. Por letras 86, por palabras 65."
  rows:
    - { name: "por letras", width: 86, text: "86" }
    - { name: "por palabras", width: 65, text: "65", rest: true }
  note: "Una frase alemana en la que a un verbo le falta una letra. El conteo por letras le da 86 puntos de 100, y el conteo por palabras enteras, 65."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "chrF y BLEU calculadas a mano con palabras rusas de distinta terminación"
sources:
  - "Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT."
near: [bleu, comet, f1, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-chrf.png
og_image_alt: "chrF, una nota de traducción que cuenta letras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué contar letras

En inglés una palabra tiene pocas formas, por ejemplo *cat* y *cats*, «gato» y «gatos». Un verbo español tiene decenas, y un sustantivo finés, cientos. Si un modelo eligió la palabra correcta, pero se equivocó en la terminación, el conteo por palabras enteras ve dos palabras distintas. Así cuenta [BLEU](/glossary/bleu/), la métrica más conocida de la traducción automática.

chrF la propuso Maja Popović en 2015. La métrica corta el texto en trozos de una, dos, tres y así hasta seis letras. «Examinó» y «examinaba» comparten muchos trozos, así que se cuentan como bastante parecidas.

## La fórmula de chrF

$$\text{chrF} = \frac{(1 + \beta^2)\, P \, R}{\beta^2 P + R}$$

$$P$$ es la proporción de trozos de la traducción que también están en la referencia, la traducción humana. $$R$$ es la proporción de trozos de la referencia que están en la traducción. Si en la traducción falta algo, $$R$$ baja. La letra $$\beta$$ fija qué importa más, y suele ser 2, así que lo que falta cuesta más que lo que sobra. El resultado se multiplica por 100.

## Tres traducciones al alemán

La referencia es *der Arzt untersuchte die Kinder*, «el médico examinó a los niños».

```python
from collections import Counter

def share(translation, reference, longest):
    precision = recall = 0
    for n in range(1, longest + 1):
        a = Counter(tuple(translation[i:i + n]) for i in range(len(translation) - n + 1))
        b = Counter(tuple(reference[i:i + n]) for i in range(len(reference) - n + 1))
        same = sum((a & b).values())
        precision += same / max(1, sum(a.values())) / longest
        recall += same / max(1, sum(b.values())) / longest
    return 100 * 5 * precision * recall / max(1e-9, 4 * precision + recall)      # recall counts twice as much

reference = "der Arzt untersuchte die Kinder"
for text in ("der Arzt untersucht die Kinder", "der Arzt untersuchte ein Kind", "der Zug hat Verspätung"):
    letters = share(text.replace(" ", ""), reference.replace(" ", ""), 6)
    words = share(text.split(), reference.split(), 2)
    print(f"by characters {letters:4.0f}   by words {words:4.0f}   {text}")
```

<pre class="gl-out" markdown="0"><code>by characters   86   by words   65   der Arzt untersucht die Kinder
by characters   72   by words   55   der Arzt untersuchte ein Kind
by characters   14   by words   10   der Zug hat Verspätung</code></pre>

En la salida va primero la nota por letras (*by characters*) y después la nota por palabras (*by words*), que cuenta palabras sueltas y parejas de palabras seguidas.

En la primera traducción falta una letra, y *untersuchte*, «examinó», se volvió *untersucht*, «examina». Por letras tiene 86 puntos. Por palabras tiene 65, porque una de las cinco palabras no coincide y estropea también las dos parejas de las que forma parte.

La segunda dice «el médico examinó a un niño». Por letras tiene 72. La tercera, «el tren va con retraso», no tiene nada que ver con el sentido de la referencia, pero aun así recibe 14 puntos, porque algunas letras y la palabra *der*, «el», coinciden por casualidad. Así que una nota de 14 no significa que el texto sea correcto en un 14%.

## Qué no ve chrF

chrF no entiende el significado. Si falta un «no», el significado pasa a ser el contrario, pero se quitan pocos puntos. En nuestra lección, las oraciones rusas a las que se les quitó la palabra «no» recibieron 84 puntos de media, y las traducciones correctas con otras palabras, solo 67.

En la cuarta lección de nuestro curso tomamos 15 sistemas de traducción, que forman 105 pares, y miramos en cuántos pares cada métrica elige como mejor el mismo sistema que los traductores profesionales. BLEU coincidió con ellos en 82 pares y chrF en 89. [COMET](/glossary/comet/), que es una red neuronal, coincidió en 93.

La variante chrF++ cuenta, además de las letras, palabras enteras y parejas de palabras. El programa sacreBLEU calcula las dos, y conviene usar ese programa para que los números se puedan comparar con los de otros.
