---
layout: term
permalink: /es/glossary/markov-chain/
term: markov-chain
title: "Cadena de Márkov"
aka: "Markov chain, proceso de Márkov"
seo_title: "Cadena de Márkov, de las letras de Pushkin a los chats"
seo_description: "En una cadena de Márkov el paso siguiente depende solo de dónde se está ahora. El recuento de 20 000 letras en Python, PageRank y los modelos de lenguaje."
answer: "Una cadena de Márkov es un proceso en el que el paso siguiente depende solo del estado actual. No importa cómo se llegó a él. Así se pueden describir el tiempo de mañana, un paseo por páginas web o la letra siguiente de un texto. Si la cadena corre mucho tiempo, olvida dónde empezó, y cada estado recibe una proporción constante. El propio Márkov probó una cadena así con las letras de un poema, y es una antepasada lejana de los modelos de lenguaje."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Qué significa predecir la palabra siguiente"
sources:
  - "Markov, A. A. (2006). [An example of statistical investigation of the text Eugene Onegin concerning the connection of samples in chains](https://doi.org/10.1017/S0269889706001074). Science in Context, 19(4), 591–600. First published in Russian in 1913."
  - "Page, L., Brin, S., Motwani, R., & Winograd, T. (1999). [The PageRank citation ranking: bringing order to the web](https://web.archive.org/web/2024/http://ilpubs.stanford.edu:8090/422/). Stanford InfoLab."
near: [conditional-probability, gpt, matrix-multiplication, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-markov-chain.png
og_image_alt: "Cadena de Márkov, de las letras de Pushkin a los chats"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/markov-chain.liquid %}

## 20 000 letras a mano

En 1913 el matemático ruso Andréi Márkov tomó «Eugenio Oneguin», la novela en verso de Pushkin, y copió sus primeras 20 000 letras. Luego contó a mano las vocales, las consonantes y sus vecinas. Quería mostrar que la ley de los grandes números, según la cual las proporciones se estabilizan con el tiempo, también funciona cuando los sucesos dependen unos de otros.

Esto fue lo que obtuvo. Las vocales forman el 43% del texto. Pero después de una vocal viene otra vocal solo en el 12,8% de los casos, y después de una consonante, en el 66,3%. Así que las letras dependen unas de otras, cada una influye en la siguiente.

## Dejemos correr la cadena

Ahora olvidemos el poema y quedémonos solo con estos dos números. En cada paso miramos la última letra y elegimos la siguiente al azar, con las probabilidades de Márkov.

```python
import random

# Markov's own counts in "Eugene Onegin": the chance that the next letter is a vowel
after = {"vowel": 0.128, "consonant": 0.663}

random.seed(0)
letter, vowels = "vowel", 0
for step in range(1, 1_000_001):
    letter = "vowel" if random.random() < after[letter] else "consonant"
    vowels += letter == "vowel"
print("share of vowels in the chain", round(vowels / step, 3))
print("Markov counted              ", 8638 / 20000)

for start in ("vowel", "consonant"):
    chance = float(start == "vowel")
    path = []
    for _ in range(5):
        chance = chance * after["vowel"] + (1 - chance) * after["consonant"]
        path.append(round(chance, 3))
    print(f"chance of a vowel, start from a {start:9}", path)
```

<pre class="gl-out gl-told" markdown="0"><code>share of vowels in the chain 0.432
Markov counted               0.4319
chance of a vowel, start from a vowel     [0.128, 0.595, 0.345, 0.478, 0.407]
chance of a vowel, start from a consonant [0.663, 0.308, 0.498, 0.397, 0.451]</code></pre>

*Vowel* es vocal, *consonant*, consonante, *share of vowels*, la proporción de vocales, y *chance of a vowel, start from*, la probabilidad de una vocal si se empieza por cada tipo de letra. En un millón de pasos la cadena tiene un 43,2% de vocales, igual que el poema. Nadie le dijo ese número. Salió solo de la regla para un paso.

Las dos últimas líneas muestran cómo la cadena olvida su comienzo. Si empieza con una vocal, la letra siguiente es vocal con probabilidad 0,128, y la que va después, con 0,595. Desde una consonante la serie es muy distinta, 0,663 y 0,308. En el quinto paso las dos series ya se han acercado, 0,407 y 0,451, y ambas van hacia 0,432.

## Cómo se escribe

$$P(x_{t+1} \mid x_t, x_{t-1}, \dots, x_1) = P(x_{t+1} \mid x_t)$$

Aquí $$x_t$$ es el estado en el paso $$t$$, y la línea vertical se lee «dado que». A la izquierda está la probabilidad del paso siguiente cuando se conoce todo el pasado. A la derecha solo se conoce el último estado. La igualdad dice que el resto del pasado no añade nada.

Todas las probabilidades se ponen en una tabla donde la fila es el estado actual y la columna, el siguiente. Para mirar dos pasos adelante, la tabla se multiplica por sí misma. Es una [multiplicación de matrices](/glossary/matrix-multiplication/) común.

## Dónde se usa

**La búsqueda en internet.** El primer Google ordenaba las páginas con una cadena. Imagine a alguien que hace clic sin fin en enlaces al azar. La proporción de tiempo que pasa en una página es su peso.

**El lenguaje.** Antes de las redes neuronales los teléfonos sugerían la palabra siguiente a partir de las una o dos últimas. Un [modelo de lenguaje](/glossary/gpt/) moderno también da probabilidades para la palabra siguiente, solo que mira miles de palabras atrás. Si llamamos estado a toda la [ventana de contexto](/glossary/context-window/), también es una cadena de Márkov, con una cantidad monstruosa de estados.

**Las imágenes.** Los [modelos de difusión](/glossary/diffusion-model/) añaden ruido paso a paso, y cada paso depende solo de la imagen anterior.

**Las probabilidades difíciles.** A veces las probabilidades no se pueden calcular directamente. Entonces se construye una cadena cuyas proporciones constantes sean iguales a ellas, se la deja correr y se cuenta por dónde pasa más y por dónde menos. Es el método MCMC, una de las herramientas principales de la estadística.

## Dónde falla la versión simple

Una cadena que recuerda una palabra escribe frases en las que dos vecinas cualesquiera encajan, pero el conjunto no tiene sentido. En «las llaves que dejé ayer en la cocina han desaparecido» el verbo depende de una palabra que está siete lugares antes. Por eso hizo falta la [atención](/glossary/self-attention/), que puede mirar cualquier palabra del pasado.
