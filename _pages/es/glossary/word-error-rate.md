---
layout: term
permalink: /es/glossary/word-error-rate/
term: word-error-rate
title: "Tasa de error de palabras"
aka: "Word error rate, WER"
seo_title: "WER, la tasa de error de palabras al reconocer el habla"
seo_description: "La tasa de error de palabras (WER) es la proporción de palabras en las que falló un programa que pasa el habla a texto. Cómo se cuenta y qué trampas tiene."
answer: "La tasa de error de palabras, WER, muestra lo bien que un programa convirtió el habla en texto. Su texto se compara con lo que se dijo en realidad, se cuentan las palabras cambiadas, perdidas y sobrantes, y el total se divide entre el número de palabras que se dijeron. Con una WER del 5% hay en promedio cinco errores por cada cien palabras. Cuanto más baja, mejor. Todos los errores pesan lo mismo, así que un «no» perdido cuesta igual que un «bueno» perdido."
draw:
  label: "Tasa de error en tres transcripciones de una indicación. Todo bien 0%, «diez» en lugar de «dos» 20%, dos palabras de más 40%."
  rows:
    - { name: "todo bien", width: 0, text: "0%", rest: true }
    - { name: "otro número", width: 20, text: "20%" }
    - { name: "sobran 2", width: 40, text: "40%" }
  note: "Tres transcripciones de la indicación «tome dos tabletas después de la cena». La segunda, con diez en lugar de dos, es peligrosa, y a la tercera solo le sobran palabras, pero su tasa de error es el doble."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Los errores de Whisper contados en grabaciones reales en dos idiomas"
sources:
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [mel-spectrogram, bleu, recall, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-word-error-rate.png
og_image_alt: "WER, la tasa de error de palabras al reconocer el habla"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se calcula la tasa de error

Hay tres clases de errores. Una palabra puede cambiarse por otra, perderse o añadirse.

$$\text{WER} = \frac{S + D + I}{N}$$

$$S$$ es cuántas palabras se cambiaron (*substitutions*), $$D$$, cuántas se perdieron (*deletions*), $$I$$, cuántas se añadieron (*insertions*), y $$N$$, cuántas palabras se dijeron en realidad.

Primero los dos textos se alinean de modo que haya la menor cantidad posible de errores. Supongamos que se perdió la primera palabra. Si las palabras se compararan simplemente por su posición, todo lo que sigue quedaría desplazado y contaría como error. Con la mejor alineación es un solo error.

Si hay más errores que palabras dichas, la WER pasa del 100%. Ocurre cuando un programa inventa texto durante un silencio.

## Cinco transcripciones

```python
def compare(said, heard):
    a, b = said.split(), heard.split()
    cost = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i][j] = min(cost[i - 1][j] + 1,                             # a word was lost
                             cost[i][j - 1] + 1,                             # a word was added
                             cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]))    # the same word or another one
    return cost[-1][-1], len(a)

pairs = [("take two tablets after dinner", "take two tablets after dinner"),
         ("take two tablets after dinner", "take ten tablets after dinner"),
         ("take two tablets after dinner", "take two tablets after the dinner please"),
         ("do not take it with milk", "do take it with milk"),
         ("I will come at 8 o'clock", "i'll come at eight o'clock")]
for said, heard in pairs:
    errors, words = compare(said, heard)
    print(f"{errors} errors in {words} words   WER {errors / words:4.0%}   {heard}")
```

<pre class="gl-out" markdown="0"><code>0 errors in 5 words   WER   0%   take two tablets after dinner
1 errors in 5 words   WER  20%   take ten tablets after dinner
2 errors in 5 words   WER  40%   take two tablets after the dinner please
1 errors in 6 words   WER  17%   do take it with milk
3 errors in 6 words   WER  50%   i'll come at eight o'clock</code></pre>

La función llena una tabla en la que cada casilla dice con cuántos errores se puede convertir el comienzo de un texto en el comienzo del otro. La respuesta está en la última casilla.

Cada línea de la salida muestra cuántos errores hay (*errors*), cuántas palabras se dijeron (*words*), la WER y el texto que escribió el programa. La primera es la transcripción correcta, «tome dos tabletas después de la cena». En la segunda el programa oyó *ten*, «diez», en lugar de *two*, «dos». Es un error, el 20%. En la cuarta perdió *not*, «no», y la prohibición de tomar el medicamento con leche se volvió un consejo, pero la tasa es solo del 17%. En la tercera el sentido se conservó, solo se añadieron dos palabras, y la tasa es del 40%. La WER no sabe qué palabras importan.

En la última línea, «vendré a las 8», todo se oyó bien y solo cambia la escritura. El programa puso la forma corta *I’ll* en lugar de *I will* y la palabra *eight* en lugar de la cifra *8*. Según la cuenta son tres errores en seis palabras.

## Escriba los dos textos de la misma forma

Antes de contar, los dos textos se escriben igual, en minúsculas, sin signos de puntuación, con los números en cifras y con las formas cortas como *I’ll* escritas completas. A eso se le llama normalización. En nuestro curso probamos Whisper, un programa de OpenAI que convierte el habla en texto. Su modelo más pequeño tuvo en una frase una WER del 100%, porque el texto correcto estaba escrito en mayúsculas, y después de normalizar quedó en el 7%.

Por eso, al comparar números de dos artículos, mire cómo se prepararon los textos.

## Qué tasa de error se considera buena

Depende de la grabación. Cuando alguien lee en inglés en voz alta en una habitación tranquila, los mejores programas fallan hoy en un 1–2% de las palabras. En una charla de varias personas, en una calle ruidosa o en un idioma poco común puede ser un 20% o más.

En nuestro curso probamos Whisper de cuatro tamaños con 200 grabaciones en inglés y 200 en ruso. El más pequeño cometió un 6,7% de errores en inglés y un 35,3% en ruso. El más grande, large-v3-turbo, cometió un 2,0% en inglés y un 3,8% en ruso.

Para el chino y el japonés, que no separan las palabras con espacios, los errores se cuentan por caracteres. Esa medida se llama CER (*character error rate*, tasa de error de caracteres). Si importan ciertas palabras, como nombres, dosis o sumas de dinero, cuente aparte los errores en ellas.
