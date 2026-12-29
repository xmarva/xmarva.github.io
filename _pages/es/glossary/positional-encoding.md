---
layout: term
permalink: /es/glossary/positional-encoding/
term: positional-encoding
title: Codificación posicional
aka: Positional encoding, codificación sinusoidal de la posición
seo_title: Codificación posicional, por qué seno y coseno
seo_description: "Cómo sabe un transformer el orden de las palabras. La fórmula con seno y coseno, por qué no basta el seno, una prueba en PyTorch y qué usan BERT y Llama."
answer: La codificación posicional le dice a un transformer, la red neuronal en la que se basan los modelos de lenguaje, en qué lugar está cada palabra. En él las palabras intercambian información mediante la atención, y esta no nota su orden. Por eso al vector de cada palabra se le suma otro, hecho con senos y cosenos de su número.
play:
  both: Seno y coseno
  sine: Solo seno
  table: Las posiciones van de izquierda a derecha, con los senos arriba y los cosenos abajo
  alike: Cuánto se parece la posición elegida a las demás
  position: Posición
  place: Posición
  says_both: "La posición {p} tiene una similitud de {own} consigo misma y de {next} con su vecina. Mueva el control y los números no cambian."
  says_sine: "La posición {p} tiene una similitud de {own} consigo misma y de {next} con su vecina. Mueva el control y los números cambian."
  says_zero: Al principio todos los senos valen cero. La posición 0 no se parece a ninguna, ni siquiera a sí misma.
  note: La similitud es la misma que usa la atención, el producto escalar de dos vectores. Cada vector tiene 256 números, como en el traductor del curso. Los senos y los cosenos del vector cambian a distintas velocidades. La imagen muestra la mitad más rápida; los demás casi no cambian en un tramo así.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "El orden de las palabras en código y en imágenes"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Cómo los senos dejaron su lugar a RoPE"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv."
near: [rope, embedding, self-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-positional-encoding.png
og_image_alt: Codificación posicional, por qué seno y coseno
last_modified_at: 2026-12-29
---

{% include glossary/positional-encoding.liquid %}

## La fórmula

$$PE_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right) \qquad PE_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$$

El vector se llena por pares, y cada par tiene el seno y el coseno de un mismo ángulo. Aquí $$p$$ es el número de la palabra, $$i$$ el del par y $$d$$ la longitud del vector. En el primer par el ángulo crece un radián con cada palabra; en el último casi no cambia.

Juntos funcionan como las manecillas de un reloj. Los pares rápidos, como el segundero, muestran la diferencia entre palabras vecinas. Los lentos, como la manecilla de las horas, muestran a qué distancia del principio está la palabra.

## Por qué no basta el seno

El seno y el coseno de un mismo ángulo dan un punto en un círculo. Sea $$\omega$$ la velocidad con que ese ángulo crece de una palabra a otra. Un desplazamiento de $$k$$ palabras gira el punto siempre el mismo ángulo, esté donde esté la palabra:

$$\begin{pmatrix} \sin\omega(p+k) \\ \cos\omega(p+k) \end{pmatrix} = \begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{pmatrix} \begin{pmatrix} \sin\omega p \\ \cos\omega p \end{pmatrix}$$

En la matriz no aparece $$p$$, así que «tres palabras atrás» significa lo mismo al principio y al final del texto. Con eso contaban los autores del transformer.

Con solo senos, eso se pierde. Para desplazar $$\sin\omega p$$ hace falta $$\cos\omega p$$, y ya no está.

## Una prueba en PyTorch

El código imprime el número de la posición y, entre corchetes, su similitud, es decir, el producto escalar de los vectores, consigo misma y con las que están 1, 2, 5 y 10 palabras más adelante.

```python
import torch


def encoding(positions, d=256):
    p = torch.arange(positions)[:, None]
    speed = 10000 ** (-torch.arange(0, d, 2) / d)  # from one radian a step to almost none
    return torch.stack((torch.sin(p * speed), torch.cos(p * speed)), -1).flatten(1)


def compare(pe, steps=(0, 1, 2, 5, 10)):  # each position with those a few steps ahead
    for p in (0, 3, 30):
        print(p, [round((pe[p] @ pe[p + k]).item(), 1) for k in steps])


pe = encoding(100)
compare(pe)
compare(pe[:, 0::2])  # sines only
```

<pre class="gl-out" markdown="0"><code>0 [128.0, 124.4, 115.5, 94.6, 86.5]
3 [128.0, 124.4, 115.5, 94.6, 86.5]
30 [128.0, 124.4, 115.5, 94.6, 86.5]
0 [0.0, 0.0, 0.0, 0.0, 0.0]
3 [16.9, 15.3, 11.7, 4.8, 3.1]
30 [32.9, 30.9, 26.4, 16.9, 13.1]</code></pre>

Las tres primeras filas se calcularon con seno y coseno. Son iguales, así que la similitud depende solo de la distancia entre las palabras. Las tres últimas se calcularon solo con senos. Aquí la misma distancia da números distintos en cada fila, y para la posición 0 la similitud siempre es cero.

## Qué se usa ahora

| | Qué hace | Dónde |
|---|---|---|
| Senos y cosenos | se suman al vector de la palabra | el transformer de 2017, el codificador de Whisper |
| Vectores aprendidos | se suman al vector de la palabra, uno por lugar | BERT, GPT-2 |
| Sesgo relativo | suma a la puntuación de la atención un número que depende de la distancia entre las palabras | T5 |
| [RoPE](/blog/2026/transformers-from-scratch-05-llama/#8-rotary-position-embeddings) | gira las [consultas y claves](/glossary/query-key-value/) un ángulo que crece con el número de la palabra | Llama |

Los autores del transformer probaron también vectores aprendidos y casi no hallaron diferencia. Se quedaron con los senos con la esperanza de que el modelo pudiera con textos más largos que los de su entrenamiento.
