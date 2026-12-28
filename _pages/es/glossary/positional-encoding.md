---
layout: term
permalink: /es/glossary/positional-encoding/
term: positional-encoding
title: Codificación posicional
aka: Positional encoding, codificación sinusoidal de la posición
seo_title: Codificación posicional, por qué seno y coseno
seo_description: "Cómo sabe un transformer el orden de las palabras. La fórmula con seno y coseno, por qué no basta el seno, una prueba en PyTorch y qué usan BERT y Llama."
answer: La codificación posicional le dice a un transformer en qué lugar está cada palabra. La atención por sí sola no nota el orden, y por eso al vector de cada palabra se le suma otro, hecho con senos y cosenos de su número.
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
  note: La similitud es la misma que usa la atención, el producto escalar de dos vectores. Cada vector tiene 256 números, como en el traductor del curso. La imagen muestra la mitad más rápida de las ondas, las demás casi no cambian en un tramo así.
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
last_modified_at: 2026-12-28
---

{% include glossary/positional-encoding.liquid %}

## La fórmula

$$PE_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right) \qquad PE_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$$

Aquí $$p$$ es el número de la palabra, $$i$$ el del par y $$d$$ la longitud del vector. El primer par avanza un radián por palabra, el último casi no se mueve. Juntos funcionan como las manecillas de un reloj. El segundero distingue a los vecinos, y la manecilla de las horas recuerda cuán lejos quedó el principio.

## Por qué no basta el seno

El seno y el coseno de una misma frecuencia dan un punto en un círculo. Un desplazamiento de $$k$$ palabras lo gira siempre el mismo ángulo, esté donde esté la palabra:

$$\begin{pmatrix} \sin\omega(p+k) \\ \cos\omega(p+k) \end{pmatrix} = \begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{pmatrix} \begin{pmatrix} \sin\omega p \\ \cos\omega p \end{pmatrix}$$

En la matriz no aparece $$p$$, así que «tres palabras atrás» significa lo mismo al principio y al final del texto. Con eso contaban los autores del transformer.

Con solo senos, eso se pierde. Para desplazar $$\sin\omega p$$ hace falta $$\cos\omega p$$, y ya no está.

## Una prueba en PyTorch

A la izquierda, el número de la posición. Entre corchetes, su similitud consigo misma y con las que están 1, 2, 5 y 10 palabras más adelante.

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

Con seno y coseno todas las filas son iguales. Con solo seno, cada posición mide la distancia con su propia regla, y la posición 0 no tiene ninguna.

## Qué se usa ahora

| | Qué hace | Dónde |
|---|---|---|
| Senos y cosenos | se suman al vector de la palabra | el transformer de 2017, el codificador de Whisper |
| Vectores aprendidos | se suman al vector de la palabra, uno por lugar | BERT, GPT-2 |
| Sesgo relativo | se suma a las puntuaciones de la atención | T5 |
| RoPE | gira consultas y claves | Llama |

Los autores del transformer probaron también vectores aprendidos y casi no hallaron diferencia. Se quedaron con los senos con la esperanza de que el modelo pudiera con textos más largos que los de su entrenamiento.
