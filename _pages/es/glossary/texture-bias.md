---
layout: term
permalink: /es/glossary/texture-bias/
term: texture-bias
title: "Sesgo de textura"
aka: "Texture bias, shape bias, sesgo hacia la textura"
seo_title: "Sesgo de textura, la red que toma un gato por un elefante"
seo_description: "El sesgo de textura es la costumbre de las redes de reconocer las cosas por su superficie, mientras que las personas miran la forma. Cómo se mide y un ejemplo."
answer: "El sesgo de textura es la costumbre de una red neuronal, un programa que aprende de ejemplos, de reconocer las cosas por su superficie, por el dibujo del pelo, de la corteza de un árbol o de las escamas, mientras que las personas se fijan sobre todo en la forma. Si la imagen de un gato se repinta de modo que su piel parezca la de un elefante, una persona seguirá diciendo que es un gato, y muchas redes dirán que es un elefante. Con fotos normales esa costumbre no causa problemas, pero la red se equivoca cuando la superficie cambia, por ejemplo con niebla o en un dibujo."
draw:
  label: "Proporción de respuestas según la forma en imágenes donde la forma y la textura no coinciden. Personas 96 por ciento, el mayor transformer de visión 87, ResNet-50 22."
  rows:
    - { name: "personas", width: 96, text: "96%" }
    - { name: "ViT-22B", width: 87, text: "87%", rest: true }
    - { name: "ResNet-50", width: 22, text: "22%", rest: true }
  note: "Proporción de respuestas según la forma entre todas las que nombraron la forma o la textura, cuando las dos no coincidían. ResNet-50 es una red común de 2015 para reconocer fotos, y ViT-22B, una muy grande de 2023."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Personas y una red miran las mismas 1280 imágenes repintadas"
sources:
  - "Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2018). [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness](https://arxiv.org/abs/1811.12231). ICLR 2019."
  - "Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). ICML."
near: [ventral-stream, vision-transformer, typographic-attack, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-texture-bias.png
og_image_alt: "Sesgo de textura, la red que toma un gato por un elefante"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un gato con piel de elefante

En 2018 Robert Geirhos y sus colegas de la Universidad de Tubinga, en Alemania, tomaron imágenes de 16 clases de cosas y repintaron cada una con la superficie de otra. Una tenía el contorno de un gato y la piel gris y arrugada de un elefante. Después preguntaron a personas y a varias redes neuronales qué había en la imagen.

Con las respuestas se calcula el *shape bias*, «sesgo de forma», la proporción de respuestas según la forma entre todas las que nombraron la forma o la textura. En las personas fue de alrededor del 96%, y en la red ResNet-50, del 22%. A la red la superficie le importaba más que el contorno.

## De dónde sale la costumbre

Una red busca la manera más fácil de dar la respuesta correcta. Si en las fotos de entrenamiento basta con la superficie, la forma no le hace falta.

Se ve en un ejemplo pequeño. En las imágenes de entrenamiento los círculos son siempre de rayas, y los cuadrados, siempre de puntos. La red puede distinguirlos tanto por la forma como por la textura. Después mostramos círculos de puntos y cuadrados de rayas, y miramos qué eligió la red.

```python
import numpy as np, torch
from torch import nn

torch.manual_seed(0); rng = np.random.default_rng(0)
y, x = np.mgrid[-16:16, -16:16]

def picture(shape, texture):                                 # 0 is a circle or stripes, 1 is a square or dots
    a, b, size = rng.integers(-5, 6, 2).tolist() + [rng.integers(7, 11)]
    u, v = x - a, y - b
    inside = u ** 2 + v ** 2 < size ** 2 if shape == 0 else np.maximum(abs(u), abs(v)) < size * 0.89
    p = rng.integers(0, 4)
    paint = (x + y + p) % 4 < 2 if texture == 0 else ((x + p) % 4 < 2) & ((y + p) % 4 < 2)
    return (inside * (0.3 + 0.7 * paint)).astype("float32")

def batch(shapes, textures):
    return torch.tensor(np.stack([picture(s, t) for s, t in zip(shapes, textures)]))[:, None]

net = nn.Sequential(nn.Conv2d(1, 16, 5, 2), nn.ReLU(), nn.Conv2d(16, 32, 5, 2), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 25, 2))
steps = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(300):                                         # circles are always striped, squares are always dotted
    kind = rng.integers(0, 2, 64)
    loss = nn.functional.cross_entropy(net(batch(kind, kind)), torch.tensor(kind))
    steps.zero_grad(); loss.backward(); steps.step()

kind = rng.integers(0, 2, 1000)
usual = net(batch(kind, kind)).argmax(1).numpy()
mixed = net(batch(kind, 1 - kind)).argmax(1).numpy()         # a dotted circle, a striped square
print(f"usual pictures   right answers {np.mean(usual == kind):.0%}")
print(f"mixed pictures   named by shape {np.mean(mixed == kind):.0%}   named by texture {np.mean(mixed != kind):.0%}")
```

<pre class="gl-out" markdown="0"><code>usual pictures   right answers 100%
mixed pictures   named by shape 0%   named by texture 100%</code></pre>

En las imágenes habituales (*usual pictures*) la red acierta siempre (*right answers*, «respuestas correctas»). En las mezcladas (*mixed pictures*) se guio siempre por la textura (*named by texture*) y nunca por la forma (*named by shape*). Nadie le pidió que mirara la textura, pero un dibujo pequeño es más fácil de encontrar que el contorno de toda la figura.

Y nada en los resultados con las imágenes habituales lo hace sospechar. Hay un 100% de aciertos, y sin embargo la red no aprendió qué es un círculo.

## Cómo se corrige

- **Hacer que la textura no sirva en el entrenamiento.** Geirhos y sus colegas entrenaron la red con fotos repintadas en el estilo de distintos cuadros. La superficie ya no ayudaba, y la red empezó a mirar la forma. Además le afectaron menos el ruido y otros daños de la imagen.
- **Usar muchos más datos y un modelo mayor.** El transformer ViT-22B, entrenado con miles de millones de imágenes, llegó a un 87% de respuestas según la forma.
- **Cambiar las imágenes al azar**, sus colores, su contraste y su nitidez, para que la red no pueda apoyarse en un solo rasgo.

## Por qué conviene saberlo

Si una red reconoce algo por un rasgo que coincidía por casualidad, fallará donde ese rasgo sea distinto. Un modelo acostumbrado a reconocer las vacas por la hierba verde puede no reconocer una vaca en la playa. Por eso un modelo se comprueba con imágenes distintas de las del entrenamiento, por ejemplo tomadas en otro lugar, con mal tiempo o dibujadas a mano.

Es una de las diferencias claras entre las redes de hoy y la [vía ventral](/glossary/ventral-stream/) del cerebro. Los niños, cuando aprenden los nombres de las cosas, se guían por la forma ya a los dos o tres años.
