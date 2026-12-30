---
layout: term
permalink: /es/glossary/vision-transformer/
term: vision-transformer
title: "Vision Transformer"
aka: "ViT, transformer visual"
seo_title: "Vision Transformer (ViT), una red que lee una imagen"
seo_description: "Un Vision Transformer (ViT) corta una imagen en cuadrados y los lee como palabras de una oración. Cómo funciona y por qué importa el lugar, con código."
answer: "Un Vision Transformer, o ViT, es una red neuronal que lee una imagen como si fuera una oración. La imagen se corta en cuadrados pequeños, y cada uno se convierte en una «palabra», una lista de números. Después esas palabras entran en un transformer, el mismo tipo de red del que están hechos los modelos de lenguaje. Cada cuadrado se puede comparar directamente con cualquier otro, aunque estén en esquinas opuestas. ViT es la parte que lee las imágenes en la mayoría de los modelos que entienden imágenes y texto."
draw:
  label: "Proporción de aciertos con cifras manuscritas nuevas. 87% cuando se le dice a la red el lugar de cada cuadrado, 64% cuando no."
  rows:
    - { name: "con lugares", width: 87, text: "87%" }
    - { name: "sin lugares", width: 64, text: "64%", rest: true }
  note: "Con qué frecuencia un Vision Transformer pequeño reconoció una cifra manuscrita. En el segundo caso veía los mismos cuadrados, pero no sabía dónde había estado cada uno en la imagen."
lessons:
  - url: /blog/2026/transformer-architectures-11-vit/
    why: "Cómo está hecho ViT, paso a paso, con la foto de un oso"
sources:
  - "Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2020). [An image is worth 16x16 words: transformers for image recognition at scale](https://arxiv.org/abs/2010.11929). ICLR 2021."
near: [clip, vision-language-model, self-attention, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vision-transformer.png
og_image_alt: "Vision Transformer (ViT), una red que lee una imagen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De una imagen a una oración

Tomemos los tamaños habituales. La imagen es de 224 × 224 puntos, o píxeles, y los cuadrados, llamados parches, de 16 × 16. Caben 14 a lo ancho y 14 a lo alto, 196 en total. La imagen se ha convertido en una «oración» de 196 palabras.

Cada cuadrado tiene 16 × 16 × 3 = 768 números, porque el color de un punto se describe con tres números, cuánto rojo, verde y azul hay en él. Una capa pequeña de la red los convierte en un vector, igual que un modelo de lenguaje convierte en vector una palabra.

A él se le suma otro vector, que dice dónde estaba el cuadrado. Sin él, el transformer recibiría los cuadrados como un montón de recortes, porque por sí mismo no ve el orden.

A partir de ahí todo va como en un modelo de lenguaje. En cada capa cada cuadrado reúne de los demás lo que necesita, por medio de la [autoatención](/glossary/self-attention/). Al final todo se reúne en un solo vector, por ejemplo promediando, y a partir de él se calcula la respuesta.

## Un ViT diminuto

Enseñemos a un ViT muy pequeño a reconocer cifras manuscritas. Las imágenes son de 8 × 8 puntos, y los cuadrados, de 2 × 2, así que hay 16 en cada una. Lo entrenamos dos veces, con los lugares de los cuadrados y sin ellos.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
digits = load_digits()                                              # 1,797 pictures of 8 × 8 dots
x, y = torch.tensor(digits.images, dtype=torch.float32) / 16, torch.tensor(digits.target)

def patches(pictures):                                              # 8 × 8 dots -> 16 patches of 2 × 2
    return pictures.unfold(1, 2, 2).unfold(2, 2, 2).reshape(len(pictures), 16, 4)

class ViT(nn.Module):
    def __init__(self, places=True, d=64):
        super().__init__()
        self.enter, self.places = nn.Linear(4, d), places           # a patch becomes a vector, like a word
        self.place = nn.Parameter(torch.randn(16, d) * 0.02)        # and is told where it was
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
        self.read, self.answer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, 10)
    def forward(self, pictures):
        v = self.enter(patches(pictures))
        return self.answer(self.read(v + self.place if self.places else v).mean(1))

print("one picture", tuple(x[0].shape), "-> patches", tuple(patches(x[:1])[0].shape))
for places in (True, False):
    model = ViT(places); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(700):
        pick = torch.randint(1400, (128,))
        loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    right = (model(x[1400:]).argmax(1) == y[1400:]).float().mean()
    print(f"{'with' if places else 'without'} the places of patches   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>one picture (8, 8) -&gt; patches (16, 4)
with the places of patches   right answers 87%
without the places of patches   right answers 64%</code></pre>

La primera línea dice que una imagen de 8 × 8 puntos se convirtió en 16 cuadrados (*patches*) de 4 números cada uno. La red a la que se le dijeron los lugares (*with the places*) reconoció el 87% de las cifras que no había visto en el entrenamiento. Al azar habría sido cerca del 10%. La otra (*without the places*), el 64%. Sabía qué trazos había en la imagen, pero no dónde.

## Qué tiene de especial

Antes de ViT las imágenes las leían redes convolucionales. Miran por una ventana pequeña y la mueven por la imagen, así que desde el principio «saben» que los puntos vecinos están relacionados. ViT no sabe nada de eso y tiene que aprenderlo con ejemplos.

Por eso necesita muchos. En 2020 Alexey Dosovitskiy y sus colegas de Google mostraron que ViT es más débil que las redes convolucionales si se entrena con alrededor de un millón de imágenes. Cuando primero se entrenó con 300 millones, las superó.

Por lo general no hace falta reunir tantas uno mismo. Se toma un ViT ya hecho y se [entrena un poco más](/glossary/fine-tuning/) con las imágenes propias, y a menudo bastan unos cientos.

## Dónde se usa

- En [CLIP](/glossary/clip/) y [SigLIP](/glossary/siglip/), que comparan imágenes con textos.
- En los [modelos de visión y lenguaje](/glossary/vision-language-model/), donde lee la imagen que usted envió a un chatbot.
- En medicina y astronomía, donde se busca algo raro en las imágenes.

Cuanto más pequeños son los cuadrados, más detalles se ven y más trabajo hay. Si el lado de un cuadrado se reduce a la mitad, hay cuatro veces más cuadrados, y las comparaciones entre ellos se multiplican por dieciséis.
