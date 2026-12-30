---
layout: term
permalink: /es/glossary/classifier-free-guidance/
term: classifier-free-guidance
title: "Guía sin clasificador"
aka: "Classifier-free guidance, CFG, guidance scale"
seo_title: "Guía sin clasificador (CFG), que la imagen siga las palabras"
seo_description: "La guía sin clasificador (CFG) fija cuánto se ajusta una imagen a la petición. Qué hace la guidance scale y por qué un valor alto estropea las imágenes."
answer: "La guía sin clasificador, classifier-free guidance o CFG, es una forma de hacer que un generador de imágenes siga con más exactitud las palabras de la petición. El generador parte de ruido aleatorio y lo quita paso a paso, y en cada paso la red contesta dos veces, con la petición y sin ella. La diferencia entre las respuestas muestra qué añade la petición, y se aumenta varias veces. En los programas de dibujo la fuerza se fija con un número llamado guidance scale o CFG scale. Si es muy pequeño, la imagen no hace caso de las palabras, y si es muy grande, las imágenes salen iguales y poco naturales."
draw:
  label: "Proporción de puntos que obedecieron la petición con distinta fuerza. Con w = 0, el 52%; con w = 1, el 88%; con w = 3 y con w = 8, el 100%."
  rows:
    - { name: "w = 0", width: 52, text: "52%", rest: true }
    - { name: "w = 1", width: 88, text: "88%", rest: true }
    - { name: "w = 3", width: 100, text: "100%" }
    - { name: "w = 8", width: 100, text: "100%" }
  note: "Qué proporción de números quedó a la derecha del cero cuando a una red pequeña se le pidió «derecha». La letra w es la fuerza de la guía. Con w igual a 0 la petición no influye. Con w igual a 3 obedece siempre, pero los números se vuelven menos variados."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Cómo el texto de una petición se vuelve números que entiende una red de dibujo"
sources:
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
near: [diffusion-model, flow-matching, latent-diffusion, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-classifier-free-guidance.png
og_image_alt: "Guía sin clasificador (CFG), que la imagen siga las palabras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos respuestas en lugar de una

Un generador de imágenes quita el ruido de una imagen paso a paso. Si se le da una petición, por ejemplo «un gato con sombrero», tiene en cuenta las palabras, pero a menudo débilmente. La imagen sale verosímil, y el gato puede quedar sin sombrero.

$$\hat v = v_{\text{sin}} + w \, (v_{\text{con}} - v_{\text{sin}})$$

Aquí $$v_{\text{con}}$$ es cómo propone la red cambiar la imagen cuando ve la petición, y $$v_{\text{sin}}$$, lo que propone sin ella. Entre paréntesis está la diferencia, lo que añade la propia petición. El número $$w$$ dice cuántas veces aumentarla, y $$\hat v$$ es el paso que al final se da.

- Con $$w = 0$$ la petición no influye.
- Con $$w = 1$$ es la respuesta normal de la red a la petición.
- Con $$w = 3$$ la influencia de la petición es tres veces mayor.

Para que sepa contestar también sin petición, la red se entrena de las dos maneras. En alrededor del 10% de los ejemplos el texto se sustituye por uno vacío.

## Qué ocurre cuando crece la fuerza

Comprobémoslo con números. Tenemos dos grupos, «izquierda» en torno a −1 y «derecha» en torno a 1, y se solapan mucho. Una red pequeña aprende a convertir ruido en un número del grupo que se le indica. Después pedimos «derecha» (*request: right*) con distinta fuerza.

```python
import torch

torch.manual_seed(0)
label = torch.randint(0, 2, (20_000, 1)).float() * 2 - 1              # -1 is "left", 1 is "right"
data = label + torch.randn(20_000, 1)                                 # the two groups overlap a lot
net = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(2000):
    pick = torch.randint(len(data), (1024,))
    x, word, noise, t = data[pick], label[pick], torch.randn(1024, 1), torch.rand(1024, 1)
    word = word * (torch.rand(1024, 1) > 0.1)                         # in 10% of cases the request is hidden
    loss = ((net(torch.cat([(1 - t) * noise + t * x, t, word], 1)) - (x - noise)) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("request: right")
for w in (0, 1, 3, 8):
    x = torch.randn(10_000, 1)
    for k in range(50):
        t = torch.full_like(x, k / 50)
        with torch.no_grad():
            free = net(torch.cat([x, t, torch.zeros_like(x)], 1))     # a step without the request
            asked = net(torch.cat([x, t, torch.ones_like(x)], 1))     # a step with the request
        x = x + (free + w * (asked - free)) / 50
    print(f"w = {w}   on the right {(x > 0).float().mean():4.0%}   average place {x.mean():.1f}   variety {x.std():.2f}")
```

<pre class="gl-out" markdown="0"><code>request: right
w = 0   on the right  52%   average place 0.1   variety 1.37
w = 1   on the right  88%   average place 1.2   variety 0.98
w = 3   on the right 100%   average place 2.3   variety 0.62
w = 8   on the right 100%   average place 3.9   variety 0.48</code></pre>

Los números reales del grupo derecho están en torno a 1, y el 84% de ellos es mayor que cero. Su variedad se mide con la dispersión, que también es 1. En la salida están la proporción de números a la derecha (*on the right*), la media (*average place*) y la variedad (*variety*).

Con $$w = 0$$ la petición no influye, y queda a la derecha más o menos la mitad, el 52%. Con $$w = 1$$ la red se acerca a los datos reales, con una media de 1,2 y una variedad de 0,98. Con $$w = 3$$ todos los números están a la derecha, pero la media se ha ido a 2,3 y la variedad ha caído a 0,62. Con $$w = 8$$ la media es 3,9. Entre los reales casi no hay números así. La red exagera.

Lo mismo se ve en las imágenes. Una fuerza alta da colores demasiado vivos, un contraste duro y rostros que se parecen todos.

## Qué valor elegir

| Fuerza | Qué sale |
|---|---|
| 1–3 | imágenes variadas y de colores suaves, pero puede faltar parte de lo pedido |
| 4–8 | el rango habitual de las primeras versiones de Stable Diffusion |
| más de 8 | cuanto más alta, más chillones los colores, más duro el contraste y más iguales las imágenes |

Cada modelo tiene su propio rango, así que empiece por el valor que aconsejan sus autores. Los modelos que dibujan en unos pocos pasos suelen estar entrenados para prescindir de este recurso, y en ellos la fuerza se pone en 1.

El precio es el tiempo, porque en cada paso la red se ejecuta dos veces.

## De dónde viene el nombre

Al principio se usaba una red aparte, un clasificador. Miraba la imagen sin terminar y sugería cómo acercarla más a lo pedido, por ejemplo a un gato. En 2022 Jonathan Ho y Tim Salimans mostraron que el generador se las arregla solo, y de ahí las palabras *classifier-free*, «sin clasificador».

La petición vacía también se puede sustituir por una descripción de lo que no se quiere, por ejemplo «borroso, dedos de más». Entonces la imagen se aleja de ello, y eso se llama prompt negativo.
