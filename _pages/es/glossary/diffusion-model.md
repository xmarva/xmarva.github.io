---
layout: term
permalink: /es/glossary/diffusion-model/
term: diffusion-model
title: Modelo de difusión
aka: Diffusion model, DDPM, Stable Diffusion
seo_title: Modelo de difusión, cómo el ruido se vuelve imagen
seo_description: "Cómo un modelo de difusión quita el ruido paso a paso y en qué se distingue flow matching. Puntos que se juntan en un dibujo y código en PyTorch."
answer: Una imagen se estropea poco a poco con ruido, y una red aprende a predecir qué ruido se agregó. Ya entrenada, sabe hacer el camino inverso. Toma ruido puro y lo quita de a poco hasta que queda una imagen que antes no existía.
play:
  diffusion: Difusión
  picture: Puntos que se juntan en el dibujo de un cerebro
  noise: Paso
  go: Dibujar
  note: "Los botones cambian entre dos redes, la difusión y flow matching, que se explica más abajo. Las dos quitan el mismo ruido en cuarenta pasos. Son pequeñas y se entrenaron para esta página con el dibujo de un cerebro hecho de puntos."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, que lee la descripción y sugiere qué dibujar"
sources:
  - "Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015). [Deep unsupervised learning using nonequilibrium thermodynamics](https://arxiv.org/abs/1503.03585). ICML."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
  - "Song, J., Meng, C., & Ermon, S. (2020). [Denoising diffusion implicit models](https://arxiv.org/abs/2010.02502). ICLR 2021."
  - "Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). CVPR 2022."
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). ICML."
near: [clip, vision-transformer, contrastive-learning, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-diffusion-model.png
og_image_alt: Modelo de difusión, cómo el ruido se vuelve imagen
last_modified_at: 2026-12-29
---

{% include glossary/diffusion-model.liquid %}

## La fórmula

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon$$

Aquí $$x_0$$ es la imagen, $$\varepsilon$$ es el ruido, $$t$$ es el número del paso, $$x_t$$ es la imagen estropeada hasta ese paso y $$\bar\alpha_t$$ dice cuánto queda todavía de la imagen. La red ve $$x_t$$ y predice $$\varepsilon$$. Este es el modelo completo, solo que en lugar de imágenes aprende con números alrededor de −2 y 2. La salida muestra que convirtió el ruido puro en los mismos dos montones, el izquierdo (left heap) y el derecho (right heap), con cerca de la mitad de los números en cada uno.

```python
import math, torch

torch.manual_seed(0)
data = torch.cat([torch.randn(5000, 1) * 0.2 - 2, torch.randn(5000, 1) * 0.2 + 2])    # two heaps, at -2 and 2
net = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)
signal = lambda t: torch.cos(t * math.pi / 2) ** 2                                     # 1 is clean, 0 is pure noise

for step in range(3000):
    x = data[torch.randint(len(data), (1024,))]
    t, noise = torch.rand(1024, 1), torch.randn(1024, 1)
    noisy = signal(t).sqrt() * x + (1 - signal(t)).sqrt() * noise
    loss = ((net(torch.cat([noisy, t], 1)) - noise) ** 2).mean()                       # guess the noise
    optimizer.zero_grad(); loss.backward(); optimizer.step()

x = torch.randn(10_000, 1)
times = torch.linspace(0.99, 0, 51)
with torch.no_grad():
    for t, after in zip(times[:-1], times[1:]):
        noise = net(torch.cat([x, t.expand(len(x), 1)], 1))
        clean = ((x - (1 - signal(t)).sqrt() * noise) / signal(t).sqrt()).clamp(-3, 3)
        x = signal(after).sqrt() * clean + (1 - signal(after)).sqrt() * noise
print(f"left heap: {(x < 0).float().mean():.0%} of the points around {x[x < 0].mean():.2f}")
print(f"right heap: {(x > 0).float().mean():.0%} of the points around {x[x > 0].mean():.2f}")
```

<pre class="gl-out" markdown="0"><code>left heap: 50% of the points around -1.96
right heap: 50% of the points around 2.04</code></pre>

## Flow matching {#flow-matching}

Aquí la red predice en qué dirección hay que mover un punto para que el ruido se convierta en imagen. Durante el entrenamiento, un punto de ruido se une con un punto de la imagen mediante una línea recta, y la red aprende a indicar la dirección de esa línea. Por eso aquí no hacen falta las raíces de la fórmula de arriba: la imagen y el ruido se suman en las proporciones $$1-t$$ y $$t$$. Así se entrenaron Stable Diffusion 3 y muchos modelos posteriores. En nuestra prueba necesita un poco menos de pasos.

| Pasos | Difusión | Flow matching |
|---|---|---|
| 4 | 32% | 34% |
| 8 | 55% | 62% |
| 16 | 66% | 72% |
| 64 | 75% | 77% |

La tabla da la parte de los puntos que cayeron sobre las líneas del dibujo. El ruido por sí solo cae en ellas en el 24% de los casos.

## Difusión latente {#latent-diffusion}

Quitar el ruido de cada píxel es caro. Stable Diffusion primero comprime la imagen de 512 × 512 en una cuadrícula de 64 × 64 con 48 veces menos números. Ese registro comprimido se llama latente. El ruido se quita en él, y después otra red, el decodificador, lo convierte de nuevo en imagen.

## Cómo la imagen obedece a las palabras {#guidance}

$$\hat\varepsilon = \varepsilon(x_t) + w\,\big(\varepsilon(x_t, c) - \varepsilon(x_t)\big)$$

En cada paso se le pregunta a la red dos veces. $$\varepsilon(x_t, c)$$ es el ruido que predijo con la descripción $$c$$, y $$\varepsilon(x_t)$$, sin ella. La diferencia se refuerza $$w$$ veces y se obtiene $$\hat\varepsilon$$, la conjetura con la que se quita el ruido. Con un $$w$$ pequeño las imágenes salen variadas, pero siguen mal la descripción. Con uno grande la siguen con precisión, pero se parecen entre sí y sus colores son demasiado intensos. Esto es classifier-free guidance.
