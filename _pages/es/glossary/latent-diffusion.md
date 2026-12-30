---
layout: term
permalink: /es/glossary/latent-diffusion/
term: latent-diffusion
title: "Difusión latente"
aka: "Latent diffusion, Stable Diffusion, VAE"
seo_title: "Difusión latente, dibujar en una imagen comprimida"
seo_description: "La difusión latente crea una imagen a partir de ruido en una copia comprimida y la descomprime al final. Por qué usa 48 veces menos números y qué se pierde."
answer: "La difusión latente es una forma de generar imágenes en la que el trabajo principal se hace en una copia comprimida de la imagen. Primero una red neuronal aprende a comprimir imágenes en un conjunto pequeño de números, llamado latente, es decir, oculto, y a descomprimirlas. Después otra red hace un conjunto así a partir de ruido aleatorio, quitando el ruido paso a paso. Al final se descomprime y sale una imagen. La copia comprimida tiene decenas de veces menos números que la propia imagen. Por eso Stable Diffusion, un generador de imágenes hecho así, funciona incluso en una computadora doméstica."
draw:
  label: "Cuántos números hay que limpiar de ruido para una imagen de 512 por 512 puntos. 786 432 si se trabaja con los puntos, 16 384 en la copia comprimida."
  rows:
    - { name: "completa", width: 100, text: "786 432", rest: true }
    - { name: "latente", width: 2, text: "16 384" }
  note: "Cuántos números hay que limpiar de ruido en cada paso para hacer una imagen de 512 × 512 puntos. En Stable Diffusion la copia comprimida es de 64 × 64 × 4."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, la red que le indica a Stable Diffusion qué dibujar"
sources:
  - "Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2021). [High-resolution image synthesis with latent diffusion models](https://arxiv.org/abs/2112.10752). CVPR 2022."
near: [diffusion-model, flow-matching, classifier-free-guidance, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-latent-diffusion.png
og_image_alt: "Difusión latente, dibujar en una imagen comprimida"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué trabajar con una imagen comprimida

Un [modelo de difusión](/glossary/diffusion-model/) empieza con ruido aleatorio y lo va quitando en varias decenas de pasos hasta que queda una imagen. En cada paso una red grande mira la imagen entera.

Una imagen de 512 × 512 puntos son 786 432 números, porque cada punto tiene tres, para el rojo, el verde y el azul. La mayoría de esos números aporta poco. Los puntos vecinos del cielo son casi iguales, y el dibujo exacto de los granos de arena no le importa a nadie. La red gastaría fuerzas en ellos en cada paso.

En Stable Diffusion la misma imagen está comprimida en una cuadrícula de 64 × 64 celdas con 4 números en cada una. Son 16 384 números, 48 veces menos. Todos los pasos trabajan con estos números, y los puntos aparecen una sola vez, al final.

## Tres partes

1. **El compresor y el descompresor.** Es un par de redes llamado autocodificador, o VAE. Aprendió a comprimir una imagen y a restaurarla con la mayor exactitud posible.
2. **La red que quita el ruido.** Trabaja solo con copias comprimidas y nunca ve los puntos de la imagen.
3. **La red que lee la petición.** Convierte las palabras «una casa roja junto al mar» en números, y la segunda parte los tiene en cuenta en cada paso.

Las partes se entrenan por separado. El compresor se entrena una vez, y después pueden usarlo muchos modelos.

## Cuánto se pierde al comprimir

Comprimamos imágenes de cifras manuscritas, de 8 × 8 puntos. En lugar de una red neuronal tomamos un método sencillo, el análisis de componentes principales. Halla lo principal en que se diferencian las imágenes y guarda solo eso.

```python
import numpy as np
from sklearn.datasets import load_digits

pictures = load_digits().data / 16                        # 1,797 pictures of 64 dots
train, new = pictures[:1400], pictures[1400:]
mean = train.mean(0)
_, _, directions = np.linalg.svd(train - mean, full_matrices=False)

for size in (4, 8, 16, 32):
    packed = (new - mean) @ directions[:size].T           # the short record, the latent
    back = packed @ directions[:size] + mean              # unpacked again
    lost = ((new - back) ** 2).sum() / ((new - mean) ** 2).sum()
    print(f"64 dots -> {size:2} numbers -> 64 dots   lost {lost:.0%}")

print("Stable Diffusion", 512 * 512 * 3, "->", 64 * 64 * 4, "numbers,", 512 * 512 * 3 // (64 * 64 * 4), "times fewer")
```

<pre class="gl-out" markdown="0"><code>64 dots -&gt;  4 numbers -&gt; 64 dots   lost 52%
64 dots -&gt;  8 numbers -&gt; 64 dots   lost 34%
64 dots -&gt; 16 numbers -&gt; 64 dots   lost 17%
64 dots -&gt; 32 numbers -&gt; 64 dots   lost 4%
Stable Diffusion 786432 -&gt; 16384 numbers, 48 times fewer</code></pre>

Cada línea muestra cuántos números quedan de 64 puntos (*dots*) y qué proporción de las diferencias entre imágenes se perdió (*lost*). Con 16 números se pierde el 17%, y con 32, solo el 4%. La última línea es el cálculo para Stable Diffusion, 48 veces menos números. Una red neuronal puede comprimir más con la misma pérdida, porque encuentra también regularidades más complejas.

Lo perdido no lo puede recuperar el descompresor, que dibuja en ese lugar algo verosímil. Esa es una de las razones por las que en estas imágenes suelen salir mal el texto pequeño y los rostros lejanos. En modelos más nuevos cada una de las 64 × 64 celdas de la copia comprimida tiene más números, por ejemplo 16 en lugar de 4, y los detalles pequeños han mejorado.

## De dónde viene

El método lo describieron en 2021 Robin Rombach y sus colegas de Múnich y Heidelberg. En agosto de 2022 se publicó Stable Diffusion, construido sobre él, con sus pesos, los números aprendidos, disponibles para todos, y se pudieron generar imágenes en una tarjeta gráfica corriente. Hoy muchos modelos de video y sonido trabajan igual, solo que con otro compresor.
