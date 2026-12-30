---
layout: term
permalink: /es/glossary/siglip/
term: siglip
title: "SigLIP"
aka: "SigLIP 2, pérdida sigmoide"
seo_title: "SigLIP, un modelo que juzga cada par por separado"
seo_description: "SigLIP compara imágenes con textos como CLIP, pero pregunta por cada par si encaja. Qué cambia con ello, con las dos maneras calculadas en Python."
answer: "SigLIP es un par de redes neuronales de Google que compara imágenes con textos, como CLIP. La diferencia está en cómo se entrenó. CLIP elige para cada imagen el mejor texto de todos. SigLIP contesta sobre cada par a una pregunta aparte, si esta imagen encaja con este texto, sí o no. Las respuestas no compiten, así que varios textos pueden encajar con una imagen, y el entrenamiento se reparte más fácilmente entre muchas computadoras."
draw:
  label: "Qué contestan los dos modelos sobre una imagen con la que encajan dos textos de igual sentido. CLIP da 50 y 50%, SigLIP 95 y 95%."
  rows:
    - { name: "CLIP, texto 1", width: 50, text: "50%", rest: true }
    - { name: "CLIP, texto 2", width: 50, text: "50%", rest: true }
    - { name: "SigLIP, texto 1", width: 95, text: "95%" }
    - { name: "SigLIP, texto 2", width: 95, text: "95%" }
  note: "Con una imagen encajan dos textos que significan lo mismo. En CLIP tienen que repartirse el 100%. SigLIP dice «encaja» de cada uno. Es un cálculo con valores de parecido inventados."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Cómo aprende SigLIP con fotos reales y en qué se diferencia de CLIP"
sources:
  - "Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). [Sigmoid loss for language image pre-training](https://arxiv.org/abs/2303.15343). ICCV."
  - "Tschannen, M., Gritsenko, A., Wang, X., et al. (2025). [SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features](https://arxiv.org/abs/2502.14786). arXiv."
near: [clip, contrastive-learning, vision-transformer, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-siglip.png
og_image_alt: "SigLIP, un modelo que juzga cada par por separado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una elección o muchas preguntas

Los dos modelos tienen dos redes. Una convierte una imagen en un vector, una lista de números, y la otra hace lo mismo con un texto. Después se calcula el parecido de cada imagen con cada texto. La diferencia empieza a partir de ahí.

**[CLIP](/glossary/clip/)** reparte el 100% entre todos los textos. Si uno recibe más, los demás reciben menos.

**SigLIP** convierte cada parecido, por sí solo, en la probabilidad de un «sí».

$$P = \frac{1}{1 + e^{-(t \cdot s + b)}}$$

Aquí $$s$$ es el parecido de una imagen y un texto, y $$P$$ es la probabilidad de que encajen. Los números $$t$$ y $$b$$ los aprende el modelo, y fijan dónde el «no» pasa a ser «sí». El número $$e$$ vale unos 2,718. La función se llama sigmoide, y de ella vienen las letras *Sig* del nombre.

## Un cálculo

Tomemos tres imágenes y tres textos, con valores de parecido inventados. Para SigLIP elegimos nosotros $$t = 10$$ y $$b = -5$$, y en el modelo real esos números se aprenden. El segundo y el tercer texto dicen lo mismo, por ejemplo «un perro» y «un can».

```python
import numpy as np

similarity = np.array([[0.9, 0.1, 0.1],                  # rows are pictures, columns are captions
                       [0.1, 0.8, 0.8],                  # captions 2 and 3 say the same thing
                       [0.1, 0.8, 0.8]])

clip = np.exp(similarity / 0.1)
clip = clip / clip.sum(1, keepdims=True)                 # one choice out of all the captions
siglip = 1 / (1 + np.exp(-(10 * similarity - 5)))        # a separate "do they match?" for every pair

print("CLIP");   print(clip.round(2))
print("SigLIP"); print(siglip.round(2))
```

<pre class="gl-out" markdown="0"><code>CLIP
[[1.  0.  0. ]
 [0.  0.5 0.5]
 [0.  0.5 0.5]]
SigLIP
[[0.98 0.02 0.02]
 [0.02 0.95 0.95]
 [0.02 0.95 0.95]]</code></pre>

Las filas son imágenes, y las columnas, textos. Sobre la primera imagen los dos modelos contestan casi igual, 1 y 0,98. En la segunda y la tercera CLIP repartió el 100% a partes iguales, 0,5 para cada texto, aunque los dos textos son correctos. SigLIP contestó 0,95 sobre cada uno.

## Por qué es más fácil de entrenar

Para repartir el 100% entre todos los textos, CLIP tiene que verlos todos a la vez. En un paso de entrenamiento hay decenas de miles de pares, repartidos entre muchas computadoras, y cada una debe reunir los vectores de todas las demás.

En SigLIP cada par se calcula aparte, así que la tabla de pares se puede recorrer por trozos, y ninguna computadora tiene que guardarla entera. También se pueden tomar simplemente menos pares en cada paso. En 2023 Xiaohua Zhai y sus colegas mostraron que con pocos pares por paso este entrenamiento da mejores resultados que el de CLIP, y que más de 32 000 pares por paso casi no aportan nada.

Hay una dificultad. Si en un paso se toman 1000 pares, cada una de las 1000 imágenes se compara con cada uno de los 1000 textos. Salen 1000 combinaciones correctas y 999 000 incorrectas. Si el modelo empezara diciendo «tal vez» de todo, casi todo el error vendría de las incorrectas, y los primeros pasos se gastarían en aprender a decir «no». Por eso $$b$$ se pone al principio en −10, y el modelo empieza contestando «no» a todo.

## Dónde se usa

SigLIP se usa a menudo para leer las imágenes en los [modelos de visión y lenguaje](/glossary/vision-language-model/), por ejemplo dentro de PaliGemma y LLaVA-OneVision. En 2025 salió SigLIP 2, que entiende más idiomas y encuentra mejor los objetos en una imagen.

Si usted elige entre CLIP y SigLIP para buscar fotos, empiece por SigLIP. En nuestra lección puso la foto correcta en primer lugar para el 48% de los textos, y CLIP, para el 31%, aunque esa versión de SigLIP cortaba las fotos en cuadrados más pequeños.

Para trabajar con el generador de imágenes Stable Diffusion hace falta el CLIP con el que se entrenó, porque los vectores de modelos distintos no se sustituyen unos a otros.
