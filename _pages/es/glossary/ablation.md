---
layout: term
permalink: /es/glossary/ablation/
term: ablation
title: "Estudio de ablación"
aka: "Ablación, ablation study"
seo_title: "Estudio de ablación, para qué sirve cada parte"
seo_description: "Un estudio de ablación quita una parte del modelo cada vez y mide qué empeora. Cómo se hace, una prueba con GPT-2 sin una capa y cómo leer los resultados."
answer: "Un estudio de ablación es una prueba en la que se quita una parte de un sistema y se observa cuánto peor funciona sin ella. Si el resultado casi no cambia, el sistema puede prescindir de esa parte mientras las demás sigan en su sitio. En aprendizaje automático los modelos nuevos suelen traer varias novedades a la vez, y esta prueba ayuda a saber cuáles sirvieron de verdad. La palabra viene de la medicina y la biología, donde la ablación es la extirpación de un tejido."
draw:
  label: "El error de GPT-2 sin una de sus capas. Las 12 capas 3,41, sin la capa 1 7,46, sin la capa 6 3,47, sin la capa 12 4,51."
  rows:
    - { name: "todas", width: 46, text: "3,41", rest: true }
    - { name: "sin la 1", width: 100, text: "7,46" }
    - { name: "sin la 6", width: 47, text: "3,47", rest: true }
    - { name: "sin la 12", width: 60, text: "4,51" }
  note: "El error del modelo de lenguaje GPT-2 entero y del mismo modelo sin una de sus doce capas, es decir, etapas de procesamiento. Se mide con un cuento corto. Cuanto menor es el error, mejor predice la palabra siguiente."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Una escalera de ablaciones en el camino del primer transformer a Llama"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cómo se responde a la misma pregunta para los ajustes, como la tasa de aprendizaje"
sources:
  - "Veit, A., Wilber, M., & Belongie, S. (2016). [Residual networks behave like ensembles of relatively shallow networks](https://arxiv.org/abs/1605.06431). NeurIPS."
  - "Newell, A. (1975). A tutorial on speech understanding systems. In D. R. Reddy (Ed.), Speech recognition (pp. 3–54). Academic Press."
near: [residual-connection, learning-rate, logit-lens, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-ablation.png
og_image_alt: "Estudio de ablación, para qué sirve cada parte"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Doce capas, quitadas una por una

GPT-2 es un modelo de lenguaje pequeño de 2019. Pasa el texto por doce capas, es decir, doce etapas de procesamiento, y predice qué viene después. Veamos sin cuál de ellas puede arreglárselas. Tomamos un cuento corto en inglés, quitamos una capa, medimos el error, la devolvemos a su sitio y quitamos la siguiente.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

text = ("The harbour was quiet that morning. Three boats had gone out before dawn, "
        "and nobody expected them back until evening. An old man sat on the wall and "
        "mended a net. When the wind changed, he looked at the sky, put the net down "
        "and walked to the lighthouse to warn the keeper. By noon the sea was white "
        "with foam, and the first boat came home.")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(text, return_tensors="pt").input_ids
layers = list(gpt2.transformer.h)

def error(chosen):  # the error in guessing the next token, with these layers only
    gpt2.transformer.h = torch.nn.ModuleList(chosen)
    with torch.no_grad():
        return gpt2(ids, labels=ids, use_cache=False).loss.item()

print(f"all 12 layers       error {error(layers):.2f}")
for number in range(12):
    left = layers[:number] + layers[number + 1:]
    print(f"without layer {number + 1:2}    error {error(left):.2f}")
print(f"without layers 4-8  error {error(layers[:3] + layers[8:]):.2f}")
```

<pre class="gl-out" markdown="0"><code>all 12 layers       error 3.41
without layer  1    error 7.46
without layer  2    error 3.40
without layer  3    error 3.52
without layer  4    error 3.50
without layer  5    error 3.49
without layer  6    error 3.47
without layer  7    error 3.52
without layer  8    error 3.54
without layer  9    error 3.52
without layer 10    error 3.56
without layer 11    error 3.45
without layer 12    error 4.51
without layers 4-8  error 4.50</code></pre>

El error (*error*) es la [entropía cruzada](/glossary/cross-entropy/). Crece cuando el modelo da menos probabilidad a la palabra que venía en realidad.

El modelo entero (*all 12 layers*) tiene un error de 3,41. Sin la primera capa (*without layer 1*) es de 7,46, así que el modelo casi deja de entender el texto. Sin la última es de 4,51. Sin cualquiera de las otras diez el error está entre 3,40 y 3,56, casi igual que antes.

¿Entonces la primera capa es la más importante y las del medio sobran? Eso todavía no se deduce de aquí. En la última línea se quitan a la vez cinco capas intermedias, de la cuarta a la octava (*without layers 4-8*), y el error sube a 4,50. El modelo puede prescindir de cualquiera de ellas, pero sin las cinco se equivoca más o menos tanto como sin la última capa. Así que su trabajo sí hace falta.

Andreas Veit y sus colegas encontraron lo mismo en 2016 en redes para fotos. Quitaban capas sueltas de una red ya entrenada con [conexiones residuales](/glossary/residual-connection/), en la que cada capa suma su resultado a lo que ha recibido, y la red funcionaba casi igual de bien. Cuantas más capas quitaban, más se equivocaba.

## Dos maneras de hacerlo

En nuestro ejemplo la parte se quitó de un modelo terminado. Es rápido y muestra en qué se apoya el modelo ahora.

Cuando se quiere saber si un detalle vale la pena, se entrena el modelo de nuevo sin él. Lleva más tiempo, pero la respuesta es más honesta, porque las demás partes tuvieron la oportunidad de asumir su trabajo.

En nuestra [lección sobre Llama](/blog/2026/transformers-from-scratch-05-llama/#10-the-ablation-ladder), una familia de modelos de lenguaje de Meta, los modelos también se entrenan de nuevo, pero en la dirección contraria. Se parte del transformer de 2017, la red en la que se basan los modelos de lenguaje actuales, y se añaden los detalles modernos uno por uno. Tras cada añadido el modelo se entrena desde el principio, y se ve qué aportó ese detalle.

## Cómo leer los resultados

| En qué fijarse | Por qué |
|---|---|
| Si se cambió una sola cosa | si no, no está claro qué ayudó |
| Si se repitió el entrenamiento desde otro comienzo al azar | el entrenamiento empieza con números al azar, así que una diferencia de una décima de punto porcentual puede ser casualidad |
| Si se volvieron a elegir los ajustes | con una parte nueva el modelo puede necesitar otra [tasa de aprendizaje](/glossary/learning-rate/), es decir, otro tamaño de las correcciones, y con la antigua la parte parecerá inútil |
| Si hay pruebas con varias partes quitadas | dos partes pueden sustituirse una a otra |

La última fila de la tabla trata de un error frecuente. Si dos partes hacen el mismo trabajo, quitar cualquiera de ellas no cambia nada, y se puede concluir que ninguna hace falta.

## De dónde viene la palabra

En inteligencia artificial el término se atribuye a Allen Newell, que lo usó en los años setenta al escribir sobre programas que reconocen el habla. Comparó estas pruebas con experimentos de biología en los que se quita una parte de un organismo para averiguar qué hace.
