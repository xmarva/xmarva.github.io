---
layout: term
permalink: /es/glossary/clip/
term: clip
title: "CLIP"
aka: "Contrastive language–image pretraining"
seo_title: "CLIP, un modelo que relaciona imágenes con palabras"
seo_description: "CLIP convierte imágenes y textos en vectores de un mismo espacio, y así una foto se compara con una frase. Cómo se entrenó, qué sabe hacer y dónde se equivoca."
answer: "CLIP es un par de redes neuronales de OpenAI que saben comparar una imagen con un texto. Una red convierte la imagen en una lista de números, la otra hace lo mismo con el texto, y si la imagen encaja con el texto, las listas salen parecidas. Por eso se pueden buscar fotos por su descripción y repartirlas en clases con solo escribir el nombre de cada clase. CLIP lo aprendió en 2021 con 400 millones de imágenes con sus textos, tomadas de internet."
draw:
  label: "Proporción de fotos en las que CLIP dijo el país correcto entre 211. Al azar 0,5%, con el nombre del país 14%, con la frase «una foto que hice en…», 15,5%; con cinco frases, 17,2%."
  rows:
    - { name: "al azar", width: 3, text: "0,5%", rest: true }
    - { name: "nombre del país", width: 81, text: "14%" }
    - { name: "una frase", width: 90, text: "15,5%" }
    - { name: "cinco frases", width: 100, text: "17,2%" }
  note: "En qué proporción de fotos CLIP dijo bien el país, uno entre 211. El país se escribió con su nombre solo, con la frase «una foto que hice en Italia» o con cinco frases parecidas a la vez. El modelo no se entrenó para esta tarea. Lo medimos en nuestra lección."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP por dentro y un experimento con fotos de 211 países"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
near: [siglip, contrastive-learning, zero-shot, typographic-attack]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-clip.png
og_image_alt: "CLIP, un modelo que relaciona imágenes con palabras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo está hecho

CLIP tiene dos redes que trabajan una junto a otra. La primera lee una imagen, y suele ser un [Vision Transformer](/glossary/vision-transformer/). La segunda lee un texto. Cada una da una lista de números, 512 en la versión que se usa más abajo. Las listas son del mismo tipo, así que se pueden comparar. Para eso se calcula el [coseno](/glossary/cosine-similarity/), un número que es mayor cuanto más se parecen las listas.

En el entrenamiento se les daban 32 768 pares a la vez, una imagen y su texto. Para cada imagen había que hallar su propio texto entre todos ellos, y para cada texto, su imagen. Si se equivocaban, se corregían las dos redes. Eso se llama [aprendizaje contrastivo](/glossary/contrastive-learning/), y está explicado en detalle en su propia página.

Nadie etiquetó las imágenes para esto. Los textos los había escrito la gente en internet, unos para otros.

## Cómo se usa

Con la biblioteca Transformers se puede clasificar una foto en unas pocas líneas. No hace falta entrenar nada, porque las clases se escriben con palabras.

```python
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

name = "openai/clip-vit-base-patch32"
model, processor = CLIPModel.from_pretrained(name), CLIPProcessor.from_pretrained(name)

photo = Image.open("photo.jpg")                          # any photo of yours
texts = ["a photo of a dog", "a photo of a cat", "a photo of a bicycle"]
batch = processor(text=texts, images=photo, return_tensors="pt", padding=True)
with torch.no_grad():
    scores = model(**batch).logits_per_image[0].softmax(0)
for text, score in zip(texts, scores):
    print(f"{score:.2f}  {text}")
```

Aquí hay tres textos posibles, «una foto de un perro», «una foto de un gato» y «una foto de una bicicleta». El programa imprimirá lo bien que encaja cada uno en comparación con los demás, y juntos esos números suman 1. Si en la foto hay un caballo, el modelo elegirá de todos modos uno de los tres. Para buscar otras cosas en las fotos, cambie los textos.

## Qué sabe hacer

**Buscar fotos con palabras.** Los vectores de todas las fotos se calculan de antemano, y la consulta «un perro en la playa» se compara con ellos.

**Clasificar imágenes sin entrenamiento.** Eso se llama [zero-shot](/glossary/zero-shot/). En nuestra lección CLIP tenía que decir el país donde se hizo una foto, entre 211. Acertó en el 17% de los casos, y al azar habría sido medio por ciento. Entre los que mejor reconoció estaban Bután y el Vaticano, lugares que no se parecen a otros.

**Ayudar a otros modelos.** La red de texto de CLIP le indicaba al generador de imágenes Stable Diffusion qué dibujar, y su red de imágenes se usa para leer las imágenes en muchos [modelos de visión y lenguaje](/glossary/vision-language-model/).

## Dónde se equivoca

- **Lee lo que está escrito.** Si en una foto de otro país se escribe JAPAN («Japón»), CLIP a menudo dice que es Japón. Es un [ataque tipográfico](/glossary/typographic-attack/).
- **Cuenta mal** y confunde quién está a la izquierda y quién a la derecha. Los textos de internet rara vez hablan de eso.
- **Solo conoce lo que abunda en internet.** Lo que se fotografía o describe poco lo reconoce mal, y además tomó de los textos sus prejuicios.

También importa la frase. *A photo i took in Italy* («una foto que hice en Italia») da mejor resultado que la palabra *Italy* sola, porque así escribe la gente bajo las fotos.

Hay modelos más nuevos del mismo tipo. El más conocido es [SigLIP](/glossary/siglip/), de Google. En el entrenamiento ese modelo decide por separado, para cada par de imagen y texto, si encajan.
