---
layout: term
permalink: /es/glossary/zero-shot/
term: zero-shot
title: "Zero-shot"
aka: "Zero-shot learning, aprendizaje sin ejemplos"
seo_title: "Zero-shot, resolver una tarea sin un solo ejemplo"
seo_description: "Zero-shot significa que un modelo hace una tarea de la que no se le mostró ningún ejemplo. Cómo funciona en CLIP y en los modelos de lenguaje, con código."
answer: "Zero-shot («sin ningún ejemplo») se dice de un modelo que resuelve una tarea aunque no se le ha dado ningún ejemplo de ella con la respuesta correcta. La tarea simplemente se explica con palabras. Por ejemplo, a un modelo nunca le enseñaron a distinguir reseñas, pero entiende la petición «di si esta reseña es positiva o negativa». Es posible porque en su entrenamiento aprendió mucho sobre el lenguaje o las imágenes, y las palabras de la petición están ligadas a lo que sabe."
draw:
  label: "Cuántas palabras de 30 puso un programa en la clase correcta sin ningún entrenamiento. 29 con los vectores de GPT-2, 6 al azar."
  rows:
    - { name: "sin ejemplos", width: 97, text: "29 de 30" }
    - { name: "al azar", width: 20, text: "6 de 30", rest: true }
  note: "Cuántas palabras de 30 repartió bien un programa entre animales, frutas, instrumentos, vehículos y clima. No se le dio ni un solo ejemplo. Comparaba cada palabra con los nombres de las clases."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "Cómo CLIP reconoce el país de una foto sin haber aprendido países"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [clip, in-context-learning, fine-tuning, cosine-similarity]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-zero-shot.png
og_image_alt: "Zero-shot, resolver una tarea sin un solo ejemplo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se puede prescindir de los ejemplos

Un clasificador corriente es un programa que reparte cosas en clases. Se le suelen mostrar, para cada clase, decenas o cientos de ejemplos con la respuesta correcta, y las clases solo las conoce por su número.

Un modelo zero-shot sabe qué significa el nombre de una clase. Así que basta con comparar la cosa con el nombre.

Probemos con palabras. En el modelo de lenguaje GPT-2 cada palabra tiene un vector, una lista de números, y las palabras de significado cercano tienen listas parecidas. Tomamos los vectores de los nombres *animal*, *fruit* («fruta») e *instrument* («instrumento musical») y damos cada palabra a la clase cuyo nombre está más cerca.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
table = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach()
table = torch.nn.functional.normalize(table - table.mean(0), dim=-1)

def vector(word):                                    # a word may consist of several tokens
    return torch.nn.functional.normalize(table[tokenizer.encode(" " + word)].mean(0), dim=-1)

words = {"animal": "tiger horse rabbit dolphin eagle sheep", "fruit": "banana orange peach lemon cherry grape",
         "instrument": "violin piano guitar flute trumpet drums", "vehicle": "truck bus motorcycle tractor taxi van",
         "weather": "rain snow storm fog thunder wind"}

def test(classes):
    names = torch.stack([vector(c) for c in classes])
    right = [classes[int((names @ vector(w)).argmax())] == c for c in classes for w in words[c].split()]
    print(f"{len(classes)} classes   right {sum(right)} of {len(right)}   at random {len(right) // len(classes)}")

test(["animal", "fruit", "instrument"])
test(["animal", "fruit", "instrument", "vehicle", "weather"])      # two new classes, nothing is trained again
```

<pre class="gl-out" markdown="0"><code>3 classes   right 17 of 18   at random 6
5 classes   right 29 of 30   at random 6</code></pre>

En la primera línea de la salida hay tres clases, con 17 palabras de 18 bien repartidas (*right*), y al azar (*at random*) serían 6. Después añadimos otras dos clases, vehículos y clima, con solo escribir sus nombres. No se entrenó nada de nuevo, y salieron bien 29 de 30.

## Dos tipos de zero-shot

**En los modelos de imágenes.** [CLIP](/glossary/clip/) compara una foto con frases como *a photo of a dog*, «una foto de un perro». En nuestra lección elegía el país de una foto entre 211 y acertó en el 17% de los casos, cuando al azar es medio por ciento.

**En los modelos de lenguaje.** La tarea se escribe en la petición, por ejemplo «traduce al francés» o «halla los nombres en este texto». Si la petición incluye unos ejemplos resueltos, el método se llama few-shot («con pocos ejemplos»), y aprender de ellos se llama [aprendizaje en contexto](/glossary/in-context-learning/).

| | Cuántos ejemplos con respuesta |
|---|---|
| Zero-shot | ninguno, solo la tarea en palabras |
| Few-shot | unos pocos en la petición |
| [Ajuste fino](/glossary/fine-tuning/) | cientos o miles, y cambia el propio modelo |

## Qué recordar

**Zero-shot no significa que el modelo nunca haya visto nada parecido.** En internet, de donde aprendió, hay reseñas, traducciones y fotos de perros. Significa solo que nadie preparó ejemplos exactamente para esta tarea.

**Las palabras importan.** Para CLIP la frase *a photo i took in Italy* («una foto que hice en Italia») funciona mejor que la palabra *Italy*. A un modelo de lenguaje le ayuda que se enumeren las respuestas posibles y se diga qué hacer en un caso dudoso.

**Compruébelo con datos reales.** Etiquete a mano un centenar de casos propios y cuente cuántas veces acierta el modelo. Si no basta, añada unos ejemplos a la petición, y solo si eso no ayuda, entrene.

Zero-shot va bien para empezar, cuando aún no hay datos. A menudo el modelo resuelve así los primeros mil casos, unas personas corrigen sus errores, y con esos casos ya corregidos se entrena después un modelo pequeño y barato.
