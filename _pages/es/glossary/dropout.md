---
layout: term
permalink: /es/glossary/dropout/
term: dropout
title: "Dropout"
aka: "Abandono, regularización por dropout"
seo_title: "Dropout, por qué se entrena con partes apagadas"
seo_description: "El dropout pone a cero una parte de los números de una red neuronal al entrenarla, para que memorice menos. Cómo funciona, un experimento y código en Python."
answer: "El dropout es una forma de entrenar una red neuronal, un programa que aprende con ejemplos. En cada paso, una parte de los números con los que calcula, elegida al azar, se sustituye por ceros. La red no puede confiar en ninguno en particular y tiene que repartir lo que sabe entre muchos. Así aprende menos ejemplos de memoria y suele equivocarse menos con los nuevos. Al terminar el entrenamiento, el dropout se apaga y participan todos los números."
draw:
  label: "Ocho números dentro de una red en tres pasos del entrenamiento con un dropout de la mitad, y en la red terminada. Al entrenar, cerca de la mitad son ceros, y en uso participan los ocho."
  cells:
    - { name: "paso 1", cells: ["+4", "-0", "-0", "+6", "-0", "+4", "-0", "+3"] }
    - { name: "paso 2", cells: ["+4", "-0", "+1", "+6", "+2", "-0", "-0", "-0"] }
    - { name: "paso 3", cells: ["+4", "-0", "+1", "+6", "-0", "-0", "-0", "-0"] }
    - { name: "en uso", cells: ["+2", "+1", "+0,5", "+3", "+1", "+2", "+4", "+1,5"] }
  note: "Los mismos ocho números en tres pasos del entrenamiento y en la red terminada. Al entrenar, cada uno se vuelve cero con una probabilidad de un medio, y los que quedan se duplican para que la suma sea más o menos la misma."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo se nota el dropout en los errores durante el entrenamiento"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cuánto dropout elegir, comprobado en una serie de pruebas"
sources:
  - "Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580). arXiv."
  - "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html). JMLR, 15, 1929–1958."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [overfitting, fine-tuning, label-smoothing, adamw]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-dropout.png
og_image_alt: "Dropout, por qué se entrena con partes apagadas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

Cada capa de una red, es decir, cada etapa de procesamiento, produce una lista de números. Con un dropout de 0,5, cada uno se sustituye por cero con una probabilidad de un medio. Con el siguiente grupo de ejemplos se vuelve a elegir al azar.

```python
import torch

torch.manual_seed(1)
values = torch.tensor([2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5])

def dropout(x, share, training):
    if not training:
        return x                         # all the numbers at work
    kept = torch.rand(x.shape) >= share  # each survives with the chance 1 - share
    return x * kept / (1 - share)        # the survivors grow, to keep the sum

for step in range(3):
    print("training", dropout(values, 0.5, training=True).tolist())
print("at work ", dropout(values, 0.5, training=False).tolist())
```

<pre class="gl-out" markdown="0"><code>training [4.0, 0.0, 0.0, 6.0, 0.0, 4.0, 0.0, 3.0]
training [4.0, 0.0, 1.0, 6.0, 2.0, 0.0, 0.0, 0.0]
training [4.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0]
at work  [2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5]</code></pre>

Las líneas *training*, «entrenamiento», son tres pasos seguidos. El primer número, 2, se convierte en 4 cuando se conserva. Como desaparece cerca de la mitad de los números, los demás se duplican para que la capa siguiente reciba más o menos lo de siempre. En la red terminada (*at work*, «en uso») no se anula ni se duplica nada.

## Una prueba con etiquetas falsas

Hagamos a propósito que memorizar sea malo. Tomamos 500 imágenes de dígitos escritos a mano. Cada una tiene una etiqueta, es decir, la respuesta correcta anotada para ella. Sustituimos por otras al azar cerca del 30% de las etiquetas. Cerca de una de cada diez de ellas resulta correcta por casualidad. Si una red aprende esas etiquetas de memoria, aprende errores.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)
torch.manual_seed(0)
spoiled = torch.rand(500) < 0.3  # three labels in ten become random
y = torch.where(spoiled, torch.randint(0, 10, (500,)), y)

for share in (0, 0.2, 0.5, 0.8):
    seen, new = 0, 0
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Dropout(share),
                            nn.Linear(512, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        for step in range(1000):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            optimizer.step()
        net.eval()  # dropout is switched off
        seen += (net(x).argmax(dim=-1) == y).float().mean() / 3
        new += (net(x_new).argmax(dim=-1) == y_new).float().mean() / 3
    print(f"dropout {share:3}   training labels {seen:4.0%}   new digits {new:.0%}")
```

<pre class="gl-out" markdown="0"><code>dropout   0   training labels 100%   new digits 72%
dropout 0.2   training labels 100%   new digits 75%
dropout 0.5   training labels 100%   new digits 80%
dropout 0.8   training labels  89%   new digits 88%</code></pre>

*Training labels* es la proporción de etiquetas, incluidas las falsas, que la red repite después del entrenamiento. *New digits* es la proporción de respuestas correctas con 1297 imágenes que no ha visto, con sus etiquetas verdaderas.

Cada número es el promedio de tres pruebas.

Sin dropout la red lo recordó todo, errores incluidos, y con dígitos nuevos acierta en el 72% de los casos. Con 0,2 y 0,5 todavía repite todas las etiquetas, pero lee mejor los dígitos nuevos. Con 0,8, cuando se ponen a cero cuatro números de cada cinco, repite solo el 89% de las etiquetas, es decir, dejó una parte sin aprender, y con dígitos nuevos acierta en el 88%.

Aquí conviene mucho dropout porque más de una cuarta parte de las etiquetas son falsas. En las tareas habituales basta con entre 0,1 y 0,5. Si hay demasiado, la red no puede aprender ni lo necesario.

## Por qué ayuda

El método lo propusieron en 2012 Geoffrey Hinton y sus colegas. Sin él, escribieron, las partes de una red se adaptan demasiado unas a otras. Una se equivoca, otra corrige justo ese error, y juntas sirven solo para los ejemplos del entrenamiento. Si una vecina puede desaparecer en cualquier momento, cada parte tiene que ser útil por sí misma.

Los autores lo compararon con la reproducción sexual. Un hijo recibe una mitad al azar de los genes de cada progenitor, así que un gen tiene que funcionar bien en compañías distintas, y las combinaciones muy ligadas se deshacen en cada generación.

Hay además otra explicación. En cada paso se entrena una red un poco distinta, y la red terminada funciona como el promedio de una cantidad enorme de ellas.

## Dónde se usa

El primer [transformer](/glossary/transformer/), el tipo de red de los modelos de lenguaje actuales, se entrenó en 2017 con un dropout de 0,1, igual que los modelos de lenguaje BERT y el primer GPT. En los ajustes publicados de los modelos de lenguaje Llama es cero. Leen una cantidad enorme de textos, la mayoría una sola vez o unas pocas, y hay poco peligro de que los aprendan de memoria.

El dropout sigue siendo útil cuando hay pocos ejemplos, por ejemplo en el [ajuste fino](/glossary/fine-tuning/), cuando un modelo terminado se entrena un poco más para una tarea nueva.

En PyTorch no hay que olvidarse de llamar a `net.eval()` antes de usar la red. Si no, el dropout sigue funcionando, y la misma pregunta puede recibir cada vez una respuesta distinta.
