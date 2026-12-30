---
layout: term
permalink: /es/glossary/contrastive-learning/
term: contrastive-learning
title: "Aprendizaje contrastivo"
aka: "Contrastive learning, pérdida contrastiva"
seo_title: "Aprendizaje contrastivo, cómo un modelo halla parecidos"
seo_description: "El aprendizaje contrastivo acerca los pares que se corresponden y separa los demás. La tabla de CLIP calculada a mano y una red pequeña entrenada en Python."
answer: "El aprendizaje contrastivo enseña a una red neuronal, un programa que aprende con ejemplos, qué cosas van juntas. Recibe pares, por ejemplo una foto y su descripción, y convierte cada parte en una lista de números. Las listas de un mismo par deben parecerse, y las de pares distintos, diferir. Después se puede comparar una foto nueva con un texto nuevo comparando sus listas. Así funciona la búsqueda por significado, y así se encuentra una foto por su descripción."
draw:
  label: "Cómo se corresponden cuatro imágenes con cuatro descripciones. La primera, la segunda y la cuarta eligen la suya con el 100, el 99 y el 100%. La tercera da el 24% a la suya y el 64% a la cuarta."
  cells:
    - { name: "imagen 1", cells: ["+100%", "-0%", "-0%", "-0%"] }
    - { name: "imagen 2", cells: ["-0%", "+99%", "-1%", "-0%"] }
    - { name: "imagen 3", cells: ["-3%", "-9%", "+24%", "-64%"] }
    - { name: "imagen 4", cells: ["-0%", "-0%", "-0%", "+100%"] }
  note: "Cada fila es una imagen, y cada columna, una descripción, de la primera a la cuarta. El número muestra cuánta seguridad tiene el modelo de que van juntas. Los pares correctos están marcados. A la tercera imagen le tocó una descripción ajena, y el entrenamiento lo corregirá."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP, el modelo que aprendió así imágenes y descripciones"
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Cómo se usa la misma idea para entrenar la búsqueda por significado"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
  - "van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). arXiv."
near: [embedding, softmax, cross-entropy, bi-encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-contrastive-learning.png
og_image_alt: "Aprendizaje contrastivo, cómo un modelo halla parecidos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una tabla de pares

Supongamos que hay cuatro fotos con sus cuatro descripciones. Una red convierte cada foto en un vector, es decir, una lista de números, y otra red hace lo mismo con cada descripción. Después se compara cada foto con cada descripción, y sale una tabla de 4 × 4.

Los pares correctos están en la diagonal, la primera foto con la primera descripción y así sucesivamente. Las otras doce casillas son pares incorrectos, y nadie tuvo que prepararlos. Aparecen por sí solos al juntar los pares.

El entrenamiento busca que cada foto elija su propia descripción.

$$L_i = -\ln \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}$$

Aquí $$L_i$$ es el error de la foto $$i$$, $$s_{ij}$$ es su similitud con la descripción $$j$$, y $$s_{ii}$$, con la suya propia. Debajo de la línea se suma sobre todas las descripciones, y $$e$$ es un número constante, cerca de 2,718. La letra $$\tau$$ (tau) es la temperatura. Cuanto menor es, más importa una pequeña diferencia de similitud. La fracción es la función [softmax](/glossary/softmax/), que convierte las similitudes en probabilidades. El conjunto es la [entropía cruzada](/glossary/cross-entropy/), el error cuando hay una sola respuesta correcta. Esta versión se llama InfoNCE. En CLIP se calcula también al revés, para que cada descripción elija su foto.

Inventemos las similitudes de cuatro imágenes y cuatro descripciones y calculemos las probabilidades con una temperatura de 0,1.

```python
import torch

# how similar four pictures (rows) are to four captions (columns)
similar = torch.tensor([[0.9, 0.2, 0.1, 0.3],
                        [0.1, 0.8, 0.3, 0.2],
                        [0.2, 0.3, 0.4, 0.5],
                        [0.1, 0.2, 0.3, 0.9]])
chances = (similar / 0.1).softmax(dim=-1)  # 0.1 is the temperature
right = chances.diagonal()                 # the pairs stand on the diagonal
for number, row in enumerate(chances):
    print(f"picture {number + 1}", " ".join(f"{p:4.0%}" for p in row),
          f"  error {-right[number].log():.2f}")
print(f"mean error {-right.log().mean():.2f}")
```

<pre class="gl-out" markdown="0"><code>picture 1 100%   0%   0%   0%   error 0.00
picture 2   0%  99%   1%   0%   error 0.01
picture 3   3%   9%  24%  64%   error 1.44
picture 4   0%   0%   0% 100%   error 0.00
mean error 0.36</code></pre>

En cada línea están las probabilidades de las cuatro descripciones para una imagen (*picture*) y su error (*error*). La tercera imagen dio a su descripción solo un 24% y eligió la cuarta, así que su error es 1,44, y las demás casi no tienen. La última línea es el error medio (*mean error*). Al corregir las redes, los vectores de la imagen 3 y la descripción 3 se acercarán, y los de la imagen 3 y la descripción 4 se separarán.

## Mitades de dígitos

Entrenemos dos redes pequeñas para encontrar pares. Cortamos imágenes de dígitos escritos a mano en una mitad izquierda y otra derecha. Una red lee las mitades izquierdas, y otra, las derechas. Después tomamos cien dígitos nuevos, y para cada mitad izquierda el programa busca la más parecida entre cien mitades derechas.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

data = load_digits()
digits = torch.tensor(data.data / 16, dtype=torch.float32).view(-1, 8, 8)
left, right = digits[:, :, :4].flatten(1), digits[:, :, 4:].flatten(1)  # two halves

def network():
    return nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 32))

torch.manual_seed(0)
first, second = network(), network()
optimizer = torch.optim.Adam([*first.parameters(), *second.parameters()], lr=0.001)

def similarity(part):
    a = nn.functional.normalize(first(left[part]), dim=-1)
    b = nn.functional.normalize(second(right[part]), dim=-1)
    return a @ b.T

new = torch.arange(1500, 1600)  # a hundred digits that training never sees
name = torch.tensor(data.target)[new]
for step in range(1001):
    if step in (0, 100, 1000):
        found = similarity(new).argmax(dim=-1)
        print(f"step {step:4}   its own half {(found == torch.arange(100)).sum():2}%,",
              f"a half of the same digit {(name[found] == name).sum()}%")
    part = torch.randint(0, 1500, (128,))
    scores = similarity(part) / 0.1
    loss = nn.functional.cross_entropy(scores, torch.arange(128))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<pre class="gl-out" markdown="0"><code>step    0   its own half  1%, a half of the same digit 8%
step  100   its own half 21%, a half of the same digit 73%
step 1000   its own half 32%, a half of the same digit 71%</code></pre>

Antes del entrenamiento encuentra la mitad de la misma imagen (*its own half*) en el 1% de los casos, como si respondiera al azar. Tras 1000 pasos, es decir, correcciones de las redes, en el 32%. *A half of the same digit* es «una mitad del mismo dígito». Ahí se cuentan las respuestas exactas y también los casos en que tomó la mitad de otra imagen, pero del mismo dígito, por ejemplo de otro 3. Son el 71%, y antes del entrenamiento eran el 8%.

Nadie les dijo a las redes qué dígitos eran. Aprendieron a reconocerlos porque las mitades de un mismo dígito van juntas.

## Muchos pares a la vez

Cuantos más pares hay en un paso, con más descripciones ajenas se compara cada foto. Para distinguir la suya entre miles de otras, el modelo tiene que notar diferencias pequeñas. Por eso estos modelos reciben muchos pares en cada paso. CLIP, que OpenAI publicó en 2021, aprendió con 400 millones de imágenes con texto tomadas de la web, 32 768 pares en cada paso.

Después de esto CLIP podía clasificar fotos en categorías sin un entrenamiento adicional para ellas. Basta con comparar una foto con los textos «una foto de un perro» y «una foto de un gato» y quedarse con el más parecido.

## De dónde salen los pares

| Tarea | El par |
|---|---|
| Buscar por descripción | una foto y su texto |
| Buscar por significado en textos | una pregunta y un pasaje con la respuesta |
| Imágenes sin texto | dos recortes de la misma foto |
| Voces | dos grabaciones de una persona |

Los pares deciden qué considerará parecido el modelo. Si dos recortes de una foto difieren en el color, el modelo aprende que el color no importa. Eso es bueno para reconocer animales y malo para clasificar flores.

Las listas de números que se obtienen se llaman [embeddings](/glossary/embedding/).
