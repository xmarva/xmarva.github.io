---
layout: term
permalink: /es/glossary/relu/
term: relu
title: "ReLU"
aka: "Rectified linear unit"
seo_title: "ReLU, la función de activación y las neuronas muertas"
seo_description: "Qué hace ReLU con los números de una red neuronal, por qué sustituyó a la sigmoide y cómo una tasa demasiado alta mata neuronas, con código."
answer: "ReLU es una función sencilla dentro de una red neuronal. Convierte en cero los números negativos y deja los positivos como están. Una red está hecha de capas, y cada una multiplica los números por sus pesos y los suma. Dos capas así seguidas no hacen más que una sola, y con ReLU entre ellas sí. Las funciones que se ponen entre las capas se llaman funciones de activación. ReLU es la más sencilla, y las redes que la usan aprenden rápido."
draw:
  label: "Seis números antes y después de ReLU. Menos 3, menos 2 y menos 1 se volvieron ceros, y 1, 2 y 3 no cambiaron."
  cells:
    - { name: "antes", cells: ["-−3", "-−2", "-−1", "+1", "+2", "+3"] }
    - { name: "después", cells: ["-0", "-0", "-0", "+1", "+2", "+3"] }
  note: "Seis números antes de ReLU y después de ella. Los positivos (celdas en color) no cambiaron y los negativos se volvieron ceros."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "En qué lugar del transformer de 2017 está ReLU"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Qué gana el modelo de traducción si ReLU se sustituye por SwiGLU"
sources:
  - "Nair, V., & Hinton, G. E. (2010). [Rectified linear units improve restricted Boltzmann machines](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf). ICML."
  - "Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). [ImageNet classification with deep convolutional neural networks](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html). NeurIPS."
  - "Li, Z., You, C., Bhojanapalli, S., et al. (2023). [The lazy neuron phenomenon: on emergence of activation sparsity in transformers](https://arxiv.org/abs/2210.06313). ICLR."
  - "Mirzadeh, I., Alizadeh, K., Mehta, S., et al. (2024). [ReLU strikes back: exploiting activation sparsity in large language models](https://arxiv.org/abs/2310.04564). ICLR."
near: [gelu, activation-functions, learning-rate, feed-forward]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-relu.png
og_image_alt: "ReLU, la función de activación y las neuronas muertas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

ReLU elige el mayor de dos números, el cero y el que recibió.

$$\text{ReLU}(x) = \max(0, x)$$

```python
import torch

x = torch.tensor([-3., -1., -0.1, 0.1, 1., 3.], requires_grad=True)
y = torch.relu(x)
y.sum().backward()
print("ReLU ", [round(v, 1) for v in y.tolist()])
print("slope", x.grad.tolist())
```

<pre class="gl-out" markdown="0"><code>ReLU  [0.0, 0.0, 0.0, 0.1, 1.0, 3.0]
slope [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]</code></pre>

La segunda línea del resultado es la pendiente (*slope*). Indica cuánto cambia el resultado si el número de entrada cambia un poco.

La pendiente importa en el entrenamiento. Una red aprende corrigiendo sus pesos, los números de los que está hecha. La corrección se calcula desde el final de la red hacia el principio, y en cada capa se multiplica por la pendiente. Donde la pendiente es 1, la corrección pasa entera. Donde es 0, no pasa nada.

## Por qué se hizo popular

Antes de ReLU, las redes solían usar curvas suaves. La sigmoide convierte cualquier número en uno entre 0 y 1, y la tangente hiperbólica, en uno entre −1 y 1. Lejos del cero las dos son casi planas, es decir, su pendiente es casi cero. La corrección se hacía más pequeña en cada capa, y las primeras capas aprendían muy despacio.

En 2012 Alex Krizhevsky, Ilya Sutskever y Geoffrey Hinton usaron ReLU en AlexNet, una red que reconocía objetos en fotografías. En su prueba, una red pequeña con ReLU llegó a una tasa de error del 25% seis veces más rápido que la misma red con la tangente hiperbólica.

## Neuronas muertas

Una neurona es uno de los números que hay dentro de una capa. Si es negativa en todos los ejemplos, ReLU siempre da cero, y la pendiente también es cero. A los pesos de esa neurona ya no les llega ninguna corrección. Se dice que está muerta.

Suele ocurrir cuando la [tasa de aprendizaje](/blog/2026/transformers-from-scratch-06-sweeps/#3-the-learning-rate-first) es demasiado alta, es decir, cuando en un paso del entrenamiento los pesos se mueven demasiado. Comprobémoslo con una red pequeña de 128 neuronas que aprende a reconocer cifras escritas a mano.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)

def train(activation, rate, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), activation, nn.Linear(128, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    for _ in range(500):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(x), y).backward()
        optimizer.step()
    silent = (net[0](x) <= 0).all(dim=0).sum().item()  # never above zero
    right = (net(x).argmax(dim=1) == y).float().mean().item()
    return f"{silent:3} silent, {right:4.0%} right"

for activation in (nn.ReLU(), nn.GELU()):
    for rate in (1, 2):
        for seed in (0, 1, 2):
            print(type(activation).__name__, "rate", rate,
                  train(activation, rate, seed))
```

<pre class="gl-out" markdown="0"><code>ReLU rate 1   2 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 1   7 silent, 100% right
ReLU rate 2 128 silent,  10% right
ReLU rate 2 126 silent,  32% right
ReLU rate 2 127 silent,  10% right
GELU rate 1   0 silent, 100% right
GELU rate 1   2 silent, 100% right
GELU rate 1   4 silent, 100% right
GELU rate 2  98 silent,  98% right
GELU rate 2 101 silent,  98% right
GELU rate 2 101 silent,  98% right</code></pre>

*Rate* es la tasa de aprendizaje, 1 o 2. Con cada curva y cada tasa la red se entrenó tres veces, cada vez a partir de otros pesos al azar. *Silent* («calladas») es el número de neuronas que no superan el cero en ninguna de las 1797 cifras. *Right* («aciertos») es la proporción de cifras que la red reconoce bien. Son las mismas cifras con las que aprendió, así que el número solo muestra si consiguió aprender.

Con una tasa de 1 todo funciona. Con una tasa de 2 casi todas las neuronas con ReLU se callaron. En dos de las tres pruebas la red reconoce el 10% de las cifras, y con diez cifras posibles eso equivale a responder al azar.

[GELU](/glossary/gelu/) es una curva parecida, pero deja pasar en parte los números negativos pequeños. Con ella muchas neuronas también quedaron por debajo de cero, y aun así la red reconoce el 98% de las cifras.

Si en su red mueren neuronas, baje primero la tasa de aprendizaje. También puede usar Leaky ReLU, que multiplica los números negativos por 0,01, de modo que su pendiente nunca es cero. O GELU, cuya pendiente solo desaparece muy por debajo de cero.

## Los ceros ahorran trabajo

Un cero ya no hay que multiplicarlo por nada, así que una red con muchos ceros puede trabajar más rápido. En T5-Base, un modelo de lenguaje de Google, solo el 3% de los números supera el cero después de ReLU.

En 2023 Iman Mirzadeh y sus colegas calcularon que, gracias a esos ceros, los cálculos que un modelo de lenguaje necesita para una respuesta pueden reducirse hasta la tercera parte.

## Dónde se usa

| Función de activación | Modelos |
|---|---|
| ReLU | el transformer de 2017, T5, redes para imágenes como ResNet |
| GELU | BERT, GPT-2 |
| [SwiGLU](/glossary/swiglu/) | Llama, Qwen, Mistral |
