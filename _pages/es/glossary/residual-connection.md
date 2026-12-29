---
layout: term
permalink: /es/glossary/residual-connection/
term: residual-connection
title: "Conexión residual"
aka: "Residual connection, skip connection"
seo_title: "Conexión residual, cómo aprenden las redes profundas"
seo_description: "Qué es una conexión residual, por qué una red de 20 capas no aprende nada sin ella y qué es el flujo residual de un modelo de lenguaje, con código."
answer: "Una red neuronal es una cadena de capas. Cada una recibe una lista de números y hace con ella otra nueva. Una conexión residual suma al resultado de una capa los mismos números que llegaron a su entrada. Así la capa solo tiene que calcular qué añadir, y todo lo que ya había se conserva. Gracias a esto se pueden entrenar redes de decenas y cientos de capas. Sin ella, esas redes a menudo no aprenden nada."
draw:
  label: "Proporción de cifras escritas a mano que reconoce una red pequeña. 2 capas sin la conexión 87%, con ella 88%. 20 capas sin ella 10%, con ella 92%."
  rows:
    - { name: "2 capas sin ella", width: 87, text: "87%", rest: true }
    - { name: "2 capas con ella", width: 88, text: "88%" }
    - { name: "20 capas sin ella", width: 10, text: "10%", rest: true }
    - { name: "20 capas con ella", width: 92, text: "92%" }
  note: "Cuántas cifras escritas a mano reconoce una red pequeña sin la conexión residual y con ella. La red tiene 2 o 20 capas. Hay diez cifras posibles, así que un 10% equivale a responder al azar."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Conexiones residuales en un transformer escrito desde cero"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Cómo cambia GPT-2 su respuesta de una capa a otra"
sources:
  - "He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385). CVPR."
  - "Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). [Highway networks](https://arxiv.org/abs/1505.00387). arXiv."
  - "Elhage, N., Nanda, N., Olsson, C., et al. (2021). [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html). Transformer Circuits Thread."
near: [layernorm, transformer, logit-lens, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-residual-connection.png
og_image_alt: "Conexión residual, cómo aprenden las redes profundas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$y = x + F(x)$$

Aquí $$x$$ es la lista de números que llegó a la capa, $$F(x)$$ es lo que la capa calculó e $$y$$ es lo que pasa a la capa siguiente.

El residuo es la diferencia entre lo que debe salir y lo que ya hay. Eso es lo único que la capa aprende. Si entra un 5 y debe salir un 5,2, la capa tiene que dar 0,2. Si no hace falta cambiar nada, le basta con dar ceros.

## Una prueba con 20 capas

Entrenemos una red pequeña para que reconozca cifras escritas a mano, primero con 2 capas y luego con 20, sin la conexión residual (*without*) y con ella (*with*). Las dos versiones se distinguen en una línea de código.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)
seen, unseen = slice(0, 1400), slice(1400, None)

class Net(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(depth))
        self.out = nn.Linear(64, 10)
        self.residual = residual

    def forward(self, x):
        for layer in self.layers:
            new = torch.relu(layer(x))
            x = x + new if self.residual else new  # the whole difference
        return self.out(x)

print("layers  residual   right  gradient")
for depth in (2, 20):
    for residual in (False, True):
        torch.manual_seed(0)
        net = Net(depth, residual)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for step in range(300):
            rows = torch.randint(0, 1400, (64,))
            loss = nn.functional.cross_entropy(net(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            if step == 0:
                push = net.layers[0].weight.grad.norm().item()
            optimizer.step()
        right = (net(x[unseen]).argmax(dim=1) == y[unseen]).float().mean()
        print(f"{depth:6}  {'with' if residual else 'without':10}",
              f"{right:4.0%}  {push:.0e}")
```

<pre class="gl-out" markdown="0"><code>layers  residual   right  gradient
     2  without     87%  1e-01
     2  with        88%  3e-01
    20  without     10%  1e-08
    20  with        92%  3e+01</code></pre>

En la columna *right* está la proporción de respuestas correctas en 397 cifras que la red no vio en el entrenamiento. Con dos capas casi no hay diferencia. Con veinte, la red sin conexión residual responde al azar, y con ella acierta el 92% de las veces.

La razón se ve en la columna *gradient*, «gradiente». Una red aprende corrigiendo sus pesos, los números por los que multiplica. El gradiente indica con qué fuerza hay que corregir los de la primera capa. La notación 1e-08 significa 0,00000001, y 3e+01 significa 30.

La corrección se calcula desde el final de la red hacia el principio, y por el camino pasa por todas las capas. Sin la conexión, se reduce en cada una, y a la primera no le llega casi nada. Con ella, la corrección tiene un segundo camino de vuelta, a través de la suma, donde nada la reduce. A la primera capa llega incluso mayor, porque cada capa le añade su propia contribución.

## De dónde salió

En 2015 Kaiming He y sus colegas de Microsoft notaron algo extraño. Una red corriente de 56 capas, sin conexiones residuales, reconocía imágenes peor que una de 20. Fallaba más incluso con las imágenes de su propio entrenamiento, así que el problema era que no conseguía aprender bien.

Con conexiones residuales entrenaron una red de 152 capas y la llamaron ResNet. Un grupo de redes así ganó ese año ImageNet, un concurso de reconocimiento de imágenes. Solo en el 3,57% de las imágenes la respuesta correcta no estaba entre sus cinco intentos.

Unos meses antes, Rupesh Srivastava, Klaus Greff y Jürgen Schmidhuber habían descrito un diseño parecido, las *highway networks*. En ellas la red aprende por sí misma qué parte de la entrada deja pasar por fuera de la capa.

## El flujo residual en un modelo de lenguaje

Los modelos de lenguaje se basan en el [transformer](/glossary/transformer/). Cada una de sus capas hace dos cálculos. La atención reúne información de otras palabras y la [red feed-forward](/glossary/feed-forward/) la procesa. El resultado de cada uno se suma a lo que entró. Por eso el vector de un token, la lista de números que lo describe, atraviesa todo el modelo, y cada capa solo le añade algo. Ese camino se llama flujo residual (*residual stream*).

Al final el modelo convierte ese vector en una propuesta de palabra siguiente. El vector tiene la misma longitud después de cada capa, así que ese último paso también se puede dar a mitad de camino, para ver qué respondería el modelo en ese momento. En la [lección sobre GPT](/blog/2026/transformer-architectures-04-gpt/#6-the-logit-lens-gpt-2-changing-its-mind) lo hicimos con GPT-2 y vimos cómo cambia de una capa a otra su idea de la palabra siguiente.

## Dos cosas que conviene recordar

Solo se pueden sumar listas de la misma longitud. Si una capa cambia la longitud, la entrada pasa antes por otra tabla de pesos que la lleva al tamaño necesario.

Con cada suma los números del vector suelen crecer. Por eso la conexión residual se usa junto con una normalización, que los devuelve a un tamaño estándar, por ejemplo [LayerNorm](/glossary/layernorm/).
