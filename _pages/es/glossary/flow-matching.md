---
layout: term
permalink: /es/glossary/flow-matching/
term: flow-matching
title: "Flow matching"
aka: "Rectified flow, emparejamiento de flujos"
seo_title: "Flow matching, cómo se lleva el ruido a una imagen"
seo_description: "En flow matching una red aprende hacia dónde mover el ruido para que se vuelva una imagen. Cómo se entrena, por qué necesita menos pasos, con código."
answer: "Flow matching, «emparejamiento de flujos», es una forma de enseñar a una red neuronal a convertir ruido aleatorio en imágenes, sonido u otros datos. Para la computadora una imagen es un conjunto de números, y la red aprende a decir en qué dirección hay que cambiar ahora cada uno. En el entrenamiento el ruido se convierte en una imagen real de manera uniforme, como en línea recta, y la dirección de ese cambio es la respuesta correcta. Para hacer una imagen nueva se empieza con ruido y se dan unos pasos hacia donde indica la red. Así funcionan el generador de imágenes Stable Diffusion 3 y muchos modelos de video."
draw:
  label: "Proporción de puntos que llegaron a uno de los dos montones según el número de pasos. 1 paso 0%, 2 pasos 44%, 4 pasos 86%, 8 pasos 94%."
  rows:
    - { name: "1 paso", width: 0, text: "0%", rest: true }
    - { name: "2 pasos", width: 44, text: "44%", rest: true }
    - { name: "4 pasos", width: 86, text: "86%" }
    - { name: "8 pasos", width: 94, text: "94%" }
  note: "Una red pequeña convertía números aleatorios en números cercanos a −2 y a 2. Las barras muestran qué proporción quedó cerca de uno de esos valores cuando los movía en un paso, dos, cuatro u ocho."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "De dónde sacan los modelos de difusión lo que se les pide dibujar"
sources:
  - "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR 2023."
  - "Liu, X., Gong, C., & Liu, Q. (2022). [Flow straight and fast: learning to generate and transfer data with rectified flow](https://arxiv.org/abs/2209.03003). ICLR 2023."
near: [diffusion-model, latent-diffusion, classifier-free-guidance]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-flow-matching.png
og_image_alt: "Flow matching, cómo se lleva el ruido a una imagen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se entrena

Para entrenar solo hacen falta pares formados al azar, cada uno con un ruido y un ejemplo real.

$$x_t = (1 - t)\, x_0 + t\, x_1, \qquad v = x_1 - x_0$$

Aquí $$x_0$$ es ruido, $$x_1$$, una imagen real, y $$t$$, un número de 0 a 1, el lugar en el camino. Con $$t = 0$$ hay solo ruido, con $$t = 1$$, solo la imagen, y con $$t = 0{,}5$$, la mitad de cada uno. La letra $$v$$ es la dirección del ruido a la imagen. A la red se le dan $$x_t$$ y $$t$$, y tiene que decir $$v$$. El error es el cuadrado de la diferencia entre su respuesta y la correcta.

Hay muchísimas líneas así, y se cruzan. En un cruce la red no puede saber en cuál de ellas está, así que aprende la dirección media. Eso basta para llevar el ruido adonde están las imágenes reales. Ese movimiento de todos los números a la vez se llama flujo.

## El flujo más sencillo

En lugar de imágenes tomamos números corrientes. Los datos reales están en dos montones, cerca de −2 y cerca de 2, y el ruido son números aleatorios en torno a cero.

```python
import torch

torch.manual_seed(0)
data = torch.cat([torch.randn(5000, 1) * 0.2 - 2, torch.randn(5000, 1) * 0.2 + 2])     # two heaps, at -2 and 2
net = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(3000):
    x = data[torch.randint(len(data), (1024,))]
    noise, t = torch.randn(1024, 1), torch.rand(1024, 1)
    point = (1 - t) * noise + t * x                       # a place on the straight line from noise to data
    loss = ((net(torch.cat([point, t], 1)) - (x - noise)) ** 2).mean()        # learn the direction
    optimizer.zero_grad(); loss.backward(); optimizer.step()

def draw(x, steps):
    path = [x]
    for k in range(steps):
        with torch.no_grad():
            x = x + net(torch.cat([x, torch.full_like(x, k / steps)], 1)) / steps
        path.append(x)
    return path

path = draw(torch.tensor([[-1.0], [-0.2], [0.5]]), 8)
for start in range(3):
    print("from", f"{path[0][start, 0]:5.2f}", "to", " ".join(f"{p[start, 0]:5.2f}" for p in path[1:]))
for steps in (1, 2, 4, 8, 32):
    x = draw(torch.randn(10_000, 1), steps)[-1]
    print(f"{steps:2} steps   {((x.abs() - 2).abs() < 0.5).float().mean():.0%} of the points got into a heap")
```

<pre class="gl-out" markdown="0"><code>from -1.00 to -0.85 -0.80 -0.87 -1.05 -1.29 -1.52 -1.76 -1.99
from -0.20 to -0.15 -0.14 -0.17 -0.29 -0.59 -1.03 -1.42 -1.74
from  0.50 to  0.43  0.41  0.46  0.64  0.96  1.30  1.61  1.89
 1 steps   0% of the points got into a heap
 2 steps   44% of the points got into a heap
 4 steps   86% of the points got into a heap
 8 steps   94% of the points got into a heap
32 steps   97% of the points got into a heap</code></pre>

Las tres primeras líneas muestran el camino de tres números en ocho pasos. El número −1,00 primero se movió un poco hacia el centro, a −0,80, y luego llegó a −1,99. El número 0,50 llegó a 1,89. Al principio, cuando casi todo es ruido, la red aún no sabe a qué montón irá el número, y por eso lo lleva hacia el punto medio entre los dos, el cero. Más tarde queda claro qué montón está más cerca, y el número va hacia él.

Debajo está la proporción de puntos que llegaron a un montón (*got into a heap*) según el número de pasos (*steps*). En un paso no llegó ninguno, porque la dirección inicial lleva al cero, al lugar vacío entre los dos montones. En cuatro pasos llegó el 86%, y en 32, el 97%.

## En qué se diferencia de la difusión

Un [modelo de difusión](/glossary/diffusion-model/) aprende a decir qué ruido se añadió. Allí el ruido se añade con una regla más complicada, y el camino del ruido a la imagen es curvo. En flow matching las líneas del entrenamiento son rectas, así que el camino que sigue la red también suele salir más recto, aunque puede curvarse, como en el ejemplo de arriba. Cuanto más recto es, menos pasos hacen falta.

En la página sobre el [modelo de difusión](/glossary/diffusion-model/#flow-matching) enseñamos a dos redes pequeñas a reunir puntos en el dibujo de un cerebro y contamos qué proporción cayó sobre sus líneas. En 16 pasos fue el 72% con flow matching y el 66% con difusión, y con puro ruido es el 24%. En 64 pasos casi se igualaron, con el 77% y el 75%. Los dos enfoques son parientes cercanos, y uno se puede convertir en el otro.

El método lo describieron en 2022 Yaron Lipman y sus colegas. Casi a la vez Xingchao Liu y sus colegas llegaron a él por otro camino y lo llamaron *rectified flow*, «flujo rectificado». Su segunda idea fue entrenar la red otra vez con pares que había hecho ella misma. Entonces los caminos se vuelven casi rectos, y una imagen se puede hacer en uno o dos pasos, aunque con cierta pérdida de calidad.

## Dónde se usa

Así hacen imágenes Stable Diffusion 3 y Flux. El mismo método se usa en modelos de video, de voz y de movimientos de robots, y en biología, para predecir la forma de las proteínas. En todos estos casos una red lleva números aleatorios a algo que se parece a los datos reales.
