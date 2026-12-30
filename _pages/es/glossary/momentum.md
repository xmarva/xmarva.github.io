---
layout: term
permalink: /es/glossary/momentum/
term: momentum
title: "Momento"
aka: "Momentum, método de la bola pesada, inercia"
seo_title: "Momento al entrenar, o un descenso que guarda velocidad"
seo_description: "Con el momento, cada paso del entrenamiento conserva una parte del anterior, como una bola pesada cuesta abajo. Oscila menos y llega antes. Con Python."
answer: "El momento es un añadido al descenso de gradiente. Cada paso conserva una parte del anterior, igual que una bola pesada sigue rodando hacia donde rodaba. Si la pendiente empuja ya a un lado, ya al otro, los empujones se anulan. Si empuja mucho tiempo en la misma dirección, la velocidad se acumula. Así el descenso oscila menos y llega antes."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cómo se acumula la velocidad al entrenar un modelo"
sources:
  - "Polyak, B. T. (1964). [Some methods of speeding up the convergence of iteration methods](https://doi.org/10.1016/0041-5553(64)90137-5). USSR Computational Mathematics and Mathematical Physics, 4(5), 1–17."
  - "Sutskever, I., Martens, J., Dahl, G., & Hinton, G. (2013). [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html). ICML."
near: [stochastic-gradient-descent, adam, exponential-moving-average, muon]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-momentum.png
og_image_alt: "Momento al entrenar, o un descenso que guarda velocidad"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/momentum.liquid %}

## Una bola en una ladera

Imagine a dos viajeros que bajan a un valle. El primero es ligero y en cada instante va exactamente hacia donde lo lleva la pendiente bajo sus pies. El segundo es una bola pesada. Un bache pequeño no la desvía, y en una ladera larga y suave rueda cada vez más rápido.

El [descenso de gradiente](/glossary/gradient-descent/) común es el primer viajero y olvida enseguida el paso anterior. El momento añade memoria.

$$v \leftarrow \beta\, v - \eta\, g, \qquad w \leftarrow w + v$$

La flecha significa que el número de la izquierda recibe un valor nuevo. Aquí $$g$$ es el [gradiente](/glossary/gradient/), es decir, la pendiente en ese lugar, $$\eta$$ es el tamaño del paso, $$v$$ es la velocidad y $$w$$ es el peso, el número que se entrena. El número $$\beta$$ dice qué parte de la velocidad se conserva, y suele ser 0,9.

## Un valle largo y estrecho

Donde más ayuda es en un valle empinado a lo ancho y casi plano a lo largo. Un paso grande nos lanzaría de pared a pared, y con uno pequeño se tarda una eternidad en recorrer el fondo. Supongamos que la pendiente a lo ancho es 50 veces más fuerte que a lo largo.

```python
import numpy as np

slopes = np.array([1.0, 50.0])           # a valley: gentle along, steep across

for keep in (0.0, 0.5, 0.9):
    place, speed = np.array([10.0, 1.0]), np.zeros(2)
    steps = 0
    while np.abs(place).max() > 0.01 and steps < 5000:
        speed = keep * speed - 0.03 * slopes * place
        place = place + speed
        steps += 1
    print(f"keeps {keep:.0%} of the speed   steps to the bottom {steps}")
```

<pre class="gl-out" markdown="0"><code>keeps 0% of the speed   steps to the bottom 227
keeps 50% of the speed   steps to the bottom 105
keeps 90% of the speed   steps to the bottom 84</code></pre>

*Keeps … of the speed* es la parte de la velocidad que se conserva, y *steps to the bottom*, los pasos hasta el fondo. Sin memoria hacen falta 227 pasos. Si se conserva la mitad de la velocidad bastan 105, y con el 90%, 84. A lo ancho del valle los empujones llegan por turnos desde los dos lados y se anulan. A lo largo todos apuntan hacia el mismo lado y se suman.

Con $$\beta = 0{,}9$$ un empujón constante acaba dando una velocidad diez veces mayor que un solo paso, porque $$1 + 0{,}9 + 0{,}9^2 + \dots = 10$$.

## Qué puede salir mal

Una bola pesada no puede detenerse de golpe. Pasa de largo el fondo, sube por la otra ladera y vuelve. Si se conserva demasiada velocidad, esas oscilaciones duran mucho. En nuestro ejemplo, el 99% sería peor que el 90%.

Yurii Nesterov propuso una corrección en 1983. La pendiente se mide un poco más adelante, donde la bola está a punto de llegar, y así frena a tiempo.

## El momento en el entrenamiento moderno

El método lo describió Boris Polyak en 1964. En 2013 Ilya Sutskever y sus colegas mostraron que, con el momento y los pesos iniciales bien elegidos, las redes profundas se pueden entrenar sin los métodos más complicados que antes se creían necesarios.

[Adam](/glossary/adam/) conserva la idea. En lugar del último gradiente usa la [media móvil](/glossary/exponential-moving-average/) de los recientes. Y el optimizador [Muon](/glossary/muon/) primero acumula momento y luego hace que el paso mida más o menos lo mismo en todas las direcciones.
