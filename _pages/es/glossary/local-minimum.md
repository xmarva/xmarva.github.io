---
layout: term
permalink: /es/glossary/local-minimum/
term: local-minimum
title: "Mínimo local"
aka: "Local minimum, mínimo local y global"
seo_title: "Mínimo local y global, dónde se atasca el entrenamiento"
seo_description: "Un mínimo local es más bajo que todo lo que lo rodea, aunque existe otro más profundo. Cinco descensos en Python y por qué afecta poco a las redes grandes."
answer: "Un mínimo local es un lugar más bajo que todo lo que lo rodea, aunque más lejos exista otro más profundo. El más profundo de todos se llama mínimo global. Un entrenamiento que siempre va hacia abajo se detiene en el primer valle al que llega y no puede salir. Durante mucho tiempo se creyó que este era el principal peligro para las redes neuronales. Después resultó que en las redes grandes los valles son casi igual de buenos."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Dónde termina un descenso y qué lo ayuda a seguir"
sources:
  - "Choromanska, A., Henaff, M., Mathieu, M., Ben Arous, G., & LeCun, Y. (2014). [The loss surfaces of multilayer networks](https://arxiv.org/abs/1412.0233). AISTATS 2015."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [saddle-point, convexity, momentum, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-local-minimum.png
og_image_alt: "Mínimo local y global, dónde se atasca el entrenamiento"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/local-minimum.liquid %}

## Una bola en las montañas

Deje rodar una bola por una montaña. Se detendrá en la hondonada más cercana. Quizá detrás de la siguiente cresta haya un valle mucho más profundo, pero la bola no lo sabe, y para llegar tendría que subir.

El [descenso de gradiente](/glossary/gradient-descent/) se comporta igual. En cada paso mira la pendiente que tiene bajo los pies y baja. En el fondo de una hondonada la pendiente es cero, y los pasos se acaban.

## Cinco inicios y dos respuestas

Tomemos una curva con dos valles. El de la izquierda es profundo y el de la derecha, poco profundo. Empezamos el descenso desde cinco lugares.

```python
def error(x):
    return x ** 4 - 3 * x ** 2 + x + 4

def slope(x):
    return 4 * x ** 3 - 6 * x + 1

for start in (-2, -0.5, 0.1, 0.5, 2):
    x = start
    for _ in range(200):
        x -= 0.05 * slope(x)
    print(f"start {start:4}   stops at {x:5.2f}   error {error(x):5.2f}")
```

<pre class="gl-out" markdown="0"><code>start   -2   stops at -1.30   error  0.49
start -0.5   stops at -1.30   error  0.49
start  0.1   stops at -1.30   error  0.49
start  0.5   stops at  1.13   error  2.93
start    2   stops at  1.13   error  2.93</code></pre>

*Start* es el lugar de inicio, *stops at*, donde se detiene, y *error*, el error en ese lugar. Desde los tres primeros lugares el descenso llegó a −1,30, donde el error es 0,49. Es el mínimo global. Desde 0,5 y desde 2 llegó a 1,13, con un error de 2,93, y se quedó allí. La regla del descenso es la misma en los cinco casos, y solo cambia el punto de partida.

Los dos inicios del medio son los más interesantes. Los puntos 0,1 y 0,5 están cerca, pero la cima de la colina queda entre ellos, así que desde ellos la bola rueda en sentidos opuestos.

## Qué se hace al respecto

**Varios inicios.** Un modelo pequeño se puede entrenar unas cuantas veces desde pesos aleatorios distintos y quedarse con el mejor resultado.

**Ruido.** Si la pendiente se mide con una pequeña porción de datos al azar, cada vez es un poco inexacta. Esos errores empujan la bola, que puede saltar fuera de una hondonada poco profunda. Es una ventaja casual del [descenso de gradiente estocástico](/glossary/stochastic-gradient-descent/).

**Velocidad.** Con el [momento](/glossary/momentum/) la bola conserva una parte de su velocidad y rueda por encima de los baches pequeños.

## Por qué las redes grandes tienen suerte

En los años noventa muchos investigadores dejaron las redes neuronales por otros métodos, y una de las razones era que el entrenamiento puede atascarse. Para los métodos con un error [convexo](/glossary/convexity/) hay una garantía, y para las redes no hay ninguna.

Pero las redes grandes se entrenaban bien de todos modos. En 2014 Anna Choromanska, Yann LeCun y sus colegas entrenaron muchas redes de distintos tamaños desde inicios diferentes. Las pequeñas acababan con errores muy distintos. En las grandes, casi todos los intentos terminaban en más o menos el mismo buen nivel.

Hay una razón sencilla para esperarlo. Para quedar atascada, la bola no debe tener ningún camino hacia abajo en ninguna dirección. Cuando hay dos direcciones, eso pasa a menudo. Cuando hay millones, casi siempre alguna lleva hacia abajo, y el lugar resulta ser una [silla de montar](/glossary/saddle-point/).
