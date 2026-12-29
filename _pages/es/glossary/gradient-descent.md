---
layout: term
permalink: /es/glossary/gradient-descent/
term: gradient-descent
title: Descenso de gradiente
aka: Gradient descent, tasa de aprendizaje, SGD
seo_title: Descenso de gradiente y tasa de aprendizaje, a la vista
seo_description: "Cómo aprende una red neuronal paso a paso, qué pasa si la tasa de aprendizaje es muy alta y cómo quedarse atrapado en un hoyo. Pruébelo, con ejemplo en Python."
answer: El descenso de gradiente es una forma de aprender de los errores a pasos pequeños. El modelo mira hacia dónde crece el error y da un paso en sentido contrario. Lo repite millones de veces, hasta que el error es lo bastante pequeño o se acaba el dinero.
play:
  rate: Tasa de aprendizaje
  start: Dónde empezar
  deep: "Llegó al fondo en {steps} pasos."
  shallow: "Se quedó en el valle menos hondo después de {steps} pasos. Hay uno más profundo, pero desde aquí todo es cuesta arriba, así que para qué irse."
  top: "Se sentó en la cima. No hay pendiente hacia ningún lado, así que no se mueve."
  walks: "Va bien, pero cuarenta pasos no le alcanzaron. La tasa es muy baja."
  jumps: "Rebota de una pared a otra. El paso es demasiado largo, y el fondo siempre queda atrás."
  away: "Se salió de la imagen en el paso {steps}. Cada salto fue más largo que el anterior."
  note: La altura de la curva es el error del modelo, y la posición horizontal es su único peso. Los puntos marcan cuarenta pasos. Empiece en 2,2 y suba la tasa a 0,4, y verá que un paso largo a veces lo saca a uno del hoyo.
draw:
  label: "Treinta pasos por un valle alargado. El descenso común rebota de pared en pared, el descenso con impulso va en una curva suave, Adam camina hacia el centro casi en línea recta."
  plain: "descenso común"
  push: "con impulso"
  adam: "Adam"
  left: "queda"
  note: "El mismo valle alargado visto desde arriba, treinta pasos cada uno. El fondo está en medio de los anillos, a la derecha. El porcentaje dice cuánto queda del error inicial."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "La tasa de aprendizaje, el calentamiento y lo que pasa sin él"
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "El descenso de gradiente en una red viva de neuronas, y en fórmulas"
sources:
  - "Cauchy, A.-L. (1847). Méthode générale pour la résolution des systèmes d’équations simultanées. *Comptes rendus hebdomadaires des séances de l’Académie des sciences*, 25, 536–538."
  - "Robbins, H., & Monro, S. (1951). [A stochastic approximation method](https://doi.org/10.1214/aoms/1177729586). *The Annals of Mathematical Statistics*, 22(3), 400–407."
  - "Dauphin, Y., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). [Identifying and attacking the saddle point problem in high-dimensional non-convex optimization](https://arxiv.org/abs/1406.2572). NeurIPS."
  - "Ruder, S. (2016). [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747). arXiv."
near: [learning-rate, warmup, backpropagation, muon, overfitting]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gradient-descent.png
og_image_alt: Descenso de gradiente y tasa de aprendizaje, a la vista
last_modified_at: 2026-12-29
---

{% include glossary/gradient-descent.liquid %}

## Cómo bajar de un cerro con neblina

Imagine que está en una ladera, con neblina cerrada, y quiere bajar al valle. Solo ve el suelo que pisa. Lo sensato es tantear hacia dónde baja, dar un paso y volver a tantear.

La ladera es el error del modelo, y el lugar donde uno está son sus pesos, los números que cambia el entrenamiento. La inclinación del suelo se llama gradiente, y la trae la [retropropagación](/blog/2026/cognitive-science-02-biological-neuron/#9-learning-without-backpropagation).

$$w \leftarrow w - \eta \, \nabla L(w)$$

$$w$$ son los pesos, $$L$$ es el error, $$\nabla L$$ es la dirección en que crece más rápido y $$\eta$$ es la tasa de aprendizaje. El signo menos del medio es todo el método: ir hacia donde el error disminuye.

## Una prueba con calificaciones

Supongamos que cinco estudiantes se prepararon entre una y cinco horas y sacaron de 52 a 74 puntos. Le pediremos al descenso de gradiente que encuentre la recta que convierte las horas en puntos, y luego la compararemos con la solución exacta.

```python
import numpy as np

hours = np.array([1, 2, 3, 4, 5.0])          # spent studying
score = np.array([52, 58, 61, 70, 74.0])     # marks

def learn(rate, steps=2000):
    a = b = 0.0                  # score = a * hours + b, knowing nothing
    for _ in range(steps):
        error = a * hours + b - score
        a -= rate * 2 * (error * hours).mean()    # against the slope
        b -= rate * 2 * error.mean()
    return a, b

for rate in (0.0001, 0.01, 0.05):
    a, b = learn(rate)
    print(f"rate {rate}: score = {a:.2f} * hours + {b:.2f}")
a, b = learn(0.1, steps=50)
print(f"rate 0.1: score = {a:.1e} * hours + {b:.1e}")
print("exact answer:", np.polyfit(hours, score, 1).round(2))
```

<pre class="gl-out" markdown="0"><code>rate 0.0001: score = 16.19 * hours + 7.40
rate 0.01: score = 5.61 * hours + 46.15
rate 0.05: score = 5.60 * hours + 46.20
rate 0.1: score = -1.0e+08 * hours + -2.8e+07
exact answer: [ 5.6 46.2]</code></pre>

Con una tasa de 0,05 la respuesta coincide hasta el último decimal. Con 0,0001, dos mil pasos no alcanzaron ni para la mitad del camino. Con 0,1 los pasos son demasiado largos, y cada uno se pasa más que el anterior. Después de cincuenta, cada hora de estudio quita cien millones de puntos, cosa que muchos estudiantes sospechaban desde siempre.

## La tasa de aprendizaje {#learning-rate}

Difícilmente hay en el entrenamiento un número más importante.

| Tasa | Qué pasa |
|---|---|
| Muy baja | llega, aunque no pronto, y puede quedarse en el primer hoyo del camino |
| Justa | el error cae rápido, y luego cada vez más despacio |
| Algo alta | el error tiembla y no baja de cierto nivel |
| Demasiado alta | el error crece, y pronto el programa muestra en su lugar NaN, es decir, «no es un número» |

Por eso la tasa cambia sobre la marcha. Primero viene un calentamiento. La tasa empieza casi en cero y se sube poco a poco, para que los pesos aleatorios no se disparen. Después se entrena con la tasa completa, y hacia el final se baja.

## Y si es el valle equivocado

En la imagen es fácil quedarse en un hoyo poco profundo. A las redes de verdad les va mejor de lo que parece. Tienen miles de millones de pesos, y una trampa tiene que ir cuesta arriba en todas las direcciones a la vez. Casi siempre queda al menos una que todavía baja. Estorban más los puntos de silla y las mesetas largas donde la pendiente apenas se siente. Un punto de silla es un lugar llano desde el que unos caminos suben y otros bajan.

## Quién baja y cómo

| Método | Qué hace |
|---|---|
| Descenso simple | mira todos los datos antes de cada paso |
| Estocástico, SGD | toma un puñado de ejemplos, y el paso sale inexacto y barato |
| Con impulso | acelera si la pendiente lleva mucho rato hacia el mismo lado |
| Adam y [AdamW](/glossary/muon/#adamw) | le buscan a cada peso su propio paso |
| [Muon](/glossary/muon/) | empareja la fuerza del paso entre direcciones |

{% include glossary/gradient-descent-ways.liquid %}

## Más viejo que el teléfono

El método lo inventó Augustin-Louis Cauchy en 1847. Quería calcular las órbitas de los cuerpos celestes y estaba cansado de resolver de frente enormes sistemas de ecuaciones. La versión estocástica llegó en 1951, de la mano de Herbert Robbins y Sutton Monro. Las redes neuronales lo encontraron listo para usar.
