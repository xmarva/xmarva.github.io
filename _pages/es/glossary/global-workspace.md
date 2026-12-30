---
layout: term
permalink: /es/glossary/global-workspace/
term: global-workspace
title: "Espacio de trabajo global"
aka: "Global workspace theory, GWT, espacio de trabajo neuronal global, GNWT"
seo_title: "Espacio de trabajo global, teoría de la conciencia"
seo_description: "La teoría del espacio de trabajo global dice que somos conscientes de lo que llega a todo el cerebro a la vez. La ignición, un modelo en Python y las pruebas."
answer: "La teoría del espacio de trabajo global dice que somos conscientes de aquello que llega a todo el cerebro a la vez. En el cerebro ocurren al mismo tiempo muchos procesos que no notamos. Uno reconoce caras, otro cuida el equilibrio, un tercero busca palabras. Cuando uno de los mensajes entra en un «espacio» común y se envía a todos los demás, podemos hablar de él, recordarlo y actuar. Según la teoría, eso es la conciencia. La idea la propuso Bernard Baars en 1988, y Stanislas Dehaene y Jean-Pierre Changeux la aplicaron al cerebro."
draw:
  label: "Actividad del espacio común según el brillo de la palabra. Con 0,6 y 0,7 no hay nada, con 0,8 y 1,0 la actividad es completa."
  rows:
    - { name: "brillo 0,6", width: 0, text: "0", rest: true }
    - { name: "brillo 0,7", width: 0, text: "0", rest: true }
    - { name: "brillo 0,8", width: 100, text: "1" }
    - { name: "brillo 1,0", width: 100, text: "1" }
  note: "Actividad del espacio común en el pequeño programa de abajo cuando se muestra una palabra por un instante. Una palabra algo más brillante lo activa por completo. No hay término medio."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "El espacio de trabajo global junto a otras cinco teorías y una gran prueba de 2025"
sources:
  - "Dehaene, S., & Naccache, L. (2001). [Towards a cognitive neuroscience of consciousness: basic evidence and a workspace framework](https://doi.org/10.1016/S0010-0277%2800%2900123-2). Cognition, 79(1–2), 1–37."
  - "Cogitate Consortium. (2025). [Adversarial testing of global neuronal workspace and integrated information theories of consciousness](https://doi.org/10.1038/s41586-025-08888-1). Nature, 642, 133–142."
  - "Cohen, M. A., Ortego, K., Kyroudis, A., & Pitts, M. (2020). [Distinguishing the neural correlates of perceptual awareness and postperceptual processing](https://doi.org/10.1523/JNEUROSCI.0120-20.2020). Journal of Neuroscience, 40(25), 4925–4935."
near: [integrated-information, covert-consciousness, working-memory, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-global-workspace.png
og_image_alt: "Espacio de trabajo global, teoría de la conciencia"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un tablón de anuncios para toda la oficina

Imagine una oficina con cien especialistas, cada uno en su mesa. Cada uno hace su trabajo, y los demás normalmente no saben nada de él. En el vestíbulo hay un solo tablón, con sitio para una hoja. Lo que está allí lo ven todos, y cada especialista puede usarlo en su trabajo.

La conciencia, en esta teoría, es lo que está ahora en el tablón. Así se entiende por qué somos conscientes de tan poco a la vez, aunque el cerebro haga muchísimo. En el tablón hay poco sitio.

La comparación con un tablón no es casual. Baars tomó la idea de programas de los años setenta en los que varias partes escribían sus hipótesis en un espacio compartido. En el cerebro, según Dehaene, el papel del tablón lo hace una red de células que une áreas alejadas entre sí, sobre todo de la parte delantera del cerebro y de la parietal, situada arriba y atrás.

## Por qué una palabra se ve o no se ve

Muestre una palabra en una pantalla durante unas centésimas de segundo. A veces las personas la ven y a veces dicen que no había nada, aunque la imagen sea la misma. Dehaene lo explica con la *ignición*, un encendido repentino de la actividad del cerebro. Si la señal es bastante fuerte, la actividad se extiende de repente por gran parte del cerebro, unos 300 milisegundos después de la palabra. Si es débil, se apaga.

Este es un modelo muy pequeño de eso. Tiene una zona que recibe las señales de los ojos y un espacio común, que se refuerzan entre sí.

```python
import numpy as np

def brain(strength, moments=60):
    sense, stage, first = 0.0, 0.0, 0.0                      # activity of the sensory area and of the common workspace
    for t in range(moments):
        signal = strength if t < 5 else 0.0                  # the word is on the screen for five moments
        sense += 0.3 * (signal - sense) + 0.15 * stage       # the workspace supports what has already got into it
        excited = 1 / (1 + np.exp(-12 * (sense + 0.6 * stage - 0.62)))
        stage += 0.3 * (excited - stage)
        if t == 4:
            first = sense                                    # the first answer of the senses, before the word goes out
    return first, stage

print("brightness  senses  workspace")
for strength in (0.2, 0.4, 0.6, 0.7, 0.8, 1.0):
    first, stage = brain(strength)
    print(f"{strength:10.1f}  {first:6.2f}  {stage:9.2f}")
```

<pre class="gl-out" markdown="0"><code>brightness  senses  workspace
       0.2    0.17       0.00
       0.4    0.34       0.00
       0.6    0.51       0.00
       0.7    0.61       0.00
       0.8    0.72       1.00
       1.0    0.94       1.00</code></pre>

A la izquierda está el brillo de la palabra (*brightness*). Al lado, con qué fuerza responden los sentidos (*senses*) mientras la palabra está en la pantalla, y después, qué actividad tiene el espacio común al cabo de un rato (*workspace*).

Los sentidos responden cada vez con más fuerza, paso a paso, de 0,17 a 0,94. El espacio común no reacciona a los brillos bajos, y a partir de 0,8 se activa de golpe. Entre un brillo de 0,7 y uno de 0,8 la diferencia es pequeña para la vista, pero enorme para el espacio común. Ocurre porque el espacio común, en cuanto se activa, refuerza él mismo la señal. No es un modelo del cerebro real, todos sus números son inventados. Solo muestra cómo un cambio pequeño puede dar una respuesta de «todo o nada».

## Qué mostraron las pruebas

En 2025 un grupo grande de laboratorios publicó una prueba de dos teorías, esta y la [teoría de la información integrada](/glossary/integrated-information/). Los autores de ambas habían acordado antes qué predice cada una. 256 personas miraron caras, objetos y letras mientras se registraba la actividad de su cerebro.

- **Lo que se cumplió.** Qué clase de cosa miraba la persona, una cara o una letra, se podía saber también por la actividad de la parte delantera del cerebro, como esperaba la teoría.
- **Lo que no se cumplió.** La teoría predecía un segundo estallido de actividad cuando la imagen desaparece, porque eso también es una noticia para todo el cerebro. No se encontró.

Hay otra duda. Una de las señales del cerebro que durante mucho tiempo se consideró una marca de la conciencia desaparece si no se pide a las personas que digan lo que han visto. Quizá era una marca de que preparaban la respuesta.

## Qué no explica la teoría

Explica bien de qué información podemos hablar y cuál podemos usar. Por qué eso además *se siente* de alguna manera es otra pregunta, el [problema difícil](/glossary/hard-problem/). Algunos partidarios de la teoría creen que ya no queda nada que explicar.

La teoría se menciona a menudo al hablar de la IA, porque un espacio compartido para los mensajes también se puede hacer en un programa. La respuesta a si un programa así sería consciente depende de lo que se piense del [funcionalismo](/glossary/functionalism/), la idea de que la mente se define por la función que cumple, sin importar de qué esté hecha.
