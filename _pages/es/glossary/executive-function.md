---
layout: term
permalink: /es/glossary/executive-function/
term: executive-function
title: "Funciones ejecutivas"
aka: "Executive function, control cognitivo"
seo_title: "Funciones ejecutivas, cómo frena el cerebro un hábito"
seo_description: "Las funciones ejecutivas mantienen una meta, frenan hábitos y permiten cambiar de tarea. La prueba de Stroop en Python, tres habilidades y si se entrenan."
answer: "Las funciones ejecutivas son las habilidades con las que una persona controla su propia conducta. Las principales son tres: frenar un hábito o un impulso, mantener presente la tarea y cambiar a otra cosa. Dependen en gran parte de la corteza prefrontal y exigen esfuerzo, por eso se debilitan cuando uno está cansado o apurado."
lessons:
  - url: /blog/2025/creative-ai/
    why: "Cómo sopesa el cerebro las ideas y elige entre ellas"
sources:
  - "Stroop, J. R. (1935). [Studies of interference in serial verbal reactions](https://doi.org/10.1037/h0054651). Journal of Experimental Psychology, 18(6), 643–662."
  - "Miyake, A., Friedman, N. P., Emerson, M. J., et al. (2000). [The unity and diversity of executive functions and their contributions to complex \"Frontal Lobe\" tasks: a latent variable analysis](https://doi.org/10.1006/cogp.1999.0734). Cognitive Psychology, 41(1), 49–100."
  - "Diamond, A. (2013). [Executive functions](https://doi.org/10.1146/annurev-psych-113011-143750). Annual Review of Psychology, 64, 135–168."
  - "McKenzie, I. R., Lyzhov, A., Pieler, M., et al. (2023). [Inverse scaling: when bigger isn’t better](https://arxiv.org/abs/2306.09479). TMLR."
near: [prefrontal-cortex, working-memory, selective-attention, default-mode-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-executive-function.png
og_image_alt: "Funciones ejecutivas, cómo frena el cerebro un hábito"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/executive-function.liquid %}

## Una prueba con palabras de colores

La palabra «rojo» está escrita en azul. Diga el color de las letras. Dan ganas de decir «rojo», y cuesta un esfuerzo decir «azul».

En 1935 John Ridley Stroop pidió a unos estudiantes que nombraran los colores de cien palabras así. Con simples cuadrados de colores tardaban 63 segundos, y con las palabras 110. Nadie les pidió que leyeran, pero la lectura no se puede apagar.

## Dos caminos en una cabeza

Leer es un hábito de muchos años y va por una carretera ancha. Nombrar colores es un ejercicio poco frecuente, y su camino es estrecho. Hagamos un modelo pequeño. Cada camino empuja su propia respuesta, dos respuestas distintas se estorban y la meta «nombrar el color» debilita el hábito de leer.

```python
READING, NAMING = 1.0, 0.4                              # a habit of many years and a rare exercise

def answer(word, ink, goal):
    """Both paths push towards their own answer until one of them collects enough."""
    score, moment = {}, 0
    while max(score.values(), default=0) < 10:
        moment += 1
        score[word] = score.get(word, 0) + READING * (0.2 if goal else 1)   # the goal weakens the habit
        score[ink] = score.get(ink, 0) + NAMING
        if len(score) == 2:                                                 # two answers get in each other's way
            score = {k: max(v - 0.15, 0) for k, v in score.items()}
    return max(score, key=score.get), moment

for word, ink in (("red", "red"), ("red", "blue")):
    for goal in (True, False):
        said, moments = answer(word, ink, goal)
        print(f'the word "{word}" in {ink:4s} ink, goal kept: {"yes" if goal else "no ":3s} says {said}, {moments} moments')
```

<pre class="gl-out" markdown="0"><code>the word "red" in red  ink, goal kept: yes says red, 17 moments
the word "red" in red  ink, goal kept: no  says red, 8 moments
the word "red" in blue ink, goal kept: yes says blue, 40 moments
the word "red" in blue ink, goal kept: no  says red, 12 moments</code></pre>

*The word "red" in blue ink* es la palabra «rojo» escrita en azul; *goal kept*, si la persona mantiene presente la tarea; *says*, qué dice; *moments*, cuántos pasos hicieron falta. Cuando se mantiene la meta, la respuesta es correcta, pero con una palabra que no coincide tarda más del doble. Cuando se olvida, la respuesta llega rápido, pero con esa palabra es errónea. La fuerza de los caminos se eligió para el ejemplo, pero las personas reales se comportan igual.

## Tres habilidades

En 2000 Akira Miyake y sus colegas dieron a 137 estudiantes un conjunto de pruebas y miraron qué resultados iban juntos. Destacaron tres habilidades: frenar, actualizar lo que hay en la [memoria de trabajo](/glossary/working-memory/), es decir, lo que uno tiene en mente en ese momento, y cambiar de tarea. Están emparentadas, pero son distintas. Una persona puede ser fuerte en una y más floja en otra.

Las usamos todo el tiempo. Usted se guarda una palabra hiriente. Camino a la tienda mantiene presentes tres compras. Responde un mensaje y vuelve a donde se había quedado.

Todas dependen en gran parte de la [corteza prefrontal](/glossary/prefrontal-cortex/). Esta madura tarde, por eso a los niños les cuestan más estas cosas.

## ¿Se pueden entrenar?

Es fácil mejorar en un ejercicio concreto. Pero casi no se traslada a la vida. Los juegos «para el cerebro» enseñan a jugar a esos juegos. Ayudan más dormir bien, hacer deporte y los hábitos que eligen por usted. Si el teléfono está en otra habitación, no hay nada que frenar.

## ¿Las tienen los programas?

Los modelos de lenguaje también tienen su hábito. Pídale a un modelo que termine una cita famosa de una manera nueva, y puede que aun así dé el final conocido. En pruebas de este tipo los modelos grandes a veces lo hicieron peor que los pequeños, porque conocían mejor las citas. Es la misma trampa que la de las palabras de colores.
