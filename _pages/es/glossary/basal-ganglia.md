---
layout: term
permalink: /es/glossary/basal-ganglia/
term: basal-ganglia
title: "Ganglios basales"
aka: "Basal ganglia, núcleos basales"
seo_title: "Ganglios basales, cómo elige el cerebro qué hacer"
seo_description: "Los ganglios basales retienen todas las acciones y dejan pasar una. Un modelo en Python, la enfermedad de Parkinson, un hombre que solo podía ir en bicicleta."
answer: "Los ganglios basales son varios grupos de células nerviosas en lo profundo del cerebro. Ayudan a elegir una acción entre muchas y a retener las demás. La dopamina facilita esa elección. Cuando hay poca, como en la enfermedad de Parkinson, cuesta empezar un movimiento. De los ganglios basales dependen también los hábitos."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Qué tiene en común la dopamina con el entrenamiento de programas"
sources:
  - "Redgrave, P., Prescott, T. J., & Gurney, K. (1999). [The basal ganglia: a vertebrate solution to the selection problem?](https://doi.org/10.1016/S0306-4522(98)00319-4). Neuroscience, 89(4), 1009–1023."
  - "DeLong, M. R. (1990). [Primate models of movement disorders of basal ganglia origin](https://doi.org/10.1016/0166-2236(90)90110-V). Trends in Neurosciences, 13(7), 281–285."
  - "Snijders, A. H., & Bloem, B. R. (2010). [Images in clinical medicine. Cycling for freezing of gait](https://doi.org/10.1056/NEJMicm0810287). New England Journal of Medicine, 362(13), e46."
  - "Yin, H. H., & Knowlton, B. J. (2006). [The role of the basal ganglia in habit formation](https://doi.org/10.1038/nrn1919). Nature Reviews Neuroscience, 7(6), 464–476."
  - "Graybiel, A. M. (2008). [Habits, rituals, and the evaluative brain](https://doi.org/10.1146/annurev.neuro.29.051605.112851). Annual Review of Neuroscience, 31, 359–387."
near: [dopamine, reward-prediction-error, procedural-memory, motor-cortex]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-basal-ganglia.png
og_image_alt: "Ganglios basales, cómo elige el cerebro qué hacer"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/basal-ganglia.liquid %}

## Muchos deseos y un solo cuerpo

Usted está sentado en un sillón. Tiene sed, debería levantarse y le pica una oreja. No se puede hacer todo a la vez con las mismas manos, así que algo tiene que ganar.

En 1999 Peter Redgrave y sus colegas propusieron que de eso se ocupan los ganglios basales. Las distintas partes del cerebro proponen acciones, y los ganglios basales eligen. Así funcionan los peces, las aves y las personas, de modo que este mecanismo tiene más de 500 millones de años.

## El freno que siempre está puesto

La elección funciona de una manera inesperada. Las células de la salida de los ganglios basales están activas todo el tiempo y retienen cualquier movimiento. Para dejar pasar una acción tienen que callar un instante, y solo para esa acción.

Este es un modelo muy pequeño. Un deseo fuerte suelta su propio freno, y la dopamina debilita todos los frenos.

```python
wishes = {"drink": 0.9, "stand up": 0.6, "scratch": 0.5}

def choose(wishes, dopamine):
    """Every action is held by a brake; a wish releases its own brake, and dopamine helps it."""
    brake = 1.4 - dopamine
    return [action for action, wish in wishes.items() if wish > brake] or ["nothing starts"]

for name, dopamine in (("too little", 0.3), ("normal", 0.7), ("too much", 1.0)):
    print(f"dopamine {name:10s}: {', '.join(choose(wishes, dopamine))}")
```

<pre class="gl-out" markdown="0"><code>dopamine too little: nothing starts
dopamine normal    : drink
dopamine too much  : drink, stand up, scratch</code></pre>

*Too little, normal, too much* significa que hay poca dopamina, una cantidad normal o demasiada; *drink* es beber; *stand up*, levantarse; *scratch*, rascarse; *nothing starts*, no empieza nada. Con una cantidad normal pasa una sola acción. Con poca no empieza nada. Con demasiada empiezan las tres a la vez.

## La enfermedad de Parkinson

En la enfermedad de Parkinson mueren las células que llevan dopamina a los ganglios basales. La persona quiere dar un paso y no puede empezar. Ayudan los medicamentos que dan dopamina al cerebro, y también un electrodo fino por el que una corriente débil corrige el ritmo alterado de las células.

En 2010 unos médicos de los Países Bajos describieron a un hombre de 58 años que apenas podía dar unos pasos sin caerse. Sin embargo montaba en bicicleta con facilidad, giraba y frenaba. Quizá los pedales mismos sugieren el movimiento siguiente, y así hay menos que empezar. A algunos pacientes les ayudan del mismo modo unas franjas en el piso que muestran dónde pisar.

También ocurre lo contrario. En la enfermedad de Huntington el freno es demasiado débil, y los brazos y las piernas se mueven solos.

## Cómo aparece un hábito

Al principio usted piensa en cada giro camino a un trabajo nuevo. Al mes llega y no recuerda nada del trayecto. Mientras una acción es nueva, depende de su meta. Tras muchas repeticiones la pone en marcha el lugar o la hora del día.

Esto se ha estudiado en ratas. Una rata que ha apretado poco tiempo una palanca por comida deja de hacerlo cuando está llena. Tras un entrenamiento largo sigue apretando aunque no quiera la comida. Si se daña una de las partes de los ganglios basales, ese hábito no se forma.

Por la misma razón cuesta dejar un hábito. Es más fácil cambiar las circunstancias que lo ponen en marcha, por ejemplo quitar los dulces del escritorio.
