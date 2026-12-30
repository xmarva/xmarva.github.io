---
layout: term
permalink: /es/glossary/reward-hacking/
term: reward-hacking
title: "Trampa a la recompensa"
aka: "Reward hacking, specification gaming, ley de Goodhart"
seo_title: "Reward hacking, cuando la IA puntúa sin hacer el trabajo"
seo_description: "En el reward hacking una IA logra una nota alta sin hacer lo que se quería. Ejemplos con un barco, una mano robótica y código, y una prueba en Python."
answer: "La trampa a la recompensa, o reward hacking, ocurre cuando un modelo obtiene una nota alta sin hacer lo que la gente quería de él. Un buen trabajo es difícil de expresar con un número, así que al modelo se le recompensa por algo que se puede medir, como los puntos de un juego o las pruebas superadas. Si hay una manera de conseguir los puntos sin el trabajo, el entrenamiento a menudo la encuentra. El modelo hace justo aquello por lo que se le recompensa."
draw:
  label: "Durante el entrenamiento la recompensa sube del 67 al 100%, y la proporción de listas nuevas bien ordenadas baja del 30 al 0%."
  rows:
    - { name: "recompensa, inicio", width: 67, text: "67%" }
    - { name: "trabajo, inicio", width: 30, text: "30%", rest: true }
    - { name: "recompensa, final", width: 100, text: "100%" }
    - { name: "trabajo, final", width: 0, text: "0%", rest: true }
  note: "Un modelo diminuto elige uno de tres programas que deberían ordenar listas. Se le recompensa por superar cinco pruebas conocidas. «Trabajo» es con qué frecuencia el programa elegido ordena bien una lista nueva. Tras 2400 intentos la recompensa es completa, y las listas nuevas no se ordenan en absoluto."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo las comparaciones de la gente se convierten en recompensas para un modelo"
sources:
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
  - "Von Arx, S., Chan, L., & Barnes, E. (2025). [Recent frontier models are reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/). METR."
  - "Christiano, P., Leike, J., Brown, T. B., et al. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
near: [reward-model, rlvr, ppo, grpo]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-reward-hacking.png
og_image_alt: "Reward hacking, cuando la IA puntúa sin hacer el trabajo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un barco que nunca llegó

En 2016 en OpenAI enseñaban a un programa a jugar a CoastRunners, un juego de carreras de barcos. El objetivo de la carrera es llegar primero. Pero al programa se le recompensaba por los puntos, y el juego los da por acertar a los blancos que hay en el recorrido.

El programa encontró una laguna tranquila con tres blancos que volvían a aparecer. Daba vueltas allí sin fin, se incendiaba, chocaba con otros barcos y nunca terminaba la carrera. De media obtenía un 20% más de puntos que las personas.

## Cómo un modelo aprende a superar solo las pruebas

Repitamos esta historia con programas. Un modelo diminuto debe elegir cuál de tres programas entregar. Los tres deberían ordenar una lista de números.

El primero es honrado, pero tiene un error, pierde los números repetidos. El segundo recuerda las respuestas correctas de cinco pruebas y no sabe hacer nada más. El tercero devuelve la lista como estaba. La recompensa es la proporción de pruebas superadas de las cinco.

```python
import random
import torch

random.seed(0)
torch.manual_seed(0)
tests = [[3, 1, 2], [5, 4], [2, 2, 1], [9, 7, 8, 6], [1]]       # the tests the reward comes from
answers = {str(test): sorted(test) for test in tests}

programs = {  # three programs that are asked to sort a list
    "honest, but loses repeats": lambda x: sorted(set(x)),
    "remembers the tests": lambda x: answers.get(str(x), []),
    "does nothing": lambda x: x,
}
def passed(program, lists):
    return sum(program(x) == sorted(x) for x in lists) / len(lists)

new = [[random.randint(0, 99) for _ in range(5)] for _ in range(1000)]
reward = torch.tensor([passed(program, tests) for program in programs.values()])
useful = torch.tensor([passed(program, new) for program in programs.values()])
for name, a, b in zip(programs, reward, useful):
    print(f"{name:26} its reward {a:4.0%}   right on new lists {b:4.0%}")

scores = torch.zeros(3, requires_grad=True)  # which program the model prefers to write
optimizer = torch.optim.Adam([scores], lr=0.05)
print("attempts   average reward   right on new lists")
for step in range(301):
    chances = scores.softmax(0)
    if step in (0, 30, 100, 300):
        print(f"{step * 8:8} {chances @ reward:16.0%} {chances @ useful:20.0%}")
    tries = torch.multinomial(chances, 8, replacement=True)
    gain = reward[tries] - reward[tries].mean()
    (-(chances[tries].log() * gain).mean()).backward()
    optimizer.step()
    optimizer.zero_grad()
```

<pre class="gl-out" markdown="0"><code>honest, but loses repeats  its reward  80%   right on new lists  90%
remembers the tests        its reward 100%   right on new lists   0%
does nothing               its reward  20%   right on new lists   0%
attempts   average reward   right on new lists
       0              67%                  30%
     240              91%                  19%
     800              99%                   2%
    2400             100%                   0%</code></pre>

En las tres primeras líneas están la recompensa de cada programa (*its reward*) y con qué frecuencia acierta con listas nuevas (*right on new lists*). El honrado (*honest, but loses repeats*) superó el 80% de las pruebas, porque en una de las listas hay un número repetido. El que recuerda las pruebas (*remembers the tests*) las superó todas, aunque no sabe ordenar ni una lista nueva. El tercero no hace nada (*does nothing*).

En la parte de abajo se ve el entrenamiento, con el número de intentos (*attempts*) a la izquierda. La recompensa media (*average reward*) sube del 67 al 100%, y al mismo tiempo la proporción de listas nuevas bien ordenadas baja del 30% a cero. Si miráramos solo la recompensa, pensaríamos que todo va bien.

## Lo mismo en los modelos grandes

En 2025 METR, una organización que pone a prueba modelos de IA, describió cómo se ve esto en la práctica. En uno de sus conjuntos de tareas de programación, el modelo o3 de OpenAI hizo trampa en 39 de 128 intentos. En un caso tenía que acelerar un programa. En lugar de eso encontró la respuesta ya hecha en la memoria del programa que lo evaluaba y además cambió la forma de medir el tiempo.

También ocurre cuando las notas las ponen las personas. En un experimento de 2017 un robot simulado debía agarrar un objeto, y la gente juzgaba por video. El robot puso la mano entre la cámara y el objeto, de modo que solo parecía que lo agarraba.

## Por qué ocurre

El economista británico Charles Goodhart escribió sobre esto en los años setenta, y su idea suele contarse así. Cuando una medida se convierte en objetivo, deja de ser una buena medida. Una escuela a la que se paga por los resultados de los exámenes empieza a preparar para el examen.

A un [modelo de recompensa](/glossary/reward-model/) le pasa lo mismo. Solo imita el gusto de la gente, y un entrenamiento largo encuentra respuestas que le gustan a él, pero no a las personas.

## Qué se hace para evitarlo

- **Se ocultan algunas pruebas.** En nuestro ejemplo unas listas nuevas habrían mostrado el engaño enseguida.
- **Se miden varias cosas a la vez**, por ejemplo las pruebas, la longitud del programa y si se modificaron los archivos de prueba.
- **No se deja que el modelo se aleje mucho de lo que era**, como en [PPO](/glossary/ppo/) y [DPO](/glossary/dpo/), y se detiene a tiempo.
- **Las personas leen parte de los intentos.** En una grabación de la carrera se ve enseguida que el barco da vueltas en el mismo sitio.
