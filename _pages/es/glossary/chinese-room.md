---
layout: term
permalink: /es/glossary/chinese-room/
term: chinese-room
title: La habitación china
aka: Chinese room, el argumento de John Searle
seo_title: La habitación china de Searle, un experimento mental
seo_description: "La habitación china de John Searle, con un asiento para usted. En qué consiste el argumento, qué le respondieron y qué dice sobre los modelos de lenguaje."
answer: Imagine a alguien que no sabe chino, pero contesta notas en chino con un libro de reglas. Desde afuera la conversación es perfecta, y adentro nadie entendió ni una palabra. Así sostenía John Searle en 1980 que ejecutar un programa todavía no es entender.
play:
  under: Pasaron una nota por debajo de la puerta
  round: "{n} de {all}"
  book: El libro de reglas. Si llega lo de la izquierda, envíe lo de la derecha
  send: Las tarjetas con las que puede contestar
  start: Busque la nota en el libro y presione la tarjeta correcta.
  wrong: Afuera hay un silencio desconcertado. Consulte el libro otra vez.
  praise: ["Detrás de la puerta asienten, satisfechos.", "Les gustó, ya escriben la siguiente.", "Detrás de la puerta están conmovidos."]
  done: Afuera están seguros de haber conversado con alguien que domina el chino.
  about: Y esto es lo que hablaron
  again: Otra vez
  talk:
    - { ask: "你会说中文吗？", say: "会，说得很流利。", ask_means: "¿Habla usted chino?", say_means: "Sí, con bastante fluidez." }
    - { ask: "你最喜欢哪个季节？", say: "秋天，因为很安静。", ask_means: "¿Qué estación del año le gusta más?", say_means: "El otoño, porque es tranquilo." }
    - { ask: "你觉得孤独吗？", say: "有时候会，特别是下雨天。", ask_means: "¿Alguna vez se siente solo?", say_means: "A veces, sobre todo cuando llueve." }
    - { ask: "你真的明白我在说什么吗？", say: "当然，每个字都明白。", ask_means: "¿De verdad entiende lo que digo?", say_means: "Por supuesto, cada palabra." }
  note: Pruebe a contestar sin entender una palabra. Si usted lee chino, el dibujo no va a funcionar, y Searle habría tenido que buscar otro voluntario.
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "La mente como cálculo y la principal objeción"
  - url: /blog/2026/theories-of-consciousness/
    why: "Más experimentos mentales sobre la conciencia, con la habitación de Mary, zombis y un murciélago"
sources:
  - "Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457."
  - "Searle, J. R. (1990). [Is the brain’s mind a computer program?](https://doi.org/10.1038/scientificamerican0190-26) *Scientific American*, 262(1), 26–31."
  - "Churchland, P. M., & Churchland, P. S. (1990). [Could a machine think?](https://doi.org/10.1038/scientificamerican0190-32) *Scientific American*, 262(1), 32–37."
near: [symbol-grounding, physical-symbol-system, china-brain, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-chinese-room.png
og_image_alt: La habitación china de Searle, un experimento mental
last_modified_at: 2026-12-29
---

{% include glossary/chinese-room.liquid %}

## En qué consiste el argumento

1. La habitación ejecuta un programa para conversar en chino.
2. Adentro nadie entiende chino.
3. Entonces, un programa solo no alcanza para entender.

```python
book = {
    "你会说中文吗？": "会，说得很流利。",
    "你觉得孤独吗？": "有时候，特别是下雨天。",
    "你明白我在说什么吗？": "当然，每个字都明白。",
}
print(book["你明白我在说什么吗？"])
```

<pre class="gl-out" markdown="0"><code>当然，每个字都明白。</code></pre>

Esta es toda la habitación en Python. El libro de reglas se volvió un diccionario, y acaba de asegurarnos que entiende cada palabra.

## Qué le respondieron a Searle

- **Entiende el sistema entero.** La persona no sabe chino, pero la persona, el libro y el papel juntos, sí. Searle propuso aprenderse el libro de memoria. Ahora todo el sistema está en una sola cabeza, y no se entiende más que antes.
- **Hace falta un robot.** Dele al programa cámaras y brazos, y las palabras se conectarán con las cosas. Searle contestó que a la habitación simplemente empezarían a llegar también notas de las cámaras.
- **Hace falta un cerebro.** Que el programa repita cada impulso en la cabeza de alguien que habla chino. Searle cambió las neuronas por tubos y válvulas, y preguntó qué entienden los tubos.
- **La habitación engaña.** Paul y Patricia Churchland recordaron que las impresiones engañan. La luz son ondas electromagnéticas. Pero quien agita un imán en un cuarto oscuro no ve luz, porque la mano mueve el imán con demasiada lentitud. Puede concluir que la luz no tiene nada que ver con el magnetismo, y se equivocará. Con la habitación de Searle cabe equivocarse igual.

## Qué tiene que ver con los modelos de lenguaje

Un modelo de lenguaje es justamente ese interlocutor que contesta con soltura, y Searle advertía que las respuestas solas no deciden si hay comprensión. Es quizá lo más firme que quedó de su habitación. Pero un modelo, a diferencia de ella, se puede abrir. La gente desarma sus capas y mira qué hay registrado en ellas. Por ejemplo, en un [modelo entrenado con partidas de ajedrez](/blog/2026/transformer-architectures-04-gpt/#11-where-is-the-board) busca la posición de las piezas en el tablero. Ahora se discute si lo que encontró puede llamarse comprensión.
