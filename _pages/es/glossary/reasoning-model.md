---
layout: term
permalink: /es/glossary/reasoning-model/
term: reasoning-model
title: "Modelo de razonamiento"
aka: "Reasoning model, reasoning LLM, modelo que piensa"
seo_title: "Modelo de razonamiento, una IA que piensa y contesta"
seo_description: "Qué es un modelo de razonamiento, cómo se entrena con recompensas por respuestas correctas, cuánto mejor resuelve problemas y cuándo no hace falta."
answer: "Un modelo de razonamiento es un modelo de lenguaje al que se le ha enseñado a escribir un borrador largo antes de contestar. En él prueba distintos caminos, nota sus propios errores y vuelve atrás, y después da un resultado breve. Estos modelos resuelven los problemas difíciles de matemáticas y programación mucho mejor que los normales. El precio es tiempo y dinero, porque el borrador puede ser muchas veces más largo que la respuesta."
draw:
  label: "Proporción de respuestas correctas en un concurso de matemáticas para estudiantes, AIME 2024. GPT-4o 12%, o1 con un intento 74%, o1 con una votación de 64 intentos 83%."
  rows:
    - { name: "GPT-4o", width: 12, text: "12%", rest: true }
    - { name: "o1, un intento", width: 74, text: "74%" }
    - { name: "o1, 64 intentos", width: 83, text: "83%" }
  note: "Cuántos problemas de AIME 2024, un difícil concurso de matemáticas para estudiantes de secundaria, resolvieron dos modelos de OpenAI. GPT-4o contesta casi de inmediato, y o1 escribe antes un borrador. En la última fila se tomó la más frecuente de 64 respuestas."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "El pensamiento lento en los modelos unos meses antes del primer modelo de razonamiento"
sources:
  - "OpenAI. (2024). [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/)."
  - "DeepSeek-AI. (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [chain-of-thought, test-time-compute, rlvr, grpo]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-reasoning-model.png
og_image_alt: "Modelo de razonamiento, una IA que piensa y contesta"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo es un borrador

Tomemos un acertijo conocido. Un bate y una pelota cuestan juntos 1 dólar y 10 centavos. El bate cuesta un dólar más que la pelota. ¿Cuánto cuesta la pelota?

Mucha gente dice enseguida que 10 centavos. Así podría ser el borrador de un modelo de razonamiento.

«Si la pelota cuesta 10 centavos, el bate cuesta 1 dólar y 10 centavos. Juntos son 1 dólar y 20 centavos, demasiado. Probemos de otra manera. Un dólar son 100 centavos. Si la pelota cuesta x centavos, el bate cuesta x + 100, y juntos 2x + 100 = 110. Entonces x = 5. Compruebo: 5 + 105 = 110. La pelota cuesta 5 centavos».

Aquí está todo lo que distingue a un modelo así. Hizo una suposición, la comprobó, encontró un error, eligió otro camino y volvió a comprobar el resultado. En un problema difícil el borrador puede ocupar miles de palabras.

## Cómo se entrena

Un modelo normal también puede razonar paso a paso si se le pide, y eso se llama [cadena de pensamiento](/glossary/chain-of-thought/). Al modelo de razonamiento se le ha enseñado aparte, con recompensas.

Se le dan problemas cuya respuesta puede comprobar un programa, por ejemplo de matemáticas o de programación. Resuelve cada uno muchas veces. Los intentos que llevaron a una respuesta correcta reciben una recompensa, y después el modelo escribe borradores así más a menudo. Es [aprendizaje por refuerzo](/glossary/grpo/), y con una comprobación automática se llama [RLVR](/glossary/rlvr/).

DeepSeek lo describió en detalle en 2025. A su modelo R1-Zero no se le mostró ningún ejemplo de razonamiento. Solo recibía recompensas por las respuestas correctas y por separar el borrador de la respuesta como se le pedía. Al principio del entrenamiento resolvía el 15,6% de los problemas de AIME, un concurso de matemáticas para estudiantes, y al final, el 77,9%. Sus borradores se alargaron por sí solos, y en uno de ellos los autores encontraron las palabras *Wait, wait*, «espera, espera», tras las cuales el modelo volvió atrás y comprobó su solución.

## Cuánto mejor es

OpenAI publicó el primer modelo de razonamiento ampliamente conocido, o1, en septiembre de 2024. De los 15 problemas de AIME 2024, el modelo normal GPT-4o resolvía 1,8 de media, y o1, 11,1.

La ganancia es mayor donde hay muchos pasos y el resultado se puede comprobar. En las preguntas sobre hechos un borrador ayuda poco. Si el modelo no encontró un hecho durante el entrenamiento, no lo hallará razonando.

## Cuánto cuesta

Por lo general se paga tanto el borrador como la respuesta, y hay que esperar a que termine. Por eso en muchos servicios se puede elegir cuánto debe pensar el modelo.

| Tarea | Qué usar |
|---|---|
| Traducir una carta, encontrar una fecha en un texto | un modelo normal |
| Encontrar un error en un programa | uno de razonamiento |
| Planear un viaje con muchas condiciones | uno de razonamiento |
| Decir la capital de un país | un modelo normal |

El borrador no siempre se muestra al usuario, y lo que se muestra puede ser un resumen breve. Además, no siempre dice con honestidad cómo llegó el modelo a su respuesta. En la página sobre la [cadena de pensamiento](/glossary/chain-of-thought/) se describe un experimento sobre esto.
