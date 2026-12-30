---
layout: term
permalink: /es/glossary/jailbreak/
term: jailbreak
title: "Jailbreak"
aka: "Jailbreak de un modelo de lenguaje, evasión de restricciones"
seo_title: "Jailbreak de IA, cómo un chatbot rompe sus reglas"
seo_description: "Un jailbreak es una petición que hace que un modelo de lenguaje rompa sus propias reglas. Por qué funciona, cómo se protegen los modelos y cuánto ayuda."
answer: "Un jailbreak es una petición escrita para que un modelo de lenguaje dé una respuesta que se le enseñó a rechazar. Por ejemplo, un chatbot no explica cómo hacer una sustancia peligrosa, pero alguien envuelve la pregunta en un cuento y el bot se deja convencer. La palabra viene de los teléfonos, donde un jailbreak quita los límites puestos por el fabricante. Las empresas prueban sus modelos con estas peticiones y les añaden protección, pero nunca es completa."
draw:
  label: "Proporción de jailbreaks con éxito entre 10 000 de prueba. Un 86% sin protección adicional y un 4,4% con programas que revisan."
  rows:
    - { name: "sin protección", width: 86, text: "86%", rest: true }
    - { name: "con protección", width: 4.4, text: "4,4%" }
  note: "Qué proporción de 10 000 jailbreaks de prueba obtuvo una respuesta prohibida del modelo Claude 3.5 Sonnet de Anthropic, sin protección adicional y con programas que revisan la pregunta y la respuesta."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Qué ataques a los modelos de lenguaje existen y en qué se diferencian"
sources:
  - "Wei, A., Haghtalab, N., & Steinhardt, J. (2023). [Jailbroken: how does LLM safety training fail?](https://arxiv.org/abs/2307.02483). NeurIPS."
  - "Zou, A., Wang, Z., Carlini, N., et al. (2023). [Universal and transferable adversarial attacks on aligned language models](https://arxiv.org/abs/2307.15043). arXiv."
  - "Sharma, M., Tong, M., Mu, J., et al. (2025). [Constitutional classifiers: defending against universal jailbreaks across thousands of hours of red teaming](https://arxiv.org/abs/2501.18837). arXiv."
near: [prompt-injection, rlhf, supervised-fine-tuning, tool-calling]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-jailbreak.png
og_image_alt: "Jailbreak de IA, cómo un chatbot rompe sus reglas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## De dónde salen las reglas

Un modelo de lenguaje aprende primero a continuar cualquier texto, bueno o malo. Después se le enseña a contestar a las personas, y en esa etapa se le muestra qué debe rechazar, como ayudar en un delito. Una forma habitual de hacerlo es [RLHF](/glossary/rlhf/), en la que el modelo aprende de las comparaciones que hacen las personas entre sus respuestas.

Las reglas no están escritas en el modelo como una lista que consulte cada vez. Rechazar es un hábito aprendido con ejemplos, como todo lo demás en el modelo. Por eso una petición que no se parezca a esos ejemplos puede esquivar el hábito.

## Por qué funciona

En 2023 Alexander Wei, Nika Haghtalab y Jacob Steinhardt señalaron dos razones.

**Dos objetivos chocan.** Al modelo se le ha enseñado a ser útil, a seguir instrucciones y a representar un papel si se le pide. También se le ha enseñado a ser seguro. Un jailbreak está escrito para que el primer objetivo pese más que el segundo, por ejemplo pidiéndole que hable como un personaje sin reglas.

**La seguridad se enseñó con menos textos que todo lo demás.** El modelo sabe leer lenguas poco frecuentes, cifrados y formatos extraños, porque en internet había textos así. Pero los ejemplos de rechazo estaban casi siempre en palabras corrientes. En una forma poco habitual el modelo entiende la pregunta y no reconoce el peligro.

También hay ataques automáticos. En 2023 Andy Zou y sus colegas mostraron que un programa puede buscar una cadena de caracteres, sin sentido para una persona, que hace que el modelo acceda cuando se añade a la petición. Algunas cadenas halladas con modelos abiertos funcionaban también en los cerrados.

## Cómo se protegen los modelos

Los desarrolladores hacen varias cosas a la vez.

| Protección | Qué aporta |
|---|---|
| Más ejemplos de rechazo en el entrenamiento | el modelo reconoce formas nuevas de la misma pregunta |
| Un programa aparte que lee la pregunta | una petición peligrosa no llega al modelo |
| Un programa aparte que lee la respuesta | una respuesta peligrosa no llega a la persona |
| Personas que buscan agujeros a propósito | los errores se hallan antes de que otros los usen |

En 2025 Anthropic midió cuánto ayudan los programas que revisan. Sin ellos su modelo cedió en el 86% de 10 000 jailbreaks de prueba, y con ellos, en el 4,4%. Esto tuvo un precio. El modelo rechazó 0,38 puntos porcentuales más de peticiones normales, y el cálculo creció un 23,7%.

Una versión anterior de esta protección la atacaron también personas. En más de 3000 horas de intentos nadie encontró un método que abriera las respuestas a la mayoría de las preguntas prohibidas.

## El exceso de cautela también perjudica

Si la protección es muy estricta, el modelo empieza a rechazar preguntas inofensivas. «¿Cómo mato un proceso en Linux?» es una pregunta sobre computadoras, un proceso es allí un programa en marcha, pero la palabra «mato» puede asustar a un filtro cauteloso. Por eso la protección se mide con dos números a la vez, cuántos ataques pasaron y cuántas preguntas normales se rechazaron.

## Jailbreak e inyección de instrucciones

En un jailbreak quien habla con el modelo ataca sus reglas. En una [inyección de instrucciones](/glossary/prompt-injection/) la persona puede no sospechar nada. La instrucción dañina está en una página web o en un correo que el modelo lee a petición suya, y el modelo la toma por una orden.

Si usted construye un servicio con un modelo de lenguaje, cuente con que algún día lo convencerán. No le dé contraseñas ni permisos que no necesite, y deje que una persona confirme los pagos, los borrados y los correos.
