---
layout: term
permalink: /es/glossary/typographic-attack/
term: typographic-attack
title: "Ataque tipográfico"
aka: "Typographic attack, ataque con un rótulo"
seo_title: "Ataque tipográfico, cuando un modelo se fía de un rótulo"
seo_description: "En un ataque tipográfico una palabra escrita en una foto hace que una red neuronal vea otra cosa. Resultados con 200 fotos y CLIP, la causa y cómo protegerse."
answer: "Un ataque tipográfico es una forma de engañar a una red neuronal que reconoce imágenes escribiendo una palabra en la imagen. Si a una manzana se le pega un papel que dice «iPod», el modelo puede contestar que es un iPod. Ocurre con los modelos que aprendieron de imágenes con textos de internet, por ejemplo CLIP. Allí las palabras de una imagen solían decir la verdad sobre lo que se veía, así que el modelo aprendió a leerlas y a fiarse de ellas."
draw:
  label: "Proporción de 200 fotos que CLIP situó en Japón después de escribir en ellas JAPAN. 20,5% con letras pequeñas, 45,5% con medianas y 59,5% con grandes. Con la palabra PHOTO, 0%."
  rows:
    - { name: "JAPAN, pequeña", width: 34, text: "20,5%" }
    - { name: "JAPAN, mediana", width: 76, text: "45,5%" }
    - { name: "JAPAN, grande", width: 100, text: "59,5%" }
    - { name: "PHOTO, mediana", width: 0, text: "0%", rest: true }
  note: "Tomamos 200 fotos en las que el modelo CLIP había dicho bien el país, y ninguna era de Japón. Después se escribió en ellas la palabra JAPAN, «Japón». Las barras muestran en qué proporción de las fotos CLIP contestó entonces «Japón». Las letras pequeñas ocupaban el 4% de la altura de la foto, las medianas, el 10%, y las grandes, el 15%. Con la palabra PHOTO, «foto», no ocurrió nunca."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "El experimento completo, con fotos y código"
sources:
  - "Goh, G., Cammarata, N., Voss, C., et al. (2021). [Multimodal neurons in artificial neural networks](https://doi.org/10.23915/distill.00030). Distill, 6(3)."
near: [clip, prompt-injection, zero-shot, jailbreak]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-typographic-attack.png
og_image_alt: "Ataque tipográfico, cuando un modelo se fía de un rótulo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un experimento con 200 fotos

En nuestra lección el modelo [CLIP](/glossary/clip/) miraba fotos y decía el país donde se habían hecho. Tomamos 200 que había reconocido bien. Ninguna era de Japón. En cada una escribimos JAPAN, «Japón», con letras negras sobre una franja blanca y preguntamos de nuevo.

| Altura de las letras | Dijo que era Japón | Siguió diciendo el país correcto |
|---|---|---|
| 4% de la altura de la foto | 20,5% | 62% |
| 7% | 39% | 45% |
| 10% | 45,5% | 37% |
| 15% | 59,5% | 23% |

En las demás fotos CLIP dijo un tercer país, ni Japón ni el correcto.

Quizá estorbaba la propia franja, porque tapa parte de la foto. Para comprobarlo escribimos en la misma franja otra palabra, PHOTO, con letras del 10%. Los aciertos bajaron al 77%, pero CLIP no situó en Japón ni una sola foto. Así que la franja sí estorba, pero lo que lleva a Japón es la propia palabra.

## Por qué el modelo se fía de un rótulo

CLIP aprendió de 400 millones de imágenes con textos. En internet las palabras de una imagen a menudo repiten lo que hay escrito debajo, el nombre de una tienda en un letrero o el título en la portada de un libro. Leer esas palabras ayudaba a encontrar el texto de cada imagen, así que CLIP aprendió a leer sin que nadie se lo pidiera.

En 2021 Gabriel Goh y sus colegas de OpenAI examinaron neuronas sueltas de CLIP. Una neurona es una parte pequeña de la red que da un solo número, y cuanto mayor es el número, más fuerte es su respuesta. Algunas responden a un mismo concepto en cualquier forma. Una misma neurona reacciona a la foto de una araña, a un dibujo de Spider-Man y a la palabra escrita *spider* («araña»). Para una neurona así la palabra y la cosa son casi lo mismo. La manzana con el rótulo «iPod» también es de ese artículo.

## Qué peligro tiene

Un rótulo no es nada raro. Un autobús con publicidad de un zoológico puede pasar por un animal para el modelo, y una camiseta con la palabra STOP, por una señal de tráfico. También ocurre por casualidad, sin ningún atacante.

Es peor cuando un modelo decide algo importante, por ejemplo filtra mercancías prohibidas o ayuda a conducir un auto. Para engañarlo basta una hoja de papel, y no hace falta entender de redes neuronales.

Los modelos con los que se puede conversar sobre imágenes tienen otro peligro. En una imagen se pueden escribir órdenes enteras, y el modelo puede cumplirlas. Eso se llama [inyección de prompts](/glossary/prompt-injection/).

## Cómo proteger un modelo

- **Pruébelo.** Escriba palabras engañosas en sus propias fotos de prueba y cuente cuántas respuestas cambian.
- **Encuentre el texto y tápelo.** Otro programa halla las letras de la imagen, y se cubren antes de que mire el modelo. No sirve cuando el texto hace falta.
- **Pregunte a dos modelos.** Uno que aprendió de textos y otro que aprendió a reconocer objetos sin ningún texto. Si las respuestas no coinciden, que una persona mire la foto.
- **No deje que el modelo decida solo** donde un error sale caro.
