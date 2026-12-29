---
layout: term
permalink: /es/glossary/visual-search/
term: visual-search
title: Búsqueda visual
aka: Visual search, efecto pop-out
seo_title: Búsqueda visual, por qué unas cosas saltan a la vista
seo_description: "El experimento de búsqueda visual de Anne Treisman, para hacerlo usted mismo. Por qué una diferencia salta a la vista, dos hay que buscarlas y qué ve la IA."
answer: El ojo encuentra enseguida una barra roja entre grises, por muchas que haya. Pero si tiene que ser roja y vertical, entre rojas horizontales y grises verticales, hay que buscarla, y cada barra de más lleva tiempo.
play:
  task: Encuentre la barra roja vertical
  start: Siempre está. Presiónela lo más rápido que pueda, doce veces.
  go: Empezar
  again: Otra vez
  ready: Mire al centro.
  round: "{n} de {all}"
  miss: Ahí no, siga buscando.
  one: Una diferencia
  both: Dos a la vez
  cost: "{n} ms por barra"
  done: Dos a la vez llevan más tiempo, y se nota más cuantas más barras hay. El gráfico muestra cuánto tardó entre 4 y entre 24.
  odd: Esta vez no hubo diferencia. Doce búsquedas son pocas, inténtelo de nuevo.
  note: El tiempo se mide en su navegador y no se envía a ninguna parte. A las personas del laboratorio de Jeremy Wolfe una barra de más les costaba 1 ms con una sola diferencia y 9 ms cuando hacían falta dos.
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "El experimento completo con datos de 29 personas y la misma tarea para una red neuronal"
sources:
  - "Treisman, A. M., & Gelade, G. (1980). [A feature-integration theory of attention](https://doi.org/10.1016/0010-0285%2880%2990005-5). *Cognitive Psychology*, 12(1), 97–136."
  - "Wolfe, J. M., Palmer, E. M., & Horowitz, T. S. (2010). [Reaction time distributions constrain models of visual search](https://doi.org/10.1016/j.visres.2009.11.002). *Vision Research*, 50(14), 1304–1311."
  - "Wolfe, J. M. (2021). [Guided Search 6.0: an updated model of visual search](https://doi.org/10.3758/s13423-020-01859-9). *Psychonomic Bulletin & Review*, 28(4), 1060–1092."
near: [binding-problem, working-memory, ventral-stream, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-visual-search.png
og_image_alt: Búsqueda visual, por qué unas cosas saltan a la vista
last_modified_at: 2026-12-29
---

{% include glossary/visual-search.liquid %}

## Qué mostraron los experimentos

Anne Treisman y Garry Gelade describieron esta diferencia en 1980. Más tarde, Jeremy Wolfe y sus colegas reunieron unas cuatro mil pruebas por participante. Estos son los milisegundos que agrega cada objeto de más.

| Qué se busca | Está | No está |
|---|---|---|
| Una barra roja entre verdes | 1,1 | −0,6 |
| Una roja vertical entre rojas horizontales y verdes verticales | 9,2 | 26,1 |
| Un 2 entre varios 5 | 43,1 | 95,3 |

El menos 0,6 significa que los objetos de más no hicieron más lenta la búsqueda.

Cuando el objetivo no está, hay que revisarlo todo. Cuando está, se llega a él, en promedio, a mitad de camino. Por eso, en las dos filas de abajo el número de la derecha debería ser más o menos el doble que el de la izquierda, y es todavía mayor.

## Cómo lo explicó Treisman

El ojo separa el color, la inclinación y el movimiento, y lo hace en todo el campo visual a la vez. Por eso una sola diferencia salta a la vista. Para saber que lo rojo y lo vertical pertenecen a la misma barra hace falta atención, y ella recorre los lugares uno por uno. Treisman lo llamó teoría de la integración de características.

Después se vio que no hay una frontera nítida entre los dos tipos de búsqueda. La atención no tiene que recorrer los lugares a ciegas, porque el color le indica dónde mirar primero.

## ¿Y una red neuronal?

A Qwen3-VL, una red neuronal que responde preguntas sobre imágenes, le mostraron las mismas imágenes y le preguntaron si había en ellas una barra roja vertical. Una sola diferencia la encuentra sin errores, incluso entre 48 barras. Con dos a la vez se las arregla mientras hay tres objetos, y desde doce responde apenas mejor que una moneda. Se comporta como alguien a quien le mostraron la imagen y se la quitaron enseguida, sin tiempo de revisar todos los lugares uno por uno.
