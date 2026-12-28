---
layout: post
lang: es
permalink: /es/blog/2025/minds-as-computers/
title: "¿Es la mente una computadora?"
date: 2025-04-01 15:00:00
last_updated: 2026-11-02
description: "La teoría computacional de la mente, de McCulloch y Pitts a la habitación china, y lo que los modelos de lenguaje añaden a una vieja discusión"
seo_title: "¿Es la mente una computadora? La teoría computacional"
tags: [cognitive-science, philosophy-of-mind, symbolic-systems, language-of-thought]
categories: [cognitive-science, philosophy]
featured: false
thumbnail: /assets/posts/minds-as-computers/es/cover.png
og_image: https://modelsofmind.com/assets/posts/minds-as-computers/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

La teoría computacional de la mente dice que pensar es computar, y que la mente es al cerebro lo que un programa a la máquina que lo ejecuta.

La objeción más conocida, la habitación china de John Searle, demuestra menos de lo que él creía. Lo que sí demuestra importa mucho ahora que una máquina pasa la prueba de Turing: la conducta sola no basta para saber si un sistema entiende.

Los modelos de lenguaje solo aprenden de textos, y aun así uno de ellos guarda en sus estados internos una parte de la geometría del color. Un Transformer puede aprender también a recombinar lo que sabe de manera sistemática, algo que Fodor y Pylyshyn dudaban que una red llegara a hacer.

Queda por ver cuánto significado puede salir solo de los símbolos. Un modelo, a diferencia de la habitación de Searle, se puede abrir para averiguarlo.

</aside>

En 1950 Alan Turing hizo un pronóstico con cifras. Dentro de unos cincuenta años, escribió, las computadoras «jugarán al juego de la imitación tan bien que un interrogador medio no tendrá más de un 70% de probabilidades de acertar en la identificación tras cinco minutos de preguntas»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Turing, A. M. (1950). Computing machinery and intelligence. Mind, 59(236), 433–460.">1</a>]</sup>.

El pronóstico se cumplió con un cuarto de siglo de retraso, pero con creces. En 2025 Cameron Jones y Benjamin Bergen organizaron el juego tal como lo describió Turing: un interrogador chatea cinco minutos con dos testigos a la vez, una persona y una máquina, y tiene que decir cuál es cuál.

A GPT-4.5 le pidieron que hiciera de «una persona joven, introvertida, que conoce bien la cultura de internet y usa jerga», y en el 73% de las partidas lo tomaron por el humano. Al humano de verdad que competía con él solo lo reconocieron en el 27%<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Jones, C. R., &amp; Bergen, B. K. (2025). Large language models pass the Turing test. arXiv:2503.23674.">2</a>]</sup>.

Como control participó también ELIZA, el programa de Joseph Weizenbaum que desde 1966 convierte en preguntas las frases que uno le escribe. La eligieron el 23% de las veces. Su autor ya había notado entonces que «ha costado mucho convencer a algunos sujetos de que ELIZA (con su guion actual) no es humana»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Weizenbaum, J. (1966). ELIZA: a computer program for the study of natural language communication between man and machine. Communications of the ACM, 9(1), 36–45.">3</a>]</sup>.

Así que una máquina pasa la prueba. ¿Piensa? Depende de qué se entienda por pensar, y la respuesta más influyente de los últimos ochenta años es que pensar es computar: la mente funciona sobre el cerebro como un programa sobre la máquina que lo ejecuta.

Es la *teoría computacional de la mente*. A la ciencia cognitiva le dio su primer programa de investigación y a la inteligencia artificial, el nombre. La atacan desde el principio, siempre por el mismo flanco, con una pregunta que los modelos de lenguaje han vuelto práctica: si un sistema maneja los símbolos guiándose solo por su forma, ¿puede llegar a querer decir algo con ellos?

## Lógica en el sistema nervioso
{: id="logic-in-the-nervous-system"}

La idea es más vieja que las computadoras. En 1943 el neurofisiólogo Warren McCulloch y el lógico Walter Pitts publicaron «A logical calculus of the ideas immanent in nervous activity»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: McCulloch, W. S., &amp; Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. Bulletin of Mathematical Biophysics, 5, 115–133.">4</a>]</sup>.

Redujeron la neurona a una unidad que suma sus entradas, cada una con su peso, y se dispara si el total alcanza un umbral. Y demostraron que con redes de unidades así se puede calcular cualquier proposición de la lógica.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/mcculloch-pitts-light.png" width="760" alt="Tres unidades de McCulloch y Pitts que calculan AND, OR y NOT. Cada una suma sus entradas ponderadas y se dispara si la suma alcanza el umbral. Con pesos 1 y 1 y umbral 2 sale AND; con umbral 1, OR; con peso −1 y umbral 0, NOT. Las tablas de verdad se han obtenido ejecutando las unidades" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/mcculloch-pitts-dark.png" width="760" alt="Tres unidades de McCulloch y Pitts que calculan AND, OR y NOT. Cada una suma sus entradas ponderadas y se dispara si la suma alcanza el umbral. Con pesos 1 y 1 y umbral 2 sale AND; con umbral 1, OR; con peso −1 y umbral 0, NOT. Las tablas de verdad se han obtenido ejecutando las unidades" loading="lazy">

Tres unidades bastan para AND, OR y NOT, es decir, para «y», «o» y «no», y con esas tres piezas se construye cualquier función booleana. Como retrato de una neurona, el modelo falla en casi todos los detalles biológicos, y los autores lo sabían.

Lo que les interesaba era otra cosa. Si las neuronas calculan funciones lógicas, el cerebro es una especie de máquina lógica, y un pensamiento podría ser un cómputo que se ejecuta en ella.

Siete años antes Turing había descrito una máquina universal, capaz de hacer cualquier cálculo que se pueda poner por escrito en forma de reglas<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Turing, A. M. (1936). On computable numbers, with an application to the Entscheidungsproblem. Proceedings of the London Mathematical Society, s2-42(1), 230–265.">5</a>]</sup>. Junte los dos artículos y tendrá la apuesta fundacional de la ciencia cognitiva: el cerebro hace de computadora, y la mente es lo que esa computadora calcula.

## Símbolos y búsqueda
{: id="symbols-and-search"}

Quienes formularon la apuesta con más nitidez fueron Allen Newell y Herbert Simon, cuyo programa Logic Theorist demostró en 1956 teoremas de los *Principia Mathematica*. Veinte años después, en la conferencia que dieron al recibir el premio Turing, la presentaron como una hipótesis empírica<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Newell, A., &amp; Simon, H. A. (1976). Computer science as empirical inquiry: symbols and search. Communications of the ACM, 19(3), 113–126.">6</a>]</sup>:

<blockquote class="pull" markdown="1">
Un sistema físico de símbolos tiene los medios necesarios y suficientes para la acción inteligente general.

<cite>Allen Newell y Herbert Simon, 1976</cite>
</blockquote>

Un *sistema físico de símbolos* es una máquina que guarda patrones físicos (los símbolos), los combina en expresiones y pone en marcha procesos que crean, copian, modifican y destruyen esas expresiones. «Necesarios» quiere decir que todo lo inteligente es un sistema así, personas incluidas.

«Suficientes» quiere decir que un sistema de este tipo, si es bastante grande y está bien organizado, será inteligente. Las dos mitades son afirmaciones fuertes, y Newell y Simon las propusieron como un físico propone una ley, para contrastarlas con lo que hacen de verdad los sistemas inteligentes.

¿Y cómo es eso de procesar símbolos? Tomemos un acertijo de las *Propositiones ad acuendos juvenes*, «problemas para aguzar a los jóvenes», una colección de hacia el año 800 que casi con seguridad reunió Alcuino de York ([MacTutor](https://mathshistory.st-andrews.ac.uk/HistTopics/Alcuin_book/)).

Un hombre tiene que cruzar un río con un lobo, una cabra y unos repollos, y en la barca solo caben dos: él y un pasajero. En cuanto se quedan solos, el lobo se come a la cabra y la cabra se come los repollos.

Para un sistema de símbolos el acertijo es un conjunto de expresiones, una por cada manera de repartir a los cuatro entre las orillas, y una regla que convierte un reparto en otro. Resolverlo es buscar:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/river-light.png" width="760" alt="El acertijo de Alcuino como búsqueda entre símbolos. Los 10 repartos seguros del hombre, el lobo, la cabra y el repollo, de 16 posibles, unidos por los cruces que llevan de uno a otro. La búsqueda en anchura alcanza la otra orilla en 7 cruces por dos caminos, que solo se distinguen en si pasa antes el lobo o el repollo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/river-dark.png" width="760" alt="El acertijo de Alcuino como búsqueda entre símbolos. Los 10 repartos seguros del hombre, el lobo, la cabra y el repollo, de 16 posibles, unidos por los cruces que llevan de uno a otro. La búsqueda en anchura alcanza la otra orilla en 7 cruces por dos caminos, que solo se distinguen en si pasa antes el lobo o el repollo" loading="lazy">

La búsqueda encuentra lo mismo que la gente a fuerza de probar. Repartos seguros hay solo diez, y soluciones de longitud mínima, dos, según pase antes el lobo o el repollo.

Para Newell y Simon esto no tiene nada de analogía. Si usted resolvió el acertijo de pequeño, el dibujo describe lo que hizo entonces, aunque con otro nivel de detalle.

## Un lenguaje del pensamiento
{: id="a-language-of-thought"}

El filósofo Jerry Fodor convirtió la hipótesis en una teoría de la mente tal como la conoce la psicología<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Fodor, J. A. (1975). The Language of Thought. Crowell; Harvard University Press.">7</a>]</sup>. Explicamos la conducta con creencias y deseos: alguien toma el paraguas porque cree que va a llover y no quiere mojarse.

Fodor sostenía que estas explicaciones funcionan porque son ciertas al pie de la letra. Las creencias y los deseos son estados reales del cerebro y tienen la estructura de las oraciones de un idioma interior, un *lenguaje del pensamiento* al que a veces se llama mentalés.

Lo difícil es entender cómo el contenido de una creencia, aquello de lo que trata, puede causar algo. Fodor encontró la respuesta en la lógica y en las computadoras.

Un verificador de demostraciones no entiende las fórmulas que revisa, solo les mira la forma. Pero los lógicos han diseñado las reglas de tal manera que, siempre que las premisas son verdaderas, la conclusión a la que llevan también lo es.

Una sintaxis bien hecha le sigue los pasos a la semántica. Si la mente es un sistema así, unos pensamientos causan otros en virtud de su forma, y esa cadena de causas respeta lo que significan.

Esta es la idea en su mínima expresión, con un ejemplo de *Cognitive Science*, el manual de José Luis Bermúdez<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Bermúdez, J. L. (2014). Cognitive Science: An Introduction to the Science of the Mind (2nd ed.). Cambridge University Press.">8</a>]</sup>. Digamos que $$Ga$$ significa que Georgina es alta y $$Fa$$, que es pelirroja.

Una regla une dos oraciones con $$\wedge$$; otra cambia un nombre por una variable y le antepone «existe». Ninguna de las dos mira qué significan $$G$$, $$F$$ o $$a$$:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/derivation-light.png" width="760" alt="Las reglas solo ven la forma, y la verdad se conserva. A partir de Ga y Fa, la regla de la conjunción da (Ga ∧ Fa), y la introducción del existencial da ∃x (Gx ∧ Fx). De las 16 maneras de repartir G y F entre dos personas, las premisas son verdaderas en 4, y en todas ellas lo es también la conclusión. Una regla no válida, la que pasa de ∃x (Gx ∧ Fx) a Gb, falla en 2 mundos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/derivation-dark.png" width="760" alt="Las reglas solo ven la forma, y la verdad se conserva. A partir de Ga y Fa, la regla de la conjunción da (Ga ∧ Fa), y la introducción del existencial da ∃x (Gx ∧ Fx). De las 16 maneras de repartir G y F entre dos personas, las premisas son verdaderas en 4, y en todas ellas lo es también la conclusión. Una regla no válida, la que pasa de ∃x (Gx ∧ Fx) a Gb, falla en 2 mundos" loading="lazy">

Lo decisivo es lo que se comprueba en la columna derecha. En todos los mundos posibles, hasta donde estas oraciones alcanzan a distinguirlos, las reglas nunca llevan de verdades a una falsedad.

Una regla no válida, como la que concluye $$Gb$$ de «alguien es alto y pelirrojo», falla en algún mundo, y un sistema bien construido no la incluye.

Más tarde, junto con Zenon Pylyshyn, Fodor hizo de todo esto un argumento contra la alternativa que entonces iba ganando terreno, las redes neuronales<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Fodor, J. A., &amp; Pylyshyn, Z. W. (1988). Connectionism and cognitive architecture: a critical analysis. Cognition, 28(1–2), 3–71.">9</a>]</sup>.

El pensamiento es *sistemático*: «uno no se encuentra con gente que entienda la oración “Juan ama a la chica” y no entienda la oración “la chica ama a Juan”», y lo mismo vale para pensar una cosa y la otra. También es *productivo*, porque con medios finitos podemos tener una cantidad indefinida de pensamientos nuevos. Un lenguaje con sintaxis combinatoria explica las dos propiedades, y gratis.

A una red que aprende asociaciones, según ellos, le quedan dos salidas. O implementa un lenguaje así, y entonces es solo el hardware en que funciona (uno de los «modelos de la implementación de una arquitectura clásica»), o no consigue ser sistemática. El veredicto era tajante: «la mente no puede ser, en su estructura general, una red conexionista».

## La misma pregunta en tres niveles
{: id="the-same-question-at-three-levels"}

Parte de la confusión de este debate viene de que «la mente es una computadora» puede querer decir tres cosas distintas. Las separó David Marr, que estudiaba la visión<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Marr, D. (1982). Vision. W. H. Freeman.">10</a>]</sup>.

En el nivel de la *teoría computacional* se dice qué se calcula y por qué. Una caja registradora suma, porque el total de la compra no debe depender del orden de los precios ni de cómo se agrupen.

En el nivel de la *representación y el algoritmo* se dice cómo se calcula, si con cifras decimales y llevadas o en binario y con desplazamientos. En el nivel de la *implementación* se dice qué cosa física lo hace: engranajes, transistores, neuronas.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/marr-light.png" width="760" alt="Los tres niveles de explicación de Marr en dos sistemas. Teoría computacional: la caja registradora suma porque el total no debe depender del orden ni de la agrupación; el acertijo del río pide una serie de cruces que nunca deje sola a una pareja peligrosa. Representación y algoritmo: cifras decimales con llevadas; repartos entre las orillas y búsqueda en anchura. Implementación: engranajes o transistores; Python en una laptop o las neuronas de un niño" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/marr-dark.png" width="760" alt="Los tres niveles de explicación de Marr en dos sistemas. Teoría computacional: la caja registradora suma porque el total no debe depender del orden ni de la agrupación; el acertijo del río pide una serie de cruces que nunca deje sola a una pareja peligrosa. Representación y algoritmo: cifras decimales con llevadas; repartos entre las orillas y búsqueda en anchura. Implementación: engranajes o transistores; Python en una laptop o las neuronas de un niño" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

La teoría computacional de la mente habla de los dos primeros niveles, y le da igual que las neuronas no se parezcan en nada a los transistores. Por eso «pero el cerebro no es una computadora de von Neumann» no vale como objeción: nadie serio dijo nunca que lo fuera.
</div>

## La habitación china
{: id="the-chinese-room"}

La objeción más conocida le concede a la teoría todo lo que toca a la conducta y le niega todo lo que toca a la mente. En 1980 John Searle invitó al lector a imaginarse encerrado en una habitación con cajas de caracteres chinos y un libro de reglas en inglés<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Searle, J. R. (1980). Minds, brains, and programs. Behavioral and Brain Sciences, 3(3), 417–457.">11</a>]</sup>. Por una ranura entran preguntas en chino.

Usted busca la forma de esos signos en el libro, el libro le indica qué signos hay que devolver y usted los devuelve. Las respuestas son tan buenas que engañan a los hablantes nativos. Usted no entiende ni una palabra de chino.

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/chinese-room-light.png" width="760" alt="La habitación china de Searle. Por una ranura entra una pregunta en chino, 你会说中文吗？ («¿Habla usted chino?»). Dentro, un hombre que no sabe chino busca su forma en un libro de reglas escrito en inglés y devuelve los signos que el libro manda, 会，说得很流利。 («Sí, con fluidez»). Vista desde fuera, la habitación parece entender chino" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/chinese-room-dark.png" width="760" alt="La habitación china de Searle. Por una ranura entra una pregunta en chino, 你会说中文吗？ («¿Habla usted chino?»). Dentro, un hombre que no sabe chino busca su forma en un libro de reglas escrito en inglés y devuelve los signos que el libro manda, 会，说得很流利。 («Sí, con fluidez»). Vista desde fuera, la habitación parece entender chino" loading="lazy">

La habitación ejecuta un programa para entender chino, dice Searle, y nada de lo que hay en ella entiende chino. Luego ejecutar un programa no basta para entender. A la tesis que atacaba, según la cual una computadora programada como es debido tiene literalmente una mente, la llamó *IA fuerte*.

Con la *IA débil*, el uso de computadoras para modelar y poner a prueba teorías de la mente, no tenía ningún pleito.

Searle reunió en el mismo artículo las réplicas que ya le habían hecho y contestó a todas:

- *La réplica del sistema.* Usted no entiende chino, pero el sistema entero, usted con el libro y los papeles, sí. Searle contesta: pues memorice el libro y haga las búsquedas de cabeza. Ahora el sistema entero es usted, y sigue sin entender nada.
- *La réplica del robot.* Metamos el programa en un robot con cámaras y brazos, para que los símbolos se conecten con las cosas. Searle contesta que al hombre de la habitación le llegarán también símbolos de las cámaras y que enviará símbolos a los motores. Siguen siendo formas.
- *La réplica del simulador del cerebro.* Que el programa simule los disparos de las neuronas de un hablante de chino. Searle propone simularlos con tuberías de agua y válvulas que maneje el hombre. Las tuberías tampoco entienden chino.

El argumento se sigue discutiendo. Una de las respuestas, la de Paul y Patricia Churchland, es que las intuiciones sobre habitaciones orientan mal cuando el sistema es grande. Quien agita un imán en un cuarto oscuro produce ondas electromagnéticas demasiado lentas para verlas; como sigue a oscuras, concluiría por error que la luz no es electromagnetismo<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Churchland, P. M., &amp; Churchland, P. S. (1990). Could a machine think? Scientific American, 262(1), 32–37.">12</a>]</sup>.

Searle también se había adelantado a las redes neuronales. Cambie la habitación por un «gimnasio chino», una sala llena de angloparlantes donde cada cual hace el trabajo de una unidad, y sigue sin haber nadie que entienda chino<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Searle, J. R. (1990). Is the brain&#x27;s mind a computer program? Scientific American, 262(1), 26–31.">13</a>]</sup>.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Lo que Searle dejó fuera de duda es más modesto que su conclusión y sigue siendo importante: la conducta sola no zanja la cuestión. Ya en 1980 había admitido que «podría haber dos “sistemas” que pasaran la prueba de Turing y que solo uno de ellos entendiera».
</div>

## ¿De dónde sacan los símbolos su significado?
{: id="where-do-symbols-get-their-meaning"}

Stevan Harnad afiló la objeción de Searle hasta convertirla en un problema que tiene que resolver cualquier teoría, sea computacional o no<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Harnad, S. (1990). The symbol grounding problem. Physica D, 42(1–3), 335–346.">14</a>]</sup>. Imagine que intenta aprender chino con un diccionario chino-chino.

Cada palabra se define con otras palabras, que a su vez se definen con otras, y uno da vueltas eternamente sin tocar nada. Este es el *problema del anclaje de los símbolos*. ¿Cómo llegan los símbolos de un sistema a hablar de las cosas del mundo, y no solo unos de otros?

Harnad respondía que algunos símbolos tienen que estar anclados en la percepción, en las categorías que los sentidos aprenden a distinguir.

Los modelos de lenguaje son ese carrusel de definiciones construido a gran escala. Aprenden solo de textos y, si Harnad tiene razón, no deberían tener ni un significado anclado.

Emily Bender y Alexander Koller lo contaron con un pulpo que pincha el cable telegráfico entre dos islas y aprende a imitar a la perfección a uno de los interlocutores, hasta que alguien le pide ayuda contra un oso<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Bender, E. M., &amp; Koller, A. (2020). Climbing towards NLU: on meaning, form, and understanding in the age of data. ACL.">15</a>]</sup>. La forma, sostienen, no basta para aprender el significado.

Y, sin embargo, en la forma cabe más de lo que ese cuento da a entender. Hay una prueba pequeña que puede repetir usted. Tome cincuenta nombres de colores y, para cada uno, el color al que la gente llama así, según una encuesta en internet en la que se bautizaron más de cinco millones de colores a lo largo de 222 500 sesiones<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Munroe, R. (2010). Color survey results; the names and colours: rgb.txt, public domain.">16</a>]</sup>.

Coloque los colores en CIELAB, un espacio construido para que a distancias iguales correspondan diferencias iguales a la vista. Luego tome Qwen2.5-1.5B, un modelo que jamás ha visto un color, dele cada nombre dentro de una frase y mire si las distancias entre sus estados internos se parecen a las de los colores:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/color-map-light.png" width="760" alt="Lo que un modelo que nunca ha visto un color sabe de los colores. Cincuenta nombres en inglés, colocados a la izquierda según su color en CIELAB y a la derecha según los estados ocultos de Qwen2.5-1.5B-Instruct en la capa 12, girados y escalados para superponerlos a CIELAB. Los azules, los morados y los rojos conservan a sus vecinos; la concordancia entre las dos series de distancias es de 0,38 (ρ de Spearman)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/color-map-dark.png" width="760" alt="Lo que un modelo que nunca ha visto un color sabe de los colores. Cincuenta nombres en inglés, colocados a la izquierda según su color en CIELAB y a la derecha según los estados ocultos de Qwen2.5-1.5B-Instruct en la capa 12, girados y escalados para superponerlos a CIELAB. Los azules, los morados y los rojos conservan a sus vecinos; la concordancia entre las dos series de distancias es de 0,38 (ρ de Spearman)" loading="lazy">

La geometría está lejos de ser perfecta, pero ahí está. Los azules van con los azules, los rojos con los rojos y los rosas, y el *teal*, un verde azulado, cae entre el verde y el azul.

<p class="takeaway" markdown="1">La correlación de rangos entre las distancias del modelo y las de los colores es de 0,38. Barajé las palabras 2000 veces y ninguna se le acercó.</p>

Tampoco es el capricho de una sola capa:

<img class="tfs-figure tfs-light" src="/assets/posts/minds-as-computers/es/color-layers-light.png" width="760" alt="La geometría del color asoma hacia la sexta capa y se debilita en la última. La ρ de Spearman entre las distancias del modelo y las de CIELAB ronda 0,1 en el embedding, se mueve entre 0,3 y 0,4 desde la capa 6 y baja a 0,18 en la última; con las palabras barajadas, el 99% de los valores queda por debajo de 0,07" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/minds-as-computers/es/color-layers-dark.png" width="760" alt="La geometría del color asoma hacia la sexta capa y se debilita en la última. La ρ de Spearman entre las distancias del modelo y las de CIELAB ronda 0,1 en el embedding, se mueve entre 0,3 y 0,4 desde la capa 6 y baja a 0,18 en la última; con las palabras barajadas, el 99% de los valores queda por debajo de 0,07" loading="lazy">

La capa de embeddings sabe poco. De la sexta en adelante los estados del modelo conservan una parte estable del espacio de los colores, y solo en la última se pierde la mitad.

[Abdou et al. (2021)](https://aclanthology.org/2021.conll-1.9/) encontraron en varios modelos de lenguaje una concordancia del mismo tipo, modesta pero significativa. Y cuando a GPT-4 se le dan solo los nombres de dos colores y se le pregunta cuánto se parecen, sus juicios concuerdan bastante con los de la gente (r = 0,79)<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Marjieh, R., et al. (2024). Large language models predict human sensory judgments across six modalities. Scientific Reports, 14, 21445.">17</a>]</sup>.

El texto no está tan aislado del mundo como hace pensar la imagen del diccionario, porque lo escribieron personas que hablaban del mundo, de cielos de un azul intenso y de un *teal* que queda entre el verde y el azul. Los ciegos de nacimiento muestran lo mismo desde el otro lado.

Si se les pregunta cuánto se parecen los nombres de los colores, de sus respuestas sale un mapa semejante al espacio de colores de quienes ven<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Saysani, A., Corballis, M. C., &amp; Corballis, P. M. (2018). Colour envisioned: concepts of colour in the blind and sighted. Visual Cognition, 26(5), 382–392.">18</a>]</sup>. También comparten con los demás la idea de para qué sirven los colores, y la han aprendido de «vivir entre gente que habla del color»<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Kim, J. S., Aheimer, B., Montané Manrara, V., &amp; Bedny, M. (2021). Shared understanding of color among sighted and blind adults. PNAS, 118(33), e2020192118.">19</a>]</sup>.

Nada de esto le responde a Searle. Una geometría de nombres de colores no es la experiencia del rojo, y un sistema puede tener lo primero sin lo segundo. Lo que sí cambia es la forma de la discusión.

Ya no se pregunta si el significado puede salir solo de los símbolos, sí o no. Se pregunta cuánto sale de ahí y qué parte tiene que venir por fuerza de otro sitio.

## Redes, sistematicidad y modelos de lenguaje
{: id="networks-systematicity-and-language-models"}

Al desafío que Fodor y Pylyshyn lanzaron a las redes neuronales le llegó la hora del experimento. En 2018 Brenden Lake y Marco Baroni construyeron SCAN, un conjunto de órdenes del estilo de «salta dos veces y camina a la izquierda», y entrenaron con él redes que convierten una secuencia en otra<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Lake, B., &amp; Baroni, M. (2018). Generalization without systematicity. ICML.">20</a>]</sup>.

Con los datos repartidos al azar, la mejor red acertó el 99,8% de las órdenes nuevas. Pero si durante el entrenamiento «salta» aparecía siempre sola y en la prueba había que combinarla con el resto de la gramática, la mejor red se quedaba en el 1,2%.

A las personas esto les sale sin esfuerzo. Cinco años después los mismos autores entrenaron un Transformer corriente con una sucesión de pequeñas tareas de composición, cada una con su gramática inventada, y ante una tarea nueva dio la respuesta algebraica, la que se sigue de las reglas, tan a menudo como la gente, o más<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Lake, B. M., &amp; Baroni, M. (2023). Human-like systematic generalization through a meta-learning neural network. Nature, 623, 115–121.">21</a>]</sup>.

Escribieron que habían afrontado «el desafío de Fodor y Pylyshyn», y en el mismo artículo enumeraron lo que quedaba pendiente: con salidas mucho más largas y con oraciones de estructura nueva el modelo seguía fracasando. La sistematicidad no venía de fábrica. La red la adquirió a fuerza de practicarla.

Dentro de los modelos de secuencias se ve algo parecido. Un Transformer entrenado solo con listas de jugadas de Othello, sin haber visto nunca un tablero, desarrolla una representación interna del tablero que se puede leer y también editar. Si se modifica, las jugadas siguientes cambian como si el tablero fuera otro<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Referencia 22: Li, K., et al. (2023). Emergent world representations: exploring a sequence model trained on a synthetic task. ICLR.">22</a>]</sup>.

Si se lee como «fichas mías y del rival», en lugar de «negras y blancas», el tablero se recupera con una simple sonda lineal y un 99,6% de aciertos<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Referencia 23: Nanda, N., Lee, A., &amp; Wattenberg, M. (2023). Emergent linear representations in world models of self-supervised sequence models. BlackboxNLP.">23</a>]</sup>. Othello es un mundo de juguete, determinado por completo por las jugadas, así que esto demuestra que hay estructura, y no que haya referencia a algo exterior al texto.

Sí queda claro que una red así hace algo más que asociar formas superficiales. Construye estados estructurados y calcula con ellos, y eso se acerca a lo que pedía Fodor más de lo que esperaba cualquiera de los dos bandos.

## Lo que la metáfora deja fuera
{: id="what-the-metaphor-leaves-out"}

A la teoría computacional nunca le faltaron críticos convencidos de que buscaba donde no era. Hubert Dreyfus defendió desde los años setenta que la pericia humana descansa en un saber hacer del cuerpo, imposible de reducir a reglas explícitas<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Referencia 24: Dreyfus, H. L. (1972). What Computers Can&#x27;t Do. Harper &amp; Row.">24</a>]</sup>.

La tradición enactiva de Francisco Varela, Evan Thompson y Eleanor Rosch puso en el centro el cuerpo y su actividad<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Referencia 25: Varela, F. J., Thompson, E., &amp; Rosch, E. (1991). The Embodied Mind. MIT Press.">25</a>]</sup>. Otras teorías más recientes, las del *procesamiento predictivo*, describen el cerebro como una jerarquía que predice sus propias entradas sensoriales y aprende de los errores<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Referencia 26: Clark, A. (2013). Whatever next? Predictive brains, situated agents, and the future of cognitive science. Behavioral and Brain Sciences, 36(3), 181–204.">26</a>, <a href="#ref-27" id="cite-27" data-ref="27" aria-label="Referencia 27: Friston, K. (2010). The free-energy principle: a unified brain theory? Nature Reviews Neuroscience, 11(2), 127–138.">27</a>]</sup>.

Fíjese, sin embargo, en que casi todas siguen siendo computacionales en los dos primeros niveles de Marr. Discuten qué se calcula y en qué formato, y dan por sentado que la mente calcula.

Las cifras recuerdan además lo distinto que es el hardware. Un cerebro humano tiene unos 86 mil millones de neuronas<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Referencia 28: Azevedo, F. A. C., et al. (2009). Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain. Journal of Comparative Neurology, 513(5), 532–541.">28</a>]</sup>, pesa alrededor del 2% del cuerpo y consume cerca del 20% del oxígeno<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Referencia 29: Raichle, M. E., &amp; Gusnard, D. A. (2002). Appraising the brain&#x27;s energy budget. PNAS, 99(16), 10237–10239.">29</a>]</sup>.

Eso viene a ser unos 20 vatios, «una miseria, si se tiene en cuenta que la computadora en la que se escribe este artículo necesita 80 W», en palabras del físico Vijay Balasubramanian<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Referencia 30: Balasubramanian, V. (2021). Brain power. PNAS, 118(32), e2107022118.">30</a>]</sup>.

Y con esto volvemos a la prueba de Turing. Los interrogadores que eligieron a GPT-4.5 y no a la persona no se equivocaron en nada que pudieran comprobar: las respuestas eran las que habría escrito una persona.

Turing propuso el juego porque la pregunta «¿pueden pensar las máquinas?» le parecía «tan falta de sentido que no merece discusión», y porque entonces lo único que se podía mirar era la conducta. Setenta y cinco años después ya no lo es.

Podemos abrir el modelo, leer el tablero de Othello que lleva dentro o la geometría que guarda de los colores, y preguntar, pieza a pieza, cuánta mente hay ahí. La habitación de Searle no tenía ventanas. Esta sí.

## Fuentes
{: id="references"}

1. {:#ref-1} Turing, A. M. (1950). [Computing machinery and intelligence](https://doi.org/10.1093/mind/LIX.236.433). *Mind*, 59(236), 433–460. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Jones, C. R., & Bergen, B. K. (2025). [Large language models pass the Turing test](https://arxiv.org/abs/2503.23674). arXiv:2503.23674. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Weizenbaum, J. (1966). [ELIZA: a computer program for the study of natural language communication between man and machine](https://doi.org/10.1145/365153.365168). *Communications of the ACM*, 9(1), 36–45. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} McCulloch, W. S., & Pitts, W. (1943). [A logical calculus of the ideas immanent in nervous activity](https://doi.org/10.1007/BF02478259). *Bulletin of Mathematical Biophysics*, 5, 115–133. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Turing, A. M. (1936). [On computable numbers, with an application to the Entscheidungsproblem](https://doi.org/10.1112/plms/s2-42.1.230). *Proceedings of the London Mathematical Society*, s2-42(1), 230–265. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Newell, A., & Simon, H. A. (1976). [Computer science as empirical inquiry: symbols and search](https://doi.org/10.1145/360018.360022). *Communications of the ACM*, 19(3), 113–126. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Fodor, J. A. (1975). [*The Language of Thought*](https://archive.org/details/languageofthough0000fodo). Crowell; Harvard University Press. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Bermúdez, J. L. (2014). [*Cognitive Science: An Introduction to the Science of the Mind*](https://archive.org/details/cognitivescience0000berm) (2.ª ed.). Cambridge University Press. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Fodor, J. A., & Pylyshyn, Z. W. (1988). [Connectionism and cognitive architecture: a critical analysis](https://doi.org/10.1016/0010-0277%2888%2990031-5). *Cognition*, 28(1–2), 3–71. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Marr, D. (1982). [*Vision*](https://archive.org/details/vision00davi). W. H. Freeman. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Churchland, P. M., & Churchland, P. S. (1990). [Could a machine think?](https://doi.org/10.1038/scientificamerican0190-32) *Scientific American*, 262(1), 32–37. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Searle, J. R. (1990). [Is the brain's mind a computer program?](https://doi.org/10.1038/scientificamerican0190-26) *Scientific American*, 262(1), 26–31. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). *Physica D*, 42(1–3), 335–346. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Bender, E. M., & Koller, A. (2020). [Climbing towards NLU: on meaning, form, and understanding in the age of data](https://aclanthology.org/2020.acl-main.463/). *ACL*. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Munroe, R. (2010). [Color survey results](https://blog.xkcd.com/2010/05/03/color-survey-results/); los nombres y los colores: [rgb.txt](https://xkcd.com/color/rgb.txt), dominio público. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Marjieh, R., et al. (2024). [Large language models predict human sensory judgments across six modalities](https://doi.org/10.1038/s41598-024-72071-1). *Scientific Reports*, 14, 21445. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Saysani, A., Corballis, M. C., & Corballis, P. M. (2018). [Colour envisioned: concepts of colour in the blind and sighted](https://doi.org/10.1080/13506285.2018.1465148). *Visual Cognition*, 26(5), 382–392. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Kim, J. S., Aheimer, B., Montané Manrara, V., & Bedny, M. (2021). [Shared understanding of color among sighted and blind adults](https://doi.org/10.1073/pnas.2020192118). *PNAS*, 118(33), e2020192118. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Lake, B., & Baroni, M. (2018). [Generalization without systematicity](https://proceedings.mlr.press/v80/lake18a.html). *ICML*. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Lake, B. M., & Baroni, M. (2023). [Human-like systematic generalization through a meta-learning neural network](https://doi.org/10.1038/s41586-023-06668-3). *Nature*, 623, 115–121. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Li, K., et al. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382). *ICLR*. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Nanda, N., Lee, A., & Wattenberg, M. (2023). [Emergent linear representations in world models of self-supervised sequence models](https://aclanthology.org/2023.blackboxnlp-1.2/). *BlackboxNLP*. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Dreyfus, H. L. (1972). [*What Computers Can't Do*](https://archive.org/details/whatcomputerscan00dreyrich). Harper & Row. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Varela, F. J., Thompson, E., & Rosch, E. (1991). [*The Embodied Mind*](https://archive.org/details/embodiedmindcogn0000vare). MIT Press. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Clark, A. (2013). [Whatever next? Predictive brains, situated agents, and the future of cognitive science](https://doi.org/10.1017/S0140525X12000477). *Behavioral and Brain Sciences*, 36(3), 181–204. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) *Nature Reviews Neuroscience*, 11(2), 127–138. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Azevedo, F. A. C., et al. (2009). [Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain](https://doi.org/10.1002/cne.21974). *Journal of Comparative Neurology*, 513(5), 532–541. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Raichle, M. E., & Gusnard, D. A. (2002). [Appraising the brain's energy budget](https://doi.org/10.1073/pnas.172399499). *PNAS*, 99(16), 10237–10239. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Balasubramanian, V. (2021). [Brain power](https://doi.org/10.1073/pnas.2107022118). *PNAS*, 118(32), e2107022118. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Abdou, M., et al. (2021). [Can language models encode perceptual structure without grounding? A case study in color](https://aclanthology.org/2021.conll-1.9/). *CoNLL*.
32. {:#ref-32} Stanford Encyclopedia of Philosophy: [The Computational Theory of Mind](https://plato.stanford.edu/entries/computational-mind/), [The Chinese Room Argument](https://plato.stanford.edu/entries/chinese-room/), [The Language of Thought Hypothesis](https://plato.stanford.edu/entries/language-thought/), [Connectionism](https://plato.stanford.edu/entries/connectionism/).
{: .tfs-refs}

La medición del color en Qwen2.5-1.5B y las figuras están en [articles/minds_as_computers](https://github.com/mlsamurai/articles/tree/main/minds_as_computers).

{% endraw %}
