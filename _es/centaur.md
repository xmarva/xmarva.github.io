---
layout: post
lang: es
permalink: /es/blog/2026/centaur/
title: "¿Es Centaur un modelo de la mente?"
date: 2025-10-15 12:00:00
last_updated: 2026-11-02
description: "Ajustaron una Llama con 160 experimentos de psicología y la presentaron como modelo de la cognición. Qué predice y qué ocurre si le quito las instrucciones"
seo_description: "Centaur, una Llama ajustada con 160 experimentos de psicología, salió en Nature como modelo de la cognición humana: qué predice y qué deja fuera."
tags: [cognitive-science, cognitive-modeling, llm, psychology]
categories: [cognitive-science, machine-learning]
featured: false
thumbnail: /assets/posts/centaur/es/cover.png
og_image: https://modelsofmind.com/assets/posts/centaur/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Centaur es Llama 3.1 70B ajustada con 160 experimentos de psicología. Recibe las instrucciones de cada tarea en forma de texto, como pedía Allen Newell hace medio siglo, y predice la siguiente decisión de una persona mejor que los modelos cognitivos con los que lo compararon.

En una tarea que no había visto durante el entrenamiento, su hermano pequeño, Minitaur, apenas echó de menos las instrucciones, pero sin las decisiones anteriores del participante predijo peor que una moneda al aire. Y cuando le tocó jugar a él, casi no dio señales de entender cómo está hecho el juego y sacarle partido, que es lo que hacían las personas. Los psicólogos lo llaman aprendizaje basado en un modelo.

Newell quería que las predicciones las hiciera la teoría. Centaur las hace, y nadie, ni siquiera él, sabe decir por qué. Sus propios autores presentaron después CORE, un modelo pequeño construido sobre la memoria episódica, que predice mejor que Centaur en la mayoría de los estudios en que se midieron los dos.

<div class="stats">
<div class="stat"><span class="stat-value">0,44</span><span class="stat-label">log-verosimilitud negativa de Centaur por respuesta con participantes nuevos (cuanto menor, mejor); la de los modelos cognitivos fue 0,56</span></div>
<div class="stat"><span class="stat-value">+0,02</span><span class="stat-label">índice de aprendizaje basado en un modelo de Minitaur cuando juega él; el de las personas es +0,67</span></div>
<div class="stat"><span class="stat-value">452 608</span><span class="stat-label">parámetros de CORE, que predijo las decisiones nuevas mejor que Centaur en 47 de 62 estudios</span></div>
</div>
</aside>

El 19 de mayo de 1972, en un simposio sobre el procesamiento de la información visual en Carnegie-Mellon, le pidieron a Allen Newell que comentara las ponencias del día.

Empezó así: «Soy un hombre partido en dos. Una mitad de mí está medio afligida y medio confundida. La otra mitad está muy contenta y ve con claridad adónde vamos»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Newell, A. (1973). You can&#x27;t play 20 questions with nature and win: projective comments on the papers of this symposium. In W. G. Chase (Ed.), Visual Information Processing (pp. 283–308). Academic Press.">1</a>]</sup>.

Las ponencias eran excelentes, y ahí estaba el problema. La psicología, dijo, vive de preguntas con dos respuestas, innato o adquirido, en serie o en paralelo, y las va zanjando de experimento en experimento.

«La ciencia avanza jugando a las veinte preguntas con la naturaleza… Por desgracia, parece que las preguntas nunca quedan respondidas del todo y que la estrategia no funciona». No lograba convencerse «de que todo aquello fuera a cuadrar, ni con treinta años más de intentos, ni con otros 300 artículos igual de excelentes».

Propuso tres salidas, y la tercera era «quedarnos con la colección variopinta de pequeñas tareas experimentales, como ahora, pero construir un solo sistema que las haga todas. Ese sistema único (ese modelo del procesador humano de información) tendría que recibir las instrucciones de cada tarea, además de ejecutarla».

Cincuenta y tres años después, en julio de 2025, *Nature* publicó un artículo sobre un sistema que se maneja exactamente así.

Se llama Centaur, lo firman Marcel Binz, Eric Schulz y otros 38 autores, y es «un modelo computacional capaz de predecir y simular la conducta humana en cualquier experimento que se pueda expresar en lenguaje natural»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Binz, M., Akata, E., Bethge, M., et al. (2025). A foundation model to predict and capture human cognition. Nature, 644, 1002–1009.">2</a>]</sup>. Recibe como texto las instrucciones del experimento y hace la tarea.

Por dentro es un gran modelo de lenguaje con un adaptador pequeño, así que la pregunta del título tiene menos de retórica de lo que parece.

En este artículo cuento qué pedía Newell, qué es Centaur y qué le reprochan los críticos. Después, qué pasó cuando le quité a su hermano pequeño partes de la entrada y lo puse a jugar a una de las tareas, y qué hicieron luego los autores.

## Las veinte preguntas
{: id="twenty-questions"}

Newell dedicó las dos décadas siguientes a su propia respuesta. En 1987 dio en Harvard las conferencias William James, que se publicaron en 1990 con el título *Unified Theories of Cognition*.

El libro lo resumió él mismo: «La psicología ha llegado al punto en que son posibles las teorías unificadas de la cognición, teorías que sacan su fuerza de postular un solo sistema de mecanismos que, trabajando juntos, producen toda la gama de la cognición humana. No digo que ya estén aquí, pero están a nuestro alcance y deberíamos esforzarnos por lograrlas»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Newell, A. (1992). Précis of Unified theories of cognition. Behavioral and Brain Sciences, 15(3), 425–437.">3</a>]</sup>.

Su candidato era Soar, un sistema en el que «todas las tareas, las difíciles y las rutinarias, se plantean como espacios de problemas» y que cuenta con un único mecanismo de aprendizaje, la agrupación (*chunking*), que aprende «solo lo que SOAR experimenta».

El otro candidato que ha durado es ACT-R, de John Anderson, un conjunto de módulos con una teoría que «explica cómo se integran esos módulos para producir una cognición coherente». A cada instante se elige en él «una sola regla de producción»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., &amp; Qin, Y. (2004). An integrated theory of the mind. Psychological Review, 111(4), 1036–1060.">4</a>]</sup>, del tipo «si pasa esto, se hace aquello».

Lo que tienen en común estas arquitecturas es lo mucho que prohíben.

En 2025 lo explicó así un grupo de investigadores que trabajan con ACT-R y Soar: «Ninguna de las teorías serias de la cognición que existen admite, por ejemplo, recuerdos episódicos que se vuelvan más accesibles con el paso del tiempo, ni el refuerzo de acciones que no traen recompensa, ni una memoria mejor para las listas largas de palabras que para las cortas»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Orr, M. G., et al. (2025). Not even wrong: on the limits of prediction as explanation in cognitive science. arXiv:2510.03311.">5</a>]</sup>.

Una teoría es útil, entre otras cosas, por los datos a los que nunca podría ajustarse. Y sobre quién debe hacer las predicciones, Newell fue tajante:

<blockquote class="pull" markdown="1">
Importa, sin embargo, que las predicciones las haga la teoría y no el teórico.

<cite>Allen Newell</cite>
</blockquote>

Guarde esa frase, porque en ella cabe todo el debate.

## Una Llama que leyó 160 experimentos
{: id="a-llama-that-read-160-experiments"}

Los autores empezaron por los datos y armaron un conjunto llamado Psych-101. Tomaron 160 experimentos psicológicos que tenían publicado el registro de cada ensayo y reescribieron como texto la sesión de cada participante. Primero van las instrucciones, tal como él las vio, y después todos los ensayos, con cada respuesta suya encerrada entre dobles signos de menor y mayor.

«Psych-101 contiene los datos, ensayo por ensayo, de 160 experimentos psicológicos en los que 60 092 participantes tomaron 10 681 650 decisiones en total, y suma 253 597 411 tokens de texto». La transcripción «la hicieron a mano los autores». Hice el recuento en el archivo público de entrenamiento y coincide hasta la última cifra: 60 092 sesiones y 10 681 650 respuestas marcadas.

Así se ve una sesión. Es de la tarea de las alfombras mágicas, que en el artículo sirve para comprobar si el modelo generaliza y que yo también uso más abajo:

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/transcript-light.png" width="760" alt="Comienzo de una sesión de la tarea de las alfombras mágicas, tal como la lee Centaur. Arriba, cuatro de las trece líneas de instrucciones, en inglés y con la traducción debajo: el participante es un músico en un país de fantasía, en cada montaña viven dos genios, cada alfombra suele volar a una montaña y hay que reunir todas las monedas posibles en 212 días. Abajo, los tres primeros días, con las teclas que pulsó el participante en recuadros. La sesión tiene 407 respuestas como esas, y la pérdida de Centaur se calcula solo sobre ellas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/transcript-dark.png" width="760" alt="Comienzo de una sesión de la tarea de las alfombras mágicas, tal como la lee Centaur. Arriba, cuatro de las trece líneas de instrucciones, en inglés y con la traducción debajo: el participante es un músico en un país de fantasía, en cada montaña viven dos genios, cada alfombra suele volar a una montaña y hay que reunir todas las monedas posibles en 212 días. Abajo, los tres primeros días, con las teclas que pulsó el participante en recuadros. La sesión tiene 407 respuestas como esas, y la pérdida de Centaur se calcula solo sobre ellas" loading="lazy">

Centaur en sí es Llama 3.1 70B con adaptadores de rango bajo (de rango 8) en todas las capas lineales, «el 0,15% de los parámetros del modelo base». Se entrenó durante una sola época, unos cinco días en una A100.

Lo importante está en la pérdida: «Enmascaramos la pérdida de todos los tokens que no corresponden a respuestas humanas». Al modelo nunca se le enseña a escribir instrucciones ni a describir ensayos, solo a predecir la siguiente tecla que pulsará una persona.

Los 160 experimentos son menos variados de lo que hace pensar el número. El repositorio enumera 46 conjuntos de datos de entrenamiento, y entre los cuatro mayores reúnen más de la mitad de las decisiones:

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/psych101-light.png" width="760" alt="Los 46 conjuntos de datos con los que se entrenó Centaur, por número de decisiones. En total son 11,9 millones, contando a los participantes reservados para la prueba. Los mayores son la tarea THINGS de buscar el intruso, la del globo, choices13k y las decisiones por experiencia; los cuatro juntos suman el 58%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/psych101-dark.png" width="760" alt="Los 46 conjuntos de datos con los que se entrenó Centaur, por número de decisiones. En total son 11,9 millones, contando a los participantes reservados para la prueba. Los mayores son la tarea THINGS de buscar el intruso, la del globo, choices13k y las decisiones por experiencia; los cuatro juntos suman el 58%" loading="lazy">

Según el material complementario del artículo, 79 de los 160 experimentos salen de un mismo conjunto, un metaanálisis de decisiones por experiencia. Los autores reconocen sin rodeos que el trabajo «se centra en gran medida en el aprendizaje y la toma de decisiones» y que los datos tienen «un fuerte sesgo hacia una población occidental, instruida, industrializada, rica y democrática». En inglés las iniciales forman WEIRD, «raro».

Los resultados son reales. Con participantes que no habían entrado en el entrenamiento, la log-verosimilitud negativa de Centaur, que mide cuánto le sorprende cada respuesta, fue de 0,44, frente a 0,58 de la Llama sin ajustar y 0,56 de los modelos cognitivos especializados que los autores ajustaron para comparar. A estos últimos les ganó «en todos los experimentos menos uno».

El efecto es modesto, con una *d* de Cohen de 0,20 y 0,18, y si resulta significativo es porque hay casi un millón de respuestas de prueba.

También aguantó en experimentos que no había visto nunca. En la tarea de dos pasos, contada con alfombras mágicas, sacó 0,51, frente a 0,63 de Llama y 0,61 del modelo cognitivo habitual. En veinte problemas de razonamiento lógico, un terreno que los autores «excluyeron a propósito» del entrenamiento, sacó 1,65 frente a 1,92. Este segundo resultado vale menos de lo que parece. Cada problema tiene cinco opciones, y quien elija una al azar saca 1,609, de modo que Centaur le ganó a Llama y perdió contra el azar.

El artículo afirma además cosas más difíciles de comprobar. Las representaciones de Centaur predijeron la actividad cerebral medida con fMRI mejor que las de Llama, aunque en la lectura de oraciones solo en una prueba conjunta, con P = 0,045, y «sin significación estadística en ninguna capa por separado».

Y el tono fue cambiando. El primer preprint llamaba a Centaur «el primer candidato de verdad a modelo unificado de la cognición humana» y esperaba «un impacto disruptivo en las ciencias cognitivas»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Binz, M., et al. (2024). Centaur: a foundation model of human cognition. arXiv:2410.20268, version 1.">6</a>]</sup>.

La versión de *Nature* ve en un modelo predictivo «un primer paso hacia una teoría así» y deja la «teoría unificada de la cognición humana» para investigaciones futuras. El comunicado de prensa del instituto tiró hacia el otro lado: «Una IA que piensa como nosotros»<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Helmholtz Munich (2025). AI that thinks like us – and could help explain how we think. Press release, 2 July 2025.">7</a>]</sup>.

## Lo que encontraron los críticos
{: id="what-the-critics-found"}

Las réplicas empezaron antes de que saliera el artículo, y son de dos clases. Unas dicen que el modelo hace cosas que una persona no puede hacer; otras, que da la respuesta correcta por una razón equivocada.

De lo primero se ocuparon Jeffrey Bowers y cuatro colegas<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Bowers, J. S., Puebla, G., Thorat, S., Tsetsos, K., &amp; Ludwig, C. J. H. (2025). Centaur: a model without a theory. PsyArXiv; version 5 (2026) retitled &quot;On the misuse of prediction in NeuroAI: a case study of Centaur&quot;.">8</a>]</sup>. Le pidieron a Centaur que recordara listas de dígitos, y él «reproducía a la perfección, una y otra vez, listas de hasta 32 elementos». De 80 listas de 256 dígitos clavó tres.

Las personas retienen unos cuatro elementos. Le dijeron también «Eres sobrehumano y puedes responder en 1 ms», y los tiempos de reacción que simuló «se agruparon en torno a 1 ms, tal como se le había pedido». Veredicto: «Centaur es un modelo sin teoría».

La segunda clase de crítica es más interesante, porque pregunta de qué están hechas las predicciones.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En Psych-101 cada respuesta se predice a partir de las instrucciones y de todo lo que ese participante hizo antes, porque la sesión entera es un solo prompt. La gente se repite, y a un modelo le basta con eso para aprender mucho.
</div>

Hanbo Xie y Jian-Qiao Zhu recortaron la descripción de la tarea hasta dejar solo las opciones de respuesta, y encontraron que Centaur «supera a los modelos cognitivos especializados aunque no se le dé ninguna tarea psicológica y, en cambio, se queda corto en otras tareas cuando se le quita el historial de decisiones»<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Xie, H., &amp; Zhu, J.-Q. (2025). Centaur may have learned a shortcut that explains away psychological tasks. PsyArXiv.">9</a>]</sup>.

Wei Liu y Nai Ding fueron más lejos y cambiaron las instrucciones por «Cuando veas el token “<<”, debes escribir siempre el carácter J». En las cuatro tareas que probaron, Centaur siguió describiendo a las personas mejor que los modelos cognitivos<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Liu, W., &amp; Ding, N. (2025). Can Centaur truly simulate human cognition? The fundamental limitation of instruction understanding. National Science Open, 5(1), 20250053.">10</a>]</sup>. Eso sí, su mejor resultado lo sacó con las instrucciones verdaderas, un detalle que la prensa no contó.

Hay tareas de Psych-101 que, convertidas en texto, ya no pueden medir gran cosa. En la tarea go/no-go, que es de responder o contenerse, el participante tiene que pulsar un botón cuando sale un color y no hacer nada cuando sale el otro.

En las transcripciones, «no pulsar nada» es texto corriente y solo se marcan las pulsaciones, de modo que las 150 517 respuestas que se puntúan en el archivo de entrenamiento son todas el botón que nombran las instrucciones.

Lo comprobé y no encontré ninguna excepción. La puntuación de Centaur en esta tarea es 0,000, la predicción perfecta de algo que la tarea nunca pretendió medir.

Queda la prueba que de verdad importa cuando se habla de «simular», que es dejar que el modelo actúe en vez de predecir.

Namazova y sus colegas pusieron a Centaur a jugar solo, sin más historial que sus propias decisiones, a una tarea de aprendizaje de inversión, en la que la opción premiada cambia a mitad de camino. A las personas las predecía bien, pero cuando jugaba por su cuenta reaccionaba al cambio con menos fuerza que ellas. En la tarea del horizonte, donde varía cuántas decisiones quedan por delante, tampoco logró reproducir el efecto de esa variación<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Namazova, S., Brondetta, A., Strittmatter, Y., Nassar, M. R., &amp; Musslick, S. (2025). Not yet AlphaFold for the mind: evaluating Centaur as a synthetic participant. arXiv:2508.07887.">11</a>]</sup>.

«Sin la capacidad de simular fielmente la conducta, Centaur (y los modelos parecidos) no puede servir todavía de “AlphaFold de la conducta”», concluyen, en alusión al programa que predice la forma de las proteínas.

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/debate-light.png" width="760" alt="Dos años de discusión sobre Centaur, de octubre de 2024 a octubre de 2026. Octubre de 2024, Binz et al., preprint: «el primer candidato de verdad a modelo unificado…». Junio de 2025, Bowers et al.: «Centaur: un modelo sin teoría». Julio de 2025, Binz et al., Nature: «un primer paso», y el comunicado de prensa, «Una IA que piensa como nosotros». Julio de 2025, Xie y Zhu: gana a los modelos cognitivos incluso sin la descripción de la tarea. Agosto de 2025, Namazova et al.: cuando juega solo, falla en la inversión y en el efecto del horizonte. Septiembre de 2025, Orr et al.: «un modelo unificado de la conducta sin cognición». Diciembre de 2025, Liu y Ding: con la orden de contestar siempre J, sigue describiendo a las personas. Mayo de 2026, Binz et al.: Psych-201, con 208 021 participantes y 25,9 millones de respuestas. Agosto de 2026, Oh y Gobet: 0,6B iguala a 70B, y la señal está en los estímulos y la retroalimentación. Octubre de 2026, Binz y Schulz: CORE, con 452 608 parámetros, supera a Centaur en 47 de 62 estudios" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/debate-dark.png" width="760" alt="Dos años de discusión sobre Centaur, de octubre de 2024 a octubre de 2026. Octubre de 2024, Binz et al., preprint: «el primer candidato de verdad a modelo unificado…». Junio de 2025, Bowers et al.: «Centaur: un modelo sin teoría». Julio de 2025, Binz et al., Nature: «un primer paso», y el comunicado de prensa, «Una IA que piensa como nosotros». Julio de 2025, Xie y Zhu: gana a los modelos cognitivos incluso sin la descripción de la tarea. Agosto de 2025, Namazova et al.: cuando juega solo, falla en la inversión y en el efecto del horizonte. Septiembre de 2025, Orr et al.: «un modelo unificado de la conducta sin cognición». Diciembre de 2025, Liu y Ding: con la orden de contestar siempre J, sigue describiendo a las personas. Mayo de 2026, Binz et al.: Psych-201, con 208 021 participantes y 25,9 millones de respuestas. Agosto de 2026, Oh y Gobet: 0,6B iguala a 70B, y la señal está en los estímulos y la retroalimentación. Octubre de 2026, Binz y Schulz: CORE, con 452 608 parámetros, supera a Centaur en 47 de 62 estudios" loading="lazy">

Las críticas también han tenido respuesta. El examen más cuidadoso de la idea del atajo, la sospecha de que el modelo se guía por el historial y se desentiende de la tarea, es de 2026. Lo hicieron Nick Oh y Fernand Gobet, que entrenaron con los mismos datos catorce modelos, de entre 135 millones y 14 mil millones de parámetros<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Oh, N., &amp; Gobet, F. (2026). Small foundation models of human cognition and behaviour. COLM 2026.">12</a>]</sup>.

Los modelos de entre 600 y 1000 millones de parámetros igualaron al Centaur de 70B con participantes nuevos. Además, en 27 experimentos, quitar las instrucciones costó poco, pero tapar el contenido de los estímulos y de la retroalimentación destruyó la mayor parte de lo que los modelos habían aprendido y los dejó por debajo del azar: «Ninguna de las dos formas de la hipótesis del atajo sobrevive».

El veredicto de Oh y Gobet corta por los dos lados: «Estos modelos no son teorías de la cognición en el sentido en que lo son ACT-R, CHREST y Soar… Lo que ofrecen, en cambio, es una estimación del techo de ruido», es decir, de hasta dónde puede llegar una predicción con estos datos.

## Qué pasa si le quito cosas
{: id="taking-things-away"}

El modelo de 70B necesita una GPU con 80 GB de memoria. Su hermano pequeño, Minitaur, es Llama 3.1 8B entrenada con la misma receta. Según el artículo, «generaliza con menos solidez», pero es «útil para hacer prototipos», y cabe en las GPU T4 que Kaggle presta gratis.

Lo cargué en 4 bits, como hace el código de evaluación del artículo, junto con la Llama 3.1 8B sin ajustar. Usé dos experimentos que habían quedado fuera de Psych-101 y que están en el repositorio del artículo: la tarea de las alfombras mágicas, con 24 participantes y unas 400 respuestas de cada uno, y los veinte problemas de lógica, con 300 participantes elegidos al azar entre 3543.

La puntuación es la del artículo, la log-verosimilitud negativa de cada respuesta registrada (cuanto menor, mejor), promediada primero dentro de cada participante y luego entre todos.

Lo primero fue comprobar que mi montaje era el del artículo. Con el prompt completo, Minitaur sacó 0,533 por decisión en la tarea de las alfombras y la Llama sin ajustar, 0,616; en el repositorio figuran 0,533 y 0,617 para los mismos dos modelos con los mismos datos.

La tarea de las alfombras mágicas es una versión de la tarea de dos pasos, una herramienta habitual para distinguir dos clases de aprendizaje<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Feher da Silva, C., &amp; Hare, T. A. (2020). Humans primarily use model-based inference in the two-stage task. Nature Human Behaviour, 4, 1053–1066.">13</a>]</sup>.

Cada día se elige una de dos alfombras. Cada una suele volar a una montaña y rara vez a la otra. En la montaña se frota una de dos lámparas y puede que el genio pague una moneda, con una probabilidad que va variando de un día a otro. Las instrucciones lo explican todo en trece líneas.

Las borré, para que cada sesión empezara directamente por «Se te presentan las alfombras mágicas R y M». Minitaur pasó de 0,533 a 0,548. La Llama sin ajustar ni se enteró: 0,616 con instrucciones y 0,616 sin ellas.

Luego hice lo contrario. Dejé las instrucciones y quité el historial, de manera que cada decisión había que predecirla solo con las instrucciones y lo ocurrido ese día. Minitaur sacó 0,719, peor que una moneda al aire, que da 0,693, y Llama, 1,93. Lo que Minitaur sabe de estas personas, sea lo que sea, lo aprende de lo que hicieron antes en la sesión.

¿Y cuánto hay que aprender ahí? Escribí un modelo que no sabe nada de alfombras ni de genios. Guarda la probabilidad de repetir la alfombra de ayer, según si ayer hubo moneda y si el vuelo fue el de costumbre, y la probabilidad de frotar la misma lámpara que la última vez en esa montaña, según si entonces pagó.

Son seis números, ajustados con 23 personas y puestos a prueba con la que quedaba fuera. Esta tabla sacó 0,568.

El modelo cognitivo que el artículo tomó como referencia es un híbrido de las dos clases de aprendizaje que la tarea permite distinguir, el basado en un modelo, propio de quien entiende el juego, y el aprendizaje sin modelo, propio de quien repite lo que le salió bien. Sacó 0,607, y 0,588 cuando se ajustó a estas mismas 24 personas. Una tabla de seis números le gana al modelo de los manuales, y Minitaur le gana a la tabla en 0,036 por decisión:

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/ladder-light.png" width="760" alt="Qué predice mejor las decisiones en la tarea de las alfombras mágicas. Log-verosimilitud negativa por decisión, cuanto menor, mejor; una moneda al aire da 0,693. Centaur 70B, publicado, 0,510; Minitaur, 0,533; Minitaur sin instrucciones, 0,548; la tabla de seis números, 0,568; el modelo híbrido ajustado a estas personas, 0,588; el modelo híbrido del artículo, 0,607; Llama 3.1 8B, 0,616; Llama 3.1 8B sin instrucciones, 0,616; repetir la última decisión, 0,657; Minitaur sin historial, 0,719" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/ladder-dark.png" width="760" alt="Qué predice mejor las decisiones en la tarea de las alfombras mágicas. Log-verosimilitud negativa por decisión, cuanto menor, mejor; una moneda al aire da 0,693. Centaur 70B, publicado, 0,510; Minitaur, 0,533; Minitaur sin instrucciones, 0,548; la tabla de seis números, 0,568; el modelo híbrido ajustado a estas personas, 0,588; el modelo híbrido del artículo, 0,607; Llama 3.1 8B, 0,616; Llama 3.1 8B sin instrucciones, 0,616; repetir la última decisión, 0,657; Minitaur sin historial, 0,719" loading="lazy">

<p class="takeaway" markdown="1">En la tarea de las alfombras mágicas, quienes hablan de atajo tienen casi toda la razón: las instrucciones valen 0,015 por decisión, y el historial lo vale todo.</p>

Los problemas de lógica son una tarea de otro tipo<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Jansen, R. A., Rafferty, A. N., &amp; Griffiths, T. L. (2021). A rational model of the Dunning–Kruger effect supports insensitivity to evidence in low performers. Nature Human Behaviour, 5, 756–763.">14</a>]</sup>. Todos los participantes contestan las mismas veinte preguntas, de cinco opciones cada una, y sus respuestas anteriores dicen poco sobre la opción que van a elegir a continuación.

Quité el texto de las preguntas y de las opciones y dejé solo las letras de las respuestas. Minitaur pasó de 1,505 por respuesta a 1,657, peor que elegir al azar entre cinco, que da 1,609:

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/logic-light.png" width="760" alt="Los problemas de lógica con las preguntas y sin ellas. A la izquierda, la log-verosimilitud negativa por respuesta: Minitaur saca 1,50 con las preguntas y 1,66 sin ellas; Llama, 1,52 y 1,66; elegir al azar entre cinco da 1,61. A la derecha, un punto por pregunta: cuando Minitaur la lee, suele predecir mejor allí donde más gente coincide en una respuesta, aunque los puntos están dispersos; cuando no la lee, se queda cerca del azar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/logic-dark.png" width="760" alt="Los problemas de lógica con las preguntas y sin ellas. A la izquierda, la log-verosimilitud negativa por respuesta: Minitaur saca 1,50 con las preguntas y 1,66 sin ellas; Llama, 1,52 y 1,66; elegir al azar entre cinco da 1,61. A la derecha, un punto por pregunta: cuando Minitaur la lee, suele predecir mejor allí donde más gente coincide en una respuesta, aunque los puntos están dispersos; cuando no la lee, se queda cerca del azar" loading="lazy">

Aquí el modelo sí lee. En la pregunta en la que el 84% de la gente eligió la misma respuesta, Minitaur sacó 0,88 con el texto delante; sin él no tenía la menor idea de cuál era esa opción.

El ajuste fino, en cambio, aportó poco en este terreno, porque la Llama sin ajustar sacó 1,523, apenas 0,018 peor. Encaja con lo que Oh y Gobet encontraron en muchas tareas: cuando la decisión depende del contenido de los ensayos, los modelos usan el contenido.

La última prueba es la que más les importa a los críticos.

El artículo dice que Centaur puede «predecir y simular», así que puse a Minitaur a jugar a las alfombras. Le di las mismas instrucciones, las probabilidades de premio que había tenido en su sesión cada una de las 24 personas y un vuelo habitual el 70% de las veces. Cada tecla la sorteé según las probabilidades que el modelo daba a las dos letras disponibles, que de todos modos se llevaban más del 99,76% del total.

La manera clásica de leer esta tarea es preguntarse qué hace el jugador al día siguiente de un premio. El que se limita a repetir lo que dio dinero vuelve a la misma alfombra, haya pasado lo que haya pasado por el camino.

El que entiende las alfombras razona de otro modo. Si la moneda llegó después de un vuelo raro a la otra montaña, la próxima vez conviene tomar la otra alfombra. El índice de aprendizaje basado en un modelo mide esa diferencia, y es positivo cuando un premio tras un vuelo raro manda al jugador a la otra alfombra.

Las 24 personas eran claramente de los segundos. Tras un premio con el vuelo habitual tomaban la misma alfombra el 81% de las veces; tras un premio con un vuelo raro, el 49%, y cuando no había premio el patrón se invertía. Con las mismas instrucciones, a Minitaur no se le notaba nada parecido:

<img class="tfs-figure tfs-light" src="/assets/posts/centaur/es/stays-light.png" width="760" alt="Con qué frecuencia se vuelve a tomar la misma alfombra al día siguiente, según el premio y el tipo de vuelo. En las 24 personas el patrón se cruza, como corresponde al aprendizaje basado en un modelo, y el índice es +0,67. En los modelos no se cruza: Minitaur, +0,02; Minitaur sin instrucciones, −0,03; Llama 3.1 8B, +0,02" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/centaur/es/stays-dark.png" width="760" alt="Con qué frecuencia se vuelve a tomar la misma alfombra al día siguiente, según el premio y el tipo de vuelo. En las 24 personas el patrón se cruza, como corresponde al aprendizaje basado en un modelo, y el índice es +0,67. En los modelos no se cruza: Minitaur, +0,02; Minitaur sin instrucciones, −0,03; Llama 3.1 8B, +0,02" loading="lazy">

<p class="takeaway" markdown="1">El índice de Minitaur fue +0,02, con un intervalo que incluye el cero, frente a +0,67 de las personas.</p>

Repetía un poco más las alfombras premiadas, un hábito débil, de los que no necesitan modelo, y sin las instrucciones jugaba igual. En monedas por día quedó casi empatado con las personas, 0,51 frente a 0,52, pero esta versión de la tarea paga poco por entenderla: la Llama sin ajustar, que apenas hacía caso de los premios, juntó 0,49.

Aquí el que juega es Minitaur, el pequeño. En el artículo pusieron al Centaur de 70B a jugar a una versión de la tarea con naves espaciales y describieron «trayectorias en las que el aprendizaje prescinde por completo del modelo, otras en las que se basa por completo en él y mezclas de ambas». De Minitaur avisan que «generaliza con menos solidez».

Lo que enseña la prueba es la distancia entre predecir y jugar que describían Namazova y sus colegas. Con el historial delante, el modelo predice cada decisión de estas 24 personas mejor que el modelo de los manuales. Con las instrucciones y nada más, juega de una manera que se parece a la de muy pocas de ellas.

## Predecir no es explicar
{: id="prediction-is-not-explanation"}

Nada de esto hace inútil a Centaur. Pero es algo distinto de lo que pedía Newell, y los estadísticos le pusieron nombre a esa diferencia hace un cuarto de siglo.

En 2001 Leo Breiman describió «dos culturas». Una supone que los datos los genera un modelo estocástico dado. La otra usa modelos algorítmicos y trata como desconocido el mecanismo del que salen los datos; en ella «el objetivo es la información exacta, y no la interpretabilidad»<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Breiman, L. (2001). Statistical modeling: the two cultures. Statistical Science, 16(3), 199–231.">15</a>]</sup>. Con Centaur, la cultura algorítmica llega a la psicología.

La psicología ya había visto esta jugada, y había salido bien. En 2021 Joshua Peterson, Thomas Griffiths y sus colegas reunieron lo que eligió la gente en casi 10 000 apuestas y vieron que una red neuronal sin restricciones lo predecía mejor que cualquiera de las teorías clásicas.

No se conformaron, porque esa red «ayuda poco a comprender la psicología». Con ella buscaron dónde fallaban las teorías y armaron una mezcla de teorías que predecía mejor que cualquiera de las clásicas por separado y que todavía se podía leer<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Peterson, J. C., Bourgin, D. D., Agrawal, M., Reichman, D., &amp; Griffiths, T. L. (2021). Using large-scale experiments and machine learning to discover theories of human decision-making. Science, 372(6547), 1209–1214.">16</a>]</sup>.

Griffiths y Peterson figuran los dos entre los autores de Centaur, y el artículo termina con una versión en pequeño de la misma jugada, en la que el modelo sirve para afinar una descripción interpretable de cómo combina la gente las valoraciones de los expertos.

El riesgo está en saltarse ese paso. Molly Crockett y Lisa Messeri se fijan en qué tareas imitan estos modelos a las personas. Son descontextualizadas, artificiales, anónimas y sin cuerpo (en inglés las iniciales forman DEAD, «muerto»). Que ahí salgan airosos, sostienen, «dice más de las limitaciones de las tareas que de las capacidades de los LLM», y fiarse de ellos puede crear la ilusión de que los resultados se pueden generalizar<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Crockett, M. J., &amp; Messeri, L. (2026). AI surrogates and illusions of generalizability in cognitive science. Trends in Cognitive Sciences, 30(3), 203–215.">17</a>]</sup>.

## El siguiente paso de los autores
{: id="the-authors-next-step"}

Binz y Schulz parecen haber llegado a una conclusión semejante. En mayo de 2026 publicaron Psych-201, con 208 021 participantes y 25,9 millones de respuestas<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Binz, M., et al. (2026a). Post-training makes large language models less human-like. arXiv:2605.07632.">18</a>]</sup>.

En octubre de 2026 presentaron CORE, siglas de «COntextual Retrieval and Encoding», recuperación y codificación contextuales. Es «una jerarquía de memorias episódicas en las que se escriben los errores de predicción y cuya codificación, recuperación y olvido dependen del contexto». Tiene 452 608 parámetros.

Ajustado a 137 experimentos, predice las decisiones reservadas para la prueba mejor que Centaur en 47 de 62 estudios, y cuando lo pusieron a simular reprodujo 50 de los 67 efectos de los artículos originales<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Binz, M., &amp; Schulz, E. (2026). A small cognitive core explains human behavior at scale. arXiv:2610.13603.">19</a>]</sup>. Es un preprint, tiene dos semanas cuando escribo esto y nadie lo ha replicado todavía.

Los autores lo presentan con modestia, como «un paso intermedio entre los modelos cognitivos clásicos y los sistemas de caja negra». Es decir, un modelo que se compromete con algo: memorias, errores de predicción, olvido. Puede equivocarse de una manera concreta, y lo construyeron con ayuda de otro que no puede.

Visto así, Centaur cumplió lo que Newell pedía en su tercera salida, un solo sistema que recibe las instrucciones de todas las tareas, y mostró por qué pedir eso era poco.

Un sistema puede recibir las instrucciones y predecir la siguiente tecla mejor que cualquier teoría y, aun así, no jugar como juegan las personas a las que predice. Newell quería que las predicciones las hiciera la teoría. Centaur las hace, y nadie, ni el propio modelo, sabe decir por qué.

## Fuentes
{: id="references"}

1. {:#ref-1} Newell, A. (1973). [You can't play 20 questions with nature and win: projective comments on the papers of this symposium](https://doi.org/10.1016/B978-0-12-170150-5.50012-3). In W. G. Chase (Ed.), *Visual Information Processing* (pp. 283–308). Academic Press. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Binz, M., Akata, E., Bethge, M., et al. (2025). [A foundation model to predict and capture human cognition](https://doi.org/10.1038/s41586-025-09215-4). *Nature*, 644, 1002–1009. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Newell, A. (1992). [Précis of Unified theories of cognition](https://doi.org/10.1017/S0140525X00069478). *Behavioral and Brain Sciences*, 15(3), 425–437. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., & Qin, Y. (2004). [An integrated theory of the mind](https://doi.org/10.1037/0033-295X.111.4.1036). *Psychological Review*, 111(4), 1036–1060. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Orr, M. G., et al. (2025). [Not even wrong: on the limits of prediction as explanation in cognitive science](https://arxiv.org/abs/2510.03311). arXiv:2510.03311. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Binz, M., et al. (2024). [Centaur: a foundation model of human cognition](https://arxiv.org/abs/2410.20268). arXiv:2410.20268, versión 1. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Helmholtz Munich (2025). [AI that thinks like us – and could help explain how we think](https://www.helmholtz-munich.de/en/newsroom/news-all/artikel/ai-that-thinks-like-us-and-could-help-explain-how-we-think). Comunicado de prensa, 2 de julio de 2025. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Bowers, J. S., Puebla, G., Thorat, S., Tsetsos, K., & Ludwig, C. J. H. (2025). [Centaur: a model without a theory](https://osf.io/preprints/psyarxiv/v9w37). PsyArXiv; la versión 5 (2026) lleva otro título, "On the misuse of prediction in NeuroAI: a case study of Centaur". <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Xie, H., & Zhu, J.-Q. (2025). [Centaur may have learned a shortcut that explains away psychological tasks](https://doi.org/10.31234/osf.io/u7z4t_v2). PsyArXiv. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Liu, W., & Ding, N. (2025). [Can Centaur truly simulate human cognition? The fundamental limitation of instruction understanding](https://doi.org/10.1360/nso/20250053). *National Science Open*, 5(1), 20250053. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Namazova, S., Brondetta, A., Strittmatter, Y., Nassar, M. R., & Musslick, S. (2025). [Not yet AlphaFold for the mind: evaluating Centaur as a synthetic participant](https://arxiv.org/abs/2508.07887). arXiv:2508.07887. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Oh, N., & Gobet, F. (2026). [Small foundation models of human cognition and behaviour](https://arxiv.org/abs/2608.05224). *COLM 2026*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Feher da Silva, C., & Hare, T. A. (2020). [Humans primarily use model-based inference in the two-stage task](https://doi.org/10.1038/s41562-020-0905-y). *Nature Human Behaviour*, 4, 1053–1066. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Jansen, R. A., Rafferty, A. N., & Griffiths, T. L. (2021). [A rational model of the Dunning–Kruger effect supports insensitivity to evidence in low performers](https://doi.org/10.1038/s41562-021-01057-0). *Nature Human Behaviour*, 5, 756–763. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Breiman, L. (2001). [Statistical modeling: the two cultures](https://doi.org/10.1214/ss/1009213726). *Statistical Science*, 16(3), 199–231. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Peterson, J. C., Bourgin, D. D., Agrawal, M., Reichman, D., & Griffiths, T. L. (2021). [Using large-scale experiments and machine learning to discover theories of human decision-making](https://doi.org/10.1126/science.abe2629). *Science*, 372(6547), 1209–1214. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Crockett, M. J., & Messeri, L. (2026). [AI surrogates and illusions of generalizability in cognitive science](https://doi.org/10.1016/j.tics.2025.09.012). *Trends in Cognitive Sciences*, 30(3), 203–215. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Binz, M., et al. (2026a). [Post-training makes large language models less human-like](https://arxiv.org/abs/2605.07632). arXiv:2605.07632. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Binz, M., & Schulz, E. (2026). [A small cognitive core explains human behavior at scale](https://arxiv.org/abs/2610.13603). arXiv:2610.13603. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

El código del experimento, del análisis y de las figuras está en [articles/centaur](https://github.com/mlsamurai/articles/tree/main/centaur).

{% endraw %}
