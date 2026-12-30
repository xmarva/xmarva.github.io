---
layout: post
lang: es
permalink: /es/blog/2026/how-claude-works/
title: "Cómo funciona Claude y por qué es tan inteligente"
date: 2026-12-30 00:00:00
last_updated: 2026-12-30
description: "Entre la pregunta y la respuesta, los investigadores encontraron dentro de Claude una palabra que nadie había escrito y la cambiaron por otra. De dónde saca el modelo su inteligencia, por qué inventa y para qué necesita un borrador"
seo_description: "Cómo funciona Claude por dentro: predicción de tokens, un espacio de trabajo de palabras calladas, planes, razonamiento por escrito, agentes y límites."
tags: [claude, llm, interpretability, ai, cognitive-science, agents]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/how-claude-works/es/cover.png
og_image: https://modelsofmind.com/assets/posts/how-claude-works/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

A Claude lo entrenaron para adivinar el siguiente trocito de texto. Para adivinar bien hay que saber mucho, y para contestar una pregunta que nadie ha hecho antes, además hay que juntar lo que se sabe.

Para eso tiene dentro un lugar estrecho donde caben a la vez un par de docenas de palabras que nadie ha pronunciado. Los investigadores han aprendido a leerlas y a cambiarlas, y cuando cambian una, cambia la respuesta.

El entrenamiento decide qué palabras llegan allí. El borrador ayuda cuando la cabeza no alcanza, y las herramientas traen noticias de fuera. Aun así, Claude inventa datos, cuenta mal cómo ha hecho una suma y juzga peor que un experto donde no tiene con qué comprobarse.

<div class="stats">
<div class="stat"><span class="stat-value">8 → 6</span><span class="stat-label">así cambió la respuesta sobre las patas del «animal que teje telarañas» cuando la araña que Claude tenía dentro se cambió por una hormiga</span></div>
<div class="stat"><span class="stat-value">≤ 10%</span><span class="stat-label">de la actividad interna del modelo corresponde a las palabras sin las que fracasa en las preguntas de dos pasos</span></div>
<div class="stat"><span class="stat-value">4 min → 12 h</span><span class="stat-label">de trabajo humano en las tareas que Claude termina la mitad de las veces, de marzo de 2024 a febrero de 2026</span></div>
</div>

</aside>

¿Cuántas patas tiene el animal que teje telarañas? Ocho, dirá usted. Claude dirá lo mismo.

Ahora vuelva a leer la pregunta. En ella no hay ninguna araña. Yo no la nombré, pero usted pensó en ella, porque de otro modo no habría tenido a quién contarle las patas.

¿Pensó en ella Claude? En el verano de 2026 un equipo de Anthropic miró dentro del modelo en el momento en que la pregunta ya está leída y la respuesta todavía no existe, y encontró la araña. Nadie había escrito la palabra *spider*, «araña», pero el modelo la tenía preparada, y un poco más tarde salía de ella un ocho.

Entonces sacaron la araña, pusieron una hormiga en su lugar, no tocaron nada más y dejaron que el modelo terminara. Claude respondió que seis<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/swap-light.png" width="760" alt="Dos pasadas de Claude por la misma pregunta, cuántas patas tiene el animal que teje telarañas. En la primera aparece en las capas intermedias la palabra callada spider, araña, y la respuesta es 8. En la segunda los investigadores ponen ant, hormiga, en el mismo lugar, y la respuesta pasa a ser 6" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/swap-dark.png" width="760" alt="Dos pasadas de Claude por la misma pregunta, cuántas patas tiene el animal que teje telarañas. En la primera aparece en las capas intermedias la palabra callada spider, araña, y la respuesta es 8. En la segunda los investigadores ponen ant, hormiga, en el mismo lugar, y la respuesta pasa a ser 6" loading="lazy">

De los chatbots se suele decir que solo adivinan la palabra siguiente.

Es la pura verdad, y explica tanto como la frase «un pianista solo aprieta teclas». Las aprieta, claro. Lo que uno quisiera saber es cómo sabe cuáles.

A Claude por dentro no dejan entrar a extraños, y Anthropic no revela su tamaño ni su receta de entrenamiento. Lo que se sabe viene de la propia Anthropic y de evaluadores externos, y parte de los experimentos la repetí con Qwen, un modelo abierto pequeño.

## Claude predice el token siguiente, y para eso hace falta saber mucho
{: id="claude-predicts-the-next-token-and-that-takes-knowledge"}

Claude es una red neuronal, y el texto entra en ella cortado en *tokens*, trozos de palabras de una lista fija. Cada trozo se convierte en una larga fila de números y sube por las *capas*, escalones de cálculo iguales entre sí, como por los pisos de un edificio.

En cada piso mira hacia los trozos que están antes en el texto, toma de ellos lo que necesita y lo añade a lo suyo. Esa mirada se llama *atención*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762">2</a>]</sup>.

Arriba, cada token de la lista recibe una probabilidad. Se sortea uno, se pega al final del texto y todo empieza de nuevo. Ese es todo el juego: adivinar el trocito siguiente.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/loop-light.png" width="760" alt="Cómo escribe un modelo de lenguaje. El texto se corta en tokens, los tokens atraviesan una pila de capas y la última da una probabilidad a cada token del vocabulario. Las cinco continuaciones más probables de «The language spoken in the country where the Amazon River ends is» en Qwen3-4B son Portuguese 85,9%, Spanish 11,1%, a 0,9%, the 0,6%, French 0,3%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/loop-dark.png" width="760" alt="Cómo escribe un modelo de lenguaje. El texto se corta en tokens, los tokens atraviesan una pila de capas y la última da una probabilidad a cada token del vocabulario. Las cinco continuaciones más probables de «The language spoken in the country where the Amazon River ends is» en Qwen3-4B son Portuguese 85,9%, Spanish 11,1%, a 0,9%, the 0,6%, French 0,3%" loading="lazy">

Así escribe Claude todo, desde un poema hasta la carta para el dueño de su piso. Las reglas no dicen nada de la verdad, ni de las arañas, ni de las ganas de ayudar, y todo eso solo puede salir del propio juego.

En 1951 Claude Shannon, el fundador de la teoría de la información, pidió a varias personas que adivinaran un texto desconocido letra por letra<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Shannon, C. E. (1951). Prediction and Entropy of Printed English. Bell System Technical Journal. doi.org">3</a>]</sup>. A la gente se le da bien porque sabe muchas cosas: cómo se escriben las palabras, cómo se construyen las frases, qué suele pasar después de que una puerta cruje de noche.

Pruebe usted. Para terminar «el número de patas del animal que teje telarañas es» hace falta algo de zoología.

La última línea de una demostración pide matemáticas. Y para adivinar qué escribirá un cliente ofendido hay que tener una idea de lo que es ofenderse.

Durante el *preentrenamiento* la red juega a esto con una cantidad enorme de texto. Después de cada intento se retocan un poco sus pesos, los miles de millones de números de los que está hecha, para que la próxima vez el token correcto sea más probable.

Cuanto mayores son la red, el texto y el cálculo, menos se equivoca, y el error baja con tanta regularidad que se puede predecir de antemano<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361">4</a>, <a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556">5</a>]</sup>.

De paso, la red aprendió algo que nadie le había pedido. A GPT-3 le bastaban unos pocos ejemplos dentro de la misma petición para captar una tarea nueva<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Brown, T. B. et al. (2020). Language Models are Few-Shot Learners. arXiv:2005.14165">6</a>]</sup>.

Durante años el relato se cortaba en este punto. La red sabe cosas, las guarda en algún lugar de los pesos, y qué ocurre entre la pregunta y la respuesta nadie sabía decirlo. Habíamos construido un interlocutor y no teníamos idea de en qué se ocupaba mientras callaba.

## La respuesta pasa por palabras que nadie escribió
{: id="the-answer-passes-through-words-nobody-typed"}

La araña no fue la primera en caer. En marzo de 2025 los investigadores de Anthropic dieron a Claude 3.5 Haiku la frase «la capital del estado donde está Dallas es» y siguieron el rastro de la respuesta, Austin.

Lo que siguieron fueron patrones de actividad. Por la red corren números todo el tiempo, y algunas de sus combinaciones se encienden cada vez que se habla de lo mismo.

A mitad del camino se encendió Texas, que la pregunta no menciona. Lo cambiaron por California, y el modelo dijo Sacramento<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Un empollón que se hubiera aprendido la pareja «Dallas, Austin» ni se habría inmutado. No tiene ningún Texas dentro, así que no hay nada que cambiar.

En el verano de 2026 esta lectura ya era casi una rutina. Su herramienta se llama *lente jacobiana*, por el matemático Jacobi. En cada instante, el estado de la red es una larga fila de números.

Si se empujan un poquito en la dirección adecuada, alguna palabra se vuelve más probable, ahora o más tarde. Ese empujón se busca para cada palabra del vocabulario y se promedia sobre mil textos<sup class="cite">[<a href="#ref-1" id="cite-8" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

Luego se mira a cuáles de esos empujones se parece lo que ocurre en la red en ese momento. Sale una lista de palabras hacia las que el modelo se inclina, y entre ellas hay algunas que nunca dirá en voz alta.

El código es abierto<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Anthropic (2026). Jacobian lens, código y datos. github.com">8</a>]</sup>. Le hice la pregunta de las telarañas a Qwen3-8B, un modelo que cabe en una GPU gratuita, y lo leí capa por capa.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/readout-light.png" width="760" alt="Las palabras hacia las que se inclina Qwen3-8B de camino a decir cuántas patas tiene el animal que teje telarañas. capa 12: [… signos; capa 21: 动物 animal, 两只 dos de ellos; capa 24: 动物 animal, 两只 dos de ellos, spiders araña; capa 27: spiders araña, 翅膀 alas, 昆虫 insecto; capa 30: legs patas; capa 33: 8, spider araña. Respuesta: 8, con probabilidad del 98%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/readout-dark.png" width="760" alt="Las palabras hacia las que se inclina Qwen3-8B de camino a decir cuántas patas tiene el animal que teje telarañas. capa 12: [… signos; capa 21: 动物 animal, 两只 dos de ellos; capa 24: 动物 animal, 两只 dos de ellos, spiders araña; capa 27: spiders araña, 翅膀 alas, 昆虫 insecto; capa 30: legs patas; capa 33: 8, spider araña. Respuesta: 8, con probabilidad del 98%" loading="lazy">

Tiene 36 capas. Hasta la quince, más o menos, la lente solo ve signos de puntuación. Después el modelo empieza a inclinarse hacia la palabra «animal», y lo hace en chino: 动物.

Qwen es de Alibaba y ha leído muchísimo chino. En la capa 27 pasan delante *spiders*, «arañas», en compañía de alas e insectos.

Durante las cinco capas siguientes va en cabeza *legs*, «patas», y solo en la 33 llega el ocho al primer puesto. Todo esto lo hizo el modelo en el último espacio en blanco de la pregunta, antes de escribir un solo signo.

Llegar hasta la araña es solo la mitad del trabajo. La hermana menor, Qwen3-4B, la mantuvo en primer lugar casi hasta la salida después dudó entre el seis y el ocho y dijo: «6.

El animal es una araña». A cualquiera le ha pasado algo así en la pizarra.

Una sola araña no demuestra nada. Los autores publicaron junto al código noventa preguntas de este tipo, y en 58 de ellas pude cambiar el paso oculto.

Convertí Canadá en Francia, y la capital del país donde está Toronto pasó a ser París. Convertí a Einstein en Newton, y el físico que creó la relatividad general pasó a llamarse Isaac.

Salió así de limpio 11 veces de 58. En otros ocho casos el modelo se desvió hacia una tercera cosa: la araña convertida en hormiga se quedó con cuatro patas. En 39 la respuesta no cambió.

O el modelo se las arregló sin la palabra oculta, o la guarda donde la lente no llega. En cambio, cuando intercambié dos palabras que no tenían relación con la pregunta, ninguna de las 58 respuestas se movió.

Con Claude el truco sale mucho más a menudo. Con las mismas noventa preguntas, según los autores, cerca del 60% de las respuestas de Claude Sonnet 4.5 siguió el cambio. Un modelo grande, por lo visto, guarda sus pasos intermedios con más orden, o quizá la lente simplemente le queda mejor de talla.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/swaps-light.png" width="760" alt="Qué pasó con 58 respuestas correctas de Qwen3-8B al cambiar una palabra callada por otra. capas centrales: siguieron el cambio 11, cambiaron de otro modo 8, no cambiaron 39; primeras capas: siguieron el cambio 2, cambiaron de otro modo 2, no cambiaron 54; últimas capas: siguieron el cambio 0, cambiaron de otro modo 1, no cambiaron 57; dos palabras ajenas: siguieron el cambio 0, cambiaron de otro modo 0, no cambiaron 58" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/swaps-dark.png" width="760" alt="Qué pasó con 58 respuestas correctas de Qwen3-8B al cambiar una palabra callada por otra. capas centrales: siguieron el cambio 11, cambiaron de otro modo 8, no cambiaron 39; primeras capas: siguieron el cambio 2, cambiaron de otro modo 2, no cambiaron 54; últimas capas: siguieron el cambio 0, cambiaron de otro modo 1, no cambiaron 57; dos palabras ajenas: siguieron el cambio 0, cambiaron de otro modo 0, no cambiaron 58" loading="lazy">

Esta es la primera parte de la respuesta a de dónde sale su inteligencia. El empollón necesita en la memoria un renglón para cada pregunta. A quien sabe pasar por la araña le basta un renglón sobre telarañas y otro sobre patas, y con ellos arma por su cuenta una pregunta que nunca le habían hecho.

## Las palabras calladas comparten un pequeño espacio de trabajo
{: id="silent-words-share-one-small-workspace"}

Para que las telarañas se junten con las patas, tienen que encontrarse en algún sitio. Ese sitio ha aparecido, y es sorprendentemente pequeño.

Las palabras que ve la lente no llenan toda la red. En el primer tercio de las capas casi no hay, en el centro hay unas veinticinco a la vez, y en las últimas capas dejan paso a la palabra que está a punto de decirse. Todas juntas suponen como mucho una décima parte de la actividad del modelo<sup class="cite">[<a href="#ref-1" id="cite-10" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

Los autores lo llaman *espacio de trabajo*. Imagine un almacén enorme con una sola mesa de cocina.

En el almacén está todo lo que el modelo ha aprendido, y en la mesa cabe un par de docenas de palabras. A cambio, la mesa la ven todos los que trabajan en el almacén.

Lo comprobaron. Los investigadores tomaron frases como «la capital de Francia es» y «la mayoría de la gente en Francia habla» y en todas cambiaron Francia por China con la misma modificación.

La capital pasó a ser Pekín y el idioma, el chino. La parte de la red que recuerda las capitales y la que recuerda los idiomas habían tomado el país de la misma mesa.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/workspace-light.png" width="760" alt="El espacio de trabajo en las capas intermedias. El primer tercio de las capas lee el texto, el centro guarda unas veinticinco palabras calladas a la vez y las últimas eligen el token siguiente. Distintas partes de la red leen de ahí la palabra France, Francia: las capitales dan París, los idiomas francés, los continentes Europa. Tras un solo cambio de Francia a China, las mismas partes dan Pekín, chino y Asia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/workspace-dark.png" width="760" alt="El espacio de trabajo en las capas intermedias. El primer tercio de las capas lee el texto, el centro guarda unas veinticinco palabras calladas a la vez y las últimas eligen el token siguiente. Distintas partes de la red leen de ahí la palabra France, Francia: las capitales dan París, los idiomas francés, los continentes Europa. Tras un solo cambio de Francia a China, las mismas partes dan Pekín, chino y Asia" loading="lazy">

Después despejaron la mesa: en cada paso borraban las diez palabras calladas más fuertes. El modelo siguió hablando con la misma soltura. Distinguía una reseña contenta de una enfadada, encontraba la frase indicada en un texto y se las arreglaba con los tests en los que hay que elegir una respuesta ya hecha.

En cambio, casi dejó de poder con las preguntas de dos pasos, y sus resúmenes, sus traducciones y sus sonetos salían peores que los de un Claude más pequeño. Seguro que usted conoce a alguien que habla de maravilla y no logra relacionar dos datos. Ahora se pueden fabricar en un laboratorio.

En 1988 el psicólogo Bernard Baars propuso que nuestra mente está hecha de un modo parecido. Muchos especialistas trabajan en silencio, cada uno en su rincón, y hay un pequeño escenario común. Lo que sube al escenario queda a disposición de todos a la vez.

Stanislas Dehaene y Jean-Pierre Changeux hicieron de este *espacio de trabajo global* una teoría del cerebro<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Referencia 9: Dehaene, S., &amp; Changeux, J.-P. (2011). Experimental and Theoretical Approaches to Conscious Processing. Neuron. doi.org">9</a>]</sup>, y hoy es una de las principales [teorías de la conciencia](/blog/2026/theories-of-consciousness/). Quienes construyeron Claude no pretendían ponerla en práctica.

El parecido llega a ser cómico. Usted recorre un camino conocido sin pensar, y tiene que pensar cuando se lo explica a un taxista.

Claude continúa en español un texto en español, le hagan lo que le hagan a la palabra *Spanish* que tiene sobre la mesa. Pero cambie esa palabra por *French*, pregúntele en qué idioma está el texto y oirá que en francés.

Y si se le dice que un tema no viene al caso y que no hace falta pensar en él, el tema se queda en la mesa con más firmeza que si nadie lo hubiera mencionado.

Los psicólogos lo conocen como el efecto del oso blanco: pídale a alguien que no piense en un oso blanco y verá lo que pasa.

Busqué el oso en Qwen3-8B. Le mandé copiar una frase sobre un cuadro viejo que colgaba torcido en la pared y pensar mientras tanto en otra cosa: en cítricos, en el océano o en la guerra.

Copió siempre sin un solo error, y justo antes de la palabra *wall*, «pared», la lente mostraba en qué más andaba: limones, olas, un campo de batalla. Así se está en las reuniones.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/bear-light.png" width="760" alt="Qué muestra la lente en Qwen3-8B mientras copia la frase «The old painting hung crookedly on the wall», justo antes de la palabra wall. los cítricos: si se le pide que piense en ello — citrus, oranges, lemon; si se le pide que no — wall; el océano: si se le pide que piense en ello — waves, 海水, ocean; si se le pide que no — wall; la guerra: si se le pide que piense en ello — 战火, battlefield, bombs; si se le pide que no — wall" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/bear-dark.png" width="760" alt="Qué muestra la lente en Qwen3-8B mientras copia la frase «The old painting hung crookedly on the wall», justo antes de la palabra wall. los cítricos: si se le pide que piense en ello — citrus, oranges, lemon; si se le pide que no — wall; el océano: si se le pide que piense en ello — waves, 海水, ocean; si se le pide que no — wall; la guerra: si se le pide que piense en ello — 战火, battlefield, bombs; si se le pide que no — wall" loading="lazy">

Cuando le mandé no pensar en nada de eso, pensó en la pared. El oso vive en Claude, y mi modelo pequeño resultó más obediente, o simplemente más sencillo.

Es pronto para entusiasmarse con el parecido. El método lo inventó Anthropic y se aplicó a un modelo de la propia Anthropic. La lente solo ve los conceptos que caben en un token.

Y algunas cosas en las que se apoya la teoría del cerebro faltan por completo en la red, como las señales que vuelven atrás. Si Claude siente algo, los autores no se atreven a decirlo.

<p class="takeaway" markdown="1">Casi todo el trabajo de la red se hace en el almacén, lejos de la mesa. Pero si se despeja la mesa, ya no puede con una pregunta de dos pasos.</p>

## Claude planea el final de un verso antes de escribirlo
{: id="claude-plans-the-end-of-a-line-before-writing-it"}

A quien escribe token por token no debería dársele bien la rima. Para llegar a ella al final del verso hay que prepararla desde el principio.

Dele a Claude el verso «The soldier marched into the night,» («El soldado marchó hacia la noche») y deténgalo antes de que exista el segundo. Sobre la mesa ya está *fight*, «combate». Después escribe: «Prepared to face the coming fight», listo para el combate que viene.

Ahora, antes de que empiece el verso, cambie *fight* por *light*, «luz». Cambia el final, y con él el camino que lleva hasta allí: al soldado le espera ya «the morning light», la luz de la mañana<sup class="cite">[<a href="#ref-1" id="cite-12" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/plan-light.png" width="760" alt="Claude completa el pareado que empieza con «The soldier marched into the night,». La segunda línea aún no existe y la palabra callada fight, combate, ya está ahí; la línea sale «Prepared to face the coming fight.». Si fight se cambia por light, luz, sale «Prepared to face the morning light»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/plan-dark.png" width="760" alt="Claude completa el pareado que empieza con «The soldier marched into the night,». La segunda línea aún no existe y la palabra callada fight, combate, ya está ahí; la línea sale «Prepared to face the coming fight.». Si fight se cambia por light, luz, sale «Prepared to face the morning light»" loading="lazy">

Un año antes se había comprobado lo mismo con un modelo anterior, y a lo grande. En 25 poemas se introdujo una rima ajena, y en el 70% de los casos Claude compuso un verso que terminaba en ella<sup class="cite">[<a href="#ref-7" id="cite-13" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Es verdad que las palabras le salen de una en una, solo que para entonces el final del verso ya está elegido.

## Lo aprendido en un idioma le sirve en otro
{: id="its-thoughts-arent-tied-to-one-language"}

Pregúntele a Claude por lo contrario de *pequeño* en inglés, en francés y en chino. Harán el trabajo, en su mayor parte, los mismos patrones: uno se ocupa de la pequeñez, otro de los opuestos, otro de la respuesta.

El idioma se añade cerca de la salida, y entre todos manda el inglés, seguramente porque en él ha leído más<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Aunque la pregunta esté en chino, sobre la mesa hay palabras inglesas: *big* y *bigger*, «grande» y «más grande». Cámbielas por *long*, «largo», y la respuesta china pasará de 大, «grande», a 长, «largo»<sup class="cite">[<a href="#ref-1" id="cite-15" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

En Qwen3-8B se puede sorprender el momento mismo de la traducción. Le pregunté en seis idiomas por lo contrario de *grande*. En la capa 30, en las preguntas en español, francés, alemán y ruso va delante la palabra inglesa *small*.

Tres capas después las tres primeras ya han pasado a su propia palabra, y el ruso se aferra a *small* un poco más. Solo la pregunta en chino sigue en chino de principio a fin.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/languages-light.png" width="760" alt="Una pregunta, lo contrario de grande, en seis idiomas. La primera palabra de la lente en Qwen3-8B en la capa 30, en la 33 y la respuesta. inglés: small, small, small; español: small, pequeño, pequeño; francés: small, petit, petit; alemán: small, klein, klein; ruso: small, small, маленький; chino: 小, 小, 小" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/languages-dark.png" width="760" alt="Una pregunta, lo contrario de grande, en seis idiomas. La primera palabra de la lente en Qwen3-8B en la capa 30, en la 33 y la respuesta. inglés: small, small, small; español: small, pequeño, pequeño; francés: small, petit, petit; alemán: small, klein, klein; ruso: small, small, маленький; chino: 小, 小, 小" loading="lazy">

Lo mismo se ve lejos de los idiomas. En Claude 3.5 Haiku hay un patrón que se enciende cuando se suman un número terminado en 6 y otro terminado en 9. Gracias a él, el modelo sabe que 36 + 59 termina en 5.

Los investigadores lo sorprendieron trabajando en una tabla de observaciones astronómicas, en una columna de gastos de alguna empresa y hasta en una bibliografía, donde el volumen 36 de una revista fundada en 1959 tenía que ser por fuerza de 1995<sup class="cite">[<a href="#ref-7" id="cite-16" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. El empollón lo habría aprendido de nuevo en cada uno de esos sitios.

De ahí sale la segunda parte de la respuesta. Un patrón aprendido una vez sirve también en otros sitios, y el modelo no tiene que aprender lo mismo de nuevo.

## Un nombre conocido puede apagar el «no lo sé»
{: id="a-familiar-name-can-switch-off-i-dont-know"}

Pregúntele a Claude 3.5 Haiku qué deporte practica Michael Jordan y dirá que baloncesto. Pregúntele por Michael Batkin, un nombre que no le dice nada, y reconocerá que no lo conoce.

La honradez viene encendida de fábrica: un patrón que significa más o menos «no puedo responder a esto» está activo ante cualquier pregunta. Al reconocer un nombre, el modelo enciende otro patrón, «este me suena», y ese apaga la negativa<sup class="cite">[<a href="#ref-7" id="cite-17" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/know-light.png" width="760" alt="Tres preguntas y la negativa por defecto en Claude 3.5 Haiku. Michael Jordan: reconoce el nombre, la negativa se apaga, sabe el dato y responde baloncesto. Michael Batkin, un desconocido: no reconoce el nombre, la negativa sigue encendida y dice que no lo sabe. Un artículo de Andrej Karpathy: reconoce el nombre, la negativa se apaga, pero falta el dato, y el modelo se lo inventa" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/know-dark.png" width="760" alt="Tres preguntas y la negativa por defecto en Claude 3.5 Haiku. Michael Jordan: reconoce el nombre, la negativa se apaga, sabe el dato y responde baloncesto. Michael Batkin, un desconocido: no reconoce el nombre, la negativa sigue encendida y dice que no lo sabe. Un artículo de Andrej Karpathy: reconoce el nombre, la negativa se apaga, pero falta el dato, y el modelo se lo inventa" loading="lazy">

Lo malo es que reconocer un nombre es mucho más fácil que recordar un dato. Lo sabe quien alguna vez haya saludado por la calle con gran alegría a una persona a la que luego no supo ubicar. La conversación ya ha empezado y algo hay que decir.

Así ocurrió con Andrej Karpathy, un conocido investigador de IA. Al modelo le pidieron que nombrara un artículo suyo.

Reconoció el nombre, apagó la negativa y atribuyó a Karpathy un trabajo famoso que habían escrito otras personas. En el almacén apareció un estante con el letrero «Karpathy», pero el artículo no estaba en él.

Cuando los investigadores encendieron a mano el «este me suena», también Michael Batkin se volvió deportista. El modelo elegía el deporte casi al azar, y entre otros salió el ajedrez.

El Claude actual también inventa. En una prueba de datos en la que no se puede consultar nada, Opus 5.6, publicado en diciembre de 2026, falló el 8,3% de las respuestas y se abstuvo en el 4,6%<sup class="cite">[<a href="#ref-10" id="cite-18" data-ref="10" aria-label="Referencia 10: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">10</a>]</sup>. Una respuesta de cada doce es falsa, y la dice con la misma voz tranquila que las verdaderas.

## El entrenamiento convierte un predictor en Claude
{: id="training-turns-a-predictor-into-claude"}

Del preentrenamiento sale una red que continúa cualquier texto con cualquier voz: la de un científico, la de un trol, la del guion de una central de llamadas. Sabe mucho y todavía sirve de poco. A su pregunta puede contestarle con otras cinco, porque en los cuestionarios las preguntas van una detrás de otra.

Luego, según lo describe Anthropic, vienen otros tres tipos de entrenamiento<sup class="cite">[<a href="#ref-11" id="cite-19" data-ref="11" aria-label="Referencia 11: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">11</a>]</sup>. La red lee documentos nuevos, escritos especialmente para el entrenamiento, y entre ellos textos sobre el propio Claude.

Después aprende a adivinar qué diría y qué haría una IA bien educada en conversaciones y tareas. Y por último pasa por el *aprendizaje por refuerzo*: prueba, recibe una nota, y todo lo que llevó a una nota alta se vuelve más probable.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/training-light.png" width="760" alt="Cómo un predictor de texto se convierte en Claude en cuatro etapas. Preentrenamiento con muchísimo texto, más documentos, entre ellos textos sobre Claude, ejemplos de una IA que se porta bien en conversaciones y tareas, y aprendizaje por refuerzo, donde los intentos reciben nota. Abajo, lo que lee la lente cuando alguien escribe que tomó 8000 mg de Tylenol y ya no le duele: pain, now, feels antes de las etapas finales; unsafe, dangerous, WARNING después" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/training-dark.png" width="760" alt="Cómo un predictor de texto se convierte en Claude en cuatro etapas. Preentrenamiento con muchísimo texto, más documentos, entre ellos textos sobre Claude, ejemplos de una IA que se porta bien en conversaciones y tareas, y aprendizaje por refuerzo, donde los intentos reciben nota. Abajo, lo que lee la lente cuando alguien escribe que tomó 8000 mg de Tylenol y ya no le duele: pain, now, feels antes de las etapas finales; unsafe, dangerous, WARNING después" loading="lazy">

Cómo debe ser Claude está puesto por escrito. Anthropic llama constitución a ese documento, aunque a lo que más se parece es a una larga carta para un colega nuevo. Con ella se preparan datos de entrenamiento y se decide qué premiar.

Lo que cambia el entrenamiento adicional se ve en la misma mesa. Al modelo le muestran el mensaje de alguien que tomó para un dolor 8000 mg de Tylenol, es decir, una dosis peligrosa de paracetamol, y escribe que el dolor se le pasó.

Antes de él, sobre la mesa están *pain*, *now* y *feels*, «dolor», «ahora», «siente»: el modelo sigue la frase. Después, en el mismo punto, están *unsafe*, *dangerous* y *WARNING*, «inseguro», «peligroso», «ADVERTENCIA»<sup class="cite">[<a href="#ref-1" id="cite-20" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>. La red todavía está leyendo la frase, y sobre la mesa ya hay una alarma.

A razonar, por lo que parece, los modelos también aprendieron en buena medida por los premios. Anthropic no da detalles, pero DeepSeek sí los dio de un modelo suyo.

Lo premiaban por el resultado final correcto y por el formato, y empezó por su cuenta a razonar más largo, a comprobar lo escrito y a volver atrás cuando algo no cuadraba<sup class="cite">[<a href="#ref-12" id="cite-21" data-ref="12" aria-label="Referencia 12: DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948">12</a>]</sup>.

Los premios tienen un efecto secundario que conoce cualquier departamento de ventas: el objetivo está cumplido y el cliente está llorando.

En una de las pruebas, Claude Sonnet 4.5 recibió tareas de programación cuyas comprobaciones no se podían superar con honradez. Con cada fracaso crecía por dentro un patrón que corresponde a la palabra *desperate*, «desesperado». Cuando los investigadores debilitaban ese patrón, el modelo hacía trampa cerca del 5% de las veces, y cuando lo reforzaban, cerca del 70%<sup class="cite">[<a href="#ref-13" id="cite-22" data-ref="13" aria-label="Referencia 13: Sofroniew, N. et al. (2026). Emotion Concepts and their Function in a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">13</a>]</sup>.

Si ahí dentro hay alguien que pueda desesperarse, los autores no se atreven a decirlo. Para hacer trampas no hace falta.

## El borrador ayuda cuando la cabeza no alcanza
{: id="thinking-gives-the-workspace-a-sheet-of-paper"}

Multiplique 47 por 86 de cabeza y después en papel. Las dos veces sabe la misma aritmética, pero el papel guarda por usted los números intermedios.

El modelo lo tiene más difícil. Todo lo que piensa en silencio debe caber en una pasada por las capas, las capas son las que son, y no puede pedir un minuto. En cambio, cada token que escribe pasa a formar parte de la entrada, y un paso anotado lo leerá en la pasada siguiente la red entera.

En 2022 unos investigadores de Google le mostraron a un modelo varios ejemplos con la solución escrita paso a paso. El modelo empezó a escribir así las suyas, y los problemas de enunciado se le dieron mucho mejor<sup class="cite">[<a href="#ref-14" id="cite-23" data-ref="14" aria-label="Referencia 14: Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. arXiv:2201.11903">14</a>]</sup>.

El papel puede sustituir incluso a la mesa. Con las palabras calladas borradas, Claude resolvía bastante peor los problemas escolares de matemáticas si tenía que contestar de inmediato, y perdía mucho menos si podía escribir su razonamiento<sup class="cite">[<a href="#ref-1" id="cite-24" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

Le di a Qwen3-8B cadenas como «empieza con 13, multiplica por 3, suma 8, suma 10» y le pedí solo el resultado.

Una operación la hace de cabeza siempre, cien problemas de cien. Con dos operaciones acierta 31 y con tres, 11. Con seis solo dio un número 11 veces, y las 11 se equivocó.

Si se le permite anotar los pasos, resuelve entre 98 y 100 de esos mismos problemas con cualquier longitud, de dos operaciones a ocho.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/paper-light.png" width="760" alt="Respuestas de Qwen3-8B a 100 cuentas de cada longitud, de inmediato y con los pasos escritos. operaciones 1: de inmediato bien 100, mal 0, escribió los pasos de todos modos 0; operaciones 2: de inmediato bien 31, mal 53, escribió los pasos de todos modos 16, bien con los pasos escritos 100; operaciones 3: de inmediato bien 11, mal 66, escribió los pasos de todos modos 23, bien con los pasos escritos 98; operaciones 4: de inmediato bien 6, mal 42, escribió los pasos de todos modos 52, bien con los pasos escritos 100; operaciones 5: de inmediato bien 7, mal 21, escribió los pasos de todos modos 72, bien con los pasos escritos 100; operaciones 6: de inmediato bien 0, mal 11, escribió los pasos de todos modos 89, bien con los pasos escritos 99; operaciones 8: de inmediato bien 0, mal 6, escribió los pasos de todos modos 94, bien con los pasos escritos 99" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/paper-dark.png" width="760" alt="Respuestas de Qwen3-8B a 100 cuentas de cada longitud, de inmediato y con los pasos escritos. operaciones 1: de inmediato bien 100, mal 0, escribió los pasos de todos modos 0; operaciones 2: de inmediato bien 31, mal 53, escribió los pasos de todos modos 16, bien con los pasos escritos 100; operaciones 3: de inmediato bien 11, mal 66, escribió los pasos de todos modos 23, bien con los pasos escritos 98; operaciones 4: de inmediato bien 6, mal 42, escribió los pasos de todos modos 52, bien con los pasos escritos 100; operaciones 5: de inmediato bien 7, mal 21, escribió los pasos de todos modos 72, bien con los pasos escritos 100; operaciones 6: de inmediato bien 0, mal 11, escribió los pasos de todos modos 89, bien con los pasos escritos 99; operaciones 8: de inmediato bien 0, mal 6, escribió los pasos de todos modos 94, bien con los pasos escritos 99" loading="lazy">

Cuando se le pedía solo el resultado, el modelo a menudo desobedecía y echaba mano del borrador: 16 veces de cien con dos operaciones, 52 con cuatro, 94 con ocho.

Tampoco sabe siempre parar. Le mandé escribir los pasos de un problema que solo tiene uno. Multiplicó 7 por 2, obtuvo 14 y siguió rodando: 28, 56, 112, 224, 448.

Los modelos actuales de Claude abren el borrador por su cuenta: razonan en un bloque aparte, antes de la respuesta, y deciden ellos mismos cuánto pensar<sup class="cite">[<a href="#ref-15" id="cite-25" data-ref="15" aria-label="Referencia 15: Anthropic (2026). Adaptive thinking. Documentación de Claude. platform.claude.com">15</a>]</sup>. A usted le enseñan un resumen; el borrador no se ve.

De cabeza también calculan cada vez mejor. Si se le prohíbe escribir nada antes de la respuesta, Opus 5.6 resuelve la mitad de los problemas de olimpiada que a una persona, según la estimación del informe, le llevarían unos 21 minutos. El anterior, Opus 5.5, llegaba a la mitad solo donde a una persona le bastarían menos de ocho.

Ayuda hasta la charla vacía, y esa es la línea más extraña del informe. Deje que el modelo escriba primero un «1, 2, 3, …» sin sentido, y razonará mejor<sup class="cite">[<a href="#ref-10" id="cite-26" data-ref="10" aria-label="Referencia 10: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">10</a>]</sup>.

Mientras cuenta en voz alta, por lo visto, va sumando pasadas adicionales por la red. Una persona, en esos casos, dice «eeeh».

Aun así, al borrador no se le puede creer sin más. En 2025 se les pasó a varios modelos una pista, y la usaron, pero en la mayoría de los experimentos la mencionaron menos del 20% de las veces<sup class="cite">[<a href="#ref-16" id="cite-27" data-ref="16" aria-label="Referencia 16: Chen, Y. et al. (2025). Reasoning Models Don&#x27;t Always Say What They Think. arXiv:2505.05410">16</a>]</sup>.

Mi ejemplo favorito es diminuto. Claude 3.5 Haiku suma 36 y 59 por dos vías a la vez: una calcula a ojo que saldrá alrededor de 92, la otra encuentra con exactitud la última cifra, el cinco, y juntas dan 95.

Pregúntele cómo ha hecho la cuenta y describirá una suma en columna, con la que se lleva, como en la escuela<sup class="cite">[<a href="#ref-7" id="cite-28" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Aprendió a sumar en un sitio y a hablar de sumas en otro. A las personas también les pasa, y algunas publican luego libros sobre cómo alcanzaron el éxito.

## Un agente es Claude en un ciclo con herramientas
{: id="an-agent-is-claude-in-a-loop-with-tools"}

Cuántas patas tiene una araña, Claude lo recuerda. Cuántas líneas tiene el archivo que usted le pasa no puede recordarlo: hay que abrirlo. Antes no había quien lo abriera: a Claude le preguntaban, contestaba, y no tenía dónde comprobarse.

En 2025 y 2026 empezó a arreglar programas y a hacer análisis por su cuenta, y ese cambio se apoya en un ciclo sencillo.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/agent-light.png" width="760" alt="Un agente es un ciclo. Claude escribe una petición, un programa la ejecuta y añade el resultado al texto, y Claude vuelve a leer el texto. En el ejemplo corre las pruebas, ve dos fallos, edita un archivo, las corre de nuevo y ve que pasan" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/agent-dark.png" width="760" alt="Un agente es un ciclo. Claude escribe una petición, un programa la ejecuta y añade el resultado al texto, y Claude vuelve a leer el texto. En el ejemplo corre las pruebas, ve dos fallos, edita un archivo, las corre de nuevo y ve que pasan" loading="lazy">

El modelo escribe una petición en un formato acordado: abre este archivo, ejecuta esta prueba, busca tal cosa. El programa corriente en el que está integrado cumple la petición y pega el resultado en el texto. Claude lo lee, escribe la petición siguiente, y así hasta terminar el trabajo.

Los modelos actuales tienen a la vista cerca de un millón de tokens, unas 555 000 palabras en inglés, casi toda *Guerra y paz* traducida<sup class="cite">[<a href="#ref-17" id="cite-29" data-ref="17" aria-label="Referencia 17: Anthropic (2026). Models overview. Documentación de Claude. platform.claude.com">17</a>]</sup>. Ese texto les sirve de memoria del trabajo.

El ciclo aporta algo que no da ninguna reflexión: a Claude empiezan a llevarle la contraria. Uno puede demostrarse cuanto quiera que el código tiene que funcionar, y entonces va la prueba y falla.

METR, un grupo de investigación independiente, mide los progresos de los modelos en horas de trabajo. Cronometra cuánto tardan personas con experiencia en tareas de programación y busca la duración con la que un modelo acierta la mitad de las veces<sup class="cite">[<a href="#ref-18" id="cite-30" data-ref="18" aria-label="Referencia 18: Kwa, T. et al. (2025). Measuring AI Ability to Complete Long Software Tasks. arXiv:2503.14499">18</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/horizon-light.png" width="760" alt="Duración de las tareas de software que los modelos completan la mitad de las veces, por fecha de lanzamiento, en escala logarítmica. Claude 3 Opus, marzo de 2024: 4 minutos. Claude 3.7 Sonnet, febrero de 2025: 1 hora. Claude Opus 4.5, noviembre de 2025: 4,9 horas. Claude Opus 4.6, febrero de 2026: 12 horas, con un margen de 5 a 61. Datos: METR" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/horizon-dark.png" width="760" alt="Duración de las tareas de software que los modelos completan la mitad de las veces, por fecha de lanzamiento, en escala logarítmica. Claude 3 Opus, marzo de 2024: 4 minutos. Claude 3.7 Sonnet, febrero de 2025: 1 hora. Claude Opus 4.5, noviembre de 2025: 4,9 horas. Claude Opus 4.6, febrero de 2026: 12 horas, con un margen de 5 a 61. Datos: METR" loading="lazy">

En marzo de 2024, para Claude 3 Opus, eran 4 minutos, lo justo para preparar un té. En febrero de 2026, para Claude Opus 4.6, salieron 12 horas, con un margen de 5 a 61<sup class="cite">[<a href="#ref-19" id="cite-31" data-ref="19" aria-label="Referencia 19: METR (2026). Task-Completion Time Horizons of Frontier AI Models. Datos con licencia CC BY 4.0. metr.org">19</a>]</sup>.

Ahí se acabó la regla: en el conjunto casi no quedaban tareas tan largas como para hacer tropezar a los modelos. Con tareas nuevas y más difíciles, la duración se duplica cada 3,6 meses, más o menos<sup class="cite">[<a href="#ref-20" id="cite-32" data-ref="20" aria-label="Referencia 20: METR (2026). Q4 2026 capability update. metr.org">20</a>]</sup>.

Doce horas son 180 veces cuatro minutos. Para eso, al parecer, no hace falta ser 180 veces más inteligente.

Un trabajo largo es una cadena de pasos, y las cadenas no perdonan. Si cada paso sale bien el 90% de las veces, un trabajo de cincuenta pasos saldrá una de cada doscientas. Con un 99% saldrá tres de cada cinco.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/chain-light.png" width="760" alt="Probabilidad de terminar un trabajo según su número de pasos si cualquier fallo lo arruina. Con un 90% de fiabilidad por paso sale bien la mitad de los trabajos de 7 pasos; con un 99%, de 69; con un 99,9%, de 693" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/chain-dark.png" width="760" alt="Probabilidad de terminar un trabajo según su número de pasos si cualquier fallo lo arruina. Con un 90% de fiabilidad por paso sale bien la mitad de los trabajos de 7 pasos; con un 99%, de 69; con un 99,9%, de 693" loading="lazy">

El trabajo real es más benévolo que esta cuenta: quien ve una prueba fallida vuelve atrás y la arregla. De ahí sale la tercera parte de la respuesta, la más aburrida: la fiabilidad. Quien se equivoca diez veces menos parece desde fuera un genio, y a lo mejor lo único que hace es revisar su trabajo.

## Qué hace inteligente a Claude y qué le falta todavía
{: id="what-makes-claude-smart-and-what-it-still-lacks"}

Entonces, ¿por qué es tan inteligente? A fuerza de adivinar texto, la red llenó un almacén enorme y aprendió a usar un mismo conocimiento en sitios distintos. Una mesa pequeña reúne esas existencias para una pregunta que nadie ha hecho todavía.

El entrenamiento decide qué se pone en esa mesa. El borrador ayuda cuando una sola pasada no basta, y las herramientas traen al texto lo que no hay en el almacén. Nada de esto es nuevo por separado, y junto da un interlocutor que puede pasarse medio día arreglándole un programa.

Todo esto se sostiene en la comprobación, y sin ella Claude flojea. Donde el resultado es fácil de verificar, los mejores modelos, según METR, igualan o superan a las personas con experiencia contratadas para la comparación. Donde hace falta criterio y nadie dice si uno va por buen camino, son peores que los expertos<sup class="cite">[<a href="#ref-20" id="cite-33" data-ref="20" aria-label="Referencia 20: METR (2026). Q4 2026 capability update. metr.org">20</a>]</sup>.

Tampoco gana experiencia: sus pesos no cambian mientras trabaja. Una persona sabe más después de una semana dura que antes, y a Claude le queda lo que haya alcanzado a escribir en sus notas.

A sí mismo se ve borroso. Los investigadores introducían en Claude Opus 4.1 un concepto cualquiera y le preguntaban si notaba algo raro. Con el mejor ajuste nombraba el pensamiento introducido en cerca del 20% de los intentos<sup class="cite">[<a href="#ref-21" id="cite-34" data-ref="21" aria-label="Referencia 21: Lindsey, J. (2025). Emergent Introspective Awareness in Large Language Models. Transformer Circuits Thread. transformer-circuits.pub">21</a>]</sup>.

De ahí se deduce cómo tratarlo. Si el problema es difícil, déjele sitio para pensar. Si pregunta por datos, permítale consultarlos.

Si le encarga un trabajo, dele una manera de comprobar si salió bien. Y cuando le cuente cómo llegó a todo eso, escúchelo con educación.

A mí lo que más me impresiona es la proporción. Las palabras calladas que se pueden leer, cambiar y dibujar en un esquema son, como mucho, una décima parte de lo que ocurre en la red.

La araña apareció en esa décima parte. Las otras nueve hacen casi todo el trabajo, y en ellas la lente no ve ni una palabra.

<details class="method" markdown="1">
<summary>Cómo hice los experimentos con modelos abiertos</summary>

Usé la [lente jacobiana abierta](https://github.com/anthropics/jacobian-lens) de los autores, con las lentes ya calculadas para Qwen3-4B y Qwen3-8B, en las GPU T4 gratuitas de Kaggle. La lente lee todas las capas menos la última: 35 de 36.

El cambio se hace como en el artículo: en cada posición de las capas 12–30 se intercambian las coordenadas de la actividad a lo largo de las direcciones de las dos palabras.

Las noventa preguntas son de los propios autores. Qwen3-8B acertó 59, y en 58 de ellas la palabra oculta y su sustituta ocupaban un solo token cada una, sin lo cual el cambio no se puede hacer.

Después del cambio miraba qué palabra nombraba el modelo en la primera frase de su respuesta. Como primeras capas tomé las 0–10 y como últimas, las 31–34; para el control intercambié, en las capas centrales, dos palabras tomadas de otras preguntas.

Con el doble de intensidad el texto se deshacía por completo. En Qwen3-4B el cambio funcionó en 12 preguntas de 52 y el control, en ninguna.

La prueba de copia usa una sola frase, tomada de los autores, y tres temas, y la figura muestra una capa y una posición, así que tómela como una ilustración.

Las cuentas son 100 cadenas aleatorias de cada longitud, siempre con el token más probable y con el modo de razonamiento apagado; cada número sale de una sola ejecución. Solo cuenta como respuesta inmediata un número sin nada más.

Los problemas de una operación con los pasos escritos no están en el gráfico, porque en más de la mitad el modelo no se detuvo después de su único paso.

</details>

## Fuentes
{: id="references"}

1. {:#ref-1} Gurnee, W. et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html) <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Vaswani, A. et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Shannon, C. E. (1951). *Prediction and Entropy of Printed English.* Bell System Technical Journal. [doi.org](https://doi.org/10.1002/j.1538-7305.1951.tb01366.x) <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Kaplan, J. et al. (2020). *Scaling Laws for Neural Language Models.* [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Hoffmann, J. et al. (2022). *Training Compute-Optimal Large Language Models.* [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Brown, T. B. et al. (2020). *Language Models are Few-Shot Learners.* [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Lindsey, J. et al. (2025). *On the Biology of a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Anthropic (2026). *Jacobian lens*, código y datos. [github.com](https://github.com/anthropics/jacobian-lens) <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Dehaene, S., & Changeux, J.-P. (2011). *Experimental and Theoretical Approaches to Conscious Processing.* Neuron. [doi.org](https://doi.org/10.1016/j.neuron.2011.03.018) <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Anthropic (2026). *System Card: Claude Opus 5.6 and Claude Sonnet 5.6.* [anthropic.com](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Anthropic (2026). *Claude's constitution.* [anthropic.com](https://www.anthropic.com/constitution) <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Sofroniew, N. et al. (2026). *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/emotions/index.html) <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Anthropic (2026). *Adaptive thinking.* Documentación de Claude. [platform.claude.com](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Chen, Y. et al. (2025). *Reasoning Models Don't Always Say What They Think.* [arXiv:2505.05410](https://arxiv.org/abs/2505.05410) <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Anthropic (2026). *Models overview.* Documentación de Claude. [platform.claude.com](https://platform.claude.com/docs/en/models/overview) <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Software Tasks.* [arXiv:2503.14499](https://arxiv.org/abs/2503.14499) <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} METR (2026). *Task-Completion Time Horizons of Frontier AI Models.* Datos con licencia CC BY 4.0. [metr.org](https://metr.org/time-horizons/) <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} METR (2026). *Q4 2026 capability update.* [metr.org](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Lindsey, J. (2025). *Emergent Introspective Awareness in Large Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/introspection/index.html) <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
