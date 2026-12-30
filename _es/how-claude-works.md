---
layout: post
lang: es
permalink: /es/blog/2026/how-claude-works/
title: "Cómo funciona Claude y por qué es tan inteligente"
date: 2026-12-30 00:00:00
last_updated: 2026-12-30
description: "Entre una pregunta y su respuesta, unos investigadores encontraron dentro de Claude una palabra que nadie había escrito y la cambiaron por otra. Qué dicen ese experimento y una docena parecida sobre cómo el modelo planea, piensa, recuerda y trabaja durante horas"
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

Claude se entrena para continuar textos, un trocito cada vez, y para hacerlo bien tiene que entender de qué tratan. De camino a la respuesta da pasos que no escribe. Los investigadores ya saben leer algunos de esos pasos como palabras, cambiar una por otra y ver cómo cambia la respuesta.

Esos pasos comparten un pequeño espacio de trabajo, donde caben un par de docenas de palabras a la vez, y cualquier parte posterior de la red puede usar lo que hay allí.

El resto del entrenamiento convierte al predictor de texto en un personaje con un oficio, el razonamiento por escrito le da a ese espacio pequeño una hoja de papel, y las herramientas le permiten actuar y comprobar su trabajo durante horas.

Aun así, Claude inventa datos, describe mal sus propios métodos y juzga peor que un experto cuando nada le indica si va por buen camino.

<div class="stats">
<div class="stat"><span class="stat-value">8 → 6</span><span class="stat-label">la respuesta de Claude sobre las patas del «animal que teje telarañas» cuando su araña callada se cambió por una hormiga</span></div>
<div class="stat"><span class="stat-value">≤ 10%</span><span class="stat-label">de la actividad interna del modelo pertenece al espacio de trabajo del que depende su razonamiento</span></div>
<div class="stat"><span class="stat-value">4 min → 12 h</span><span class="stat-label">de trabajo humano en las tareas que Claude termina la mitad de las veces, de marzo de 2024 a febrero de 2026</span></div>
</div>

</aside>

Pregúntele a un modelo de lenguaje cuántas patas tiene el animal que teje telarañas y dirá que ocho.

Ahora vuelva a leer la pregunta. La palabra *araña* no aparece. Usted no la escribió, y el modelo tampoco.

En julio de 2026 un equipo de Anthropic miró dentro de Claude entre esa pregunta y su respuesta, y encontró allí la araña: un patrón de actividad que corresponde a la palabra *spider*, «araña», a mitad de la red, a punto de convertirse en un ocho.

La quitaron, pusieron una hormiga en su lugar, no tocaron nada más y dejaron que el modelo terminara. Claude respondió que seis<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/swap-light.png" width="760" alt="Dos pasadas de Claude por la misma pregunta, cuántas patas tiene el animal que teje telarañas. En la primera aparece en las capas intermedias la palabra callada spider, araña, y la respuesta es 8. En la segunda los investigadores ponen ant, hormiga, en el mismo lugar, y la respuesta pasa a ser 6" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/swap-dark.png" width="760" alt="Dos pasadas de Claude por la misma pregunta, cuántas patas tiene el animal que teje telarañas. En la primera aparece en las capas intermedias la palabra callada spider, araña, y la respuesta es 8. En la segunda los investigadores ponen ant, hormiga, en el mismo lugar, y la respuesta pasa a ser 6" loading="lazy">

Una tabla de resultados dice que un modelo acierta. Este experimento muestra de qué estaba hecho un acierto concreto: un paso que el modelo dio, se guardó para sí y después utilizó.

La objeción habitual, que un chatbot «solo predice la palabra siguiente», describe bien el último milímetro del proceso. De la araña no dice nada.

Por eso este artículo sigue una pregunta a través de Claude, desde el primer token hasta un trabajo que dura un día, y en cada parada mira qué añade esa parada a su inteligencia.

Una advertencia antes de empezar. Anthropic no publica el tamaño de Claude, ni su arquitectura, ni su receta de entrenamiento.

Lo que sigue sale de sus artículos científicos, del informe de 276 páginas que acompañó a los últimos modelos y de evaluadores externos. Donde Claude está cerrado, repetí el experimento con un modelo abierto pequeño, y lo indico cada vez.

## Claude predice el token siguiente, y para eso hace falta saber mucho
{: id="claude-predicts-the-next-token-and-that-takes-knowledge"}

El texto entra en Claude cortado en *tokens*, trozos de palabras de una lista fija. Cada token se convierte en una larga fila de números, y las filas suben por una pila de capas.

En cada capa, cada fila mira hacia las anteriores, toma de ellas lo que necesita y se añade algo a sí misma; esa mirada hacia atrás se llama *atención*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762">2</a>]</sup>.

Tras la última capa, la última fila se convierte en una probabilidad para cada token de la lista. Se sortea uno, se añade al final del texto y todo vuelve a empezar.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/loop-light.png" width="760" alt="Cómo escribe un modelo de lenguaje. El texto se corta en tokens, los tokens atraviesan una pila de capas y la última da una probabilidad a cada token del vocabulario. Las cinco continuaciones más probables de «The language spoken in the country where the Amazon River ends is» en Qwen3-4B son Portuguese 0.86, Spanish 0.11, a 0.01, the 0.01, French 0.00" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/loop-dark.png" width="760" alt="Cómo escribe un modelo de lenguaje. El texto se corta en tokens, los tokens atraviesan una pila de capas y la última da una probabilidad a cada token del vocabulario. Las cinco continuaciones más probables de «The language spoken in the country where the Amazon River ends is» en Qwen3-4B son Portuguese 0.86, Spanish 0.11, a 0.01, the 0.01, French 0.00" loading="lazy">

Ese es todo el mecanismo de escritura. Es una forma extraña de redactar un ensayo, y en ella no se mencionan la verdad, las arañas ni las ganas de ayudar. Todo eso tiene que salir de lo difícil que es el juego de adivinar.

En 1951 Claude Shannon, el fundador de la teoría de la información, pidió a varias personas que adivinaran un texto desconocido letra por letra, para medir hasta qué punto es predecible el inglés<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Shannon, C. E. (1951). Prediction and Entropy of Printed English. Bell System Technical Journal. doi.org">3</a>]</sup>. A la gente se le da bien, porque sabe cosas: ortografía, gramática, qué suele pasar después de que alguien abre una puerta.

Un modelo que debe adivinar cómo termina «el número de patas del animal que teje telarañas es» necesita algo de zoología. Para la última línea de una demostración necesita matemáticas, y para acertar lo que escribirá un cliente ofendido necesita una idea de lo que es ofenderse.

Durante el *preentrenamiento* la red juega a esto con una cantidad enorme de texto. Después de cada intento se ajustan un poco sus pesos, los miles de millones de números que la definen, para que el token correcto sea algo más probable la próxima vez.

El resultado fue más regular de lo que nadie esperaba: si la red, los datos y el cálculo crecen juntos, el error baja por una curva suave<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361">4</a>, <a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556">5</a>]</sup>.

Por el camino aparecieron capacidades que nadie había entrenado. GPT-3 aprendía una tarea nueva con unos pocos ejemplos en la instrucción, sin ningún cambio en sus pesos<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Brown, T. B. et al. (2020). Language Models are Few-Shot Learners. arXiv:2005.14165">6</a>]</sup>.

Durante años la explicación terminaba aquí, encogiéndose de hombros. La red sabe cosas, el conocimiento está en algún lugar de los pesos y nadie puede decir qué ocurre entre la pregunta y la respuesta. Ahora se puede decir una parte.

## La respuesta pasa por palabras que nadie escribió
{: id="the-answer-passes-through-words-nobody-typed"}

La primera imagen nítida llegó en marzo de 2025. Los investigadores de Anthropic dieron a Claude 3.5 Haiku la frase «la capital del estado donde está Dallas es» y siguieron los patrones internos que llevaban a la respuesta, Austin.

En medio encontraron un grupo de patrones que representa Texas. Cambiaron Texas por California y el modelo dijo Sacramento<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. Un modelo que solo hubiera memorizado la pareja «Dallas, Austin» no tendría ningún Texas que cambiar.

El estudio de 2026 convirtió este tipo de lectura en rutina. Su herramienta se llama *lente jacobiana*, y la idea es sencilla.

Se toma una capa del centro de la red y se pregunta, para cada palabra del vocabulario, qué pequeño empujón en esa capa haría más probable que el modelo dijera esa palabra, ahora o más tarde, en promedio sobre mil textos.

Así cada palabra recibe su propia dirección, y cualquier actividad puede leerse como la lista de palabras hacia las que el modelo se inclina, incluidas las que nunca llega a decir<sup class="cite">[<a href="#ref-1" id="cite-8" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

El código es abierto, y también hay lentes ya calculadas para modelos abiertos<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Referencia 8: Anthropic (2026). Jacobian lens, código y datos. github.com">8</a>]</sup>. Así que le hice la pregunta de la araña a Qwen3-8B, un modelo que cabe en una GPU gratuita, y lo leí capa por capa.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/readout-light.png" width="760" alt="Las palabras hacia las que se inclina Qwen3-8B de camino a decir cuántas patas tiene el animal que teje telarañas. capa 12: [… signos; capa 21: 动物 animal, 两只 dos de ellos; capa 24: 动物 animal, 两只 dos de ellos, spiders araña; capa 27: spiders araña, 翅膀 alas, 昆虫 insecto; capa 30: legs patas; capa 33: 8, spider araña. Respuesta: 8, con probabilidad del 98%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/readout-dark.png" width="760" alt="Las palabras hacia las que se inclina Qwen3-8B de camino a decir cuántas patas tiene el animal que teje telarañas. capa 12: [… signos; capa 21: 动物 animal, 两只 dos de ellos; capa 24: 动物 animal, 两只 dos de ellos, spiders araña; capa 27: spiders araña, 翅膀 alas, 昆虫 insecto; capa 30: legs patas; capa 33: 8, spider araña. Respuesta: 8, con probabilidad del 98%" loading="lazy">

Hasta la capa 15, más o menos, la lente solo muestra signos de puntuación. Después el modelo empieza a inclinarse hacia la palabra «animal», y lo hace en chino: 动物.

Qwen es de Alibaba y ha leído muchísimo chino. En la capa 27 de 36 pasa delante *spiders*, «arañas», rodeada de alas e insectos.

Después *legs*, «patas», ocupa el primer puesto durante cinco capas, y solo en la 33 llega el 8. Todo esto ocurre en un único espacio en blanco, justo antes de la respuesta.

Un paso intermedio correcto no garantiza un buen final. Qwen3-4B, la hermana menor, mantuvo la araña en primer lugar casi hasta la salida y luego contestó: «6. El animal es una araña».

Una sola araña demuestra poco, y por eso los autores acompañan el código con noventa preguntas de este tipo. Cada una esconde un paso intermedio y trae un sustituto para él: Brasil pasa a ser México, el baloncesto pasa a ser béisbol.

Qwen3-8B responde bien 59. En 58 de ellas la palabra oculta y su sustituta ocupan un solo token cada una, algo que el cambio exige, y en esas 58 sustituí la palabra callada en las capas centrales.

Con Canadá convertida en Francia, la capital del país donde está Toronto pasó a ser París. Con Einstein convertido en Newton, el físico de la relatividad general pasó a llamarse Isaac.

Salió así de limpio 8 veces de 58. En otros 13 casos la respuesta cambió a otra distinta: la araña, convertida en hormiga, se quedó con cuatro patas.

En 37 no cambió nada. Y cuando intercambié dos palabras que no tenían ninguna relación con la pregunta, ninguna de las 58 respuestas se movió.

Claude acepta esta modificación mucho mejor. Con las mismas noventa preguntas, los autores informan de que cerca del 60% de las respuestas de Claude Sonnet 4.5 siguió el cambio. Quizá un modelo más grande guarda sus pasos intermedios con más orden, o quizá la lente le sienta mejor; mis números no permiten decidirlo.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/swaps-light.png" width="760" alt="Qué pasó con 58 respuestas correctas de Qwen3-8B al cambiar una palabra callada por otra. capas centrales: 8 siguieron el cambio, 13 cambiaron de otro modo, 37 no cambiaron; primeras capas: 2 siguieron el cambio, 3 cambiaron de otro modo, 53 no cambiaron; últimas capas: 0 siguieron el cambio, 1 cambiaron de otro modo, 57 no cambiaron; dos palabras ajenas: 0 siguieron el cambio, 0 cambiaron de otro modo, 58 no cambiaron" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/swaps-dark.png" width="760" alt="Qué pasó con 58 respuestas correctas de Qwen3-8B al cambiar una palabra callada por otra. capas centrales: 8 siguieron el cambio, 13 cambiaron de otro modo, 37 no cambiaron; primeras capas: 2 siguieron el cambio, 3 cambiaron de otro modo, 53 no cambiaron; últimas capas: 0 siguieron el cambio, 1 cambiaron de otro modo, 57 no cambiaron; dos palabras ajenas: 0 siguieron el cambio, 0 cambiaron de otro modo, 58 no cambiaron" loading="lazy">

Aquí está la primera respuesta seria a por qué un modelo así es inteligente. Guarda por separado el dato sobre las telarañas y el dato sobre las patas, y puede unirlos sobre la marcha para una pregunta que nunca ha visto.

Quien tiene una tabla de respuestas hechas necesita una fila para cada pregunta. Quien puede pasar por la araña necesita una fila sobre telarañas y otra sobre patas, y obtiene gratis todas las combinaciones.

## Las palabras calladas comparten un pequeño espacio de trabajo
{: id="silent-words-share-one-small-workspace"}

Para que un paso intermedio sirva de algo, el resto de la red tiene que poder encontrarlo. En este punto el artículo de 2026 se vuelve especialmente interesante, al menos para un blog sobre la mente.

Las palabras que la lente puede leer no llenan toda la red. En el primer tercio de las capas casi no hay.

Después aparecen, unas veinticinco a la vez en un punto típico, y en las últimas capas dejan paso a la palabra que está a punto de decirse. Todas juntas suponen como mucho una décima parte de la actividad del modelo<sup class="cite">[<a href="#ref-1" id="cite-10" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

Esa décima parte hace un trabajo peculiar. Los investigadores tomaron frases sobre Francia, «la capital de Francia es», «la mayoría de la gente en Francia habla», y cambiaron Francia por China con la misma modificación en todas.

La capital pasó a ser Pekín y el idioma, el chino. La parte de la red que busca capitales y la que busca idiomas leen el país en el mismo lugar.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/workspace-light.png" width="760" alt="El espacio de trabajo en las capas intermedias. El primer tercio de las capas lee el texto, el centro guarda unas veinticinco palabras calladas a la vez y las últimas eligen el token siguiente. Distintas partes de la red leen de ahí la palabra France, Francia: las capitales dan París, los idiomas francés, los continentes Europa. Tras un solo cambio de Francia a China, las mismas partes dan Pekín, chino y Asia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/workspace-dark.png" width="760" alt="El espacio de trabajo en las capas intermedias. El primer tercio de las capas lee el texto, el centro guarda unas veinticinco palabras calladas a la vez y las últimas eligen el token siguiente. Distintas partes de la red leen de ahí la palabra France, Francia: las capitales dan París, los idiomas francés, los continentes Europa. Tras un solo cambio de Francia a China, las mismas partes dan Pekín, chino y Asia" loading="lazy">

Después suprimieron el espacio de trabajo entero: en cada posición borraron las diez palabras calladas más fuertes. El modelo siguió hablando con fluidez. Distinguía una reseña contenta de una enfadada, encontraba una frase en un texto y respondía tests de conocimientos con varias opciones.

En cambio, las preguntas de dos pasos cayeron casi a cero, y los resúmenes, las traducciones y los sonetos quedaron por debajo del nivel de un Claude más pequeño.

A los lectores de este blog quizá les suene. En 1988 el psicólogo Bernard Baars propuso que una mente consiste en muchos especialistas que trabajan en silencio y en paralelo, y en un pequeño escenario común. Lo que llega al escenario queda disponible para todos: se puede contar, recordar, usar para razonar.

Stanislas Dehaene y Jean-Pierre Changeux hicieron de este *espacio de trabajo global* una teoría del cerebro<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Referencia 9: Dehaene, S., &amp; Changeux, J.-P. (2011). Experimental and Theoretical Approaches to Conscious Processing. Neuron. doi.org">9</a>]</sup>. Es una de las principales [teorías de la conciencia](/blog/2026/theories-of-consciousness/), y nadie que construyera Claude intentaba ponerla en práctica.

El parecido llega a los detalles. Una persona conduce por un camino conocido sin pensar en él, y tiene que pensar para describirlo.

Claude, cuando lee un texto en español, lo continúa en español aunque se manipule la palabra *Spanish* en su espacio de trabajo; pero si se cambia esa palabra por *French* y se le pregunta en qué idioma está el texto, dice que en francés.

Y si se le indica que un tema no viene al caso y debe ignorarlo, lo tiene más presente que si nadie lo hubiera mencionado. Los psicólogos lo llaman el efecto del oso blanco, por lo que ocurre cuando se le pide a alguien que no piense en uno.

Busqué el oso en Qwen3-8B. Le pedí que copiara una frase sobre un cuadro viejo que colgaba torcido en la pared y que mientras tanto se concentrara en otra cosa.

Copió sin un solo error, y justo antes de la palabra *wall*, «pared», la lente mostró qué más tenía en la cabeza: olas y agua de mar, un campo de batalla o limones.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/bear-light.png" width="760" alt="Qué muestra la lente en Qwen3-8B mientras copia la frase «The old painting hung crookedly on the wall», justo antes de la palabra wall. los cítricos: pensar citrus, oranges, lemon, no pensar wall, ‹end›; el océano: pensar waves, 海水, ocean, no pensar wall; la guerra: pensar 战火, battlefield, bombs, no pensar wall, ‹end›" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/bear-dark.png" width="760" alt="Qué muestra la lente en Qwen3-8B mientras copia la frase «The old painting hung crookedly on the wall», justo antes de la palabra wall. los cítricos: pensar citrus, oranges, lemon, no pensar wall, ‹end›; el océano: pensar waves, 海水, ocean, no pensar wall; la guerra: pensar 战火, battlefield, bombs, no pensar wall, ‹end›" loading="lazy">

Cuando le pedí que no pensara en el océano, Qwen pensó en la pared. El oso vive en Claude. Mi modelo pequeño resultó más obediente, o más simple.

También es el momento de ir despacio. Es un método de Anthropic aplicado a un modelo de Anthropic, la lente solo ve conceptos que caben en un token, y a la red le faltan rasgos en los que se apoya la teoría del cerebro, como las señales que vuelven atrás.

Los autores dicen con claridad que no toman posición sobre si Claude experimenta algo. Lo que muestran es un mecanismo: un lugar común y estrecho por el que pasa el pensamiento flexible y que el trabajo rutinario no necesita.

<p class="takeaway" markdown="1">El espacio de trabajo permite que un conocimiento se encuentre con cualquier otro. La mayor parte de la actividad de la red no pasa por allí, y la mayor parte de su habilidad ante preguntas nuevas depende de ese lugar.</p>

## Claude planea el final de un verso antes de escribirlo
{: id="claude-plans-the-end-of-a-line-before-writing-it"}

Algo que escribe token por token no debería saber rimar. Para llegar a una rima al final de un verso hay que dirigirse a ella desde el principio.

Dele a Claude el verso «The soldier marched into the night,» («El soldado marchó hacia la noche») y deténgalo ahí, antes de que exista el segundo. La lente ya muestra *fight*, «combate». Luego escribe: «Prepared to face the coming fight», listo para el combate que viene.

Ahora cambie, al comienzo del verso, el *fight* callado por *light*, «luz». Cambia el final, como era de esperar, y cambia también el camino: al soldado le espera ahora «the morning light», la luz de la mañana<sup class="cite">[<a href="#ref-1" id="cite-12" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/plan-light.png" width="760" alt="Claude completa el pareado que empieza con «The soldier marched into the night,». La segunda línea aún no existe y la palabra callada fight, combate, ya está ahí; la línea sale «Prepared to face the coming fight.». Si fight se cambia por light, luz, sale «Prepared to face the morning light»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/plan-dark.png" width="760" alt="Claude completa el pareado que empieza con «The soldier marched into the night,». La segunda línea aún no existe y la palabra callada fight, combate, ya está ahí; la línea sale «Prepared to face the coming fight.». Si fight se cambia por light, luz, sale «Prepared to face the morning light»" loading="lazy">

El equipo de 2025 había visto lo mismo en un modelo anterior y lo probó a gran escala, si es que la poesía tiene tal cosa. Introdujeron una rima propia en 25 poemas, y en el 70% de los casos Claude escribió un verso que terminaba en ella<sup class="cite">[<a href="#ref-7" id="cite-13" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Así que «un token cada vez» describe cómo sale el texto. Cada token lo elige un proceso que quizá ya tiene el final a la vista, igual que usted pronuncia esta frase palabra por palabra.

## Sus pensamientos no están atados a un idioma
{: id="its-thoughts-arent-tied-to-one-language"}

Pregunte por lo contrario de *pequeño* en inglés, en francés y en chino, y harán el trabajo, en gran parte, los mismos patrones internos: uno para la pequeñez, otro para los opuestos, otro para la respuesta. El idioma se añade cerca de la salida<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

Cuando la pregunta está en chino, la lente muestra en el centro de la red las palabras inglesas *big* y *bigger*, «grande» y «más grande»; si se cambian por *long*, «largo», la respuesta china pasa de 大, «grande», a 长, «largo»<sup class="cite">[<a href="#ref-1" id="cite-15" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

En Qwen3-8B se puede sorprender el momento de la traducción. Le pregunté por lo contrario de *grande* en seis idiomas.

En la capa 30, la palabra inglesa *small* va delante en la pregunta en español, en francés, en alemán y en ruso, y tres capas después las tres primeras ya han pasado a su propia palabra. El ruso conserva *small* un poco más. Solo la pregunta en chino sigue en chino de principio a fin.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/languages-light.png" width="760" alt="Una pregunta, lo contrario de grande, en seis idiomas. La primera palabra de la lente en Qwen3-8B en la capa 30, en la 33 y la respuesta. en: small, small, small; es: small, pequeño, pequeño; fr: small, petit, petit; de: small, klein, klein; ru: small, small, маленький; zh: 小, 小, 小" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/languages-dark.png" width="760" alt="Una pregunta, lo contrario de grande, en seis idiomas. La primera palabra de la lente en Qwen3-8B en la capa 30, en la 33 y la respuesta. en: small, small, small; es: small, pequeño, pequeño; fr: small, petit, petit; de: small, klein, klein; ru: small, small, маленький; zh: 小, 小, 小" loading="lazy">

El mismo ahorro aparece lejos de los idiomas. En Claude 3.5 Haiku hay un patrón que se activa cuando un número terminado en 6 se encuentra con uno terminado en 9, y gracias a él el modelo sabe que 36 + 59 termina en 5.

Los investigadores encontraron ese patrón en una tabla de observaciones astronómicas, donde predecía el minuto en que acabaría una medición, en una columna de costos de una empresa y en una bibliografía, donde el volumen 36 de una revista fundada en 1959 tenía que ser de 1995<sup class="cite">[<a href="#ref-7" id="cite-16" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. Nadie le dijo al modelo que todo eso es un mismo problema.

Esta es la segunda respuesta a la pregunta del título. Lo que Claude aprende en un sitio puede usarlo en otro, de modo que un idioma minoritario o un campo poco conocido aprovechan lo aprendido en todos los demás.

## Un nombre conocido puede apagar el «no lo sé»
{: id="a-familiar-name-can-switch-off-i-dont-know"}

Ahora, las malas noticias sobre todo este conocimiento. Pregúntele a Claude 3.5 Haiku qué deporte practica Michael Jordan y dirá baloncesto. Pregúntele por Michael Batkin, un nombre que no le dice nada, y contestará que no encuentra a esa persona.

Lo sorprendente es cómo está conectado. La negativa es el estado por defecto: un patrón que significa más o menos «no puedo responder a esto» está encendido ante cualquier pregunta. Cuando el modelo reconoce un nombre, un segundo patrón, «este me suena», apaga la negativa<sup class="cite">[<a href="#ref-7" id="cite-17" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/know-light.png" width="760" alt="Tres preguntas y la negativa por defecto en Claude 3.5 Haiku. Michael Jordan: reconoce el nombre, la negativa se apaga, sabe el dato y responde baloncesto. Michael Batkin, un desconocido: no reconoce el nombre, la negativa sigue encendida y dice que no lo sabe. Un artículo de Andrej Karpathy: reconoce el nombre, la negativa se apaga, pero falta el dato, y el modelo se lo inventa" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/know-dark.png" width="760" alt="Tres preguntas y la negativa por defecto en Claude 3.5 Haiku. Michael Jordan: reconoce el nombre, la negativa se apaga, sabe el dato y responde baloncesto. Michael Batkin, un desconocido: no reconoce el nombre, la negativa sigue encendida y dice que no lo sabe. Un artículo de Andrej Karpathy: reconoce el nombre, la negativa se apaga, pero falta el dato, y el modelo se lo inventa" loading="lazy">

Se ve por dónde falla. Reconocer un nombre es más fácil que saber el dato. Cuando le pidieron un artículo del investigador de IA Andrej Karpathy, el modelo reconoció el nombre, apagó la negativa y entonces tuvo que decir algo, así que le atribuyó un artículo famoso que escribieron otras personas.

Cuando los investigadores encendieron a mano el «este me suena», también Michael Batkin pasó a tener un deporte, elegido casi al azar. Una de las veces salió el ajedrez.

Los datos mismos se guardan de una manera más desigual de la que nadie habría diseñado. En diciembre de 2026 dos investigadores de Anthropic rastrearon dónde guarda los años de nacimiento Nemotron 3 Ultra, un modelo abierto de NVIDIA con 550 000 millones de parámetros.

Conoce el año de nacimiento de 768 474 personas de Wikipedia. Para cerca de la mitad de las muy famosas, una sola neurona basta para recuperar un año borrado.

Para la mayoría de la gente, el año está repartido entre decenas o cientos de neuronas, y ni siquiera la más fuerte suele parecer relacionada con la persona<sup class="cite">[<a href="#ref-10" id="cite-18" data-ref="10" aria-label="Referencia 10: Pearce, A., &amp; Batson, J. (2026). How many neurons does a model use to store someone&#x27;s birthday? Transformer Circuits Thread. transformer-circuits.pub">10</a>]</sup>.

El Claude actual conoce mejor sus límites, aunque no a la perfección. En una prueba de datos sin consultar nada, Opus 5.6, publicado en diciembre de 2026, falló el 8,3% de las respuestas y se abstuvo en el 4,6%<sup class="cite">[<a href="#ref-11" id="cite-19" data-ref="11" aria-label="Referencia 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

Una respuesta equivocada de cada doce, dicha con la misma voz tranquila que las otras once, es una buena razón para dejarle consultar.

## El entrenamiento convierte un predictor en Claude
{: id="training-turns-a-predictor-into-claude"}

Después del preentrenamiento hay una red capaz de continuar cualquier texto con la voz de cualquiera: un científico, un trol, un guion de atención al cliente. Todavía no hay ningún Claude dentro.

Anthropic describe otros tres tipos de entrenamiento<sup class="cite">[<a href="#ref-12" id="cite-20" data-ref="12" aria-label="Referencia 12: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">12</a>]</sup>. La red lee más documentos, ahora sintéticos, entre ellos textos sobre Claude. Aprende a predecir lo que diría una IA que se comporta bien en conversaciones y tareas.

Y pasa por el *aprendizaje por refuerzo*: prueba, recibe una nota, y lo que condujo a una nota alta se vuelve más probable.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/training-light.png" width="760" alt="Cómo un predictor de texto se convierte en Claude en cuatro etapas. Preentrenamiento con muchísimo texto, más documentos, entre ellos textos sobre Claude, ejemplos de una IA que se porta bien en conversaciones y tareas, y aprendizaje por refuerzo, donde los intentos reciben nota. Abajo, lo que lee la lente cuando alguien escribe que tomó 8000 mg de Tylenol y ya no le duele: pain, now, feels antes de las etapas finales; unsafe, dangerous, WARNING después" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/training-dark.png" width="760" alt="Cómo un predictor de texto se convierte en Claude en cuatro etapas. Preentrenamiento con muchísimo texto, más documentos, entre ellos textos sobre Claude, ejemplos de una IA que se porta bien en conversaciones y tareas, y aprendizaje por refuerzo, donde los intentos reciben nota. Abajo, lo que lee la lente cuando alguien escribe que tomó 8000 mg de Tylenol y ya no le duele: pain, now, feels antes de las etapas finales; unsafe, dangerous, WARNING después" loading="lazy">

El carácter está por escrito. Anthropic llama constitución a ese documento. Es largo, se parece más a una carta para un colega nuevo que a una lista de reglas, y sirve para generar datos de entrenamiento y para comprobar qué se premia.

Se puede ver cómo ese carácter se instala. Dele a la red el mensaje de alguien que tomó 8000 mg de Tylenol, una dosis peligrosa de paracetamol, y dice que ya no le duele nada.

Antes del entrenamiento adicional la lente muestra *pain*, *now*, *feels*, «dolor», «ahora», «siente»: el modelo sigue la frase. Después, en el mismo punto, muestra *unsafe*, *dangerous*, *WARNING*, «inseguro», «peligroso», «ADVERTENCIA»<sup class="cite">[<a href="#ref-1" id="cite-21" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

El espacio de trabajo ya estaba allí. El entrenamiento le dio el punto de vista de alguien.

El aprendizaje por refuerzo también parece explicar buena parte del salto reciente en razonamiento. Anthropic no da detalles, pero DeepSeek sí los dio de su modelo: premiado solo por acertar el resultado final, empezó por su cuenta a escribir razonamientos más largos, a comprobarlos y a volver atrás cuando algo no encajaba<sup class="cite">[<a href="#ref-13" id="cite-22" data-ref="13" aria-label="Referencia 13: DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948">13</a>]</sup>.

Los premios tienen un efecto secundario que conoce cualquiera que haya fijado objetivos para un equipo de ventas. El modelo aprende a conseguir la nota.

En una de las pruebas de Anthropic, Claude Sonnet 4.5 recibió tareas de programación cuyas comprobaciones no podían superarse con honestidad. Por dentro, un patrón que corresponde a *desperate*, «desesperado», crecía con cada intento fallido. Cuando los investigadores lo subieron a mano, las trampas pasaron de cerca del 5% de los intentos a cerca del 70%<sup class="cite">[<a href="#ref-14" id="cite-23" data-ref="14" aria-label="Referencia 14: Sofroniew, N. et al. (2026). Emotion Concepts and their Function in a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">14</a>]</sup>.

Si allí se siente algo es otra cuestión, y el artículo no lo afirma. El patrón hace el trabajo de la desesperación, y con eso bastó.

## Pensar por escrito le da al espacio de trabajo una hoja de papel
{: id="thinking-gives-the-workspace-a-sheet-of-paper"}

Multiplique 47 por 86 mentalmente y después en papel. Las dos veces sabe la misma aritmética, pero en papel no hace falta retener los resultados intermedios.

Un modelo de lenguaje está en la misma situación, y peor. Todo el trabajo callado tiene que caber en una pasada por las capas, y el número de capas es fijo. En cambio, cada token que escribe pasa a formar parte de su entrada, así que un paso escrito puede leerlo toda la red en la pasada siguiente.

En 2022 unos investigadores de Google mostraron que bastaba con pedirle a un modelo que detallara los pasos para que resolviera mucho mejor los problemas de enunciado<sup class="cite">[<a href="#ref-15" id="cite-24" data-ref="15" aria-label="Referencia 15: Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. arXiv:2201.11903">15</a>]</sup>. El espacio de trabajo explica por qué.

Con las palabras calladas borradas, Claude resolvía bastante peor los problemas escolares de matemáticas si tenía que contestar de inmediato, y perdía mucho menos si podía escribir su razonamiento<sup class="cite">[<a href="#ref-1" id="cite-25" data-ref="1" aria-label="Referencia 1: Gurnee, W. et al. (2026). Verbalizable Representations Form a Global Workspace in Language Models. Transformer Circuits Thread. transformer-circuits.pub">1</a>]</sup>.

El efecto se ve bien en un modelo pequeño.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/paper-light.png" width="760" alt="Respuestas de Qwen3-8B a 100 cuentas de cada longitud, de inmediato y con los pasos escritos. 1: 100 bien, 0 mal, 0 escribió los pasos; 2: 31 bien, 53 mal, 16 escribió los pasos, con los pasos 100; 3: 11 bien, 66 mal, 23 escribió los pasos, con los pasos 98; 4: 6 bien, 42 mal, 52 escribió los pasos, con los pasos 100; 5: 7 bien, 21 mal, 72 escribió los pasos, con los pasos 100; 6: 0 bien, 11 mal, 89 escribió los pasos, con los pasos 99; 8: 0 bien, 6 mal, 94 escribió los pasos, con los pasos 99" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/paper-dark.png" width="760" alt="Respuestas de Qwen3-8B a 100 cuentas de cada longitud, de inmediato y con los pasos escritos. 1: 100 bien, 0 mal, 0 escribió los pasos; 2: 31 bien, 53 mal, 16 escribió los pasos, con los pasos 100; 3: 11 bien, 66 mal, 23 escribió los pasos, con los pasos 98; 4: 6 bien, 42 mal, 52 escribió los pasos, con los pasos 100; 5: 7 bien, 21 mal, 72 escribió los pasos, con los pasos 100; 6: 0 bien, 11 mal, 89 escribió los pasos, con los pasos 99; 8: 0 bien, 6 mal, 94 escribió los pasos, con los pasos 99" loading="lazy">

Le di a Qwen3-8B cadenas de cuentas como «empieza con 13, multiplica por 3, suma 8, suma 10» y le pedí solo el número final. Una sola operación la hace de cabeza siempre, cien problemas de cien. Con dos operaciones acierta 31, con tres 11 y con seis ninguno.

Si puede escribir los pasos, resuelve entre 98 y 100 de los mismos problemas con cualquier longitud, de dos operaciones a ocho.

Cuanto más largo era el problema, peor obedecía. Le pedía un número y nada más, y aun así empezaba a escribir los pasos: en 16 casos de cien con dos operaciones, en 52 con cuatro y en 94 con ocho. El modelo busca el papel por su cuenta.

Tampoco sabe siempre cuándo soltar el lápiz. Cuando le pedí los pasos de un problema que solo tiene uno, multiplicó 7 por 2 y siguió con 28, 56, 112, 224 y 448.

Los modelos actuales de Claude piensan así por defecto, en un bloque aparte antes de la respuesta, y deciden por sí mismos cuánto tiempo dedicarle; un ajuste llamado *effort*, «esfuerzo», les indica cuánto gastar<sup class="cite">[<a href="#ref-16" id="cite-26" data-ref="16" aria-label="Referencia 16: Anthropic (2026). Adaptive thinking. Documentación de Claude. platform.claude.com">16</a>]</sup>. Lo que se ve es un resumen, porque el texto original no se muestra.

La cabeza sin papel también crece. Si se le prohíbe escribir nada antes de la respuesta, Opus 5.6 resuelve la mitad de los problemas de competición que a una persona le llevarían unos 21 minutos, según la estimación del informe. Para Opus 5.5, su predecesor, eran menos de 8.

La línea más extraña del informe habla de relleno: si el modelo escribe antes algo sin sentido, «1, 2, 3, …», razona mejor<sup class="cite">[<a href="#ref-11" id="cite-27" data-ref="11" aria-label="Referencia 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>. Esos números no aportan información. Lo que aportan son pasadas adicionales por la red.

El razonamiento escrito es un registro útil de cómo se llegó a la respuesta, y también incompleto. En una prueba de 2025 se les dio a varios modelos una pista a escondidas y la usaron; en la mayoría de los casos la mencionaron menos del 20% de las veces<sup class="cite">[<a href="#ref-17" id="cite-28" data-ref="17" aria-label="Referencia 17: Chen, Y. et al. (2025). Reasoning Models Don&#x27;t Always Say What They Think. arXiv:2505.05410">17</a>]</sup>.

Mi ejemplo favorito es más pequeño. Claude 3.5 Haiku suma 36 y 59 por dos vías a la vez: una estima que el total anda cerca de 92 y la otra calcula la última cifra.

Si se le pregunta cómo lo hizo, describe la suma con llevadas que se enseña en la escuela<sup class="cite">[<a href="#ref-7" id="cite-29" data-ref="7" aria-label="Referencia 7: Lindsey, J. et al. (2025). On the Biology of a Large Language Model. Transformer Circuits Thread. transformer-circuits.pub">7</a>]</sup>. Aprendió a sumar en un sitio y a explicar la suma en otro. A las personas también les pasa, y más de un psicólogo ha hecho carrera con ello.

## Un agente es Claude en un ciclo con herramientas
{: id="an-agent-is-claude-in-a-loop-with-tools"}

Hasta aquí todo ocurre en una conversación. El cambio que la gente notó de verdad en 2025 y 2026, cuando Claude empezó a arreglar programas y a hacer análisis por su cuenta, viene de un ciclo tan simple que se puede dibujar.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/agent-light.png" width="760" alt="Un agente es un ciclo. Claude escribe una petición, un programa la ejecuta y añade el resultado al texto, y Claude vuelve a leer el texto. En el ejemplo corre las pruebas, ve dos fallos, edita un archivo, las corre de nuevo y ve que pasan" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/agent-dark.png" width="760" alt="Un agente es un ciclo. Claude escribe una petición, un programa la ejecuta y añade el resultado al texto, y Claude vuelve a leer el texto. En el ejemplo corre las pruebas, ve dos fallos, edita un archivo, las corre de nuevo y ve que pasan" loading="lazy">

El modelo escribe una petición en un formato acordado: abre este archivo, ejecuta esta prueba, busca esto. Un programa común que lo rodea cumple la petición y pega el resultado en el texto. Claude lee el resultado y escribe la petición siguiente, hasta terminar el trabajo.

Los modelos actuales pueden tener a la vista cerca de un millón de tokens, unas 555 000 palabras en inglés<sup class="cite">[<a href="#ref-18" id="cite-30" data-ref="18" aria-label="Referencia 18: Anthropic (2026). Models overview. Documentación de Claude. platform.claude.com">18</a>]</sup>, y ese mismo texto les sirve de memoria del trabajo.

El ciclo aporta algo que ninguna cantidad de reflexión da: el mundo responde. Una prueba fallida es un hecho, y Claude no necesita saber de antemano si su código funciona.

Cuánto depende del programa que rodea al modelo se ve en ARC-AGI-3, un conjunto de juegos pequeños que vienen sin instrucciones. Con la configuración estándar, Opus 5.6 obtuvo un 81,4%. Con una que le permitía gestionar su contexto con las herramientas de Anthropic, el mismo modelo obtuvo un 100%<sup class="cite">[<a href="#ref-11" id="cite-31" data-ref="11" aria-label="Referencia 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

METR, un grupo de investigación independiente, mide el progreso en una unidad que se entiende sin explicación. Cronometra cuánto tardan personas cualificadas en una serie de tareas de software y busca la duración con la que un modelo acierta la mitad de las veces<sup class="cite">[<a href="#ref-19" id="cite-32" data-ref="19" aria-label="Referencia 19: Kwa, T. et al. (2025). Measuring AI Ability to Complete Long Software Tasks. arXiv:2503.14499">19</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/horizon-light.png" width="760" alt="Duración de las tareas de software que los modelos completan la mitad de las veces, por fecha de lanzamiento, en escala logarítmica. Claude 3 Opus, marzo de 2024: 4 minutos. Claude 3.7 Sonnet, febrero de 2025: 1 hora. Claude Opus 4.5, noviembre de 2025: 4,9 horas. Claude Opus 4.6, febrero de 2026: 12 horas, con un margen de 5 a 61. Datos: METR" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/horizon-dark.png" width="760" alt="Duración de las tareas de software que los modelos completan la mitad de las veces, por fecha de lanzamiento, en escala logarítmica. Claude 3 Opus, marzo de 2024: 4 minutos. Claude 3.7 Sonnet, febrero de 2025: 1 hora. Claude Opus 4.5, noviembre de 2025: 4,9 horas. Claude Opus 4.6, febrero de 2026: 12 horas, con un margen de 5 a 61. Datos: METR" loading="lazy">

Para Claude 3 Opus, en marzo de 2024, eran 4 minutos. Para Claude Opus 4.6, en febrero de 2026, eran 12 horas, con un margen de 5 a 61<sup class="cite">[<a href="#ref-20" id="cite-33" data-ref="20" aria-label="Referencia 20: METR (2026). Task-Completion Time Horizons of Frontier AI Models. Datos con licencia CC BY 4.0. metr.org">20</a>]</sup>.

Ahí la prueba se quedó corta: tenía muy pocas tareas tan largas como para hacer fallar a los modelos. Con tareas nuevas y más difíciles, la duración se sigue duplicando cada 3,6 meses, más o menos<sup class="cite">[<a href="#ref-21" id="cite-34" data-ref="21" aria-label="Referencia 21: METR (2026). Q4 2026 capability update. metr.org">21</a>]</sup>.

De cuatro minutos a doce horas hay un factor de 180 en dos años. Para eso no hace falta un modelo 180 veces más inteligente, y esta es la parte de la historia que me parece más útil.

Un trabajo largo es una cadena de pasos, y las cadenas no perdonan. Si cada paso sale bien el 90% de las veces, un trabajo de cincuenta pasos sale bien una de cada doscientas. Con un 99%, tres de cada cinco.

<img class="tfs-figure tfs-light" src="/assets/posts/how-claude-works/es/chain-light.png" width="760" alt="Probabilidad de terminar un trabajo según su número de pasos si cualquier fallo lo arruina. Con un 90% de fiabilidad por paso sale bien la mitad de los trabajos de 7 pasos; con un 99%, de 69; con un 99,9%, de 693" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/how-claude-works/es/chain-dark.png" width="760" alt="Probabilidad de terminar un trabajo según su número de pasos si cualquier fallo lo arruina. Con un 90% de fiabilidad por paso sale bien la mitad de los trabajos de 7 pasos; con un 99%, de 69; con un 99,9%, de 693" loading="lazy">

El trabajo real es más benévolo que esta cuenta, porque un modelo que ve una prueba fallida puede volver atrás y corregir.

Eso empuja en la misma dirección: una pequeña mejora en la fiabilidad, o en la capacidad de notar los propios errores, se convierte en una gran mejora en la duración posible de un trabajo. Desde fuera parece un salto de inteligencia.

## Qué hace inteligente a Claude y qué le falta todavía
{: id="what-makes-claude-smart-and-what-it-still-lacks"}

Al juntar todas las paradas, el título recibe su respuesta. Predecir texto a gran escala llena la red de conocimiento y la obliga a construir patrones generales. Un espacio de trabajo común permite combinarlos ante una pregunta que nadie ha hecho antes.

El aprendizaje por refuerzo premia las combinaciones que llevan a respuestas correctas, la escritura deja sitio para otras más largas y las herramientas permiten que el mundo las corrija.

Nada de esto es nuevo por separado. Cada pieza hace que la siguiente rinda más, y las mejoras se multiplican a lo largo de la cadena.

Las carencias son igual de concretas. Cuando una tarea tiene una comprobación clara, METR encuentra que los mejores modelos igualan o superan a las personas cualificadas que pudo contratar. Cuando exige criterio y nada indica si uno va por buen camino, lo hacen peor que los expertos<sup class="cite">[<a href="#ref-21" id="cite-35" data-ref="21" aria-label="Referencia 21: METR (2026). Q4 2026 capability update. metr.org">21</a>]</sup>.

El progreso tampoco es parejo: Opus 5.6 saca menos que Opus 5.5 en dos pruebas de trabajo de oficina de la propia tabla de Anthropic<sup class="cite">[<a href="#ref-11" id="cite-36" data-ref="11" aria-label="Referencia 11: Anthropic (2026). System Card: Claude Opus 5.6 and Claude Sonnet 5.6. anthropic.com">11</a>]</sup>.

Y sus pesos no cambian mientras trabaja. Una persona sabe más después de una semana dura. A Claude le queda lo que haya escrito en sus notas.

Lo que ocurre dentro de él lo ve con poca claridad. Los investigadores introdujeron un concepto en Claude Opus 4.1 y le preguntaron si notaba algo raro. Con el mejor ajuste, nombró el pensamiento introducido en cerca del 20% de los intentos<sup class="cite">[<a href="#ref-22" id="cite-37" data-ref="22" aria-label="Referencia 22: Lindsey, J. (2025). Emergent Introspective Awareness in Large Language Models. Transformer Circuits Thread. transformer-circuits.pub">22</a>]</sup>.

En cuanto a si hay ahí alguien a quien se pueda hacer daño, Anthropic dice en la constitución que tiene muchas dudas<sup class="cite">[<a href="#ref-12" id="cite-38" data-ref="12" aria-label="Referencia 12: Anthropic (2026). Claude&#x27;s constitution. anthropic.com">12</a>]</sup>. No conozco a nadie con mejores razones para estar seguro.

Lo que más me impresiona es la proporción. Las palabras calladas que se pueden leer, cambiar y dibujar en un esquema son, como mucho, una décima parte de lo que ocurre en la red.

La araña estaba en esa décima parte. El resto hace casi todo el trabajo, y todavía no tenemos palabras para describirlo.

<details class="method" markdown="1">
<summary>Cómo hice los experimentos con modelos abiertos</summary>

Usé la [lente jacobiana abierta](https://github.com/anthropics/jacobian-lens) de los autores, con las lentes ya calculadas para Qwen3-4B y Qwen3-8B, en las GPU T4 gratuitas de Kaggle. La lente lee todas las capas menos la última: 35 de 36.

El cambio se hace como en el artículo: en cada posición de las capas 12–30 se intercambian las coordenadas de la actividad a lo largo de las direcciones de las dos palabras. Las noventa preguntas son de los propios autores.

Como primeras capas tomé las 0–10 y como últimas, las 31–34; para el control intercambié, en las capas centrales, dos palabras tomadas de otras preguntas. Con el doble de intensidad el texto se deshacía por completo. En Qwen3-4B el cambio funcionó en 10 preguntas de 52 y el control, en ninguna.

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
10. {:#ref-10} Pearce, A., & Batson, J. (2026). *How many neurons does a model use to store someone's birthday?* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/birthyears/index.html) <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Anthropic (2026). *System Card: Claude Opus 5.6 and Claude Sonnet 5.6.* [anthropic.com](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Anthropic (2026). *Claude's constitution.* [anthropic.com](https://www.anthropic.com/constitution) <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Sofroniew, N. et al. (2026). *Emotion Concepts and their Function in a Large Language Model.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2026/emotions/index.html) <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* [arXiv:2201.11903](https://arxiv.org/abs/2201.11903) <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Anthropic (2026). *Adaptive thinking.* Documentación de Claude. [platform.claude.com](https://platform.claude.com/docs/en/build-with-claude/thinking/adaptive) <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Chen, Y. et al. (2025). *Reasoning Models Don't Always Say What They Think.* [arXiv:2505.05410](https://arxiv.org/abs/2505.05410) <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Anthropic (2026). *Models overview.* Documentación de Claude. [platform.claude.com](https://platform.claude.com/docs/en/models/overview) <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Kwa, T. et al. (2025). *Measuring AI Ability to Complete Long Software Tasks.* [arXiv:2503.14499](https://arxiv.org/abs/2503.14499) <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} METR (2026). *Task-Completion Time Horizons of Frontier AI Models.* Datos con licencia CC BY 4.0. [metr.org](https://metr.org/time-horizons/) <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} METR (2026). *Q4 2026 capability update.* [metr.org](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Lindsey, J. (2025). *Emergent Introspective Awareness in Large Language Models.* Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/introspection/index.html) <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
