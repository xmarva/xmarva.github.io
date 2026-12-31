---
layout: post
lang: es
permalink: /es/blog/2026/theories-of-consciousness/
title: "Las teorías de la conciencia y el problema difícil"
date: 2026-07-10 00:00:00
last_updated: 2026-11-08
description: "Mary, los zombis y el panpsiquismo para lectores fisicalistas, el primer careo entre dos teorías científicas y lo que todo ello dice de la IA"
seo_description: "El problema difícil de la conciencia para fisicalistas: la habitación de Mary, los zombis, el panpsiquismo y el experimento que enfrentó a dos teorías."
tags: [consciousness, philosophy-of-mind, neuroscience, hard-problem, ai]
categories: [cognitive-science, philosophy]
thumbnail: /assets/posts/theories-of-consciousness/es/cover.png
og_image: https://modelsofmind.com/assets/posts/theories-of-consciousness/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

«La conciencia es lo que hace el cerebro» bien puede ser verdad, pero no explica por qué algo de eso que hace el cerebro se siente por dentro. A ese porqué los filósofos lo llaman el problema difícil. La mayoría de ellos se inclina por el fisicalismo, la idea de que todo, la mente incluida, es físico, y la mayoría cree también que ese problema existe.

Los experimentos mentales, de la habitación de Mary a los qualia que se desvanecen, sirven para averiguar qué clase de fisicalista es uno. Las teorías científicas no se ponen de acuerdo en qué parte del cerebro vive la conciencia. En 2025 se publicó el primer enfrentamiento directo entre las dos más influyentes, con las predicciones registradas de antemano, y las dos fallaron en puntos clave.

Mientras tanto, la pregunta se ha vuelto práctica. La plantea la IA y la plantean los hospitales. En un estudio de 2024, uno de cada cuatro pacientes que parecían no responder podía seguir las instrucciones.

<div class="stats">
<div class="stat"><span class="stat-value">62%</span><span class="stat-label">de los filósofos dice que hay un problema difícil de la conciencia; el 52% se inclina por el fisicalismo</span></div>
<div class="stat"><span class="stat-value">60 de 241</span><span class="stat-label">pacientes que no respondían a las órdenes hicieron tareas mentales en el escáner o con un EEG</span></div>
<div class="stat"><span class="stat-value">0 de 655</span><span class="stat-label">electrodos prefrontales registraron el segundo estallido de actividad que predecía una de las dos teorías</span></div>
</div>

</aside>

En 1998 el neurocientífico Christof Koch le apostó al filósofo David Chalmers que en veinticinco años la ciencia encontraría el mecanismo por el que las neuronas producen la conciencia. El 23 de junio de 2023, en un congreso en Nueva York, los dos reconocieron en público que no había aparecido y dieron por ganador a Chalmers<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Lenharo, 2023. doi.org.">1</a>]</sup>.

Aquel día se presentaban los primeros resultados de un experimento pensado para avanzar justo en esa dirección.

Los partidarios de las dos teorías científicas de la conciencia más influyentes habían pactado de antemano en qué predicciones discrepaban. Después, unos laboratorios que no eran de ninguno de los dos bandos registraron la actividad cerebral de 256 personas con fMRI, MEG y electrodos dentro del cráneo, y a cada teoría le falló alguno de sus propios pronósticos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Cogitate Consortium, 2025. doi.org.">2</a>]</sup>.

Si usted trabaja en machine learning o en ingeniería, es probable que dé la cuestión por zanjada en lo esencial: la conciencia es algo que hace el cerebro, los detalles son cosa de la neurociencia, y los filósofos que hablan de un «problema difícil» convierten en misterio una falta de datos.

Este artículo está escrito para usted, y su fisicalismo no corre peligro. Lo que quiero mostrar es que el fisicalismo es una familia de posturas que discrepan en la pregunta más interesante, y que los experimentos mentales de los filósofos son la manera más rápida de averiguar a qué miembro de la familia ha salido uno.

## ¿Qué es el problema difícil de la conciencia?
{: id="what-is-the-hard-problem-of-consciousness"}

En 1974 Thomas Nagel dio la definición que todavía usa casi todo el gremio: «un organismo tiene estados mentales conscientes si y solo si hay algo que se siente al ser ese organismo»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Nagel, 1974. doi.org.">3</a>]</sup>. Su ejemplo era un murciélago.

Los murciélagos se orientan por ecolocalización. Si me imagino colgada cabeza abajo en una cueva, atenta a los ecos, me haré una idea de lo que sentiría *yo* portándome como un murciélago, y seguiré sin saber qué siente un murciélago al serlo.

Todo hecho subjetivo, sostenía Nagel, está atado a un punto de vista, mientras que las ciencias físicas avanzan a fuerza de desprenderse de los puntos de vista.

Nagel no dedujo de ahí que el fisicalismo fuera falso, y lo dejó escrito: «Sería un error concluir que el fisicalismo tiene que ser falso». Lo que decía era que no entendemos *cómo* podría ser verdadero, igual que un presocrático que afirmara que la materia es energía no habría entendido sus propias palabras.

En 1995 David Chalmers afiló esa idea hasta convertirla en una distinción de la que salió el vocabulario de toda la disciplina<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Chalmers, 1995. consc.net.">4</a>]</sup>. Los *problemas fáciles* de la conciencia consisten en explicar funciones: cómo distinguimos los estímulos y reaccionamos a ellos, cómo integramos información, damos cuenta de nuestros estados mentales, dirigimos la atención y controlamos a voluntad la conducta, y en qué se diferencia estar despierto de estar dormido.

Lo de «fáciles» solo quiere decir que sabemos qué forma tendría la explicación, la de un mecanismo que cumpla la función. El *problema difícil* es la pregunta que seguiría en pie con todos ellos resueltos: «¿Por qué el cumplimiento de estas funciones va acompañado de experiencia?».

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/problems-light.png" width="760" alt="Los problemas fáciles de la conciencia y el problema difícil. Los fáciles consisten en explicar funciones: distinguir estímulos y reaccionar a ellos, integrar información, dar cuenta de los estados mentales, dirigir la atención, controlar la conducta, estar despierto o dormido. Cada uno se resuelve al encontrar el mecanismo que cumple la función. El difícil es por qué el cumplimiento de esas funciones va acompañado de experiencia. Debajo, la brecha explicativa de Levine: que el calor sea movimiento de moléculas explica por qué derrite el hielo; que el dolor sea activación de las fibras C explica la mueca, pero no por qué se siente como se siente" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/problems-dark.png" width="760" alt="Los problemas fáciles de la conciencia y el problema difícil. Los fáciles consisten en explicar funciones: distinguir estímulos y reaccionar a ellos, integrar información, dar cuenta de los estados mentales, dirigir la atención, controlar la conducta, estar despierto o dormido. Cada uno se resuelve al encontrar el mecanismo que cumple la función. El difícil es por qué el cumplimiento de esas funciones va acompañado de experiencia. Debajo, la brecha explicativa de Levine: que el calor sea movimiento de moléculas explica por qué derrite el hielo; que el dolor sea activación de las fibras C explica la mueca, pero no por qué se siente como se siente" loading="lazy">

Doce años antes Joseph Levine había planteado la misma inquietud como una *brecha explicativa*, una laguna que está en la explicación y no en la realidad<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Levine, 1983. informationphilosopher.com.">5</a>]</sup>. «El calor es el movimiento de las moléculas» sí explica: quien sabe cómo se mueven las moléculas entiende por qué cualquier cosa con ese movimiento calienta la mano y derrite el hielo.

«El dolor es la activación de las fibras C» (las fibras nerviosas que lo transmiten) explica por qué el dolor nos hace torcer el gesto y apartarnos, y se deja algo fuera: «lo que sigue sin explicar, una vez descubierta la activación de las fibras C, ¡es por qué el dolor se siente como se siente!». Levine advirtió expresamente que con esto no se refuta el materialismo. Solo se ve que la identidad, aun siendo verdadera, deja la pregunta sin contestar.

Hay otra distinción que ahorra muchas confusiones, sobre todo cuando se habla de IA. Ned Block separó la *conciencia de acceso*, es decir, la información disponible para razonar y para gobernar el habla y la acción, de la *conciencia fenoménica*: «La conciencia fenoménica es experiencia; el aspecto fenoménicamente consciente de un estado es lo que se siente al estar en ese estado»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Block, 1995. doi.org.">6</a>]</sup>.

El acceso es una función, así que se podría construir. El problema difícil atañe a la conciencia fenoménica. Muchas conversaciones sobre si un modelo «es consciente» resbalan de la una a la otra sin que nadie lo note.

## ¿Es la conciencia lo que hace el cerebro y nada más?
{: id="is-consciousness-just-what-the-brain-does"}

La frase puede ser verdadera y no servir para lo que se le pide, por cuatro razones.

La primera es que enuncia una tesis y no explica nada. Cuando J. J. C. Smart defendió en 1959 que las sensaciones son procesos del cerebro, lo ofreció como una hipótesis que tenía a su favor la sencillez, sin pretender que explicara por qué esos procesos se sienten de alguna manera<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Smart, 1959. doi.org.">7</a>]</sup>.

La segunda es que «lo que hace el cerebro» admite dos lecturas, que corresponden a las dos grandes clases de fisicalismo. ¿Se trata de la *función* del cerebro, del entramado de causas y efectos que también podría reproducir una copia de silicio o un país entero de gente con radios?

¿O de su *biología*, que ni la copia ni el país reproducirían? La frase no aclara si una máquina podría ser consciente, que es lo que todo el mundo quiere saber.

La tercera es que los propios fisicalistas discrepan sobre qué queda una vez explicadas las funciones. Chalmers los clasificó por tipos<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Chalmers, 2003. consc.net.">8</a>]</sup>. Los de *tipo A*, como Daniel Dennett, dicen que no queda nada y que, fuera de los problemas fáciles, no hay ninguno difícil.

Los de *tipo B* dicen que la brecha existe en nuestra comprensión, pero no en el mundo. La experiencia es física, solo que no podemos verlo a priori, como nadie podía ver a priori que el agua es H₂O. Los de *tipo C* dicen que la brecha es real y que la ciencia la cerrará.

La cuarta es que a los filósofos que más lo han pensado no les parece evidente. En la encuesta PhilPapers de 2020, a la que respondieron 1785 filósofos profesionales, aunque no todos a todo, el 52% aceptaba el fisicalismo sobre la mente o se inclinaba por él, y el 32%, por lo contrario. A la pregunta de si hay un problema difícil de la conciencia, el 62% contestó que sí y el 30% que no<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Bourget &amp; Chalmers, 2023. doi.org.">9</a>]</sup>. O sea que muchos fisicalistas creen que el problema difícil existe.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/survey-light.png" width="760" alt="Lo que piensan los filósofos de la conciencia, según la encuesta PhilPapers de 2020. La mente: fisicalismo, 52%; no fisicalismo, 32%. ¿Hay un problema difícil?: sí, 62%; no, 30%. Zombis: concebibles pero metafísicamente imposibles, 37%; metafísicamente posibles, 24%; inconcebibles, 16%. La conciencia: funcionalismo, 33%; dualismo, 22%; teoría de la identidad, 13%; panpsiquismo, 8%; eliminativismo, 5%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/survey-dark.png" width="760" alt="Lo que piensan los filósofos de la conciencia, según la encuesta PhilPapers de 2020. La mente: fisicalismo, 52%; no fisicalismo, 32%. ¿Hay un problema difícil?: sí, 62%; no, 30%. Zombis: concebibles pero metafísicamente imposibles, 37%; metafísicamente posibles, 24%; inconcebibles, 16%. La conciencia: funcionalismo, 33%; dualismo, 22%; teoría de la identidad, 13%; panpsiquismo, 8%; eliminativismo, 5%" loading="lazy">

<p class="takeaway" markdown="1">El punto de partida más honrado es el de Nagel: puede que el fisicalismo sea verdadero, pero todavía no entendemos cómo. El resto del debate trata de qué clase de explicación cerraría esa brecha, o de si hace falta cerrarla.</p>

## Experimentos mentales sobre la conciencia
{: id="thought-experiments-about-consciousness"}

En la filosofía de la mente los experimentos mentales funcionan como pruebas unitarias. Cada uno aísla un supuesto y deja ver a qué se compromete quien lo acepta. No hace falta dar por buena la conclusión para aprender algo del punto exacto en que uno se resiste.

### La habitación de Mary
{: id="marys-room"}

La Mary de Frank Jackson es una científica brillante que ha pasado toda su vida en una habitación en blanco y negro y ve el mundo por un televisor en blanco y negro<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Jackson, 1982. doi.org.">10</a>]</sup>. Sabe todo lo físico que se puede saber sobre la visión del color: las longitudes de onda, la retina, las neuronas, cómo todo ello acaba en que alguien diga «el cielo es azul».

En la versión de 1986 conoce *todos* los hechos físicos, los de una física ya terminada, sin que falte ni un papel funcional<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Jackson, 1986. doi.org.">11</a>]</sup>. Entonces sale de la habitación y ve un tomate rojo. ¿Aprende algo?

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/mary-light.png" width="760" alt="¿Es lo mismo conocer todos los hechos físicos que saberlo todo? Mary ha vivido siempre en una habitación en blanco y negro y conoce todos los hechos físicos sobre la visión del color. Sale y ve un tomate rojo. ¿Aprende algo? Jackson contestó en 1982 que sí, un hecho nuevo, y que por tanto el fisicalismo es falso. Los fisicalistas responden que adquiere capacidades nuevas, las de imaginar y reconocer el rojo (Lewis, Nemirow), que entra en trato directo con lo que ya conocía de oídas (Conee) o que aprende un hecho viejo con un concepto nuevo (Loar, Papineau). Hacia 1995 el propio Jackson había abandonado el argumento" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/mary-dark.png" width="760" alt="¿Es lo mismo conocer todos los hechos físicos que saberlo todo? Mary ha vivido siempre en una habitación en blanco y negro y conoce todos los hechos físicos sobre la visión del color. Sale y ve un tomate rojo. ¿Aprende algo? Jackson contestó en 1982 que sí, un hecho nuevo, y que por tanto el fisicalismo es falso. Los fisicalistas responden que adquiere capacidades nuevas, las de imaginar y reconocer el rojo (Lewis, Nemirow), que entra en trato directo con lo que ya conocía de oídas (Conee) o que aprende un hecho viejo con un concepto nuevo (Loar, Papineau). Hacia 1995 el propio Jackson había abandonado el argumento" loading="lazy">

«Parece sencillamente obvio que aprenderá algo sobre el mundo y sobre nuestra experiencia visual de él», escribió Jackson. Si es así, Mary conocía todos los hechos físicos y no lo sabía todo, de modo que el fisicalismo es falso.

Los fisicalistas tienen tres respuestas principales. Según David Lewis y Laurence Nemirow, Mary no aprende ningún hecho; lo que gana son capacidades, las de imaginar, recordar y reconocer el rojo. Según otros, entra por fin en trato directo con algo que hasta entonces conocía de oídas.

La tercera respuesta, hoy la más habitual, es que aprende un viejo hecho físico con un concepto nuevo, un concepto fenoménico que solo se consigue teniendo la experiencia. Del mismo modo, se puede saber que el lucero del alba es el lucero de la tarde y no ser capaz de reconocerlo al amanecer<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Loar, 1990. doi.org.">12</a>]</sup>.

Las versiones populares casi siempre se callan cómo acaba la historia, y es que el propio Jackson abandonó el argumento.

Tal como él lo había planteado, las experiencias eran epifenómenos, es decir, no causaban nada. Hacia 1995 cayó en la cuenta de que, si fuera así, nadie podría tener noticia de ellas, de modo que en el argumento algo tenía que estar mal. Más tarde se pasó al bando de los fisicalistas<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Nida-Rümelin &amp; O Conaill, 2024. plato.stanford.edu.">13</a>]</sup>.

### Zombis filosóficos
{: id="philosophical-zombies"}

Olvídese del robot que se hace el consciente. Un zombi filosófico es un duplicado físico exacto de usted, átomo por átomo, que se comporta igual que usted, dice las mismas cosas, incluido «soy consciente», y no tiene experiencia ninguna: «No se siente nada al ser un zombi»<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Chalmers, 1996. global.oup.com.">14</a>]</sup>.

Nadie cree que los zombis existan. Lo que se discute es si son posibles. Si un mundo de zombis se puede concebir en sentido estricto, entonces es posible; y si es posible, los hechos físicos no determinan los hechos de la experiencia, y el fisicalismo es falso<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Kirk, 2023. plato.stanford.edu.">15</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/zombie-light.png" width="760" alt="Un zombi filosófico es una copia física exacta de usted, pero sin experiencia. Usted y su gemelo zombi tienen los mismos átomos y la misma conducta, y los dos dicen ser conscientes; usted tiene experiencia y él, ninguna. Primera premisa: un gemelo así es concebible. Segunda: lo concebible es posible. Conclusión: los hechos físicos no determinan la experiencia, y el fisicalismo es falso. En 2020 el 16% de los filósofos dijo que los zombis son inconcebibles; el 37%, que son concebibles pero no posibles; el 24%, que son posibles" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/zombie-dark.png" width="760" alt="Un zombi filosófico es una copia física exacta de usted, pero sin experiencia. Usted y su gemelo zombi tienen los mismos átomos y la misma conducta, y los dos dicen ser conscientes; usted tiene experiencia y él, ninguna. Primera premisa: un gemelo así es concebible. Segunda: lo concebible es posible. Conclusión: los hechos físicos no determinan la experiencia, y el fisicalismo es falso. En 2020 el 16% de los filósofos dijo que los zombis son inconcebibles; el 37%, que son concebibles pero no posibles; el 24%, que son posibles" loading="lazy">

El argumento tiene un antepasado en las conferencias que dio Saul Kripke en 1970. Para crear el calor, a Dios le basta con hacer que se muevan las moléculas; el calor no es más que eso, y la sensación de calor es cosa aparte.

Para crear el dolor, sostenía Kripke, Dios «tiene que hacer algo más que limitarse a crear la estimulación de las fibras C». Tiene que hacer que se sienta<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Kripke, 1980. hup.harvard.edu.">16</a>]</sup>.

La encuesta muestra en qué parada se baja cada cual. En 2020, para el 16% de los filósofos los zombis eran inconcebibles, que es la respuesta del tipo A; para el 37%, concebibles pero no posibles, que es la del tipo B; el 24% dijo que son posibles.

El fisicalista de tipo B concede que podemos imaginar un zombi y niega que imaginarlo nos diga nada sobre lo que es posible. También podemos imaginar un agua que no sea H₂O.

### El espectro invertido
{: id="the-inverted-spectrum"}

John Locke se preguntaba si una violeta no produciría en una persona la idea que una caléndula produce en otra, sin que nadie pudiera averiguarlo jamás, porque las dos dirían que la violeta es violeta.

Si una inversión así fuera posible entre dos personas que se comportan igual, el conductismo sería falso. Si fuera posible entre dos personas con la misma organización funcional, caería el funcionalismo. El fisicalismo solo peligraría si pudiera darse entre dos duplicados físicos<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Byrne, 2025. plato.stanford.edu.">17</a>]</sup>.

Aquí la ciencia empírica le lleva la contraria al experimento mental. El espacio de los colores no es simétrico. Entre el rojo y el azul se distinguen más matices que entre el verde y el amarillo, el amarillo oscuro es marrón mientras que el azul oscuro sigue siendo azul, y el rojo parece cálido.

Una inversión ingenua del rojo y el verde se notaría en la conducta. Los defensores del argumento se repliegan a casos simétricos, más difíciles de imaginar.

### El cerebro de China
{: id="the-china-brain"}

En 1978 Ned Block imaginó que convertía al gobierno de China al funcionalismo y lo convencía de hacer funcionar una mente humana durante una hora<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Block, 1980. doi.org.">18</a>]</sup>.

Cada ciudadano recibe un radiotransmisor y sigue unas instrucciones que, entre todas, ejecutan la tabla que describe la mente de usted como si fuera una máquina. Unas letras proyectadas en satélites, visibles desde todo el país, señalan en qué estado se encuentra el sistema entero.

Si el funcionalismo acierta, el sistema tiene los estados mentales de usted, incluidos los que se sienten. ¿Hay alguien ahí, aparte de mil millones de personas con radios? (Block eligió China porque «tiene mil millones de habitantes», y no, como suele contarse, porque la cifra coincida con la de las neuronas; un cerebro tiene unos 86 mil millones).

A casi todo el mundo la intuición le dice que ahí no hay nadie. El funcionalista responde que las intuiciones no son de fiar cuando se trata de sistemas enormes y lentos, y que la mente sería del sistema y de ningún ciudadano en particular.

### Qualia que se desvanecen y qualia que bailan
{: id="fading-and-dancing-qualia"}

Los qualia son lo que se siente en cada experiencia, lo rojo del rojo. El experimento mental que más debería interesar a los ingenieros trata de ellos y se le ocurrió a un dualista. Chalmers le propone cambiar sus neuronas, de una en una, por chips de silicio que hagan exactamente el mismo trabajo local ([Chalmers, 1995b](https://consc.net/papers/qualia.html)). Su conducta no varía nunca, porque cada chip hace lo que hacía la neurona.

Supongamos que el resultado, una copia de su cerebro en silicio, careciera de experiencia. Entonces en algún punto del camino hay una persona con la experiencia a medio desvanecer, que ve rosa pálido donde usted veía rojo vivo y dice del rojo vivo exactamente lo que diría usted.

Chalmers llama Joe a esa persona: «Lo crucial aquí es que Joe se equivoca sistemáticamente sobre todo lo que está experimentando». Una equivocación así le parece inverosímil, y concluye que la experiencia no se desvanece. Una copia funcional lo bastante detallada de un cerebro consciente también es consciente, sea de silicio o de cualquier otra cosa.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/fading-light.png" width="760" alt="Las neuronas se cambian por chips de una en una. Los chips de silicio hacen el mismo trabajo local, y hay cinco etapas: ninguno, un cuarto, la mitad, tres cuartos, todos. La conducta y el habla son idénticas en cada paso. Si el cerebro de silicio careciera de experiencia, la persona de en medio vería rosa pálido mientras describe con toda sinceridad un rojo vivo, sistemáticamente equivocada sobre su propia experiencia. Chalmers concluye que la experiencia no se desvanece y que una copia funcional detallada es consciente" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/fading-dark.png" width="760" alt="Las neuronas se cambian por chips de una en una. Los chips de silicio hacen el mismo trabajo local, y hay cinco etapas: ninguno, un cuarto, la mitad, tres cuartos, todos. La conducta y el habla son idénticas en cada paso. Si el cerebro de silicio careciera de experiencia, la persona de en medio vería rosa pálido mientras describe con toda sinceridad un rojo vivo, sistemáticamente equivocada sobre su propia experiencia. Chalmers concluye que la experiencia no se desvanece y que una copia funcional detallada es consciente" loading="lazy">

Para que los qualia bailen, se instala como repuesto un circuito de silicio que ve azul donde usted ve rojo, y un interruptor va alternando entre ese circuito y sus propias neuronas: «Mis experiencias saltan del rojo al azul, pero yo no noto ningún cambio».

Es el argumento filosófico de referencia para sostener que la conciencia no depende del carbono, y su autor cree que la experiencia no es física. Se puede ser dualista sobre lo que es la experiencia y funcionalista sobre quién la tiene sin caer en contradicción.

### ¿Qué se siente al ser un murciélago?
{: id="what-is-it-like-to-be-a-bat"}

El murciélago tiene sitio en esta lista porque pone a prueba otra cosa, los límites de la imaginación más que los de la física. Quien lo aprenda todo sobre la ecolocalización sabrá qué hace un murciélago con el sonido. Si con eso llegará a saber algún día qué se siente al serlo es la pregunta que mantiene vivos todos los demás experimentos mentales.

## Las posturas filosóficas sobre la conciencia
{: id="philosophical-positions-on-consciousness"}

Los experimentos mentales reparten a la gente en bandos, y los bandos se recuerdan mejor como respuestas a tres preguntas.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/positions-light.png" width="760" alt="Las posturas sobre la conciencia como respuestas a tres preguntas. Primera: ¿hay un problema difícil, además de explicar las funciones? No: fisicalismo de tipo A, ilusionismo y eliminativismo (Dennett, Frankish). Sí: segunda pregunta, ¿es física la experiencia? Sí: fisicalismo de tipo B, una identidad que solo se conoce a posteriori (Loar, Papineau); naturalismo biológico (Searle); misterianismo, es verdad pero nos supera (McGinn). No: tercera pregunta, ¿qué es entonces? Una cosa aparte que actúa sobre el cuerpo: dualismo de sustancias (Descartes). Propiedades fundamentales ligadas a lo físico por leyes: dualismo de propiedades (Chalmers). Causada por el cerebro, pero sin causar nada: epifenomenalismo. La naturaleza interna de la propia materia: monismo russelliano y panpsiquismo (Russell, Strawson, Goff). Todo es mental: idealismo (Kastrup). El funcionalismo, que dice qué sistemas son conscientes, atraviesa todo el árbol" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/positions-dark.png" width="760" alt="Las posturas sobre la conciencia como respuestas a tres preguntas. Primera: ¿hay un problema difícil, además de explicar las funciones? No: fisicalismo de tipo A, ilusionismo y eliminativismo (Dennett, Frankish). Sí: segunda pregunta, ¿es física la experiencia? Sí: fisicalismo de tipo B, una identidad que solo se conoce a posteriori (Loar, Papineau); naturalismo biológico (Searle); misterianismo, es verdad pero nos supera (McGinn). No: tercera pregunta, ¿qué es entonces? Una cosa aparte que actúa sobre el cuerpo: dualismo de sustancias (Descartes). Propiedades fundamentales ligadas a lo físico por leyes: dualismo de propiedades (Chalmers). Causada por el cerebro, pero sin causar nada: epifenomenalismo. La naturaleza interna de la propia materia: monismo russelliano y panpsiquismo (Russell, Strawson, Goff). Todo es mental: idealismo (Kastrup). El funcionalismo, que dice qué sistemas son conscientes, atraviesa todo el árbol" loading="lazy">

### Ilusionismo y eliminativismo
{: id="illusionism-and-eliminativism"}

El *ilusionismo*, que defiende Keith Frankish y que en su forma clásica es obra de Daniel Dennett, es el fisicalismo más radical y el que peor se entiende. «Es la tesis de que la conciencia fenoménica, tal como se la suele concebir, es ilusoria»<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Frankish, 2016. keithfrankish.com.">19</a>]</sup>.

Los ilusionistas no niegan que usted vea, sienta dolor o tenga experiencias en el sentido corriente. Niegan que las experiencias tengan las propiedades especiales que les atribuyen los filósofos, esas cualidades intrínsecas, privadas, inefables, y dicen que la introspección se las adjudica por error a unos estados físicos de lo más corrientes.

El problema difícil se convierte en el *problema de la ilusión*: ¿por qué parece que las experiencias tienen propiedades fenoménicas? Frankish no esconde el precio. Si a los zombis solo les falta la conciencia fenoménica en el sentido técnico de los filósofos, entonces, «en este sentido técnico, somos zombis».

En «Quining qualia», un ensayo de 1988, Dennett se propuso acabar, a golpe de quince experimentos mentales, con la fe en el concepto mismo de los qualia, y concluyó que «sencillamente no hay qualia de ninguna clase»<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Dennett, 1988. doi.org.">20</a>]</sup>. El *eliminativismo* va más lejos y anuncia que una ciencia madura de la mente prescindirá de buena parte de nuestro vocabulario psicológico cotidiano.

La objeción a todo esto es corta. Chalmers la llama mooreana, por el filósofo G. E. Moore: que la gente a veces siente dolor es más seguro que cualquiera de las premisas del argumento ilusionista<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Chalmers, 2018. consc.net.">21</a>]</sup>.

Para Galen Strawson, negar la experiencia es lo más extraño que ha ocurrido en la historia del pensamiento humano. Los ilusionistas contestan que una ilusión de experiencia no tiene por qué experimentarse a su vez, igual que la errata de un mapa no necesita imprimirse dos veces.

### Identidad, funcionalismo y conceptos fenoménicos
{: id="identity-theory-functionalism-and-the-phenomenal-concept-strategy"}

La *teoría de la identidad* de los años cincuenta decía que las sensaciones son procesos del cerebro, como el rayo es una descarga eléctrica. Tropezó con la realizabilidad múltiple. Los pulpos, los pájaros y las personas parecen sentir dolor con sistemas nerviosos muy distintos, así que el dolor no puede ser idéntico a una sola clase de proceso neuronal<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Referencia 22: Putnam, 1967. plato.stanford.edu.">22</a>]</sup>.

El *funcionalismo* respondió que un estado mental se define por su papel en el sistema, sea cual sea el material, y con eso la mente cabe en cualquier sustrato, incluido el silicio. Es la respuesta más popular entre los filósofos. En la encuesta, ante la pregunta sobre la conciencia, la eligió el 33%, frente al 22% del dualismo y el 13% de la teoría de la identidad.

Hoy lo más habitual es que los fisicalistas afronten el problema difícil con la *estrategia de los conceptos fenoménicos*, de Brian Loar y David Papineau. La brecha entre la experiencia y el cerebro es real, pero separa dos clases de conceptos y no dos clases de cosas. Unos se adquieren al tener la experiencia y otros, al estudiar la teoría.

Dos conceptos pueden señalar la misma cosa sin que seamos capaces de verlo, como pasó con «agua» y «H₂O».

Chalmers objeta con un dilema. Ese rasgo de los conceptos fenoménicos que debería explicar la brecha tiene explicación física o no la tiene. Si la tiene, no hay manera de explicar por qué iba a faltarle a un zombi; si no la tiene, el fisicalismo se ha rendido<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Referencia 23: Chalmers, 2007. consc.net.">23</a>]</sup>.

### Naturalismo biológico y misterianismo
{: id="biological-naturalism-and-mysterianism"}

Para el *naturalismo biológico* de John Searle, la conciencia es un fenómeno biológico real y subjetivo, causado por los procesos específicos del cerebro y tan propio de él como la liquidez es propia del agua. Para tenerla no basta con ejecutar el programa correcto<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Referencia 24: Searle, 1992. doi.org.">24</a>]</sup>.

Se le reprocha que nunca diga qué poderes causales del cerebro son los que importan. Si lo que importa es cómo están organizados, eso es funcionalismo con otro nombre. En espíritu se le acerca Anil Seth, para quien la experiencia hunde sus raíces en nuestra condición de seres vivos que se regulan a sí mismos, de «animales máquina».

El *misterianismo* de Colin McGinn es la versión modesta. Alguna propiedad natural del cerebro explica la conciencia, pero nuestra mente está «cognitivamente cerrada» a ella, como la de un perro al cálculo infinitesimal. «¿Cómo puede salir de una materia gris y pastosa una fenomenología en tecnicolor?»<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Referencia 25: McGinn, 1989. doi.org.">25</a>]</sup>. Es difícil de rebatir y difícil de aprovechar.

### Dualismo
{: id="dualism"}

El *dualismo de propiedades*, la postura del propio Chalmers, sostiene que las experiencias son rasgos fundamentales del mundo, ligados a la organización física por leyes de la naturaleza que aún no hemos encontrado. Algo parecido pasó cuando a la mecánica hubo que añadirle el electromagnetismo.

Su mayor problema es causal. Si la física está completa, a unas experiencias que no son físicas no les queda nada que hacer, y entonces lo que decimos de la experiencia no lo causa la experiencia.

El *epifenomenalismo* acepta esa consecuencia. La experiencia es un efecto del cerebro que no causa nada, como el silbato de una locomotora de vapor, según la imagen de Thomas Huxley. La respuesta de William James sigue en pie: la evolución no habría podido seleccionar una propiedad sin efectos.

El *dualismo de sustancias*, la idea de Descartes de que la mente es una cosa aparte, tiene defensores modernos, pero tropieza con lo que ya le preguntó por carta Isabel de Bohemia en 1643: ¿cómo podría una mente sin extensión mover un cuerpo extenso? Hoy se le objeta que todo efecto físico parece tener una causa física suficiente, con lo que a la mente no le queda trabajo.

### Panpsiquismo, monismo russelliano e idealismo
{: id="panpsychism-russellian-monism-and-idealism"}

El giro más sorprendente de la filosofía de la mente en los últimos tiempos ha sido el regreso del *panpsiquismo*, la tesis de que algunas entidades físicas fundamentales tienen, en palabras de Chalmers, estados mentales<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Referencia 26: Chalmers, 2015. consc.net.">26</a>]</sup>.

Su mejor argumento viene de Bertrand Russell y Arthur Eddington. La física describe lo que la masa y la carga *hacen*, su estructura y su dinámica, y calla sobre lo que *son* en sí mismas. La experiencia es la única naturaleza intrínseca que conocemos desde dentro, así que quizá sea ella la que tiene la estructura que la física describe.

Esto es el *monismo russelliano*, y Galen Strawson lo dijo sin rodeos: «Los fisicalistas de verdad tienen que aceptar que al menos algunos de los componentes últimos entrañan experiencia por su propia naturaleza»<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Referencia 27: Strawson, 2008. doi.org.">27</a>]</sup>. El panpsiquismo no dice que las piedras tengan sentimientos. Una piedra, igual que una multitud, no tiene por qué ser un sujeto.

El problema más duro, el de la *combinación*, lo señalan sus propios defensores. ¿Cómo se suman muchos sujetos diminutos hasta dar uno solo y grande, el que soy yo? Que existan cien sujetos no parece exigir que exista un sujeto ciento uno<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Referencia 28: Chalmers, 2017. doi.org.">28</a>]</sup>.

William James ya lo había dicho en 1890: por muy apretados que estén cien sentimientos, cada uno sigue «encerrado en su propia piel, sin ventanas, ignorante de lo que son y significan los demás». En la encuesta, el panpsiquismo fue la respuesta del 8% de los filósofos.

El *idealismo*, la idea de que la realidad es en el fondo mental, sobrevive en el «idealismo analítico» de Bernardo Kastrup, donde las mentes individuales son partes disociadas de una única conciencia universal. El problema de la combinación queda del revés: ¿cómo se parte en muchas una sola mente?

## Las teorías científicas de la conciencia
{: id="scientific-theories-of-consciousness"}

Los filósofos preguntan qué es la conciencia. Los neurocientíficos, qué actividad del cerebro distingue ver algo de no verlo cuando el estímulo es el mismo. Por ejemplo, una palabra que aparece tan poco tiempo que unas veces se ve y otras no, o dos imágenes distintas, una para cada ojo, que se disputan la percepción.

Las respuestas han crecido hasta convertirse en teorías, más de doscientas según un recuento<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Referencia 29: Kuhn, 2024. doi.org.">29</a>]</sup>. Las que más importan son seis.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/theories-light.png" width="760" alt="Dónde buscan la conciencia cuatro teorías. El hemisferio izquierdo visto de lado, cuatro veces. Espacio de trabajo global: nodos prefrontales y parietales. Información integrada: la zona caliente posterior, en la corteza occipital, temporal y parietal. Teorías de orden superior: la corteza prefrontal dorsolateral. Procesamiento recurrente: la corteza visual por sí sola" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/theories-dark.png" width="760" alt="Dónde buscan la conciencia cuatro teorías. El hemisferio izquierdo visto de lado, cuatro veces. Espacio de trabajo global: nodos prefrontales y parietales. Información integrada: la zona caliente posterior, en la corteza occipital, temporal y parietal. Teorías de orden superior: la corteza prefrontal dorsolateral. Procesamiento recurrente: la corteza visual por sí sola" loading="lazy">

Según la *teoría del espacio de trabajo neuronal global* (Bernard Baars, Stanislas Dehaene, Jean-Pierre Changeux), conocida por las siglas inglesas GNWT, el cerebro tiene en marcha muchos procesadores especializados e inconscientes. Una información se vuelve consciente cuando consigue entrar en un espacio de trabajo de capacidad limitada y se difunde a todos a la vez, lista para contarla, recordarla y hacer planes con ella ([Dehaene & Naccache, 2001](https://doi.org/10.1016/S0010-0277(00)00123-2)).

Se entra por una *ignición*, repentina y de todo o nada, en una red de la corteza prefrontal y parietal, unos 300 milisegundos después del estímulo. A los ingenieros el diseño les resultará familiar, porque Baars lo tomó de las arquitecturas de «pizarra» de los comienzos de la IA.

La *teoría de la información integrada*, o IIT (Giulio Tononi, Christof Koch), empieza por el otro extremo, por las propiedades que según ella tiene toda experiencia, y se pregunta cómo debe ser un sistema físico para tenerlas.

Su respuesta es que la conciencia *es* la estructura de causas y efectos máximamente irreducible de un sistema, que su cantidad es la información integrada, Φ, y que su sede en el cerebro es una «zona caliente posterior» de la corteza sensorial<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Referencia 30: Albantakis et al., 2023. doi.org.">30</a>]</sup>.

Las consecuencias son llamativas. Una red en la que la señal solo avanza tiene Φ = 0 por inteligente que sea, y una simple retícula de compuertas lógicas puede tener más Φ que un cerebro, cosa que Tononi aceptó cuando se la señaló el informático Scott Aaronson<sup class="cite">[<a href="#ref-31" id="cite-31" data-ref="31" aria-label="Referencia 31: Aaronson, 2014. scottaaronson.blog.">31</a>]</sup>. La teoría reconoce además que Φ no se puede calcular en ningún sistema realista.

Las *teorías de orden superior* (David Rosenthal, Hakwan Lau, Joseph LeDoux) dicen que un estado es consciente cuando uno se da cuenta, de la manera adecuada, de que está en él, por medio de una representación de ese mismo estado<sup class="cite">[<a href="#ref-32" id="cite-32" data-ref="32" aria-label="Referencia 32: Brown et al., 2019. doi.org.">32</a>]</sup>.

Para la *teoría del procesamiento recurrente* (Victor Lamme), la experiencia visual empieza cuando las áreas visuales superiores devuelven señales a las inferiores, sin que haga falta la corteza frontal. La primera pasada, veloz y hacia arriba por la jerarquía visual, es inconsciente ([Lamme & Roelfsema, 2000](https://doi.org/10.1016/S0166-2236(00)01657-X)).

El *procesamiento predictivo*, en la versión de Anil Seth, entiende la percepción como la mejor conjetura del cerebro sobre las causas de sus señales, una «alucinación controlada», y añade que las conjeturas más hondas versan sobre el estado del propio cuerpo<sup class="cite">[<a href="#ref-33" id="cite-33" data-ref="33" aria-label="Referencia 33: Seth &amp; Tsakiris, 2018. doi.org.">33</a>]</sup>.

Y la *teoría del esquema de la atención*, de Michael Graziano, dice que el cerebro construye un modelo simplificado de su propia atención, y que «el contenido de este modelo interno lleva al cerebro a concluir que tiene una experiencia subjetiva»<sup class="cite">[<a href="#ref-34" id="cite-34" data-ref="34" aria-label="Referencia 34: Graziano &amp; Webb, 2015. doi.org.">34</a>]</sup>. Es la prima científica del ilusionismo.

## El espacio de trabajo global contra la información integrada
{: id="testing-global-workspace-theory-against-integrated-information-theory"}

Tal como suelen ponerse a prueba las teorías de la conciencia, a cualquiera le resulta fácil cantar victoria, porque cada equipo hace los experimentos que le sugiere su teoría.

En 2018 la Templeton World Charity Foundation reunió a los partidarios de las dos teorías más influyentes, Tononi y Koch por la información integrada y Dehaene por el espacio de trabajo global, para hacer otra cosa. Acordaron de antemano tres predicciones en las que las teorías chocan y qué resultado contaría en contra de cada una, y dejaron que los datos los recogieran laboratorios neutrales<sup class="cite">[<a href="#ref-35" id="cite-35" data-ref="35" aria-label="Referencia 35: Melloni et al., 2023. doi.org.">35</a>]</sup>.

Los participantes miraban caras, objetos, letras y signos inventados con aspecto de letras, todo bien visible, entre medio segundo y segundo y medio cada vez. A 256 de ellos se les registró la actividad cerebral con fMRI, con MEG o con electrodos implantados, estos últimos en pacientes con epilepsia<sup class="cite">[<a href="#ref-2" id="cite-36" data-ref="2" aria-label="Referencia 2: Cogitate Consortium, 2025. doi.org.">2</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/cogitate-light.png" width="760" alt="Cómo el experimento Cogitate enfrentó a la IIT y a la GNWT. Primera predicción, dónde vive el contenido de la conciencia: según la IIT basta la corteza posterior; según la GNWT hace falta la prefrontal. El contenido se pudo decodificar atrás y añadir la corteza prefrontal no aportó nada; la IIT acierta y la GNWT queda a medias. Segunda, cuánto dura: la IIT predecía actividad posterior sostenida; la GNWT, ignición al aparecer y al desaparecer el estímulo. La duración quedó reflejada en pocos sitios, y la IIT acierta; ninguno de los 655 electrodos prefrontales mostró la ignición final, y la GNWT falla. Tercera, la conectividad: la IIT predecía una sincronía posterior sostenida, que no apareció, y falla; la GNWT, una sincronía breve a larga distancia, que la medida registrada de antemano no respaldó y un análisis exploratorio sí, y queda a medias" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/cogitate-dark.png" width="760" alt="Cómo el experimento Cogitate enfrentó a la IIT y a la GNWT. Primera predicción, dónde vive el contenido de la conciencia: según la IIT basta la corteza posterior; según la GNWT hace falta la prefrontal. El contenido se pudo decodificar atrás y añadir la corteza prefrontal no aportó nada; la IIT acierta y la GNWT queda a medias. Segunda, cuánto dura: la IIT predecía actividad posterior sostenida; la GNWT, ignición al aparecer y al desaparecer el estímulo. La duración quedó reflejada en pocos sitios, y la IIT acierta; ninguno de los 655 electrodos prefrontales mostró la ignición final, y la GNWT falla. Tercera, la conectividad: la IIT predecía una sincronía posterior sostenida, que no apareció, y falla; la GNWT, una sincronía breve a larga distancia, que la medida registrada de antemano no respaldó y un análisis exploratorio sí, y queda a medias" loading="lazy">

Las dos teorías acertaron en algo y fallaron en algo. A favor de la información integrada, el contenido de la experiencia se podía decodificar a partir de la corteza posterior, y añadir la prefrontal no ayudaba, como estaba previsto. Pero la sincronización sostenida dentro de la corteza posterior, que la teoría también anunciaba, no apareció.

En cuanto al espacio de trabajo global, la categoría del objeto sí se podía decodificar en la corteza prefrontal. Sin embargo, la teoría predecía una segunda ignición al desaparecer el estímulo, y «ninguno de los 655 electrodos midió el perfil temporal predicho por la GNWT». Además, la identidad y la orientación de las caras, que se veían con toda claridad, apenas dejaban rastro en la corteza prefrontal.

El consorcio lo resumió así: los resultados «concuerdan con algunas predicciones de la IIT y de la GNWT, y a la vez ponen seriamente en entredicho principios clave de ambas teorías».

De todo aquello salieron dos lecciones, y ninguna es la que querían los titulares. La primera es que el experimento comprobó dónde y cuándo debía haber actividad en el cerebro según cada teoría, y dejó sin tocar lo que cada una entiende por conciencia. Los teóricos, escribieron los autores, «podrían responder a los datos adversos modificando la implementación biológica propuesta y conservando el núcleo matemático o computacional».

La segunda es que las primeras noticias de prensa, que presentaron los resultados como un triunfo de la información integrada, movieron a 124 investigadores a firmar una carta que llamaba pseudociencia a la teoría. La disputa pública acabó en las páginas de *Nature Neuroscience*<sup class="cite">[<a href="#ref-36" id="cite-37" data-ref="36" aria-label="Referencia 36: IIT-Concerned et al., 2025. doi.org.">36</a>, <a href="#ref-37" id="cite-38" data-ref="37" aria-label="Referencia 37: Tononi et al., 2025. doi.org.">37</a>]</sup>.

Puede que importe más otro resultado que hizo menos ruido. Una onda cerebral llamada P3b, que aparece unos 300 ms después del estímulo, pasó durante mucho tiempo por ser la firma de la conciencia.

Cuando la gente veía los estímulos pero no tenía que informar de ellos, la onda se esfumaba: «encontramos una P3b clara cuando había que informar, y ninguna P3b en absoluto cuando no había que hacerlo»<sup class="cite">[<a href="#ref-38" id="cite-39" data-ref="38" aria-label="Referencia 38: Cohen et al., 2020. doi.org.">38</a>]</sup>. Quizá buena parte de lo que se tomó por el momento en que el cerebro cobra conciencia de algo fuera el momento en que se prepara para decirlo.

## Conciencia oculta en pacientes que no responden
{: id="covert-consciousness-in-unresponsive-patients"}

En una unidad de cuidados intensivos la pregunta deja de ser académica. En 2006 Adrian Owen y sus colegas metieron en el escáner a una mujer joven que cumplía los criterios clínicos del estado vegetativo y le pidieron que se imaginara jugando al tenis, y después recorriendo su casa.

En su cerebro se activaron las áreas motoras y espaciales que cabía esperar, «de una manera indistinguible de la de los voluntarios sanos»<sup class="cite">[<a href="#ref-39" id="cite-40" data-ref="39" aria-label="Referencia 39: Owen et al., 2006. doi.org.">39</a>]</sup>.

En 2024 un estudio de seis centros examinó a 353 adultos con trastornos de la conciencia. De los 241 que no daban ninguna respuesta visible a las órdenes, 60, uno de cada cuatro, hicieron las tareas de imaginación en la fMRI o el EEG<sup class="cite">[<a href="#ref-40" id="cite-41" data-ref="40" aria-label="Referencia 40: Bodien et al., 2024. doi.org.">40</a>]</sup>.

En ese grupo había también pacientes en coma y en estado de mínima conciencia, además de los del estado vegetativo, y a las pruebas se les escaparon muchos que sí podían responder. Aun así, uno de cada cuatro es mucha gente mal juzgada.

<img class="tfs-figure tfs-light" src="/assets/posts/theories-of-consciousness/es/patients-light.png" width="760" alt="Cuántos pacientes hicieron tareas mentales en el escáner o con un EEG. De 241 que no respondían a las órdenes junto a la cama, 60 hicieron las tareas de imaginación con fMRI o EEG. De 112 que sí respondían junto a la cama, solo 43 lo mostraron en esas pruebas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/theories-of-consciousness/es/patients-dark.png" width="760" alt="Cuántos pacientes hicieron tareas mentales en el escáner o con un EEG. De 241 que no respondían a las órdenes junto a la cama, 60 hicieron las tareas de imaginación con fMRI o EEG. De 112 que sí respondían junto a la cama, solo 43 lo mostraron en esas pruebas" loading="lazy">

Hay una prueba inspirada en la teoría de la información integrada, el *índice de complejidad perturbacional*, que va por otro camino. Golpea la corteza con un pulso magnético y mide en el EEG lo complejo que es el eco. Un cerebro consciente responde con una actividad extensa y a la vez variada; uno inconsciente, con una respuesta sencilla, local o uniforme<sup class="cite">[<a href="#ref-41" id="cite-42" data-ref="41" aria-label="Referencia 41: Casali et al., 2013. doi.org.">41</a>]</sup>.

En una muestra de referencia de 150 personas, despiertas, soñando, en sueño profundo y bajo distintos anestésicos, un único umbral de 0,31 separó los estados conscientes de los inconscientes sin equivocarse ni una vez. También detectó a 36 de 38 pacientes en estado de mínima conciencia<sup class="cite">[<a href="#ref-42" id="cite-43" data-ref="42" aria-label="Referencia 42: Casarotto et al., 2016. doi.org.">42</a>]</sup>.

Nueve de 43 pacientes con diagnóstico de estado vegetativo tenían una complejidad alta, indicio de que algunos podrían estar conscientes sin poder demostrarlo. El índice mide una capacidad y está calibrado con lo que la gente cuenta después. Que funcione no convierte en verdadera la teoría de la información integrada.

## ¿Puede ser consciente la IA?
{: id="can-ai-be-conscious"}

Cada una de las teorías anteriores da una respuesta distinta sobre los modelos de lenguaje, y por eso la cuestión no se puede resolver preguntándole al modelo.

Butlin, Long y diecisiete colegas tomaron las teorías compatibles con el *funcionalismo computacional*, el supuesto de que basta con el cómputo adecuado, y convirtieron cada una en «propiedades indicadoras»: procesamiento recurrente, espacio de trabajo global, supervisión de orden superior, esquema de la atención, procesamiento predictivo, agencia y cuerpo.

Repasaron los sistemas actuales con la lista en la mano y concluyeron: «Nuestro análisis indica que ningún sistema de IA actual es consciente». A renglón seguido añadían que «no hay barreras técnicas evidentes para construir sistemas de IA que satisfagan estos indicadores»<sup class="cite">[<a href="#ref-43" id="cite-44" data-ref="43" aria-label="Referencia 43: Butlin et al., 2023. arxiv.org.">43</a>]</sup>.

Chalmers le puso números a su incertidumbre, con el aviso de que eran solo ilustrativos. Daba menos de un 10% a los modelos de lenguaje actuales, y un 25% o más a que en una década haya sistemas ampliados, con sentidos, memoria, espacio de trabajo y agencia, que sean conscientes<sup class="cite">[<a href="#ref-44" id="cite-45" data-ref="44" aria-label="Referencia 44: Chalmers, 2023. arxiv.org.">44</a>]</sup>.

La teoría de la información integrada da la respuesta contraria, y por otra razón. Una computadora convencional «no experimentaría casi nada», calcule lo que calcule, porque lo que cuenta es la estructura causal del hardware, y el software da igual<sup class="cite">[<a href="#ref-45" id="cite-46" data-ref="45" aria-label="Referencia 45: Tononi &amp; Koch, 2015. doi.org.">45</a>]</sup>.

Seth sostiene que la conciencia quizá dependa de estar vivo, de modo que «una conciencia artificial real es improbable por los caminos actuales»<sup class="cite">[<a href="#ref-46" id="cite-47" data-ref="46" aria-label="Referencia 46: Seth, 2025. doi.org.">46</a>]</sup>. En octubre de 2026, Block, Tononi y él escribieron juntos que, en los sistemas digitales de ahora, la conciencia de la IA les parece «extraordinariamente improbable»<sup class="cite">[<a href="#ref-47" id="cite-48" data-ref="47" aria-label="Referencia 47: Seth et al., 2026. doi.org.">47</a>]</sup>.

Mientras tanto, la parte funcional no se está quieta. En julio de 2026 unos investigadores de interpretabilidad de Anthropic informaron de que los modelos de lenguaje «mantienen un conjunto pequeño y privilegiado de representaciones con algunos de los rasgos funcionales del acceso consciente», algo semejante a un espacio de trabajo global<sup class="cite">[<a href="#ref-48" id="cite-49" data-ref="48" aria-label="Referencia 48: Gurnee et al., 2026. arxiv.org.">48</a>]</sup>.

Eso atañe al acceso, la primera de las dos conciencias de Block, y nada dice de la experiencia. Es justo la clase de hallazgo que cada bando leerá a su manera: como un paso hacia la conciencia de las máquinas, como algo que no tiene que ver con ella o como un modelo de cómo un sistema llega a creerse consciente.

Esta última lectura es la que recomienda el propio Chalmers como terreno común. El *metaproblema* de la conciencia es «el problema de explicar por qué pensamos que hay un problema de la conciencia»<sup class="cite">[<a href="#ref-21" id="cite-50" data-ref="21" aria-label="Referencia 21: Chalmers, 2018. consc.net.">21</a>]</sup>.

Es un problema fácil, una pregunta sobre conducta y mecanismos, y ahora se puede estudiar en las máquinas. ¿Por qué unos sistemas entrenados con textos humanos dicen que tienen vida interior, y qué hay dentro de ellos que los lleva a decirlo?

Chalmers escribió que, si fuera materialista, sería ilusionista. Un ilusionista diría que, una vez contestado el metaproblema, no queda nada más que contestar.

## Qué puede concluir un fisicalista
{: id="what-a-physicalist-can-conclude"}

Me parecen razonables cinco conclusiones.

El problema difícil no se arregla reuniendo más datos. Consiste en que explicar todas las funciones del cerebro, que es el oficio de la neurociencia, deja sin responder por qué esas funciones se sienten.

Uno puede negar que esa sea una pregunta aparte, como los fisicalistas de tipo A, pero entonces la negación es su teoría de la conciencia, y más vale estar dispuesto a defenderla.

Declararse fisicalista es tomar una decisión, y con eso todavía no se tiene una teoría. Falta elegir si la conciencia es la función del cerebro o su biología, si el problema difícil es real y qué hacer con él, y de esa elección depende lo que uno piense de las máquinas.

Los experimentos mentales no demuestran nada, pero ayudan a encontrar la propia postura. El de la habitación de Mary acabó convirtiendo a su autor. El de los qualia que se desvanecen, que defiende la conciencia de silicio, lo ideó un dualista.

La ciencia avanza, sobre todo a base de descartar. Informar de una experiencia no es tenerla, no está nada claro que el contenido viva en la corteza prefrontal, y ninguna de las dos teorías que se sometieron a la primera prueba registrada de antemano salió intacta.

Las preguntas prácticas, qué pacientes tienen conciencia y si alguna vez podría tenerla una máquina, no van a esperar a que se resuelva la filosófica. Lo mejor que podemos hacer es tener claro en qué teoría se apoya cada respuesta.

El código de las figuras está en [articles/consciousness](https://github.com/mlsamurai/articles/tree/main/consciousness).

## Fuentes
{: id="references"}

1. {:#ref-1} Lenharo, 2023. [doi.org](https://doi.org/10.1038/d41586-023-02120-8). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Cogitate Consortium, 2025. [doi.org](https://doi.org/10.1038/s41586-025-08888-1). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Nagel, 1974. [doi.org](https://doi.org/10.2307/2183914). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Chalmers, 1995. [consc.net](https://consc.net/papers/facing.html). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Levine, 1983. [informationphilosopher.com](https://informationphilosopher.com/solutions/philosophers/levine/Explanatory_Gap.pdf). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Block, 1995. [doi.org](https://doi.org/10.1017/S0140525X00038188). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Smart, 1959. [doi.org](https://doi.org/10.2307/2182164). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Chalmers, 2003. [consc.net](https://consc.net/papers/nature.pdf). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Bourget & Chalmers, 2023. [doi.org](https://doi.org/10.3998/phimp.2109). <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Jackson, 1982. [doi.org](https://doi.org/10.2307/2960077). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Jackson, 1986. [doi.org](https://doi.org/10.2307/2026143). <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Loar, 1990. [doi.org](https://doi.org/10.2307/2214188). <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Nida-Rümelin & O Conaill, 2024. [plato.stanford.edu](https://plato.stanford.edu/entries/qualia-knowledge/). <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Chalmers, 1996. [global.oup.com](https://global.oup.com/academic/product/the-conscious-mind-9780195117899). <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Kirk, 2023. [plato.stanford.edu](https://plato.stanford.edu/entries/zombies/). <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Kripke, 1980. [hup.harvard.edu](https://www.hup.harvard.edu/books/9780674598461). <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Byrne, 2025. [plato.stanford.edu](https://plato.stanford.edu/entries/qualia-inverted/). <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Block, 1980. [doi.org](https://doi.org/10.4159/harvard.9780674594623.c31). <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Frankish, 2016. [keithfrankish.com](https://keithfrankish.com/eprints/Frankish_2016_Illusionism_as_a_theory_of_consciousness_eprint.pdf). <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Dennett, 1988. [doi.org](https://doi.org/10.1093/acprof:oso/9780198522379.003.0003). <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Chalmers, 2018. [consc.net](https://consc.net/papers/metaproblem.pdf). <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Putnam, 1967. [plato.stanford.edu](https://plato.stanford.edu/entries/multiple-realizability/). <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Chalmers, 2007. [consc.net](https://consc.net/papers/pceg.pdf). <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Searle, 1992. [doi.org](https://doi.org/10.7551/mitpress/5834.001.0001). <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} McGinn, 1989. [doi.org](https://doi.org/10.1093/mind/XCVIII.391.349). <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Chalmers, 2015. [consc.net](https://consc.net/papers/panpsychism.pdf). <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Strawson, 2008. [doi.org](https://doi.org/10.1093/acprof:oso/9780199267422.003.0003). <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Chalmers, 2017. [doi.org](https://doi.org/10.1093/acprof:oso/9780199359943.003.0008). <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Kuhn, 2024. [doi.org](https://doi.org/10.1016/j.pbiomolbio.2023.12.003). <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Albantakis et al., 2023. [doi.org](https://doi.org/10.1371/journal.pcbi.1011465). <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Aaronson, 2014. [scottaaronson.blog](https://scottaaronson.blog/?p=1823). <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Brown et al., 2019. [doi.org](https://doi.org/10.1016/j.tics.2019.06.009). <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Seth & Tsakiris, 2018. [doi.org](https://doi.org/10.1016/j.tics.2018.08.008). <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Graziano & Webb, 2015. [doi.org](https://doi.org/10.3389/fpsyg.2015.00500). <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Melloni et al., 2023. [doi.org](https://doi.org/10.1371/journal.pone.0268577). <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} IIT-Concerned et al., 2025. [doi.org](https://doi.org/10.1038/s41593-025-01881-x). <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Tononi et al., 2025. [doi.org](https://doi.org/10.1038/s41593-025-01880-y). <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} Cohen et al., 2020. [doi.org](https://doi.org/10.1523/JNEUROSCI.0120-20.2020). <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} Owen et al., 2006. [doi.org](https://doi.org/10.1126/science.1130197). <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} Bodien et al., 2024. [doi.org](https://doi.org/10.1056/NEJMoa2400645). <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
41. {:#ref-41} Casali et al., 2013. [doi.org](https://doi.org/10.1126/scitranslmed.3006294). <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
42. {:#ref-42} Casarotto et al., 2016. [doi.org](https://doi.org/10.1002/ana.24779). <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
43. {:#ref-43} Butlin et al., 2023. [arxiv.org](https://arxiv.org/abs/2308.08708). <a class="ref-back" href="#cite-44" aria-label="Volver al texto">&#8617;</a>
44. {:#ref-44} Chalmers, 2023. [arxiv.org](https://arxiv.org/abs/2303.07103). <a class="ref-back" href="#cite-45" aria-label="Volver al texto">&#8617;</a>
45. {:#ref-45} Tononi & Koch, 2015. [doi.org](https://doi.org/10.1098/rstb.2014.0167). <a class="ref-back" href="#cite-46" aria-label="Volver al texto">&#8617;</a>
46. {:#ref-46} Seth, 2025. [doi.org](https://doi.org/10.1017/S0140525X25000032). <a class="ref-back" href="#cite-47" aria-label="Volver al texto">&#8617;</a>
47. {:#ref-47} Seth et al., 2026. [doi.org](https://doi.org/10.1038/d41586-026-03313-7). <a class="ref-back" href="#cite-48" aria-label="Volver al texto">&#8617;</a>
48. {:#ref-48} Gurnee et al., 2026. [arxiv.org](https://arxiv.org/abs/2607.15495). <a class="ref-back" href="#cite-49" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
