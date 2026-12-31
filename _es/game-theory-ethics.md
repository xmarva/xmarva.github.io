---
layout: post
lang: es
permalink: /es/blog/2026/game-theory-ethics/
title: "¿Es racional ser bueno?"
date: 2025-12-11 12:00:00
last_updated: 2026-12-30
description: "Glaucón, el Necio de Hobbes y los granjeros de Hume frente al dilema del prisionero: cuándo conviene cooperar, qué virtudes ganan y cuánto perdonar"
seo_description: "Platón, Hobbes y Hume leídos con el dilema del prisionero: cuándo es racional cooperar, qué virtudes compensan y qué no puede resolver la teoría de juegos."
tags: [game-theory, ethics, philosophy, cooperation, prisoners-dilemma]
categories: philosophy
featured: false
thumbnail: /assets/posts/game-theory-ethics/es/cover.png
og_image: https://modelsofmind.com/assets/posts/game-theory-ethics/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Dice Glaucón en la *República* que la gente es justa solo por miedo a que la agravien, y que cualquiera se volvería injusto con un anillo que lo hiciera invisible. Su desafío tiene la estructura del dilema del prisionero: haga lo que haga el otro, traicionar da más. La teoría de juegos le responde en parte.

Para quien espera volver a encontrarse con los demás, sabe que lo observan y no puede estar seguro de que el anillo le funcione siempre, la justicia es muy a menudo la elección racional. Los modelos dicen incluso qué clase de justicia: amable, firme, indulgente con medida y clara.

Dejan sin contestar lo que Glaucón preguntaba de verdad, si la justicia es buena en sí misma para alguien a quien el anillo no le falla nunca.

</aside>

En el segundo libro de la *República* de Platón, Glaucón le plantea a Sócrates un desafío al que la filosofía moral no ha dejado de responder desde entonces. Si la gente alaba la justicia, dice, es por lo que trae consigo; por ella misma no la alaba nadie.

Si de nosotros dependiera, todos preferiríamos agraviar a los demás y salir impunes. Nos conformamos con la justicia porque el miedo a que nos agravien puede más que el gusto de agraviar.

La justicia, según esto, es «un término medio, un compromiso entre lo mejor de todo, que es cometer injusticia sin recibir castigo, y lo peor de todo, que es sufrirla sin poder vengarse» (*República* 359a)<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Plato. Republic, book II, 358e–360d. Translated by B. Jowett. Project Gutenberg #1497.">1</a>]</sup>.

Para ilustrarlo cuenta la historia de Giges, un pastor que encuentra un anillo que lo vuelve invisible y lo usa para seducir a la reina, matar al rey y quedarse con el trono.

Si les dieran un anillo así a un hombre justo y a otro injusto, dice Glaucón, acabarían haciendo lo mismo, porque «no cabe imaginar a nadie de temple tan férreo que se mantuviera firme en la justicia», y «allí donde uno cree que puede ser injusto sin peligro, es injusto» (360b–c).

El argumento de Glaucón tiene una estructura, y la estructura tiene nombre. Veintitrés siglos después de la *República*, los matemáticos de la teoría de juegos la encontraron en una tabla de dos por dos y la llamaron dilema del prisionero.

La tabla convirtió la vieja pregunta en otra más precisa: en qué condiciones es racional ser justo, y con qué clase de justicia.

Este ensayo sigue las respuestas que da la teoría de juegos, desde Hobbes hasta las simulaciones evolutivas, y señala el punto donde se acaban. Los modelos son tan pequeños que se pueden calcular con exactitud, y casi todas las figuras salen de esos cálculos o de una simulación.

## 1. El dilema del prisionero
{: id="1-the-prisoners-dilemma"}

Dos personas pueden hacer algo la una por la otra, algo que cuesta: cumplir una promesa, compartir el mérito, devolver un favor. Si lo hacen las dos, las dos salen ganando.

Si una lo hace y la otra no, la que no lo hizo queda mejor que en ningún otro caso y la que sí lo hizo, peor que en ninguno. Si no lo hace ninguna, las dos pierden lo que podrían haber tenido juntas.

La teoría de juegos llama a esta estructura *dilema del prisionero*, por una historia que contó Albert Tucker en 1950 para ilustrar un juego que Merrill Flood y Melvin Dresher habían inventado unos meses antes en la RAND Corporation<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Flood, M. M. (1952). Some Experimental Games. RAND Research Memorandum RM-789-1.">2</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/dilemma-light.png" width="760" alt="El dilema del prisionero con los pagos de Axelrod. Si los dos cooperan, 3 puntos para cada uno. Si usted coopera y el otro traiciona, 0 para usted y 5 para el otro; si usted traiciona y el otro coopera, al revés. Si los dos traicionan, 1 para cada uno. Haga lo que haga el otro, traicionar le da más a usted, y dos jugadores que razonan así se quedan con 1 cada uno" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/dilemma-dark.png" width="760" alt="El dilema del prisionero con los pagos de Axelrod. Si los dos cooperan, 3 puntos para cada uno. Si usted coopera y el otro traiciona, 0 para usted y 5 para el otro; si usted traiciona y el otro coopera, al revés. Si los dos traicionan, 1 para cada uno. Haga lo que haga el otro, traicionar le da más a usted, y dos jugadores que razonan así se quedan con 1 cada uno" loading="lazy">

Lo único que importa es el orden de los cuatro resultados. El mejor es la *tentación* de aprovecharse del otro; le siguen la *recompensa* de la cooperación mutua y el *castigo* de la traición mutua, y el peor es la *paga del incauto*. Con las iniciales inglesas de los cuatro nombres queda así:

$$T > R > P > S, \qquad 2R > T + S.$$

La segunda condición dice que explotarse por turnos sale peor que cooperar, de modo que lo mejor que los dos jugadores dejan escapar es la cooperación. Los números de la tabla, $$T = 5$$, $$R = 3$$, $$P = 1$$, $$S = 0$$, son los que usó Robert Axelrod, y con ellos sigo en el resto del ensayo.

El razonamiento que sigue es corto y, dentro de sus supuestos, impecable. Haga lo que haga el otro, a usted le va mejor si traiciona: $$5 > 3$$ si el otro coopera, $$1 > 0$$ si no. Traicionar es una *estrategia dominante*, y dos jugadores que se dan cuenta acaban con 1 punto cada uno cuando sobre la mesa había 3 para cada uno.

El resultado es un equilibrio de Nash, porque ninguno gana nada si cambia él solo, y para los dos es peor que otro resultado que tenían al alcance. Cada uno ha razonado bien por su cuenta, y el final les parece a los dos un fracaso.

<p class="flow"><span>traicionar da más, haga lo que haga el otro</span><span>los dos traicionan</span><span>1 punto cada uno en vez de 3</span></p>

Es el compromiso de Glaucón en miniatura. Lo que más querría cada uno es agraviar al otro impunemente, y lo que más teme es que lo agravien a él. La justicia, que aquí es la cooperación mutua, es un acuerdo que los dos firmarían encantados y que ninguno tiene motivos para cumplir.

## 2. Hobbes cambia el juego
{: id="2-hobbes-changing-the-game"}

En esa misma estructura vio Thomas Hobbes la condición de la humanidad sin gobierno.

En el estado de naturaleza, donde nadie puede fiarse de que los demás se contengan, todos tienen motivos para golpear primero. El resultado es una guerra de todos contra todos en la que «no hay lugar para la industria, porque su fruto es incierto», y la vida del hombre es «solitaria, pobre, tosca, embrutecida y breve» (*Leviatán*, cap. 13)<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Hobbes, T. (1651). Leviathan, chapters 13, 15 and 17 (pp. 62, 72–73 and 85 of the first edition). Project Gutenberg #3207.">3</a>]</sup>.

Hobbes le dio además a la postura de Glaucón su voz más afilada. «Dijo el Necio en su corazón: no existe la justicia». Y según él, «hacer o no hacer pactos, cumplirlos o no cumplirlos, no va contra la razón cuando redunda en provecho propio» (cap. 15). Este Necio es el jugador que ha descubierto que traicionar es la estrategia dominante.

Hobbes no le reprocha ningún error de lógica en el caso aislado. Le contesta que el suyo no es un caso aislado.

Quien rompe un pacto y declara que puede hacerlo con razón «no puede ser admitido en ninguna sociedad que se una para la paz y la defensa, si no es por error de quienes lo admiten», y «si lo abandonan o lo expulsan de la sociedad, perece» (cap. 15).

La traición del Necio es una sola jugada, pero les cuenta a todos qué clase de jugador es, y el resto de la partida se juega sabiéndolo.

Aun así, para acabar con la guerra de todos contra todos Hobbes no se fía de los argumentos. Su remedio es una institución:

<blockquote class="pull" markdown="1">
Los pactos, sin la espada, no son más que palabras, y no tienen fuerza para darle a nadie la menor seguridad.

<cite>Thomas Hobbes, *Leviatán*, cap. 17</cite>
</blockquote>

El soberano no convence a los jugadores de que cooperen. Les cambia los pagos, y traicionar deja de compensar. En el idioma de la teoría de juegos, la solución de Hobbes consiste en que el juego deje de ser un dilema del prisionero.

El remedio funciona, y de él descienden los Estados modernos, los tribunales y los contratos. Pero deja intacta la pregunta de Glaucón. Con él se entiende que la gente cumpla sus promesas cuando alguien la vigila, cosa que Glaucón nunca puso en duda. Él preguntaba por el anillo.

## 3. ¿Puede ser racional cooperar en un encuentro único?
{: id="3-can-cooperation-in-a-single-encounter-be-rational"}

Algunos filósofos han sostenido que el razonamiento mismo de la dominancia es erróneo, o al menos incompleto, aunque los dos jugadores se vean una sola vez y ningún soberano los mire.

El primer argumento viene de Kant. Su imperativo categórico dice: «Obra solo según una máxima tal que puedas querer al mismo tiempo que se convierta en ley universal» (*Fundamentación de la metafísica de las costumbres*, Ak 4:421)<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Kant, I. (1785). Groundwork of the Metaphysics of Morals, Ak 4:421–422. Translated by T. K. Abbott as Fundamental Principles of the Metaphysic of Morals. Project Gutenberg #5682.">4</a>]</sup>.

Uno de los ejemplos que pone se parece mucho al dilema. Un hombre pide dinero prestado y promete algo que sabe que no va a cumplir.

Si todo el mundo actuara según esa máxima, «la promesa misma se volvería imposible, y con ella el fin que se persigue al hacerla, porque nadie creería que se le ha prometido nada» (Ak 4:422).

La máxima del traidor, aceptar la cooperación ajena y no devolver ninguna, tiene la misma forma. Solo funciona como excepción; convertida en ley universal, destruye la cooperación de la que vive.

En 1983 el científico cognitivo Douglas Hofstadter sacó de una idea emparentada un argumento sobre el juego mismo. Sus pensadores *superracionales*, «por definición recursiva, incluyen en sus cálculos el hecho de pertenecer a un grupo de pensadores superracionales»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Hofstadter, D. R. (1983). Dilemmas for superrational thinkers, leading up to a luring lottery. Scientific American, 248(6), 14–28. Reprinted in Metamagical Themas (1985), ch. 30.">5</a>]</sup>.

Dos jugadores así saben que llegarán a la misma conclusión, de modo que en realidad solo les quedan abiertos los dos resultados de la diagonal, y de ellos el mejor es la cooperación mutua.

David Lewis mostró que esta discusión es un caso particular de otra más honda, que divide a la teoría de la decisión: «El dilema del prisionero es un problema de Newcomb, o más bien dos problemas de Newcomb, uno al lado del otro, a razón de uno por prisionero»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Lewis, D. (1979). Prisoners&#x27; dilemma is a Newcomb problem. Philosophy &amp; Public Affairs, 8(3), 235–240.">6</a>]</sup>.

En el *problema de Newcomb* hay dos cajas, una transparente, con mil dólares dentro, y otra opaca. Un predictor muy fiable ha metido en la opaca un millón de dólares si predijo que usted se llevaría solo esa, y la ha dejado vacía si predijo que se llevaría las dos.

Si el otro jugador razona como usted, su jugada ocupa el lugar de la predicción. Lo que usted elija no causa lo que elija él, pero es un indicio muy bueno de lo que elegirá.

La *teoría evidencial de la decisión*, que elige el acto que da las mejores noticias sobre el resultado, recomienda llevarse solo la caja opaca, y cooperar.

La *teoría causal de la decisión*, que elige el acto con las mejores consecuencias causales, recomienda llevarse las dos cajas, y traicionar, porque nada de lo que usted haga ahora cambia lo que hay en la caja ni lo que hace el otro. Los filósofos llevan ya medio siglo sin ponerse de acuerdo en cuál de las dos teorías es la buena.

David Gauthier tomó otro camino<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Gauthier, D. (1986). Morals by Agreement. Clarendon Press. Chapter VI.">7</a>]</sup>. En vez de preguntarse qué acto es racional, se preguntó qué *disposición* es racional tener. El *maximizador directo* elige siempre el acto con el mejor resultado esperado; el *maximizador restringido* coopera con quienes están dispuestos a cooperar y traiciona a los demás.

Supongamos que las disposiciones son *translúcidas*, es decir, que los demás pueden notar, al menos a veces, qué clase de persona es uno. Entonces a los maximizadores restringidos les ofrecen cooperación y a los directos no, y les va mejor a los restringidos. De ahí que elegir una disposición racional pueda exigir actos que no serían racionales tomados de uno en uno.

Los críticos han señalado que el argumento solo vale en la medida en que las disposiciones se vean de verdad. Eso acerca a Gauthier a la idea siguiente, la de que cooperar es racional porque el encuentro, en realidad, no es único.

## 4. La sombra del futuro
{: id="4-the-shadow-of-the-future"}

David Hume encontró el problema en el campo, entre dos granjeros (*Tratado de la naturaleza humana* 3.2.5.8)<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Hume, D. (1739–40). A Treatise of Human Nature, book 3, part 2, sections 2 and 5. Hume Texts Online.">8</a>]</sup>:

> Tu trigo está maduro hoy; el mío lo estará mañana. Nos conviene a los dos que yo trabaje hoy contigo y que tú me ayudes mañana. No te tengo afecto, y sé que tampoco tú me lo tienes a mí. No me tomaré, pues, ninguna molestia por tu bien; y si trabajara contigo por el mío, con la esperanza de que me devolvieras el favor, sé que me llevaría un desengaño y que en vano confiaría en tu gratitud. Así que te dejo trabajar solo, y tú me tratas de la misma manera. Cambian las estaciones, y los dos perdemos la cosecha por falta de confianza y seguridad mutuas.

Los granjeros de Hume son gente prudente, sin ninguna maldad, y la prudencia los arruina a los dos. Lo que puede salvarlos, sin necesidad de soberano, es la expectativa de seguir tratándose.

«Así aprendo», escribe Hume, «a prestarle un servicio a otro sin tenerle verdadero afecto, porque preveo que me lo devolverá con la esperanza de recibir otro semejante» (3.2.5.9).

La promesa, para Hume, es una convención que hace pública esa expectativa. Quien promete «se somete al castigo de que nunca vuelvan a confiar en él si no cumple» (3.2.5.10).

La teoría de juegos lo dice con números. Supongamos que después de cada ronda hay otra con probabilidad $$w$$, de modo que una relación dura en promedio $$1/(1 - w)$$ rondas. Ahora una estrategia puede tener en cuenta lo que el otro hizo antes.

La más sencilla de las que lo hacen, el *toma y daca* (*tit for tat*), empieza cooperando y después copia la última jugada del otro. Contra ella, una traición gana $$T$$ hoy y se paga mañana con un castigo, y cooperar compensa si y solo si

$$w \;\ge\; \max\!\left(\frac{T - R}{T - P},\; \frac{T - R}{R - S}\right) = \frac{2}{3}.$$

El primer término le quita la ventaja a quien traiciona siempre; el segundo, a quien traiciona y hace las paces por turnos<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Axelrod, R., &amp; Hamilton, W. D. (1981). The evolution of cooperation. Science, 211(4489), 1390–1396.">9</a>]</sup>. Axelrod llamó a $$w$$ la *sombra del futuro*<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Axelrod, R. (1984). The Evolution of Cooperation. Basic Books. Chapter 4, The live-and-let-live system in trench warfare in World War I, pp. 73–87.">10</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/shadow-light.png" width="760" alt="Frente al toma y daca, traicionar solo compensa cuando el futuro es corto. Puntos por ronda según w, la probabilidad de que haya otra ronda. Cooperar da 3. Traicionar siempre da 5 − 4w y gana mientras w no llega a 1/2; traicionar y hacer las paces por turnos da 5/(1 + w) y gana mientras w no llega a 2/3. Por encima de 2/3, lo mejor es cooperar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/shadow-dark.png" width="760" alt="Frente al toma y daca, traicionar solo compensa cuando el futuro es corto. Puntos por ronda según w, la probabilidad de que haya otra ronda. Cooperar da 3. Traicionar siempre da 5 − 4w y gana mientras w no llega a 1/2; traicionar y hacer las paces por turnos da 5/(1 + w) y gana mientras w no llega a 2/3. Por encima de 2/3, lo mejor es cooperar" loading="lazy">

El ejemplo más llamativo viene de la Primera Guerra Mundial. En los tramos tranquilos del frente occidental, batallones británicos y alemanes que pasaban semanas enteras frente a frente dejaron de intentar matarse sin haber negociado nada.

Un oficial del Estado Mayor británico se quedó «atónito al ver a soldados alemanes que se paseaban a tiro de fusil detrás de sus propias líneas. Nuestros hombres no parecían hacerles caso… Estaba claro que aquella gente no se había enterado de que había una guerra. Al parecer, los dos bandos creían en la política de “vive y deja vivir”»<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Ashworth, T. (1980). Trench Warfare 1914–1918: The Live and Let Live System. Macmillan.">11</a>, <a href="#ref-10" id="cite-12" data-ref="10" aria-label="Referencia 10: Axelrod, R. (1984). The Evolution of Cooperation. Basic Books. Chapter 4, The live-and-let-live system in trench warfare in World War I, pp. 73–87.">10</a>]</sup>.

Un día cayó por error una salva, y un alemán se subió al parapeto y gritó: «Lo sentimos mucho; esperamos que no haya heridos. La culpa no es nuestra, es de esa maldita artillería prusiana».

La tregua se acabó cuando los cuarteles generales ordenaron incursiones, cuyo resultado sí podían comprobar: «No había manera eficaz de fingir una incursión que no se había hecho».

De aquí salen dos lecciones filosóficas, y la segunda es la menos cómoda. La primera es que, para saber si cooperar es racional, hay que mirar la estructura de la relación tanto como a las personas que hay en ella. La misma persona tiene más razones para cumplirle una promesa a un vecino que a un desconocido en un aeropuerto.

La segunda es que el juego repetido *permite* la cooperación, pero no la *elige*. Los teoremas que demuestran que cooperar puede ser un equilibrio de un juego repetido, conocidos en conjunto como teorema popular (*folk theorem*), demuestran también que puede serlo casi cualquier conducta, incluidas la traición mutua para siempre y muchos arreglos desiguales entre un extremo y otro.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La racionalidad por sí sola no basta para saber qué harán juntas unas personas racionales. Hace falta algo más, una convención, una norma, una historia compartida, que escoja un equilibrio entre muchos, y en ese algo vive buena parte de la moral.
</div>

## 5. Qué carácter conviene tener
{: id="5-which-character-is-rational"}

Si muchas estrategias pueden sostener la cooperación, ¿a cuáles les va bien? Axelrod pidió programas a economistas, psicólogos, matemáticos y especialistas en teoría de juegos, y los puso a jugar todos contra todos<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Referencia 12: Axelrod, R. (1980a). Effective choice in the prisoner&#x27;s dilemma. Journal of Conflict Resolution, 24(1), 3–25.">12</a>]</sup>.

Ganó «la más sencilla de todas las estrategias presentadas», el toma y daca, que había enviado el psicólogo Anatol Rapoport<sup class="cite">[<a href="#ref-9" id="cite-14" data-ref="9" aria-label="Referencia 9: Axelrod, R., &amp; Hamilton, W. D. (1981). The evolution of cooperation. Science, 211(4489), 1390–1396.">9</a>]</sup>. En un segundo torneo, 62 participantes que ya lo sabían intentaron derrotarlo, y volvió a ganar<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Referencia 13: Axelrod, R. (1980b). More effective choice in the prisoner&#x27;s dilemma. Journal of Conflict Resolution, 24(3), 379–403.">13</a>]</sup>.

Hace poco se repitió ese segundo torneo con el código original de Axelrod y 25 000 semillas aleatorias, y el toma y daca ganó con cerca del 63% de ellas<sup class="cite">[<a href="#ref-14" id="cite-16" data-ref="14" aria-label="Referencia 14: Knight, V., Campbell, O., Harper, M., Gaffney, T. J., &amp; Glynatsi, N. E. (2025). Reviving, reproducing, and revisiting Axelrod&#x27;s second tournament. arXiv:2510.15438.">14</a>]</sup>, así que su victoria es una tendencia y no llega a ley. Este es un torneo pequeño del mismo tipo, con doce estrategias clásicas:

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/tournament-light.png" width="760" alt="Ganar partidas y ganar el torneo son cosas distintas. Partidas ganadas y puntos medios por ronda de doce estrategias. La ZD generosa saca la puntuación más alta, 2,50, sin ganar ninguna partida, y las seis que nunca traicionan primero ocupan los seis primeros puestos aunque casi no ganan partidas. La que traiciona siempre gana 9 de 11 y saca 2,05; Joss queda en último lugar, con 1,87" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/tournament-dark.png" width="760" alt="Ganar partidas y ganar el torneo son cosas distintas. Partidas ganadas y puntos medios por ronda de doce estrategias. La ZD generosa saca la puntuación más alta, 2,50, sin ganar ninguna partida, y las seis que nunca traicionan primero ocupan los seis primeros puestos aunque casi no ganan partidas. La que traiciona siempre gana 9 de 11 y saca 2,05; Joss queda en último lugar, con 1,87" loading="lazy">

<p class="takeaway" markdown="1">Las seis estrategias que nunca traicionan primero ocupan los seis primeros puestos. La que traiciona siempre gana nueve de sus once partidas y acaba en el noveno.</p>

Entre las seis apenas ganan partidas. El *Extorsionador*, una de las estrategias de determinante cero (ZD) que encontraron William Press y Freeman Dyson en 2012, está construido para no sacar nunca menos que su rival<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Referencia 15: Press, W. H., &amp; Dyson, F. J. (2012). Iterated Prisoner&#x27;s Dilemma contains strategies that dominate any evolutionary opponent. PNAS, 109(26), 10409–10413.">15</a>]</sup>.

No pierde ninguna partida y acaba undécimo. Su gemela generosa, construida para no sacar nunca más que su rival, no gana ninguna y acaba primera<sup class="cite">[<a href="#ref-16" id="cite-18" data-ref="16" aria-label="Referencia 16: Stewart, A. J., &amp; Plotkin, J. B. (2013). From extortion to generosity, evolution in the Iterated Prisoner&#x27;s Dilemma. PNAS, 110(38), 15348–15353.">16</a>]</sup>.

Axelrod lo explica por la manera de responder del toma y daca. En ninguna partida puede sacar más que su rival, porque devuelve las traiciones de una en una y siempre después de recibirlas. Si ganó los torneos de Axelrod, fue porque le iba razonablemente bien con todo el mundo. En el mío, tan pequeño, queda solo cuarto, detrás de las dos estrategias generosas y de *cooperar siempre*. Quién gana depende de quién más juega.

Su consejo, «No tenga envidia», aclara con quién es racional compararse. Los puntos propios se miden con los de quienes están en la misma posición, y los de la persona de enfrente no cuentan.

Axelrod resumió el carácter ganador en cuatro rasgos, «amable, pronto a la represalia, indulgente y claro»<sup class="cite">[<a href="#ref-10" id="cite-19" data-ref="10" aria-label="Referencia 10: Axelrod, R. (1984). The Evolution of Cooperation. Basic Books. Chapter 4, The live-and-let-live system in trench warfare in World War I, pp. 73–87.">10</a>]</sup>. Un filósofo moral encontraría en cada uno algo conocido: la benevolencia, la facilidad para indignarse ante un agravio, la voluntad de dejarlo pasar y la transparencia que hace previsible a una persona.

Lo que añade la teoría de juegos es que los cuatro van juntos. De la amabilidad sin represalia es posible aprovecharse, la represalia sin perdón convierte cada accidente en una venganza interminable, y sin claridad las dos se desperdician, porque el otro no puede aprender nada de ellas.

Cómo nace una venganza así se ve en cuanto los jugadores pueden equivocarse, cosa que en la vida pasa siempre:

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/echo-light.png" width="760" alt="Qué pasa cuando se equivoca una vez uno de dos jugadores con la misma estrategia. Son dieciséis rondas, y en la cuarta el primero quiere cooperar y traiciona. Dos jugadores de toma y daca se castigan luego por turnos hasta el final. Dos de toma y daca generoso apagan el eco cuando uno perdona, aquí al cabo de 2 rondas. Dos de Pavlov, que repiten si les va bien y cambian si les va mal, traicionan juntos una vez y en la sexta ronda ya cooperan" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/echo-dark.png" width="760" alt="Qué pasa cuando se equivoca una vez uno de dos jugadores con la misma estrategia. Son dieciséis rondas, y en la cuarta el primero quiere cooperar y traiciona. Dos jugadores de toma y daca se castigan luego por turnos hasta el final. Dos de toma y daca generoso apagan el eco cuando uno perdona, aquí al cabo de 2 rondas. Dos de Pavlov, que repiten si les va bien y cambian si les va mal, traicionan juntos una vez y en la sexta ronda ya cooperan" loading="lazy">

Entre dos jugadores de toma y daca, un gesto mal entendido pone en marcha un intercambio de castigos que no termina nunca, con cada uno convencido de que él solo responde. Una versión *generosa* del toma y daca, que perdona una traición con cierta probabilidad $$q$$, apaga el eco al cabo de unas rondas<sup class="cite">[<a href="#ref-17" id="cite-20" data-ref="17" aria-label="Referencia 17: Nowak, M., &amp; Sigmund, K. (1992). Tit for tat in heterogeneous populations. Nature, 355, 250–253.">17</a>]</sup>.

¿Cuánto debe valer $$q$$? Si se perdona de menos, los errores acaban en venganzas; si se perdona de más, quien alterna la traición con la disculpa gana más que quienes cooperan honradamente. El mayor perdón del que ningún explotador puede aprovecharse es

$$q^* = \min\!\left(1 - \frac{T - R}{R - S},\; \frac{R - P}{T - P}\right) = \frac{1}{3}$$

con estos pagos<sup class="cite">[<a href="#ref-18" id="cite-21" data-ref="18" aria-label="Referencia 18: Molander, P. (1985). The optimal level of generosity in a selfish, uncertain environment. Journal of Conflict Resolution, 29(4), 611–618.">18</a>, <a href="#ref-17" id="cite-22" data-ref="17" aria-label="Referencia 17: Nowak, M., &amp; Sigmund, K. (1992). Tit for tat in heterogeneous populations. Nature, 355, 250–253.">17</a>]</sup>:

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/forgiveness-light.png" width="760" alt="Cuánto conviene perdonar en una población que juega al toma y daca generoso. A la izquierda, los residentes, que perdonan una traición con probabilidad q, ganan 3; un invasor que traiciona una ronda sí y otra no gana más en cuanto q pasa de 1/3, y uno que traiciona siempre, en cuanto pasa de 1/2. A la derecha, con un 5% de errores, los residentes ganan más cuanto más perdonan" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/forgiveness-dark.png" width="760" alt="Cuánto conviene perdonar en una población que juega al toma y daca generoso. A la izquierda, los residentes, que perdonan una traición con probabilidad q, ganan 3; un invasor que traiciona una ronda sí y otra no gana más en cuanto q pasa de 1/3, y uno que traiciona siempre, en cuanto pasa de 1/2. A la derecha, con un 5% de errores, los residentes ganan más cuanto más perdonan" loading="lazy">

Cuesta no leer aquí una versión formal de la doctrina aristotélica del término medio.

«La virtud es, pues, un modo de ser que atañe a la elección y consiste en un término medio, el término medio relativo a nosotros». Sentir ira «cuando se debe, por lo que se debe, con quien se debe, con la intención que se debe y como se debe es a la vez el término medio y lo mejor» (*Ética a Nicómaco* II.6)<sup class="cite">[<a href="#ref-19" id="cite-23" data-ref="19" aria-label="Referencia 19: Aristotle. Nicomachean Ethics, book II. Translated by W. D. Ross.">19</a>]</sup>.

También con el perdón se puede pecar por exceso y por defecto, y el término medio, en lugar de caer en el centro, depende de la situación, como quería Aristóteles. Cuando la tentación $$T$$ crece respecto a la recompensa $$R$$, la cantidad justa de perdón baja.

## 6. La evolución y el origen de la moral
{: id="6-evolution-and-the-origin-of-morality"}

Si las disposiciones cooperativas compensan, la selección natural y la imitación cultural las extenderán, y los biólogos han visto en eso una explicación de dónde viene la moral.

Robert Trivers abrió con una confesión el artículo en que presentó el altruismo recíproco: «Los modelos que intentan explicar la conducta altruista por la selección natural son modelos diseñados para quitarle el altruismo al altruismo»<sup class="cite">[<a href="#ref-20" id="cite-24" data-ref="20" aria-label="Referencia 20: Trivers, R. L. (1971). The evolution of reciprocal altruism. Quarterly Review of Biology, 46(1), 35–57.">20</a>]</sup>.

Esto es lo que le hace la imitación a una población de cien jugadores que copian las estrategias que más ganan, cuando las relaciones duran en promedio veinte rondas y sale mal una jugada de cada cincuenta:

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/cycles-light.png" width="760" alt="Cien jugadores que copian lo que funciona, sin toma y daca generoso y con él. Sin él, la población da vueltas: a los traidores los reemplaza el toma y daca, que deriva hacia la cooperación incondicional, de la que se apoderan otra vez los traidores; en veinte ejecuciones, los traidores tienen la mayoría el 49% del tiempo. Con él, el toma y daca generoso domina la población casi siempre, y los traidores tienen la mayoría el 18% del tiempo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/cycles-dark.png" width="760" alt="Cien jugadores que copian lo que funciona, sin toma y daca generoso y con él. Sin él, la población da vueltas: a los traidores los reemplaza el toma y daca, que deriva hacia la cooperación incondicional, de la que se apoderan otra vez los traidores; en veinte ejecuciones, los traidores tienen la mayoría el 49% del tiempo. Con él, el toma y daca generoso domina la población casi siempre, y los traidores tienen la mayoría el 18% del tiempo" loading="lazy">

Cuando solo hay tres estrategias, traicionar siempre, el toma y daca y cooperar siempre, la población no se asienta nunca. El toma y daca expulsa a los traidores. Luego se van colando los cooperadores incondicionales, a quienes entre gente que devuelve los favores les va por lo menos igual de bien, y en cuanto son bastantes vuelven los traidores.

Lorens Imhof, Drew Fudenberg y Martin Nowak describieron este ciclo en poblaciones finitas<sup class="cite">[<a href="#ref-21" id="cite-25" data-ref="21" aria-label="Referencia 21: Imhof, L. A., Fudenberg, D., &amp; Nowak, M. A. (2005). Evolutionary cycles of cooperation and defection. PNAS, 102(31), 10797–10800.">21</a>]</sup>. En veinte ejecuciones de la simulación de arriba, los traidores tuvieron la mayoría el 49% del tiempo.

Según este modelo, la bondad incondicional es una fase por la que pasa la sociedad y en la que no se queda. A una sociedad cooperativa la protege la disposición a castigar, que se desgasta justo cuando menos falta parece hacer.

<p class="takeaway" markdown="1">Cuando se añade el toma y daca generoso, se adueña de la población y la conserva. Los traidores tuvieron la mayoría el 18% del tiempo, y el pago medio subió de 1,94 a 2,58 puntos por ronda.</p>

Hasta aquí cualquiera podía encontrarse con cualquiera. En 1992, Martin Nowak y Robert May colocaron a los jugadores en las casillas de un tablero y los dejaron jugar solo con sus vecinos<sup class="cite">[<a href="#ref-22" id="cite-26" data-ref="22" aria-label="Referencia 22: Nowak, M. A., &amp; May, R. M. (1992). Evolutionary games and spatial chaos. Nature, 359, 826–829.">22</a>]</sup>. Son jugadores sin memoria y sin dudas: unos cooperan siempre y otros traicionan siempre. Después de cada ronda, la casilla se la queda la estrategia que más puntos sacó en ella o en las de alrededor.

En el video, cada uno juega con sus ocho vecinos y con una copia de sí mismo. Dos cooperadores ganan 10 puntos cada uno, un traidor le saca 19 a un cooperador y los demás encuentros no dan nada. Todo empieza con un solo traidor. Las casillas rojas traicionan y las verdes cooperan; las amarillas acaban de pasarse a la traición, y las líneas de verde vivo acaban de volver a cooperar:

<p>
<video class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/carpet-light.mp4" poster="/assets/posts/game-theory-ethics/carpet-light.webp" width="520" height="520" muted loop playsinline preload="none" aria-label="Un solo traidor convierte un campo de cooperadores en una alfombra. Al principio la casilla roja tiene 152 puntos y sus vecinas verdes, 80 cada una. En la generación siguiente traicionan las ocho vecinas, las esquinas siguen extendiéndose y los bordes rectos vuelven a cooperar. En la generación sesenta el tablero muestra un dibujo simétrico de cuadrados rojos con ribete amarillo, otros más pequeños dentro y líneas verdes entre ellos"></video>
<video class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/carpet-dark.mp4" poster="/assets/posts/game-theory-ethics/carpet-dark.webp" width="520" height="520" muted loop playsinline preload="none" aria-label="Un solo traidor convierte un campo de cooperadores en una alfombra. Al principio la casilla roja tiene 152 puntos y sus vecinas verdes, 80 cada una. En la generación siguiente traicionan las ocho vecinas, las esquinas siguen extendiéndose y los bordes rectos vuelven a cooperar. En la generación sesenta el tablero muestra un dibujo simétrico de cuadrados rojos con ribete amarillo, otros más pequeños dentro y líneas verdes entre ellos"></video>
</p>

Al traidor solitario le va de maravilla. Saca 152 puntos, sus vecinos se quedan en 80 y los ocho lo imitan enseguida. Pero un traidor rodeado de traidores no gana nada, mientras que un cooperador entre los suyos tiene asegurados 90. Por eso los traidores avanzan por las esquinas y retroceden en los bordes rectos, y de ese tira y afloja sale una alfombra.

<p class="takeaway" markdown="1">En un tablero grande y con un reparto al azar no gana nadie. Coopera en promedio el 32% de las casillas, tanto si al principio cooperaba el 90% como si era el 50%.</p>

Eso sí, la alfombra se teje con reloj. Bernardo Huberman y Natalie Glance objetaron que los jugadores de carne y hueso no mueven todos a la vez, y que sin un compás común el resultado es muy distinto<sup class="cite">[<a href="#ref-23" id="cite-27" data-ref="23" aria-label="Referencia 23: Huberman, B. A., &amp; Glance, N. S. (1993). Evolutionary games and computer simulations. PNAS, 90(16), 7716–7718.">23</a>]</sup>. Así es: si las casillas cambian de una en una, en orden aleatorio, este mismo juego acaba con traidores en todo el tablero. Nowak, Sebastian Bonhoeffer y May respondieron que con pagos muy diversos la cooperación sobrevive también sin reloj<sup class="cite">[<a href="#ref-24" id="cite-28" data-ref="24" aria-label="Referencia 24: Nowak, M. A., Bonhoeffer, S., &amp; May, R. M. (1994). Spatial games and the maintenance of cooperation. PNAS, 91(11), 4877–4881.">24</a>]</sup>. En nuestra simulación bastó con bajar la tentación de 19 puntos a 17.

El relato evolutivo resucita, con otra forma, una vieja inquietud. Si nuestras disposiciones morales existen porque compensaban, ¿son de verdad morales?

Una respuesta es que explicar de dónde viene una disposición no es explicar en qué consiste. Quien cumple una promesa porque valora la honradez es honrado, hiciera lo que hiciera la selección con sus antepasados.

Otra respuesta sale de cómo funciona en la práctica la cooperación entre desconocidos. Richard Alexander sostuvo que «los sistemas morales son sistemas de reciprocidad indirecta» (p. 77)<sup class="cite">[<a href="#ref-25" id="cite-29" data-ref="25" aria-label="Referencia 25: Alexander, R. D. (1987). The Biology of Moral Systems. Aldine de Gruyter; reissued by Routledge, 2017.">25</a>]</sup>. Yo lo ayudo a usted y otra persona me ayuda a mí, porque vio lo que hice.

La reputación hace entonces el trabajo que entre dos personas hace la repetición, y obliga a juzgar a los demás, con lo que vuelven las preguntas normativas. Martin Nowak y Karl Sigmund mostraron que la cooperación se puede sostener con una «puntuación de imagen» pública, que sube cuando uno ayuda y baja cuando se niega<sup class="cite">[<a href="#ref-26" id="cite-30" data-ref="26" aria-label="Referencia 26: Nowak, M. A., &amp; Sigmund, K. (1998). Evolution of indirect reciprocity by image scoring. Nature, 393, 573–577.">26</a>]</sup>.

Pero entonces quien se niega a ayudar a un tramposo conocido pierde reputación por hacer cumplir la norma. Por eso funciona mucho mejor otra regla, llamada *standing*, algo así como el buen nombre, que mira a quién se le negó la ayuda<sup class="cite">[<a href="#ref-27" id="cite-31" data-ref="27" aria-label="Referencia 27: Leimar, O., &amp; Hammerstein, P. (2001). Evolution of cooperation through indirect reciprocity. Proceedings of the Royal Society B, 268, 745–753.">27</a>]</sup>:

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/reputation-light.png" width="760" alt="Qué concluye un observador sobre quien ayuda o se niega a ayudar. La puntuación de imagen mira solo el acto: ayudar hace bueno al donante y negarse lo hace malo. El buen nombre mira también a quién se le negó la ayuda, y quien se la niega a alguien de mala reputación sigue siendo bueno. Las dos reglas se separan solo en ese caso" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/reputation-dark.png" width="760" alt="Qué concluye un observador sobre quien ayuda o se niega a ayudar. La puntuación de imagen mira solo el acto: ayudar hace bueno al donante y negarse lo hace malo. El buen nombre mira también a quién se le negó la ayuda, y quien se la niega a alguien de mala reputación sigue siendo bueno. Las dos reglas se separan solo en ese caso" loading="lazy">

Hisashi Ohtsuki y Yoh Iwasa revisaron las 4096 reglas de este tipo, y solo ocho mantenían estable la cooperación. Todas ellas coinciden en dos cosas. Ayudar a alguien bueno es bueno y negarle la ayuda es malo; negársela a alguien malo es bueno, «porque funciona como sanción»<sup class="cite">[<a href="#ref-28" id="cite-32" data-ref="28" aria-label="Referencia 28: Ohtsuki, H., &amp; Iwasa, Y. (2004). How should we define goodness? Reputation dynamics in indirect reciprocity. Journal of Theoretical Biology, 231(1), 107–120.">28</a>]</sup>.

Además de la ayuda, la evolución de la cooperación favorece un juicio moral muy concreto, el de que castigar al culpable es justo y castigar a quien lo castiga es injusto.

La reciprocidad indirecta le da también una respuesta al *bribón sensato* de Hume, que razona así: «Que la honradez es la mejor política puede ser una buena regla general, pero admite muchas excepciones; y acaso se piense que obra con más sabiduría quien observa la regla general y saca partido de todas las excepciones» (*Investigación sobre los principios de la moral* 9.22)<sup class="cite">[<a href="#ref-29" id="cite-33" data-ref="29" aria-label="Referencia 29: Hume, D. (1751). An Enquiry concerning the Principles of Morals, section 9, part 2. Hume Texts Online.">29</a>]</sup>.

Hume admitió que, si alguien cree que este razonamiento necesita respuesta, «será un poco difícil dar con una que le parezca satisfactoria y convincente» (9.23).

La respuesta que dio él trataba de la vida interior del bribón. Los bribones «son, al final, los mayores incautos, y han sacrificado el goce inestimable de un carácter íntegro, al menos ante sus propios ojos, a cambio de juguetes y baratijas sin valor» (9.25).

La de la teoría de juegos trata de su vida exterior. En un mundo de reciprocidad indirecta, las excepciones del bribón son justo lo que los demás observan y recuerdan, y solo les sacaría provecho un bribón que estuviera seguro de que nunca lo van a ver. Ese bribón es otra vez Giges, y anillos como el suyo hay pocos.

## 7. La caza del ciervo y el contrato social
{: id="7-the-stag-hunt-and-the-social-contract"}

No todos los problemas de cooperación son un dilema del prisionero. Rousseau contó una historia en la que nadie gana nada con traicionar a nadie: «Si se trataba de cazar un ciervo, cada cual comprendía que para lograrlo debía guardar fielmente su puesto; pero si una liebre acertaba a pasar al alcance de alguno, no cabe duda de que la perseguía sin escrúpulos»<sup class="cite">[<a href="#ref-30" id="cite-34" data-ref="30" aria-label="Referencia 30: Rousseau, J.-J. (1755). A Discourse upon the Origin and the Foundation of the Inequality among Mankind, part II.">30</a>]</sup>.

Para Brian Skyrms, este juego merece por lo menos tanta atención como el dilema del prisionero: «La caza del ciervo es una historia que se convirtió en juego. El juego es un prototipo del contrato social»<sup class="cite">[<a href="#ref-31" id="cite-35" data-ref="31" aria-label="Referencia 31: Skyrms, B. (2001). The stag hunt. Proceedings and Addresses of the American Philosophical Association, 75(2), 31–41.">31</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/game-theory-ethics/es/stag-light.png" width="760" alt="Ir por el ciervo compensa si van por él más de tres cuartas partes de los demás. Las líneas son lo que se espera cazar: por el ciervo, 4 veces la parte p de los otros que va por él; por la liebre, siempre 3. Por debajo de tres cuartos, los cazadores de ciervos son cada vez menos; por encima, cada vez más" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/game-theory-ethics/es/stag-dark.png" width="760" alt="Ir por el ciervo compensa si van por él más de tres cuartas partes de los demás. Las líneas son lo que se espera cazar: por el ciervo, 4 veces la parte p de los otros que va por él; por la liebre, siempre 3. Por debajo de tres cuartos, los cazadores de ciervos son cada vez menos; por encima, cada vez más" loading="lazy">

En la caza del ciervo, la cooperación mutua es un equilibrio, porque nadie quiere abandonar una cacería que va bien. Pero la desconfianza mutua también lo es, y además es el equilibrio más seguro, el que John Harsanyi y Reinhard Selten llamaron *dominante en riesgo*<sup class="cite">[<a href="#ref-32" id="cite-36" data-ref="32" aria-label="Referencia 32: Harsanyi, J. C., &amp; Selten, R. (1988). A General Theory of Equilibrium Selection in Games. MIT Press.">32</a>]</sup>.

Si a cada cazador el ciervo le vale 4 y la liebre 3, y quien va a solas por el ciervo vuelve con las manos vacías, ir por el ciervo compensa únicamente cuando van también más de tres cuartas partes de los demás.

Aquí no hay tentación que vencer. Lo que falta es confianza, y la confianza funciona como una profecía autocumplida. Las mismas personas, con los mismos valores, acaban en un equilibrio o en el otro según lo que esperen unas de otras.

Así está hecho lo que Hume llamó convención, y su ejemplo es el más limpio de todos: «Dos hombres que reman en un bote lo hacen por un acuerdo o convención, aunque nunca se hayan prometido nada el uno al otro» (*Tratado* 3.2.2.10)<sup class="cite">[<a href="#ref-8" id="cite-37" data-ref="8" aria-label="Referencia 8: Hume, D. (1739–40). A Treatise of Human Nature, book 3, part 2, sections 2 and 5. Hume Texts Online.">8</a>]</sup>.

Sobre casos como estos, los remeros de Hume incluidos, construyó David Lewis su análisis de la convención. Una regularidad de la conducta es una convención si todos se ajustan a ella, todos esperan que los demás se ajusten y todos prefieren ajustarse siempre que los demás lo hagan (p. 42)<sup class="cite">[<a href="#ref-33" id="cite-38" data-ref="33" aria-label="Referencia 33: Lewis, D. (1969). Convention: A Philosophical Study. Harvard University Press. The introduction and chapters I–II in facsimile, Econ Journal Watch, 16(2), 2019.">33</a>]</sup>.

Según esto, buena parte de lo que llamamos moral, como las reglas del reparto justo, el respeto a los turnos o la veracidad en la conversación corriente, sirve sobre todo para que coincidamos en uno de los muchos equilibrios posibles, y frenar el interés propio queda en segundo plano.

Skyrms señaló el vínculo con la sombra del futuro: «Si la probabilidad de repetición es lo bastante alta, el equilibrio de la caza del ciervo pasa a ser el dominante en riesgo».

## 8. Lo que la teoría de juegos no puede resolver
{: id="8-what-game-theory-cannot-settle"}

Todos los modelos de este ensayo dan los pagos por sabidos y solo preguntan cómo jugar. Según Amartya Sen, ahí es donde la teoría es más débil. En una persona que actúa solo según sus propias preferencias, sin sitio para el compromiso con otros o con unos principios, él veía un empobrecimiento, y no un modelo de racionalidad.

En sus palabras, «el hombre puramente económico es, en efecto, poco menos que un imbécil social» (p. 336)<sup class="cite">[<a href="#ref-34" id="cite-39" data-ref="34" aria-label="Referencia 34: Sen, A. K. (1977). Rational fools: a critique of the behavioral foundations of economic theory. Philosophy &amp; Public Affairs, 6(4), 317–344.">34</a>]</sup>. Los experimentos confirman que los jugadores de carne y hueso no son así.

En el juego del ultimátum, un jugador propone cómo repartir una suma y el otro acepta o deja a los dos sin nada. Lo racional, en el sentido más estrecho, es ofrecer lo mínimo posible, y las ofertas típicas van del 40 al 50%<sup class="cite">[<a href="#ref-35" id="cite-40" data-ref="35" aria-label="Referencia 35: Güth, W., &amp; Kocher, M. G. (2014). More than thirty years of ultimatum bargaining experiments. Journal of Economic Behavior &amp; Organization, 108, 396–409.">35</a>]</sup>.

En quince sociedades de pequeña escala, las ofertas medias fueron del 26 al 58%, y «cuanto mayor es la integración en el mercado y cuanto más se gana con cooperar, mayor es el nivel de cooperación en los juegos experimentales»<sup class="cite">[<a href="#ref-36" id="cite-41" data-ref="36" aria-label="Referencia 36: Henrich, J., Boyd, R., Bowles, S., Camerer, C., Fehr, E., Gintis, H., &amp; McElreath, R. (2001). In search of homo economicus: behavioral experiments in 15 small-scale societies. American Economic Review, 91(2), 73–78.">36</a>]</sup>.

Hasta la tregua de las trincheras se ha puesto en duda como ejemplo. Andrew Gelman argumentó que cada bando, con solo no disparar, reducía su propio riesgo, de modo que quizá los soldados no estuvieran ante ningún dilema del prisionero<sup class="cite">[<a href="#ref-37" id="cite-42" data-ref="37" aria-label="Referencia 37: Gelman, A. (2008). Methodology as ideology: some comments on Robert Axelrod&#x27;s The Evolution of Cooperation. QA Rivista dell&#x27;Associazione Rossi-Doria, 2/2008, 167–176.">37</a>]</sup>.

Ahí está el límite de todo el enfoque. La teoría de juegos puede mostrar que, dado lo que la gente quiere, ciertas disposiciones son racionales: la amabilidad, la represalia, un perdón con medida, el cuidado de la reputación, la prontitud para confiar en quien probablemente corresponda.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Lo que la teoría de juegos no puede mostrar es qué debería querer la gente. Los pagos son un dato de entrada, y la pregunta por lo que vale la pena querer, que es la mayor parte de la ética, viene antes de la primera fila de la tabla.
</div>

¿Y Glaucón, entonces? La teoría de juegos le responde en parte. Para quien espera volver a encontrarse con los demás, sabe que lo observan y no puede estar seguro de que el anillo le funcione siempre, la justicia es muy a menudo la elección racional, y los modelos dicen incluso qué clase de justicia: amable, firme, indulgente con medida y clara.

Lo que Glaucón preguntaba de verdad era otra cosa, si la justicia es buena en sí misma para alguien a quien el anillo no le falla nunca. A eso los modelos no contestan, y la pregunta se queda donde la encontró Platón.

## Fuentes
{: id="references"}

1. {:#ref-1} Plato. *Republic*, libro II, 358e–360d. Traducción inglesa de B. Jowett. [Project Gutenberg #1497](https://www.gutenberg.org/ebooks/1497). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Flood, M. M. (1952). [*Some Experimental Games*](https://www.rand.org/pubs/research_memoranda/RM789-1.html). RAND Research Memorandum RM-789-1. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Hobbes, T. (1651). *Leviathan*, capítulos 13, 15 y 17 (pp. 62, 72–73 y 85 de la primera edición). [Project Gutenberg #3207](https://www.gutenberg.org/ebooks/3207). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Kant, I. (1785). *Groundwork of the Metaphysics of Morals*, Ak 4:421–422. Traducción inglesa de T. K. Abbott, *Fundamental Principles of the Metaphysic of Morals*. [Project Gutenberg #5682](https://www.gutenberg.org/ebooks/5682). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Hofstadter, D. R. (1983). [Dilemmas for superrational thinkers, leading up to a luring lottery](https://doi.org/10.1038/scientificamerican0683-14). *Scientific American*, 248(6), 14–28. Reimpreso en *Metamagical Themas* (1985), cap. 30. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Lewis, D. (1979). [Prisoners' dilemma is a Newcomb problem](https://www.jstor.org/stable/2265034). *Philosophy & Public Affairs*, 8(3), 235–240. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Gauthier, D. (1986). [*Morals by Agreement*](https://doi.org/10.1093/0198249926.001.0001). Clarendon Press. Capítulo VI. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Hume, D. (1739–40). *A Treatise of Human Nature*, libro 3, parte 2, secciones [2](https://davidhume.org/texts/t/3/2/2) y [5](https://davidhume.org/texts/t/3/2/5). Hume Texts Online. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Axelrod, R., & Hamilton, W. D. (1981). [The evolution of cooperation](https://doi.org/10.1126/science.7466396). *Science*, 211(4489), 1390–1396. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books. Capítulo 4, [The live-and-let-live system in trench warfare in World War I](https://gwern.net/doc/economics/1984-axelrod-theevolutionofcooperation-ch4-theliveandletlivesysteminwwi.html), pp. 73–87. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Ashworth, T. (1980). [*Trench Warfare 1914–1918: The Live and Let Live System*](https://doi.org/10.1007/978-1-349-04356-9). Macmillan. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Axelrod, R. (1980a). [Effective choice in the prisoner's dilemma](https://doi.org/10.1177/002200278002400101). *Journal of Conflict Resolution*, 24(1), 3–25. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Axelrod, R. (1980b). [More effective choice in the prisoner's dilemma](https://doi.org/10.1177/002200278002400301). *Journal of Conflict Resolution*, 24(3), 379–403. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Knight, V., Campbell, O., Harper, M., Gaffney, T. J., & Glynatsi, N. E. (2025). [Reviving, reproducing, and revisiting Axelrod's second tournament](https://arxiv.org/abs/2510.15438). arXiv:2510.15438. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Press, W. H., & Dyson, F. J. (2012). [Iterated Prisoner's Dilemma contains strategies that dominate any evolutionary opponent](https://doi.org/10.1073/pnas.1206569109). *PNAS*, 109(26), 10409–10413. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Stewart, A. J., & Plotkin, J. B. (2013). [From extortion to generosity, evolution in the Iterated Prisoner's Dilemma](https://doi.org/10.1073/pnas.1306246110). *PNAS*, 110(38), 15348–15353. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Nowak, M., & Sigmund, K. (1992). [Tit for tat in heterogeneous populations](https://doi.org/10.1038/355250a0). *Nature*, 355, 250–253. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Molander, P. (1985). [The optimal level of generosity in a selfish, uncertain environment](https://doi.org/10.1177/0022002785029004004). *Journal of Conflict Resolution*, 29(4), 611–618. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Aristotle. *Nicomachean Ethics*, [libro II](https://classics.mit.edu/Aristotle/nicomachaen.2.ii.html). Traducción inglesa de W. D. Ross. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Trivers, R. L. (1971). [The evolution of reciprocal altruism](https://doi.org/10.1086/406755). *Quarterly Review of Biology*, 46(1), 35–57. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Imhof, L. A., Fudenberg, D., & Nowak, M. A. (2005). [Evolutionary cycles of cooperation and defection](https://doi.org/10.1073/pnas.0502589102). *PNAS*, 102(31), 10797–10800. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Nowak, M. A., & May, R. M. (1992). [Evolutionary games and spatial chaos](https://doi.org/10.1038/359826a0). *Nature*, 359, 826–829. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Huberman, B. A., & Glance, N. S. (1993). [Evolutionary games and computer simulations](https://doi.org/10.1073/pnas.90.16.7716). *PNAS*, 90(16), 7716–7718. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Nowak, M. A., Bonhoeffer, S., & May, R. M. (1994). [Spatial games and the maintenance of cooperation](https://doi.org/10.1073/pnas.91.11.4877). *PNAS*, 91(11), 4877–4881. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Alexander, R. D. (1987). [*The Biology of Moral Systems*](https://doi.org/10.4324/9780203700976). Aldine de Gruyter; reeditado por Routledge, 2017. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Nowak, M. A., & Sigmund, K. (1998). [Evolution of indirect reciprocity by image scoring](https://doi.org/10.1038/31225). *Nature*, 393, 573–577. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Leimar, O., & Hammerstein, P. (2001). [Evolution of cooperation through indirect reciprocity](https://doi.org/10.1098/rspb.2000.1573). *Proceedings of the Royal Society B*, 268, 745–753. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Ohtsuki, H., & Iwasa, Y. (2004). [How should we define goodness? Reputation dynamics in indirect reciprocity](https://doi.org/10.1016/j.jtbi.2004.06.005). *Journal of Theoretical Biology*, 231(1), 107–120. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Hume, D. (1751). *An Enquiry concerning the Principles of Morals*, [sección 9, parte 2](https://davidhume.org/texts/m/9). Hume Texts Online. <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Rousseau, J.-J. (1755). [*A Discourse upon the Origin and the Foundation of the Inequality among Mankind*](https://www.gutenberg.org/ebooks/11136), parte II. <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Skyrms, B. (2001). [The stag hunt](https://doi.org/10.2307/3218711). *Proceedings and Addresses of the American Philosophical Association*, 75(2), 31–41. <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Harsanyi, J. C., & Selten, R. (1988). [*A General Theory of Equilibrium Selection in Games*](https://openlibrary.org/isbn/0262081733). MIT Press. <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Lewis, D. (1969). *Convention: A Philosophical Study*. Harvard University Press. La introducción y los capítulos I–II, en [facsímil](https://econjwatch.org/articles/convention-a-philosophical-studyintroduction-chapter-i-and-chapter-ii), *Econ Journal Watch*, 16(2), 2019. <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Sen, A. K. (1977). [Rational fools: a critique of the behavioral foundations of economic theory](https://www.jstor.org/stable/2264946). *Philosophy & Public Affairs*, 6(4), 317–344. <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Güth, W., & Kocher, M. G. (2014). [More than thirty years of ultimatum bargaining experiments](https://doi.org/10.1016/j.jebo.2014.06.006). *Journal of Economic Behavior & Organization*, 108, 396–409. <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} Henrich, J., Boyd, R., Bowles, S., Camerer, C., Fehr, E., Gintis, H., & McElreath, R. (2001). [In search of homo economicus: behavioral experiments in 15 small-scale societies](https://doi.org/10.1257/aer.91.2.73). *American Economic Review*, 91(2), 73–78. <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Gelman, A. (2008). [Methodology as ideology: some comments on Robert Axelrod's *The Evolution of Cooperation*](https://francoangeli.it/riviste/articolo/33851). *QA Rivista dell'Associazione Rossi-Doria*, 2/2008, 167–176. <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

## Para seguir leyendo
{: id="further-reading"}

- Kuhn, S. [Prisoner's Dilemma](https://plato.stanford.edu/entries/prisoner-dilemma/). *Stanford Encyclopedia of Philosophy*.
- Hankins, K., & Vanderschraaf, P. [Game Theory and Ethics](https://plato.stanford.edu/entries/game-ethics/). *Stanford Encyclopedia of Philosophy*.
- Lloyd, S. A., & Sreedhar, S. [Hobbes's Moral and Political Philosophy](https://plato.stanford.edu/entries/hobbes-moral/). *Stanford Encyclopedia of Philosophy*.
- Cudd, A., & Eftekhari, S. [Contractarianism](https://plato.stanford.edu/entries/contractarianism/). *Stanford Encyclopedia of Philosophy*.
- Alexander, J. McK. [Evolutionary Game Theory](https://plato.stanford.edu/entries/game-evolutionary/). *Stanford Encyclopedia of Philosophy*.
- Rescorla, M. [Convention](https://plato.stanford.edu/entries/convention/). *Stanford Encyclopedia of Philosophy*.
- Skyrms, B. (1996). [*Evolution of the Social Contract*](https://doi.org/10.1017/CBO9780511806308). Cambridge University Press.
- Binmore, K. (2005). [*Natural Justice*](https://doi.org/10.1093/acprof:oso/9780195178111.001.0001). Oxford University Press.

Los modelos, las simulaciones y las figuras, en forma de código, están en [articles/game_theory](https://github.com/mlsamurai/articles/tree/main/game_theory), y la alfombra, en [cooperation-carpet](https://github.com/xmarva/xmarva.github.io/tree/main/_art/cooperation-carpet).

{% endraw %}
