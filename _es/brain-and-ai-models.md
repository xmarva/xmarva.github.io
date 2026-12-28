---
layout: post
lang: es
permalink: /es/blog/2026/brain-and-ai-models/
title: "¿Cuánto se parece el cerebro humano a los modelos de IA?"
date: 2026-06-08 00:00:00
last_updated: 2026-11-08
description: "Las redes neuronales predicen como nadie el lenguaje, la vista y la dopamina del cerebro. En memoria, cuerpo y energía la distancia sigue siendo enorme"
seo_description: "Qué tienen en común el cerebro humano y los modelos de IA según los estudios de lenguaje, visión, memoria y dopamina, y cuál de los dos es más eficiente."
tags: [neuroscience, ai, llm, brain, cognitive-science]
categories: [cognitive-science, machine-learning]
thumbnail: /assets/posts/brain-and-ai-models/es/cover.png
og_image: https://modelsofmind.com/assets/posts/brain-and-ai-models/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Hay redes neuronales entrenadas solo para cumplir una tarea que, sin haber visto nunca datos de un cerebro, predicen sus respuestas mejor que cualquier modelo hecho a mano por los neurocientíficos. Los modelos de lenguaje aciertan con la red del lenguaje; los de visión, con la corteza visual, y una regla del aprendizaje por refuerzo, con la dopamina.

El parecido es real, y también más estrecho de lo que cuentan los titulares. Hace años que los modelos mejoran sin acercarse más al cerebro, y buena parte de la semejanza medida se debe al significado de las palabras y a una estadística poco estricta. Además, un modelo de lenguaje describe una sola red del cerebro, y de ahí a una mente entera hay mucho camino.

En energía y en datos gana el cerebro por varios órdenes de magnitud; en rapidez y en erudición ganan los modelos. Donde más distancia queda es en aprender toda la vida, en tener un cuerpo y en saber lo que uno no sabe.

<div class="stats">
<div class="stat"><span class="stat-value">−97,5%</span><span class="stat-label">lo que bajó la respuesta de la red del lenguaje con las oraciones que un modelo basado en GPT eligió para silenciarla</span></div>
<div class="stat"><span class="stat-value">10⁵–10⁶×</span><span class="stat-label">el texto con que se entrenó Llama 3.1 frente a las palabras que oye un niño hasta la adolescencia</span></div>
<div class="stat"><span class="stat-value">57,5%</span><span class="stat-label">de aciertos del mejor modelo de video en una prueba de física intuitiva donde las personas llegan al 96,4%</span></div>
</div>

</aside>

En 2023 un equipo del MIT entrenó un modelo para que predijera una sola cosa, la fuerza con que las áreas del lenguaje de cinco personas tumbadas en un escáner respondían a mil oraciones corrientes.

El modelo pasaba cada oración por GPT-2 y, con la actividad interna de GPT-2, calculaba la respuesta del cerebro. Después los investigadores le dieron la vuelta al asunto y pusieron al modelo a buscar, entre 1,8 millones de oraciones, las que según él más iban a excitar la red del lenguaje y las que la iban a silenciar.

Las que más prometían excitarla eran rarezas como «La gente de Insta, en modo “¡Puaj!”» y «Turín no me ama, ni me amará». Las elegidas para silenciarla eran lo más soso que se pueda imaginar: «Estábamos sentados en el sofá».

Se las dieron a leer a personas nuevas, de las que el modelo no sabía nada. Las raras subieron la respuesta de la red del lenguaje un 85,7% respecto a las oraciones corrientes, y las sosas la bajaron un 97,5%, en una escala estandarizada<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Tuckute et al., 2024. doi.org.">1</a>]</sup>.

Un modelo de lenguaje había aprendido lo bastante sobre una parte del cerebro humano como para gobernarla a fuerza de escoger palabras.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/drive-light.png" width="760" alt="Cómo respondió la red del lenguaje de personas nuevas a las oraciones que eligió un modelo basado en GPT. Las elegidas para excitarla, como «La gente de Insta, en modo “¡Puaj!”» y «Turín no me ama, ni me amará», subieron la respuesta un 85,7% respecto a las oraciones corrientes. Las elegidas para silenciarla, como «Estábamos sentados en el sofá», la bajaron un 97,5%, en una escala estandarizada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/drive-dark.png" width="760" alt="Cómo respondió la red del lenguaje de personas nuevas a las oraciones que eligió un modelo basado en GPT. Las elegidas para excitarla, como «La gente de Insta, en modo “¡Puaj!”» y «Turín no me ama, ni me amará», subieron la respuesta un 85,7% respecto a las oraciones corrientes. Las elegidas para silenciarla, como «Estábamos sentados en el sofá», la bajaron un 97,5%, en una escala estandarizada" loading="lazy">

Todo el mundo pregunta si la IA y el cerebro se parecen, y ese experimento es la mejor respuesta corta que hay. En algunas cosas se parecen lo bastante como para serse útiles el uno al otro.

En otras, el parecido lo fabrica nuestra manera de medir, y en otras no hay nada que comparar, porque la pieza solo la tiene uno de los dos. En este artículo repaso los datos sistema por sistema: el lenguaje, la visión, el espacio y la memoria, la recompensa y el cuerpo. Después pregunto cuál de los dos es más eficiente y qué les falta a los modelos.

## Cómo se compara un cerebro con un modelo
{: id="how-do-you-compare-a-brain-with-a-model"}

Un cerebro y una red neuronal no se miden con las mismas unidades. Un vóxel, el cubito más pequeño que distingue la resonancia magnética funcional (fMRI), promedia el flujo de sangre alrededor de cientos de miles de neuronas durante un par de segundos; una unidad de la red es un número. Por eso nadie los compara directamente.

Lo habitual es construir un *modelo de codificación*. A una persona en el escáner y a una red se les da a leer o a mirar lo mismo, un cuento o una serie de fotografías. Luego se registra la actividad interna de la red y se ajusta una transformación lineal que la convierte en la respuesta de cada vóxel.

Después esa transformación se pone a prueba con estímulos que no ha visto. Si a partir de la actividad de la red se puede predecir cómo responde el cerebro a oraciones nuevas, los dos tienen que compartir parte de la información que llevan dentro.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/encoding-light.png" width="760" alt="Cómo se compara un cerebro con un modelo. La misma oración va a un modelo de lenguaje y a una persona en un escáner de fMRI. Una regresión lineal, ajustada con las oraciones de entrenamiento, convierte la actividad interna del modelo, que es un vector de números, en la respuesta de cada vóxel. Con oraciones nuevas, la respuesta predicha se compara con la medida, y la correlación se divide por el techo de ruido, es decir, por lo bien que el cerebro se predice a sí mismo entre mediciones repetidas o entre personas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/encoding-dark.png" width="760" alt="Cómo se compara un cerebro con un modelo. La misma oración va a un modelo de lenguaje y a una persona en un escáner de fMRI. Una regresión lineal, ajustada con las oraciones de entrenamiento, convierte la actividad interna del modelo, que es un vector de números, en la respuesta de cada vóxel. Con oraciones nuevas, la respuesta predicha se compara con la medida, y la correlación se divide por el techo de ruido, es decir, por lo bien que el cerebro se predice a sí mismo entre mediciones repetidas o entre personas" loading="lazy">

La predicción se puntúa con una correlación. Como el propio cerebro es ruidoso y nunca responde dos veces igual, esa nota se compara con un *techo de ruido*, que dice lo bien que un registro predice otro de la misma persona, o lo bien que lo predicen los de otras personas.

«El modelo explica el 80% de la varianza explicable» quiere decir que el cuadrado de su correlación es el 80% del cuadrado de ese techo, aunque hay artículos que dan el cociente sin elevar al cuadrado. El otro método común, el *análisis de similitud representacional*, se ahorra la transformación y compara qué estímulos le parecen semejantes al cerebro y cuáles a la red<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Khaligh-Razavi &amp; Kriegeskorte, 2014. doi.org.">2</a>]</sup>.

Los dos métodos contestan una pregunta más modesta de lo que parece. Muestran que dos sistemas guardan información común sobre los estímulos. De si la calculan de la misma manera no dicen nada.

Una transformación lineal es lo bastante flexible como para encontrar información compartida en maquinarias muy distintas. Y los detalles de la prueba pesan muchísimo, como se verá enseguida.

<details class="method" markdown="1">
<summary>Tres advertencias para leer estos estudios</summary>

Las correlaciones en bruto son pequeñas. En uno de los estudios de lenguaje más conocidos, los mejores modelos llegaron a una correlación de alrededor de 0,05 con vóxeles sueltos de fMRI, con un techo de 0,06<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Caucheteux &amp; King, 2022. doi.org.">3</a>]</sup>. A veces se está «cerca del techo» porque el techo queda a un palmo del suelo.

Además, el techo a veces se extrapola. El «casi 100% de la varianza explicable» del citadísimo artículo de Schrimpf et al. es un cociente de correlaciones, con techos de r = 0,17 a 0,32, calculados para un número infinito de participantes<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Schrimpf et al., 2021. doi.org.">4</a>]</sup>.

Mucho depende de cómo se repartan los datos. Si las oraciones de un mismo pasaje caen unas en el entrenamiento y otras en la prueba, al modelo le basta reconocer el pasaje para sacar buena nota.

Un reanálisis de 2026 encontró que varios de los resultados más conocidos del campo dependen de repartos así, y que en ellos GPT-2 empata con un modelo que solo sabe qué lugar ocupa cada oración en el experimento<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Hadidi et al., 2026. doi.org.">5</a>]</sup>.

</details>

## Los modelos de lenguaje y la red del lenguaje
{: id="language-models-and-the-brains-language-network"}

En el cerebro humano hay un grupo de regiones que responden cuando leemos o escuchamos hablar a alguien y que apenas se inmutan ante lo demás, sea aritmética, lógica, música o código.

El grupo de Evelina Fedorenko lo llama *red del lenguaje*. Está sobre todo en el hemisferio izquierdo, a lo largo del lóbulo temporal y en el giro frontal inferior. En el atlas de abajo, hecho con 804 personas, el color indica en cuántas de ellas estaba cada punto de la corteza entre los más selectivos al lenguaje.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/language-light.png" width="760" alt="Dónde está la red del lenguaje en la corteza, según un atlas de 804 personas. Los dos hemisferios se ven por fuera, sobre una corteza inflada. El violeta marca los puntos que en más personas estaban entre los que mejor distinguían las oraciones de las listas de palabras inventadas. El hemisferio izquierdo tiene manchas grandes e intensas en los giros frontales inferior y medio y a lo largo de todo el lóbulo temporal; el derecho, versiones más pequeñas y tenues de las mismas manchas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/language-dark.png" width="760" alt="Dónde está la red del lenguaje en la corteza, según un atlas de 804 personas. Los dos hemisferios se ven por fuera, sobre una corteza inflada. El violeta marca los puntos que en más personas estaban entre los que mejor distinguían las oraciones de las listas de palabras inventadas. El hemisferio izquierdo tiene manchas grandes e intensas en los giros frontales inferior y medio y a lo largo de todo el lóbulo temporal; el derecho, versiones más pequeñas y tenues de las mismas manchas" loading="lazy">

Desde 2021 un mismo resultado se ha repetido con fMRI, con magnetoencefalografía y con electrodos colocados sobre el cerebro de pacientes con epilepsia. La actividad interna de los modelos de lenguaje predice cómo responde esta red al lenguaje mejor que cualquier otro modelo que tengamos.

Schrimpf y sus colegas compararon 43 modelos, y los mejores fueron los Transformers. Cuanto mejor predecía un modelo la palabra siguiente, mejor predecía también el cerebro; la nota que sacara en las pruebas de comprensión del lenguaje, en cambio, no tenía nada que ver<sup class="cite">[<a href="#ref-4" id="cite-6" data-ref="4" aria-label="Referencia 4: Schrimpf et al., 2021. doi.org.">4</a>]</sup>.

Caucheteux y King entrenaron desde cero miles de Transformers y vieron que el parecido con el cerebro crecía a medida que aprendían a predecir las palabras por el contexto. La sorpresa fue que el parecido llegaba a su máximo antes de que los modelos alcanzaran el suyo: «las puntuaciones más altas de parecido con el cerebro no las consiguen los mejores Transformers de lenguaje»<sup class="cite">[<a href="#ref-3" id="cite-7" data-ref="3" aria-label="Referencia 3: Caucheteux &amp; King, 2022. doi.org.">3</a>]</sup>.

También cuenta el tamaño. Antonello, Vaidya y Huth entrenaron modelos de codificación con unas veinte horas de fMRI por persona, y las predicciones mejoraban con el tamaño del modelo de lenguaje, más o menos como un logaritmo. De 125 millones de parámetros a 30 mil millones ganaban alrededor de un 15%, y después se estancaban<sup class="cite">[<a href="#ref-6" id="cite-8" data-ref="6" aria-label="Referencia 6: Antonello et al., 2023. arxiv.org.">6</a>]</sup>.

En algunas regiones los mejores modelos se acercaron al techo. Y para eso no hay que leerse internet entero. Con 100 millones de palabras, más o menos las que oye un niño en diez años, GPT-2 predijo el cerebro tan bien como con miles de millones<sup class="cite">[<a href="#ref-7" id="cite-9" data-ref="7" aria-label="Referencia 7: Hosseini et al., 2024. doi.org.">7</a>]</sup>.

Hasta aquí, las buenas noticias. Falta saber en qué coinciden. Cuando Kauf y sus colegas desordenaron las palabras de las oraciones, la capacidad de predicción bajó solo entre un 8 y un 24%; cuando quitaron las palabras con contenido, los sustantivos, los verbos y demás, bajó hasta un 83%<sup class="cite">[<a href="#ref-8" id="cite-10" data-ref="8" aria-label="Referencia 8: Kauf et al., 2024. doi.org.">8</a>]</sup>.

Lo que los modelos comparten con la red del lenguaje es sobre todo el significado de las palabras, algo de cómo se combinan y mucha menos sintaxis de la que promete el nombre «modelo de lenguaje».

El reanálisis de 2026 fue más allá. En los conjuntos de datos clásicos, la posición de la oración, el ritmo al que llegan las palabras y unos embeddings estáticos, que asignan a cada palabra un vector fijo, explicaban entre los tres más del 80% de la capacidad predictiva de GPT-2-XL<sup class="cite">[<a href="#ref-5" id="cite-11" data-ref="5" aria-label="Referencia 5: Hadidi et al., 2026. doi.org.">5</a>]</sup>.

La historia más atractiva del campo dice que el cerebro se dedica a predecir la palabra siguiente, puesto que los modelos que mejor lo describen se dedican a eso. Hay datos que la apoyan y datos que la desinflan.

Goldstein y sus colegas registraron con 1339 electrodos el cerebro de nueve pacientes que escuchaban un podcast. Hasta 800 milisegundos antes de que se oyera una palabra, la actividad ya contenía información sobre ella, y después de oírla aparecía la sorpresa, muy a la manera de un modelo de lenguaje<sup class="cite">[<a href="#ref-9" id="cite-12" data-ref="9" aria-label="Referencia 9: Goldstein et al., 2022. doi.org.">9</a>]</sup>.

En 2026 Schönmann y sus colegas encontraron la misma huella al analizar el propio sonido del habla, y también en unos embeddings de palabras que no pueden predecir nada. La explicación es que en el habla natural cada palabra depende estadísticamente de sus vecinas<sup class="cite">[<a href="#ref-10" id="cite-13" data-ref="10" aria-label="Referencia 10: Schönmann et al., 2026. doi.org.">10</a>]</sup>.

El equipo de Goldstein ya lo había advertido: «Que compartan estos principios computacionales, sin embargo, no implica que el cerebro humano y los modelos de lenguaje profundos hagan esos cálculos de una manera parecida».

<p class="takeaway" markdown="1">Nada de lo que tenemos predice la red del lenguaje mejor que los modelos de lenguaje, y lo que captan es sobre todo el significado de las palabras. Si el cerebro maneja el lenguaje a fuerza de predecir la palabra siguiente, sigue sin saberse.</p>

### El lenguaje y el pensamiento van por redes distintas
{: id="language-and-thought-rely-on-different-networks"}

La red del lenguaje tiene otra propiedad, que importa más que cualquier correlación. Hay personas que pierden esta red tras un derrame y quedan con afasia global, sin poder entender ni construir oraciones, y aun así hacen cuentas, resuelven problemas de lógica y razonan sobre lo que creen los demás<sup class="cite">[<a href="#ref-11" id="cite-14" data-ref="11" aria-label="Referencia 11: Fedorenko &amp; Varley, 2016. doi.org.">11</a>]</sup>.

En las personas sanas, la red calla durante la aritmética, la lógica y la música. El lenguaje y el pensamiento son, en el cerebro, dos sistemas distintos que conversan<sup class="cite">[<a href="#ref-12" id="cite-15" data-ref="12" aria-label="Referencia 12: Fedorenko et al., 2024. doi.org.">12</a>]</sup>.

Mahowald, Ivanova y sus colegas sacaron de ahí una distinción para los modelos de lenguaje. La *competencia formal* es conocer las reglas y los patrones de una lengua; la *competencia funcional*, usar la lengua para razonar, hacer planes y saber cosas del mundo.

Ante un texto fluido, la tentación es deducir la segunda de la primera, la falacia de «habla bien, luego piensa bien»<sup class="cite">[<a href="#ref-13" id="cite-16" data-ref="13" aria-label="Referencia 13: Mahowald et al., 2024. doi.org.">13</a>]</sup>. Los datos del cerebro también las separan.

En una familia de modelos entrenados desde cero, el parecido con la red del lenguaje llegó a su máximo muy pronto, entre los 2 y los 8 mil millones de tokens de entrenamiento, mientras que el razonamiento y los conocimientos siguieron mejorando hasta los 300 mil millones<sup class="cite">[<a href="#ref-14" id="cite-17" data-ref="14" aria-label="Referencia 14: AlKhamissi et al., 2025. arxiv.org.">14</a>]</sup>.

Un gran modelo de lenguaje es, por tanto, dos cosas a la vez. En parte es un buen modelo de la red humana del lenguaje. Lo demás, la aritmética, los datos, el código, en el cerebro tiene que vivir en otro lado, y la red del lenguaje no dice en cuál.

### Del cerebro al texto
{: id="decoding-language-from-brain-scans"}

Esos mismos modelos sirven para descifrar lenguaje en la actividad cerebral. Sin más datos que los de la fMRI, Tang, LeBel, Jain y Huth recuperaron la idea general de historias que la gente oía o imaginaba y de películas mudas que veía. Un modelo GPT proponía secuencias de palabras, y un modelo de codificación elegía la que mejor explicaba el registro<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Referencia 15: Tang et al., 2023. doi.org.">15</a>]</sup>.

Lo que sale es una paráfrasis, con la mayoría de las palabras equivocadas y el sentido a salvo. El decodificador se entrenaba con unas 16 horas de registros de una persona, con las demás no servía y fallaba si esa persona se resistía pensando en otra cosa.

El uso más práctico está en la medicina. Con unos electrodos implantados en la corteza motora del habla, un hombre con ELA pudo hablar a través de una computadora a unas 32 palabras por minuto, con un 97,5% de aciertos, a lo largo de 248 horas de uso cotidiano<sup class="cite">[<a href="#ref-16" id="cite-19" data-ref="16" aria-label="Referencia 16: Card et al., 2024. doi.org.">16</a>]</sup>.

Un modelo de lenguaje corrige la salida en bruto y la convierte en oraciones probables. Lo que se lee es el intento de mover la boca. Ni a la red del lenguaje ni al pensamiento llega el aparato.

## Los modelos de visión y la corteza visual
{: id="vision-models-and-the-visual-cortex"}

Por el sistema visual empezó toda esta línea de trabajo, y ahí es donde está más madura.

La información visual sale de la corteza visual primaria, en la parte de atrás de la cabeza, y avanza por la cara inferior del cerebro. Las primeras áreas responden a los bordes; las siguientes, a las formas y las texturas, y las de la corteza inferotemporal, a objetos enteros y caras. Esta *vía ventral* es una jerarquía, como las capas apiladas de una red convolucional.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/ventral-light.png" width="760" alt="La vía ventral va de la parte de atrás de la cabeza hacia delante, por la cara inferior del cerebro. El hemisferio izquierdo se ve por fuera, por dentro y desde abajo, con tres tonos: la corteza visual temprana, en el polo de atrás y a lo largo de la cisura calcarina; las etapas intermedias, en la superficie occipital lateral, y las tardías, en los giros fusiforme y temporal inferior, en la cara inferior del lóbulo temporal" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/ventral-dark.png" width="760" alt="La vía ventral va de la parte de atrás de la cabeza hacia delante, por la cara inferior del cerebro. El hemisferio izquierdo se ve por fuera, por dentro y desde abajo, con tres tonos: la corteza visual temprana, en el polo de atrás y a lo largo de la cisura calcarina; las etapas intermedias, en la superficie occipital lateral, y las tardías, en los giros fusiforme y temporal inferior, en la cara inferior del lóbulo temporal" loading="lazy">

En 2014 Yamins, DiCarlo y sus colegas mostraron que el parecido no se queda en el esquema. Entrenaron redes solo para reconocer objetos, sin ajustarlas nunca a datos neuronales, y vieron que cuanto mejor clasificaba una red, mejor predecía su capa superior cada punto registrado en la corteza inferotemporal de los monos. Una capa intermedia predecía el área V4.

El mejor modelo predijo el 48,5% de la varianza explicable de la corteza inferotemporal (IT), casi el doble que cualquier modelo anterior<sup class="cite">[<a href="#ref-17" id="cite-20" data-ref="17" aria-label="Referencia 17: Yamins et al., 2014. doi.org.">17</a>]</sup>. Un sistema entrenado para una tarea había llegado por su cuenta, en parte, a la representación que la evolución y el desarrollo habían producido para esa misma tarea.

Lo que vino después es el giro más instructivo de esta historia. Si acertar más había acercado las redes al cerebro, bastaría con seguir mejorándolas para que se le parecieran cada vez más.

Durante un tiempo fue así. Después, cuatro grupos con datos distintos encontraron que el filón se había agotado.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/vision-light.png" width="760" alt="Qué pasó con el parecido al cerebro cuando las redes de visión se hicieron más exactas. Yamins et al., 2014: una red entrenada solo para clasificar objetos predijo el 48,5% de la varianza explicable de la corteza inferotemporal del mono. Brain-Score, 2018: el vínculo entre la exactitud en ImageNet y el parecido con el cerebro se debilita por encima del 70%. Linsley et al., 2023: entre 135 redes, las más exactas eran peores modelos de IT. Gokce y Schrimpf, 2025: en más de 600 modelos, el acuerdo con la conducta siguió mejorando con la escala y el acuerdo con las neuronas se estancó. Conwell et al., 2024: la exactitud en ImageNet no guardaba relación con lo bien que 224 modelos predecían la fMRI humana" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/vision-dark.png" width="760" alt="Qué pasó con el parecido al cerebro cuando las redes de visión se hicieron más exactas. Yamins et al., 2014: una red entrenada solo para clasificar objetos predijo el 48,5% de la varianza explicable de la corteza inferotemporal del mono. Brain-Score, 2018: el vínculo entre la exactitud en ImageNet y el parecido con el cerebro se debilita por encima del 70%. Linsley et al., 2023: entre 135 redes, las más exactas eran peores modelos de IT. Gokce y Schrimpf, 2025: en más de 600 modelos, el acuerdo con la conducta siguió mejorando con la escala y el acuerdo con las neuronas se estancó. Conwell et al., 2024: la exactitud en ImageNet no guardaba relación con lo bien que 224 modelos predecían la fMRI humana" loading="lazy">

Brain-Score es un benchmark que compara las redes con registros de monos. En él, el vínculo entre acertar en ImageNet, la prueba clásica de clasificar fotografías, y parecerse al cerebro se debilita por encima del 70% de aciertos, más o menos<sup class="cite">[<a href="#ref-18" id="cite-21" data-ref="18" aria-label="Referencia 18: Schrimpf et al., 2018. doi.org.">18</a>]</sup>. Linsley y sus colegas compararon 135 redes y vieron que las más exactas se habían vuelto *peores* modelos de IT<sup class="cite">[<a href="#ref-19" id="cite-22" data-ref="19" aria-label="Referencia 19: Linsley et al., 2023. arxiv.org.">19</a>]</sup>.

En más de 600 modelos entrenados en condiciones controladas, el acuerdo con la conducta siguió mejorando con la escala, pero el acuerdo con las neuronas se estancó<sup class="cite">[<a href="#ref-20" id="cite-23" data-ref="20" aria-label="Referencia 20: Gokce &amp; Schrimpf, 2025. arxiv.org.">20</a>]</sup>. Y en la fMRI humana del Natural Scenes Dataset, la exactitud en ImageNet no servía para predecir cuánto se parecía un modelo al cerebro: la correlación de rangos fue de −0,006 con una medida y de 0,17 con otra<sup class="cite">[<a href="#ref-21" id="cite-24" data-ref="21" aria-label="Referencia 21: Conwell et al., 2024. doi.org.">21</a>]</sup>.

Este último estudio, el de Conwell y sus colegas, con 224 modelos y 1800 millones de regresiones, encontró algo todavía más incómodo.

Entrenados de la misma manera, las redes convolucionales y los Transformers sacaron casi la misma nota, r = 0,67 y 0,66. De los 224 modelos, 126 cabían en una franja de 0,1, y algunos cuyas representaciones apenas se correlacionaban entre sí puntuaron igual en parecido con el cerebro. Además, según cuál de dos versiones razonables del análisis se usara, los mismos modelos explicaban cerca del 31% de la varianza explicable o cerca del 79,5%.

Lo que más pesaba era con qué imágenes se había entrenado el modelo. La conclusión de los autores habla de nuestros instrumentos tanto como del cerebro: «los métodos habituales para vincular modelos y cerebros quizá sean demasiado flexibles».

<p class="callout callout-key" markdown="1">Las redes entrenadas para una tarea predijeron la corteza visual mejor que cualquier modelo hecho a mano. Desde entonces, acertar más ha dejado de acercarlas al cerebro, la arquitectura casi no importa y la vara de medir es más elástica de lo que dan a entender las puntuaciones.</p>

### En qué se distinguen la vista humana y la artificial
{: id="how-human-and-machine-vision-differ"}

Las diferencias asoman en la conducta. Ante imágenes con la forma de un objeto y la textura de otro, como la silueta de un gato rellena de piel de elefante, la gente nombra la forma el 95,9% de las veces; las redes entrenadas con ImageNet nombran sobre todo la textura<sup class="cite">[<a href="#ref-22" id="cite-25" data-ref="22" aria-label="Referencia 22: Geirhos et al., 2019. arxiv.org.">22</a>]</sup>.

En una tarea de buscar el intruso que obliga a captar la forma en 3D de un objeto visto desde varios ángulos, las personas aciertan el 78% de las veces, y el mejor modelo de visión, el 44%<sup class="cite">[<a href="#ref-23" id="cite-26" data-ref="23" aria-label="Referencia 23: Bonnen et al., 2024. arxiv.org.">23</a>]</sup>. Los modelos multimodales punteros de 2024 resolvieron una prueba clásica de rotación mental el 33% de las veces, frente al 78,5% de las personas y el 25% que da el azar<sup class="cite">[<a href="#ref-24" id="cite-27" data-ref="24" aria-label="Referencia 24: Ramakrishnan et al., 2025. arxiv.org.">24</a>]</sup>.

Una de las diferencias resultó más pequeña de lo que parecía. Bastan unos cambios diminutos, invisibles, para que una red vea en la imagen otro objeto, y eso parecía demostrar que las redes son frágiles y los cerebros no.

Pero unos investigadores atacaron del mismo modo las neuronas de la corteza IT de unos monos, y sus respuestas resultaron más o menos tan frágiles como las de las redes entrenadas para resistir esos ataques<sup class="cite">[<a href="#ref-25" id="cite-28" data-ref="25" aria-label="Referencia 25: Guo et al., 2022. arxiv.org.">25</a>]</sup>.

Las personas aguantan porque pueden volver a mirar. Si solo ven la imagen durante 63 milisegundos y otra la tapa enseguida, se dejan desviar por las mismas perturbaciones que engañan a las redes<sup class="cite">[<a href="#ref-26" id="cite-29" data-ref="26" aria-label="Referencia 26: Elsayed et al., 2018. arxiv.org.">26</a>]</sup>.

### Del cerebro a la imagen
{: id="reconstructing-images-from-brain-activity"}

Las imágenes «reconstruidas a partir del cerebro» que quizá haya visto usted salieron del Natural Scenes Dataset. Ocho personas pasaron cada una entre 30 y 40 sesiones en un escáner de 7 teslas, a lo largo de un año, y miraron entre 9000 y 10 000 fotografías<sup class="cite">[<a href="#ref-27" id="cite-30" data-ref="27" aria-label="Referencia 27: Allen et al., 2022. doi.org.">27</a>]</sup>.

Sistemas como MindEye2 trasladan esos registros al espacio de entrada de un generador de imágenes. Cuando tiene que elegir entre 300 fotografías la que vio una persona, MindEye2 acierta el 98,8% de las veces; si de una persona nueva solo hay una hora de datos, además de las 40 horas de cada una de otras siete, el 79,0%<sup class="cite">[<a href="#ref-28" id="cite-31" data-ref="28" aria-label="Referencia 28: Scotti et al., 2024. arxiv.org.">28</a>]</sup>.

La identificación es real; la reconstrucción es sobre todo obra del generador. Se vio con un conjunto de datos hecho a propósito para que las imágenes de prueba fueran de categorías ausentes del entrenamiento. Los mismos métodos dibujaron, con mucho realismo, las categorías del entrenamiento en vez de lo que la gente había visto, y a las figuras geométricas las convirtieron en fotografías.

Según los autores, lo que hacen estos métodos es «una combinación de “clasificación” y “alucinación”»<sup class="cite">[<a href="#ref-29" id="cite-32" data-ref="29" aria-label="Referencia 29: Shirakawa et al., 2025. arxiv.org.">29</a>]</sup>. El cerebro da una orientación aproximada, y el cuadro lo pinta un modelo entrenado con miles de millones de imágenes.

## Células de lugar, células de rejilla y el hipocampo
{: id="place-cells-grid-cells-and-the-hippocampus"}

De los mapas que lleva dentro el cerebro, el que mejor se entiende está en el hipocampo y en su vecina, la corteza entorrinal. Las *células de lugar* se disparan cuando el animal está en un punto concreto; las *células de rejilla*, en cada vértice de una retícula triangular que cubre todo el entorno. Por descubrirlas, John O'Keefe, May-Britt Moser y Edvard Moser compartieron el Nobel de 2014<sup class="cite">[<a href="#ref-30" id="cite-33" data-ref="30" aria-label="Referencia 30: Hafting et al., 2005. doi.org.">30</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/space-light.png" width="760" alt="Dónde está el hipocampo y cómo se disparan una célula de lugar y una de rejilla. A la izquierda, un corte coronal del cerebro con los dos hipocampos resaltados. A la derecha, dos mapas de disparo idealizados en una caja de un metro: la célula de lugar se dispara en un solo punto, y la de rejilla, en cada vértice de una retícula triangular" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/space-dark.png" width="760" alt="Dónde está el hipocampo y cómo se disparan una célula de lugar y una de rejilla. A la izquierda, un corte coronal del cerebro con los dos hipocampos resaltados. A la derecha, dos mapas de disparo idealizados en una caja de un metro: la célula de lugar se dispara en un solo punto, y la de rejilla, en cada vértice de una retícula triangular" loading="lazy">

En 2018 un equipo de DeepMind entrenó una red recurrente para que llevara la cuenta de su posición a partir de sus propios movimientos. En ella aparecieron unidades parecidas a las células de rejilla, más o menos la cuarta parte de una capa, con escalas como las de una rata. Un agente que las usaba recorría laberintos y tomaba atajos<sup class="cite">[<a href="#ref-31" id="cite-34" data-ref="31" aria-label="Referencia 31: Banino et al., 2018. doi.org.">31</a>]</sup>.

Parecía que la tarea bastaba para explicar un tipo de célula. Entonces Schaeffer, Khona y Fiete entrenaron más de 11 000 redes como esa.

La mayoría aprendió a llevar la cuenta de la posición. En menos del 10% surgieron unidades de tipo rejilla, y solo con una manera muy concreta de leer la posición, elegida a mano. Los cerebros de verdad tienen varios módulos de rejilla, cada uno con su escala, y eso no apareció nunca<sup class="cite">[<a href="#ref-32" id="cite-35" data-ref="32" aria-label="Referencia 32: Schaeffer et al., 2022. doi.org.">32</a>]</sup>.

Además, las redes de DeepMind habían necesitado dropout, es decir, apagar unidades al azar durante el entrenamiento. La rejilla venía en parte de la tarea y en parte de las decisiones de quien hizo el modelo.

Un modelo también puede aparentar un mapa que no tiene. Unos Transformers entrenados con recorridos de taxi por Manhattan, giro a giro, elegían casi siempre un giro válido y encontraban a menudo la ruta más corta. El plano que se deducía de su conducta, sin embargo, era imposible, con calles en direcciones que la ciudad no tiene.

Bastó con cambiar el 1% de los giros por desvíos al azar para que solo el 69% de las rutas siguieran siendo válidas; con el 10%, quedó un 8%<sup class="cite">[<a href="#ref-33" id="cite-36" data-ref="33" aria-label="Referencia 33: Vafa et al., 2024. arxiv.org.">33</a>]</sup>.

### Los sistemas de memoria y la ventana de contexto
{: id="memory-systems-and-the-context-window"}

El cerebro tiene varios sistemas de memoria, un modelo de lenguaje tiene varios almacenes, y dan ganas de emparejarlos. La comparación es un buen mapa, siempre que no se lo confunda con el territorio.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/memory-light.png" width="760" alt="Los sistemas de memoria humanos, emparejados con los almacenes de un modelo de lenguaje. La memoria de trabajo, unos cuatro bloques que se mantienen activos, con la ventana de contexto, cien mil tokens o más que están ahí de forma pasiva y se aprovechan peor en el medio. La memoria episódica, los recuerdos de lo vivido que se graban a la primera, con la búsqueda de documentos, que no son el pasado del modelo. La memoria semántica, datos consolidados despacio, con los pesos, absorbidos despacio en el entrenamiento. La consolidación, que repite lo vivido durante el sueño, con nada: lo que ocurre en una conversación nunca llega a los pesos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/memory-dark.png" width="760" alt="Los sistemas de memoria humanos, emparejados con los almacenes de un modelo de lenguaje. La memoria de trabajo, unos cuatro bloques que se mantienen activos, con la ventana de contexto, cien mil tokens o más que están ahí de forma pasiva y se aprovechan peor en el medio. La memoria episódica, los recuerdos de lo vivido que se graban a la primera, con la búsqueda de documentos, que no son el pasado del modelo. La memoria semántica, datos consolidados despacio, con los pesos, absorbidos despacio en el entrenamiento. La consolidación, que repite lo vivido durante el sueño, con nada: lo que ocurre en una conversación nunca llega a los pesos" loading="lazy">

Los pesos de un modelo guardan lo que absorbió poco a poco en el entrenamiento, todo repartido y sin que cada dato tenga su sitio. Recuerdan vagamente a la *memoria semántica*, la de quien sabe que París está en Francia y no se acuerda de cuándo lo aprendió.

La ventana de contexto contiene la conversación en curso, disponible entera de una vez y perdida en cuanto termina, y tiene un aire de *memoria de trabajo*. Los sistemas que buscan en una base de datos y pegan los documentos en el contexto hacen algo que se parece, de lejos, a evocar un *episodio*.

Las tres analogías cojean, y es instructivo ver de qué pie. La memoria de trabajo humana retiene unos cuatro bloques de sentido a la vez<sup class="cite">[<a href="#ref-34" id="cite-37" data-ref="34" aria-label="Referencia 34: Cowan, 2001. doi.org.">34</a>]</sup>; una ventana de contexto, cien mil tokens o más.

Pero los modelos no aprovechan por igual todo un contexto largo. Lo que está en el medio lo usan peor que lo del principio y lo del final, y la curva sale en forma de U. A las personas les pasa algo parecido con las listas, de las que recuerdan mejor lo primero y lo último, y los psicólogos lo llaman efecto de posición serial<sup class="cite">[<a href="#ref-35" id="cite-38" data-ref="35" aria-label="Referencia 35: Liu et al., 2024. doi.org.">35</a>]</sup>.

La búsqueda trae documentos, y ninguno es una vivencia del propio sistema. Y la atención equivale, matemáticamente, a un paso de actualización de una memoria asociativa, el tipo de red que los neurocientíficos usan desde hace mucho como modelo del recuerdo<sup class="cite">[<a href="#ref-36" id="cite-39" data-ref="36" aria-label="Referencia 36: Ramsauer et al., 2021. arxiv.org.">36</a>]</sup>. Eso habla de las ecuaciones; del hipocampo no dice nada.

La diferencia más honda está en la consolidación. Lo que ocurre durante el día, el cerebro lo repite mientras duerme: las células que se dispararon juntas en una tarea vuelven a dispararse juntas, en secuencias comprimidas unas veinte veces ([Lee & Wilson, 2002](https://doi.org/10.1016/S0896-6273(02)01096-6)).

Si se suprimen las ondas rápidas del hipocampo en las que viaja esa repetición, la memoria empeora; si se alargan, mejora<sup class="cite">[<a href="#ref-37" id="cite-40" data-ref="37" aria-label="Referencia 37: Girardeau et al., 2009. doi.org.">37</a>, <a href="#ref-38" id="cite-41" data-ref="38" aria-label="Referencia 38: Fernández-Ruiz et al., 2019. doi.org.">38</a>]</sup>. Un modelo de lenguaje en servicio no tiene un paso así, y nada de lo que aprende en una conversación llega a los pesos.

Si se lo sigue entrenando con datos nuevos, borra los viejos, y las redes profundas corrientes, entrenadas sin parar, van perdiendo poco a poco la capacidad misma de aprender<sup class="cite">[<a href="#ref-39" id="cite-42" data-ref="39" aria-label="Referencia 39: Dohare et al., 2024. doi.org.">39</a>]</sup>. El cerebro aprende toda la vida.

## La dopamina y el aprendizaje por refuerzo
{: id="dopamine-and-reinforcement-learning"}

La coincidencia más limpia se dio en una dirección inesperada, de la IA al cerebro. En los años ochenta, los investigadores del aprendizaje por refuerzo idearon las *diferencias temporales*, un método con el que un agente aprende a predecir la recompensa futura guiándose por el error, es decir, por la diferencia entre lo que esperaba y lo que recibió.

En 1997 Schultz, Dayan y Montague mostraron que las neuronas dopaminérgicas del mesencéfalo del mono se disparan exactamente como ese error<sup class="cite">[<a href="#ref-40" id="cite-43" data-ref="40" aria-label="Referencia 40: Schultz et al., 1997. doi.org.">40</a>]</sup>. Ante una gota de jugo inesperada, sueltan una ráfaga.

Cuando una luz ya anuncia el jugo sin fallar, la ráfaga se muda a la luz, y el jugo deja de provocar respuesta. Si entonces el jugo no llega, las neuronas callan en el momento en que tocaba.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/dopamine-light.png" width="760" alt="El error de predicción antes de aprender, después de aprender y cuando el jugo no llega. Son tres paneles, calculados con un modelo de diferencias temporales. Antes de aprender hay un pico positivo cuando llega el jugo. Después de aprender, el pico se ha trasladado a la señal que anuncia el jugo, y en el jugo no hay nada. Si el jugo se retira, hay un pico en la señal y una caída negativa en el momento en que se esperaba. Son los tres patrones que Schultz y sus colegas registraron en las neuronas dopaminérgicas de los monos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/dopamine-dark.png" width="760" alt="El error de predicción antes de aprender, después de aprender y cuando el jugo no llega. Son tres paneles, calculados con un modelo de diferencias temporales. Antes de aprender hay un pico positivo cuando llega el jugo. Después de aprender, el pico se ha trasladado a la señal que anuncia el jugo, y en el jugo no hay nada. Si el jugo se retira, hay un pico en la señal y una caída negativa en el momento en que se esperaba. Son los tres patrones que Schultz y sus colegas registraron en las neuronas dopaminérgicas de los monos" loading="lazy">

El gráfico de arriba no es un registro de neuronas. Lo calculé para este artículo con un modelo de diferencias temporales, y reproduce los tres patrones que mostraron las neuronas de los monos.

La historia continuó. En IA, el aprendizaje por refuerzo *distribucional* predice toda la gama de recompensas posibles en vez de su promedio, con unos predictores optimistas y otros pesimistas.

Dabney y sus colegas predijeron que las neuronas dopaminérgicas tendrían la misma variedad de caracteres, y la encontraron en registros de ratones: cada una pasaba del silencio al disparo con un tamaño de recompensa distinto<sup class="cite">[<a href="#ref-41" id="cite-44" data-ref="41" aria-label="Referencia 41: Dabney et al., 2020. doi.org.">41</a>]</sup>.

En 2025 otros dos trabajos describieron neuronas dopaminérgicas que operan a la vez en muchas escalas de tiempo y codifican un mapa de cuánta recompensa esperar y cuándo<sup class="cite">[<a href="#ref-42" id="cite-45" data-ref="42" aria-label="Referencia 42: Masset et al., 2025. doi.org.">42</a>, <a href="#ref-43" id="cite-46" data-ref="43" aria-label="Referencia 43: Sousa et al., 2025. doi.org.">43</a>]</sup>.

Dos reparos, para no entusiasmarse de más. El resultado distribucional se apoya en unas decenas de células de cinco ratones. Y la propia teoría del error de predicción tiene un rival serio, porque un estudio cuidadoso de 2022 concluyó que la liberación de dopamina en el núcleo accumbens sigue las asociaciones causales en lugar de los errores de predicción<sup class="cite">[<a href="#ref-44" id="cite-47" data-ref="44" aria-label="Referencia 44: Jeong et al., 2022. doi.org.">44</a>]</sup>.

La analogía que más se oye, la de la dopamina con el aprendizaje por refuerzo que convierte un modelo de lenguaje en un asistente de chat, es la más floja. Los dos usan un solo número para decir «más de esto».

Pero en el RLHF, el aprendizaje por refuerzo a partir de opiniones humanas, ese número sale de un segundo modelo, entrenado para adivinar qué prefiere la gente, y quien lo persigue con demasiado empeño acaba con respuestas peores<sup class="cite">[<a href="#ref-45" id="cite-48" data-ref="45" aria-label="Referencia 45: Gao et al., 2023. arxiv.org.">45</a>]</sup> y más aduladoras<sup class="cite">[<a href="#ref-46" id="cite-49" data-ref="46" aria-label="Referencia 46: Sharma et al., 2023. arxiv.org.">46</a>]</sup>. A GPT-4 ese entrenamiento le estropeó también la noción de cuánto fiarse de sí mismo. Antes su confianza coincidía casi a la perfección con sus aciertos; después, el desajuste fue diez veces mayor<sup class="cite">[<a href="#ref-47" id="cite-50" data-ref="47" aria-label="Referencia 47: OpenAI, 2023. arxiv.org.">47</a>]</sup>.

## La física intuitiva, los robots y la paradoja de Moravec
{: id="intuitive-physics-robots-and-moravecs-paradox"}

En 1988 el investigador en robótica Hans Moravec observó que lo que a las personas les cuesta, el ajedrez, la lógica, los exámenes, a las computadoras les resultaba fácil, y que lo que un niño de un año hace sin pensar, ver y moverse, era lo más difícil de todo. Casi cuarenta años de progreso han dejado la paradoja en pie y le han puesto cifras.

Los modelos de video que se entrenan para predecir las partes tapadas de grabaciones naturales aprenden algo de física intuitiva. En una prueba clásica, tomada de la investigación con bebés, hay que distinguir un video posible de uno imposible, en el que una pelota desaparece detrás de una pantalla o salta de un sitio a otro. Uno de esos modelos, V-JEPA, acierta el 98% de las veces<sup class="cite">[<a href="#ref-48" id="cite-51" data-ref="48" aria-label="Referencia 48: Garrido et al., 2025. arxiv.org.">48</a>]</sup>.

En una versión más difícil de la misma prueba, con escenas más complejas, las personas aciertan el 96,4% de las veces, y los mejores modelos, poco más que una moneda al aire.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/physics-light.png" width="760" alt="Cuántas veces aciertan las personas y los modelos al distinguir videos posibles de imposibles, en la prueba IntPhys 2. Las personas, por mayoría de tres, el 96,4%. Los mejores modelos están cerca del 50% que da el azar: V-JEPA 2, 57,5%; Gemini 2.5 Flash, 55,6%; GPT-4o, 53,8%; V-JEPA con RoPE, 53,8%; Qwen-VL 2.5, 52,3%; Cosmos-4B, 49,4%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/physics-dark.png" width="760" alt="Cuántas veces aciertan las personas y los modelos al distinguir videos posibles de imposibles, en la prueba IntPhys 2. Las personas, por mayoría de tres, el 96,4%. Los mejores modelos están cerca del 50% que da el azar: V-JEPA 2, 57,5%; Gemini 2.5 Flash, 55,6%; GPT-4o, 53,8%; V-JEPA con RoPE, 53,8%; Qwen-VL 2.5, 52,3%; Cosmos-4B, 49,4%" loading="lazy">

Los robots ahora toman conocimientos prestados de la web. RT-2, un modelo de visión y lenguaje ajustado para emitir acciones de robot, casi duplicó el éxito de su antecesor con objetos y entornos que no había visto, del 32 al 62%, y podía cumplir órdenes como «levanta el objeto que serviría de martillo improvisado».

Sus autores dejaron claro el límite: «el robot no adquiere ninguna capacidad de ejecutar movimientos nuevos»<sup class="cite">[<a href="#ref-49" id="cite-52" data-ref="49" aria-label="Referencia 49: Brohan et al., 2023. arxiv.org.">49</a>]</sup>.

V-JEPA 2, usado como modelo del mundo para guiar un brazo robótico, agarró una taza el 65% de las veces y una caja el 25%, y necesitó 16 segundos para planear cada movimiento<sup class="cite">[<a href="#ref-50" id="cite-53" data-ref="50" aria-label="Referencia 50: Assran et al., 2025. arxiv.org.">50</a>]</sup>. No existe ningún benchmark que mida la destreza de personas y robots en las mismas tareas, lo cual ya dice algo.

El vínculo entre cerebro y modelo se mantiene también en el control motor, si el cuerpo se simula con detalle. Una red aprendió a manejar una rata virtual muy realista y a imitar los movimientos de ratas de verdad. Su actividad predijo la de las neuronas de la corteza motora y del estriado de esas ratas mejor que cualquier rasgo medido de los movimientos<sup class="cite">[<a href="#ref-51" id="cite-54" data-ref="51" aria-label="Referencia 51: Aldarondo et al., 2024. doi.org.">51</a>]</sup>.

## Qué sistemas del cerebro tienen equivalente en la IA
{: id="which-brain-systems-have-an-ai-counterpart"}

Con todo lo anterior se puede dibujar un mapa. Cada sistema del cerebro lleva un color según lo cerca que esté su mejor equivalente en la IA. El equivalente es cercano si los modelos predicen la actividad del sistema o reproducen su huella, parcial si hacen algo de su trabajo sin tener sus propiedades, y ausente si no hay nada que comparar.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/modules-light.png" width="760" alt="Qué sistemas del cerebro tienen un equivalente en la IA. El hemisferio izquierdo se ve por fuera y por dentro. Equivalente cercano: la corteza visual, la corteza auditiva y la red del lenguaje. Parcial: la corteza motora, la corteza prefrontal dorsolateral y la región parahipocampal. Todavía ninguno: la ínsula, la corteza cingulada anterior y la prefrontal ventromedial, que se ocupan del estado del cuerpo y de la emoción" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/modules-dark.png" width="760" alt="Qué sistemas del cerebro tienen un equivalente en la IA. El hemisferio izquierdo se ve por fuera y por dentro. Equivalente cercano: la corteza visual, la corteza auditiva y la red del lenguaje. Parcial: la corteza motora, la corteza prefrontal dorsolateral y la región parahipocampal. Todavía ninguno: la ínsula, la corteza cingulada anterior y la prefrontal ventromedial, que se ocupan del estado del cuerpo y de la emoción" loading="lazy">

La tabla pone nombre a los sistemas que hay detrás de los colores y dice con qué se comparó cada uno.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/modtable-light.png" width="760" alt="Los sistemas del cerebro y sus equivalentes más cercanos en la IA. Cercano: la visión y las redes de visión, que predicen la vía ventral, aunque ya no mejoran; el oído y el habla y modelos como Whisper, que predicen la jerarquía que va del sonido al lenguaje; la red del lenguaje y los modelos de lenguaje, que la predicen sobre todo por el significado de las palabras; la señal de aprendizaje de la dopamina y las diferencias temporales, que predijeron propiedades nuevas de las neuronas. Parcial: el hipocampo y el espacio, donde las rejillas solo aparecen por diseño y no hay consolidación; la corteza motora y los modelos de robots, que han ganado conocimientos de la web y ningún movimiento nuevo; el control prefrontal y los modelos de razonamiento, sin coincidencia medida en el cerebro. Ausente: la ínsula y la interocepción, porque no hay cuerpo que sentir, y el sueño y los neuromoduladores, sin equivalente" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/modtable-dark.png" width="760" alt="Los sistemas del cerebro y sus equivalentes más cercanos en la IA. Cercano: la visión y las redes de visión, que predicen la vía ventral, aunque ya no mejoran; el oído y el habla y modelos como Whisper, que predicen la jerarquía que va del sonido al lenguaje; la red del lenguaje y los modelos de lenguaje, que la predicen sobre todo por el significado de las palabras; la señal de aprendizaje de la dopamina y las diferencias temporales, que predijeron propiedades nuevas de las neuronas. Parcial: el hipocampo y el espacio, donde las rejillas solo aparecen por diseño y no hay consolidación; la corteza motora y los modelos de robots, que han ganado conocimientos de la web y ningún movimiento nuevo; el control prefrontal y los modelos de razonamiento, sin coincidencia medida en el cerebro. Ausente: la ínsula y la interocepción, porque no hay cuerpo que sentir, y el sueño y los neuromoduladores, sin equivalente" loading="lazy">

Las coincidencias más fuertes están en los sistemas sensoriales, en el lenguaje y en la señal de aprendizaje de la dopamina, y tienen algo en común. En todos los casos el modelo se entrenó con una gran cantidad de datos como los que recibe el cerebro, para un trabajo semejante, y el parecido salió del entrenamiento sin que nadie lo hubiera puesto ahí.

Las más débiles están en los sistemas que gobiernan el cuerpo, sostienen el yo y siguen aprendiendo toda la vida.

## ¿Es el cerebro más eficiente que la IA?
{: id="is-the-brain-more-efficient-than-ai"}

Sobre esto se escriben más disparates que sobre ninguna otra cosa, así que aquí las cifras van con sus unidades y con su incertidumbre.

### La energía
{: id="energy"}

Lo que siempre se dice es que un cerebro funciona con 20 vatios. Esa es la energía de la glucosa que quema; la tomografía por emisión de positrones la deja más cerca de 17 W, y solo unos 6 W acaban en forma de ATP, el combustible con el que trabajan las células.

Al cerebro se le va la mayor parte de la energía en mover señales, y bastante menos en calcular con ellas. Según una auditoría energética de la corteza humana, la comunicación a larga distancia cuesta unos 3,5 W, y el cálculo en sentido estricto, el de las sinapsis, alrededor de 0,1 W<sup class="cite">[<a href="#ref-52" id="cite-55" data-ref="52" aria-label="Referencia 52: Levy &amp; Calvert, 2021. doi.org.">52</a>]</sup>. Las computadoras tienen el mismo problema, porque mover los datos les cuesta más energía que hacer cuentas con ellos.

Donde la IA queda como una derrochadora es en el entrenamiento. Veinte años de un cerebro de 20 vatios son unos 3,5 megavatios-hora. Entrenar GPT-3 costó 1287 MWh<sup class="cite">[<a href="#ref-53" id="cite-56" data-ref="53" aria-label="Referencia 53: Patterson et al., 2021. arxiv.org.">53</a>]</sup>. Llama 3.1 405B necesitó 30,84 millones de horas de GPU, que solo en las tarjetas son unos 22 GWh<sup class="cite">[<a href="#ref-54" id="cite-57" data-ref="54" aria-label="Referencia 54: Meta, 2024. arxiv.org.">54</a>]</sup>, y Epoch AI calcula que Grok 4 gastó unos 310 GWh<sup class="cite">[<a href="#ref-55" id="cite-58" data-ref="55" aria-label="Referencia 55: Epoch AI, 2025. epoch.ai.">55</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/energy-light.png" width="760" alt="Cuánta energía gastan el cerebro y los modelos de IA en entrenarse y en contestar. Son dos gráficos de barras en escala logarítmica. Entrenarse: un cerebro durante 20 años a 20 vatios, 3,5 megavatios-hora; GPT-3, 1287; Llama 3.1 405B, unos 21 600 solo en sus GPU; Grok 4, unos 310 000, según una estimación. Contestar: un cerebro en un minuto, 0,33 vatios-hora; la consulta mediana a Gemini, 0,24; una consulta típica a GPT-4o, 0,3; una con 10 000 tokens de entrada, 2,5, y con 100 000, unos 40" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/energy-dark.png" width="760" alt="Cuánta energía gastan el cerebro y los modelos de IA en entrenarse y en contestar. Son dos gráficos de barras en escala logarítmica. Entrenarse: un cerebro durante 20 años a 20 vatios, 3,5 megavatios-hora; GPT-3, 1287; Llama 3.1 405B, unos 21 600 solo en sus GPU; Grok 4, unos 310 000, según una estimación. Contestar: un cerebro en un minuto, 0,33 vatios-hora; la consulta mediana a Gemini, 0,24; una consulta típica a GPT-4o, 0,3; una con 10 000 tokens de entrada, 2,5, y con 100 000, unos 40" loading="lazy">

Pero el entrenamiento se paga una vez y se reparte entre todos los que usan después el modelo. Una respuesta de un chatbot sale barata. En 2025 Google midió 0,24 vatios-hora para la consulta mediana de texto a Gemini, 33 veces menos que un año antes<sup class="cite">[<a href="#ref-56" id="cite-59" data-ref="56" aria-label="Referencia 56: Elsworth et al., 2025. arxiv.org.">56</a>]</sup>, y Epoch AI calcula unos 0,3 Wh para una consulta típica a GPT-4o<sup class="cite">[<a href="#ref-57" id="cite-60" data-ref="57" aria-label="Referencia 57: You, 2025. epoch.ai.">57</a>]</sup>.

Es lo que gasta un cerebro en unos 45 segundos. Los prompts largos y el razonamiento cuestan mucho más.

Comparar operación por operación obliga a especular, porque un cerebro no hace operaciones de coma flotante. El cálculo más cuidadoso dice que para igualar un cerebro harían falta unas 10¹⁵ operaciones por segundo, con un margen verosímil de 10¹³ a 10¹⁷<sup class="cite">[<a href="#ref-58" id="cite-61" data-ref="58" aria-label="Referencia 58: Carlsmith, 2020. openphilanthropy.org.">58</a>]</sup>.

Con el valor central, un cerebro hace unas 5 × 10¹³ operaciones por julio, y una GPU H100 a pleno rendimiento, unas 1,4 × 10¹², de modo que el cerebro es algunas decenas de veces más eficiente. Si se recorre todo el margen, puede ser desde tres veces peor hasta unos pocos miles de veces mejor.

### Los datos
{: id="data"}

Aquí la distancia es mayor y mucho menos dudosa. Un niño oye entre diez y cien millones de palabras antes de la adolescencia<sup class="cite">[<a href="#ref-59" id="cite-62" data-ref="59" aria-label="Referencia 59: Frank, 2023. doi.org.">59</a>]</sup>; Llama 3.1 se entrenó con 15,6 billones de tokens, cada uno algo menor que una palabra<sup class="cite">[<a href="#ref-54" id="cite-63" data-ref="54" aria-label="Referencia 54: Meta, 2024. arxiv.org.">54</a>]</sup>. La diferencia es de cinco a seis órdenes de magnitud.

<img class="tfs-figure tfs-light" src="/assets/posts/brain-and-ai-models/es/data-light.png" width="760" alt="Las palabras que oye un niño y los tokens con los que se entrena un modelo de lenguaje. La escala es logarítmica. Un niño oye entre 6 y 60 millones de palabras hasta los 5 años, hasta unos 100 millones a los 13, y entre 30 y 400 millones a los 20, contando la lectura. El reto BabyLM admite 100 millones de palabras. GPT-3 se entrenó con 500 mil millones de tokens y Llama 3.1, con 15,6 billones" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/brain-and-ai-models/es/data-dark.png" width="760" alt="Las palabras que oye un niño y los tokens con los que se entrena un modelo de lenguaje. La escala es logarítmica. Un niño oye entre 6 y 60 millones de palabras hasta los 5 años, hasta unos 100 millones a los 13, y entre 30 y 400 millones a los 20, contando la lectura. El reto BabyLM admite 100 millones de palabras. GPT-3 se entrenó con 500 mil millones de tokens y Llama 3.1, con 15,6 billones" loading="lazy">

La comparación no es del todo justa con el niño, que además ve, toca, se mueve, tiene cerca a gente que lo quiere y le enseña, y llega al mundo con unos conocimientos previos en los que la evolución invirtió mucho tiempo. Tampoco lo es con el modelo, que tiene que sacar solo del texto lo que un niño saca del mundo.

El reto BabyLM entrena modelos con el presupuesto de un niño, 100 millones de palabras. Los mejores se quedan a unos pocos puntos de las personas en las pruebas de gramática y cerca del azar en las de conocimiento del mundo<sup class="cite">[<a href="#ref-60" id="cite-64" data-ref="60" aria-label="Referencia 60: Hu et al., 2024. arxiv.org.">60</a>]</sup>.

### La rapidez y la erudición
{: id="speed-and-breadth"}

Los modelos ganan donde siempre ganan las máquinas. Una neurona se dispara como mucho unos cientos de veces por segundo; un modelo escribe una página mientras una persona lee una oración. Un modelo se puede copiar un millón de veces, lee una biblioteca en un día y recuerda los detalles.

Una sinapsis guarda unos 4,7 bits<sup class="cite">[<a href="#ref-61" id="cite-65" data-ref="61" aria-label="Referencia 61: Bartol et al., 2015. doi.org.">61</a>]</sup>; un parámetro de un modelo de lenguaje, unos 3,6 bits<sup class="cite">[<a href="#ref-62" id="cite-66" data-ref="62" aria-label="Referencia 62: Morris et al., 2025. arxiv.org.">62</a>]</sup>. Un modelo grande tiene cientos o miles de veces menos parámetros que sinapsis tiene un cerebro, y aun así sabe muchos más datos que cualquier persona.

<p class="takeaway" markdown="1">Por cada respuesta, un chatbot gasta más o menos lo que un cerebro en un minuto. Por cada lección aprendida, el cerebro sale más barato, en datos por varios órdenes de magnitud y probablemente también en energía.</p>

## Lo que todavía les falta a los modelos de IA
{: id="what-ai-models-still-lack"}

La lista de lo que tiene el cerebro y les falta a los modelos de IA sería larga. Hay cinco cosas que aparecen en los estudios una y otra vez.

*Un aprendizaje que no se acaba.* La gente aprende con un solo ejemplo y sigue aprendiendo durante décadas sin olvidar lo que sabía. Los modelos aprenden con millones de ejemplos, en una fase de entrenamiento aparte, y olvidan cuando se los vuelve a entrenar<sup class="cite">[<a href="#ref-39" id="cite-67" data-ref="39" aria-label="Referencia 39: Dohare et al., 2024. doi.org.">39</a>]</sup>.

El cerebro parece resolverlo con dos sistemas de aprendizaje, un hipocampo rápido y una corteza lenta, y con el sueño, que pasa los recuerdos del uno a la otra<sup class="cite">[<a href="#ref-63" id="cite-68" data-ref="63" aria-label="Referencia 63: Kumaran et al., 2016. doi.org.">63</a>]</sup>. En un modelo en servicio no hay nada parecido.

*Un cuerpo.* Los sistemas que los modelos igualan mejor, el lenguaje y la visión, son los que se pueden entrenar con datos de internet. Los que igualan peor, el movimiento, la física intuitiva y el espacio, son los que un cuerpo aprende moviéndose por el mundo.

*Querer algo.* A un cerebro lo mueven las necesidades, la curiosidad y un sistema de recompensa afinado por la evolución. Un modelo optimiza lo que eligieron quienes lo entrenaron, y si nadie le pregunta nada, no hace nada.

*Saber lo que no sabe.* La gente no juzga muy bien sus propios conocimientos, pero suele distinguir una corazonada de un recuerdo. Los modelos entrenados para agradar se equivocan con aplomo, y los usuarios se fían más de la cuenta de las explicaciones largas y fluidas<sup class="cite">[<a href="#ref-64" id="cite-69" data-ref="64" aria-label="Referencia 64: Steyvers et al., 2025. doi.org.">64</a>]</sup>.

*Sueño y neuromodulación.* El cerebro cambia su propia tasa de aprendizaje, la atención y el ánimo con un puñado de sustancias químicas, y todas las noches reordena los recuerdos. En los sistemas de IA actuales no hay un equivalente claro.

Si ser un modelo se siente de alguna manera, que es la pregunta por la conciencia, ya es otra historia, y de las difíciles.

El intento más cuidadoso hasta ahora cotejó los sistemas actuales con las señales que cabe esperar según las principales teorías científicas de la conciencia. Concluyó que ningún sistema de IA actual es consciente y que no se ve un obstáculo técnico evidente para construir uno que reuniera esas señales<sup class="cite">[<a href="#ref-65" id="cite-70" data-ref="65" aria-label="Referencia 65: Butlin et al., 2023. arxiv.org.">65</a>]</sup>.

## Lo que enseña la comparación
{: id="what-the-comparison-shows"}

Hay cinco conclusiones que parecen seguras.

La primera es que la convergencia es real. Las redes que se entrenaron solo para hacer lo que hace el cerebro, reconocer objetos, predecir palabras o predecir recompensas, han resultado una y otra vez más parecidas a él que los modelos diseñados para parecérsele.

No parece que se deba a que los ingenieros copiaran el cerebro. Lo más probable es que el mismo problema, resuelto con el mismo tipo de datos, empuje cualquier buena solución hacia representaciones parecidas.

La segunda es que el parecido está sobre todo en *qué* se representa, y mucho menos en *cómo* se calcula. Un Transformer lee una oración entera de golpe; el cerebro la oye palabra tras palabra. Las transformaciones lineales encuentran lo que los dos comparten y no se enteran de la diferencia.

La tercera es que las puntuaciones de parecido se han estancado, y nuestros métodos tienen parte de la culpa. En visión, los modelos mejoran y ya no se parecen más al cerebro; en lenguaje, buena parte de la semejanza medida se debe al significado de las palabras y a la estadística del experimento.

La cuarta es que un modelo de lenguaje solo sirve de modelo para una parte del cerebro. Coincide con la red del lenguaje, que en las personas no es el lugar donde se piensa, y todo lo demás que hace hay que compararlo con otros sistemas, de uno en uno.

La quinta es que el cerebro no es una GPU más lenta. Aprende con mucho menos, gasta menos energía, no para en toda la vida y lo hace dentro de un cuerpo. Los sistemas que hacen posible todo eso son los que a los modelos les quedan más lejos.

El código de las figuras, del modelo de diferencias temporales que dibuja la dopamina y de la preparación del atlas del lenguaje está en [articles/brain_ai](https://github.com/mlsamurai/articles/tree/main/brain_ai).

## Fuentes
{: id="references"}

1. {:#ref-1} Tuckute et al., 2024. [doi.org](https://doi.org/10.1038/s41562-023-01783-7). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Khaligh-Razavi & Kriegeskorte, 2014. [doi.org](https://doi.org/10.1371/journal.pcbi.1003915). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Caucheteux & King, 2022. [doi.org](https://doi.org/10.1038/s42003-022-03036-1). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Schrimpf et al., 2021. [doi.org](https://doi.org/10.1073/pnas.2105646118). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Hadidi et al., 2026. [doi.org](https://doi.org/10.1038/s41467-026-72253-7). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Antonello et al., 2023. [arxiv.org](https://arxiv.org/abs/2305.11863). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Hosseini et al., 2024. [doi.org](https://doi.org/10.1162/nol_a_00137). <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Kauf et al., 2024. [doi.org](https://doi.org/10.1162/nol_a_00116). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Goldstein et al., 2022. [doi.org](https://doi.org/10.1038/s41593-022-01026-4). <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Schönmann et al., 2026. [doi.org](https://doi.org/10.7554/eLife.106543). <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Fedorenko & Varley, 2016. [doi.org](https://doi.org/10.1111/nyas.13046). <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Fedorenko et al., 2024. [doi.org](https://doi.org/10.1038/s41583-024-00802-4). <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Mahowald et al., 2024. [doi.org](https://doi.org/10.1016/j.tics.2024.01.011). <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} AlKhamissi et al., 2025. [arxiv.org](https://arxiv.org/abs/2503.01830). <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Tang et al., 2023. [doi.org](https://doi.org/10.1038/s41593-023-01304-9). <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Card et al., 2024. [doi.org](https://doi.org/10.1056/NEJMoa2314132). <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Yamins et al., 2014. [doi.org](https://doi.org/10.1073/pnas.1403112111). <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Schrimpf et al., 2018. [doi.org](https://doi.org/10.1101/407007). <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Linsley et al., 2023. [arxiv.org](https://arxiv.org/abs/2306.03779). <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Gokce & Schrimpf, 2025. [arxiv.org](https://arxiv.org/abs/2411.05712). <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Conwell et al., 2024. [doi.org](https://doi.org/10.1038/s41467-024-53147-y). <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Geirhos et al., 2019. [arxiv.org](https://arxiv.org/abs/1811.12231). <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Bonnen et al., 2024. [arxiv.org](https://arxiv.org/abs/2409.05862). <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Ramakrishnan et al., 2025. [arxiv.org](https://arxiv.org/abs/2410.06468). <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Guo et al., 2022. [arxiv.org](https://arxiv.org/abs/2206.11228). <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Elsayed et al., 2018. [arxiv.org](https://arxiv.org/abs/1802.08195). <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Allen et al., 2022. [doi.org](https://doi.org/10.1038/s41593-021-00962-x). <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Scotti et al., 2024. [arxiv.org](https://arxiv.org/abs/2403.11207). <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Shirakawa et al., 2025. [arxiv.org](https://arxiv.org/abs/2405.10078). <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Hafting et al., 2005. [doi.org](https://doi.org/10.1038/nature03721). <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Banino et al., 2018. [doi.org](https://doi.org/10.1038/s41586-018-0102-6). <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Schaeffer et al., 2022. [doi.org](https://doi.org/10.1101/2022.08.07.503109). <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Vafa et al., 2024. [arxiv.org](https://arxiv.org/abs/2406.03689). <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Cowan, 2001. [doi.org](https://doi.org/10.1017/S0140525X01003922). <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Liu et al., 2024. [doi.org](https://doi.org/10.1162/tacl_a_00638). <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} Ramsauer et al., 2021. [arxiv.org](https://arxiv.org/abs/2008.02217). <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Girardeau et al., 2009. [doi.org](https://doi.org/10.1038/nn.2384). <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} Fernández-Ruiz et al., 2019. [doi.org](https://doi.org/10.1126/science.aax0758). <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} Dohare et al., 2024. [doi.org](https://doi.org/10.1038/s41586-024-07711-7). <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} Schultz et al., 1997. [doi.org](https://doi.org/10.1126/science.275.5306.1593). <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
41. {:#ref-41} Dabney et al., 2020. [doi.org](https://doi.org/10.1038/s41586-019-1924-6). <a class="ref-back" href="#cite-44" aria-label="Volver al texto">&#8617;</a>
42. {:#ref-42} Masset et al., 2025. [doi.org](https://doi.org/10.1038/s41586-025-08929-9). <a class="ref-back" href="#cite-45" aria-label="Volver al texto">&#8617;</a>
43. {:#ref-43} Sousa et al., 2025. [doi.org](https://doi.org/10.1038/s41586-025-09089-6). <a class="ref-back" href="#cite-46" aria-label="Volver al texto">&#8617;</a>
44. {:#ref-44} Jeong et al., 2022. [doi.org](https://doi.org/10.1126/science.abq6740). <a class="ref-back" href="#cite-47" aria-label="Volver al texto">&#8617;</a>
45. {:#ref-45} Gao et al., 2023. [arxiv.org](https://arxiv.org/abs/2210.10760). <a class="ref-back" href="#cite-48" aria-label="Volver al texto">&#8617;</a>
46. {:#ref-46} Sharma et al., 2023. [arxiv.org](https://arxiv.org/abs/2310.13548). <a class="ref-back" href="#cite-49" aria-label="Volver al texto">&#8617;</a>
47. {:#ref-47} OpenAI, 2023. [arxiv.org](https://arxiv.org/abs/2303.08774). <a class="ref-back" href="#cite-50" aria-label="Volver al texto">&#8617;</a>
48. {:#ref-48} Garrido et al., 2025. [arxiv.org](https://arxiv.org/abs/2502.11831). <a class="ref-back" href="#cite-51" aria-label="Volver al texto">&#8617;</a>
49. {:#ref-49} Brohan et al., 2023. [arxiv.org](https://arxiv.org/abs/2307.15818). <a class="ref-back" href="#cite-52" aria-label="Volver al texto">&#8617;</a>
50. {:#ref-50} Assran et al., 2025. [arxiv.org](https://arxiv.org/abs/2506.09985). <a class="ref-back" href="#cite-53" aria-label="Volver al texto">&#8617;</a>
51. {:#ref-51} Aldarondo et al., 2024. [doi.org](https://doi.org/10.1038/s41586-024-07633-4). <a class="ref-back" href="#cite-54" aria-label="Volver al texto">&#8617;</a>
52. {:#ref-52} Levy & Calvert, 2021. [doi.org](https://doi.org/10.1073/pnas.2008173118). <a class="ref-back" href="#cite-55" aria-label="Volver al texto">&#8617;</a>
53. {:#ref-53} Patterson et al., 2021. [arxiv.org](https://arxiv.org/abs/2104.10350). <a class="ref-back" href="#cite-56" aria-label="Volver al texto">&#8617;</a>
54. {:#ref-54} Meta, 2024. [arxiv.org](https://arxiv.org/abs/2407.21783). <a class="ref-back" href="#cite-57" aria-label="Volver al texto">&#8617;</a>
55. {:#ref-55} Epoch AI, 2025. [epoch.ai](https://epoch.ai/data-insights/grok-4-training-resources). <a class="ref-back" href="#cite-58" aria-label="Volver al texto">&#8617;</a>
56. {:#ref-56} Elsworth et al., 2025. [arxiv.org](https://arxiv.org/abs/2508.15734). <a class="ref-back" href="#cite-59" aria-label="Volver al texto">&#8617;</a>
57. {:#ref-57} You, 2025. [epoch.ai](https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use). <a class="ref-back" href="#cite-60" aria-label="Volver al texto">&#8617;</a>
58. {:#ref-58} Carlsmith, 2020. [openphilanthropy.org](https://www.openphilanthropy.org/research/how-much-computational-power-does-it-take-to-match-the-human-brain/). <a class="ref-back" href="#cite-61" aria-label="Volver al texto">&#8617;</a>
59. {:#ref-59} Frank, 2023. [doi.org](https://doi.org/10.1016/j.tics.2023.08.007). <a class="ref-back" href="#cite-62" aria-label="Volver al texto">&#8617;</a>
60. {:#ref-60} Hu et al., 2024. [arxiv.org](https://arxiv.org/abs/2412.05149). <a class="ref-back" href="#cite-64" aria-label="Volver al texto">&#8617;</a>
61. {:#ref-61} Bartol et al., 2015. [doi.org](https://doi.org/10.7554/eLife.10778). <a class="ref-back" href="#cite-65" aria-label="Volver al texto">&#8617;</a>
62. {:#ref-62} Morris et al., 2025. [arxiv.org](https://arxiv.org/abs/2505.24832). <a class="ref-back" href="#cite-66" aria-label="Volver al texto">&#8617;</a>
63. {:#ref-63} Kumaran et al., 2016. [doi.org](https://doi.org/10.1016/j.tics.2016.05.004). <a class="ref-back" href="#cite-68" aria-label="Volver al texto">&#8617;</a>
64. {:#ref-64} Steyvers et al., 2025. [doi.org](https://doi.org/10.1038/s42256-024-00976-7). <a class="ref-back" href="#cite-69" aria-label="Volver al texto">&#8617;</a>
65. {:#ref-65} Butlin et al., 2023. [arxiv.org](https://arxiv.org/abs/2308.08708). <a class="ref-back" href="#cite-70" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
