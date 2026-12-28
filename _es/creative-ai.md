---
layout: post
lang: es
permalink: /es/blog/2025/creative-ai/
title: "¿Puede ser creativa la IA?"
date: 2025-01-10 15:00:00
last_updated: 2026-11-02
description: "Qué pasa en un cerebro cuando tiene una idea nueva, hasta dónde llega la recombinación y qué dicen las mediciones, de la jugada 37 de AlphaGo a GPT-4"
tags: [ai, neuroscience, creativity]
categories: [cognitive-science, machine-learning]
featured: true
pin_order: 1
thumbnail: /assets/posts/creative-ai/es/cover.png
og_image: https://modelsofmind.com/assets/posts/creative-ai/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Imaginamos con lo que recordamos. El sistema del cerebro que guarda las experiencias es también el que monta con ellas escenas nuevas. La recombinación se acaba donde llega una señal nueva de fuera. Así pasó con olo, un color del que se supo en 2025. Lo han visto cinco personas, y nadie habría podido imaginarlo de antemano.

Producir candidatos y elegir entre ellos son trabajos distintos. Un modelo de lenguaje hace el primero al muestrear, y el segundo solo si alguien se lo añade.

En las mediciones, los chatbots superan a la persona media cuando hay que buscarles usos insólitos a los objetos, aunque las mejores personas siguen a la altura de las máquinas. Los cuentos escritos con ideas de la IA se juzgan más novedosos, pero se parecen más entre sí.

</aside>

El 10 de marzo de 2016, en Seúl, en la segunda partida de su duelo con Lee Sedol, AlphaGo puso la piedra de la jugada 37 en la quinta línea. Era un golpe de hombro en P10, de los que un profesional aprende a no jugar.

Uno de los comentaristas en inglés «soltó una risita y dijo: “Pensé que era un error”». También miraba Fan Hui, el campeón de Europa, que había perdido contra AlphaGo unos meses antes: «No es una jugada humana. Nunca he visto a un humano jugar esto. … Qué belleza»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Metz, C. (2016). The sadness and beauty of watching Google&#x27;s AI play Go. Wired.">1</a>]</sup>.

Lee Sedol había salido de la sala a fumar. Volvió, vio la piedra y tardó casi quince minutos en contestar. La propia AlphaGo había calculado que un humano haría esa jugada una vez de cada diez mil<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Hassabis, D. (2016). What we learned in Seoul with AlphaGo. Google.">2</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/move37-light.png" width="760" alt="La jugada 37 de la segunda partida entre AlphaGo y Lee Sedol. La piedra negra de AlphaGo está en P10, un golpe de hombro en la quinta línea contra la piedra blanca de Q11; según la estimación de AlphaGo, un humano la jugaría con una probabilidad de 1 entre 10 000" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/move37-dark.png" width="760" alt="La jugada 37 de la segunda partida entre AlphaGo y Lee Sedol. La piedra negra de AlphaGo está en P10, un golpe de hombro en la quinta línea contra la piedra blanca de Q11; según la estimación de AlphaGo, un humano la jugaría con una probabilidad de 1 entre 10 000" loading="lazy">

Lee dijo después: «Pensaba que AlphaGo se basaba en el cálculo de probabilidades y que no era más que una máquina. Pero cuando vi esta jugada cambié de opinión. No cabe duda, AlphaGo es creativa»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: DeepMind. AlphaGo. Google DeepMind research page.">3</a>]</sup>.

La opinión que Lee abandonó aquel día es más vieja que las computadoras. En 1843 Ada Lovelace escribió sobre la máquina analítica de Babbage<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Lovelace, A. A. (1843). Notes on the Sketch of the Analytical Engine by L. F. Menabrea. Scientific Memoirs, 3.">4</a>]</sup>:

<blockquote class="pull" markdown="1">
La máquina analítica no tiene la menor pretensión de originar nada. Puede hacer todo aquello que sepamos mandarle.

<cite>Ada Lovelace, 1843</cite>
</blockquote>

En 1950 Alan Turing respondió con una pregunta que devuelve la objeción a quien la hace: «¿Quién puede estar seguro de que su “obra original” no fue, sin más, el brote de una semilla que plantó en él la enseñanza…?»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Turing, A. M. (1950). Computing machinery and intelligence. Mind, 59(236), 433–460.">5</a>]</sup>.

De poco sirve preguntar si una máquina puede crear algo de la nada mientras no sepamos si alguien puede. Por eso este artículo empieza por las personas: qué hace un cerebro cuando se le ocurre algo nuevo, qué parte de eso es recombinar lo que ya tenía y hasta dónde se llega así. Después vienen las mediciones de la creatividad de las máquinas y lo que de verdad muestran.

## Qué cuenta como creativo
{: id="what-counts-as-creative"}

Los psicólogos usan una definición de dos partes. Una idea o un producto son creativos si son a la vez originales y eficaces, es decir, nuevos y adecuados para algún fin<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Runco, M. A., &amp; Jaeger, G. J. (2012). The standard definition of creativity. Creativity Research Journal, 24(1), 92–96.">6</a>]</sup>. Una cadena de letras al azar es nueva e inútil; una suma bien hecha es útil, pero de nueva no tiene nada.

La filósofa Margaret Boden, que escribe sobre creatividad e inteligencia artificial desde los años ochenta, añade la sorpresa: «La creatividad es la capacidad de dar con ideas u obras nuevas, sorprendentes y valiosas»<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Boden, M. A. (2007). Creativity in a nutshell. Think, 5(15), 83–96; from The Creative Mind (2nd ed., 2004).">7</a>]</sup>.

Boden hace dos distinciones que despejan buena parte de la discusión sobre las máquinas. En la primera, a un lado quedan las ideas que son nuevas para quien las tiene, la *creatividad P*, de psicológica, y al otro, las que son nuevas para el mundo y aparecen «por primera vez en la historia humana», la *creatividad H*, de histórica.

Una niña que descubre por su cuenta que no hay un número primo mayor que todos los demás es creativa en el primer sentido; Euclides, que lo demostró antes que nadie, lo fue en el segundo. La otra distinción separa tres maneras de ser creativo:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/boden-light.png" width="760" alt="Los tres tipos de creatividad de Margaret Boden, dibujados sobre un espacio de ideas. Combinatoria: se unen dos ideas conocidas de zonas alejadas del espacio. Exploratoria: un camino que respeta las reglas del espacio llega a un lugar donde no había estado nadie. Transformadora: cambia una regla del espacio, y se vuelven posibles ideas que antes no lo eran" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/boden-dark.png" width="760" alt="Los tres tipos de creatividad de Margaret Boden, dibujados sobre un espacio de ideas. Combinatoria: se unen dos ideas conocidas de zonas alejadas del espacio. Exploratoria: un camino que respeta las reglas del espacio llega a un lugar donde no había estado nadie. Transformadora: cambia una regla del espacio, y se vuelven posibles ideas que antes no lo eran" loading="lazy">

- La creatividad *combinatoria* consiste en «hacer combinaciones desconocidas con ideas conocidas»: una metáfora, un juego de palabras, un collage.
- La *exploratoria* trabaja dentro de un espacio conceptual, el conjunto de posibilidades que admite un estilo o un juego de reglas, y llega a rincones donde no había estado nadie.
- La *transformadora* cambia el espacio mismo, de modo que «ahora se pueden pensar cosas que antes… eran literalmente inconcebibles».

La jugada 37 fue exploratoria. Las reglas del go no cambiaron, y aquella jugada había sido legal siempre. Lo nuevo fue que un jugador miró, y supo valorar lo que veía, allí donde generaciones de profesionales habían aprendido a no mirar.

## La memoria es la materia prima
{: id="memory-is-the-raw-material"}

Si las personas creáramos de la nada, la imaginación no dependería de la memoria. Pero depende, y mucho.

Daniel Schacter y Donna Rose Addis sostuvieron en 2007 que la memoria, «en lo fundamental, construye en vez de reproducir», y que por eso mismo podemos imaginar. Para imaginar el futuro «hace falta un sistema que recurra al pasado con flexibilidad, que saque elementos de experiencias anteriores y los recombine»<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Schacter, D. L., &amp; Addis, D. R. (2007). The cognitive neuroscience of constructive memory. Philosophical Transactions of the Royal Society B, 362, 773–786.">8</a>]</sup>.

Ese mismo año Demis Hassabis, entonces neurocientífico y más tarde uno de los fundadores de DeepMind, puso a prueba la idea con cinco pacientes que tenían dañados los dos hipocampos, la estructura del cerebro con la que se forman los recuerdos nuevos<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Hassabis, D., Kumaran, D., Vann, S. D., &amp; Maguire, E. A. (2007). Patients with hippocampal amnesia cannot imagine new experiences. PNAS, 104(5), 1726–1731.">9</a>]</sup>. Les pidió que imaginaran escenas nuevas a partir de una indicación breve y que las describieran, sin echar mano de recuerdos reales.

Uno de ellos, al que le tocó imaginarse tumbado en una playa, dijo: «Ver, la verdad es que no puedo, aparte del cielo. Oigo las gaviotas y el mar… lo único que veo es azul…»

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/hassabis-light.png" width="760" alt="Con el hipocampo dañado, las escenas imaginadas se empobrecen y se deshacen. Cinco pacientes frente a diez personas sanas: riqueza de la escena, 27,54 frente a 45,06; coherencia espacial, 0,10 frente a 3,68; calidad según la propia persona, 3,88 frente a 7,13" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/hassabis-dark.png" width="760" alt="Con el hipocampo dañado, las escenas imaginadas se empobrecen y se deshacen. Cinco pacientes frente a diez personas sanas: riqueza de la escena, 27,54 frente a 45,06; coherencia espacial, 0,10 frente a 3,68; calidad según la propia persona, 3,88 frente a 7,13" loading="lazy">

Las escenas de los pacientes eran más pobres y, sobre todo, se deshacían en el espacio: «imágenes fragmentadas, sin una representación de conjunto del entorno». El resultado se discute, y la discusión también está publicada.

Uno de los cinco pacientes imaginaba sin dificultad, y Larry Squire y sus colegas, con otro método, encontraron personas con el hipocampo dañado que imaginaban el futuro con normalidad<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Squire, L. R., et al. (2010). Role of the hippocampus in remembering the past and imagining the future. PNAS, 107(44), 19044–19048.">10</a>]</sup>. Estudios posteriores, con lesiones limitadas al hipocampo, volvieron a encontrar el déficit<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Race, E., Keane, M. M., &amp; Verfaellie, M. (2011). Medial temporal lobe damage causes deficits in episodic memory and episodic future thinking not attributable to deficits in narrative construction. Journal of Neuroscience, 31(28), 10262–10269.">11</a>]</sup>.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En conjunto, los datos apuntan a que el sistema que guarda las experiencias es también el que monta con ellas escenas nuevas.
</div>

El mismo sistema aparece cuando crean personas sanas. Melissa Ellamil y sus colegas pusieron a gente a diseñar portadas de libros dentro de un escáner, unas veces buscando ideas y otras juzgándolas. «Al generar ideas participaban de manera preferente regiones del lóbulo temporal medial», es decir, el sistema de la memoria; al juzgarlas entraban en juego la red ejecutiva y la red neuronal por defecto<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Ellamil, M., Dobson, C., Beeman, M., &amp; Christoff, K. (2012). Evaluative and generative modes of thought during the creative process. NeuroImage, 59(2), 1783–1794.">12</a>]</sup>.

## Donde se acaba la recombinación
{: id="where-recombination-runs-out"}

El color es una buena prueba para la idea de que imaginar es recombinar. ¿Puede usted imaginarse un color que no ha visto nunca?

John Locke cuenta el caso de un ciego que un día anunció que ya entendía qué era el escarlata: «era como el sonido de una trompeta». Lo contaba para mostrar que el hombre *no* había entendido la palabra<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Locke, J. (1690). An Essay Concerning Human Understanding, III.iv.11.">13</a>]</sup>.

Los experimentos modernos encuentran algo más interesante. Los adultos ciegos de nacimiento entienden el color casi igual que los videntes, y lo han aprendido del lenguaje: «los adultos ciegos y los videntes comparten la comprensión causal del color, aunque no siempre coincidan en los datos arbitrarios».

Es menos probable que digan que un plátano es amarillo, pero saben para qué sirven los colores y qué relación tienen entre sí. «Para entender el color basta con vivir entre gente que habla de él»<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Kim, J. S., Aheimer, B., Montané Manrara, V., &amp; Bedny, M. (2021). Shared understanding of color among sighted and blind adults. PNAS, 118(33), e2020192118.">14</a>]</sup>.

Ahora bien, de saber cosas sobre un color a verlo hay un trecho. En abril de 2025 se publicó un experimento en el que cinco personas habían visto un color que nadie había visto antes.

Un equipo de Berkeley construyó un sistema que lanza microdosis de láser a conos de la retina localizados uno por uno, y trató de estimular solo los conos M, los más sensibles al verde. La luz natural nunca hace eso, porque toda longitud de onda que excita los conos M excita también los L.

Los participantes describieron el resultado, que los autores llamaron olo, como un «azul verdoso de una saturación sin precedentes»<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Fong, J., et al. (2025). Novel color via stimulation of individual photoreceptors at population scale. Science Advances, 11(16), eadu1052.">15</a>]</sup>. Para igualarlo con luz corriente tuvieron que rebajarlo con blanco, «prueba inequívoca de que olo queda fuera de la gama» de los colores habituales.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/olo-light.png" width="760" alt="Olo queda muy lejos de todos los colores que puede dar la luz corriente. En el diagrama de cromaticidad de MacLeod y Boynton, esos colores están dentro de la curva espectral, donde l va de 0,52 a 0,97 aproximadamente; una señal que venga solo de los conos M cae en l = 0" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/olo-dark.png" width="760" alt="Olo queda muy lejos de todos los colores que puede dar la luz corriente. En el diagrama de cromaticidad de MacLeod y Boynton, esos colores están dentro de la curva espectral, donde l va de 0,52 a 0,97 aproximadamente; una señal que venga solo de los conos M cae en l = 0" loading="lazy">

El tono de olo no es nuevo. Lo nuevo es una saturación que ninguna luz corriente puede dar, y los autores hablan de «una ampliación parcial del espacio de color». Nadie habría podido imaginarlo de antemano, y nadie lo imaginó. Llegó por una señal nueva.

Hay incluso un indicio de que la señal, una vez recibida, ensancha la imaginación. Después de ver en condiciones especiales colores «prohibidos», como un verde rojizo, «dos participantes señalaron por separado que ahora podían imaginar un verde rojizo y un azul amarillento»<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Billock, V. A., Gleason, G. A., &amp; Tsou, B. H. (2001). Perception of forbidden colors in retinally stabilized equiluminant images. JOSA A, 18(10), 2398–2403.">16</a>]</sup>. Que esos colores se lleguen a ver de verdad está en discusión<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Hsieh, P.-J., &amp; Tse, P. U. (2006). Illusory color mixing upon perceptual fading and filling-in does not result in &#x27;forbidden colors&#x27;. Vision Research, 46(14), 2251–2258.">17</a>]</sup>.

Los generadores de imágenes topan a su manera con el mismo límite. Combinan los conceptos que han aprendido, con lo que los autores de DALL·E llamaron «una capacidad rudimentaria de componer conceptos inusuales»<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Ramesh, A., et al. (2021). Zero-shot text-to-image generation. ICML.">18</a>]</sup>, y solo dibujan bien lo que han visto muchas veces. En varios modelos, Stable Diffusion entre ellos, para mejorar de forma lineal en un concepto hacían falta «exponencialmente más datos» sobre él<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Udandarao, V., et al. (2024). No &quot;zero-shot&quot; without exponential data: pretraining concept frequency determines multimodal model performance. arXiv:2404.04125.">19</a>]</sup>.

Un objeto nuevo de verdad se les puede enseñar con «solo 3–5 imágenes»<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Gal, R., et al. (2022). An image is worth one word: personalizing text-to-image generation using textual inversion. arXiv:2208.01618.">20</a>]</sup>. Otra vez, una señal nueva.

## Primero generar, después elegir
{: id="generate-then-select"}

En 1960 el psicólogo Donald Campbell propuso que el pensamiento creativo funciona como la evolución, por *variación ciega y retención selectiva*. Se producen muchos candidatos sin saber adónde llevan y se conservan unos pocos<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Campbell, D. T. (1960). Blind variation and selective retention in creative thought as in other knowledge processes. Psychological Review, 67(6), 380–400.">21</a>]</sup>.

Dean Keith Simonton lleva décadas defendiendo la teoría<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Referencia 22: Simonton, D. K. (2011). Creativity and discovery as blind variation: Campbell&#x27;s (1960) BVSR model after the half-century mark. Review of General Psychology, 15(2), 158–174.">22</a>]</sup>, y otros sostienen que las ideas no se desarrollan así<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Referencia 23: Gabora, L. (2011). An analysis of the blind variation and selective retention theory of creativity. Creativity Research Journal, 23(2), 155–165.">23</a>]</sup>. En 2013, medio siglo después, Simonton reconocía que la controversia seguía «sin resolución alguna»<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Referencia 24: Simonton, D. K. (2013). Creative thought as blind variation and selective retention: why creativity is inversely related to sightedness. Journal of Theoretical and Philosophical Psychology, 33(4), 253–266.">24</a>]</sup>. Han pasado más de sesenta años, y de la discusión queda la distinción de fondo: producir candidatos y elegir entre ellos son trabajos distintos.

El cerebro parece repartirlos entre redes que por lo general trabajan una contra otra. La *red neuronal por defecto* se activa cuando la atención se vuelve hacia dentro, hacia los recuerdos, los planes y las ensoñaciones. La *red de control ejecutivo* mantiene un objetivo y vigila cuánto falta para alcanzarlo.

La *red de relevancia* decide cuál de las dos conviene en cada momento. En el pensamiento creativo, escriben Roger Beaty y sus colegas, «la red por defecto y la de control ejecutivo, que pueden ser antagónicas, tienden a cooperar»<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Referencia 25: Beaty, R. E., Benedek, M., Silvia, P. J., &amp; Schacter, D. L. (2016). Creative cognition and brain network dynamics. Trends in Cognitive Sciences, 20(2), 87–95.">25</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/networks-light.png" width="760" alt="Las tres redes que cooperan en el pensamiento creativo. El hemisferio izquierdo visto por fuera y por dentro, con tres de las siete redes de Yeo en color: la red neuronal por defecto, en la corteza prefrontal medial y la cingulada posterior, el giro angular y el lóbulo temporal lateral; la red de control ejecutivo, en la corteza prefrontal lateral y la parietal; la red de relevancia, en la ínsula y la cingulada anterior" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/networks-dark.png" width="760" alt="Las tres redes que cooperan en el pensamiento creativo. El hemisferio izquierdo visto por fuera y por dentro, con tres de las siete redes de Yeo en color: la red neuronal por defecto, en la corteza prefrontal medial y la cingulada posterior, el giro angular y el lóbulo temporal lateral; la red de control ejecutivo, en la corteza prefrontal lateral y la parietal; la red de relevancia, en la ínsula y la cingulada anterior" loading="lazy">

En 2018 el mismo grupo escaneó a 163 personas mientras buscaban usos insólitos para objetos. En las conexiones entre esas tres redes encontró un patrón, y un modelo construido con él predecía la originalidad de las ideas de personas que no había visto, con una correlación de 0,30<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Referencia 26: Beaty, R. E., et al. (2018). Robust prediction of individual creative ability from brain functional connectivity. PNAS, 115(5), 1087–1092.">26</a>]</sup>.

El patrón se mantuvo en muestras de Austria y de China, con 0,35, 0,28 y 0,13. Son números modestos. La conectividad del cerebro dice algo de la creatividad de una persona, aunque poco.

El hallazgo más conocido sobre el arte de soltarse también es menos sencillo de lo que suele contarse. Charles Limb y Allen Braun escanearon a seis pianistas de jazz mientras improvisaban y mientras tocaban música aprendida de memoria.

Al improvisar se desactivaban amplias zonas de las regiones prefrontales dorsolaterales y orbitales laterales, y se activaba un foco de la corteza prefrontal medial, en el polo frontal<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Referencia 27: Limb, C. J., &amp; Braun, A. R. (2008). Neural substrates of spontaneous musical performance: an fMRI study of jazz improvisation. PLoS ONE, 3(2), e1679.">27</a>]</sup>. Callaban las partes del cerebro que vigilan la conducta y se encendía una ligada a la expresión personal.

Estudios posteriores encontraron que el papel de la corteza prefrontal dorsolateral depende de la tarea y de la experiencia del músico<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Referencia 28: Pinho, A. L., Ullén, F., Castelo-Branco, M., Fransson, P., &amp; de Manzano, Ö. (2016). Addressing a paradox: dual strategies for creative performance in introspective and extrospective networks. Cerebral Cortex, 26(7), 3052–3063.">28</a>]</sup>. Quien crea sigue teniendo el control a mano y elige cuándo aplicarlo.

Las máquinas tienen los mismos dos trabajos. Las redes de AlphaGo se entrenaron primero con partidas entre buenos jugadores humanos y luego jugando contra sí mismas; una búsqueda entre las posibles continuaciones decidía cuál de las jugadas propuestas valía la pena<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Referencia 29: Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. Nature, 529, 484–489.">29</a>]</sup>.

La 37 fue una jugada que, según los cálculos de la propia AlphaGo, un humano no haría casi nunca y que a su búsqueda le pareció buena.

Un modelo de lenguaje trae de fábrica una de las dos mitades, la variación, que está en el muestreo. La otra, la selección, solo la tiene si alguien se la añade. Le pregunté a un modelo pequeño para qué más sirve un ladrillo, ocho veces con cada una de tres temperaturas, o sea, con tres dosis de azar:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/variation-light.png" width="760" alt="Con la temperatura baja el modelo repite una idea; con la alta varía mucho, y casi nada se entiende. Ocho continuaciones de la frase inglesa «Besides building walls, a brick can be used as a» («Además de para levantar paredes, un ladrillo sirve como») a cada una de tres temperaturas. A 0,3 hay 3 primeras palabras distintas y un logaritmo de la probabilidad medio de −1,0 por token; a 1,0, 8 primeras palabras distintas y −2,2 por token; a 1,8, 8 primeras palabras distintas y −8,7 por token" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/variation-dark.png" width="760" alt="Con la temperatura baja el modelo repite una idea; con la alta varía mucho, y casi nada se entiende. Ocho continuaciones de la frase inglesa «Besides building walls, a brick can be used as a» («Además de para levantar paredes, un ladrillo sirve como») a cada una de tres temperaturas. A 0,3 hay 3 primeras palabras distintas y un logaritmo de la probabilidad medio de −1,0 por token; a 1,0, 8 primeras palabras distintas y −2,2 por token; a 1,8, 8 primeras palabras distintas y −8,7 por token" loading="lazy">

A temperatura baja el modelo vuelve una y otra vez a la misma idea, un elemento decorativo. A temperatura media da ocho respuestas distintas y sensatas, desde un reposapiés hasta un inodoro. A temperatura alta también son ocho distintas, la mayoría sin pies ni cabeza, y el propio modelo las considera un texto muy improbable.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La variación sola es ruido. Lo que la hace útil es siempre una selección, sea la de una persona que elige, la de un modelo de recompensa entrenado con preferencias humanas o la de una búsqueda que prueba continuaciones.
</div>

## Cómo se mide la creatividad de una máquina
{: id="measuring-machine-creativity"}

Los psicólogos miden el pensamiento divergente con pruebas como la de usos alternativos, en la que hay que enumerar usos insólitos para un ladrillo, una cuerda o una caja. En 2023 Mika Koivisto y Simone Grassini se la pusieron a 256 personas y a tres chatbots, ChatGPT-3.5, ChatGPT-4 y Copy.Ai, con once sesiones cada uno y cuatro objetos: cuerda, caja, lápiz y vela.

Seis jueces que no sabían qué respuestas venían de una máquina puntuaron cada idea<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Referencia 30: Koivisto, M., &amp; Grassini, S. (2023). Best humans still outperform artificial intelligence in a creative divergent thinking task. Scientific Reports, 13, 13601. Data: OSF.">30</a>]</sup>. Los datos son abiertos, así que aquí están todas las personas y todas las sesiones:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/aut-light.png" width="760" alt="En promedio ganan los chatbots, pero las mejores personas están a su altura. Puntuación de las ideas en la prueba de usos alternativos, por persona o por sesión de chatbot; a la izquierda, la media de todas las ideas, y a la derecha, la mejor. Media de las personas, 2,47; de Copy.Ai, 2,67; de ChatGPT-3.5, 2,70; de ChatGPT-4, 3,35. Las personas se reparten desde las puntuaciones más bajas hasta casi las más altas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/aut-dark.png" width="760" alt="En promedio ganan los chatbots, pero las mejores personas están a su altura. Puntuación de las ideas en la prueba de usos alternativos, por persona o por sesión de chatbot; a la izquierda, la media de todas las ideas, y a la derecha, la mejor. Media de las personas, 2,47; de Copy.Ai, 2,67; de ChatGPT-3.5, 2,70; de ChatGPT-4, 3,35. Las personas se reparten desde las puntuaciones más bajas hasta casi las más altas" loading="lazy">

«En promedio, los chatbots de IA superaron a los participantes humanos», escriben los autores, y «las mejores ideas humanas siguieron igualando o superando a las de los chatbots». Las dos cosas se ven en la gráfica, donde las personas van desde el fondo de la escala hasta casi arriba del todo.

<p class="takeaway" markdown="1">La media de las 256 personas queda por debajo de la de cualquiera de los chatbots, y solo 7 personas superaron en promedio a ChatGPT-4. Pero la mejor idea de la mejor persona ganó a 31 de las 33 sesiones de chatbot.</p>

Los autores añaden una cautela sobre el origen de las ideas de los chatbots: «Cabe la posibilidad de que se limiten a recuperar ideas que ya están en su base de datos».

En otro estudio, frente a 151 personas, GPT-4 resultó «claramente más creativo en cada una de las medidas del pensamiento divergente». Sus autores advierten que la originalidad la puntuó un programa, que la utilidad no se midió y que «tener potencial creativo no garantiza logros creativos»<sup class="cite">[<a href="#ref-31" id="cite-31" data-ref="31" aria-label="Referencia 31: Hubert, K. F., Awa, K. N., &amp; Zabelina, D. L. (2024). The current state of artificial intelligence generative language models is more creative than humans on divergent thinking tasks. Scientific Reports, 14, 3440.">31</a>]</sup>.

¿Y qué pasa cuando una persona crea *con* la máquina? Anil Doshi y Oliver Hauser pidieron a 293 personas que escribieran cuentos muy breves, unas sin ayuda y otras con ideas de GPT-4 para la trama, y pusieron a 600 lectores a puntuarlos<sup class="cite">[<a href="#ref-32" id="cite-32" data-ref="32" aria-label="Referencia 32: Doshi, A. R., &amp; Hauser, O. P. (2024). Generative AI enhances individual creativity but reduces the collective diversity of novel content. Science Advances, 10, eadn5290.">32</a>]</sup>:

<img class="tfs-figure tfs-light" src="/assets/posts/creative-ai/es/doshi-light.png" width="760" alt="Con ideas de GPT-4 los cuentos mejoran y se parecen más entre sí. La novedad subió un 5,4% con una idea y un 8,1% con hasta cinco; la utilidad, un 3,7% y un 9,0%; el parecido entre los cuentos, un 10,7% y un 8,9% del rango que tenía sin IA" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/creative-ai/es/doshi-dark.png" width="760" alt="Con ideas de GPT-4 los cuentos mejoran y se parecen más entre sí. La novedad subió un 5,4% con una idea y un 8,1% con hasta cinco; la utilidad, un 3,7% y un 9,0%; el parecido entre los cuentos, un 10,7% y un 8,9% del rango que tenía sin IA" loading="lazy">

Los cuentos escritos con ideas de la IA se juzgaron más novedosos y más útiles, sobre todo los de quienes eran menos creativos por su cuenta. También se parecían más unos a otros. «Estos resultados apuntan a que la creatividad individual aumenta, con el riesgo de que se pierda novedad colectiva».

A escala de toda una cultura, esa misma tendencia a parecerse tiene una versión más dura. Los modelos que se entrenan con lo que han producido otros modelos pierden primero los casos raros, «las colas de la distribución del contenido original desaparecen»<sup class="cite">[<a href="#ref-33" id="cite-33" data-ref="33" aria-label="Referencia 33: Shumailov, I., et al. (2024). AI models collapse when trained on recursively generated data. Nature, 631, 755–759.">33</a>]</sup>, a menos que se sigan añadiendo datos reales<sup class="cite">[<a href="#ref-34" id="cite-34" data-ref="34" aria-label="Referencia 34: Gerstgrasser, M., et al. (2024). Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data. arXiv:2404.01413.">34</a>]</sup>.

## Cuerpos y palabras
{: id="bodies-and-words"}

Una objeción frecuente es que a las máquinas les falta la experiencia del cuerpo, en la que se apoyan las ideas humanas. Algunos de los datos que se citan a su favor son más débiles de lo que parecen.

En un estudio muy conocido, leer los verbos ingleses *lick*, *pick* y *kick* («lamer», «recoger» y «patear») activaba zonas de la franja motora vecinas de las que mueven la lengua, los dedos y los pies<sup class="cite">[<a href="#ref-35" id="cite-35" data-ref="35" aria-label="Referencia 35: Hauk, O., Johnsrude, I., &amp; Pulvermüller, F. (2004). Somatotopic representation of action words in human motor and premotor cortex. Neuron, 41(2), 301–307.">35</a>]</sup>.

Eran catorce personas en un escáner. Un estudio posterior no encontró indicios firmes de que los significados de las palabras de acción estén ordenados en la corteza según las partes del cuerpo<sup class="cite">[<a href="#ref-36" id="cite-36" data-ref="36" aria-label="Referencia 36: Postle, N., McMahon, K. L., Ashton, R., Meredith, M., &amp; de Zubicaray, G. I. (2008). Action word meaning representations in cytoarchitectonically defined primary and premotor cortices. NeuroImage, 43(3), 634–644.">36</a>]</sup>, y la activación se puede explicar sin que forme parte del significado<sup class="cite">[<a href="#ref-37" id="cite-37" data-ref="37" aria-label="Referencia 37: Mahon, B. Z., &amp; Caramazza, A. (2008). A critical look at the embodied cognition hypothesis. Journal of Physiology–Paris, 102, 59–70.">37</a>]</sup>.

Además, en las palabras cabe más mundo del que supone la objeción. Los adultos ciegos de los que hablé antes aprendieron la estructura del color oyendo hablar de él.

Los juicios de GPT-4 sobre el parecido entre colores reconstruyen el círculo cromático y coinciden con los de las personas (r = 0,79) cuando solo se le dan los nombres de los colores<sup class="cite">[<a href="#ref-38" id="cite-38" data-ref="38" aria-label="Referencia 38: Marjieh, R., et al. (2024). Large language models predict human sensory judgments across six modalities. Scientific Reports, 14, 21445.">38</a>]</sup>. En [otro artículo](/blog/2025/minds-as-computers/) medí cuánto de esa misma estructura hay dentro de un modelo abierto pequeño.

A olo, en cambio, no se llega con palabras. Recombinar, recombinamos todos, las personas y los modelos. La diferencia está en lo que entra, porque a una persona la experiencia le sigue trayendo cosas que ningún texto describe.

## Quién elige
{: id="who-does-the-selecting"}

Si la creatividad es variación más selección, lo interesante del arte hecho con IA es saber quién selecciona. En 2022 Jason Allen ganó la categoría de arte digital de la feria estatal de Colorado con una imagen hecha en Midjourney, tras unas 80 horas de trabajo y más de 900 versiones<sup class="cite">[<a href="#ref-39" id="cite-39" data-ref="39" aria-label="Referencia 39: Smithsonian, 2022. smithsonianmag.com.">39</a>]</sup>.

La Oficina de Derechos de Autor de Estados Unidos se negó a registrarla tal como se había presentado, porque el contenido generado por inteligencia artificial era en ella «más que *de minimis*», o sea, más que insignificante<sup class="cite">[<a href="#ref-40" id="cite-40" data-ref="40" aria-label="Referencia 40: U.S. Copyright Office Review Board (2023). Théâtre D&#x27;opéra Spatial.">40</a>]</sup>. De nada sirvió que Allen hubiera corregido sus prompts al menos 624 veces.

En 2025, en otro caso, un tribunal federal de apelaciones confirmó que la ley exige «que toda obra protegible tenga por autor, en primera instancia, a un ser humano», y precisó que eso «no prohíbe proteger obras hechas por la inteligencia artificial o con su ayuda»<sup class="cite">[<a href="#ref-41" id="cite-41" data-ref="41" aria-label="Referencia 41: Thaler v. Perlmutter, No. 23-5233 (D.C. Cir. 2025); certiorari denied, No. 25-449 (2026).">41</a>]</sup>.

En marzo de 2026 la Corte Suprema se negó a revisar ese caso. En la práctica, la ley pone al autor allí donde está la selección.

## Después de la jugada 37
{: id="after-move-37"}

Tres días después de la jugada 37, en la cuarta partida, Lee Sedol tuvo la suya, una cuña en la jugada 78 a la que AlphaGo también le había dado una probabilidad de una entre diez mil<sup class="cite">[<a href="#ref-2" id="cite-42" data-ref="2" aria-label="Referencia 2: Hassabis, D. (2016). What we learned in Seoul with AlphaGo. Google.">2</a>]</sup>.

Los comentaristas la llamaron la jugada divina. Los análisis posteriores mostraron que la cuña no funciona y que el verdadero error fue la respuesta de AlphaGo. Lee ganó la partida, la única que un humano le quitó a AlphaGo en aquel duelo.

Luego les pasó algo a los jugadores. Minkyu Shin y sus colegas analizaron 5,8 millones de jugadas de profesionales del go entre 1950 y 2021. Durante 66 años la novedad del juego humano no se movió.

Cuando aparecieron programas de go más fuertes que cualquier humano, «las decisiones novedosas (es decir, las jugadas que no se habían visto hasta entonces) se hicieron más frecuentes y empezaron a ir unidas a una mayor calidad»<sup class="cite">[<a href="#ref-42" id="cite-43" data-ref="42" aria-label="Referencia 42: Shin, M., Kim, J., van Opheusden, B., &amp; Griffiths, T. L. (2023). Superhuman artificial intelligence can improve human decision-making by increasing novelty. PNAS, 120(12), e2214840120.">42</a>]</sup>. Según los autores, copiar las jugadas de las máquinas no basta para explicarlo. Los jugadores estaban explorando un espacio que había resultado ser más grande de lo que creían.

## Fuentes
{: id="references"}

1. {:#ref-1} Metz, C. (2016). [The sadness and beauty of watching Google's AI play Go](https://www.wired.com/2016/03/sadness-beauty-watching-googles-ai-play-go/). *Wired*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Hassabis, D. (2016). [What we learned in Seoul with AlphaGo](https://blog.google/technology/ai/what-we-learned-in-seoul-with-alphago/). Google. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} DeepMind. [AlphaGo](https://deepmind.google/research/breakthroughs/alphago/). Página de investigación de Google DeepMind. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Lovelace, A. A. (1843). [Notes on the Sketch of the Analytical Engine by L. F. Menabrea](https://www.fourmilab.ch/babbage/sketch.html). *Scientific Memoirs*, 3. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Turing, A. M. (1950). [Computing machinery and intelligence](https://doi.org/10.1093/mind/LIX.236.433). *Mind*, 59(236), 433–460. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Runco, M. A., & Jaeger, G. J. (2012). [The standard definition of creativity](https://doi.org/10.1080/10400419.2012.650092). *Creativity Research Journal*, 24(1), 92–96. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Boden, M. A. (2007). [Creativity in a nutshell](https://doi.org/10.1017/S147717560000230X). *Think*, 5(15), 83–96; de *The Creative Mind* (2.ª ed., 2004). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Schacter, D. L., & Addis, D. R. (2007). [The cognitive neuroscience of constructive memory](https://doi.org/10.1098/rstb.2007.2087). *Philosophical Transactions of the Royal Society B*, 362, 773–786. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Hassabis, D., Kumaran, D., Vann, S. D., & Maguire, E. A. (2007). [Patients with hippocampal amnesia cannot imagine new experiences](https://doi.org/10.1073/pnas.0610561104). *PNAS*, 104(5), 1726–1731. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Squire, L. R., et al. (2010). [Role of the hippocampus in remembering the past and imagining the future](https://doi.org/10.1073/pnas.1014391107). *PNAS*, 107(44), 19044–19048. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Race, E., Keane, M. M., & Verfaellie, M. (2011). [Medial temporal lobe damage causes deficits in episodic memory and episodic future thinking not attributable to deficits in narrative construction](https://doi.org/10.1523/JNEUROSCI.1145-11.2011). *Journal of Neuroscience*, 31(28), 10262–10269. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Ellamil, M., Dobson, C., Beeman, M., & Christoff, K. (2012). [Evaluative and generative modes of thought during the creative process](https://doi.org/10.1016/j.neuroimage.2011.08.008). *NeuroImage*, 59(2), 1783–1794. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Locke, J. (1690). [*An Essay Concerning Human Understanding*](https://www.gutenberg.org/ebooks/10616), III.iv.11. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Kim, J. S., Aheimer, B., Montané Manrara, V., & Bedny, M. (2021). [Shared understanding of color among sighted and blind adults](https://doi.org/10.1073/pnas.2020192118). *PNAS*, 118(33), e2020192118. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Fong, J., et al. (2025). [Novel color via stimulation of individual photoreceptors at population scale](https://doi.org/10.1126/sciadv.adu1052). *Science Advances*, 11(16), eadu1052. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Billock, V. A., Gleason, G. A., & Tsou, B. H. (2001). [Perception of forbidden colors in retinally stabilized equiluminant images](https://doi.org/10.1364/josaa.18.002398). *JOSA A*, 18(10), 2398–2403. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Hsieh, P.-J., & Tse, P. U. (2006). [Illusory color mixing upon perceptual fading and filling-in does not result in 'forbidden colors'](https://doi.org/10.1016/j.visres.2005.11.030). *Vision Research*, 46(14), 2251–2258. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Ramesh, A., et al. (2021). [Zero-shot text-to-image generation](https://arxiv.org/abs/2102.12092). *ICML*. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Udandarao, V., et al. (2024). [No "zero-shot" without exponential data: pretraining concept frequency determines multimodal model performance](https://arxiv.org/abs/2404.04125). arXiv:2404.04125. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Gal, R., et al. (2022). [An image is worth one word: personalizing text-to-image generation using textual inversion](https://arxiv.org/abs/2208.01618). arXiv:2208.01618. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Campbell, D. T. (1960). [Blind variation and selective retention in creative thought as in other knowledge processes](https://doi.org/10.1037/h0040373). *Psychological Review*, 67(6), 380–400. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Simonton, D. K. (2011). [Creativity and discovery as blind variation: Campbell's (1960) BVSR model after the half-century mark](https://doi.org/10.1037/a0022912). *Review of General Psychology*, 15(2), 158–174. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Gabora, L. (2011). [An analysis of the blind variation and selective retention theory of creativity](https://doi.org/10.1080/10400419.2011.571187). *Creativity Research Journal*, 23(2), 155–165. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Simonton, D. K. (2013). [Creative thought as blind variation and selective retention: why creativity is inversely related to sightedness](https://doi.org/10.1037/a0030705). *Journal of Theoretical and Philosophical Psychology*, 33(4), 253–266. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Beaty, R. E., Benedek, M., Silvia, P. J., & Schacter, D. L. (2016). [Creative cognition and brain network dynamics](https://doi.org/10.1016/j.tics.2015.10.004). *Trends in Cognitive Sciences*, 20(2), 87–95. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Beaty, R. E., et al. (2018). [Robust prediction of individual creative ability from brain functional connectivity](https://doi.org/10.1073/pnas.1713532115). *PNAS*, 115(5), 1087–1092. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Limb, C. J., & Braun, A. R. (2008). [Neural substrates of spontaneous musical performance: an fMRI study of jazz improvisation](https://doi.org/10.1371/journal.pone.0001679). *PLoS ONE*, 3(2), e1679. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Pinho, A. L., Ullén, F., Castelo-Branco, M., Fransson, P., & de Manzano, Ö. (2016). [Addressing a paradox: dual strategies for creative performance in introspective and extrospective networks](https://doi.org/10.1093/cercor/bhv130). *Cerebral Cortex*, 26(7), 3052–3063. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Silver, D., et al. (2016). [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961). *Nature*, 529, 484–489. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Koivisto, M., & Grassini, S. (2023). [Best humans still outperform artificial intelligence in a creative divergent thinking task](https://doi.org/10.1038/s41598-023-40858-3). *Scientific Reports*, 13, 13601. Datos: [OSF](https://osf.io/qdz3n/). <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Hubert, K. F., Awa, K. N., & Zabelina, D. L. (2024). [The current state of artificial intelligence generative language models is more creative than humans on divergent thinking tasks](https://doi.org/10.1038/s41598-024-53303-w). *Scientific Reports*, 14, 3440. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Doshi, A. R., & Hauser, O. P. (2024). [Generative AI enhances individual creativity but reduces the collective diversity of novel content](https://doi.org/10.1126/sciadv.adn5290). *Science Advances*, 10, eadn5290. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Shumailov, I., et al. (2024). [AI models collapse when trained on recursively generated data](https://doi.org/10.1038/s41586-024-07566-y). *Nature*, 631, 755–759. <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Gerstgrasser, M., et al. (2024). [Is model collapse inevitable? Breaking the curse of recursion by accumulating real and synthetic data](https://arxiv.org/abs/2404.01413). arXiv:2404.01413. <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Hauk, O., Johnsrude, I., & Pulvermüller, F. (2004). [Somatotopic representation of action words in human motor and premotor cortex](https://doi.org/10.1016/s0896-6273%2803%2900838-9). *Neuron*, 41(2), 301–307. <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} Postle, N., McMahon, K. L., Ashton, R., Meredith, M., & de Zubicaray, G. I. (2008). [Action word meaning representations in cytoarchitectonically defined primary and premotor cortices](https://doi.org/10.1016/j.neuroimage.2008.08.006). *NeuroImage*, 43(3), 634–644. <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Mahon, B. Z., & Caramazza, A. (2008). [A critical look at the embodied cognition hypothesis](https://doi.org/10.1016/j.jphysparis.2008.03.004). *Journal of Physiology–Paris*, 102, 59–70. <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} Marjieh, R., et al. (2024). [Large language models predict human sensory judgments across six modalities](https://doi.org/10.1038/s41598-024-72071-1). *Scientific Reports*, 14, 21445. <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} Smithsonian, 2022. [smithsonianmag.com](https://www.smithsonianmag.com/smart-news/artificial-intelligence-art-wins-colorado-state-fair-180980703/). <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} U.S. Copyright Office Review Board (2023). [Théâtre D'opéra Spatial](https://www.copyright.gov/rulings-filings/review-board/docs/Theatre-Dopera-Spatial.pdf). <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
41. {:#ref-41} Thaler v. Perlmutter, No. 23-5233 ([D.C. Cir. 2025](https://media.cadc.uscourts.gov/opinions/docs/2025/03/23-5233.pdf)); la Corte Suprema se negó a revisar el caso, No. 25-449 ([2026](https://www.supremecourt.gov/docket/docketfiles/html/public/25-449.html)). <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
42. {:#ref-42} Shin, M., Kim, J., van Opheusden, B., & Griffiths, T. L. (2023). [Superhuman artificial intelligence can improve human decision-making by increasing novelty](https://doi.org/10.1073/pnas.2214840120). *PNAS*, 120(12), e2214840120. <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

Las figuras, el experimento de la temperatura y los datos de las gráficas están en [articles/creative_ai](https://github.com/mlsamurai/articles/tree/main/creative_ai).

{% endraw %}
