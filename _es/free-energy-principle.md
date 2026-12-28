---
layout: post
lang: es
permalink: /es/blog/2026/free-energy-principle/
title: "El principio de energía libre de Karl Friston y sus críticos"
seo_title: "El principio de energía libre de Karl Friston y sus críticos"
date: 2026-06-23 00:00:00
last_updated: 2026-11-08
description: "Según Karl Friston, todo lo que vive procura no sorprenderse. La idea con fórmulas y con palabras, lo que dicen los experimentos y lo que se le objeta"
seo_description: "El principio de energía libre de Karl Friston con sus fórmulas: codificación predictiva, inferencia activa, mantas de Markov, experimentos y críticas."
tags: [free-energy-principle, active-inference, predictive-coding, neuroscience, bayesian-brain]
categories: [cognitive-science, machine-learning]
thumbnail: /assets/posts/free-energy-principle/es/cover.png
og_image: https://modelsofmind.com/assets/posts/free-energy-principle/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Según el principio de energía libre, todo lo que perdura se puede describir como si redujera al mínimo una sola cantidad, la energía libre variacional. Es una cota superior de la sorpresa, o sea, de lo improbables que son las sensaciones según el modelo del mundo de quien las tiene.

Hay tres maneras de reducirla: cambiar las creencias (percepción), el modelo (aprendizaje) o el mundo (acción). El machine learning maximiza esa misma cantidad, con el signo cambiado, cuando entrena autocodificadores variacionales.

Como principio no se puede refutar, y lo dice su propio autor. Lo que se puede poner a prueba son las teorías concretas que se han construido encima, como la codificación predictiva. Hay datos que las respaldan, pero el conjunto es dispar.

<div class="stats">
<div class="stat"><span class="stat-value">≈8000</span><span class="stat-label">citas del artículo de Friston de 2010, según la base de datos que se consulte</span></div>
<div class="stat"><span class="stat-value">&lt;4%</span><span class="stat-label">de error al predecir cómo cambiarían las conexiones de unas neuronas de rata en una placa, a partir de las 10 primeras sesiones</span></div>
<div class="stat"><span class="stat-value">«dispar»</span><span class="stat-label">el veredicto de una revisión de 2020 sobre las pruebas del procesamiento predictivo en el cerebro</span></div>
</div>

</aside>

A los ocho años, un día de calor, Karl Friston se quedó mirando unas cochinillas de la humedad en un jardín. Correteaban de aquí para allá, y él decidió que aquel ajetreo no tenía ningún propósito: al sol se movían más deprisa y a la sombra, más despacio.

Nadie le había mandado a la cochinilla buscar la sombra. Acababa allí porque al llegar frenaba. Ese mismo principio, ha contado Friston, sostiene las matemáticas a las que dedicaría el medio siglo siguiente<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Fortier &amp; Friedman, 2018. aliusresearch.org.">1</a>]</sup>.

Entre los neurocientíficos se lo conoce sobre todo por algo más práctico, el mapeo estadístico paramétrico, el método que hay detrás de buena parte de los estudios de neuroimagen<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Friston et al., 1994. doi.org.">2</a>]</sup>.

En 2016 Semantic Scholar ordenó a los neurocientíficos por su influencia y lo puso el primero<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: UCL, 2016. web.archive.org.">3</a>]</sup>. Su artículo de 2010, «The free-energy principle: a unified brain theory?», acumula unas ocho mil citas<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Friston, 2010. doi.org.">4</a>]</sup>. El principio tiene además otra fama, la de que casi nadie sabe explicarlo.

Aquí lo intento. Hay fórmulas, porque el principio es un enunciado matemático y sin ellas pierde el sentido, pero cada símbolo está explicado y cada paso viene con su traducción a palabras corrientes. Al final cuento qué predice el principio, qué se ha comprobado y cuáles son los argumentos más fuertes en su contra.

## ¿Qué es el principio de energía libre?
{: id="what-is-the-free-energy-principle"}

Todo lo que perdura, sea una célula, un pez o una persona, se mantiene dentro de un margen estrecho de estados. El pez no sale del agua, y usted no se aleja mucho de los 37 °C.

En el lenguaje de la probabilidad, lo que perdura procura que sus sensaciones sean *poco sorprendentes*. Medir la sorpresa directamente no puede, así que da un rodeo astuto. Lleva dentro un modelo del mundo y con él calcula otra cantidad, la *energía libre variacional*, que nunca es menor que la sorpresa. Esa es la que reduce al mínimo.

La energía libre se puede bajar de tres maneras: ajustar las creencias a lo que se siente, que es percibir; cambiar el modelo con el tiempo, que es aprender; o cambiar lo que se siente interviniendo en el mundo, que es actuar. Ahí está el principio entero, y lo demás es sacar consecuencias.

## Por qué a los seres vivos les conviene sorprenderse poco
{: id="surprisal-and-why-living-things-keep-it-low"}

Empecemos por una definición. Si el modelo del mundo que tiene una criatura le asigna una probabilidad $$p(o)$$ a la observación $$o$$, la *sorpresa* de esa observación (en inglés, *surprisal*) es

$$\Im(o) = -\ln p(o).$$

Si el modelo esperaba la observación, con una probabilidad cercana a 1, la sorpresa ronda el 0; si la tenía por improbable, la sorpresa es grande. Así entendida, es una propiedad de la observación con respecto a un modelo, y nada tiene que ver con la emoción del mismo nombre.

En el modelo del mundo de un pez, estar mojado es muy probable, así que verse en tierra firme le resulta muy sorprendente, en este sentido técnico y en todos los demás.

El argumento de Friston empieza por lo que significa durar. Para seguir siendo lo que es, cualquier cosa tiene que pasar el tiempo en un conjunto limitado de estados. La distribución de probabilidad de esos estados está entonces concentrada, es decir, tiene poca entropía.

Y la entropía es la sorpresa media. Si el sistema es *ergódico*, si da lo mismo promediar a lo largo del tiempo que sobre todos los estados en los que podría encontrarse, basta con que la sorpresa sea baja a cada momento para que la entropía lo sea durante toda la vida<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Friston, 2012. doi.org.">5</a>]</sup>.

Friston lo resume así: «Los agentes biológicos tienen que reducir al mínimo, por tanto, la sorpresa media a largo plazo para asegurarse de que su entropía sensorial siga siendo baja»<sup class="cite">[<a href="#ref-4" id="cite-6" data-ref="4" aria-label="Referencia 4: Friston, 2010. doi.org.">4</a>]</sup>.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Dos trampas</p>

Esta entropía es la de Shannon, la de una distribución de probabilidad, y conviene no confundirla con la de la termodinámica. Los seres vivos no violan la segunda ley, porque mantienen en orden sus propios estados a costa de echar el desorden fuera. La otra trampa es la ergodicidad, que es un supuesto. Los organismos de verdad crecen, envejecen y mueren.
</div>

## La energía libre variacional y el ELBO
{: id="variational-free-energy-and-the-elbo"}

La dificultad está en calcular $$p(o)$$. La criatura tendría que sumar la probabilidad de la observación para todas sus causas posibles, para cada estado oculto $$x$$ del mundo que pudiera haberla producido:

$$p(o) = \int p(o \mid x)\, p(x)\, dx.$$

En cuanto el caso tiene algún interés, esa integral se vuelve intratable. En palabras de Friston, «un sistema no puede saber si sus sensaciones son sorprendentes, y aunque lo supiera no podría evitarlas»<sup class="cite">[<a href="#ref-4" id="cite-7" data-ref="4" aria-label="Referencia 4: Friston, 2010. doi.org.">4</a>]</sup>.

La salida es un viejo truco de la estadística. La criatura tiene una *creencia* sobre las causas, una distribución de probabilidad $$q(x)$$ que sí es capaz de representar, por ejemplo en la actividad de sus neuronas, y le pone nota con la *energía libre variacional*:

$$F[q, o] = \mathbb{E}_{q(x)}\big[\ln q(x) - \ln p(o, x)\big].$$

Aquí $$p(o, x) = p(o \mid x)\,p(x)$$ es el *modelo generativo* de la criatura, que dice qué probabilidad tiene cada causa oculta y qué observaciones produciría. Para calcular $$F$$ basta con el modelo y la creencia, y la criatura tiene las dos cosas. Con una línea de álgebra se llega a la forma que explica todo lo demás:

$$F = D_{\mathrm{KL}}\big[q(x) \,\Vert\, p(x \mid o)\big] - \ln p(o).$$

El primer término es la *divergencia de Kullback–Leibler* entre la creencia y la verdadera distribución a posteriori de las causas, la que daría una inferencia bayesiana perfecta. Una divergencia nunca es negativa, y esta vale cero solo cuando la creencia acierta de lleno.

El segundo término es la sorpresa. La energía libre es, pues, la sorpresa más un error que no puede ser negativo, y por eso $$F \ge \Im(o)$$ sea cual sea la creencia. Cuando $$F$$ baja porque la creencia mejora, ocurren dos cosas a la vez: la creencia se acerca a la verdad, y $$F$$ se ciñe más a la sorpresa.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/bound-light.png" width="760" alt="La energía libre nunca baja de la sorpresa. En el eje horizontal, el centro de una creencia gaussiana sobre el tamaño de la comida. Una línea horizontal marca la sorpresa de la observación, unos 3,24 nats. La energía libre queda siempre por encima, lo mismo con creencias de anchura fija que con la mejor anchura para cada centro; la mejor creencia, centrada cerca de 1,5, se queda a unas centésimas de nat de la línea" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/bound-dark.png" width="760" alt="La energía libre nunca baja de la sorpresa. En el eje horizontal, el centro de una creencia gaussiana sobre el tamaño de la comida. Una línea horizontal marca la sorpresa de la observación, unos 3,24 nats. La energía libre queda siempre por encima, lo mismo con creencias de anchura fija que con la mejor anchura para cada centro; la mejor creencia, centrada cerca de 1,5, se queda a unas centésimas de nat de la línea" loading="lazy">

La gráfica usa ya el ejemplo de la sección siguiente. Toma una serie de creencias, todas con forma de campana y cada una centrada en un valor distinto, y compara su energía libre con la sorpresa de la observación. Ninguna baja de la línea, y las mejores casi la rozan.

La misma cantidad se puede descomponer de otra manera, y ahí se ve por qué el principio tiene tanto que decir sobre el aprendizaje:

$$F = \underbrace{D_{\mathrm{KL}}\big[q(x) \,\Vert\, p(x)\big]}_{\text{complejidad}} - \underbrace{\mathbb{E}_{q(x)}\big[\ln p(o \mid x)\big]}_{\text{exactitud}}.$$

La *exactitud* dice hasta qué punto las causas supuestas predicen la observación. La *complejidad*, cuánto se ha apartado la creencia de lo que la criatura esperaba antes de mirar. Minimizar la energía libre es buscar la explicación más sencilla que encaje con los datos, la navaja de Ockham escrita como ecuación.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/decompose-light.png" width="760" alt="Tres maneras de escribir la misma energía libre variacional. Primera: la divergencia entre la creencia y la verdadera distribución a posteriori, que nunca es negativa, más la sorpresa de la observación; por eso la energía libre es una cota superior de la sorpresa. Segunda: la complejidad, cuánto se ha apartado la creencia de lo esperado, menos la exactitud, lo bien que las causas supuestas predicen la observación. Tercera: el ELBO que maximizan los autocodificadores variacionales, con el signo cambiado" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/decompose-dark.png" width="760" alt="Tres maneras de escribir la misma energía libre variacional. Primera: la divergencia entre la creencia y la verdadera distribución a posteriori, que nunca es negativa, más la sorpresa de la observación; por eso la energía libre es una cota superior de la sorpresa. Segunda: la complejidad, cuánto se ha apartado la creencia de lo esperado, menos la exactitud, lo bien que las causas supuestas predicen la observación. Tercera: el ELBO que maximizan los autocodificadores variacionales, con el signo cambiado" loading="lazy">

Si usted trabaja en machine learning, ya se ha encontrado con $$F$$. Un autocodificador variacional se entrena para maximizar la *cota inferior de la evidencia*, el ELBO, que es exactamente $$-F$$, solo que allí los datos se llaman $$x$$ y las causas ocultas, $$z$$<sup class="cite">[<a href="#ref-6" id="cite-8" data-ref="6" aria-label="Referencia 6: Kingma &amp; Welling, 2014. arxiv.org.">6</a>]</sup>.

Los artículos sobre inferencia activa lo dicen sin rodeos: «La energía libre variacional es, cambiada de signo, la cota inferior de la evidencia que optimiza la inferencia bayesiana variacional en machine learning»<sup class="cite">[<a href="#ref-7" id="cite-9" data-ref="7" aria-label="Referencia 7: Da Costa et al., 2020. doi.org.">7</a>]</sup>.

La idea de un cerebro que hace algo así viene de la máquina de Helmholtz, que Dayan, Hinton, Neal y Zemel presentaron en 1995<sup class="cite">[<a href="#ref-8" id="cite-10" data-ref="8" aria-label="Referencia 8: Dayan et al., 1995. doi.org.">8</a>]</sup>. La llamaron así por Hermann von Helmholtz, que en la década de 1860 describió la percepción como una inferencia inconsciente.

<div class="callout" markdown="1">
<p class="callout-label">De dónde sale el nombre</p>

La fórmula se escribe igual que la energía libre de Helmholtz de la física estadística, energía menos temperatura por entropía, si se llama energía a $$-\ln p(o, x)$$ y se pone la temperatura en 1. Las matemáticas son las mismas, pero aquí no hay ni un julio.
</div>

## Codificación predictiva y precisión
{: id="predictive-coding-and-precision"}

La energía libre dice qué optimiza la percepción, pero no cómo podría hacerlo un cerebro. Para llegar a un mecanismo, Friston supone que el modelo generativo es gaussiano. La observación es entonces una predicción hecha a partir de la causa oculta, más ruido, y la distribución a priori de la causa tiene forma de campana.

Con eso la energía libre se convierte, salvo constantes, en una suma de *errores de predicción* al cuadrado, cada uno ponderado por su *precisión*, la inversa de su varianza<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Referencia 9: Bogacz, 2017. doi.org.">9</a>]</sup>:

$$\begin{aligned} F(\mu) &\approx \tfrac12\,\Pi_o\,\big(o - g(\mu)\big)^2 \\ &\quad {}+ \tfrac12\,\Pi_x\,\big(\mu - \eta\big)^2 + \text{const}. \end{aligned}$$

Aquí $$\mu$$ es la mejor conjetura de la criatura sobre la causa oculta, $$g(\mu)$$ es la observación que esa conjetura predice, $$\eta$$ es lo que esperaba antes de mirar, y $$\Pi_o$$ y $$\Pi_x$$ dicen cuánto se fía de los sentidos y cuánto de sus expectativas.

Percibir es entonces descender por el gradiente. La conjetura se mueve hasta que el error que viene de abajo, de los sentidos, se equilibra con el que viene de arriba, de las expectativas.

En su tutorial, Rafal Bogacz lo lleva a un caso concreto, el de una criatura que tiene un solo receptor de luz y quiere saber qué tamaño tiene un trozo de comida. La luz crece con el área, de modo que una comida de tamaño $$v$$ da una luz $$g(v) = v^2$$, más ruido.

La criatura espera una comida de tamaño 3 y observa una intensidad de luz de 2. La varianza es 1, lo mismo en las expectativas que en el sensor. Un tamaño de 3 daría una luz de 9, muy lejos de 2. Un tamaño de $$\sqrt 2 \approx 1{,}41$$ cuadraría a la perfección con la luz, pero contradice las expectativas. ¿Dónde se detiene la conjetura?

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/bogacz-light.png" width="760" alt="Al descender por la energía libre, la criatura encuentra el tamaño más probable. A la izquierda, la distribución a posteriori exacta del tamaño de la comida, con el pico en 1,57 y la media en 1,48. A la derecha, la conjetura de la criatura a lo largo del tiempo, desde las expectativas iniciales, en 3. Siguiendo el gradiente de la energía libre se detiene en 1,57 en más o menos una unidad de tiempo; una red con unidades explícitas de error de predicción oscila y llega más tarde al mismo valor" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/bogacz-dark.png" width="760" alt="Al descender por la energía libre, la criatura encuentra el tamaño más probable. A la izquierda, la distribución a posteriori exacta del tamaño de la comida, con el pico en 1,57 y la media en 1,48. A la derecha, la conjetura de la criatura a lo largo del tiempo, desde las expectativas iniciales, en 3. Siguiendo el gradiente de la energía libre se detiene en 1,57 en más o menos una unidad de tiempo; una red con unidades explícitas de error de predicción oscila y llega más tarde al mismo valor" loading="lazy">

En el panel de la izquierda está la respuesta exacta, calculada con la regla de Bayes sobre una rejilla. En el de la derecha, la conjetura de la criatura baja por el gradiente de la energía libre desde lo que esperaba. La calculé tal como se pide en los ejercicios de Bogacz.

Se detiene cerca de 1,57, en el pico de la distribución a posteriori exacta. A Bogacz le pasa lo mismo: la conjetura «converge rápidamente al valor ϕ≈1,6, que es también el que maximiza la probabilidad a posteriori exacta».

La conjetura da con el tamaño más probable y no con el tamaño medio, que en esta distribución asimétrica ronda el 1,48. En un solo número no cabe la incertidumbre, y esa es una de las aproximaciones con las que el esquema paga su sencillez.

<details class="method" markdown="1">
<summary>Cómo se calcularon las gráficas de este artículo</summary>

Salen de las fórmulas de arriba, sin copiar nada de las figuras de los artículos. Para la cota se evalúa, sobre una rejilla fina de tamaños, la probabilidad conjunta del ejemplo de Bogacz, el producto de una distribución a priori normal del tamaño, con media 3 y varianza 1, por una verosimilitud normal de la luz, con media $$v^2$$ y varianza 1.

La sorpresa es el logaritmo de su integral con el signo cambiado, y la energía libre es la integral de $$q(v)\,[\ln q(v) - \ln p(u, v)]$$ para cada creencia gaussiana $$q$$.

La conjetura sigue el segundo ejercicio de Bogacz, con pasos de Euler pequeños a lo largo del gradiente de $$\ln p(v) + \ln p(u \mid v)$$, a partir de la media a priori. La línea más fina es el tercer ejercicio, donde el mismo descenso pasa por dos unidades de error de predicción, una para las expectativas y otra para los sentidos. Las barras de riesgo y ambigüedad de más abajo usan los ejemplos de dos estados del tutorial de Smith, Friston y Whyte, combinados con la fórmula de $$G$$.
</details>

Muchas unidades así, puestas en jerarquía, forman la *codificación predictiva*. Cada nivel envía predicciones al nivel de abajo y recibe de vuelta el error, lo que la predicción no supo explicar. En 1999 Rao y Ballard propusieron que en la corteza visual las conexiones de retroalimentación «llevan predicciones de la actividad neuronal de los niveles inferiores», y que por las conexiones hacia delante suben los errores residuales<sup class="cite">[<a href="#ref-10" id="cite-12" data-ref="10" aria-label="Referencia 10: Rao &amp; Ballard, 1999. doi.org.">10</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/hierarchy-light.png" width="760" alt="En la codificación predictiva las predicciones bajan y los errores ponderados suben. Una jerarquía de tres niveles por encima de los sentidos. Cada nivel envía una predicción al de abajo y recibe de vuelta el error, lo que la predicción no supo explicar, ponderado por su precisión. La precisión funciona como un control de volumen para cada error: si se sube la de los sentidos, la conjetura sigue a los datos; si se baja, sigue a las expectativas. Para Friston la atención es precisión" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/hierarchy-dark.png" width="760" alt="En la codificación predictiva las predicciones bajan y los errores ponderados suben. Una jerarquía de tres niveles por encima de los sentidos. Cada nivel envía una predicción al de abajo y recibe de vuelta el error, lo que la predicción no supo explicar, ponderado por su precisión. La precisión funciona como un control de volumen para cada error: si se sube la de los sentidos, la conjetura sigue a los datos; si se baja, sigue a las expectativas. Para Friston la atención es precisión" loading="lazy">

El mando más interesante de todo el aparato es la precisión, que fija a qué volumen se oye cada error.

Si se sube la precisión de los sentidos, la conjetura sigue a los datos; si se sube la de las expectativas, se queda con ellas. Para Friston la atención *es* precisión, y atender a algo consiste en fiarse más de sus errores de predicción.

<p class="takeaway" markdown="1">Con supuestos gaussianos, minimizar la energía libre es descender por el gradiente de los errores de predicción ponderados por su precisión. Así se encuentra la causa más probable, aunque se pierde la distribución a posteriori completa.</p>

## Inferencia activa y energía libre esperada
{: id="active-inference-and-expected-free-energy"}

Aquí el principio de energía libre se aparta de la percepción bayesiana corriente. La energía libre depende de la observación, y una criatura puede cambiar lo que observa si actúa. Suponga que su modelo predice un brazo levantado y el brazo sigue abajo. Hay dos maneras de eliminar el error: corregir la creencia o levantar el brazo.

A la segunda Friston la llama *inferencia activa*, y sostiene que el movimiento funciona así. El sistema motor recibe predicciones de cómo debería sentirse el cuerpo, y los reflejos las cumplen<sup class="cite">[<a href="#ref-11" id="cite-13" data-ref="11" aria-label="Referencia 11: Friston, Kilner &amp; Harrison, 2006. doi.org.">11</a>]</sup>.

Como lo que se siente solo influye en el término de la exactitud, «la acción solo puede reducir la energía libre si aumenta la exactitud (es decir, si busca de manera selectiva los datos que se predicen)»<sup class="cite">[<a href="#ref-4" id="cite-14" data-ref="4" aria-label="Referencia 4: Friston, 2010. doi.org.">4</a>]</sup>.

Para hacer planes, una criatura tiene que ponerles nota a futuros que todavía no ha visto.

La inferencia activa usa para eso una segunda cantidad, la *energía libre esperada* de una política $$\pi$$, es decir, de una secuencia de acciones<sup class="cite">[<a href="#ref-12" id="cite-15" data-ref="12" aria-label="Referencia 12: Friston et al., 2017. doi.org.">12</a>]</sup>. También se puede partir de dos maneras. En la primera es *riesgo más ambigüedad*<sup class="cite">[<a href="#ref-13" id="cite-16" data-ref="13" aria-label="Referencia 13: Smith et al., 2022. doi.org.">13</a>]</sup>:

$$\begin{aligned} G(\pi) &= \underbrace{D_{\mathrm{KL}}\big[q(o \mid \pi) \,\Vert\, p(o \mid C)\big]}_{\text{riesgo}} \\ &\quad {}+ \underbrace{\mathbb{E}_{q(x \mid \pi)}\big[H[p(o \mid x)]\big]}_{\text{ambigüedad}}. \end{aligned}$$

El *riesgo* es la distancia entre los resultados que cabe esperar de la política y los que la criatura prefiere, $$p(o \mid C)$$. La *ambigüedad* dice cuánto ruido habrá entre los estados y las observaciones. Una política que lleva a un sitio donde no se ve bien es ambigua.

La segunda manera deja dos términos con signo negativo. Uno es la *ganancia de información* esperada, cuánto enseñarían los resultados sobre el mundo, y el otro, el *valor pragmático*, cuánto se ajustan a las preferencias. Por eso una criatura que elige políticas de poca energía libre esperada es curiosa y persigue sus metas, y las dos cosas por la misma razón.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/efe-light.png" width="760" alt="La energía libre esperada es riesgo más ambigüedad. Riesgo: una política que en el 82% de los casos llegaría al resultado preferido tiene un riesgo de 2,41 nats; otra que equivale a lanzar una moneda, de 7,31. Ambigüedad: la política que va hacia el estado borroso tiene 0,66 nats; la que va hacia el estado que se observa con claridad, 0,52. Se prefiere la energía libre esperada más baja" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/efe-dark.png" width="760" alt="La energía libre esperada es riesgo más ambigüedad. Riesgo: una política que en el 82% de los casos llegaría al resultado preferido tiene un riesgo de 2,41 nats; otra que equivale a lanzar una moneda, de 7,31. Ambigüedad: la política que va hacia el estado borroso tiene 0,66 nats; la que va hacia el estado que se observa con claridad, 0,52. Se prefiere la energía libre esperada más baja" loading="lazy">

Hay algo que conviene decir con todas las letras, porque sorprende a todo el mundo. Aquí no hay recompensa.

Las preferencias entran como una distribución de probabilidad sobre las observaciones. La criatura *espera* ver lo que prefiere, y actúa para que esas expectativas se cumplan. Los colegas de Friston hablan de un sesgo optimista escrito en el modelo.

Con esto se responde también a la objeción más antigua, el *problema de la habitación oscura*. Si las criaturas minimizan la sorpresa, ¿por qué no buscan una habitación oscura y silenciosa y se quedan allí?

Friston contesta que la sorpresa siempre es relativa al modelo de la criatura. Si la evolución le ha dado un modelo que predice un mundo variado, con comida y compañía, lo que le sorprende es la habitación oscura<sup class="cite">[<a href="#ref-14" id="cite-17" data-ref="14" aria-label="Referencia 14: Friston, Thornton &amp; Clark, 2012. doi.org.">14</a>]</sup>.

La energía libre esperada añade una segunda respuesta. Una habitación oscura es ambigua al máximo, así que lo primero que hace en ella un agente de inferencia activa es encender la luz.

## Mantas de Markov
{: id="markov-blankets"}

La versión más ambiciosa del principio arranca en la física, lejos del cerebro. Se pregunta qué hace falta para que algo, lo que sea, exista separado de su entorno.

En la teoría de la probabilidad, la *manta de Markov* de una variable es un conjunto de otras variables que, una vez conocidas, hacen que lo demás ya no diga nada nuevo sobre ella. En una red bayesiana la forman los padres de la variable, sus hijos y los otros padres de sus hijos. La noción se debe a Judea Pearl.

Friston se la lleva a la dinámica. Una cosa, para él, es un conjunto de estados *internos* separados de los estados *externos* por una manta. La manta se compone de estados *sensoriales*, en los que influye el exterior pero no el interior, y de estados *activos*, en los que influye el interior pero no el exterior<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Referencia 15: Friston, 2013. doi.org.">15</a>]</sup>.

El ejemplo obvio es la membrana de una célula. La llama de una vela, señala Friston, no sirve, porque sus moléculas se dispersan casi al instante.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/blanket-light.png" width="760" alt="Una manta de Markov separa una cosa de su entorno. Los estados externos actúan sobre los sensoriales; los sensoriales, sobre los internos; los internos, sobre los activos; los activos, sobre los externos. Los sensoriales y los activos forman la manta: una vez conocida, los estados internos y los externos son independientes. La membrana de una célula es un ejemplo; la llama de una vela, cuyas moléculas se dispersan casi al instante, no lo es" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/blanket-dark.png" width="760" alt="Una manta de Markov separa una cosa de su entorno. Los estados externos actúan sobre los sensoriales; los sensoriales, sobre los internos; los internos, sobre los activos; los activos, sobre los externos. Los sensoriales y los activos forman la manta: una vez conocida, los estados internos y los externos son independientes. La membrana de una célula es un ejemplo; la llama de una vela, cuyas moléculas se dispersan casi al instante, no lo es" loading="lazy">

La monografía de 2019 «A free energy principle for a particular physics» sostiene que, en cualquier sistema que se asiente en un conjunto característico de estados y tenga una manta así, los estados internos se pueden leer *como si* hicieran inferencia bayesiana sobre los externos y minimizaran la energía libre<sup class="cite">[<a href="#ref-16" id="cite-19" data-ref="16" aria-label="Referencia 16: Friston, 2019. arxiv.org.">16</a>]</sup>.

Los supuestos son muchos y técnicos: una dinámica aleatoria de una forma particular, un estado estacionario al que el sistema vuelve siempre, unos acoplamientos lo bastante escasos para que aparezca una manta y ciertas restricciones sobre cómo pueden circular los estados internos y los externos unos alrededor de otros. Varios de ellos se han puesto en duda, como veremos.

## Qué dicen los experimentos
{: id="experimental-evidence"}

El principio en sí no hace ninguna predicción que pueda fallar, y sobre eso volveré. Las teorías de procesos construidas encima, las que proponen un mecanismo, sí se arriesgan.

*La codificación predictiva en el cerebro.* Que las expectativas dejan huella en la actividad cerebral está bien documentado. El potencial de disparidad (*mismatch negativity*), la respuesta del cerebro a un sonido inesperado dentro de una serie, es un efecto firme y muchas veces replicado. Menos claro está que el cerebro haga, en concreto, codificación predictiva.

Una revisión de 2020, que firma entre otros Andy Clark, uno de los filósofos más conocidos de esta corriente, terminaba así: «En conjunto, hay que concluir que el apoyo empírico a cada una de las hipótesis clave del procesamiento predictivo es dispar»<sup class="cite">[<a href="#ref-17" id="cite-20" data-ref="17" aria-label="Referencia 17: Walsh et al., 2020. doi.org.">17</a>]</sup>. En 2024 volvió a hacer balance un especialista en modelos de inferencia activa y encontró un «apoyo modesto»<sup class="cite">[<a href="#ref-18" id="cite-21" data-ref="18" aria-label="Referencia 18: Hodson et al., 2024. doi.org.">18</a>]</sup>.

En la corteza visual de los monos, las respuestas a los estímulos esperados y a los que rompían el patrón salieron «casi idénticas»<sup class="cite">[<a href="#ref-19" id="cite-22" data-ref="19" aria-label="Referencia 19: Solomon et al., 2021. doi.org.">19</a>]</sup>. En la del ratón, en cambio, hay neuronas de la capa 2/3 que calculan la diferencia entre lo que predice el movimiento del animal y lo que el animal ve, que es lo que haría una unidad de error de predicción<sup class="cite">[<a href="#ref-20" id="cite-23" data-ref="20" aria-label="Referencia 20: Jordan &amp; Keller, 2020. doi.org.">20</a>]</sup>.

*Neuronas en una placa.* La prueba más directa del propio principio llegó en 2023. Isomura, Friston y sus colegas cultivaron neuronas de corteza de rata sobre una rejilla de 64 electrodos y las estimularon con mezclas de dos señales ocultas.

Las redes aprendieron a separarlas. Un modelo derivado de la minimización de la energía libre, ajustado solo con las 10 primeras sesiones de entrenamiento, predijo cómo cambiarían las conexiones durante las 90 siguientes con un error inferior al 4%<sup class="cite">[<a href="#ref-21" id="cite-24" data-ref="21" aria-label="Referencia 21: Isomura et al., 2023. doi.org.">21</a>]</sup>.

Los autores no exageran el alcance de su resultado. El principio, recuerdan, «se considera a veces imposible de refutar con experimentos», así que presentaron el trabajo como una prueba de su capacidad de predecir y advirtieron que «demostrar que existe esa correspondencia no basta, por sí solo, como validación empírica».

*Pong.* Un año antes, la empresa Cortical Labs y el grupo de Friston habían enseñado a unas neuronas en una placa a jugar al videojuego Pong. Cuando fallaban, recibían una estimulación impredecible. En cinco minutos los cultivos aprendieron a mantener la pelota más tiempo en juego, y los autores lo explicaron diciendo que actuaban para evitar señales impredecibles<sup class="cite">[<a href="#ref-22" id="cite-25" data-ref="22" aria-label="Referencia 22: Kagan et al., 2022. doi.org.">22</a>]</sup>.

El título del artículo decía que las neuronas «muestran sintiencia», en el sentido mínimo de que «responden a las impresiones de los sentidos», y treinta neurocientíficos escribieron a la revista para protestar<sup class="cite">[<a href="#ref-23" id="cite-26" data-ref="23" aria-label="Referencia 23: Balci et al., 2023. doi.org.">23</a>]</sup>.

Hay un detalle más importante que la palabra. Los peloteos se alargaron de forma significativa solo en los cultivos que recibían la estimulación impredecible. Sin embargo, los que tras un fallo no recibían ninguna también acabaron la sesión por encima de otros a los que nada les decía cómo iba el juego, aunque con menos ventaja. Eso debilita la idea de que lo que les enseñaba era la imprevisibilidad.

*Psiquiatría.* Quizá algunos síntomas reflejen una precisión alterada, la de quien, frente a sus expectativas, se fía de los sentidos demasiado poco o demasiado. La idea se ha aplicado a la psicosis<sup class="cite">[<a href="#ref-24" id="cite-27" data-ref="24" aria-label="Referencia 24: Adams et al., 2013. doi.org.">24</a>]</sup> y al autismo<sup class="cite">[<a href="#ref-25" id="cite-28" data-ref="25" aria-label="Referencia 25: Lawson et al., 2014. doi.org.">25</a>]</sup>.

En una tarea de reglas cambiantes, los adultos con autismo se mostraron «menos sorprendidos que los adultos neurotípicos cuando se incumplían sus expectativas»<sup class="cite">[<a href="#ref-26" id="cite-29" data-ref="26" aria-label="Referencia 26: Lawson et al., 2017. doi.org.">26</a>]</sup>. En la psicosis se discute hasta el sentido del cambio: «algunos estudios apuntan a unas creencias previas debilitadas, y otros encuentran que son más fuertes»<sup class="cite">[<a href="#ref-27" id="cite-30" data-ref="27" aria-label="Referencia 27: Sterzer et al., 2018. doi.org.">27</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/free-energy-principle/es/evidence-light.png" width="760" alt="Qué se afirma sobre la energía libre y qué respaldo tiene cada afirmación. Que la energía libre acota la sorpresa se deduce y es verdad. Que el cerebro señala las expectativas incumplidas lo apoyan el potencial de disparidad y ciertas neuronas de la corteza visual del ratón. Que la corteza hace codificación predictiva jerárquica tiene un apoyo dispar o modesto. Que unas neuronas en una placa minimizan la energía libre tiene a favor una sola preparación. La precisión alterada en la psicosis y el autismo: dispar. Que la inferencia activa supera al aprendizaje por refuerzo en IA: débil. Que todo sistema que perdura minimiza la energía libre, la física de 2019: discutido, se cumple en casos estrechos. El principio en sí: no se puede comprobar, por diseño" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/free-energy-principle/es/evidence-dark.png" width="760" alt="Qué se afirma sobre la energía libre y qué respaldo tiene cada afirmación. Que la energía libre acota la sorpresa se deduce y es verdad. Que el cerebro señala las expectativas incumplidas lo apoyan el potencial de disparidad y ciertas neuronas de la corteza visual del ratón. Que la corteza hace codificación predictiva jerárquica tiene un apoyo dispar o modesto. Que unas neuronas en una placa minimizan la energía libre tiene a favor una sola preparación. La precisión alterada en la psicosis y el autismo: dispar. Que la inferencia activa supera al aprendizaje por refuerzo en IA: débil. Que todo sistema que perdura minimiza la energía libre, la física de 2019: discutido, se cumple en casos estrechos. El principio en sí: no se puede comprobar, por diseño" loading="lazy">

<p class="takeaway" markdown="1">Está claro que el cerebro usa expectativas. Los datos no se ponen de acuerdo en si las calcula por codificación predictiva, y las pruebas directas del propio principio son todavía pocas.</p>

## Las críticas al principio de energía libre
{: id="criticism-of-the-free-energy-principle"}

*No se puede refutar, y su autor está de acuerdo.* «El principio de energía libre es lo que es: un principio. Como el principio de acción estacionaria de Hamilton, no se puede refutar»<sup class="cite">[<a href="#ref-1" id="cite-31" data-ref="1" aria-label="Referencia 1: Fortier &amp; Friedman, 2018. aliusresearch.org.">1</a>]</sup>.

Los colegas de Friston lo defienden distinguiendo el principio, «un razonamiento matemático que se puede desarrollar hasta convertirlo en un método», de las teorías construidas con él, que se pueden comprobar en cuanto se conectan con los datos. También admiten que «el principio en sí no tiene nada que enseñar sobre las fronteras que definen la vida o la conciencia como tales»<sup class="cite">[<a href="#ref-28" id="cite-32" data-ref="28" aria-label="Referencia 28: Ramstead et al., 2023. doi.org.">28</a>]</sup>.

Los críticos aceptan la distinción y sacan la consecuencia. Si el principio explica cualquier conducta, no explica ninguna en particular, y quienes explican son los modelos concretos.

Quien lo dijo con más exactitud fue Samuel Gershman: «El principio de energía libre no tiene un repertorio fijo de afirmaciones propias. Lo que afirma cambia con los supuestos de los que se parte»<sup class="cite">[<a href="#ref-29" id="cite-33" data-ref="29" aria-label="Referencia 29: Gershman, 2019. doi.org.">29</a>]</sup>.

*Las mantas de Markov de Friston no hacen el mismo trabajo que las de Pearl.* Bruineberg, Dołęga, Dewhurst y Baltieri distinguen las «mantas de Pearl», una herramienta para razonar sobre un modelo, de las «mantas de Friston», una afirmación sobre dónde acaban las cosas en el mundo. Pasar de unas a otras, sostienen, «exige premisas filosóficas adicionales, y para justificarlo no basta con apelar al éxito del aparato matemático»<sup class="cite">[<a href="#ref-30" id="cite-34" data-ref="30" aria-label="Referencia 30: Bruineberg et al., 2022. doi.org.">30</a>]</sup>.

*La física se cumple solo en casos especiales.* Aguilera, Millidge, Tschantz y Buckley repasaron las deducciones de 2019 en los sistemas más sencillos que permiten comprobarlas, los estocásticos lineales. Encontraron que las condiciones exigidas «solo son válidas en una región muy estrecha del espacio de parámetros». Un paso central, el que iguala la dinámica de los estados medios con la media de la dinámica, «no se cumple en general ni siquiera en los sistemas estocásticos lineales»<sup class="cite">[<a href="#ref-31" id="cite-35" data-ref="31" aria-label="Referencia 31: Aguilera et al., 2022. doi.org.">31</a>]</sup>.

Biehl, Pollock y Kanai mostraron con un contraejemplo que el «lema de la energía libre» original, «tomado al pie de la letra, es falso». Advirtieron también que con eso no queda decidido si vale la pena seguir con la idea general<sup class="cite">[<a href="#ref-32" id="cite-36" data-ref="32" aria-label="Referencia 32: Biehl et al., 2021. doi.org.">32</a>]</sup>.

*La curiosidad se añade a mano.* Millidge, Tschantz y Buckley mostraron que la extensión natural de la energía libre hacia el futuro desalienta la exploración en vez de alentarla: «la exploración no se sigue directamente de minimizar la energía libre hacia el futuro»<sup class="cite">[<a href="#ref-33" id="cite-37" data-ref="33" aria-label="Referencia 33: Millidge et al., 2021. doi.org.">33</a>]</sup>. La energía libre esperada la eligieron sus autores; del principio no se deduce.

*En IA todavía no ha ganado nada.* Los agentes de inferencia activa se comparan con el aprendizaje por refuerzo casi siempre en problemas pequeños. Un estudio cuidadoso halló que, entre los modelos profundos de inferencia activa, «los que logran resolver el entorno dSprites son los que maximizan recompensas»<sup class="cite">[<a href="#ref-34" id="cite-38" data-ref="34" aria-label="Referencia 34: Champion et al., 2024. doi.org.">34</a>]</sup>.

Con el machine learning la conexión va en el otro sentido. Las redes de codificación predictiva pueden aproximar la retropropagación, según se ha visto, y el método «converge asintóticamente (y en la práctica, deprisa) a los gradientes exactos de la retropropagación en grafos de cómputo arbitrarios»<sup class="cite">[<a href="#ref-35" id="cite-39" data-ref="35" aria-label="Referencia 35: Millidge et al., 2022. doi.org.">35</a>]</sup>.

## Cómo leer el principio de energía libre
{: id="how-to-read-the-free-energy-principle"}

El principio de energía libre se entiende mejor como tres cosas puestas una encima de otra. La mayoría de las discusiones sobre él vienen de confundirlas.

Abajo están las matemáticas. La energía libre variacional es una cota de la sorpresa, y minimizarla es hacer inferencia bayesiana aproximada. Eso no lo discute nadie, y en machine learning se usa a diario con otro nombre.

En medio hay un marco teórico. La percepción, el aprendizaje y la acción se describen como formas de minimizar la misma cantidad, la atención como precisión y las preferencias como expectativas. Es una manera de pensar útil de verdad, y de ella han salido teorías de procesos que se pueden comprobar, empezando por la codificación predictiva. Tienen algún respaldo y algún problema, como corresponde a una teoría.

Arriba están las grandes afirmaciones. Todo ser vivo, por el hecho mismo de existir, se podría describir como algo que infiere su mundo, y eso nos diría qué son la vida, la mente o la conciencia.

Ahí los propios defensores del principio reconocen que dice poco de la vida o la conciencia como tales, y los críticos insisten en que la física en la que se apoya solo se cumple en casos especiales.

Si va a quedarse con una sola cosa, quédese con la de en medio, la del cerebro como una máquina que predice, pondera sus errores según lo que se fía de ellos y actúa para que sus predicciones se cumplan. A diferencia del principio, esa imagen hace predicciones que un experimento puede refutar.

Los cálculos y las figuras, en forma de código, están en [articles/friston](https://github.com/mlsamurai/articles/tree/main/friston).

## Fuentes
{: id="references"}

1. {:#ref-1} Fortier & Friedman, 2018. [aliusresearch.org](https://www.aliusresearch.org/library/pdfs/alius-bulletin/issue-02/alius-bulletin-issue-02-friston-of-woodlice-and-men-a-bayesian-account-of-cognition-life-and.pdf). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Friston et al., 1994. [doi.org](https://doi.org/10.1002/hbm.460020402). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} UCL, 2016. [web.archive.org](https://web.archive.org/web/20200901070740/https://www.ucl.ac.uk/ion/news/2016/nov/most-influential-brain-scientists-modern-era). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Friston, 2010. [doi.org](https://doi.org/10.1038/nrn2787). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Friston, 2012. [doi.org](https://doi.org/10.3390/e14112100). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Kingma & Welling, 2014. [arxiv.org](https://arxiv.org/abs/1312.6114). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Da Costa et al., 2020. [doi.org](https://doi.org/10.1016/j.jmp.2020.102447). <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Dayan et al., 1995. [doi.org](https://doi.org/10.1162/neco.1995.7.5.889). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Bogacz, 2017. [doi.org](https://doi.org/10.1016/j.jmp.2015.11.003). <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Rao & Ballard, 1999. [doi.org](https://doi.org/10.1038/4580). <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Friston, Kilner & Harrison, 2006. [doi.org](https://doi.org/10.1016/j.jphysparis.2006.10.001). <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Friston et al., 2017. [doi.org](https://doi.org/10.1162/NECO_a_00912). <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Smith et al., 2022. [doi.org](https://doi.org/10.1016/j.jmp.2021.102632). <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Friston, Thornton & Clark, 2012. [doi.org](https://doi.org/10.3389/fpsyg.2012.00130). <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Friston, 2013. [doi.org](https://doi.org/10.1098/rsif.2013.0475). <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Friston, 2019. [arxiv.org](https://arxiv.org/abs/1906.10184). <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Walsh et al., 2020. [doi.org](https://doi.org/10.1111/nyas.14321). <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Hodson et al., 2024. [doi.org](https://doi.org/10.1016/j.neubiorev.2023.105473). <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Solomon et al., 2021. [doi.org](https://doi.org/10.1093/cercor/bhab014). <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Jordan & Keller, 2020. [doi.org](https://doi.org/10.1016/j.neuron.2020.09.024). <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Isomura et al., 2023. [doi.org](https://doi.org/10.1038/s41467-023-40141-z). <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Kagan et al., 2022. [doi.org](https://doi.org/10.1016/j.neuron.2022.09.001). <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Balci et al., 2023. [doi.org](https://doi.org/10.1016/j.neuron.2023.02.009). <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Adams et al., 2013. [doi.org](https://doi.org/10.3389/fpsyt.2013.00047). <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Lawson et al., 2014. [doi.org](https://doi.org/10.3389/fnhum.2014.00302). <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Lawson et al., 2017. [doi.org](https://doi.org/10.1038/nn.4615). <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Sterzer et al., 2018. [doi.org](https://doi.org/10.1016/j.biopsych.2018.05.015). <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Ramstead et al., 2023. [doi.org](https://doi.org/10.1098/rsfs.2022.0029). <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Gershman, 2019. [doi.org](https://doi.org/10.51628/001c.10839). <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} Bruineberg et al., 2022. [doi.org](https://doi.org/10.1017/S0140525X21002351). <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Aguilera et al., 2022. [doi.org](https://doi.org/10.1016/j.plrev.2021.11.001). <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} Biehl et al., 2021. [doi.org](https://doi.org/10.3390/e23030293). <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} Millidge et al., 2021. [doi.org](https://doi.org/10.1162/neco_a_01354). <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} Champion et al., 2024. [doi.org](https://doi.org/10.1162/neco_a_01697). <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Millidge et al., 2022. [doi.org](https://doi.org/10.1162/neco_a_01497). <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
