---
layout: post
lang: es
permalink: /es/blog/2026/polymarket-accuracy/
title: "¿Cuánto se puede confiar en los precios de Polymarket?"
date: 2026-11-05 00:00:00
last_updated: 2026-11-05
description: "Tomé unos 150 000 mercados y comparé los precios con lo que pasó: dónde acierta Polymarket, qué callan sus cifras y cuánto cuesta operar"
tags: [prediction-markets, polymarket, calibration, forecasting, trading]
categories: [finance]
featured: true
pin_order: 3
thumbnail: /assets/posts/polymarket-accuracy/es/cover.png
og_image: https://modelsofmind.com/assets/posts/polymarket-accuracy/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Allí donde la gente negocia de verdad, los precios de Polymarket son buenas probabilidades. Una semana antes del cierre, en los mercados con movimiento real, se desvían en promedio menos de dos puntos porcentuales de lo que acaba ocurriendo. Un día antes, en los que llevaban al menos un mes activos, eliminan el 82% del error que cometería quien solo conociera la tasa base, es decir, qué proporción de las preguntas se resuelve con un Sí.

Las famosas cifras de aciertos dicen menos de lo que parece, porque la mayoría de las preguntas se resuelve con un No. El desajuste que queda está en los extremos, donde lo improbable se vende un poco caro y lo casi seguro un poco barato, y equivale más o menos a lo que cuesta operar.

<div class="stats">
<div class="stat"><span class="stat-value">1,8</span><span class="stat-label">puntos separan en promedio el precio de lo que ocurrió, una semana antes del cierre</span></div>
<div class="stat"><span class="stat-value">77%</span><span class="stat-label">de aciertos logra quien contesta No a todas las preguntas</span></div>
<div class="stat"><span class="stat-value">−39%</span><span class="stat-label">rinden en promedio los contratos comprados entre 2 y 5 centavos</span></div>
</div>
</aside>

La última noche de octubre abrí Polymarket para mirar un solo número. Faltaban tres días para las elecciones de mitad de mandato en Estados Unidos, y en el mercado sobre qué partido controlaría el Senado se habían apostado ya 13,5 millones de dólares.

Un contrato que paga un dólar si los demócratas ganan el Senado costaba 71,5 centavos. En la Cámara de Representantes, a juicio del mercado, casi no había pelea: 94,5 centavos para los demócratas.

Una semana antes, una cifra como esa se había equivocado a la vista de todos. En vísperas de la segunda vuelta de las presidenciales de Brasil, el 25 de octubre, Polymarket y su competidor Kalshi le daban a Flávio Bolsonaro cerca de un 80% de probabilidades de vencer a Lula, y ganó Lula<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: CNBC (2026). Lula wins Brazil election despite prediction markets favoring Bolsonaro. 26 October 2026.">1</a>]</sup>. Semafor escribió aquellos días que los mercados de predicción se habían «estrellado en tres grandes elecciones»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Semafor (2026). Prediction markets flop on recent elections. 30 October 2026.">2</a>]</sup>.

Cuando usted lea esto, lo más probable es que ya se sepa en qué quedó el Senado. Yo escribo sin saberlo. Supongamos que lo conservan los republicanos. ¿Estaban mal los 71,5 centavos?

Y si lo pierden, ¿estaban bien? El resultado no basta para decir ni lo uno ni lo otro, y lo de Brasil tampoco demuestra que el 80% fuera un error.

Un pronóstico del 71,5% solo afirma algo sobre *muchas situaciones como esta*: que unas siete de cada diez acaban como apuntaba el mercado, y las otras tres, al revés.

Por eso ningún mercado, por famoso que sea, puede contestar él solo a la pregunta del título. Muchos juntos, sí. Descargué el registro de todos los mercados que Polymarket ha resuelto desde 2024, casi tres millones, tomé el historial de precios de unos 150 000 y comparé lo que decían los precios con lo que pasó después.

Aquí cuento qué salió: cuánto valen los precios como probabilidades y dónde se desvían siempre hacia el mismo lado, qué trampa esconde la manera más natural de agrupar los datos, qué callan los porcentajes de aciertos que repite la prensa y qué puede y qué no puede hacer un trader con todo ello.

## Qué es un precio de Polymarket y por qué debería ser una probabilidad
{: id="what-a-polymarket-price-is-and-why-it-should-be-a-probability"}

Polymarket vende contratos sobre lo que va a ocurrir. Un contrato «Sí» paga un dólar si el hecho ocurre y nada si no ocurre; un contrato «No», justo al revés.

Desde abril de 2026 ese dólar es pUSD, un token de la propia Polymarket respaldado por la criptomoneda estable USDC; antes era USDC a secas<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Polymarket (2026). pUSD. Documentation.">3</a>]</sup>. Un Sí y un No juntos pagan siempre un dólar exacto, así que sus precios también suman alrededor de un dólar.

Todos los mercados son binarios. Una pregunta con muchas respuestas, como quién ganará un premio, se convierte en una serie de mercados de Sí o No, uno por candidato.

Los contratos se negocian en un libro de órdenes, igual que en la bolsa. Los compradores anuncian cuánto pagarían y los vendedores, cuánto piden, y cuando los dos precios se encuentran hay trato.

El precio que enseña la página, ese número que la prensa llama «las probabilidades», es el punto medio entre la mejor oferta de compra y la mejor de venta. Si entre las dos hay más de diez centavos, aparece el de la última operación<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Polymarket (2026). Prices and the order book. Documentation.">4</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/anatomy-light.png" width="760" alt="El precio que se ve está a medio camino entre lo que ofrece un comprador y lo que pide un vendedor. El contrato sobre el Senado de Estados Unidos el 31 de octubre de 2026: el Sí, control demócrata, a 71,5 ¢ y el No a 28,5 ¢; juntos hacen un dólar. La mejor oferta de compra es de 71 ¢ y la mejor de venta, de 72 ¢. Un Sí comprado a 72 ¢ paga 1 dólar si ganan los demócratas, con una ganancia de 28 ¢, y nada si pierden, con una pérdida de 72 ¢. En promedio solo conviene si la probabilidad de un Senado demócrata supera el 72%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/anatomy-dark.png" width="760" alt="El precio que se ve está a medio camino entre lo que ofrece un comprador y lo que pide un vendedor. El contrato sobre el Senado de Estados Unidos el 31 de octubre de 2026: el Sí, control demócrata, a 71,5 ¢ y el No a 28,5 ¢; juntos hacen un dólar. La mejor oferta de compra es de 71 ¢ y la mejor de venta, de 72 ¢. Un Sí comprado a 72 ¢ paga 1 dólar si ganan los demócratas, con una ganancia de 28 ¢, y nada si pierden, con una pérdida de 72 ¢. En promedio solo conviene si la probabilidad de un Senado demócrata supera el 72%" loading="lazy">

¿Y por qué ese precio tendría que ser una probabilidad? Por una cuenta sencilla. Si usted cree que los demócratas ganarán el Senado con probabilidad $$q$$, un Sí comprado al precio $$p$$ le devolverá en promedio $$q \cdot 1 + (1 - q) \cdot 0 = q$$.

Comprará si $$q > p$$ y venderá si $$q < p$$. El precio se queda quieto cuando ya nadie con dinero quiere empujarlo, ni hacia arriba ni hacia abajo.

La cuenta tiene agujeros, y los economistas llevan veinte años haciendo el inventario. Para empezar, el precio es un arreglo entre muchos traders y puede no coincidir con lo que cree ninguno de ellos.

Si a cada trader un dólar de más le importa un poco menos que el anterior (los economistas lo llaman utilidad logarítmica), el precio coincide con lo que creen todos en promedio, y con otras preferencias razonables no se aleja mucho mientras esté entre unos 20 y 80 centavos<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Wolfers, J., &amp; Zitzewitz, E. (2006). Interpreting prediction market prices as probabilities. NBER Working Paper 12200.">5</a>]</sup>. Pero si el riesgo les da igual y cada cual cree una cosa, detrás de un precio de 75 centavos puede haber cualquier creencia media entre el 56 y el 94%<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Manski, C. F. (2006). Interpreting the predictions of prediction markets. Economics Letters, 91(3), 425–429.">6</a>]</sup>.

Además, el dinero atado a una apuesta hasta diciembre podría haber dado intereses. Desde marzo de 2026, en la mayoría de las categorías paga comisión el *taker*, el que acepta una orden que ya estaba puesta<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Polymarket (2026). Trading fees. Documentation.">7</a>]</sup>. Y el dólar solo llega si el mercado se resuelve como uno espera, por un procedimiento que también tiene sus fallos.

Solo los datos pueden decir si, a pesar de todo eso, el precio funciona como probabilidad, y a ellos se lo pregunto en el resto del artículo.

## Cómo se examina a un pronosticador
{: id="how-to-check-a-forecaster"}

### La calibración
{: id="calibration"}

Que no ocurra algo anunciado con un 70% no prueba que el pronóstico fuera malo. Pero quien dice 70% mil veces debería ver cumplidos unos setecientos de esos pronósticos. A esa propiedad se la llama *calibración*.

A los servicios meteorológicos se los examina así desde hace setenta años. Cuando un servicio calibrado anuncia un 30% de probabilidad de lluvia, acaba lloviendo más o menos el 30% de esos días.

La calibración se dibuja en un *diagrama de fiabilidad*. Se reparten los pronósticos en grupos según su valor (todos los que están entre el 60 y el 70%, por ejemplo) y de cada grupo se marca el pronóstico medio frente a la proporción de hechos que ocurrieron. Los puntos de un pronosticador calibrado caen sobre la diagonal.

Si alguna vez ha entrenado un clasificador y ha querido saber si podía fiarse de sus probabilidades, ya ha dibujado este diagrama. Las redes neuronales modernas tienen fama de salir en él demasiado seguras de sí mismas<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Guo, C., Pleiss, G., Sun, Y., &amp; Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML 2017.">8</a>]</sup>, y la manera de repartir los pronósticos en grupos es una pequeña ciencia aparte<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Dimitriadis, T., Gneiting, T., &amp; Jordan, A. I. (2021). Stable reliability diagrams for probabilistic classifiers. PNAS, 118(8), e2016191118.">9</a>]</sup>.

Con estar calibrado no basta. Un pronosticador que anuncie siempre la *tasa base*, la proporción de todos los hechos que acaban ocurriendo, tiene una calibración perfecta y no sirve para nada. En Polymarket gana el primero de los dos resultados en cerca del 34% de los mercados, así que quien le dé siempre un «34%» quedará impecable, porque se habrá cumplido, en efecto, el 34% de las veces.

Lo que aporta un buen pronosticador es la *resolución*, es decir, pronósticos que se apartan de la tasa base hacia donde deben, altos para lo que ocurre y bajos para lo que no.

### La puntuación de Brier
{: id="the-brier-score"}

La *puntuación de Brier* mide las dos cosas a la vez. Para $$N$$ pronósticos $$p_i$$ de hechos con desenlace $$y_i$$ (1 si ocurrió, 0 si no), es el error cuadrático medio

$$
\mathrm{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2 .
$$

Cuanto más baja, mejor. Un pronóstico del 70% saca $$0{,}3^2 = 0{,}09$$ si el hecho ocurre y $$0{,}7^2 = 0{,}49$$ si no ocurre. Quien dice siempre 50% saca $$0{,}25$$, y un vidente, cero. La puntuación original de Glenn Brier sumaba el error de los dos desenlaces e iba de 0 a 2, así que es el doble de esta<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1–3.">10</a>]</sup>.

La puntuación se descompone en una parte de calibración, llamada fiabilidad, otra de resolución y una tercera que depende de las preguntas, haga lo que haga el pronosticador. La *pericia* (*skill score*) toma como referencia la peor puntuación honrada, la de quien solo conoce la tasa base, y dice qué parte de ella se ha conseguido eliminar.

<details class="method" markdown="1">
<summary>Las tres partes de la puntuación de Brier</summary>

La descomposición es de Allan Murphy<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Murphy, A. H. (1973). A new vector partition of the probability score. Journal of Applied Meteorology, 12(4), 595–600.">11</a>]</sup>. Repartamos los pronósticos en grupos $$k$$, cada uno con una fracción $$n_k / N$$ del total, con un pronóstico medio $$\bar p_k$$ y una frecuencia observada $$\bar y_k$$, y sea $$\bar y$$ la tasa base de todo el conjunto:

$$
\mathrm{BS} \approx \underbrace{\sum_k \frac{n_k}{N} (\bar p_k - \bar y_k)^2}_{\text{fiabilidad}} \;-\; \underbrace{\sum_k \frac{n_k}{N} (\bar y_k - \bar y)^2}_{\text{resolución}} \;+\; \underbrace{\bar y (1 - \bar y)}_{\text{incertidumbre}} .
$$

La fiabilidad es el error de calibración, la distancia al cuadrado entre los puntos y la diagonal, y conviene que sea pequeña. La resolución indica cuánto se alejan de la tasa base los desenlaces de cada grupo, y conviene que sea grande. La incertidumbre viene dada por las preguntas y coincide con la puntuación de quien solo conoce la tasa base. La pericia, $$1 - \mathrm{BS} / \bar y(1 - \bar y)$$, dice qué parte de esa puntuación consigue eliminar un pronosticador.
</details>

### Tres pronosticadores ante los mismos mercados
{: id="three-forecasters-on-the-same-markets"}

Veámoslo con datos reales. En los tres gráficos siguientes, tres pronosticadores opinan sobre los mismos 18 157 mercados una semana antes del cierre. El primero es la propia Polymarket, con sus precios.

El segundo es una copia atrevida, que duplica el logit de cada precio (el logaritmo del cociente entre la probabilidad de que algo ocurra y la de que no), de modo que un 70% pasa a 84% y un 30% a 16%. El tercero es una copia tímida, que reduce el logit a la mitad y deja el 70% en 60%. El cuadrado gris representa a quien solo conoce la tasa base.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/forecasters-light.png" width="760" alt="La puntuación empeora si los precios se exageran y también si se suavizan. Tres diagramas de fiabilidad de los mismos mercados una semana antes del cierre. Los precios de Polymarket quedan cerca de la diagonal, con una puntuación de Brier de 0,079. La copia atrevida, con el logit duplicado, se aparta de ella, con 0,084; la tímida, con el logit a la mitad, se tuerce hacia el otro lado, con 0,089. Quien dice siempre la tasa base, 25%, es un solo punto sobre la diagonal, con 0,186" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/forecasters-dark.png" width="760" alt="La puntuación empeora si los precios se exageran y también si se suavizan. Tres diagramas de fiabilidad de los mismos mercados una semana antes del cierre. Los precios de Polymarket quedan cerca de la diagonal, con una puntuación de Brier de 0,079. La copia atrevida, con el logit duplicado, se aparta de ella, con 0,084; la tímida, con el logit a la mitad, se tuerce hacia el otro lado, con 0,089. Quien dice siempre la tasa base, 25%, es un solo punto sobre la diagonal, con 0,186" loading="lazy">

Los precios del mercado sacan 0,079. Las dos copias quedan peor, con 0,084 la atrevida y 0,089 la tímida, y fallan de maneras opuestas.

Los puntos de la atrevida están por encima de la diagonal a la izquierda y por debajo a la derecha. Cuando dice 5%, el hecho ocurre más a menudo, porque partió de un pronóstico prudente y le infló la seguridad.

La tímida se tuerce al revés. Ninguna de las dos sabe nada que el mercado no supiera, y a eso iba el ejercicio: a un pronosticador calibrado cualquier deformación, en un sentido o en el otro, solo le empeora la puntuación.

Quien solo conoce la tasa base dice 25% de todo, porque esa es la proporción de estos mercados que se resolvió con un Sí, y saca 0,186, más del doble de error que el mercado.

## Una sola elección no demuestra nada
{: id="why-one-election-proves-nothing"}

El caso que siempre se cita como prueba son las presidenciales estadounidenses de 2024. La víspera, la victoria de Trump costaba en Polymarket 59 centavos, mientras que el modelo final de 538, el sitio de pronósticos electorales, le daba a Kamala Harris 50 posibilidades de 100<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: 538 (2024). 538&#x27;s final forecasts for the 2024 presidential election. Republished by 6abc, 5 November 2024.">12</a>]</sup>. Trump ganó en los siete estados en disputa.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/election-light.png" width="760" alt="La víspera de las elecciones, Polymarket le daba a Trump un 59%. El precio de la victoria de Donald Trump en las presidenciales de Estados Unidos a lo largo de 2024: cerca de 50 centavos en primavera, sube tras el primer debate, baja casi hasta el empate cuando Biden se retira y entra Harris, y vuelve a subir en octubre; se negociaron 1530 millones de dólares" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/election-dark.png" width="760" alt="La víspera de las elecciones, Polymarket le daba a Trump un 59%. El precio de la victoria de Donald Trump en las presidenciales de Estados Unidos a lo largo de 2024: cerca de 50 centavos en primavera, sube tras el primer debate, baja casi hasta el empate cuando Biden se retira y entra Harris, y vuelve a subir en octubre; se negociaron 1530 millones de dólares" loading="lazy">

El trader más famoso de aquel año, un francés al que la prensa llamaba Théo, había apostado por Trump más de 30 millones de dólares repartidos en varias cuentas.

Al *Wall Street Journal* le aseguró que no tenía «absolutamente ninguna intención política»<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: The Wall Street Journal (2024). The Trump betting whale speaks out: &quot;I have absolutely no political agenda&quot;. Republished by To Vima, 1 November 2024.">13</a>]</sup>, y después se supo que había encargado sus propias encuestas, en las que a la gente se le preguntaba a quién iban a votar sus vecinos<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: CBS News (2025). French whale made over &amp;#36;80 million on Polymarket betting on Trump&#x27;s election win. 60 Minutes, 30 November 2025.">14</a>]</sup>. Acertó, y ganó decenas de millones de dólares.

Haga la cuenta de cuánto demuestra eso. Quien le dio un 59% al ganador saca en esas elecciones $$0{,}41^2 \approx 0{,}17$$; quien le dio un 50% saca $$0{,}25$$.

Si una moneda cae cara el 59% de las veces, un solo lanzamiento no dice casi nada de ella. Por la misma cuenta, lo que pasó en Brasil hace una semana tampoco dice casi nada en el sentido contrario. Con un único resultado no se distingue al buen pronosticador del que tuvo suerte.

Con miles, sí.

## Qué mercados pronostican de verdad
{: id="three-million-markets-and-which-of-them-are-forecasts"}

Polymarket publica todo lo que hace falta para examinarla. Su API Gamma enumera cada evento y cada mercado, con la pregunta, las etiquetas, los dólares negociados y el desenlace; la del libro de órdenes devuelve el historial de precios de cada contrato.

Tomé todos los eventos cerrados entre 2024 y finales de octubre de 2026 con al menos 1000 dólares negociados. Salieron 2 959 534 mercados resueltos limpiamente a favor de uno de sus dos resultados. (De antes de 2024 la API solo guarda unos miles de mercados, y no los cuento.)

Cerca del 0,4% de los mercados con más de 10 000 dólares negociados se resolvió en 50-50, que es lo que decide la plataforma cuando la pregunta resulta ambigua. Esos los aparté.

### En qué se ha convertido Polymarket
{: id="what-polymarket-has-become"}

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/population-light.png" width="760" alt="En 2026 se cerraron en Polymarket catorce veces más mercados que en 2025, sobre todo de deportes. Mercados resueltos por año de cierre y tema, en barras apiladas: 12 964 en 2024, 193 734 en 2025 y 2 752 836 en 2026. En el 34% de todos ellos ganó el primero de los dos resultados" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/population-dark.png" width="760" alt="En 2026 se cerraron en Polymarket catorce veces más mercados que en 2025, sobre todo de deportes. Mercados resueltos por año de cierre y tema, en barras apiladas: 12 964 en 2024, 193 734 en 2025 y 2 752 836 en 2026. En el 34% de todos ellos ganó el primero de los dos resultados" loading="lazy">

Hoy Polymarket es, sobre todo, una casa de apuestas deportivas. Un solo partido de fútbol puede traer una docena de mercados (el ganador, el hándicap, el total de goles), y los deportes suman el 73% de los mercados cerrados en 2026.

Eso explica también el 34% de «Sí» que aparece en el gráfico. Ahí «Sí» quiere decir el primero de los dos resultados, y casi dos tercios de los mercados preguntan cuál de dos equipos va a ganar, si habrá muchos goles o pocos, si el bitcoin subirá o bajará. Donde de verdad se responde Sí o No, el Sí gana solo el 23% de las veces.

Les siguen, con el 11%, los mercados cortos de criptomonedas, que preguntan si el bitcoin estará más alto al cabo de quince minutos, una hora o un día, y, con el 6%, las preguntas de ciencia y clima. La política, de la que tratan casi todos los artículos sobre mercados de predicción, se queda en el 2%.

Bajar el historial de precios de tres millones de mercados era demasiado, así que saqué una muestra de unos 150 000. La manera de sacarla acabó pesando más que cualquier otra decisión de este estudio.

En el sorteo, los mercados grandes tenían más posibilidades de salir que los pequeños, y cada cifra conjunta está ponderada para que represente a toda la población. <a class="arrow-link" href="#the-volume-trap-why-big-markets-seem-to-underprice-longshots">Más adelante</a> se ve qué sale mal cuando eso se olvida.

<details class="method" markdown="1">
<summary>Cómo se sortearon y se ponderaron los mercados</summary>

Hice dos sorteos independientes. El primero toma una parte de los mercados de cada tema, sin mirar el tamaño: el 1,7% de los de deportes, el 11% de los de política, el 16% de economía, el 20% de cultura, el 5,5% de criptomonedas y el 3,5% de ciencia y clima.

El segundo toma todos los mercados con más de 100 000 dólares negociados (en deportes, los de más de un millón) y una parte de los más pequeños, a partir de 10 000. Entre los dos suman 153 602 mercados de 80 320 eventos.

De cada mercado se sabe qué probabilidad tenía de salir en el sorteo, y al juntarlos cada uno pesa en proporción inversa a ella. Así las cifras conjuntas describen todos los mercados resueltos y no solo mi muestra; los estadísticos lo llaman *estimador de Horvitz-Thompson*<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Horvitz, D. G., &amp; Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. Journal of the American Statistical Association, 47(260), 663–685.">15</a>]</sup>.

Dar ventaja a los mercados grandes en el sorteo es inofensivo mientras los pesos lo compensen. Dejar mercados fuera, o agruparlos por tamaño, ya no lo es. La incertidumbre sale de un bootstrap que vuelve a sortear eventos enteros, porque los veinte candidatos de unas mismas elecciones no son veinte preguntas independientes.

Las listas de mercados vienen de la API Gamma (`events/keyset`), los precios, de la API del libro de órdenes (`prices-history`, con una serie horaria de las dos últimas semanas de cada mercado y otra cada 12 horas de toda su vida), y las operaciones, de la API de datos (`trades`).
</details>

### Qué cuenta como pronóstico
{: id="what-counts-as-a-forecast"}

El pronóstico que evalúo es el precio del primer resultado de un mercado (el Sí, cuando es de Sí o No) cierto tiempo antes del cierre. Casi siempre es una semana, y cuando comparo plazos, también un día, un mes o tres meses.

El mercado cierra cuando ya se conoce el desenlace, por lo común unas horas después del partido o un día o dos después de las elecciones, de modo que una semana antes del cierre el hecho todavía no ha ocurrido.

Un mercado cuenta como pronóstico solo si en la semana anterior se negociaron en él al menos 1000 dólares. El requisito pesa más de lo que parece. La mayoría de los mercados de Polymarket nace, apenas se mueve y se resuelve, y su historial de precios es el centro de un libro de órdenes casi vacío.

Uno de los de mi muestra preguntaba si en un partido de la Bundesliga habría cinco goles o más, y una semana antes estaba a 48 centavos. La mayoría de los partidos termina con menos goles, este también, y en toda su vida el mercado movió 134 dólares. Nadie estaba anunciando una lluvia de goles.

Para que aparezca un 48 bastan una oferta de compra a un centavo y otra de venta a 95. El filtro solo mira lo que ya se sabía en aquel momento, las operaciones de esa semana, que tomé de la API pública de Polymarket.

## A una semana del cierre, los precios fallan por 1,8 puntos
{: id="calibration-a-week-out-prices-are-off-by-18-points"}

Este es el resultado principal.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/calibration-light.png" width="760" alt="Los precios de Polymarket una semana antes del cierre se pegan a la diagonal. Diagrama de fiabilidad con los mercados agrupados por precio, frente a la proporción que se resolvió con un Sí: a precio de 1%, ocurrió el 0%; 3%, 2%; 7%, 9%; 14%, 15%; 25%, 28%; 35%, 36%; 45%, 46%; 55%, 60%; 65%, 70%; 75%, 82%; 85%, 89%; 93%, 92%; 97%, 99%; 99%, 100%. Al lado, un histograma de esos precios" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/calibration-dark.png" width="760" alt="Los precios de Polymarket una semana antes del cierre se pegan a la diagonal. Diagrama de fiabilidad con los mercados agrupados por precio, frente a la proporción que se resolvió con un Sí: a precio de 1%, ocurrió el 0%; 3%, 2%; 7%, 9%; 14%, 15%; 25%, 28%; 35%, 36%; 45%, 46%; 55%, 60%; 65%, 70%; 75%, 82%; 85%, 89%; 93%, 92%; 97%, 99%; 99%, 100%. Al lado, un histograma de esos precios" loading="lazy">

Los puntos quedan cerca de la diagonal. De los 18 157 mercados con negociación real una semana antes del cierre, los que costaban alrededor de 25 centavos se resolvieron con un Sí el 28% de las veces, y los de alrededor de 75, el 82%.

La distancia media entre precio y frecuencia es de 1,8 puntos porcentuales, y en la puntuación de Brier la parte de fiabilidad vale 0,001, cien veces menos que la de resolución, 0,108. Cualquier servicio meteorológico lo firmaría.

<p class="takeaway" markdown="1">Cuando un mercado líquido diga 70%, lea «alrededor del 70%» y recuerde que eso significa fallar tres veces de cada diez.</p>

Las desviaciones son pequeñas, pero no caen al azar. Entre 55 y 85 centavos los hechos ocurrieron un poco más de lo que decía el precio (el 60% de los mercados a 55 centavos, el 82% de los de 75), mientras que los contratos de 2 a 5 centavos ganaron menos, el 2,3% de las veces a un precio de 3,2. Los precios están algo apretados hacia el centro, con los favoritos un poco baratos y lo improbable un poco caro.

Es el patrón que la teoría económica espera de unos traders aficionados a las apuestas improbables o reacios a inmovilizar el dinero, y también el que encontró una tesis de grado de Princeton en 188 509 mercados de Polymarket<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Walker, A. (2026). The price is (almost) right: a calibration analysis of Polymarket pricing data. Senior thesis, Princeton University.">16</a>]</sup>.

El panel derecho enseña algo igual de importante, cómo se reparten los pronósticos. Casi la mitad de estos mercados costaba menos de 5 centavos una semana antes del cierre.

En Polymarket la mayoría de las preguntas son del tipo «¿ocurrirá exactamente esto?», las más de las veces no ocurre, y el mercado lo sabe. Buena parte de cualquier porcentaje de aciertos que llegue a un titular está hecha de esos pronósticos seguros, correctos y aburridos.

## Un rival que siempre dice que no
{: id="accuracy-against-a-forecaster-who-always-says-no"}

Polymarket tiene una página dedicada a presumir de sus aciertos: un 98,7% cuatro horas antes de la resolución y un 90,3% un mes antes<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: Polymarket (2026). How accurate is Polymarket? Accessed 31 October 2026.">17</a>]</sup>. Allí un acierto es un mercado en el que ganó el resultado que iba en cabeza.

Parece difícil de superar. La misma página cuenta que el 78,3% de sus mercados se resuelve con un No, y explica por qué: «Por lo general hay más maneras de que algo no ocurra que de que ocurra de una forma precisa».

Así que quien conteste «No» a todas las preguntas, sin leerlas, acierta el 78% en la muestra de la propia Polymarket. En la mitad izquierda del gráfico siguiente se ve cómo queda la comparación en la mía.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/accuracy-light.png" width="760" alt="Contestar siempre «No» ya da un 77% de aciertos. Los mismos 5420 mercados un mes, una semana y un día antes del cierre. A la izquierda, en qué proporción ganó el lado que costaba más de 50 centavos, frente a los aciertos de quien siempre dice No: 1 mes antes, 87% contra 77%; 1 semana antes, 93% contra 77%; 1 día antes, 96% contra 77%. A la derecha, la pericia de Brier respecto a la tasa base: 1 mes, 48% en todos y 40% en los que costaban de 2 a 98 centavos; 1 semana, 70% y 54%; 1 día, 82% y 57%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/accuracy-dark.png" width="760" alt="Contestar siempre «No» ya da un 77% de aciertos. Los mismos 5420 mercados un mes, una semana y un día antes del cierre. A la izquierda, en qué proporción ganó el lado que costaba más de 50 centavos, frente a los aciertos de quien siempre dice No: 1 mes antes, 87% contra 77%; 1 semana antes, 93% contra 77%; 1 día antes, 96% contra 77%. A la derecha, la pericia de Brier respecto a la tasa base: 1 mes, 48% en todos y 40% en los que costaban de 2 a 98 centavos; 1 semana, 70% y 54%; 1 día, 82% y 57%" loading="lazy">

El gráfico usa los 5420 mercados que tenían negociación real un mes, una semana y un día antes del cierre, para que en todos los plazos se evalúen las mismas preguntas.

El favorito ganó en el 87% de ellos un mes antes, en el 93% una semana antes y en el 96% un día antes. Quien dice No a todo acierta el 77% en cualquier plazo, porque solo el 23% de estos mercados se resolvió con un Sí.

Lo honrado es comparar la pericia. A un mes del cierre el mercado elimina el 48% de la puntuación de Brier que saca la tasa base; a una semana, el 70%, y a un día, el 82%. En las preguntas que entonces seguían en duda, con precios entre 2 y 98 centavos, elimina el 40, el 54 y el 57%.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El porcentaje de aciertos favorece a cualquiera cuyas preguntas acaben casi siempre igual. Pregunte por la pericia, es decir, por la parte del error de la tasa base que ha desaparecido. En estos mercados de Polymarket es el 70% una semana antes del cierre, y el 54% en las preguntas que seguían en duda.
</div>

Son los números que conviene tener en la cabeza la próxima vez que alguien, una plataforma o un comentarista, presuma de acertar el 90%.

## El pronóstico se afina al acercarse el cierre
{: id="how-the-forecast-sharpens-as-the-close-approaches"}

La información llega poco a poco, y en la puntuación de Brier de los mercados que duraron al menos dos meses se ve a qué ritmo.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/convergence-light.png" width="760" alt="Cuanto más cerca está el cierre, menos se equivoca el precio. Puntuación de Brier de 3492 mercados, abiertos todos al menos 60 días, según los días que faltan para el cierre: 0,084 a 60 días, 0,056 a 30, 0,033 a 7 y 0,021 a medio día, contra 0,150 de quien dice siempre la tasa base. Los que cuestan menos de 1 centavo o más de 99 pasan del 26 al 75%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/convergence-dark.png" width="760" alt="Cuanto más cerca está el cierre, menos se equivoca el precio. Puntuación de Brier de 3492 mercados, abiertos todos al menos 60 días, según los días que faltan para el cierre: 0,084 a 60 días, 0,056 a 30, 0,033 a 7 y 0,021 a medio día, contra 0,150 de quien dice siempre la tasa base. Los que cuestan menos de 1 centavo o más de 99 pasan del 26 al 75%" loading="lazy">

Son 3492 mercados, y todos se negociaban un mes antes del final. A sesenta días del cierre ya sacan 0,084, muy por debajo del 0,150 de la tasa base.

Desde ahí la puntuación baja sin tropiezos, a 0,056 cuando falta un mes y a 0,033 cuando falta una semana, y baja otro escalón en los últimos días, cuando ocurre lo que tenía fecha (una votación, un partido, la publicación de un dato).

El panel inferior cuenta los mercados que ya están en los extremos, por debajo de un centavo o por encima de 99: una cuarta parte a sesenta días, más de la mitad a una semana, tres cuartas partes al final. Un mercado a 99,5 centavos ya no pronostica nada. Es un recibo pendiente de cobro.

## La trampa del volumen
{: id="the-volume-trap-why-big-markets-seem-to-underprice-longshots"}

La pregunta siguiente es inevitable: ¿pronostican mejor los mercados grandes que los pequeños? Y la manera evidente de averiguarlo es agruparlos por los dólares negociados. Así lo hace la página de aciertos de Polymarket. Es una trampa, y la primera en caer fui yo.

Mi primera muestra tomó todos los mercados con más de 100 000 dólares negociados y una parte de los que estaban entre 10 000 y 100 000, que es lo primero que se le ocurre a cualquiera para quitar de en medio los mercados muertos.

En aquella muestra, los contratos que una semana antes del cierre costaban entre 10 y 20 centavos rindieron un 25% en promedio, y cuanto mayor era el mercado, más ganaba lo improbable.

Parecía desmentir todo lo que se ha escrito sobre los hipódromos y ser, de paso, una estrategia de trading de una sola línea. En el gráfico están los contratos improbables de la otra muestra, la sorteada por temas.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/trap-light.png" width="760" alt="Los mismos contratos improbables, agrupados de dos maneras, cuentan historias distintas. Contratos que costaban de 2 a 20 centavos una semana antes del cierre; la barra es la frecuencia con que ganaron dividida entre su precio. Por volumen total del mercado: menos de 1000 dólares, 0,49; de 1000 a 10 000, 0,60; de 10 000 a 100 000, 1,13; de 100 000 a 1 millón, 1,34; de 1 a 10 millones, 2,14. Por lo negociado en la semana anterior: menos de 100 dólares, 0,72; de 100 a 1000, 0,87; de 1000 a 10 000, 0,96; de 10 000 a 100 000, 0,81" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/trap-dark.png" width="760" alt="Los mismos contratos improbables, agrupados de dos maneras, cuentan historias distintas. Contratos que costaban de 2 a 20 centavos una semana antes del cierre; la barra es la frecuencia con que ganaron dividida entre su precio. Por volumen total del mercado: menos de 1000 dólares, 0,49; de 1000 a 10 000, 0,60; de 10 000 a 100 000, 1,13; de 100 000 a 1 millón, 1,34; de 1 a 10 millones, 2,14. Por lo negociado en la semana anterior: menos de 100 dólares, 0,72; de 100 a 1000, 0,87; de 1000 a 10 000, 0,96; de 10 000 a 100 000, 0,81" loading="lazy">

A la izquierda están agrupados por los dólares que movió el mercado en toda su vida. En los mercados de menos de 1000 dólares, los contratos de 2 a 20 centavos ganaron más o menos la mitad de las veces que prometía su precio (una razón de 0,49), y en los de 1 a 10 millones, el doble (2,14).

A la derecha están los mismos contratos, agrupados por los dólares negociados en la semana anterior al pronóstico, y no se ve *nada parecido*: 0,72 en los mercados con menos movimiento, 0,87 y 0,96 cuando hay más, y 0,81 en el último grupo, que reúne solo 133 contratos y tiene un intervalo enorme. A los favoritos les pasa lo mismo, en espejo. Por volumen total bajan de 1,05 a 0,88; por la semana anterior, apenas se mueven de 1,0.

Lo de la izquierda es un espejismo, y para entenderlo basta con mirar qué entra en la cuenta. El volumen total de un mercado incluye todo lo que se negoció después del pronóstico, y nada pone a la gente a negociar como una sorpresa.

Cuando un candidato de 10 centavos empieza a ganar, el mercado se llena de compradores, de vendedores, de quienes se cubren y de curiosos, y el volumen se dispara. Cuando gana el favorito, como estaba previsto, el mercado sigue pequeño y tranquilo.

<p class="flow"><span>empieza a ganar lo improbable</span><span>todos lo negocian</span><span>crece el volumen</span><span>«los mercados grandes venden barato lo improbable»</span></p>

Así que quien ordena los mercados por volumen total los está ordenando, sin darse cuenta, según haya ocurrido o no lo improbable. En estadística esto se llama *selección por una consecuencia del desenlace*, y es pariente del vistazo al futuro que estropea tantas pruebas con datos históricos, del que hablé en el artículo sobre los [bots de trading con IA](/blog/2026/ai-crypto-trading/). La página de aciertos de Polymarket desglosa sus puntuaciones de Brier por volumen exactamente así.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

No filtre, agrupe ni pondere nunca los mercados por su volumen total, ni por ninguna otra cosa que se cuente después del pronóstico. Use lo que ya se sabía cuando se fijó el precio: los dólares negociados la semana anterior, el libro de órdenes de aquel momento, el tema.
</div>

El panel que vale es el derecho, porque *cuando se hace el pronóstico, la semana anterior ya ha terminado*. Y además enseña algo útil.

En los mercados con poco movimiento lo improbable se vende caro, y con más negociación el precio se acerca al justo, al menos hasta el último grupo, demasiado pequeño para opinar. Por eso en el resto del artículo, como ya hice con la calibración, me quedo con los mercados que movieron al menos 1000 dólares en la semana anterior y no los agrupo nunca por volumen total.

## Lo improbable pierde y los favoritos ganan un poco
{: id="longshots-lose-favourites-earn-a-little"}

La calibración es un promedio, y los promedios tapan los extremos, que es donde los traders ganan o pierden dinero. Los economistas saben desde hace setenta años dónde mirar. En el hipódromo los apostadores pagan de más por los caballos improbables y de menos por los favoritos<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Griffith, R. M. (1949). Odds adjustments by American horse-race bettors. American Journal of Psychology, 62(2), 290–294.">18</a>]</sup>.

Un estudio de más de seis millones de participaciones en carreras de Estados Unidos (cada caballo en cada carrera cuenta como una) le puso cifras a ese sesgo. Apostar a los caballos que pagaban 100 a 1 o más costaba cerca del 61% de lo jugado, y apostar siempre al favorito, solo el 5,5%<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Snowberg, E., &amp; Wolfers, J. (2010). Explaining the favorite–long shot bias: is it risk-love or misperceptions? Journal of Political Economy, 118(4), 723–746.">19</a>]</sup>. En Kalshi, los contratos comprados por menos de 10 centavos perdieron más del 60% del dinero que se puso en ellos<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Bürgi, C., Deng, W., &amp; Whelan, K. (2026). Makers and takers: the economics of the Kalshi prediction market. GWU Center for Economic Research Working Paper 2026-001.">20</a>]</sup>.

Para buscarlo en Polymarket traté los dos lados de cada mercado como contratos, un Sí al precio $$p$$ y un No a $$1 - p$$. Un contrato comprado al precio $$p$$ que paga $$y \in \{0, 1\}$$ rinde $$y / p - 1$$ sobre lo apostado. Si los precios fueran probabilidades exactas, el rendimiento medio sería cero en todas las franjas de precio.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/returns-light.png" width="760" alt="Los contratos de 2 a 5 centavos pierden más que ningún otro y los favoritos apenas se mueven de cero. Rendimiento medio de un contrato comprado una semana antes del cierre, por franja de precio: 0,5–2 ¢, −22,5%; 2–5 ¢, −38,8%; 5–10 ¢, +19,4%; 10–20 ¢, −2,5%; 80–90 ¢, +0,0%; 90–95 ¢, −1,4%; 95–98 ¢, +1,1%; 98–99,5 ¢, +0,3%. Las franjas centrales, que no están dibujadas, van de −4,1 a +3,3%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/returns-dark.png" width="760" alt="Los contratos de 2 a 5 centavos pierden más que ningún otro y los favoritos apenas se mueven de cero. Rendimiento medio de un contrato comprado una semana antes del cierre, por franja de precio: 0,5–2 ¢, −22,5%; 2–5 ¢, −38,8%; 5–10 ¢, +19,4%; 10–20 ¢, −2,5%; 80–90 ¢, +0,0%; 90–95 ¢, −1,4%; 95–98 ¢, +1,1%; 98–99,5 ¢, +0,3%. Las franjas centrales, que no están dibujadas, van de −4,1 a +3,3%" loading="lazy">

El sesgo existe, y vive en los extremos. Los contratos que costaban entre 2 y 5 centavos una semana antes del cierre ganaron el 2,1% de las veces a un precio medio de 3,2 centavos, así que quien los compró perdió en promedio el 39% de lo apostado, con un intervalo del 95% que va de −53 a −22%.

La franja más barata, la de menos de 2 centavos, perdió el 22%, con un intervalo tan ancho que incluye el cero.

En la otra punta, los contratos de 95 a 98 centavos ganaron el 97,8% de las veces y rindieron un 1,15% en la semana, y los de 98 a 99,5 rindieron un 0,35%; los dos intervalos quedan por encima de cero. Entre 5 y 95 centavos los promedios no se distinguen de cero.

<p class="takeaway" markdown="1">Los contratos improbables, los de menos de 5 centavos, pierden entre una cuarta parte y dos quintas partes de lo apostado. Los favoritos de más de 95 ganan a la semana entre un tercio de punto y poco más de un punto, antes de costos.</p>

<details class="method" markdown="1">
<summary>Cómo se cuentan los rendimientos y por qué importan los pesos</summary>

En esta clase de resultados importa mucho cuánto pesa cada contrato. Un estudio de 588 millones de operaciones en Polymarket halló que las compras por debajo de 10 centavos perdían 19,3 centavos por dólar si se ponderaban por el dinero negociado, 6,3 si cada contrato contaba una vez, y que ganaban 4,1 si antes se agrupaban por evento los contratos emparentados<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Cardozo, M., &amp; Rivero-Wildemauwe, J. I. (2026). The favorite-longshot bias in prediction markets: evidence from Polymarket. arXiv:2609.12878.">21</a>]</sup>.

Mis números cuentan cada mercado una vez, ponderado para representar a toda la población, y la incertidumbre sale de volver a sortear eventos enteros.

El rendimiento es el de un contrato que se compra en el punto medio una semana antes del cierre y se conserva hasta el final, promediado en cada franja de precio con esos pesos; para el intervalo se sortean de nuevo los eventos 400 veces.
</details>

Un favorito a 97 centavos que deja un centavo por dólar en una semana suena a dinero regalado, y no lo es. Las barras están calculadas con el punto medio, y a ese precio no compra nadie.

El favorito falla rara vez, pero cuando falla se pierde todo. Y las resoluciones en 50-50, que dejé fuera, le costarían al comprador la mitad de lo apostado; son cerca del 0,4% de los mercados y se comen hasta 0,2 puntos de ese rendimiento.

## Lo que se llevan el diferencial y las comisiones
{: id="what-the-spread-and-the-fees-take"}

El precio que se ve es el centro del libro de órdenes, pero quien compra paga lo que pide el vendedor. La última noche de octubre anoté las mejores ofertas de compra y de venta de los 124 068 mercados abiertos. En 57 468 había órdenes de los dos lados, separadas por veinte centavos como mucho, y en esos medí, en porcentaje, el recargo sobre el punto medio que paga quien compra al precio del vendedor.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/spread-light.png" width="760" alt="Cuanto más barato es el contrato, más cara sale su compra. Mediana de lo que se paga de más al comprar al precio del vendedor, en porcentaje del punto medio, por precio del contrato: 0,5–2 ¢, 66,7%; 2–5 ¢, 66,1%; 5–10 ¢, 29,4%; 10–20 ¢, 13,0%; 20–30 ¢, 6,7%; 30–40 ¢, 4,8%; 40–50 ¢, 2,5%; 50–60 ¢, 2,0%; 60–70 ¢, 2,4%; 70–80 ¢, 2,1%; 80–90 ¢, 2,3%; 90–95 ¢, 2,2%; 95–98 ¢, 2,1%; 98–99,5 ¢, 0,6%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/spread-dark.png" width="760" alt="Cuanto más barato es el contrato, más cara sale su compra. Mediana de lo que se paga de más al comprar al precio del vendedor, en porcentaje del punto medio, por precio del contrato: 0,5–2 ¢, 66,7%; 2–5 ¢, 66,1%; 5–10 ¢, 29,4%; 10–20 ¢, 13,0%; 20–30 ¢, 6,7%; 30–40 ¢, 4,8%; 40–50 ¢, 2,5%; 50–60 ¢, 2,0%; 60–70 ¢, 2,4%; 70–80 ¢, 2,1%; 80–90 ¢, 2,3%; 90–95 ¢, 2,2%; 95–98 ¢, 2,1%; 98–99,5 ¢, 0,6%" loading="lazy">

Entre 40 y 95 centavos la mediana de ese recargo ronda el 2%. Por debajo de 20 se desboca: un 13% en los contratos de 10 a 20 centavos, un 29% en los de 5 a 10 y cerca de dos tercios del precio por debajo de 5.

Un contrato de dos centavos, con una oferta de compra a uno y una de venta a tres, cuesta un centavo entero más que su punto medio, y ese centavo es la mitad de lo que vale sobre el papel. Los contratos casi seguros, de más de 98 centavos, se compran, en cambio, con un recargo de apenas el 0,6%.

Al diferencial se le suma la comisión. Desde el 30 de marzo de 2026, en la mayoría de las categorías el *taker* paga por contrato $$r \cdot p(1 - p)$$, donde $$p$$ es el precio y la tasa $$r$$ vale 0,04 en política, 0,05 en deportes y casi todo lo demás y 0,07 en criptomonedas. El *maker*, que es quien pone la orden y espera, no paga nada, y los mercados de geopolítica son gratis para todos<sup class="cite">[<a href="#ref-7" id="cite-22" data-ref="7" aria-label="Referencia 7: Polymarket (2026). Trading fees. Documentation.">7</a>]</sup>.

Sobre el dinero que se pone, la comisión es $$r(1 - p)$$, alrededor del 5% en un contrato deportivo de 5 centavos y un cuarto de punto en uno de 95.

El día que miré, muchos de los mercados más activos tenían la comisión desactivada, así que la tasa hay que comprobarla mercado por mercado.

Quien compra algo improbable al precio del vendedor ya ha entregado, sin contar la comisión, entre una décima parte y dos quintas partes de lo apostado, antes de que ocurra nada.

Quien compra un favorito entrega un par de puntos, más que toda la ventaja que se veía en el gráfico de los rendimientos. Descontada la mitad del diferencial, la franja de 95–98 centavos pasa de +1,15 a −0,9% a la semana, y la de 98–99,5, de +0,35 a −0,3%. En aquel gráfico lo marcan los rombos.

<div class="callout" markdown="1">
<p class="callout-label">Para traders</p>

Lo que pierde lo improbable y lo que ganan los favoritos es real, pero equivale más o menos a lo que cuesta ir a buscarlo, y por eso sigue ahí. Vender lo improbable y comprar lo casi seguro solo le conviene a quien pone órdenes limitadas y deja que el diferencial lo paguen otros.
</div>

## La política es el tema mejor calibrado
{: id="topics-politics-is-calibrated-best"}

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/topics-light.png" width="760" alt="La política tiene el menor error de calibración, y la ciencia, la mayor pericia. Pericia de Brier y error de calibración una semana antes del cierre, por tema: política y mundo, pericia 58%, error 1,9 puntos; deportes, 53%, 4,4 puntos; criptomonedas, precios y eventos, 54%, 3,9 puntos; economía y mercados, 60%, 3,3 puntos; cultura y medios, 59%, 2,3 puntos; ciencia, tecnología y clima, 70%, 4,1 puntos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/topics-dark.png" width="760" alt="La política tiene el menor error de calibración, y la ciencia, la mayor pericia. Pericia de Brier y error de calibración una semana antes del cierre, por tema: política y mundo, pericia 58%, error 1,9 puntos; deportes, 53%, 4,4 puntos; criptomonedas, precios y eventos, 54%, 3,9 puntos; economía y mercados, 60%, 3,3 puntos; cultura y medios, 59%, 2,3 puntos; ciencia, tecnología y clima, 70%, 4,1 puntos" loading="lazy">

A una semana del cierre, los mercados con negociación real aportan algo en todos los temas. En deportes y criptomonedas eliminan alrededor del 53% del error de la tasa base, y en ciencia y clima, el 70%.

La política, que con 8929 mercados es el grupo más numeroso, es también el mejor calibrado, con una distancia media de 1,9 puntos. Las mayores son las de deportes y ciencia, 4,4 y 4,1, y de cerca las siguen las criptomonedas con 3,9. Aquí «deportes» quiere decir los mercados que se negociaban una semana antes del cierre, casi siempre apuestas a toda la temporada (quién ganará la liga, a quién le darán el premio), porque los partidos sueltos solo se ofrecen unos días antes de jugarse.

### En las criptomonedas todo se decide a la vez
{: id="crypto-markets-resolve-together"}

Las criptomonedas merecen un gráfico propio, porque sus errores tienen una causa que nada tiene que ver con el buen juicio de los traders.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/crypto-light.png" width="760" alt="Cuando el bitcoin sube suelen ganar las apuestas al alza, y cuando baja suelen perder. Dos paneles por meses. Arriba, en los mercados de precios de criptomonedas que costaban de 30 a 70 centavos una semana antes del cierre, en qué proporción ganó la apuesta a que el precio subiría, frente a lo que costaba en promedio. Abajo, el rendimiento del bitcoin ese mes. 2024-12: 29% de 17, bitcoin −3%; 2025-01: 58% de 12, +9%; 2025-02: 39% de 18, −18%; 2025-03: 31% de 16, −2%; 2025-04: 67% de 12, +14%; 2025-05: 73% de 15, +11%; 2025-06: 40% de 10, +2%; 2025-07: 75% de 16, +8%; 2025-09: 60% de 10, +5%; 2025-10: 20% de 10, −4%; 2025-11: 29% de 14, −18%; 2026-01: 41% de 17, −10%; 2026-02: 30% de 10, −15%; 2026-04: 67% de 15, +12%; 2026-09: 50% de 10, +6%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/crypto-dark.png" width="760" alt="Cuando el bitcoin sube suelen ganar las apuestas al alza, y cuando baja suelen perder. Dos paneles por meses. Arriba, en los mercados de precios de criptomonedas que costaban de 30 a 70 centavos una semana antes del cierre, en qué proporción ganó la apuesta a que el precio subiría, frente a lo que costaba en promedio. Abajo, el rendimiento del bitcoin ese mes. 2024-12: 29% de 17, bitcoin −3%; 2025-01: 58% de 12, +9%; 2025-02: 39% de 18, −18%; 2025-03: 31% de 16, −2%; 2025-04: 67% de 12, +14%; 2025-05: 73% de 15, +11%; 2025-06: 40% de 10, +2%; 2025-07: 75% de 16, +8%; 2025-09: 60% de 10, +5%; 2025-10: 20% de 10, −4%; 2025-11: 29% de 14, −18%; 2026-01: 41% de 17, −10%; 2026-02: 30% de 10, −15%; 2026-04: 67% de 15, +12%; 2026-09: 50% de 10, +6%" loading="lazy">

La mayoría de los mercados de criptomonedas pregunta por un solo número, el precio del bitcoin o del ether en una fecha. Tomemos los casos dudosos, los que una semana antes costaban entre 30 y 70 centavos, y démosles la vuelta a los que haga falta para que el Sí signifique siempre que el precio subió.

En los meses en que el bitcoin subió, la apuesta al alza ganó el 63% de las veces; en los meses en que bajó, el 32%. Una semana antes costaba unos 50 centavos en los dos casos. A lo largo de quince meses, la proporción de apuestas al alza ganadas y el rendimiento mensual del bitcoin tienen una correlación de 0,78.

El mercado no se equivocó en ningún sentido que importe. Una semana antes del cierre nadie sabía hacia dónde iría el bitcoin, y 50 centavos eran un precio justo por lanzar una moneda. Pero una docena de mercados así en un mismo mes no son una docena de lanzamientos. Es uno solo, anotado doce veces.

Un diagrama de calibración de mercados de criptomonedas dice, más que nada, si el periodo estudiado fue bueno para el bitcoin. La calibración necesita preguntas independientes. Por eso en el bootstrap vuelvo a sortear eventos enteros, y ni así se recoge toda la incertidumbre de las criptomonedas.

## Los favoritos a meses vista y el precio de la espera
{: id="long-dated-favourites-and-the-price-of-waiting"}

Un mercado que se resuelve dentro de seis meses tiene que pagarles la espera a sus traders. Un No a 95 centavos, en una pregunta que casi con seguridad se resolverá con un No, paga 5 centavos sobre 95 al cabo de medio año, cerca del 10,8% anual, si es que paga. Las letras del Tesoro de Estados Unidos a tres meses dieron en promedio un 4,07% en 2025 y llevan un 3,71% en 2026<sup class="cite">[<a href="#ref-22" id="cite-23" data-ref="22" aria-label="Referencia 22: Federal Reserve Bank of St. Louis (2026). 3-month Treasury bill secondary market rate (DTB3). FRED.">22</a>]</sup>.

Quien puede cobrar intereses en otra parte no pujará hasta el dólar por un contrato lejano, por seguro que parezca. Los primeros en marcharse son quienes más dinero tendrían que inmovilizar, los compradores de favoritos.

Los investigadores Page y Clemen vieron las consecuencias en Intrade, una bolsa de predicciones ya desaparecida. Los mercados a los que les faltaba mucho para vencer estaban mal calibrados, con precios «sesgados de forma sistemática hacia 0,50»<sup class="cite">[<a href="#ref-23" id="cite-24" data-ref="23" aria-label="Referencia 23: Page, L., &amp; Clemen, R. T. (2013). Do prediction markets produce well-calibrated probability forecasts? The Economic Journal, 123(568), 491–513.">23</a>]</sup>.

Polymarket se dio cuenta. Desde septiembre de 2025 paga intereses por las posiciones en una lista corta de mercados lejanos, «para que los precios a largo plazo sigan siendo exactos», un 4% anual al principio y un 3,25% desde junio de 2026<sup class="cite">[<a href="#ref-24" id="cite-25" data-ref="24" aria-label="Referencia 24: Polymarket (2026). Holding rewards. Help center, 1 June 2026.">24</a>]</sup>.

En la lista hay unos dieciocho eventos, entre ellos las presidenciales de 2028 y las elecciones de mitad de mandato. En todos los demás mercados, la espera corre por cuenta de quien espera.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/long-light.png" width="760" alt="Un mes antes del cierre los favoritos ganan algo más de lo que dice su precio; a seis meses el resultado ya no es claro. Contratos de más de 90 centavos uno, tres y seis meses antes del cierre, con su precio, la frecuencia con que ganaron y lo que rindió al año conservarlos hasta el final: 1 mes, 90–95 ¢: precio 92,6%, ganó el 94,3%, +25,0% anual; 95–98 ¢: 96,6%, 98,4%, +23,9%; 98–99,5 ¢: 98,8%, 99,3%, +6,4%. 3 meses, 90–95 ¢: 92,6%, 94,7%, +9,3%; 95–98 ¢: 96,7%, 98,1%, +6,2%; 98–99,5 ¢: 98,9%, 97,7%, −4,9%. 6 meses, 90–95 ¢: 92,7%, 97,0%, +9,3%; 95–98 ¢: 96,6%, 93,3%, −6,8%; 98–99,5 ¢: 98,9%, 98,7%, −0,4%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/long-dark.png" width="760" alt="Un mes antes del cierre los favoritos ganan algo más de lo que dice su precio; a seis meses el resultado ya no es claro. Contratos de más de 90 centavos uno, tres y seis meses antes del cierre, con su precio, la frecuencia con que ganaron y lo que rindió al año conservarlos hasta el final: 1 mes, 90–95 ¢: precio 92,6%, ganó el 94,3%, +25,0% anual; 95–98 ¢: 96,6%, 98,4%, +23,9%; 98–99,5 ¢: 98,8%, 99,3%, +6,4%. 3 meses, 90–95 ¢: 92,6%, 94,7%, +9,3%; 95–98 ¢: 96,7%, 98,1%, +6,2%; 98–99,5 ¢: 98,9%, 97,7%, −4,9%. 6 meses, 90–95 ¢: 92,7%, 97,0%, +9,3%; 95–98 ¢: 96,6%, 93,3%, −6,8%; 98–99,5 ¢: 98,9%, 98,7%, −0,4%" loading="lazy">

En Polymarket se ve lo mismo que en Intrade. Los contratos que un mes antes del cierre costaban entre 90 y 95 centavos ganaron el 94,3% de las veces a un precio de 92,6, y los de 95 a 98 ganaron el 98,4% a un precio de 96,6.

Conservados hasta el final, unos y otros rindieron cerca de un 1,8% en un mes, que con interés compuesto viene a ser un 25% anual, seis veces lo que pagaba una letra del Tesoro.

A tres meses, las mismas dos franjas rindieron entre un 6 y un 9% anual y la más cara perdió dinero. A seis meses las muestras son pequeñas y los resultados, ruidosos.

<p class="takeaway" markdown="1">Un mes antes del cierre, los favoritos de 90 a 98 centavos pagaban cerca del 25% anual, contando desde el punto medio. Es lo que cobra el dinero por esperar.</p>

Encaja con lo que vieron Page y Clemen. Los contratos lejanos y casi seguros están un poco baratos, y el descuento equivale más o menos a lo que pide el dinero impaciente. Tampoco aquí hay dinero regalado.

Son precios de punto medio, un solo fallo se lleva todo lo apostado, y quien compra favoritos con un mes de antelación le está prestando al mercado a un interés que tiene que cubrir el riesgo de que lo casi seguro no ocurra.

## Una corrección de dos números que no sirve
{: id="a-two-number-correction-that-doesnt-help"}

Ante el diagrama de calibración, una ingeniera pregunta lo evidente: si el mercado se desvía un poco y siempre hacia el mismo lado, ¿no puede corregirlo un modelo? Es lo mismo que calibrar un clasificador. Se buscan dos números, $$a$$ y $$b$$, de modo que la probabilidad corregida

$$
\hat q = \sigma\big(a \cdot \operatorname{logit}(p) + b\big), \qquad \operatorname{logit}(p) = \ln \frac{p}{1 - p}, \quad \sigma(z) = \frac{1}{1 + e^{-z}},
$$

encaje mejor con lo ocurrido. Con $$b = 0$$, una pendiente $$a > 1$$ quiere decir que los precios deberían haber sido más atrevidos, con lo improbable más barato y los favoritos más caros; con $$a < 1$$, que deberían haber sido más tímidos. Es el *escalado de Platt*, una manera clásica de recalibrar un clasificador<sup class="cite">[<a href="#ref-25" id="cite-26" data-ref="25" aria-label="Referencia 25: Niculescu-Mizil, A., &amp; Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML 2005.">25</a>]</sup>.

La tesis de Princeton lo ajustó a 188 509 mercados de Polymarket y obtuvo una pendiente de 1,112<sup class="cite">[<a href="#ref-16" id="cite-27" data-ref="16" aria-label="Referencia 16: Walker, A. (2026). The price is (almost) right: a calibration analysis of Polymarket pricing data. Senior thesis, Princeton University.">16</a>]</sup>, y un estudio sobre Kalshi y Polymarket encontró los mercados políticos «comprimidos hacia el 50%», que viene a ser lo mismo<sup class="cite">[<a href="#ref-26" id="cite-28" data-ref="26" aria-label="Referencia 26: Le, N. A. (2026). Decomposing crowd wisdom: domain-specific calibration dynamics in prediction markets. arXiv:2602.19520.">26</a>]</sup>.

Lo interesante es saber si una corrección así ayuda en mercados que no ha visto. Ajusté $$a$$ y $$b$$ solo con los que cerraron antes de julio de 2025 y evalué la corrección en los que cerraron después.

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/recalibration-light.png" width="760" alt="La corrección ajustada con el pasado no mejoró el futuro. Las curvas llevan del precio de Polymarket a la probabilidad corregida, junto a la diagonal, a una semana y a un mes del cierre. A una semana, pendiente 1,12 y puntuación de Brier en mercados posteriores 0,0796 sin corregir y 0,0797 corregida; a un mes, pendiente 1,18, y 0,0758 y 0,0761" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/recalibration-dark.png" width="760" alt="La corrección ajustada con el pasado no mejoró el futuro. Las curvas llevan del precio de Polymarket a la probabilidad corregida, junto a la diagonal, a una semana y a un mes del cierre. A una semana, pendiente 1,12 y puntuación de Brier en mercados posteriores 0,0796 sin corregir y 0,0797 corregida; a un mes, pendiente 1,18, y 0,0758 y 0,0761" loading="lazy">

Con los mercados cerrados antes de julio de 2025 la corrección sale con una pendiente de 1,12 a una semana del cierre y de 1,18 a un mes. Los precios deberían haber sido un poco más atrevidos: es la compresión que ya mostraba el diagrama de calibración, y un número muy cercano al 1,112 de la tesis.

Aplicada a los 13 618 mercados que cerraron después, empeora en 0,0001 la puntuación de Brier a una semana, con un intervalo del 95% que va de empeorarla en 0,0009 a mejorarla en 0,0008, y a un mes la empeora en 0,0003. O sea, no sirve de *nada*.

El sesgo existe en promedio, pero es demasiado pequeño y demasiado cambiante para que una fórmula saque de él un pronóstico mejor, y no digamos ya una ganancia después del diferencial.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

La misma disciplina vale para recalibrar cualquier modelo: ajuste con el pasado, evalúe con el futuro y dé la diferencia con su intervalo. Esta corrección, que todos los diagnósticos hechos con los datos de ajuste recomendaban, no valía nada.
</div>

## Cuando el mercado sabe demasiado pronto
{: id="insiders-when-the-market-knows-too-early"}

Algunos de los pronósticos más impresionantes de Polymarket ni siquiera eran pronósticos.

### El Nobel de la Paz
{: id="the-nobel-peace-prize"}

<img class="tfs-figure tfs-light" src="/assets/posts/polymarket-accuracy/es/nobel-light.png" width="760" alt="El precio de María Corina Machado se disparó la noche antes del anuncio. Precios de los principales candidatos al Nobel de la Paz de 2025 en Polymarket, desde el mediodía del 8 de octubre hasta el anuncio, el 10 de octubre a las 09:00 UTC. El de Machado está casi en el suelo hasta el final del día 9 y en pocas horas sube a unos dos tercios de dólar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/polymarket-accuracy/es/nobel-dark.png" width="760" alt="El precio de María Corina Machado se disparó la noche antes del anuncio. Precios de los principales candidatos al Nobel de la Paz de 2025 en Polymarket, desde el mediodía del 8 de octubre hasta el anuncio, el 10 de octubre a las 09:00 UTC. El de Machado está casi en el suelo hasta el final del día 9 y en pocas horas sube a unos dos tercios de dólar" loading="lazy">

El Comité Noruego del Nobel anunció el premio de la Paz de 2025 el 10 de octubre a las 09:00 UTC. María Corina Machado llevaba meses cotizando a uno o dos centavos. Poco después de la medianoche de Oslo su precio empezó a subir, antes de la una había pasado de 43 centavos y a las dos ya estaba en 73<sup class="cite">[<a href="#ref-27" id="cite-29" data-ref="27" aria-label="Referencia 27: Decrypt (2025). Nobel Peace Prize organizers investigating Polymarket insider trades. 10 October 2025.">27</a>]</sup>.

En el historial que descargué seguía a 67 centavos cinco minutos antes del anuncio. Una cuenta creada unos días antes compró pronto y ganó decenas de miles de dólares.

«Nos lo tomamos muy en serio», dijo el director del Instituto Nobel de Noruega<sup class="cite">[<a href="#ref-28" id="cite-30" data-ref="28" aria-label="Referencia 28: Bloomberg (2025). Unusual Polymarket bets on Peace Prize winner spur probe. Via Bloomberg Law, 10 October 2025.">28</a>]</sup>. En enero el instituto concluyó que lo más probable era que el nombre se hubiera filtrado por vía digital, y que no podía decir quién estaba detrás<sup class="cite">[<a href="#ref-29" id="cite-31" data-ref="29" aria-label="Referencia 29: Reuters (2026). Nobel committee says Peace Prize winner likely revealed early by digital spying. Via CP24, 30 January 2026.">29</a>]</sup>.

### Maduro, los ataques a Irán y Google
{: id="maduro-the-iran-strikes-and-google"}

No fue el único caso. La noche del 2 de enero de 2026, horas antes de que Donald Trump anunciara la captura de Nicolás Maduro, una cuenta abierta hacía unas semanas apostó unos 33 000 dólares a que Maduro estaría fuera del poder antes de fin de mes, y ganó cerca de 400 000.

En abril el Departamento de Justicia acusó a un sargento mayor de las Fuerzas Especiales que había ayudado a planear la operación. La CFTC, el regulador estadounidense de los derivados, dijo que era su primer caso de información privilegiada en contratos sobre eventos<sup class="cite">[<a href="#ref-30" id="cite-32" data-ref="30" aria-label="Referencia 30: U.S. Department of Justice (2026). U.S. soldier charged with using classified information to profit from prediction market bets. 23 April 2026.">30</a>, <a href="#ref-31" id="cite-33" data-ref="31" aria-label="Referencia 31: Commodity Futures Trading Commission (2026). Press release 9217-26. 23 April 2026.">31</a>]</sup>. El militar se declaró inocente.

El 28 de febrero, horas antes de los ataques de Estados Unidos a Irán, seis billeteras recién cargadas de fondos compraron el Sí en el mercado sobre el ataque y ganaron cerca de un millón de dólares<sup class="cite">[<a href="#ref-32" id="cite-34" data-ref="32" aria-label="Referencia 32: The Block (2026). Fresh accounts netted &amp;#36;1 million on Polymarket hours before US airstrikes on Iran. 28 February 2026.">32</a>]</sup>.

En mayo le tocó el turno a un ingeniero de Google, acusado por los cerca de 1,2 millones de dólares que ganó en mercados sobre las listas de lo más buscado del año en el propio Google. Según la empresa, usó material de marketing que veía en el trabajo<sup class="cite">[<a href="#ref-33" id="cite-35" data-ref="33" aria-label="Referencia 33: CBS News (2026). Google employee charged with insider trading on Polymarket. 28 May 2026.">33</a>]</sup>.

El director ejecutivo de Polymarket se lo dijo una vez a la CBS sin rodeos<sup class="cite">[<a href="#ref-34" id="cite-36" data-ref="34" aria-label="Referencia 34: CBS News (2026). Polymarket trader made &amp;#36;400,000 on Maduro&#x27;s capture. 6 January 2026.">34</a>]</sup>:

<blockquote class="pull" markdown="1">
Es bueno que la gente de dentro le lleve ventaja al mercado.

<cite>Shayne Coplan, director ejecutivo de Polymarket</cite>
</blockquote>

Si solo se mira la exactitud, tiene razón: el precio llegó a la verdad antes que el público. Pero eso ya no es predecir, y al trader corriente no le sirve de nada, porque es él quien está del otro lado de cada una de esas operaciones.

La empresa asegura ahora que fue ella quien denunció ante el Departamento de Justicia al trader de Maduro. En el Congreso, un proyecto de ley prohibiría a los funcionarios y a su personal apostar sobre decisiones del Gobierno<sup class="cite">[<a href="#ref-35" id="cite-37" data-ref="35" aria-label="Referencia 35: U.S. House of Representatives (2026). H.R. 7004, Public Integrity in Financial Prediction Markets Act of 2026. Bill introduced by Rep. Ritchie Torres, 9 January 2026.">35</a>]</sup>, y otro vetaría por completo los mercados sobre elecciones, deportes y acciones militares<sup class="cite">[<a href="#ref-36" id="cite-38" data-ref="36" aria-label="Referencia 36: Raskin, J. (2026). Raskin, Merkley legislation would ban prediction market gambling on elections, sports, war and government activity. Press release, 26 March 2026.">36</a>]</sup>.

## Quién decide qué ocurrió
{: id="resolution-when-the-truth-is-decided-by-a-vote"}

Un contrato paga un dólar si el hecho ocurre, pero alguien tiene que decir si ocurrió. En Polymarket ese alguien suele ser el *oráculo optimista* de UMA. Una persona propone un desenlace y deposita una fianza, por lo común de 750 dólares, y a partir de ahí corren los plazos<sup class="cite">[<a href="#ref-37" id="cite-39" data-ref="37" aria-label="Referencia 37: Polymarket (2026). Resolution. Documentation.">37</a>]</sup>:

<p class="flow"><span>una propuesta</span><span>dos horas para impugnarla</span><span>una segunda impugnación</span><span>dos días de votación entre los dueños de tokens UMA</span></p>

La mayoría de los mercados se resuelve en dos horas, sin que nadie proteste. En los demás, predecir se convierte en un asunto de votos y de quién los tiene.

En marzo de 2025, un mercado de 7 millones de dólares preguntaba si Ucrania aceptaría antes de abril un acuerdo de minerales con Estados Unidos. Se resolvió con un Sí, aunque Ucrania no había aceptado nada. A un solo gran propietario de tokens lo acusaron de haber inclinado la votación. Polymarket dijo que la situación era «inédita», pero no devolvió el dinero, porque «esto no fue un fallo del mercado»<sup class="cite">[<a href="#ref-38" id="cite-40" data-ref="38" aria-label="Referencia 38: The Block (2025). Polymarket says governance attack by UMA whale to hijack a bet&#x27;s resolution is &quot;unprecedented&quot;. 26 March 2025.">38</a>]</sup>.

Aquel verano, un mercado en el que se negociaron cientos de millones de dólares preguntaba si alguien fotografiaría a Volodímir Zelenski con traje. El presidente ucraniano se presentó en una cumbre de la OTAN con chaqueta negra y pantalón a juego, muchos medios lo llamaron traje, y los votantes de UMA decidieron que no lo era<sup class="cite">[<a href="#ref-39" id="cite-41" data-ref="39" aria-label="Referencia 39: DL News (2025). Polymarket bettors clash over Zelenskyy suit dispute. 30 June 2025.">39</a>]</sup>.

En mayo de 2026 Bloomberg descubrió que nueve billeteras reunían cerca de la mitad de los votos emitidos en las disputas de Polymarket durante tres años<sup class="cite">[<a href="#ref-40" id="cite-42" data-ref="40" aria-label="Referencia 40: Bloomberg (2026). Las disputas en Polymarket exponen el lado oscuro de los mercados de predicción. Via Bloomberg Línea, 29 May 2026.">40</a>]</sup>.

La plataforma ha ido acotando el problema. Desde septiembre de 2025 solo puede proponer desenlaces quien figure en una lista autorizada, y el primer mes las disputas bajaron en dos tercios<sup class="cite">[<a href="#ref-41" id="cite-43" data-ref="41" aria-label="Referencia 41: UMA (2025). Managed proposers: an update. Blog, 8 November 2025.">41</a>]</sup>. Los mercados de precios de criptomonedas se liquidan ya con los datos de Chainlink, sin votación, y esta semana debe activarse para los mercados nuevos un sistema de contratos que puede combinar varios oráculos<sup class="cite">[<a href="#ref-42" id="cite-44" data-ref="42" aria-label="Referencia 42: The Block (2026). Polymarket rolls out V2 upgrade. 6 October 2026.">42</a>]</sup>.

Para un trader, el riesgo de la resolución es un costo parecido al diferencial, pequeño en casi todos los mercados y grande justo en los que tienen una redacción ambigua.

## Compraventas con uno mismo
{: id="wash-trading-volume-that-isnt"}

Todos los artículos sobre Polymarket empiezan por el volumen, que es el número menos fiable de la plataforma.

Unos investigadores de Columbia calcularon que casi el 25% del volumen histórico de Polymarket parece *wash trading*, es decir, compraventas de un trader consigo mismo que dejan su posición como estaba. El máximo fue de casi el 60% del volumen semanal, en diciembre de 2024, y en los mercados deportivos llega al 45% de todo lo negociado<sup class="cite">[<a href="#ref-43" id="cite-45" data-ref="43" aria-label="Referencia 43: Sirolly, A., Ma, H., Kanoria, Y., &amp; Sethi, R. (2025). Network-based detection of wash trading. SSRN Working Paper 5714122.">43</a>]</sup>.

Y en diciembre de 2025 la firma de inversión Paradigm demostró que la mayoría de los paneles de datos contaba cada operación dos veces, una por cada lado<sup class="cite">[<a href="#ref-44" id="cite-46" data-ref="44" aria-label="Referencia 44: Paradigm (2025). Polymarket volume is being double-counted. 8 December 2025.">44</a>]</sup>.

Nada de esto cambia los precios que estudio aquí, porque quien se compra a sí mismo pasea el dinero en círculo y deja el precio donde estaba. Pero, sumado a la trampa de antes, es una buena razón para no tomar el volumen de un mercado como medida de lo que sabe.

## Cuánto vale un precio de Polymarket
{: id="what-a-polymarket-price-is-worth"}

Como probabilidad, el precio de un mercado de Polymarket en el que se negocia de verdad está más o menos a la altura de los mejores pronósticos públicos.

Una semana antes del cierre los precios se desviaban en promedio 1,8 puntos porcentuales, y en los mercados con al menos un mes de actividad eliminaban el 70% del error de la tasa base a una semana y el 82% a un día.

Si un mercado líquido dice 70%, la lectura honrada es «alrededor del 70%», con unos puntos de margen hacia cada lado.

Eso vale para muchos mercados juntos, y de uno solo no dice gran cosa. El Senado a 71,5 centavos es una moneda lanzada una sola vez, y también lo fue Brasil a 80. Un precio calibrado que dice 70 se equivoca tres veces de cada diez, y eso es exactamente lo que significa 70.

Los puntos débiles están donde los esperaba la teoría, y los datos lo confirman. Los mercados sin movimiento no pronostican nada, y en ellos lo improbable se vende caro. Meses antes del cierre los precios se arriman a los 50 centavos, porque esperar cuesta dinero y Polymarket solo paga la espera en un puñado de mercados.

Los mercados de precios de criptomonedas dependen todos de lo mismo y se resuelven a la vez, así que un mal mes del bitcoin parece mala calibración. A veces alguien con información privilegiada mueve el precio antes de la noticia, y entonces el pronóstico es *correcto* y la operación, *injusta*. Y el dólar llega solo si el oráculo está de acuerdo en que el hecho ocurrió.

Lo que un trader puede sacar de aquí es modesto y concreto, porque el desajuste que sobrevive está en los extremos. Los contratos de menos de 5 centavos pierden en promedio entre una cuarta parte y dos quintas partes de lo apostado, y los favoritos casi seguros ganan a la semana poco más de un punto, en el mejor de los casos; comprados un mes antes y conservados hasta el cierre, dejan algo más en total.

Ese desajuste viene a ser lo que cuestan el diferencial y la comisión, y por eso sobrevive. Nada en los datos hace pensar en un sesgo general que una fórmula pueda explotar, y una corrección de dos números ajustada con el pasado no mejoró el futuro.

Según un estudio de 588 millones de operaciones, quienes ganan dinero en Polymarket son sobre todo los que ponen órdenes limitadas y dejan que otros paguen el diferencial. El 1% más rentable de las cuentas con ganancias se llevó el 76,5% de los beneficios<sup class="cite">[<a href="#ref-45" id="cite-47" data-ref="45" aria-label="Referencia 45: Akey, P., Grégoire, V., Harvie, N., &amp; Martineau, C. (2026). Who wins and who loses in prediction markets? Evidence from Polymarket. CEPR Discussion Paper 21615.">45</a>]</sup>.

Quien se gana la vida evaluando modelos reconocerá aquí las lecciones de siempre, agravadas por las costumbres de un mercado. El porcentaje de aciertos halaga cuando las clases están desequilibradas, y la mayoría de las preguntas se resuelve con un No. Dos plazos solo se pueden comparar sobre las mismas preguntas, porque en cada uno hay abiertas preguntas distintas.

Y filtrar por cualquier cosa que dependa del desenlace, incluido el volumen total de un mercado, fabrica efectos que no existen. De todo el artículo, lo que más sirve fuera de Polymarket es la trampa en la que cayó mi primera muestra.

## Fuentes
{: id="references"}

1. {:#ref-1} CNBC (2026). [Lula wins Brazil election despite prediction markets favoring Bolsonaro](https://www.cnbc.com/2026/10/26/lula-brazil-election-prediction-markets.html). 26 de octubre de 2026. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Semafor (2026). [Prediction markets flop on recent elections](https://www.semafor.com/article/10/30/2026/prediction-markets-flop-on-recent-elections). 30 de octubre de 2026. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Polymarket (2026). [pUSD](https://docs.polymarket.com/concepts/pusd). Documentación. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Polymarket (2026). [Prices and the order book](https://docs.polymarket.com/concepts/prices-orderbook). Documentación. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Wolfers, J., & Zitzewitz, E. (2006). [Interpreting prediction market prices as probabilities](https://www.nber.org/papers/w12200). NBER Working Paper 12200. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Manski, C. F. (2006). [Interpreting the predictions of prediction markets](https://doi.org/10.1016/j.econlet.2006.01.004). *Economics Letters*, 91(3), 425–429. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Polymarket (2026). [Trading fees](https://docs.polymarket.com/trading/fees). Documentación. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://proceedings.mlr.press/v70/guo17a.html). *ICML 2017*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Dimitriadis, T., Gneiting, T., & Jordan, A. I. (2021). [Stable reliability diagrams for probabilistic classifiers](https://doi.org/10.1073/pnas.2016191118). *PNAS*, 118(8), e2016191118. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml). *Monthly Weather Review*, 78(1), 1–3. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Murphy, A. H. (1973). [A new vector partition of the probability score](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2). *Journal of Applied Meteorology*, 12(4), 595–600. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} 538 (2024). [538's final forecasts for the 2024 presidential election](https://6abc.com/post/538s-final-forecasts-2024-presidential-election/15512334/). Reproducido por 6abc, 5 de noviembre de 2024. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} The Wall Street Journal (2024). [The Trump betting whale speaks out: "I have absolutely no political agenda"](https://tovima.com/wsj/the-trump-betting-whale-speaks-out-i-have-absolutely-no-political-agenda). Reproducido por To Vima, 1 de noviembre de 2024. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} CBS News (2025). [French whale made over &#36;80 million on Polymarket betting on Trump's election win](https://www.cbsnews.com/news/french-whale-made-over-80-million-on-polymarket-betting-on-trump-election-win-60-minutes/). *60 Minutes*, 30 de noviembre de 2025. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Horvitz, D. G., & Thompson, D. J. (1952). [A generalization of sampling without replacement from a finite universe](https://doi.org/10.1080/01621459.1952.10483446). *Journal of the American Statistical Association*, 47(260), 663–685. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Walker, A. (2026). [The price is (almost) right: a calibration analysis of Polymarket pricing data](https://theses-dissertations.princeton.edu/handle/88435/dsp01mw22v8973). Tesis de grado, Universidad de Princeton. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Polymarket (2026). [How accurate is Polymarket?](https://polymarket.com/accuracy) Consultado el 31 de octubre de 2026. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Griffith, R. M. (1949). [Odds adjustments by American horse-race bettors](https://doi.org/10.2307/1418469). *American Journal of Psychology*, 62(2), 290–294. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Snowberg, E., & Wolfers, J. (2010). [Explaining the favorite–long shot bias: is it risk-love or misperceptions?](https://doi.org/10.1086/655844) *Journal of Political Economy*, 118(4), 723–746. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Bürgi, C., Deng, W., & Whelan, K. (2026). [Makers and takers: the economics of the Kalshi prediction market](https://www2.gwu.edu/~forcpgm/2026-001.pdf). GWU Center for Economic Research Working Paper 2026-001. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Cardozo, M., & Rivero-Wildemauwe, J. I. (2026). [The favorite-longshot bias in prediction markets: evidence from Polymarket](https://arxiv.org/abs/2609.12878). arXiv:2609.12878. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Federal Reserve Bank of St. Louis (2026). [3-month Treasury bill secondary market rate (DTB3)](https://fred.stlouisfed.org/series/DTB3). FRED. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Page, L., & Clemen, R. T. (2013). [Do prediction markets produce well-calibrated probability forecasts?](https://doi.org/10.1111/j.1468-0297.2012.02561.x) *The Economic Journal*, 123(568), 491–513. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Polymarket (2026). [Holding rewards](https://help.polymarket.com/en/articles/13364459-holding-rewards). Centro de ayuda, 1 de junio de 2026. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Niculescu-Mizil, A., & Caruana, R. (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *ICML 2005*. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Le, N. A. (2026). [Decomposing crowd wisdom: domain-specific calibration dynamics in prediction markets](https://arxiv.org/abs/2602.19520). arXiv:2602.19520. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Decrypt (2025). [Nobel Peace Prize organizers investigating Polymarket insider trades](https://decrypt.co/343840/nobel-peace-prize-organizers-intestigating-polymarket-insider-trades). 10 de octubre de 2025. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Bloomberg (2025). [Unusual Polymarket bets on Peace Prize winner spur probe](https://news.bloomberglaw.com/capital-markets/unusual-polymarket-bets-on-peace-prize-winner-spur-probe-1). A través de Bloomberg Law, 10 de octubre de 2025. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} Reuters (2026). [Nobel committee says Peace Prize winner likely revealed early by digital spying](https://www.cp24.com/news/world/2026/01/30/nobel-committee-says-peace-prize-winner-likely-revealed-early-by-digital-spying/). A través de CP24, 30 de enero de 2026. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} U.S. Department of Justice (2026). [U.S. soldier charged with using classified information to profit from prediction market bets](https://www.justice.gov/opa/pr/us-soldier-charged-using-classified-information-profit-prediction-market-bets). 23 de abril de 2026. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} Commodity Futures Trading Commission (2026). [Press release 9217-26](https://www.cftc.gov/PressRoom/PressReleases/9217-26). 23 de abril de 2026. <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} The Block (2026). [Fresh accounts netted &#36;1 million on Polymarket hours before US airstrikes on Iran](https://www.theblock.co/post/391650/fresh-accounts-netted-1-million-on-polymarket-hours-before-us-airstrikes-on-iran-bubblemaps). 28 de febrero de 2026. <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} CBS News (2026). [Google employee charged with insider trading on Polymarket](https://www.cbsnews.com/news/polymarket-google-employee-insider-trading-charges-spagnuolo-d4vd/). 28 de mayo de 2026. <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} CBS News (2026). [Polymarket trader made &#36;400,000 on Maduro's capture](https://www.cbsnews.com/news/polymarket-maduro-capture-bet-400000). 6 de enero de 2026. <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} U.S. House of Representatives (2026). [H.R. 7004, Public Integrity in Financial Prediction Markets Act of 2026](https://www.govinfo.gov/content/pkg/BILLS-119hr7004ih/html/BILLS-119hr7004ih.htm). Proyecto de ley presentado por el representante Ritchie Torres, 9 de enero de 2026. <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} Raskin, J. (2026). [Raskin, Merkley legislation would ban prediction market gambling on elections, sports, war and government activity](https://raskin.house.gov/2026/3/raskin-merkley-legislation-would-ban-prediction-market-gambling-on-elections-sports-war-and-government-activity). Comunicado de prensa, 26 de marzo de 2026. <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Polymarket (2026). [Resolution](https://docs.polymarket.com/concepts/resolution). Documentación. <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} The Block (2025). [Polymarket says governance attack by UMA whale to hijack a bet's resolution is "unprecedented"](https://www.theblock.co/post/348171/polymarket-says-governance-attack-by-uma-whale-to-hijack-a-bets-resolution-is-unprecedented). 26 de marzo de 2025. <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} DL News (2025). [Polymarket bettors clash over Zelenskyy suit dispute](https://www.dlnews.com/articles/markets/polymarket-bettors-clash-over-zelenskyy-suit-dispute/). 30 de junio de 2025. <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} Bloomberg (2026). [Las disputas en Polymarket exponen el lado oscuro de los mercados de predicción](https://www.bloomberglinea.com/cripto/las-disputas-en-polymarket-exponen-el-lado-oscuro-de-los-mercados-de-prediccion/). A través de Bloomberg Línea, 29 de mayo de 2026. <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
41. {:#ref-41} UMA (2025). [Managed proposers: an update](https://blog.uma.xyz/articles/managed-proposers-update). Blog, 8 de noviembre de 2025. <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
42. {:#ref-42} The Block (2026). [Polymarket rolls out V2 upgrade](https://www.theblock.co/news/business/2026-10-06-polymarket-rolls-out-v2-upgrade-with-single-erc-1155-positions-contract-pusd-collateral-417804). 6 de octubre de 2026. <a class="ref-back" href="#cite-44" aria-label="Volver al texto">&#8617;</a>
43. {:#ref-43} Sirolly, A., Ma, H., Kanoria, Y., & Sethi, R. (2025). [Network-based detection of wash trading](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5714122). SSRN Working Paper 5714122. <a class="ref-back" href="#cite-45" aria-label="Volver al texto">&#8617;</a>
44. {:#ref-44} Paradigm (2025). [Polymarket volume is being double-counted](https://www.paradigm.xyz/2025/12/polymarket-volume-is-being-double-counted). 8 de diciembre de 2025. <a class="ref-back" href="#cite-46" aria-label="Volver al texto">&#8617;</a>
45. {:#ref-45} Akey, P., Grégoire, V., Harvie, N., & Martineau, C. (2026). [Who wins and who loses in prediction markets? Evidence from Polymarket](https://ideas.repec.org/p/cpr/ceprdp/21615.html). CEPR Discussion Paper 21615. <a class="ref-back" href="#cite-47" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
