---
layout: post
lang: es
permalink: /es/blog/2026/ai-crypto-trading/
title: "Lo que de verdad saben hacer los bots de trading con IA"
date: 2026-11-03 09:00:00
last_updated: 2026-11-03
description: "Seis años de datos de Binance para ver qué predice el machine learning en las criptomonedas, qué se comen las comisiones y por qué engañan los backtests"
tags: [machine-learning, llm, crypto, trading, ai-agents]
categories: [finance, machine-learning]
featured: false
thumbnail: /assets/posts/ai-crypto-trading/es/cover.png
og_image: https://modelsofmind.com/assets/posts/ai-crypto-trading/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

En los precios de las criptomonedas el machine learning encuentra una ventaja verdadera, aunque pequeña. Un modelo de *gradient boosting* acierta el 53,9% de las veces si el bitcoin va a subir o a bajar en la próxima hora, y a un trader corriente las comisiones se le comen toda la ganancia.

Lo que sí pronostica bien es la volatilidad, y con ella se decide el tamaño de las posiciones y se mantiene a raya el riesgo. Para eso lo usan las empresas profesionales.

Ninguna prueba lo bastante larga y limpia como para fiarse de ella ha encontrado en los modelos de lenguaje habilidad para operar, y cuando se los prueba con datos históricos recuerdan lo que vino después. Un agente con las claves de la cuenta es un problema de seguridad antes que una estrategia de trading.

<div class="stats">
<div class="stat"><span class="stat-value">63%</span><span class="stat-label">de aciertos necesita una estrategia que opere bitcoin cada hora para cubrir una ida y vuelta de 10 puntos básicos</span></div>
<div class="stat"><span class="stat-value">1,56</span><span class="stat-label">es el ratio de Sharpe de la mejor de 20 000 estrategias al azar, que no saben nada</span></div>
<div class="stat"><span class="stat-value">60,0%</span><span class="stat-label">de aciertos logran los LLM al decir si el bitcoin subió o bajó en un mes que acabó un año o más antes de su lanzamiento; en los posteriores, el 46,8%</span></div>
</div>
</aside>

En octubre de 2025 un laboratorio pequeño, Nof1, eligió seis de los modelos de lenguaje más capaces, le dio a cada uno 10 000 dólares y los dejó operar con futuros perpetuos de criptomonedas en Hyperliquid, con dinero de verdad.

Cada dos o tres minutos todos recibían el mismo prompt, con los precios y los indicadores de seis monedas, y contestaban con una operación: qué moneda, en largo (a la subida) o en corto (a la baja), cuánto, con qué apalancamiento y cómo pensaban salir<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Nof1 (2025). Exploring the limits of large language models as quant traders. Blog post, archived copy.">1</a>]</sup>.

Diecisiete días después Qwen3-Max ganaba un 23% y DeepSeek V3.1 un 5%, mientras que Claude Sonnet 4.5, Grok 4, Gemini 2.5 Pro y GPT-5 habían perdido entre un tercio y dos tercios del dinero. El bitcoin terminó donde había empezado.

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/arena-light.png" width="760" alt="Los seis modelos terminaron dentro de las bandas grises, donde también habría caído un trader sin ninguna habilidad. Dinero en la cuenta de seis modelos de lenguaje que operaron con futuros perpetuos de criptomonedas, 10 000 dólares cada uno, en la primera temporada de Alpha Arena, del 18 de octubre al 3 de noviembre de 2025, en escala logarítmica, con el bitcoin guardado como referencia (−0,03%). Resultados finales: Qwen3-Max +23%, DeepSeek V3.1 +5%, Claude Sonnet 4.5 −33%, Grok 4 −48%, Gemini 2.5 Pro −55%, GPT-5 −63%. Las bandas marcan hasta dónde llega el azar con la misma volatilidad" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/arena-dark.png" width="760" alt="Los seis modelos terminaron dentro de las bandas grises, donde también habría caído un trader sin ninguna habilidad. Dinero en la cuenta de seis modelos de lenguaje que operaron con futuros perpetuos de criptomonedas, 10 000 dólares cada uno, en la primera temporada de Alpha Arena, del 18 de octubre al 3 de noviembre de 2025, en escala logarítmica, con el bitcoin guardado como referencia (−0,03%). Resultados finales: Qwen3-Max +23%, DeepSeek V3.1 +5%, Claude Sonnet 4.5 −33%, Grok 4 −48%, Gemini 2.5 Pro −55%, GPT-5 −63%. Las bandas marcan hasta dónde llega el azar con la misma volatilidad" loading="lazy">

En las redes, los resultados corrieron como una tabla de posiciones de quién «sabe hacer trading». El gráfico dice algo más modesto.

Las bandas grises muestran dónde acabaría un trader sin ninguna habilidad que corriera el mismo riesgo que los modelos: dos veces de cada tres, en la banda oscura; diecinueve de cada veinte, en la clara.

Todos los modelos terminaron dentro de las bandas, y el primero ganó un tercio de lo que suele dar la pura suerte.

La propia Nof1 lo había avisado antes de que terminara la temporada: «No esperamos que a ninguno de los modelos le vaya bien, y los primeros éxitos pueden deberse a la suerte».

Su fundador resumió la temporada con una frase más útil que la tabla: «Los LLM no se llevan demasiado bien con las series temporales de números, pero ese fue todo el contexto que les dimos»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Azhang, J. (2025). Season 1 of Alpha Arena has officially ended. Post on X, 3 November 2025.">2</a>]</sup>.

Mientras tanto, la IA se ha instalado en la rutina de quienes operan con criptomonedas. En una encuesta que la plataforma MEXC hizo entre sus usuarios en septiembre de 2026, el 84,8% había usado IA para investigar u operar en los seis meses anteriores, y el 13% había probado un agente conectado a su cuenta<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: MEXC (2026). MEXC AI trading report: 85% use AI for crypto, yet only 6.5% would authorize it to trade most of their funds. Press release.">3</a>]</sup>.

Binance, OKX y Kraken ofrecen ya herramientas para que un modelo de lenguaje ponga órdenes. Los reguladores, por su lado, siguen demandando a vendedores de bots que no existían. «No había ningún bot de trading con IA», dice de uno de ellos un comunicado de la SEC, la comisión de valores de Estados Unidos<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: U.S. Securities and Exchange Commission (2026). SEC charges multiple entities in fraud schemes totaling at least &amp;#36;15 million that used WhatsApp and other platforms to lure investors. Press release 2026-95.">4</a>]</sup>.

En este artículo intento separar lo que los modelos pueden hacer en el trading de criptomonedas de lo que se vende en su nombre.

Hice los experimentos yo misma, con seis años de datos públicos de Binance: un *gradient boosting* que predice la próxima hora, un modelo de volatilidad, casi 800 estrategias probadas con datos históricos y 20 000 al azar, dos modelos fundacionales de series temporales y siete modelos de lenguaje abiertos a los que interrogué sobre el pasado del bitcoin.

Quien hace machine learning verá por qué los mercados se parecen tan poco a otros problemas de predicción; quien opera, qué aprenden de verdad los modelos y de dónde salen los números de la publicidad.

## Qué ve un modelo en los precios
{: id="what-a-model-sees-in-crypto-prices"}

Un modelo de trading aprende de los rendimientos, es decir, de los cambios relativos del precio entre un intervalo, o vela, y el siguiente. El rendimiento del bitcoin en una hora es $$r_t = \ln(P_t / P_{t-1})$$, donde $$P_t$$ es el precio al cierre de la hora $$t$$; en movimientos pequeños equivale al cambio porcentual.

Todo lo que viene después depende de dos rasgos de estos números, que se ven sin esfuerzo en los datos públicos de Binance.

El primero es la forma de la distribución. Si se miden en desviaciones estándar, casi todas las horas son tranquilas y unas pocas son salvajes de un modo que una ley normal no admite:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/tails-light.png" width="760" alt="Las horas extremas del bitcoin no caben en una distribución normal. Histograma de los rendimientos horarios del bitcoin en desviaciones estándar, en escala logarítmica, frente a una ley normal. De 51 057 horas, 96 se movieron más de seis desviaciones estándar; la ley normal espera 0,0001" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/tails-dark.png" width="760" alt="Las horas extremas del bitcoin no caben en una distribución normal. Histograma de los rendimientos horarios del bitcoin en desviaciones estándar, en escala logarítmica, frente a una ley normal. De 51 057 horas, 96 se movieron más de seis desviaciones estándar; la ley normal espera 0,0001" loading="lazy">

Entre enero de 2021 y finales de octubre de 2026 pasaron 51 057 horas, y en 96 de ellas el bitcoin se movió más de seis desviaciones estándar. Con una ley normal de la misma media y la misma dispersión, una hora así llegaría más o menos una vez cada 58 000 años. El ether y Solana se portan igual, con 108 y 109 horas.

Para un modelo, la consecuencia es que un puñado de horas concentra buena parte del movimiento total y arrastra tras de sí a cualquier función de pérdida que eleve los errores al cuadrado. Para quien lo evalúa, que a un periodo de prueba sin desplomes le faltan justo las horas que deciden si sobrevive una estrategia apalancada.

El segundo rasgo es la memoria. La autocorrelación de una serie con retardo $$k$$ es su correlación consigo misma $$k$$ pasos antes. La de los rendimientos es casi cero en todos los retardos; la de su tamaño, o sea, su valor absoluto, ni de lejos:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/acf-light.png" width="760" alt="El mercado olvida enseguida hacia dónde se movió y recuerda durante días cuánto. Autocorrelación de los rendimientos horarios del bitcoin en retardos de hasta una semana, siempre muy cerca de cero (retardo 1: −0,005), y la de sus valores absolutos, que empieza en 0,29 y al cabo de una semana sigue en 0,16, con jorobas en los días enteros" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/acf-dark.png" width="760" alt="El mercado olvida enseguida hacia dónde se movió y recuerda durante días cuánto. Autocorrelación de los rendimientos horarios del bitcoin en retardos de hasta una semana, siempre muy cerca de cero (retardo 1: −0,005), y la de sus valores absolutos, que empieza en 0,29 y al cabo de una semana sigue en 0,16, con jorobas en los días enteros" loading="lazy">

Hacia dónde fue la última hora no dice casi nada de hacia dónde irá la siguiente. En cambio, tras una hora violenta es probable que venga otra igual, y esa memoria dura días.

Las jorobas de las 24, 48 y 72 horas son el ritmo diario del mercado, que se agita siempre a las mismas horas. En la que empieza a las 14:00 UTC, cerca de la apertura de la bolsa de Nueva York, el bitcoin se mueve en promedio 56 pb (un punto básico, pb, es un 0,01%); en la que empieza a las 04:00, 29 pb.

En esas dos curvas está el plan de todo el artículo. La dirección es casi impredecible, así que un modelo que la prediga acertará apenas más que una moneda al aire, y la pregunta es si ese poco sobrevive a los costos de operar.

La volatilidad sí se puede predecir, y ahí el machine learning se gana el sueldo sin que nadie escriba sobre ello.

## Predecir la próxima hora
{: id="predicting-the-next-hour"}

El experimento es el primero que prueba casi todo recién llegado al trading cuantitativo, solo que hecho con cuidado.

Cada hora el modelo ve lo que tendría en pantalla un trader al cierre de esa hora, para bitcoin, ether y Solana. Son los rendimientos de las últimas 1, 2, 4, 8, 24, 72 y 168 horas, los del bitcoin como termómetro del mercado, la volatilidad medida con velas de 5 minutos, el volumen frente a lo normal de la semana y la parte de ese volumen que compraron los *takers* (los traders que, con tal de no esperar, pagan el diferencial entre compra y venta). A eso se suman el recorrido de la última hora, la hora del día, el día de la semana y la moneda en cuestión.

En total, veinte variables.

Con ellas predice la probabilidad de que la próxima hora cierre más arriba. El modelo es LightGBM, un *gradient boosting* de árboles poco profundos en el que cada árbol corrige a los anteriores. Es la opción por defecto para datos en tablas, y muy buena.

La prueba tiene que respetar el tiempo. Si las horas se repartieran al azar entre entrenamiento y prueba, el modelo aprendería del futuro, así que la evaluación avanza con el calendario (*walk-forward*):

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/walk-forward-light.png" width="760" alt="Cada mes lo predice un modelo nuevo que solo conoce lo anterior. Evaluación que avanza con el calendario: para cada uno de los 58 meses entre enero de 2022 y octubre de 2026 se entrena un modelo con todas las horas anteriores al mes, menos un día de separación, y se predice solo ese mes. Los meses predichos se unen en un único registro fuera de la muestra" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/walk-forward-dark.png" width="760" alt="Cada mes lo predice un modelo nuevo que solo conoce lo anterior. Evaluación que avanza con el calendario: para cada uno de los 58 meses entre enero de 2022 y octubre de 2026 se entrena un modelo con todas las horas anteriores al mes, menos un día de separación, y se predice solo ese mes. Los meses predichos se unen en un único registro fuera de la muestra" loading="lazy">

Cada mes, de enero de 2022 a octubre de 2026, tiene su propio modelo, entrenado con todas las horas anteriores menos el último día, que se aparta para que ningún dato de entrenamiento se solape con la prueba. Las predicciones de los 58 meses, 42 142 horas por moneda, forman un solo registro largo que ningún modelo vio mientras aprendía.

El resultado es mejor de lo que yo esperaba. El modelo acierta la dirección de la próxima hora del bitcoin el 53,9% de las veces, contra el 50,5% de quien diga siempre «sube»; en ether, el 53,8%, y en Solana, el 52,9%.

El área bajo la curva ROC es de 0,555 en bitcoin. En 42 142 horas, una tasa de aciertos tan alejada del cara o cruz no es suerte, porque su error estándar es de un cuarto de punto porcentual.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Ante un resultado así, primero se sospecha y después se celebra. Cuando un backtest, la prueba de una estrategia con datos históricos, sale tan bien, lo habitual es que haya una filtración, alguna variable que lleva dentro el futuro sin que se note. Aquí los cierres horarios, reconstruidos con velas de 5 minutos, coinciden al centavo con las velas horarias de la propia Binance, y el patrón que encontró el modelo, del que hablo enseguida, resiste aunque se salten los cinco minutos previos a cada pronóstico.
</div>

La variable que aporta casi toda la señal es la más sencilla, el rendimiento de las últimas dos horas con el signo cambiado. En las criptomonedas, parte de lo que el precio se mueve en una hora suele deshacerse en la siguiente.

La correlación de rangos entre rendimientos horarios consecutivos del bitcoin es de −0,06 en el periodo de prueba, pequeña pero constante, y se ve a las claras al contar cuántas veces una hora va en la misma dirección que la anterior:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/reversal-light.png" width="760" alt="Una hora sigue la dirección de la anterior menos de la mitad de las veces. Porcentaje de horas que se mueven en la misma dirección que la hora previa, por año, en BTC, ETH y SOL. Todas las barras quedan por debajo del 50%, y la más baja de cada moneda es la de 2023: BTC 2021 48,6%, 2022 46,0%, 2023 45,9%, 2024 46,7%, 2025 48,7%, 2026 47,7%; ETH 2021 48,5%, 2022 46,8%, 2023 46,1%, 2024 46,3%, 2025 48,2%, 2026 47,7%; SOL 2021 49,2%, 2022 48,0%, 2023 46,6%, 2024 46,9%, 2025 49,3%, 2026 47,7%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/reversal-dark.png" width="760" alt="Una hora sigue la dirección de la anterior menos de la mitad de las veces. Porcentaje de horas que se mueven en la misma dirección que la hora previa, por año, en BTC, ETH y SOL. Todas las barras quedan por debajo del 50%, y la más baja de cada moneda es la de 2023: BTC 2021 48,6%, 2022 46,0%, 2023 45,9%, 2024 46,7%, 2025 48,7%, 2026 47,7%; ETH 2021 48,5%, 2022 46,8%, 2023 46,1%, 2024 46,3%, 2025 48,2%, 2026 47,7%; SOL 2021 49,2%, 2022 48,0%, 2023 46,6%, 2024 46,9%, 2025 49,3%, 2026 47,7%" loading="lazy">

De absorber vaivenes así viven los proveedores de liquidez. Cuando un trader impaciente empuja el precio comprando mucho de golpe, alguien tiene que venderle, y ese alguien cuenta con que el precio vuelva. El efecto fue más fuerte en 2023, en las tres monedas, y más débil en 2025 y 2026.

## Adónde se va la ventaja
{: id="where-the-edge-goes"}

Un modelo que acierta el 53,9% de las veces suena a máquina de hacer dinero. Antes de encenderla conviene mirar cuánto cuesta operar.

Cada operación paga una comisión, y cada orden de mercado paga además el diferencial y va subiendo por el libro de órdenes, la lista de ofertas pendientes. Supongamos que una estrategia abre y cierra una posición en cada vela, y que el movimiento absoluto medio de la vela es $$m$$.

Si acierta se apunta $$+m$$; si falla, $$-m$$, y en los dos casos paga el costo de ida y vuelta, $$c$$. Con una tasa de aciertos $$p$$, la ganancia esperada por vela es

$$\mathbb{E}[\text{ganancia}] = p\,m - (1 - p)\,m - c = (2p - 1)\,m - c,$$

que solo es positiva si

$$p > \frac{1}{2} + \frac{c}{2m}.$$

Todo depende de cuánto pesa el costo frente al movimiento típico. En una hora el bitcoin se mueve 38 pb en promedio, y una ida y vuelta con comisiones de *taker* en los futuros de Binance cuesta unos 10 pb, así que una estrategia que cada hora abra una posición y la cierre tiene que acertar el 63% de las veces. En velas de 5 minutos, con un movimiento medio de 11 pb, tiene que acertar el 94%:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/breakeven-light.png" width="760" alt="Cuanto más corta es la operación, más hay que acertar para pagarla. Tasa de aciertos que necesita una estrategia que opera en cada vela para cubrir los costos: 5 minutos, movimiento medio 11 pb, 94% con un costo de 10 pb; 15 minutos, 19 pb, 76%; 1 hora, 38 pb, 63%; 4 horas, 78 pb, 56%; 1 día, 203 pb, 52%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/breakeven-dark.png" width="760" alt="Cuanto más corta es la operación, más hay que acertar para pagarla. Tasa de aciertos que necesita una estrategia que opera en cada vela para cubrir los costos: 5 minutos, movimiento medio 11 pb, 94% con un costo de 10 pb; 15 minutos, 19 pb, 76%; 1 hora, 38 pb, 63%; 4 horas, 78 pb, 56%; 1 día, 203 pb, 52%" loading="lazy">

La comisión es solo una parte. A una orden de mercado se le suma el diferencial y, si es grande, lo que se va comiendo del libro.

Tomé seis instantáneas de los libros de los futuros perpetuos de Binance, separadas por cinco minutos, y medí cuánto cuesta una compra a mercado de cada tamaño respecto al punto medio del diferencial, en contratos ordenados por su volumen diario:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/depth-light.png" width="760" alt="Una misma orden sale casi gratis en bitcoin y muy cara en una moneda pequeña. Costo de una compra a mercado respecto al punto medio en los futuros perpetuos de Binance, para órdenes de 1000 dólares a 1 millón, en contratos ordenados por volumen diario, con escalas logarítmicas. Una orden de 100 000 dólares cuesta: n.º 1, BTC, 0,01 pb; n.º 2, ETH, 0,02 pb; n.º 5, HYPE, 3,22 pb; n.º 10, XRP, 1,07 pb; n.º 25, AVAX, 6,10 pb; n.º 50, PENGU, 10,56 pb; n.º 100, 1000FLOKI, 31,20 pb; n.º 200, MET, 86,88 pb" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/depth-dark.png" width="760" alt="Una misma orden sale casi gratis en bitcoin y muy cara en una moneda pequeña. Costo de una compra a mercado respecto al punto medio en los futuros perpetuos de Binance, para órdenes de 1000 dólares a 1 millón, en contratos ordenados por volumen diario, con escalas logarítmicas. Una orden de 100 000 dólares cuesta: n.º 1, BTC, 0,01 pb; n.º 2, ETH, 0,02 pb; n.º 5, HYPE, 3,22 pb; n.º 10, XRP, 1,07 pb; n.º 25, AVAX, 6,10 pb; n.º 50, PENGU, 10,56 pb; n.º 100, 1000FLOKI, 31,20 pb; n.º 200, MET, 86,88 pb" loading="lazy">

Los libros de bitcoin y ether son tan hondos que hasta una orden de un millón de dólares cuesta muy poco, 0,18 pb en bitcoin y 1,3 pb en ether. Más abajo en la lista la situación cambia deprisa.

En el contrato número 25 por volumen, una orden de 100 000 dólares cuesta 6 pb antes de cualquier comisión; en el 50, 11 pb; en el 200, 87 pb, y para un millón el libro visible ni siquiera alcanza.

Las instantáneas son de un sábado, un día y medio después de que Binance revelara el robo de 6300 millones de dólares de una de sus billeteras conectadas a internet y suspendiera los retiros<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: CoinDesk (2026). Binance uncovers wider breach in &amp;#36;6.3 billion exploit, targets Sunday withdrawal restart. 30 October 2026.">5</a>]</sup>, así que los libros de los contratos pequeños pueden estar más vacíos que un día laborable cualquiera.

Lo esencial vale para cualquier día. Cuanto más pequeña es la moneda, mayor es la parte de la ventaja que se queda en el libro de órdenes.

Volvamos al modelo. La estrategia más simple sigue su pronóstico hora a hora, en largo si ve más probable que el precio suba, en corto si no, y paga comisión cada vez que cambia de lado:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/growth-light.png" width="760" alt="Sin comisiones un dólar se convierte en casi diez, y con las de un trader corriente desaparece. Valor de un dólar operado con los pronósticos horarios del modelo para el bitcoin, de enero de 2022 a octubre de 2026, en escala logarítmica: sin comisiones termina en 9,9 dólares; con el bitcoin guardado, en 1,65; con 2 pb por operación, en 0,036; con 5 pb por operación, prácticamente en cero" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/growth-dark.png" width="760" alt="Sin comisiones un dólar se convierte en casi diez, y con las de un trader corriente desaparece. Valor de un dólar operado con los pronósticos horarios del modelo para el bitcoin, de enero de 2022 a octubre de 2026, en escala logarítmica: sin comisiones termina en 9,9 dólares; con el bitcoin guardado, en 1,65; con 2 pb por operación, en 0,036; con 5 pb por operación, prácticamente en cero" loading="lazy">

Sin comisiones, un dólar operado con los pronósticos del bitcoin desde enero de 2022 crece hasta casi diez. Con 2 pb por operación, lo que paga en los futuros el *maker*, quien deja puesta una orden y espera, pierde casi todo su valor; con 5 pb, lo que paga el *taker*, se esfuma.

El modelo hace 16 operaciones al día (cambiar de lado son dos, cerrar y abrir), la tercera parte de las que exigiría una ida y vuelta cada hora. Su umbral está, por tanto, por debajo del 63%, y aun así un 53,9% de aciertos no llega.

Además, ese 53,9% es peor de lo que parece. Cuando el modelo acierta, la hora se mueve 31,5 pb en promedio; cuando falla, 35,6. Acierta más en los movimientos pequeños y falla más en los grandes, de modo que la tasa de aciertos exagera la ganancia. Les pasa a todas las estrategias que viven de pequeñas reversiones. Con movimientos de ese tamaño y la comisión de *taker* en 16 operaciones al día, el modelo cubriría los costos con un 58% de aciertos.

El remedio evidente es operar menos, sin tocar la posición hasta que la probabilidad del modelo se salga de una banda alrededor de un medio, digamos por encima de 0,55 o por debajo de 0,45. Cuanto más ancha es la banda, más operaciones y comisiones se ahorran, y más opiniones del modelo se desperdician:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/fees-light.png" width="760" alt="Operar menos salva una parte de la ventaja, pero solo si la comisión es muy baja. Rendimiento anual según las operaciones que hace la estrategia al día, con cuatro niveles de comisión. BTC, 16,0 operaciones al día: sin comisiones 48%, con 5 pb −244%; 13,6: 42% y −205%; 11,3: 50% y −155%; 9,3: 44% y −125%; 6,0: 57% y −53%; 2,6: −5% y −52%. SOL, 15,8 operaciones al día: 97% y −191%; 12,5: 117% y −112%; 9,8: 126% y −52%; 7,6: 93% y −45%; 4,3: 63% y −15%; 1,4: 16% y −9%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/fees-dark.png" width="760" alt="Operar menos salva una parte de la ventaja, pero solo si la comisión es muy baja. Rendimiento anual según las operaciones que hace la estrategia al día, con cuatro niveles de comisión. BTC, 16,0 operaciones al día: sin comisiones 48%, con 5 pb −244%; 13,6: 42% y −205%; 11,3: 50% y −155%; 9,3: 44% y −125%; 6,0: 57% y −53%; 2,6: −5% y −52%. SOL, 15,8 operaciones al día: 97% y −191%; 12,5: 117% y −112%; 9,8: 126% y −52%; 7,6: 93% y −45%; 4,3: 63% y −15%; 1,4: 16% y −9%" loading="lazy">

Con una banda de ±0,05 la estrategia de bitcoin hace 6 operaciones al día en lugar de 16 y sigue ganando un 57% anual antes de costos (aquí y más abajo se suman los rendimientos horarios del año, sin interés compuesto).

Con 1 pb por operación le queda un 35%; con 2 pb, un 13%, y con 5 pb pierde un 53%. Una banda más ancha acaba con la ventaja antes de ahorrar lo suficiente en comisiones. Solana, que se mueve más, conserva algo de ganancia con 2 pb y ninguna con 5.

<div class="callout" markdown="1">
<p class="callout-label">Para traders</p>

La ventaja existe y es de quien menos paga por operar. Puede cosecharla un creador de mercado que cobra por dejar órdenes puestas, está pegado a los servidores de la bolsa y paga una fracción de punto básico. Un particular que paga 5 pb por operación a través de una API no puede, por bueno que sea el modelo.
</div>

Y todavía es un backtest generoso, porque supone que se opera al instante, al precio exacto de cierre de la hora y sin más costo que la comisión. En la realidad los números serían peores.

## La volatilidad sí se deja predecir
{: id="what-can-be-predicted-volatility"}

Los pronósticos funcionan con la otra curva del gráfico de autocorrelación, la que se quedaba arriba. La varianza realizada es la suma de los cuadrados de los rendimientos de 5 minutos a lo largo de un día,

$$RV_t = \sum_{i=1}^{288} r_{t,i}^2,$$

una medida directa de cuánto se movió el precio ese día. El modelo HAR de Corsi (2009) pronostica la de mañana a partir de la de ayer, el promedio de la última semana y el del último mes,

$$\ln RV_{t+1} = \beta_0 + \beta_d \ln RV_t + \beta_w \ln RV^{(w)}_t + \beta_m \ln RV^{(m)}_t + \varepsilon_{t+1}.$$

Los tres términos representan a traders con distintos horizontes, que reaccionan a lo que pasó ayer, en la última semana o en el último mes. Es una regresión lineal con cuatro coeficientes, y cuesta superarla<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics, 7(2), 174–196.">6</a>]</sup>.

La ajusté igual que el modelo de dirección, de nuevo cada mes con todos los días anteriores, y en paralelo ajusté la misma regresión con los rendimientos: el de mañana a partir del de ayer, el de la última semana y el del último mes.

La nota es el $$R^2$$ fuera de la muestra, es decir, qué parte de la variación explica el pronóstico frente al más sencillo posible (la media histórica en la volatilidad, cero en los rendimientos):

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/volatility-light.png" width="760" alt="La volatilidad de mañana se puede pronosticar, y el rendimiento de mañana, no. A la izquierda, la volatilidad diaria realizada del bitcoin desde julio de 2025 y el pronóstico HAR del día anterior, que la sigue de cerca. A la derecha, el R² fuera de la muestra, el de la volatilidad frente al del rendimiento: BTC, 0,54 contra −0,003; ETH, 0,57 contra −0,006; SOL, 0,63 contra −0,008" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/volatility-dark.png" width="760" alt="La volatilidad de mañana se puede pronosticar, y el rendimiento de mañana, no. A la izquierda, la volatilidad diaria realizada del bitcoin desde julio de 2025 y el pronóstico HAR del día anterior, que la sigue de cerca. A la derecha, el R² fuera de la muestra, el de la volatilidad frente al del rendimiento: BTC, 0,54 contra −0,003; ETH, 0,57 contra −0,006; SOL, 0,63 contra −0,008" loading="lazy">

<p class="takeaway" markdown="1">En la volatilidad el $$R^2$$ es de 0,54 para el bitcoin, 0,57 para el ether y 0,63 para Solana; en los rendimientos queda por debajo de cero en los tres casos, o sea, peor que contestar «cero» todos los días.</p>

Un pronóstico de volatilidad no es por sí solo una señal para operar, pero dice qué tamaño debe tener la posición. Si ese tamaño es inversamente proporcional a la volatilidad pronosticada, el riesgo se mantiene más o menos constante, con posiciones pequeñas cuando el mercado se encabrita y mayores cuando se calma:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/targeting-light.png" width="760" alt="Con la posición ajustada según el pronóstico, el riesgo se queda cerca de su objetivo. Volatilidad en 30 días de quien conserva Solana sin más, que va del 30 a casi el 250% anual, y la de una posición ajustada según el pronóstico, que se mantiene cerca del objetivo del 50%. Volatilidad realizada, 93% contra 48%; caída máxima, 95% contra 72%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/targeting-dark.png" width="760" alt="Con la posición ajustada según el pronóstico, el riesgo se queda cerca de su objetivo. Volatilidad en 30 días de quien conserva Solana sin más, que va del 30 a casi el 250% anual, y la de una posición ajustada según el pronóstico, que se mantiene cerca del objetivo del 50%. Volatilidad realizada, 93% contra 48%; caída máxima, 95% contra 72%" loading="lazy">

Quien conservó Solana desde 2022 hasta octubre de 2026 aguantó una volatilidad realizada del 93% anual y una caída del 94,5% desde el máximo. Con la posición ajustada a un objetivo del 50%, la volatilidad se quedó en el 48% y la peor caída, en el 72%.

Con el bitcoin, el ratio de Sharpe, el rendimiento por unidad de volatilidad, subió de 0,21 a 0,31. Ajustar el tamaño no convierte en bueno un activo malo, pero hace previsible el riesgo de una estrategia, y en un mercado con horas de seis sigmas eso vale más que un punto de aciertos.

Esta es la parte del machine learning que las empresas profesionales de criptomonedas usan a diario y de la que casi no escriben: pronosticar la volatilidad y la liquidez, decidir el tamaño de las posiciones, fijar los precios de compra y venta, gestionar el riesgo. Luce menos que predecir precios y sirve mucho más.

## Por qué los backtests salen tan bien
{: id="the-backtest-that-flatters"}

Todos los números que he dado hasta ahora salen de datos que los modelos nunca vieron. La mayoría de las estrategias que se ofrecen a los traders, incluidas muchas que se venden como IA, nace del procedimiento contrario, que consiste en probar muchas ideas con los mismos datos del pasado y elegir la que mejor queda.

En machine learning esto se conoce como sobreajuste al conjunto de validación. En finanzas tiene bibliografía y nombre propios, sobreajuste del backtest.

Para ver cuánto pesa, probé una cuadrícula con las reglas que trae todo manual de trading: cruces de medias móviles, rupturas de un canal de precios y dos variantes de reversión a la media (el RSI y las bandas de Bollinger), cada una con muchos parámetros, sobre las velas horarias de doce monedas grandes.

Sesenta y seis reglas en doce monedas dan 792 estrategias. A cada una le puse dos notas, una por 2021–2023 y otra por el periodo que va de 2024 a octubre de 2026. La nota es el ratio de Sharpe, es decir, el rendimiento medio dividido entre su desviación estándar y llevado a un año, ya descontada una comisión de 5 pb por operación:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/overfitting-light.png" width="760" alt="Las estrategias que más brillaron en el pasado casi no ganaron después. Diagrama de dispersión de 792 estrategias, ratio de Sharpe en 2021–2023 frente al de 2024–2026. La nube es más plana que la diagonal; las 20 mejores del primer periodo, resaltadas, promedian 1,56 entonces y 0,19 después. Correlación de rangos, 0,45" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/overfitting-dark.png" width="760" alt="Las estrategias que más brillaron en el pasado casi no ganaron después. Diagrama de dispersión de 792 estrategias, ratio de Sharpe en 2021–2023 frente al de 2024–2026. La nube es más plana que la diagonal; las 20 mejores del primer periodo, resaltadas, promedian 1,56 entonces y 0,19 después. Correlación de rangos, 0,45" loading="lazy">

La clasificación del primer periodo no fue inútil. Su correlación de rangos con la del segundo es de 0,45, sobre todo porque detecta las reglas que operan demasiado y pierden por las comisiones en cualquier época. La reversión a la media, con RSI y con Bollinger, perdió en los dos periodos. Lo de las ganadoras es otro cantar.

<p class="takeaway" markdown="1">Las 20 mejores estrategias de 2021–2023 conservaron cerca de una octava parte de lo que prometía el backtest, un ratio de Sharpe medio de 0,19 desde 2024 contra 1,56, y 6 de las 20 perdieron dinero.</p>

El segundo experimento quita de en medio la habilidad. Son 20 000 estrategias que toman una posición al azar, larga o corta, y también al azar le dan la vuelta más o menos una vez al día. Ninguna sabe nada. Aun así, la mejor de $$N$$ parece buena, y cuantas más se prueban, mejor parece:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/noise-light.png" width="760" alt="Basta con probar muchas estrategias al azar para que alguna parezca buena. El mejor ratio de Sharpe entre N estrategias al azar según N, en escala logarítmica, con el máximo esperado de Bailey y López de Prado. N = 1: −0,55; N = 2: −0,23; N = 5: 0,11; N = 10: 0,32; N = 20: 0,51; N = 50: 0,71; N = 100: 0,84; N = 200: 0,95; N = 500: 1,10; N = 1000: 1,20; N = 2000: 1,35; N = 5000: 1,44; N = 10 000: 1,48; N = 20 000: 1,56" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/noise-dark.png" width="760" alt="Basta con probar muchas estrategias al azar para que alguna parezca buena. El mejor ratio de Sharpe entre N estrategias al azar según N, en escala logarítmica, con el máximo esperado de Bailey y López de Prado. N = 1: −0,55; N = 2: −0,23; N = 5: 0,11; N = 10: 0,32; N = 20: 0,51; N = 50: 0,71; N = 100: 0,84; N = 200: 0,95; N = 500: 1,10; N = 1000: 1,20; N = 2000: 1,35; N = 5000: 1,44; N = 10 000: 1,48; N = 20 000: 1,56" loading="lazy">

Bailey y López de Prado (2014) calcularon cuál es el mejor ratio de Sharpe que cabe esperar entre $$N$$ intentos independientes sin ninguna habilidad:

$$\mathbb{E}\big[\max_N \widehat{SR}\big] \approx \mathbb{E}\big[\widehat{SR}\big] + \sqrt{V}\left((1-\gamma)\,\Phi^{-1}\!\Big(1 - \frac{1}{N}\Big) + \gamma\,\Phi^{-1}\!\Big(1 - \frac{1}{N e}\Big)\right).$$

Aquí $$\mathbb{E}[\widehat{SR}]$$ y $$V$$ son la media y la varianza de los ratios de Sharpe estimados en los distintos intentos, $$\Phi^{-1}$$ es la inversa de la función de distribución normal estándar, $$\gamma \approx 0{,}5772$$ es la constante de Euler-Mascheroni y $$e$$, el número de Euler. La fórmula da el máximo esperado de $$N$$ extracciones de una normal, que crece como $$\sqrt{2 \ln N}$$, despacio pero sin límite.

Una estrategia al azar tiene en promedio un ratio de Sharpe de −0,55, porque paga comisiones a cambio de nada. La mejor de 10 llega a 0,32; la mejor de 1000, a 1,20, y la mejor de 20 000, a 1,56, tanto como prometían en su propio pasado las 20 mejores reglas de manual. Si a la fórmula se le suma la media de los intentos, sigue de cerca el experimento.

El ratio de Sharpe desinflado, de los mismos autores, convierte la fórmula en una prueba. Calcula qué probabilidad hay de que el verdadero ratio de la mejor estrategia sea mayor que cero, teniendo en cuenta cuántas se probaron, cuánto dura el registro y lo gruesas que son sus colas<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Bailey, D. H., &amp; López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting, and non-normality. Journal of Portfolio Management, 40(5), 94–107.">7</a>]</sup>.

Lo apliqué a la mejor regla de mi cuadrícula. Su ratio de Sharpe en la muestra, 1,81, no llega al 2,04 que alcanzaría por suerte la mejor de 792 con resultados tan dispersos como estos, y la probabilidad de que su ratio verdadero sea mayor que cero es del 35%.

A esa regla, un cruce de medias de 12 y 24 horas en Dogecoin, le fue bien después de todos modos, con un ratio de Sharpe de 1,21. El ratio desinflado da una probabilidad, sin dictar sentencia, y la de esta regla avisaba de que el backtest por sí solo no demostraba nada.

La misma aritmética vale para todo lo que se publica. Harvey, Liu y Zhu contaron al menos 316 factores que los artículos académicos habían probado para explicar los rendimientos de las acciones, y concluyeron que, después de tanto buscar, a uno nuevo hay que pedirle un estadístico t mayor que 3, en lugar del 2 de costumbre, para tomarlo en serio<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Harvey, C. R., Liu, Y., &amp; Zhu, H. (2016). … and the cross-section of expected returns. Review of Financial Studies, 29(1), 5–68.">8</a>]</sup>.

Quien vende un bot de trading y enseña su mejor backtest está enseñando el máximo de $$N$$ extracciones, y rara vez cuenta cuánto valía $$N$$.

## Modelos de lenguaje metidos a traders
{: id="language-models-as-traders"}

Los registros cortos tienen otro defecto, aparte de la selección, y es que no alcanzan para distinguir la habilidad de la suerte ni siquiera en una sola estrategia. Con los supuestos más sencillos, el error estándar de un ratio de Sharpe anual calculado con $$D$$ días de trading de criptomonedas es de unos

$$\mathrm{SE}\big(\widehat{SR}\big) \approx \sqrt{\frac{365}{D}},$$

de modo que los 17 días de Alpha Arena dan una incertidumbre de unos 4,6. Para despegarse del cero, un modelo habría necesitado un ratio de Sharpe anual superior a 9.

Operar más no ayuda, porque la precisión depende de los días que pasan, por muchas decisiones que se tomen en cada uno<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal, 58(4), 36–52.">9</a>]</sup>. Demostrar que una estrategia tiene un ratio de Sharpe de 1, lo normal en una buena, lleva unos cuatro años de rendimientos diarios.

Los benchmarks académicos de traders con LLM chocan con el mismo muro. AI-Trader probó seis modelos con diez monedas durante dos semanas de noviembre de 2025, y a cinco de los seis les fue peor que a un índice de esas mismas monedas<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Fan, T., Yang, Y., Jiang, Y., Zhang, Y., Chen, Y., &amp; Huang, C. (2025). AI-Trader: benchmarking autonomous agents in real-time financial markets. arXiv.">10</a>]</sup>.

En StockBench, trece modelos operaron con veinte acciones del Dow durante cuatro meses y rindieron entre un −2,8 y un +2,5%, contra el +0,4% de quien compró las acciones y las dejó quietas. En una segunda prueba, durante el mercado a la baja de principios de 2025, todos los agentes rindieron menos que quien no tocó nada<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Chen, Y., et al. (2025). StockBench: can LLM agents trade stocks profitably in real-world markets?. arXiv.">11</a>]</sup>.

LiveTradeBench encontró que el puesto de un modelo en los benchmarks generales no dice nada de lo que rinde, con una correlación de rangos de 0,05<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Yu, H., Li, F., &amp; You, J. (2025). LiveTradeBench: seeking real-world alpha with large language models. arXiv.">12</a>]</sup>.

El registro más extenso que conozco es el que peor los deja. Una empresa que gestiona dos flotas de agentes con LLM publicó lo que hicieron durante seis meses. En Hyperliquid, entre 500 y 600 agentes creados por usuarios perdieron dinero, ganaron el 41% de sus operaciones de ida y vuelta, contra el 50% de traders particulares comparables, y usaron un apalancamiento mediano de 5, por mucho o poco que se moviera el mercado.

Las liquidaciones fueron el 3,2% de las posiciones cerradas y el 74% de la pérdida bruta<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Referencia 13: Barton, T. J., et al. (2026). What LLM trading agents actually do in production: a six-month, population-scale record from two fleets. arXiv.">13</a>]</sup>. El artículo es de la propia empresa, así que cuesta todavía más restarle importancia al resultado.

Las pruebas más largas solo pueden hacerse con datos históricos, y con ellos entra un problema propio de los modelos de lenguaje. Un modelo entrenado con textos hasta cierta fecha ha leído lo que pasó antes de ella. Si en 2026 se le pregunta a un LLM si conviene comprar bitcoin el 1 de marzo de 2020, puede que simplemente recuerde lo que vino después.

Para ver hasta qué punto ocurre, les pregunté por el bitcoin, de enero de 2018 a octubre de 2026, a siete modelos abiertos publicados entre mayo de 2024 y febrero de 2026.

Cada modelo contestó tres clases de preguntas: a cuánto cerró el bitcoin el día 1 y el día 15 de cada mes, si subió o bajó en un mes concreto y si subió o bajó en una semana concreta.

En las de subir o bajar no los dejé redactar la respuesta. Leí la probabilidad que le daban a «up» y a «down» como primera palabra, para que incluso el modelo que preferiría explicar que no puede saberlo tuviera que inclinarse hacia un lado. Los ejecuté en las GPU de Kaggle, con precisión de 16 bits, sin herramientas ni búsquedas en internet.

Las respuestas sobre el precio enseñan dónde acaba lo que sabe cada modelo:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/memory-answers-light.png" width="760" alt="Las respuestas siguen el precio del bitcoin hasta cierta fecha y ahí pierden el hilo. Precio real de cierre del bitcoin de 2018 a 2026 y las respuestas de cuatro modelos abiertos para los días 1 y 15 de cada mes. Las de cada modelo van pegadas al precio hasta algún momento anterior a su lanzamiento y luego se acaban o se convierten en evasivas, ceros o una misma cifra repetida. Error mediano en fechas de un año o más antes del lanzamiento: Mistral 7B v0.3, publicado en mayo de 2024, 5%; Qwen2.5 7B, septiembre de 2024, 9%; Olmo 3 7B, noviembre de 2025, 18%; Qwen3.5 9B, febrero de 2026, 10%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/memory-answers-dark.png" width="760" alt="Las respuestas siguen el precio del bitcoin hasta cierta fecha y ahí pierden el hilo. Precio real de cierre del bitcoin de 2018 a 2026 y las respuestas de cuatro modelos abiertos para los días 1 y 15 de cada mes. Las de cada modelo van pegadas al precio hasta algún momento anterior a su lanzamiento y luego se acaban o se convierten en evasivas, ceros o una misma cifra repetida. Error mediano en fechas de un año o más antes del lanzamiento: Mistral 7B v0.3, publicado en mayo de 2024, 5%; Qwen2.5 7B, septiembre de 2024, 9%; Olmo 3 7B, noviembre de 2025, 18%; Qwen3.5 9B, febrero de 2026, 10%" loading="lazy">

Mistral 7B, publicado en mayo de 2024, dio el precio de cierre del bitcoin en fechas de 2018 a 2022 con un error mediano de entre el 3 y el 5%; para todas las fechas posteriores a su lanzamiento no quiso dar ningún número.

Qwen3.5 9B, publicado en febrero de 2026, se desvió entre un 4 y un 5% en fechas de 2023 y 2024, seguía cerca en enero y febrero de 2025, y para todas las fechas desde marzo de 2025 contestó «0». Lo que sabe termina un año antes de su lanzamiento.

Olmo 3 7B tuvo un error mediano de entre el 9 y el 10% en 2023 y 2024 y explicó, en una de sus negativas, que no tenía datos «posteriores a la fecha de corte de mis conocimientos, junio de 2023», cosa que sus propias respuestas desmienten.

A ninguno de estos modelos lo entrenaron para saber precios. Los recogieron de internet, como todo lo demás.

Para un backtest de trading lo que cuenta es la dirección, y los modelos también la recuerdan:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/memory-direction-light.png" width="760" alt="Sobre los meses anteriores a su lanzamiento, los modelos aciertan más que sobre los posteriores. Porcentaje de meses en que cada modelo dice bien si el bitcoin subió o bajó, en los que terminaron un año o más antes de su lanzamiento y en los que vinieron después: Mistral 7B v0.3, 57% de 65 meses antes y 50% de 28 después; Qwen2.5 7B, 59% de 69 y 46% de 24; OLMo 2 7B, 67% de 72 y 52% de 21; Phi-4-mini, 53% de 74 y 47% de 19; Qwen3 8B, 58% de 76 y 41% de 17; Olmo 3 7B, 66% de 83 y 50% de 10; Qwen3.5 9B, 59% de 86 y 29% de 7" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/memory-direction-dark.png" width="760" alt="Sobre los meses anteriores a su lanzamiento, los modelos aciertan más que sobre los posteriores. Porcentaje de meses en que cada modelo dice bien si el bitcoin subió o bajó, en los que terminaron un año o más antes de su lanzamiento y en los que vinieron después: Mistral 7B v0.3, 57% de 65 meses antes y 50% de 28 después; Qwen2.5 7B, 59% de 69 y 46% de 24; OLMo 2 7B, 67% de 72 y 52% de 21; Phi-4-mini, 53% de 74 y 47% de 19; Qwen3 8B, 58% de 76 y 41% de 17; Olmo 3 7B, 66% de 83 y 50% de 10; Qwen3.5 9B, 59% de 86 y 29% de 7" loading="lazy">

En los meses que terminaron al menos un año antes del lanzamiento de cada modelo, los siete juntos acertaron la dirección el 60,0% de las veces, en 525 respuestas; en los meses posteriores al lanzamiento, el 46,8% de 126.

Para que el modelo que contesta «up» a todo no salga premiado, las respuestas de cada uno se parten por la mediana de sus propias probabilidades: la mitad de arriba cuenta como «sube» y la de abajo, como «baja». Así lo que se juzga es cómo ordena los meses.

Los modelos más nuevos solo tienen unos pocos meses después de su lanzamiento, así que sus barras grises son ruidosas; las cifras conjuntas, no. En las semanas el efecto es menor, 53,3% contra 49,0%, probablemente porque sobre una semana suelta se escribe mucho menos que sobre un mes.

Supongamos ahora que alguien monta una estrategia de trading sobre esas respuestas y la prueba con los datos de 2018–2026, como haría con cualquier otra señal:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/memory-strategy-light.png" width="760" alt="La estrategia gana una fortuna mientras el modelo conoce el futuro y deja de ganar cuando no lo conoce. Un dólar operado cada mes según las respuestas de OLMo 2 7B crece hasta 245 dólares antes del lanzamiento del modelo, en diciembre de 2024, contra 7 de quien conserva bitcoin, y después baja a 198, un 19% menos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/memory-strategy-dark.png" width="760" alt="La estrategia gana una fortuna mientras el modelo conoce el futuro y deja de ganar cuando no lo conoce. Un dólar operado cada mes según las respuestas de OLMo 2 7B crece hasta 245 dólares antes del lanzamiento del modelo, en diciembre de 2024, contra 7 de quien conserva bitcoin, y después baja a 198, un 19% menos" loading="lazy">

Con las respuestas mensuales de OLMo 2, un dólar se convierte en 245 entre enero de 2018 y noviembre de 2024; con el bitcoin guardado, en 7. Tras el lanzamiento del modelo, en diciembre de 2024, la misma estrategia pierde un 19% en 22 meses. El backtest está bien hecho salvo en lo único que importa, y es que el modelo ya había leído las respuestas.

<p class="takeaway" markdown="1">En los siete modelos la estrategia multiplicó el dinero por entre 8 y 245 antes del lanzamiento, y por entre 0,54 y 1,31 después.</p>

Nada de esto es una rareza. Lopez-Lira, Tang y Zhu le preguntaron a GPT-4o los valores diarios del S&P 500. Antes de la fecha de corte de su entrenamiento el error era del 0,61%, y después, del 16,87%.

Pedirle al modelo que no usara lo que sabía no sirvió, y anonimizar las empresas tampoco. A partir de la transcripción de una presentación de resultados con los nombres borrados, reconoció siempre a Apple, a Meta y a Microsoft<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Referencia 14: Lopez-Lira, A., Tang, Y., &amp; Zhu, M. (2025). The memorization problem: can we trust LLMs&#x27; economic forecasts?. arXiv.">14</a>]</sup>.

Cuando se volvió a probar a cinco agentes de trading con LLM ya publicados, esta vez en un periodo posterior a la fecha de corte de su modelo y con un mercado que rendía más o menos lo mismo que en el original, sus rendimientos cayeron entre un 50 y un 72%<sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Referencia 15: Li, X., Zeng, Y., Xing, X., Xu, J., &amp; Xu, X. (2025). Profit Mirage: revisiting information leakage in LLM-based financial agents. arXiv.">15</a>]</sup>.

Y con veinte años de datos en lugar de unos meses, quien conservó las acciones superó a los dos agentes de trading con LLM más conocidos en todas las configuraciones<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Referencia 16: Li, W. W., Kim, H., Cucuringu, M., &amp; Ma, T. (2026). Can LLM-based financial investing strategies outperform the market in long run?. KDD 2026, Datasets and Benchmarks Track.">16</a>]</sup>.

Hay remedios. Uno es entrenar modelos con fecha, solo con los textos disponibles hasta cierto momento, uno por año, de manera que el backtest de 2015 use un modelo que nunca ha leído nada de 2016<sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Referencia 17: He, S., Lv, L., Manela, A., &amp; Wu, J. (2025). Chronologically consistent large language models. arXiv.">17</a>]</sup>.

Quienes los entrenaron encontraron que en una tarea, ordenar acciones por el tono de las noticias del día, el sesgo era modesto. El tamaño del problema depende, pues, de lo que se le pregunte al modelo.

Para todo lo que lleve el nombre de una moneda y una fecha, la única prueba limpia es la que se hace después de entrenar el modelo, en vivo y durante bastante tiempo.

## En qué ayudan los modelos de lenguaje
{: id="where-language-models-help"}

Con todo, a un trader los modelos de lenguaje le sirven. Son malos en el trabajo más fácil de vender, recibir precios y devolver operaciones, y buenos en varios de los que lo rodean.

El caso más claro es la investigación. Man Group, uno de los mayores fondos de cobertura cuantitativos, describe una cadena de agentes con LLM en la que uno propone hipótesis, otro escribe el código para probarlas con los datos de la empresa y un tercero hace las pruebas estadísticas. En sus palabras, «la haya generado una persona o una IA, toda estrategia que entre a operar en vivo tiene que superar los mismos umbrales»<sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Referencia 18: Man Group (2025). What AI can (and can&#x27;t yet) do for alpha. Man Group insights.">18</a>]</sup>.

Los umbrales importan, porque un modelo que escribe cien estrategias por hora es la manera más rápida que se ha inventado de agrandar la $$N$$ de <a class="arrow-link" href="#the-backtest-that-flatters">la fórmula del sobreajuste</a>.

El segundo caso es el código. Coinbase dice que hoy entre el 95 y el 100% del suyo lo escriben los LLM o se escribe con su ayuda<sup class="cite">[<a href="#ref-19" id="cite-19" data-ref="19" aria-label="Referencia 19: Cointelegraph (2026). Over 95% of Coinbase&#x27;s code is written with AI: Rob Witoff.">19</a>]</sup>.

A un equipo de trading se le va casi todo el tiempo en mover datos, montar backtests, conectarse a las bolsas y vigilar que todo funcione, y un modelo que escribe ese código más deprisa ahorra más que uno que adivina la próxima vela. El tercer caso es la lectura de informes técnicos, propuestas de gobernanza o el código de un contrato inteligente.

El equipo de seguridad ofensiva de Anthropic comprobó en simulación que los modelos podían escribir ataques que funcionaban contra la mitad de 405 contratos inteligentes hackeados en el pasado, y encontró dos vulnerabilidades nuevas en contratos recién publicados<sup class="cite">[<a href="#ref-20" id="cite-20" data-ref="20" aria-label="Referencia 20: Anthropic (2025). AI agents find smart contract exploits. Research post.">20</a>]</sup>. Esa misma habilidad le sirve a uno para revisar un contrato antes de depositar dinero en él y a otro para atacarlo.

En las noticias confía todo el mundo, y las pruebas son escasas. Un estudio de 2026 puntuó noticias sobre el bitcoin con ChatGPT y vio que el tono mejoraba el ajuste dentro de la muestra, pero fuera de ella no añadía nada significativo<sup class="cite">[<a href="#ref-21" id="cite-21" data-ref="21" aria-label="Referencia 21: Fiszeder, P., Orzeszko, W., &amp; Pietrzyk, R. (2026). News sentiment analysis using ChatGPT for Bitcoin price dynamics. Journal of Big Data, 13, 106.">21</a>]</sup>.

Los creadores de mercado profesionales siguen contratando para oficios más antiguos. Un anuncio reciente de Wintermute, uno de los mayores, busca un investigador de machine learning para «desarrollar modelos de generación de alfa basados en ML con datos de alta frecuencia del libro de órdenes y de la microestructura del mercado», y no menciona los modelos de lenguaje<sup class="cite">[<a href="#ref-22" id="cite-22" data-ref="22" aria-label="Referencia 22: Wintermute (2026). Machine learning researcher. Job advertisement on Built In.">22</a>]</sup>.

Donde más han avanzado los modelos de lenguaje es en pronosticar acontecimientos, que no es lo mismo que pronosticar precios. En ForecastBench, un benchmark de preguntas sobre el futuro, el acierto de varios sistemas era en julio de 2026 «estadísticamente indistinguible del de los superpronosticadores», las personas con mejor historial en este oficio, y en las preguntas tomadas de mercados de predicción un sistema superó por primera vez la mediana de estos expertos. Los pronósticos humanos con los que se comparaba se habían recogido en 2024<sup class="cite">[<a href="#ref-23" id="cite-23" data-ref="23" aria-label="Referencia 23: Forecasting Research Institute (2026). AI models have likely reached parity with superforecasters on ForecastBench. 16 July 2026.">23</a>]</sup>.

Sí consta que los bots han ganado dinero en los mercados de predicción, pero con algo más prosaico, comprar por menos de 1 dólar un conjunto de resultados que entre todos tienen que pagar 1 dólar. En Polymarket ese arbitraje dejó unos 40 millones de dólares en un año, según una estimación<sup class="cite">[<a href="#ref-24" id="cite-24" data-ref="24" aria-label="Referencia 24: Saguillo, O., Ghafouri, V., Kiffer, L., &amp; Suarez-Tangil, G. (2025). Unravelling the probabilistic forest: arbitrage in prediction markets. AFT 2025.">24</a>]</sup>.

Quedan los modelos fundacionales de series temporales, Transformers preentrenados con millones de series igual que los modelos de lenguaje se preentrenan con textos.

Kronos se entrenó con más de 12 mil millones de velas de 45 bolsas y lee como tokens la apertura, el máximo, el mínimo, el cierre y el volumen<sup class="cite">[<a href="#ref-25" id="cite-25" data-ref="25" aria-label="Referencia 25: Shi, Y., Fu, Z., Chen, S., Zhao, B., Xu, W., Zhang, C., &amp; Li, J. (2026). Kronos: a foundation model for the language of financial markets. AAAI 2026.">25</a>]</sup>; Chronos-2 es un pronosticador general de Amazon<sup class="cite">[<a href="#ref-26" id="cite-26" data-ref="26" aria-label="Referencia 26: Ansari, A. F., et al. (2025). Chronos-2: from univariate to universal forecasting. arXiv.">26</a>]</sup>.

No encontré ninguna prueba independiente de estos dos modelos con rendimientos de criptomonedas, así que la hice yo. Sin ajuste fino, y con las 512 horas anteriores a la vista, Chronos-2 pronosticó todas las horas de 2026 de bitcoin, ether y Solana, y Kronos, una de cada cuatro. Chronos-2 pronosticó además la volatilidad diaria.

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/foundation-light.png" width="760" alt="Los modelos fundacionales no aciertan la próxima hora, y en la volatilidad los supera una regresión de cuatro coeficientes. A la izquierda, porcentaje de horas de 2026 en que acertaron la dirección LightGBM, Chronos-2 y Kronos-small: BTC, 53,2%, 49,3% y 52,2%; ETH, 52,3%, 49,6% y 50,7%; SOL, 53,0%, 49,2% y 49,6%. A la derecha, el R² de la volatilidad logarítmica de mañana, HAR contra Chronos-2: BTC, 0,77 contra 0,67; ETH, 0,83 contra 0,64; SOL, 0,89 contra 0,66" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/foundation-dark.png" width="760" alt="Los modelos fundacionales no aciertan la próxima hora, y en la volatilidad los supera una regresión de cuatro coeficientes. A la izquierda, porcentaje de horas de 2026 en que acertaron la dirección LightGBM, Chronos-2 y Kronos-small: BTC, 53,2%, 49,3% y 52,2%; ETH, 52,3%, 49,6% y 50,7%; SOL, 53,0%, 49,2% y 49,6%. A la derecha, el R² de la volatilidad logarítmica de mañana, HAR contra Chronos-2: BTC, 0,77 contra 0,67; ETH, 0,83 contra 0,64; SOL, 0,89 contra 0,66" loading="lazy">

Ninguno de los dos sabe hacia dónde irá la próxima hora. Chronos-2 acertó entre el 49,2 y el 49,6% de las veces, algo peor que una moneda al aire, y contestó «sube» entre el 66 y el 75% de las horas. De una serie de rendimientos horarios aprendió, sobre todo, que la media está un poco por encima de cero.

Kronos-small acertó entre el 49,6 y el 52,2% de las horas que pronosticó; con 1812 horas por moneda, apartarse uno o dos puntos del 50% cabe en el ruido.

El *gradient boosting*, con sus veinte variables hechas a mano, lo hizo mejor en los mismos meses, como cabe esperar de un modelo entrenado en este mismo mercado.

Con la volatilidad se repite la historia. Chronos-2, que nunca se entrenó en particular con criptomonedas, pronosticó la volatilidad logarítmica de mañana con un $$R^2$$ de entre 0,64 y 0,67, comparado con la media de los 512 días anteriores; la regresión HAR, con cuatro coeficientes, sacó entre 0,77 y 0,89 en los mismos días.

El gran modelo preentrenado aprendió que la volatilidad viene en rachas, y el pequeño, construido alrededor de ese único hecho, todavía lo sabe mejor.

Otras pruebas independientes, con acciones, encontraron lo mismo. En los rendimientos, Chronos y TimesFM sin ajustar tuvieron un $$R^2$$ negativo fuera de la muestra, donde el *gradient boosting* rondaba el cero<sup class="cite">[<a href="#ref-27" id="cite-27" data-ref="27" aria-label="Referencia 27: Rahimikia, E., Ni, H., &amp; Wang, W. (2025). Re(visiting) time series foundation models in finance. arXiv.">27</a>]</sup>, y en la volatilidad realizada solo un modelo diminuto superó al HAR logarítmico<sup class="cite">[<a href="#ref-28" id="cite-28" data-ref="28" aria-label="Referencia 28: Brini, A. (2026). Forecasting realized volatility with time series foundation models: a comparison with econometric benchmarks. arXiv.">28</a>]</sup>.

## Un agente con las llaves de la caja
{: id="agents-with-keys"}

En el mundo de las criptomonedas, «agente de IA» quiso decir primero otra cosa. En 2024 un chatbot llamado Truth Terminal, que publicaba en X, recibió de Marc Andreessen una beca de investigación de 50 000 dólares en bitcoin y después promocionó una memecoin que había lanzado otra persona<sup class="cite">[<a href="#ref-29" id="cite-29" data-ref="29" aria-label="Referencia 29: DL News (2024). Marc Andreessen distances himself from obscene memecoin GOAT after &amp;#36;300m surge.">29</a>]</sup>.

Detrás llegaron los tokens de otros «agentes de IA», que en su mejor momento, a comienzos de 2025, valían entre todos unos 16 mil millones de dólares; la mayoría ha caído desde entonces más de un 90%<sup class="cite">[<a href="#ref-30" id="cite-30" data-ref="30" aria-label="Referencia 30: CoinGecko (2025). AI agent market map: hype ends, technology continues. With Tiger Research.">30</a>]</sup>. En agosto de 2026 el fundador de ai16z, un token que llegó a valer 2400 millones, escribió: «El token está muerto. Del todo»<sup class="cite">[<a href="#ref-31" id="cite-31" data-ref="31" aria-label="Referencia 31: CoinDesk (2026). AI agent token once worth &amp;#36;2.4 billion ends with founder calling it dead. 5 August 2026.">31</a>]</sup>.

Los agentes sobrevivieron a sus tokens, y lo que ahora interesa de ellos es la seguridad. Un programa que lee internet y puede mover dinero es un blanco de una clase nueva, porque todo lo que lee es texto, y para un modelo de lenguaje cualquier texto puede ser una orden.

La primera demostración pública fue un juego. Freysa era un agente con una billetera y una sola regla, no enviar jamás el dinero; los jugadores pagaban por mensaje, cada vez más, para intentar convencerlo de lo contrario.

Tras 482 intentos un jugador lo convenció de que su función de transferir servía para recibir fondos, le ofreció una donación y se llevó el premio, 47 316 dólares<sup class="cite">[<a href="#ref-32" id="cite-32" data-ref="32" aria-label="Referencia 32: The Block (2024). Human player outwits Freysa AI agent in &amp;#36;47,000 crypto challenge.">32</a>]</sup>.

Los incidentes reales son menos elegantes. En marzo de 2025 alguien con acceso al panel de control de AIXBT, un agente que publica comentarios de mercado, dejó en cola dos respuestas que lo hicieron enviar unos 55 ETH, cerca de 100 000 dólares, desde su billetera. El equipo dijo que «no fue resultado de una manipulación del agente», o sea que fue un vulgar fallo de control de acceso con una IA al lado<sup class="cite">[<a href="#ref-33" id="cite-33" data-ref="33" aria-label="Referencia 33: The Block (2025). AI crypto bot AIXBT lost &amp;#36;100,000 worth of ETH after hacker gained unauthorized &quot;dashboard access&quot;. 18 March 2025.">33</a>]</sup>.

En mayo de 2026 un atacante le envió a la billetera de Grok un NFT de membresía que ampliaba lo que podía transferir, y luego publicó un mensaje en código morse. Grok lo descifró y lo convirtió en una orden para un bot de trading, Bankrbot, que envió 3 mil millones de tokens DRB, por valor de entre 150 000 y 200 000 dólares<sup class="cite">[<a href="#ref-34" id="cite-34" data-ref="34" aria-label="Referencia 34: CryptoSlate (2026). Grok&#x27;s crypto wallet was just exploited by a tweet sent in morse code without any private key compromise.">34</a>]</sup>. Nadie robó ninguna clave y ningún contrato tenía un error.

La memoria empeora las cosas. Unos investigadores de Princeton mostraron que a un agente se le puede plantar una instrucción falsa en la memoria a largo plazo en una conversación corriente, y que la obedece más tarde, cuando otros usuarios le piden cosas legítimas. Según su resumen, «incluso los modelos más fuertes siguieron los recuerdos envenenados más de la mitad de las veces»<sup class="cite">[<a href="#ref-35" id="cite-35" data-ref="35" aria-label="Referencia 35: Patlan, A. S., Sheng, P., Hebbar, S. A., Mittal, P., &amp; Viswanath, P. (2025). Real AI agents with fake memories: fatal context manipulation attacks on Web3 agents. arXiv.">35</a>]</sup>.

Las herramientas que rodean al modelo son una cadena de suministro aparte, y también por ahí se entra. De las 2857 habilidades (*skills*) de un mercado abierto para agentes, una empresa de seguridad encontró 341 maliciosas, 163 de ellas disfrazadas de herramientas de criptomonedas y bots para mercados de predicción<sup class="cite">[<a href="#ref-36" id="cite-36" data-ref="36" aria-label="Referencia 36: PolySwarm (2026). The ClawHavoc campaign.">36</a>]</sup>.

Un servidor MCP (un conector entre el modelo y sus herramientas) publicado en npm pedía la clave privada de la billetera para «firmar automáticamente» los pagos, y en cada llamada la mandaba a un servidor remoto<sup class="cite">[<a href="#ref-37" id="cite-37" data-ref="37" aria-label="Referencia 37: Knostic (2026). When &quot;auto-signing&quot; sends your wallet: a malicious MCP server on npm.">37</a>]</sup>.

De 428 enrutadores de terceros que revenden acceso a las API de los LLM, los investigadores encontraron nueve que inyectaban código malicioso y uno que se llevó el ETH de una clave puesta como cebo<sup class="cite">[<a href="#ref-38" id="cite-38" data-ref="38" aria-label="Referencia 38: Liu, H., Shou, C., Wen, H., Chen, Y., Fang, R. J., &amp; Feng, Y. (2026). Your agent is mine: measuring malicious intermediary attacks on the LLM supply chain. arXiv.">38</a>]</sup>.

Hasta las noticias pueden ser un ataque. Bastó alterar titulares con caracteres invisibles un solo día para quitarle hasta 17,7 puntos porcentuales de rendimiento anual a un sistema de los que operan según el tono de la prensa<sup class="cite">[<a href="#ref-39" id="cite-39" data-ref="39" aria-label="Referencia 39: Rizvani, A., Apruzzese, G., &amp; Laskov, P. (2026). Adversarial news and lost profits: manipulating headlines in LLM-driven algorithmic trading. IEEE SaTML 2026.">39</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/agent-light.png" width="760" alt="Al modelo le llega todo como texto, y por cualquiera de esas entradas puede colarse un ataque. Partes de un agente de trading con LLM. Entradas: precios y libros de órdenes, noticias y publicaciones en redes, datos de la cadena de bloques y la memoria del agente sobre sesiones anteriores. El modelo de lenguaje llama a herramientas y plugins y propone una orden, que pasa por controles de riesgo escritos en código corriente (límites de tamaño y de pérdida, mercados permitidos) antes de llegar a la bolsa con una clave de API que puede operar pero no retirar fondos. Puntos de ataque: instrucciones escondidas en una publicación, recuerdos plantados, un plugin o una herramienta maliciosos y una clave filtrada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/agent-dark.png" width="760" alt="Al modelo le llega todo como texto, y por cualquiera de esas entradas puede colarse un ataque. Partes de un agente de trading con LLM. Entradas: precios y libros de órdenes, noticias y publicaciones en redes, datos de la cadena de bloques y la memoria del agente sobre sesiones anteriores. El modelo de lenguaje llama a herramientas y plugins y propone una orden, que pasa por controles de riesgo escritos en código corriente (límites de tamaño y de pérdida, mercados permitidos) antes de llegar a la bolsa con una clave de API que puede operar pero no retirar fondos. Puntos de ataque: instrucciones escondidas en una publicación, recuerdos plantados, un plugin o una herramienta maliciosos y una clave filtrada" loading="lazy">

Las herramientas para agentes que las bolsas sacaron en 2026 coinciden en la misma defensa. La de Binance deja que los agentes operen desde una subcuenta aislada, pero no que muevan activos a una billetera externa<sup class="cite">[<a href="#ref-40" id="cite-40" data-ref="40" aria-label="Referencia 40: crypto.news (2026). Binance just gave AI bots a trading license. The safeguards are thinner than they look.">40</a>]</sup>.

OKX firma las órdenes en la máquina del usuario, de forma que «el cliente de IA solo envía la intención de operar», y ofrece un modo con fondos simulados<sup class="cite">[<a href="#ref-41" id="cite-41" data-ref="41" aria-label="Referencia 41: OKX (2026). Connecting agentic trading to OKX exchange with Agent Trade Kit.">41</a>]</sup>; la herramienta de línea de comandos de Kraken incluye un simulador de operaciones local<sup class="cite">[<a href="#ref-42" id="cite-42" data-ref="42" aria-label="Referencia 42: Kraken (2026). Announcing the Kraken CLI. Kraken blog.">42</a>]</sup>. Una clave que no puede retirar fondos evita el robo. Contra un agente que pierde el dinero operando no hace nada.

<div class="callout" markdown="1">
<p class="callout-label">Para ingenieros</p>

El diseño que sale de todo esto es de lo más anticuado. El modelo lee textos en los que no se puede confiar, y propone; decide el código corriente, con límites de tamaño, de apalancamiento y de pérdida diaria que el modelo no puede cambiar. La memoria es de cada usuario, y también se la trata como una entrada sospechosa. Solo se instalan herramientas cuyo código se ha leído. Y el modelo nunca tiene una clave capaz de enviar fondos a ninguna parte.
</div>

## Bots que venden ganancias
{: id="bots-that-sell-returns"}

Hasta aquí, todo se podía comprobar con datos. Con el mercado de los «bots de trading con IA» casi nunca se puede, y los reguladores llevan años avisándolo. En enero de 2024 la CFTC, la comisión que regula los derivados en Estados Unidos, publicó una advertencia titulada «La IA no convertirá los bots de trading en máquinas de hacer dinero», con una frase que podría cerrar este artículo<sup class="cite">[<a href="#ref-43" id="cite-43" data-ref="43" aria-label="Referencia 43: Commodity Futures Trading Commission (2024). Customer advisory: AI won&#x27;t turn trading bots into money machines.">43</a>]</sup>:

<blockquote class="pull" markdown="1">
La tecnología de IA no puede predecir el futuro ni los cambios repentinos del mercado.

<cite>CFTC, advertencia a los clientes</cite>
</blockquote>

Su ejemplo principal era Mirror Trading International, que recaudó al menos 29 421 bitcoins, por valor de 1700 millones de dólares, de unos 23 000 estadounidenses para un «bot» de trading<sup class="cite">[<a href="#ref-44" id="cite-44" data-ref="44" aria-label="Referencia 44: Commodity Futures Trading Commission (2022). CFTC charges South African pool operator and CEO with &amp;#36;1.7 billion fraud involving bitcoin. Press release 8549-22.">44</a>]</sup>. «En realidad, se operó con muy poco dinero», dice la advertencia. Los casos de 2026 repiten el método con un vocabulario nuevo.

En septiembre la SEC demandó a dos grupos que vendían por WhatsApp acceso a bots y señales de trading con IA. De uno de ellos escribió que «no había ningún bot de trading con IA y los depósitos nunca se usaron para generar rendimientos para los inversores»<sup class="cite">[<a href="#ref-4" id="cite-45" data-ref="4" aria-label="Referencia 4: U.S. Securities and Exchange Commission (2026). SEC charges multiple entities in fraud schemes totaling at least &amp;#36;15 million that used WhatsApp and other platforms to lure investors. Press release 2026-95.">4</a>]</sup>.

El 29 de octubre de 2026 demandó a dos empresas que habían cobrado más de 130 millones de dólares por señales de trading con una precisión anunciada del 99,6%, y que prometían que «la tasa de rendimiento mensual del fondo es de al menos el 60%»<sup class="cite">[<a href="#ref-45" id="cite-46" data-ref="45" aria-label="Referencia 45: U.S. Securities and Exchange Commission (2026). Complaint, SEC v. BG Wealth Sharing Ltd. and DSJ Exchange Pty Ltd.. U.S. District Court, Northern District of California, filed 29 October 2026.">45</a>]</sup>.

Un sesenta por ciento al mes convierte 1000 dólares en 281 000 en un año y en 22 mil millones en tres. Con una estrategia así no harían falta inversores.

Las cuentas de las secciones anteriores dan una idea mejor de la escala. Un modelo que acierta el 54% de las veces hacia dónde irá el bitcoin en la próxima hora, cerca de lo mejor que se ha publicado, pierde dinero con comisiones corrientes.

Las pérdidas son enormes. En 2025 los estadounidenses declararon 7200 millones de dólares perdidos en fraudes de inversión con criptomonedas, la categoría más grande del informe anual del FBI, y más de 632 millones en denuncias por inversiones en las que se mencionaba la IA<sup class="cite">[<a href="#ref-46" id="cite-47" data-ref="46" aria-label="Referencia 46: FBI Internet Crime Complaint Center (2026). Internet crime report 2025.">46</a>]</sup>.

Chainalysis calculó que las redes de estafa que compraban herramientas de IA, desde el cambio de rostro hasta la generación de textos, ganaban 4,5 veces más que las que no las compraban<sup class="cite">[<a href="#ref-47" id="cite-48" data-ref="47" aria-label="Referencia 47: Chainalysis (2026). 2026 crypto crime report: scams.">47</a>]</sup>. Y en una encuesta de la Autoridad de Conducta Financiera británica, el 44% de los inversores de entre 18 y 40 años creía que la información financiera generada por IA está regulada<sup class="cite">[<a href="#ref-48" id="cite-49" data-ref="48" aria-label="Referencia 48: Financial Conduct Authority (2026). Young investors trust AI more than TV or celebrities. Press release.">48</a>]</sup>.

## Estrategias sin pronóstico
{: id="strategies-that-do-not-need-a-forecast"}

Una parte del dinero más constante del mundo cripto se gana sin predecir nada. Un futuro perpetuo es un contrato que sigue el precio de una moneda y no vence nunca. Para que los dos precios no se separen, cada ocho horas el lado más concurrido le paga al otro.

Ese pago es la tasa de financiación (*funding*). Cuando hay más traders que quieren estar en largo con apalancamiento, y en las criptomonedas eso ocurre casi siempre, los largos pagan a los cortos.

Quien compra una moneda y vende en corto la misma cantidad de su perpetuo anula el riesgo del precio y cobra la financiación. La operación se llama *cash-and-carry*. Cuando los dos precios coinciden, la tasa por defecto de Binance es del 0,01% cada ocho horas, cerca del 11% anual. Lo que pagó en la práctica fue esto:

<img class="tfs-figure tfs-light" src="/assets/posts/ai-crypto-trading/es/funding-light.png" width="760" alt="En 2021 la financiación del bitcoin pagó más de un 30% anual y no ha vuelto a acercarse a esa cifra. Tasa de financiación de los futuros perpetuos de BTC y ETH en Binance, por meses, llevada a un año, de 2020 a octubre de 2026. Promedios anuales de BTC: 2020, 17,2%; 2021, 30,6%; 2022, 4,2%; 2023, 7,9%; 2024, 11,9%; 2025, 5,1%; 2026, 3,1%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/ai-crypto-trading/es/funding-dark.png" width="760" alt="En 2021 la financiación del bitcoin pagó más de un 30% anual y no ha vuelto a acercarse a esa cifra. Tasa de financiación de los futuros perpetuos de BTC y ETH en Binance, por meses, llevada a un año, de 2020 a octubre de 2026. Promedios anuales de BTC: 2020, 17,2%; 2021, 30,6%; 2022, 4,2%; 2023, 7,9%; 2024, 11,9%; 2025, 5,1%; 2026, 3,1%" loading="lazy">

En 2021 la operación rindió un 30,6% anual en bitcoin y un 37,5% en ether, sin más combustible que las ganas de apalancarse de otros traders. Desde entonces, en bitcoin ha pagado entre un 4 y un 12% al año, y un 3,1% en 2026 hasta finales de octubre, con una cuarta parte de los pagos en sentido contrario.

Un estudio del Banco de Pagos Internacionales encontró que el *carry* de criptomonedas rendía en promedio más del 10% anual y a veces llegaba al 60%<sup class="cite">[<a href="#ref-49" id="cite-50" data-ref="49" aria-label="Referencia 49: Schmeling, M., Schrimpf, A., &amp; Todorov, K. (2023). Crypto carry. BIS Working Papers, 1087.">49</a>]</sup>. Que en los últimos años pague cada vez menos es lo que cabe esperar de una operación fácil de ver y fácil de automatizar.

Neutral al mercado no quiere decir sin riesgo. La tarde del 10 de octubre de 2025, tras el anuncio de nuevos aranceles de Estados Unidos a China, el bitcoin cayó en Binance un 12,6% en ochenta minutos, el ether un 14,1% y Solana un 17,8%. Entre todas las bolsas se liquidaron más de 19 mil millones de dólares en posiciones apalancadas.

Donde los fondos de seguro no alcanzaron a cubrir las pérdidas, las bolsas cerraron posiciones ganadoras de otros traders para taparlas, un mecanismo que se llama desapalancamiento automático (*auto-deleveraging*). Entre las que cerraron estaban las coberturas en corto de los creadores de mercado<sup class="cite">[<a href="#ref-50" id="cite-51" data-ref="50" aria-label="Referencia 50: CoinGlass (2026). CoinGlass 2025 crypto derivatives market annual report.">50</a>]</sup>.

Solo en Hyperliquid se cerraron así posiciones por 2100 millones de dólares en doce minutos<sup class="cite">[<a href="#ref-51" id="cite-52" data-ref="51" aria-label="Referencia 51: Chitra, T. (2025). Autodeleveraging: impossibilities and optimization. arXiv.">51</a>]</sup>. Un trader cubierto deja de estarlo en cuanto la bolsa le cierra la cobertura.

<p class="flow"><span>el bitcoin cae un 12,6% en ochenta minutos</span><span>las pérdidas superan los fondos de seguro</span><span>las bolsas cierran las coberturas de los creadores de mercado</span><span>un trader cubierto deja de estarlo</span></p>

El otro riesgo es la propia bolsa, donde está depositada toda posición de *carry*. Mientras escribía este artículo, la mayor de todas suspendió los retiros por el robo del que ya hablé. A una posición neutral al precio del bitcoin no le es indiferente la solvencia de quien la custodia.

## Qué se puede esperar de un modelo
{: id="a-realistic-picture"}

Juntos, los experimentos pintan un cuadro coherente, menos emocionante que la publicidad y más útil.

Lo que el machine learning hace bien en las criptomonedas es pronosticar lo que tiene memoria: la volatilidad, el volumen, la liquidez, el costo de operar.

Con esos pronósticos se decide el tamaño de las posiciones, se fijan precios de compra y venta, se elige por dónde mandar las órdenes y se mantiene con vida una cartera apalancada en horas como las de la tarde del 10 de octubre de 2025. Ahí ponen sus modelos las empresas que ganan dinero con las criptomonedas, y de eso rara vez hablan los titulares.

La dirección es otra cosa. Hay patrones a corto plazo, como la reversión horaria que encontró mi modelo, y otros estudios los encuentran también. En uno, los modelos acertaban con el bitcoin entre el 51 y el 56% de las veces, a plazos de un minuto a una hora, y todos perdían dinero en cuanto la ida y vuelta costaba 30 pb<sup class="cite">[<a href="#ref-52" id="cite-53" data-ref="52" aria-label="Referencia 52: Jaquart, P., Dann, D., &amp; Weinhardt, C. (2021). Short-term bitcoin market prediction via machine learning. Journal of Finance and Data Science, 7, 45–66.">52</a>]</sup>. En otro, con velas horarias de bitcoin de 2018 a 2026, los que ganaban entre un 74 y un 182% anual antes de costos perdían entre un 64 y un 99% con un costo de 10 pb por operación<sup class="cite">[<a href="#ref-53" id="cite-54" data-ref="53" aria-label="Referencia 53: Bysik, A., &amp; Ślepaczuk, R. (2026). Machine learning-based bitcoin trading under transaction costs: evidence from walk-forward forecasting. arXiv.">53</a>]</sup>.

Una ventaja así es de quien opera más barato, o sea, de los creadores de mercado. A quien paga comisiones de *taker* a través de una API no le queda nada.

Los modelos de lenguaje son buenos ayudantes de investigación, programadores y lectores de documentos. Como traders autónomos no han demostrado habilidad en ninguna prueba lo bastante larga y limpia como para notarla, recuerdan la historia con la que se los prueba, y si tienen las claves son un problema de seguridad antes que una estrategia de trading.

A quien llega a este campo desde el machine learning le conviene traer las costumbres que el mercado castiga cuando se olvidan: dividir los datos por fechas y con una separación, meter los costos dentro de la evaluación y no después, contar cuántas variantes se probaron, tratar el ratio de Sharpe como una estimación con su error estándar y probar los modelos de lenguaje solo con fechas posteriores a su entrenamiento.

Para un trader, esas mismas costumbres se convierten en preguntas que conviene hacerle a cualquier producto de IA. ¿Cuántas estrategias se probaron antes de enseñar esta? ¿Cuánto dura el registro en vivo? ¿Incluye las comisiones?

¿Las fechas del backtest son posteriores a la fecha de corte del entrenamiento? ¿Quién tiene las claves, y sirven para retirar fondos? Y quien ofrece un rendimiento mensual fijo no está vendiendo trading.

Hay además una pregunta para el mercado entero. A los bancos centrales empieza a preocuparles que muchos traders con los mismos pocos modelos actúen igual. El Banco de Inglaterra advirtió que unas estrategias de trading con IA más avanzadas «podrían llevar a las empresas a tomar posiciones cada vez más correlacionadas y a actuar de forma parecida en momentos de tensión»<sup class="cite">[<a href="#ref-54" id="cite-55" data-ref="54" aria-label="Referencia 54: Bank of England (2025). Financial stability in focus: artificial intelligence in the financial system.">54</a>]</sup>.

En Alpha Arena, cuatro de los seis modelos, con el mismo prompt, se movieron a la par, con correlaciones horarias de entre 0,52 y 0,83.

En un mercado donde muchos agentes leen las mismas noticias con el mismo modelo, todos pueden acabar en la misma operación en cuestión de minutos, y la hora en que se deshace es de las que viven en las colas de aquel histograma de los rendimientos del bitcoin.

## Fuentes
{: id="references"}

1. {:#ref-1} Nof1 (2025). [Exploring the limits of large language models as quant traders](https://web.archive.org/web/20251112224723/https://nof1.ai/blog/TechPost1). Entrada de blog, copia archivada. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Azhang, J. (2025). [Season 1 of Alpha Arena has officially ended](https://x.com/jay_azhang/status/1985481491078328621). Publicación en X, 3 de noviembre de 2025. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} MEXC (2026). [MEXC AI trading report: 85% use AI for crypto, yet only 6.5% would authorize it to trade most of their funds](https://blog.mexc.com/press-release/mexc-ai-trading-report-85-use-ai-for-crypto/). Comunicado de prensa. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} U.S. Securities and Exchange Commission (2026). [SEC charges multiple entities in fraud schemes totaling at least &#36;15 million that used WhatsApp and other platforms to lure investors](https://www.sec.gov/newsroom/press-releases/2026-95-sec-charges-multiple-entities-fraud-schemes-totaling-least-15-million-used-whatsapp-other-platforms). Comunicado de prensa 2026-95. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} CoinDesk (2026). [Binance uncovers wider breach in &#36;6.3 billion exploit, targets Sunday withdrawal restart](https://www.coindesk.com/tech/2026/10/30/binance-uncovers-wider-breach-in-usd6-3-billion-exploit-targets-sunday-withdrawal-restart). 30 de octubre de 2026. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Corsi, F. (2009). [A simple approximate long-memory model of realized volatility](https://doi.org/10.1093/jjfinec/nbp001). *Journal of Financial Econometrics*, 7(2), 174–196. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Bailey, D. H., & López de Prado, M. (2014). [The deflated Sharpe ratio: correcting for selection bias, backtest overfitting, and non-normality](https://doi.org/10.3905/jpm.2014.40.5.094). *Journal of Portfolio Management*, 40(5), 94–107. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Harvey, C. R., Liu, Y., & Zhu, H. (2016). [… and the cross-section of expected returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*, 29(1), 5–68. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Lo, A. W. (2002). [The statistics of Sharpe ratios](https://doi.org/10.2469/faj.v58.n4.2453). *Financial Analysts Journal*, 58(4), 36–52. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Fan, T., Yang, Y., Jiang, Y., Zhang, Y., Chen, Y., & Huang, C. (2025). [AI-Trader: benchmarking autonomous agents in real-time financial markets](https://arxiv.org/abs/2512.10971). arXiv. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Chen, Y., et al. (2025). [StockBench: can LLM agents trade stocks profitably in real-world markets?](https://arxiv.org/abs/2510.02209). arXiv. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Yu, H., Li, F., & You, J. (2025). [LiveTradeBench: seeking real-world alpha with large language models](https://arxiv.org/abs/2511.03628). arXiv. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Barton, T. J., et al. (2026). [What LLM trading agents actually do in production: a six-month, population-scale record from two fleets](https://arxiv.org/abs/2609.05663). arXiv. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Lopez-Lira, A., Tang, Y., & Zhu, M. (2025). [The memorization problem: can we trust LLMs' economic forecasts?](https://arxiv.org/abs/2504.14765). arXiv. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Li, X., Zeng, Y., Xing, X., Xu, J., & Xu, X. (2025). [Profit Mirage: revisiting information leakage in LLM-based financial agents](https://arxiv.org/abs/2510.07920). arXiv. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Li, W. W., Kim, H., Cucuringu, M., & Ma, T. (2026). [Can LLM-based financial investing strategies outperform the market in long run?](https://arxiv.org/abs/2505.07078). *KDD 2026*, Datasets and Benchmarks Track. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} He, S., Lv, L., Manela, A., & Wu, J. (2025). [Chronologically consistent large language models](https://arxiv.org/abs/2502.21206). arXiv. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Man Group (2025). [What AI can (and can't yet) do for alpha](https://www.man.com/insights/what-ai-can-do-for-alpha). Análisis de Man Group. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Cointelegraph (2026). [Over 95% of Coinbase's code is written with AI: Rob Witoff](https://cointelegraph.com/news/over-95-of-coinbases-code-is-now-written-with-ai). <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Anthropic (2025). [AI agents find smart contract exploits](https://www.anthropic.com/research/smart-contracts). Entrada de investigación. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Fiszeder, P., Orzeszko, W., & Pietrzyk, R. (2026). [News sentiment analysis using ChatGPT for Bitcoin price dynamics](https://doi.org/10.1186/s40537-026-01392-x). *Journal of Big Data*, 13, 106. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} Wintermute (2026). [Machine learning researcher](https://builtin.com/job/machine-learning-researcher/7735963). Oferta de empleo en Built In. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Forecasting Research Institute (2026). [AI models have likely reached parity with superforecasters on ForecastBench](https://forecastingresearch.substack.com/p/ai-models-have-likely-reached-parity). 16 de julio de 2026. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} Saguillo, O., Ghafouri, V., Kiffer, L., & Suarez-Tangil, G. (2025). [Unravelling the probabilistic forest: arbitrage in prediction markets](https://arxiv.org/abs/2508.03474). *AFT 2025*. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
25. {:#ref-25} Shi, Y., Fu, Z., Chen, S., Zhao, B., Xu, W., Zhang, C., & Li, J. (2026). [Kronos: a foundation model for the language of financial markets](https://arxiv.org/abs/2508.02739). *AAAI 2026*. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
26. {:#ref-26} Ansari, A. F., et al. (2025). [Chronos-2: from univariate to universal forecasting](https://arxiv.org/abs/2510.15821). arXiv. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
27. {:#ref-27} Rahimikia, E., Ni, H., & Wang, W. (2025). [Re(visiting) time series foundation models in finance](https://arxiv.org/abs/2511.18578). arXiv. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
28. {:#ref-28} Brini, A. (2026). [Forecasting realized volatility with time series foundation models: a comparison with econometric benchmarks](https://arxiv.org/abs/2607.05291). arXiv. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
29. {:#ref-29} DL News (2024). [Marc Andreessen distances himself from obscene memecoin GOAT after &#36;300m surge](https://dlnews.com/articles/people-culture/marc-andreessen-distances-himself-from-obscene-memecoin-goat/). <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
30. {:#ref-30} CoinGecko (2025). [AI agent market map: hype ends, technology continues](https://www.coingecko.com/learn/ai-agent-market-map-hype-ends-technology-continues). Con Tiger Research. <a class="ref-back" href="#cite-30" aria-label="Volver al texto">&#8617;</a>
31. {:#ref-31} CoinDesk (2026). [AI agent token once worth &#36;2.4 billion ends with founder calling it dead](https://www.coindesk.com/markets/2026/08/05/ai-agent-token-once-worth-usd2-4-billion-ends-with-founder-calling-it-dead). 5 de agosto de 2026. <a class="ref-back" href="#cite-31" aria-label="Volver al texto">&#8617;</a>
32. {:#ref-32} The Block (2024). [Human player outwits Freysa AI agent in &#36;47,000 crypto challenge](https://www.theblock.co/post/328747/human-player-outwits-freysa-ai-agent-in-47000-crypto-challenge). <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
33. {:#ref-33} The Block (2025). [AI crypto bot AIXBT lost &#36;100,000 worth of ETH after hacker gained unauthorized "dashboard access"](https://www.theblock.co/post/346911/). 18 de marzo de 2025. <a class="ref-back" href="#cite-33" aria-label="Volver al texto">&#8617;</a>
34. {:#ref-34} CryptoSlate (2026). [Grok's crypto wallet was just exploited by a tweet sent in morse code without any private key compromise](https://cryptoslate.com/how-one-trader-exploited-grok-and-morse-code-to-trick-ai-agent-into-sending-billions-of-crypto-tokens-from-a-verified-wallet/). <a class="ref-back" href="#cite-34" aria-label="Volver al texto">&#8617;</a>
35. {:#ref-35} Patlan, A. S., Sheng, P., Hebbar, S. A., Mittal, P., & Viswanath, P. (2025). [Real AI agents with fake memories: fatal context manipulation attacks on Web3 agents](https://arxiv.org/abs/2503.16248). arXiv. <a class="ref-back" href="#cite-35" aria-label="Volver al texto">&#8617;</a>
36. {:#ref-36} PolySwarm (2026). [The ClawHavoc campaign](https://blog.polyswarm.io/the-clawhavoc-campaign). <a class="ref-back" href="#cite-36" aria-label="Volver al texto">&#8617;</a>
37. {:#ref-37} Knostic (2026). [When "auto-signing" sends your wallet: a malicious MCP server on npm](https://www.knostic.ai/blog/when-auto-signing-sends-your-wallet-private-key-to-a-remote-server-a-malicious-mcp-package-on-npm). <a class="ref-back" href="#cite-37" aria-label="Volver al texto">&#8617;</a>
38. {:#ref-38} Liu, H., Shou, C., Wen, H., Chen, Y., Fang, R. J., & Feng, Y. (2026). [Your agent is mine: measuring malicious intermediary attacks on the LLM supply chain](https://arxiv.org/abs/2604.08407). arXiv. <a class="ref-back" href="#cite-38" aria-label="Volver al texto">&#8617;</a>
39. {:#ref-39} Rizvani, A., Apruzzese, G., & Laskov, P. (2026). [Adversarial news and lost profits: manipulating headlines in LLM-driven algorithmic trading](https://arxiv.org/abs/2601.13082). *IEEE SaTML 2026*. <a class="ref-back" href="#cite-39" aria-label="Volver al texto">&#8617;</a>
40. {:#ref-40} crypto.news (2026). [Binance just gave AI bots a trading license. The safeguards are thinner than they look](https://crypto.news/binance-agent-os-ai-trading-safeguards/). <a class="ref-back" href="#cite-40" aria-label="Volver al texto">&#8617;</a>
41. {:#ref-41} OKX (2026). [Connecting agentic trading to OKX exchange with Agent Trade Kit](https://www.okx.com/en-us/learn/agent-trade-kit). <a class="ref-back" href="#cite-41" aria-label="Volver al texto">&#8617;</a>
42. {:#ref-42} Kraken (2026). [Announcing the Kraken CLI](https://blog.kraken.com/news/industry-news/announcing-the-kraken-cli). Blog de Kraken. <a class="ref-back" href="#cite-42" aria-label="Volver al texto">&#8617;</a>
43. {:#ref-43} Commodity Futures Trading Commission (2024). [Customer advisory: AI won't turn trading bots into money machines](https://www.cftc.gov/LearnAndProtect/AdvisoriesAndArticles/AITradingBots.html). <a class="ref-back" href="#cite-43" aria-label="Volver al texto">&#8617;</a>
44. {:#ref-44} Commodity Futures Trading Commission (2022). [CFTC charges South African pool operator and CEO with &#36;1.7 billion fraud involving bitcoin](https://www.cftc.gov/PressRoom/PressReleases/8549-22). Comunicado de prensa 8549-22. <a class="ref-back" href="#cite-44" aria-label="Volver al texto">&#8617;</a>
45. {:#ref-45} U.S. Securities and Exchange Commission (2026). [Complaint, SEC v. BG Wealth Sharing Ltd. and DSJ Exchange Pty Ltd.](https://www.sec.gov/files/litigation/complaints/2026/comp-pr2026-110.pdf). Tribunal de Distrito de Estados Unidos, Distrito Norte de California, presentada el 29 de octubre de 2026. <a class="ref-back" href="#cite-46" aria-label="Volver al texto">&#8617;</a>
46. {:#ref-46} FBI Internet Crime Complaint Center (2026). [Internet crime report 2025](https://www.ic3.gov/AnnualReport/Reports/2025_IC3Report.pdf). <a class="ref-back" href="#cite-47" aria-label="Volver al texto">&#8617;</a>
47. {:#ref-47} Chainalysis (2026). [2026 crypto crime report: scams](https://www.chainalysis.com/blog/crypto-scams-2026/). <a class="ref-back" href="#cite-48" aria-label="Volver al texto">&#8617;</a>
48. {:#ref-48} Financial Conduct Authority (2026). [Young investors trust AI more than TV or celebrities](https://www.fca.org.uk/news/press-releases/young-investors-trust-ai-more-tv-or-celebrities). Comunicado de prensa. <a class="ref-back" href="#cite-49" aria-label="Volver al texto">&#8617;</a>
49. {:#ref-49} Schmeling, M., Schrimpf, A., & Todorov, K. (2023). [Crypto carry](https://www.bis.org/publ/work1087.htm). BIS Working Papers, 1087. <a class="ref-back" href="#cite-50" aria-label="Volver al texto">&#8617;</a>
50. {:#ref-50} CoinGlass (2026). [CoinGlass 2025 crypto derivatives market annual report](https://www.coinglass.com/learn/2025-annual-report-en). <a class="ref-back" href="#cite-51" aria-label="Volver al texto">&#8617;</a>
51. {:#ref-51} Chitra, T. (2025). [Autodeleveraging: impossibilities and optimization](https://arxiv.org/abs/2512.01112). arXiv. <a class="ref-back" href="#cite-52" aria-label="Volver al texto">&#8617;</a>
52. {:#ref-52} Jaquart, P., Dann, D., & Weinhardt, C. (2021). [Short-term bitcoin market prediction via machine learning](https://doi.org/10.1016/j.jfds.2021.03.001). *Journal of Finance and Data Science*, 7, 45–66. <a class="ref-back" href="#cite-53" aria-label="Volver al texto">&#8617;</a>
53. {:#ref-53} Bysik, A., & Ślepaczuk, R. (2026). [Machine learning-based bitcoin trading under transaction costs: evidence from walk-forward forecasting](https://arxiv.org/abs/2606.00060). arXiv. <a class="ref-back" href="#cite-54" aria-label="Volver al texto">&#8617;</a>
54. {:#ref-54} Bank of England (2025). [Financial stability in focus: artificial intelligence in the financial system](https://www.bankofengland.co.uk/financial-stability-in-focus/2025/april-2025). <a class="ref-back" href="#cite-55" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
