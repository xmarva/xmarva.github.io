---
layout: post
lang: es
permalink: /es/blog/2026/mixture-of-experts/
title: "Mezcla de expertos, o por qué casi todos los pesos de un LLM descansan"
date: 2026-02-06 09:00:00
last_updated: 2026-11-02
description: "Una mezcla de expertos en PyTorch frente a modelos densos: a quién manda los tokens el enrutador, qué aprende cada experto y cuánto cuesta servirla"
tags: [machine-learning, transformers, mixture-of-experts, llm, deepseek]
categories: machine-learning
featured: false
thumbnail: /assets/posts/mixture-of-experts/es/cover.png
og_image: https://modelsofmind.com/assets/posts/mixture-of-experts/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Una mezcla de expertos corta cada red feed-forward en muchas redes pequeñas y deja que un enrutador mande cada token solo a unas pocas. Por eso los modelos más nuevos guardan entre veinte y treinta veces más parámetros de los que usan con cada token.

En mis pruebas, que son modestas, una mezcla que calcula por token lo mismo que un modelo denso pequeño recorrió dos tercios de la distancia que separa a ese modelo de otro denso con tantos parámetros como ella. Eso sí, hubo que impedir que el enrutador amontonara los tokens en unos pocos expertos favoritos.

La mezcla sale cara en el servidor. Todos los expertos tienen que estar en la memoria, y con los lotes que allí se manejan cada paso los lee casi todos.

<div class="stats">
<div class="stat"><span class="stat-value">31%</span><span class="stat-label">más dura cada paso de entrenamiento que en un modelo denso con la misma aritmética</span></div>
<div class="stat"><span class="stat-value">94–98%</span><span class="stat-label">de los tokens se lleva un solo experto en tres de las seis capas si nadie equilibra la carga</span></div>
<div class="stat"><span class="stat-value">87%</span><span class="stat-label">de los expertos enrutados de DeepSeek-V3 se leen en un paso de decodificación con 64 secuencias</span></div>
</div>
</aside>

DeepSeek-V3 tiene 671 mil millones de parámetros y usa 37 mil millones con cada token. Kimi K2 tiene un billón y usa 32 mil millones; gpt-oss-120b, 5,1 de sus 117 mil millones. Hay nombres que traen la cuenta hecha, como Qwen3-235B-A22B, con 235 mil millones de parámetros, de los que 22 mil millones están activos.

En cada capa de estos modelos, un enrutador pequeño mira el token y escoge unas pocas redes feed-forward, los expertos, entre docenas o cientos. Solo se calculan esas. El resto de los pesos espera en la memoria a que llegue un token que los necesite.

La idea es más vieja que el Transformer. En 1991 Jacobs, Jordan, Nowlan y Hinton describieron sistemas «compuestos de muchas redes separadas, cada una de las cuales aprende a ocuparse de una parte del conjunto completo de casos de entrenamiento»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Jacobs, R. A., Jordan, M. I., Nowlan, S. J., &amp; Hinton, G. E. (1991). Adaptive mixtures of local experts. Neural Computation, 3(1), 79–87.">1</a>]</sup>.

En 2017 Shazeer y sus colegas intercalaron en un modelo de lenguaje LSTM una capa de hasta 131 072 expertos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., &amp; Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. ICLR 2017.">2</a>]</sup>. Hoy son mezclas de expertos los mayores modelos abiertos de DeepSeek, Qwen, Moonshot, OpenAI, Meta, Zhipu y MiniMax.

En este artículo construyo una capa de mezcla de expertos en PyTorch y la entreno junto a modelos densos del mismo costo con inglés, ruso y código en Python. Después la abro para ver qué decide el enrutador, por qué hay que impedirle tener favoritos y en qué acaban especializándose los expertos. Al final hago la cuenta de lo que hace falta para servir un modelo cuyos pesos pasan la mayor parte del tiempo mano sobre mano.

## Dónde guarda un Transformer sus parámetros
{: id="where-a-transformer-keeps-its-parameters"}

Una capa de Transformer tiene dos partes. La atención mueve información entre los tokens, y así cada uno toma de los anteriores lo que necesita.

La red feed-forward trabaja después con cada token por separado, y con los mismos pesos para todos. Multiplica el vector del token por una matriz ancha, pasa el resultado por una función no lineal y lo devuelve al ancho original con una segunda matriz. En los modelos modernos es una red SwiGLU, con tres matrices:

$$\mathrm{FFN}(x) = W_{\text{down}}\big(\mathrm{silu}(W_{\text{gate}}\, x) \odot W_{\text{up}}\, x\big).$$

Aquí $$x$$ es el vector del token, de ancho $$d$$; $$W_{\text{gate}}$$ y $$W_{\text{up}}$$ lo llevan a un ancho oculto $$h$$, casi siempre entre tres y cinco veces $$d$$; el producto elemento a elemento $$\odot$$ deja que una proyección encienda y apague a la otra, y $$W_{\text{down}}$$ devuelve el resultado al ancho $$d$$.

La mayor parte de los pesos de un modelo está en estas redes. Qwen3-32B tiene 64 capas de ancho 5120 con redes feed-forward de ancho 25 600, y su configuración da el reparto exacto:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/parameters-light.png" width="760" alt="Dónde están los parámetros de dos modelos Qwen3. Según sus archivos de configuración, Qwen3-32B, que es denso, tiene 6,0 mil millones en la atención, 25,2 en las redes feed-forward y 1,6 en los embeddings, y los usa todos con cada token; Qwen3-235B-A22B, una mezcla de expertos, tiene 6,7 mil millones en la atención, 14,2 en los expertos que usa un token, 212,9 en los que no usa y 1,2 en los embeddings" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/parameters-dark.png" width="760" alt="Dónde están los parámetros de dos modelos Qwen3. Según sus archivos de configuración, Qwen3-32B, que es denso, tiene 6,0 mil millones en la atención, 25,2 en las redes feed-forward y 1,6 en los embeddings, y los usa todos con cada token; Qwen3-235B-A22B, una mezcla de expertos, tiene 6,7 mil millones en la atención, 14,2 en los expertos que usa un token, 212,9 en los que no usa y 1,2 en los embeddings" loading="lazy">

Las redes feed-forward se quedan con 25,2 de los 32,8 mil millones de parámetros, el 77%; la atención tiene 6,0 mil millones y los embeddings, 1,6. En Qwen3-235B-A22B, una mezcla de expertos de la misma familia, el reparto es muy distinto. De sus 235 mil millones de parámetros, un token pasa por 22 mil millones, y otros 213 mil millones, el 91% del modelo, son expertos que ese token no usa.

Cada peso por el que pasa un token cuesta dos operaciones, una multiplicación y una suma. Un modelo denso de 32 mil millones de parámetros gasta, por tanto, unos 64 mil millones de operaciones en cada token que lee o escribe, la mayoría en las redes feed-forward.

¿Y qué hacen estas redes con tantos pesos? Geva y sus colegas leyeron las dos matrices como una memoria.

Cada fila de la primera es una clave que responde a algún patrón de la entrada. Cada columna de la segunda es un valor que se suma a la salida cuando responde su clave, y la salida de la red es la suma de los valores cuyas claves se han activado.

En sus propias palabras, las capas feed-forward «funcionan como memorias de clave y valor, en las que cada clave se corresponde con patrones textuales de los ejemplos de entrenamiento»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Geva, M., Schuster, R., Berant, J., &amp; Levy, O. (2021). Transformer feed-forward layers are key-value memories. EMNLP 2021.">3</a>]</sup>.

Una memoria de 25 600 patrones que se lee entera con cada token, aunque el token necesite unos pocos, está pidiendo algo de economía. La mezcla de expertos la corta en muchas redes más pequeñas y deja que cada token use solo algunas.

## Una capa de expertos
{: id="a-layer-of-experts"}

Una capa de mezcla de expertos cambia la única red feed-forward por $$E$$ redes más pequeñas, los expertos, y añade un enrutador, una matriz $$W_r$$ que le da a cada experto una puntuación para el token actual. Un softmax convierte las puntuaciones en probabilidades, el token va a los $$k$$ expertos que han sacado las más altas, y lo que devuelven se suma, cada salida con su peso:

$$p = \mathrm{softmax}(W_r\, x), \qquad \mathcal{T} = \text{los } k \text{ mayores de } p_1, \dots, p_E, \qquad y = \sum_{i \in \mathcal{T}} \frac{p_i}{\sum_{j \in \mathcal{T}} p_j}\, E_i(x).$$

Por partes. $$W_r$$ es una matriz de $$E \times d$$, así que el enrutador es una sola capa lineal, diminuta al lado de los expertos. $$p_i$$ dice hasta qué punto confía en el experto $$i$$ para este token.

$$\mathcal{T}$$ es el conjunto de los $$k$$ expertos escogidos; los demás ni siquiera se calculan, y de eso se trataba. Los pesos son las probabilidades escogidas divididas por su suma, para que juntas den uno, y cada $$E_i$$ es una red SwiGLU corriente, solo que más estrecha que la densa.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/moe-layer-light.png" width="760" alt="Una capa feed-forward densa al lado de una mezcla de expertos. En la densa, cada token pasa por las 768 unidades ocultas; en la mezcla, un enrutador puntúa 8 expertos de 384 unidades ocultas, el token va a los 2 mejores y sus salidas se suman con los pesos del enrutador. En los dos casos el token pasa por 768 unidades ocultas, pero la mezcla guarda 3072" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/moe-layer-dark.png" width="760" alt="Una capa feed-forward densa al lado de una mezcla de expertos. En la densa, cada token pasa por las 768 unidades ocultas; en la mezcla, un enrutador puntúa 8 expertos de 384 unidades ocultas, el token va a los 2 mejores y sus salidas se suman con los pesos del enrutador. En los dos casos el token pasa por 768 unidades ocultas, pero la mezcla guarda 3072" loading="lazy">

El principal de los modelos que entreno más abajo tiene 8 expertos de ancho 384 y manda cada token a 2. El token pasa por 768 unidades ocultas, igual que en una capa densa de ancho 768, y la capa guarda 3072.

Esto es lo que hace uno de sus enrutadores, ya entrenado, con la palabra rusa «президент» (presidente) en una frase que no había visto:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/router-light.png" width="760" alt="El enrutador de la capa 3 decide adónde va el token «президент». El modelo, ya entrenado, tiene 8 expertos, y la frase rusa no la había visto. Las probabilidades de los ocho son E1 0,07, E2 0,01, E3 0,04, E4 0,10, E5 0,36, E6 0,32, E7 0,04 y E8 0,06; las dos mayores, E5 y E6, se conservan y se dividen por su suma, con lo que salen los pesos 0,53 y 0,47, y la salida del token es la suma de las de esos dos expertos con esos pesos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/router-dark.png" width="760" alt="El enrutador de la capa 3 decide adónde va el token «президент». El modelo, ya entrenado, tiene 8 expertos, y la frase rusa no la había visto. Las probabilidades de los ocho son E1 0,07, E2 0,01, E3 0,04, E4 0,10, E5 0,36, E6 0,32, E7 0,04 y E8 0,06; las dos mayores, E5 y E6, se conservan y se dividen por su suma, con lo que salen los pesos 0,53 y 0,47, y la salida del token es la suma de las de esos dos expertos con esos pesos" loading="lazy">

Este token hace dudar al enrutador. Los expertos 5 y 6 se llevan 0,36 y 0,32 de la probabilidad, y los otros seis se reparten el tercio que queda, con el 4 a la cabeza (0,10).

Las dos probabilidades mayores se conservan y se dividen por su suma, 0,68, lo que da los pesos 0,53 y 0,47. En la salida del token se mezclan, casi a partes iguales, lo que calcula el experto 5 y lo que calcula el experto 6. Los expertos 1, 2, 3, 4, 7 y 8 ni se enteran de que el token ha pasado por allí.

El enrutador aprende junto con el resto del modelo, y el gradiente le llega a través de los pesos $$p_i / \sum_j p_j$$. Si a la pérdida le convenía más la salida del experto 3 que la del experto 7, el gradiente sube $$p_3$$ respecto a $$p_7$$, y el próximo token parecido tendrá más probabilidades de ir al experto 3.

Nadie le dice al enrutador qué debe saber hacer cada experto. Si los expertos se especializan, es porque el que recibe una y otra vez tokens parecidos los va tratando cada vez mejor.

En código, la capa es un bucle que recorre los expertos, y cada uno toma los tokens que lo han escogido:

```python
def moe(x, router, experts, k):
    probs = (x @ router).softmax(dim=-1)              # (tokens, experts)
    top_probs, top_experts = probs.topk(k, dim=-1)    # the k best experts of every token
    weights = top_probs / top_probs.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        rows, slot = torch.nonzero(top_experts == e, as_tuple=True)   # tokens that chose e
        out[rows] += weights[rows, slot, None] * expert(x[rows])
    return out
```

La velocidad de este bucle depende de cuántos tokens le toquen a cada experto. Cada vuelta lanza unos pocos productos de matrices, y una GPU solo rinde cuando el producto es lo bastante grande para tener ocupados todos sus núcleos.

Al entrenar, con miles de tokens por lote y un puñado de expertos, a cada uno le tocan de sobra. Con cientos de expertos, o al decodificar, cuando cada paso trae un solo token por secuencia, a cada experto le llegan unas pocas filas, y al bucle se le va el tiempo en juntarlas y en lanzar kernels, las funciones que ejecuta la GPU, en vez de multiplicar.

El remedio habitual consiste en ordenar las parejas de token y experto según el experto, para que los tokens de cada uno queden juntos, y ejecutar todos los expertos a la vez:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/dispatch-light.png" width="760" alt="Cómo procesa un lote la capa de mezcla de expertos. Los 8 primeros tokens de una frase inglesa no vista van cada uno a dos de los ocho expertos de la capa 3: «At», a E6 y E5; «the», a E3 y E1; «beginning», a E1 y E4; «of», a E5 y E3; «the», a E1 y E3; «21», a E1 y E6; «st», a E7 y E6; «century», a E6 y E7. Ordenados por experto, forman las colas, de longitud 4 en E1, 0 en E2, 3 en E3, 1 en E4, 2 en E5, 4 en E6, 2 en E7 y 0 en E8; las colas se rellenan hasta la misma longitud y cada experto procesa la suya dentro de un solo producto por lotes" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/dispatch-dark.png" width="760" alt="Cómo procesa un lote la capa de mezcla de expertos. Los 8 primeros tokens de una frase inglesa no vista van cada uno a dos de los ocho expertos de la capa 3: «At», a E6 y E5; «the», a E3 y E1; «beginning», a E1 y E4; «of», a E5 y E3; «the», a E1 y E3; «21», a E1 y E6; «st», a E7 y E6; «century», a E6 y E7. Ordenados por experto, forman las colas, de longitud 4 en E1, 0 en E2, 3 en E3, 1 en E4, 2 en E5, 4 en E6, 2 en E7 y 0 en E8; las colas se rellenan hasta la misma longitud y cada experto procesa la suya dentro de un solo producto por lotes" loading="lazy">

<details class="method" markdown="1">
<summary>Cómo agrupa mi versión los expertos y qué hacen, en cambio, los kernels de producción</summary>

Mi versión rellena la cola de cada experto hasta la longitud de la más larga, redondeada hacia arriba a un múltiplo de 256 para que la GPU vea pocas formas distintas, y las multiplica todas por los pesos apilados de los expertos en un solo producto por lotes. Coincide, salvo error de redondeo, con una referencia que pasa todos los tokens por todos los expertos y multiplica por cero los que no se escogieron. Los kernels de producción se ahorran hasta el relleno. MegaBlocks escribe la capa como un producto de matrices disperso por bloques<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Gale, T., Narayanan, D., Young, C., &amp; Zaharia, M. (2023). MegaBlocks: efficient sparse training with mixture-of-experts. MLSys 2023.">4</a>]</sup>, y la biblioteca DeepGEMM de DeepSeek tiene productos agrupados que reciben los tokens de los expertos unos detrás de otros, con cada segmento rellenado solo hasta el tamaño de bloque del kernel.
</details>

## El mismo cómputo con más parámetros
{: id="same-compute-more-parameters"}

¿Qué se gana con una mezcla? Para verlo en pequeño, entrené cuatro modelos con un corpus de tres clases de texto, la Wikipedia inglesa, la rusa y la biblioteca estándar de Python, con 8 millones de tokens de cada una. El tokenizador, de 8192 tokens, se entrenó con la misma combinación ([código](https://github.com/mlsamurai/articles/tree/main/moe)).

Los cuatro tienen 6 capas de ancho 256 con 4 cabezas de atención, posiciones rotatorias y RMSNorm, y se diferencian solo en las capas feed-forward.

El denso lleva redes SwiGLU de ancho 768 y tiene 7,2 millones de parámetros en total. La mezcla de 8 expertos manda cada token a 2 de ellos, de ancho 384. Hace por token el mismo trabajo que el denso, con 7,2 millones de parámetros activos, pero guarda 17,8 millones.

La mezcla de 32 expertos corta más fino el mismo presupuesto y usa 8 de 32 expertos de ancho 96. El cuarto modelo es denso, con redes de ancho 3072. Tiene tantos parámetros como las mezclas, pero los usa todos con cada token, y el cómputo se multiplica más o menos por dos y medio.

Cada modelo se entrenó tres veces, con semillas distintas, durante 3000 pasos de 32 secuencias de 256 tokens, unos 25 millones de tokens, en una NVIDIA T4 de Kaggle. Las mezclas llevaban la pérdida auxiliar de equilibrio <a class="arrow-link" href="#keeping-the-experts-busy">que describo más abajo</a>.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/loss-light.png" width="760" alt="Pérdida en la validación durante 3000 pasos de entrenamiento, media de inglés, ruso y Python. Con la primera semilla acaban así: el modelo denso, en 3,076 (inglés 3,95, ruso 2,99, Python 2,28); el denso cuatro veces más ancho, en 2,958 (3,84, 2,83 y 2,20); la mezcla de 8 expertos, en 2,989 (3,87, 2,88 y 2,21); la de 32, en 2,988 (3,86, 2,90 y 2,21)" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/loss-dark.png" width="760" alt="Pérdida en la validación durante 3000 pasos de entrenamiento, media de inglés, ruso y Python. Con la primera semilla acaban así: el modelo denso, en 3,076 (inglés 3,95, ruso 2,99, Python 2,28); el denso cuatro veces más ancho, en 2,958 (3,84, 2,83 y 2,20); la mezcla de 8 expertos, en 2,989 (3,87, 2,88 y 2,21); la de 32, en 2,988 (3,86, 2,90 y 2,21)" loading="lazy">

Con el mismo cómputo por token, la mezcla de 8 expertos termina con una pérdida en la validación de 2,985, media de las tres semillas, y el modelo denso, con 3,062.

Las tres semillas del denso acaban a menos de 0,024 unas de otras, y las de la mezcla, a menos de 0,008, así que una diferencia de 0,077 no es ruido. Además, la mezcla gana en las tres clases de texto, por 0,08 en inglés, por 0,10 en ruso y por 0,06 en Python.

El denso con redes cuatro veces más anchas, que tiene tantos parámetros como la mezcla y los pone todos a trabajar con cada token, llega a 2,948. Durante un trecho, más o menos entre los pasos 1000 y 1750, las mezclas van incluso por delante de él.

<p class="takeaway" markdown="1">La mezcla de 8 expertos recorre dos tercios del camino entre el modelo denso pequeño y el grande con el cómputo del pequeño.</p>

El tiempo no siempre sigue al cómputo. Esto es lo que dura un paso de entrenamiento con los expertos en el bucle de antes y con la versión que ordena y agrupa los tokens:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/speed-light.png" width="760" alt="Cuánto dura un paso de entrenamiento en la Tesla T4. Modelo denso, 144 ms; denso cuatro veces más ancho, 307 ms; mezcla de 8 expertos, 188 ms con los tokens ordenados y agrupados y 189 ms con el bucle; mezcla de 32 expertos, 253 ms agrupados y 307 ms con el bucle" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/speed-dark.png" width="760" alt="Cuánto dura un paso de entrenamiento en la Tesla T4. Modelo denso, 144 ms; denso cuatro veces más ancho, 307 ms; mezcla de 8 expertos, 188 ms con los tokens ordenados y agrupados y 189 ms con el bucle; mezcla de 32 expertos, 253 ms agrupados y 307 ms con el bucle" loading="lazy">

La mezcla de 8 expertos tarda un 31% más que el modelo denso que hace la misma aritmética, y la de 32, un 76% más. Enrutar, ordenar y juntar los tokens es un trabajo que no sale al contar multiplicaciones.

El denso con redes cuatro veces más anchas necesita 307 milisegundos, más del doble que el estrecho. El bucle, en cambio, aquí apenas estorba.

Con 8 expertos, un lote de 8192 tokens le da unos 2000 a cada uno, y el bucle va tan rápido como la versión agrupada, 189 milisegundos por paso frente a 188. Solo con 32 expertos más estrechos se queda atrás y tarda un 21% más.

## Que ningún experto se quede sin trabajo
{: id="keeping-the-experts-busy"}

Si se lo deja solo, el enrutador cae en una mala costumbre. Al principio del entrenamiento algún experto es, por casualidad, un poco mejor que los demás. El enrutador le manda más tokens, el experto se entrena con más datos y mejora otro poco, y entonces el enrutador le manda más todavía.

Los otros reciben pocos tokens, aprenden poco y siguen sin interesarle a nadie. Shazeer y sus colegas, que llevaron las mezclas de expertos a las redes grandes, observaron este desequilibrio «que se refuerza a sí mismo» y lo contrarrestaron con una pérdida adicional<sup class="cite">[<a href="#ref-2" id="cite-5" data-ref="2" aria-label="Referencia 2: Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., &amp; Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. ICLR 2017.">2</a>]</sup>.

<p class="flow"><span>un experto empieza un poco mejor</span><span>el enrutador le manda más tokens</span><span>se entrena con más y mejora otro poco</span><span>los demás expertos aprenden poco</span></p>

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/balance-light.png" width="760" alt="Cuánto trabaja de más el experto más ocupado durante el entrenamiento. Sus tokens, como múltiplo de los que le tocarían en un reparto igual, media de las 6 capas del modelo de 8 expertos: sin equilibrio, 2,48 al principio y 3,10 al final; con la pérdida auxiliar, 1,23 y 1,13; con sesgos y sin pérdida, 1,87 y 1,02" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/balance-dark.png" width="760" alt="Cuánto trabaja de más el experto más ocupado durante el entrenamiento. Sus tokens, como múltiplo de los que le tocarían en un reparto igual, media de las 6 capas del modelo de 8 expertos: sin equilibrio, 2,48 al principio y 3,10 al final; con la pérdida auxiliar, 1,23 y 1,13; con sesgos y sin pérdida, 1,87 y 1,02" loading="lazy">

Entrené la mezcla de 8 expertos en tres versiones: sin equilibrar nada, con la pérdida que describo enseguida y con el método de los sesgos, que viene después.

Sin equilibrio, ya en el paso 200 el experto más ocupado de cada capa recibe entre 2,6 y 3,1 veces los tokens que le tocan, y de ahí no baja nunca.

Al primero de estos modelos le di texto que no había visto. En tres de las seis capas un solo experto se llevó entre el 94 y el 98% de los tokens, y 9 de los 48 expertos recibieron menos de la décima parte de lo que les tocaba. Están prácticamente muertos. Sus pesos ocupan memoria y no aprenden casi nada.

Con la pérdida de equilibrio, el experto más ocupado se mantiene todo el tiempo en unas 1,1 veces su parte. La mezcla sin equilibrar sigue siendo mejor que el modelo denso, 3,013 frente a 3,062, pero peor que la equilibrada, y también menos previsible, con las tres semillas repartidas entre 2,991 y 3,030.

La pérdida de equilibrio que usa la mayoría de los modelos viene del Switch Transformer<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Referencia 5: Fedus, W., Zoph, B., &amp; Shazeer, N. (2022). Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120), 1–39.">5</a>]</sup>. Tomemos un lote de tokens. Sea $$f_i$$ la parte de las asignaciones de token a experto que fue a parar al experto $$i$$, y $$P_i$$, la probabilidad media que el enrutador le dio al experto $$i$$ en esos mismos tokens. La pérdida es

$$L_{\text{equilibrio}} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i ,$$

y se suma a la del modelo de lenguaje con un peso pequeño $$\alpha$$, 0,01 en el Switch Transformer y en mis pruebas. Si el enrutador reparte con igualdad perfecta, $$f_i = P_i = 1/E$$ y la suma multiplicada por $$E$$ vale 1. Si favorece a algunos expertos, sus $$f_i$$ grandes se multiplican por $$P_i$$ grandes y la suma crece.

Los dos factores hacen cosas distintas. $$f_i$$ es un recuento de decisiones, y un recuento no tiene gradiente. $$P_i$$ es una media de salidas del softmax, y sí lo tiene.

La pérdida empuja hacia abajo las probabilidades de los expertos ocupados, tanto más cuanto más ocupados están, y los tokens siguientes se van desviando hacia los otros. Aquí están los dos factores en dos enrutadores ya entrenados, uno con la pérdida y otro sin ella:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/aux-light.png" width="760" alt="Los dos factores de la pérdida de equilibrio en dos enrutadores entrenados. Parte de las asignaciones, f, y probabilidad media del enrutador, P, de cada experto de la capa 3, con texto no visto. Sin equilibrio, cada experto recibe entre el 0% y el 49% de las asignaciones, con probabilidades medias del 1% al 58%, y E por la suma de f·P da 2,68; con la pérdida auxiliar, entre el 11% y el 16%, con probabilidades del 11% al 15%, y el resultado es 1,00" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/aux-dark.png" width="760" alt="Los dos factores de la pérdida de equilibrio en dos enrutadores entrenados. Parte de las asignaciones, f, y probabilidad media del enrutador, P, de cada experto de la capa 3, con texto no visto. Sin equilibrio, cada experto recibe entre el 0% y el 49% de las asignaciones, con probabilidades medias del 1% al 58%, y E por la suma de f·P da 2,68; con la pérdida auxiliar, entre el 11% y el 16%, con probabilidades del 11% al 15%, y el resultado es 1,00" loading="lazy">

En la capa 3 del enrutador entrenado sin la pérdida, el experto 2 se lleva el 49% de las asignaciones, y la probabilidad media que le da el enrutador es de 0,58. Este enrutador no duda, tiene clarísimo quién es su favorito.

Los expertos 1 y 8 no reciben casi nada. Para este enrutador la pérdida valdría 2,68. Para el que se entrenó con ella vale 1,00, y sus ocho expertos reciben todos entre el 11% y el 16% de las asignaciones.

La pérdida añadida tiene un costo. Su gradiente llega a los mismos pesos que el de la pérdida del modelo de lenguaje y tira de ellos hacia una meta que no tiene nada que ver con predecir texto.

Wang y sus colegas, de DeepSeek, propusieron equilibrar sin pérdida<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Referencia 6: Wang, L., Gao, H., Zhao, C., Sun, X., &amp; Dai, D. (2024). Auxiliary-loss-free load balancing strategy for mixture-of-experts. arXiv.">6</a>]</sup>, y ese es el método de DeepSeek-V3<sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Referencia 7: DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv.">7</a>]</sup>. A cada experto se le da un término de sesgo $$b_i$$, que se suma a su puntuación en el momento de escoger los $$k$$ expertos, y solo entonces:

$$\mathcal{T} = \text{los } k \text{ mayores de } p_1 + b_1, \dots, p_E + b_E, \qquad \text{pesos calculados solo con } p_i.$$

Después de cada paso de entrenamiento, al sesgo de cada experto que recibió menos tokens que la media se le suma una cantidad pequeña, $$\gamma$$, y al de cada uno que recibió más se le resta $$\gamma$$.

Los sesgos no se aprenden por descenso de gradiente ni tocan los pesos del modelo. Hacen de guardia de tráfico que desvía vehículos de una fila a otra hasta igualarlas. Usé $$\gamma = 0{,}001$$, el valor de DeepSeek-V3 durante la mayor parte de su entrenamiento.

Como parten de cero y se mueven 0,001 por paso, necesitan tiempo. En los primeros 200 pasos el experto más ocupado recibe entre una vez y media y dos veces su parte.

Desde el paso 500, más o menos, los sesgos mantienen la carga más pareja que la pérdida. El más ocupado acaba con 1,02 veces su parte; con la pérdida acababa entre 1,10 y 1,13.

En calidad, a mi escala, los dos métodos empatan. Los sesgos acaban en 2,981 y la pérdida de equilibrio, en 2,985, y las semillas de cada uno se dispersan 0,014 y 0,008.

La comparación de DeepSeek, con modelos de mil millones de parámetros, apenas aclara más. La pérdida en la validación es de 2,253 con los sesgos, de 2,258 con una pérdida de equilibrio calculada en cada secuencia y de 2,253 con una calculada en el lote entero, como la mía<sup class="cite">[<a href="#ref-7" id="cite-9" data-ref="7" aria-label="Referencia 7: DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv.">7</a>]</sup>.

## Un cupo fijo para cada experto
{: id="a-fixed-budget-per-expert"}

Cuando los expertos viven en GPU distintas, no basta con que la carga sea pareja en promedio. Cada GPU tiene que reservar memoria para los tokens que recibirán sus expertos antes de saber cuántos serán, y en un acelerador las formas de los tensores se fijan de antemano.

Por eso el Switch Transformer y GShard le dan a cada experto una capacidad, un número fijo de plazas por lote<sup class="cite">[<a href="#ref-8" id="cite-10" data-ref="8" aria-label="Referencia 8: Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., Krikun, M., Shazeer, N., &amp; Chen, Z. (2021). GShard: scaling giant models with conditional computation and automatic sharding. ICLR 2021.">8</a>]</sup>:

$$C = c \cdot \frac{T\, k}{E},$$

donde $$T$$ es el número de tokens del lote, $$T k / E$$ es lo que le tocaría a cada experto con un reparto perfecto y el factor de capacidad $$c$$, casi siempre entre 1 y 2, deja margen para las desigualdades.

El experto descarta los tokens que no caben. Un token descartado se queda sin la aportación de ese experto; si todos los suyos están llenos, atraviesa la capa sin cambios, llevado solo por la conexión residual.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/capacity-light.png" width="760" alt="Un cupo fijo deja fuera los tokens que sobran. Tokens por experto frente a la capacidad, y parte de las asignaciones que se descarta con factores de 1 a 2, para tres enrutadores del modelo de 8 expertos. Sin equilibrio, el experto más ocupado recibe 3,89 veces su parte y se descarta el 33,3% con factor 1, el 26,3% con 1,25, el 21,4% con 1,5 y el 14,8% con 2; con la pérdida auxiliar, 1,25 veces, y 6,1%, 1,0%, 0,3% y 0,0%; con sesgos y sin pérdida, 1,17 veces, y 5,2%, 0,1%, 0,0% y 0,0%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/capacity-dark.png" width="760" alt="Un cupo fijo deja fuera los tokens que sobran. Tokens por experto frente a la capacidad, y parte de las asignaciones que se descarta con factores de 1 a 2, para tres enrutadores del modelo de 8 expertos. Sin equilibrio, el experto más ocupado recibe 3,89 veces su parte y se descarta el 33,3% con factor 1, el 26,3% con 1,25, el 21,4% con 1,5 y el 14,8% con 2; con la pérdida auxiliar, 1,25 veces, y 6,1%, 1,0%, 0,3% y 0,0%; con sesgos y sin pérdida, 1,17 veces, y 5,2%, 0,1%, 0,0% y 0,0%" loading="lazy">

A los enrutadores equilibrados un factor de 1 les queda justo. Cualquier desigualdad desborda, y se descarta entre el 5 y el 6% de las asignaciones. Con 1,25 la cifra baja al 1% o menos, y con 1,5 no se descarta prácticamente nada.

Con el enrutador entrenado sin equilibrio la historia es otra. Con un factor de 1 descarta un tercio de las asignaciones, y hasta con 2 descarta el 15%, porque sus expertos favoritos reciben casi cuatro veces lo que les toca.

Las asignaciones descartadas cuestan más de lo que hace pensar su número. En las secuencias de este análisis, que los modelos no habían visto, la pérdida de la mezcla equilibrada es de 2,97 sin límite, de 3,21 con el 6% de las asignaciones descartadas y de 3,01 con el 1%. Mis modelos se entrenaron sin límite de capacidad y nunca aprendieron a arreglárselas cuando falta un experto.

Un modelo que se entrena con límite se adapta. El Switch Transformer descartaba por lo general menos del 1% de los tokens<sup class="cite">[<a href="#ref-5" id="cite-11" data-ref="5" aria-label="Referencia 5: Fedus, W., Zoph, B., &amp; Shazeer, N. (2022). Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120), 1–39.">5</a>]</sup>, y según los autores de ST-MoE los modelos que descartan entre el 10 y el 15% pueden rendir más o menos igual que los que descartan menos del 1%<sup class="cite">[<a href="#ref-9" id="cite-12" data-ref="9" aria-label="Referencia 9: Zoph, B., Bello, I., Kumar, S., Du, N., Huang, Y., Dean, J., Shazeer, N., &amp; Fedus, W. (2022). ST-MoE: designing stable and transferable sparse expert models. arXiv.">9</a>]</sup>.

Descartar tokens es un arreglo a medio camino entre perder calidad y pagar el relleno, y los sistemas más nuevos lo evitan. MegaBlocks calcula los expertos como un solo producto disperso por bloques en el que cada uno recibe justo las filas que le mandaron<sup class="cite">[<a href="#ref-4" id="cite-13" data-ref="4" aria-label="Referencia 4: Gale, T., Narayanan, D., Young, C., &amp; Zaharia, M. (2023). MegaBlocks: efficient sparse training with mixture-of-experts. MLSys 2023.">4</a>]</sup>. DeepSeek-V3 no descarta tokens ni al entrenar ni en la inferencia, y confía en el equilibrio para que la carga quede pareja<sup class="cite">[<a href="#ref-7" id="cite-14" data-ref="7" aria-label="Referencia 7: DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv.">7</a>]</sup>.

## Qué aprenden los expertos
{: id="what-the-experts-learn"}

Nadie les dice a los expertos en qué especializarse, así que cabe preguntarse si lo hacen. Con mi corpus es fácil verlo, porque tiene un tercio de inglés, un tercio de ruso y un tercio de Python, tres clases de texto con distinto alfabeto, distinto vocabulario y distinta estructura. Si los tokens de un experto se reparten por igual entre las tres, ese experto no tiene preferencias.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/specialization-light.png" width="760" alt="De qué está hecho el trabajo de cada experto. El modelo de 8 expertos con texto no visto, a partes iguales en inglés, ruso y Python. Las capas del medio están mezcladas; la primera, y sobre todo la última, tienen expertos que se inclinan por una clase de texto. Expertos que reciben de una sola clase al menos el 60% de sus tokens: en la capa 1, 1 de ruso y 1 de Python; en la 2 y la 3, ninguno; en la 4, 1 de inglés y 2 de Python; en la 5, 2 de inglés, 1 de ruso y 2 de Python; en la 6, 1 de inglés, 2 de ruso y 2 de Python" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/specialization-dark.png" width="760" alt="De qué está hecho el trabajo de cada experto. El modelo de 8 expertos con texto no visto, a partes iguales en inglés, ruso y Python. Las capas del medio están mezcladas; la primera, y sobre todo la última, tienen expertos que se inclinan por una clase de texto. Expertos que reciben de una sola clase al menos el 60% de sus tokens: en la capa 1, 1 de ruso y 1 de Python; en la 2 y la 3, ninguno; en la 4, 1 de inglés y 2 de Python; en la 5, 2 de inglés, 1 de ruso y 2 de Python; en la 6, 1 de inglés, 2 de ruso y 2 de Python" loading="lazy">

En las primeras capas apenas hay preferencias, y en la 2 y la 3 ningún experto recibe de una sola clase de texto mucho más de la mitad de sus tokens. Después van apareciendo, con tres expertos inclinados por una clase en la capa 4 y cinco en la 5.

En la capa 6 los expertos ya se han repartido el inglés, el ruso y Python. Cinco de los ocho reciben entre el 83 y el 96% de sus tokens de una sola clase de texto, dos de Python, dos de ruso y uno de inglés; un sexto se inclina por el inglés con el 59%, y dos siguen mezclados.

La primera capa se aparta de sus vecinas. Uno de sus expertos recibe del ruso el 83% de los tokens, y otro, de Python, el 67%.

Lo mismo puede verse token a token en tres fragmentos cortos de texto no visto. Cada token lleva el color del experto al que va en primer lugar:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/tokens-light.png" width="760" alt="El primer experto de cada token en tres fragmentos no vistos. Son de inglés, de ruso y de Python, en la primera y en la última capa del modelo de 8 expertos ya entrenado; el color indica la clase de texto a la que pertenece al menos el 60% de los tokens de ese experto. Van a un experto de su clase, en la capa 1, 0 de 13 tokens de inglés, 10 de 17 de ruso y 6 de 16 de Python; en la capa 6, 10 de 13, 14 de 17 y 9 de 16. En la primera capa el experto del ruso toma sobre todo los trozos cirílicos de los nombres, y otro, los símbolos y saltos de línea de Python; en la última, 33 de los 46 tokens van a un experto de su clase" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/tokens-dark.png" width="760" alt="El primer experto de cada token en tres fragmentos no vistos. Son de inglés, de ruso y de Python, en la primera y en la última capa del modelo de 8 expertos ya entrenado; el color indica la clase de texto a la que pertenece al menos el 60% de los tokens de ese experto. Van a un experto de su clase, en la capa 1, 0 de 13 tokens de inglés, 10 de 17 de ruso y 6 de 16 de Python; en la capa 6, 10 de 13, 14 de 17 y 9 de 16. En la primera capa el experto del ruso toma sobre todo los trozos cirílicos de los nombres, y otro, los símbolos y saltos de línea de Python; en la última, 33 de los 46 tokens van a un experto de su clase" loading="lazy">

En la primera capa el enrutador clasifica los tokens por su aspecto. El experto del ruso se queda con президент y con la mayoría de los trozos en que el tokenizador cortó los nombres Либерии, Чарльз y Кинг: Л, иб, Ч, ар, ль, з, Д, Б, инг.

En Python, los =, _, (), try y los saltos de línea van a un experto que se inclina por el código. El inglés no tiene en esta capa ningún experto propio. A esta profundidad el vector de un token es todavía, más que nada, el token mismo, y el enrutador tiene poco más en que fijarse.

En la última capa, 10 de los 13 tokens de inglés, 14 de los 17 de ruso y 9 de los 16 de Python van a un experto de su clase.

Los demás, menos uno, van a los dos expertos mezclados de esta capa, y la mayoría son signos que comparten las tres clases de texto: los números 3 y 21, los puntos de las iniciales Д. y Б., y en Python los paréntesis, los dos puntos, el guion bajo y los saltos de línea.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En la última capa el enrutador clasifica los tokens por idioma, porque esa capa prepara la predicción del token siguiente, y lo que puede venir después depende antes que nada del idioma.
</div>

La especialización por temas, que es la que la gente suele esperar, es mucho más débil en los modelos grandes. Mistral buscó en Mixtral expertos en temas y no los encontró: «la distribución de las asignaciones de expertos es muy parecida en los artículos de ArXiv (escritos en LaTeX), en la biología (resúmenes de PubMed) y en los documentos de filosofía (PhilPapers)».

Lo que sí encontraron fue sintaxis: «en el código, los tokens de sangría se asignan siempre a los mismos expertos, sobre todo en la primera y la última capa, donde los estados ocultos están más correlacionados con la entrada y la salida del modelo»<sup class="cite">[<a href="#ref-10" id="cite-15" data-ref="10" aria-label="Referencia 10: Jiang, A. Q., et al. (2024). Mixtral of experts. arXiv.">10</a>]</sup>.

En OLMoE, entrenado desde cero con 64 expertos pequeños por capa, la especialización es mayor: «en arXiv, que tiene una distribución muy específica, con mucho texto científico, el primer experto de la capa 0 está especializado casi al 100%», y «la especialización por vocabulario es mayor en las capas posteriores»<sup class="cite">[<a href="#ref-11" id="cite-16" data-ref="11" aria-label="Referencia 11: Muennighoff, N., et al. (2025). OLMoE: open mixture-of-experts language models. ICLR 2025.">11</a>]</sup>.

Con los idiomas pasa otra cosa. En el estudio de ST-MoE los expertos entrenados con textos en varios idiomas no se especializaron en ninguno, y los autores le echaron la culpa al equilibrio. El grupo de tokens en el que se calculaba la pérdida contenía solo uno o unos pocos idiomas, de modo que cada experto tenía que aceptarlos todos para que la carga quedara pareja dentro del grupo<sup class="cite">[<a href="#ref-9" id="cite-17" data-ref="9" aria-label="Referencia 9: Zoph, B., Bello, I., Kumar, S., Du, N., Huang, Y., Dean, J., Shazeer, N., &amp; Fedus, W. (2022). ST-MoE: designing stable and transferable sparse expert models. arXiv.">9</a>]</sup>.

Mis lotes mezclan las tres clases de texto, y a un experto en inglés nunca le falta trabajo con la parte inglesa de cada lote.

## Expertos más pequeños y uno para todos
{: id="smaller-experts-and-one-for-everybody"}

Un experto de Mixtral<sup class="cite">[<a href="#ref-10" id="cite-18" data-ref="10" aria-label="Referencia 10: Jiang, A. Q., et al. (2024). Mixtral of experts. arXiv.">10</a>]</sup> es tan ancho como toda la red feed-forward de Mistral 7B, con el que comparte el resto de la arquitectura, y cada token escoge 2 de 8.

Los autores de DeepSeekMoE sostuvieron que eso es cortar demasiado grueso. Con solo 8 expertos, cada uno tiene que atender a una mezcla muy amplia de tokens, y lo que todos necesitan saber se aprende varias veces<sup class="cite">[<a href="#ref-12" id="cite-19" data-ref="12" aria-label="Referencia 12: Dai, D., et al. (2024). DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models. ACL 2024.">12</a>]</sup>. Su remedio tiene dos partes.

La primera es cortar cada experto en $$m$$ más pequeños y mandar cada token a $$m$$ veces más. Los parámetros y el cómputo se quedan como estaban y se multiplican las combinaciones entre las que puede escoger un token. En su ejemplo, tomar 2 de 16 expertos da 120 combinaciones, y tomar 8 de 64, cuatro veces más pequeños, da 4 426 165 368.

La segunda es reservar unos expertos compartidos, por los que pasan todos los tokens, para lo que todos necesitan, y dejar que los demás, los enrutados, se especialicen.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/fine-grained-light.png" width="760" alt="Tres maneras de cortar el mismo presupuesto de expertos. Ocho expertos, con dos por token, se combinan de 28 maneras; 32 expertos cuatro veces más pequeños, con ocho por token, el mismo cómputo y los mismos parámetros, de 10 518 300 maneras; DeepSeek-V3 tiene un experto compartido por el que pasan todos los tokens y 256 enrutados, con ocho por token, unas 4,1 × 10¹⁴ combinaciones" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/fine-grained-dark.png" width="760" alt="Tres maneras de cortar el mismo presupuesto de expertos. Ocho expertos, con dos por token, se combinan de 28 maneras; 32 expertos cuatro veces más pequeños, con ocho por token, el mismo cómputo y los mismos parámetros, de 10 518 300 maneras; DeepSeek-V3 tiene un experto compartido por el que pasan todos los tokens y 256 enrutados, con ocho por token, unas 4,1 × 10¹⁴ combinaciones" loading="lazy">

En mis modelos cortar más fino no cambió nada. La mezcla de 32 expertos acaba en 2,983 y la de 8, en 2,985, una diferencia que cabe de sobra en la dispersión de las semillas, y la fina cuesta más tiempo, 253 milisegundos por paso frente a 188, porque el trabajo de enrutar, ordenar y juntar crece con el número de expertos. Lo que sí lleva mejor es que le descarten tokens.

Con un factor de capacidad de 1 se le descarta el mismo 6% de las asignaciones que a la gruesa, pero la pérdida le sube 0,10 en lugar de 0,24. Con cada descarte, el token se queda sin uno de sus ocho expertos, y en la gruesa, sin uno de los dos.

Los argumentos a favor de los expertos finos vienen de modelos mayores. La comparación más pequeña de DeepSeekMoE es de 2 mil millones de parámetros, y en ella el modelo de expertos finos rinde más o menos como una mezcla GShard de 2,9 mil millones<sup class="cite">[<a href="#ref-12" id="cite-20" data-ref="12" aria-label="Referencia 12: Dai, D., et al. (2024). DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models. ACL 2024.">12</a>]</sup>. Es cien veces el tamaño de mis modelos, con un entrenamiento mucho más largo que mis 25 millones de tokens.

## Las mezclas en los modelos reales
{: id="mixtures-in-real-models"}

Estos son los expertos de los modelos abiertos tal como los describen sus archivos de configuración, por orden de aparición:

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/models-light.png" width="760" alt="Las mezclas de expertos de los modelos abiertos, por orden de publicación. Expertos enrutados por token y por capa y parámetros activos, en miles de millones: Mixtral 8x7B (diciembre de 2023), 2 de 8 expertos, 12,9 de 46,7; DeepSeek-V2 (mayo de 2024), 6 de 160 más 2 compartidos, 21 de 236; OLMoE-1B-7B (septiembre de 2024), 8 de 64, 1,3 de 6,9; DeepSeek-V3 (diciembre de 2024), 8 de 256 más 1 compartido, 37 de 671; Llama 4 Maverick (abril de 2025), 1 de 128 más 1 compartido, 17 de 400; Qwen3-235B-A22B (abril de 2025), 8 de 128, 22 de 235; Kimi K2 (julio de 2025), 8 de 384 más 1 compartido, 32 de 1000; GLM-4.5 (julio de 2025), 8 de 160 más 1 compartido, 32 de 355; gpt-oss-120b (agosto de 2025), 4 de 128, 5,1 de 116,8; Qwen3-Next-80B-A3B (septiembre de 2025), 10 de 512 más 1 compartido, 3 de 80; MiniMax-M2 (octubre de 2025), 8 de 256, 10 de 230; Qwen3.5-397B-A17B (febrero de 2026), 10 de 512 más 1 compartido, 17 de 397; DeepSeek-V4-Pro (abril de 2026), 6 de 384 más 1 compartido, 49 de 1600; Kimi K3 (junio de 2026), 16 de 896 más 2 compartidos, 104 de 2800" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/models-dark.png" width="760" alt="Las mezclas de expertos de los modelos abiertos, por orden de publicación. Expertos enrutados por token y por capa y parámetros activos, en miles de millones: Mixtral 8x7B (diciembre de 2023), 2 de 8 expertos, 12,9 de 46,7; DeepSeek-V2 (mayo de 2024), 6 de 160 más 2 compartidos, 21 de 236; OLMoE-1B-7B (septiembre de 2024), 8 de 64, 1,3 de 6,9; DeepSeek-V3 (diciembre de 2024), 8 de 256 más 1 compartido, 37 de 671; Llama 4 Maverick (abril de 2025), 1 de 128 más 1 compartido, 17 de 400; Qwen3-235B-A22B (abril de 2025), 8 de 128, 22 de 235; Kimi K2 (julio de 2025), 8 de 384 más 1 compartido, 32 de 1000; GLM-4.5 (julio de 2025), 8 de 160 más 1 compartido, 32 de 355; gpt-oss-120b (agosto de 2025), 4 de 128, 5,1 de 116,8; Qwen3-Next-80B-A3B (septiembre de 2025), 10 de 512 más 1 compartido, 3 de 80; MiniMax-M2 (octubre de 2025), 8 de 256, 10 de 230; Qwen3.5-397B-A17B (febrero de 2026), 10 de 512 más 1 compartido, 17 de 397; DeepSeek-V4-Pro (abril de 2026), 6 de 384 más 1 compartido, 49 de 1600; Kimi K3 (junio de 2026), 16 de 896 más 2 compartidos, 104 de 2800" loading="lazy">

En estos dos años y medio cambiaron tres cosas. Los expertos se multiplicaron y se encogieron. Mixtral tiene por capa 8 expertos de ancho 14 336; DeepSeek-V3, 256 de ancho 2048, y Kimi K3, 896.

Moonshot midió el efecto directamente en Kimi K2. Con un número fijo de parámetros activos, «aumentar el número total de expertos (es decir, aumentar la dispersión) baja de manera sistemática tanto la pérdida de entrenamiento como la de validación». Se quedaron con 8 de 384, un término medio entre la calidad y el costo de la infraestructura<sup class="cite">[<a href="#ref-13" id="cite-21" data-ref="13" aria-label="Referencia 13: Kimi Team (2025). Kimi K2: open agentic intelligence. arXiv.">13</a>]</sup>.

Krajewski y sus colegas llegaron a la misma conclusión con las leyes de escala. Hacer los expertos del tamaño de la capa feed-forward densa «no es óptimo en casi ningún presupuesto de cómputo»<sup class="cite">[<a href="#ref-14" id="cite-22" data-ref="14" aria-label="Referencia 14: Krajewski, J., et al. (2024). Scaling laws for fine-grained mixture of experts. ICML 2024.">14</a>]</sup>.

La parte activa bajó en consecuencia, del 28% de Mixtral al 3–5% de los modelos del último año. Un modelo guarda ya entre veinte y treinta veces más parámetros de los que usa para un token.

El experto compartido no convenció a todo el mundo. DeepSeek, Moonshot, Zhipu y los modelos Qwen más nuevos usan uno o dos; el equipo de OLMoE vio que «compartir un experto rinde un poco peor» y prescindió de él<sup class="cite">[<a href="#ref-11" id="cite-23" data-ref="11" aria-label="Referencia 11: Muennighoff, N., et al. (2025). OLMoE: open mixture-of-experts language models. ICLR 2025.">11</a>]</sup>, y Qwen3 tampoco lo tiene<sup class="cite">[<a href="#ref-15" id="cite-24" data-ref="15" aria-label="Referencia 15: Qwen Team (2025). Qwen3 technical report. arXiv.">15</a>]</sup>.

Tampoco son mezclas todas las capas. DeepSeek-V3 deja densas las tres primeras, y Llama 4 Maverick alterna capas densas con capas de mezcla, en las que un token va a 1 de 128 expertos enrutados y a uno compartido<sup class="cite">[<a href="#ref-16" id="cite-25" data-ref="16" aria-label="Referencia 16: Meta (2025). The Llama 4 herd: the beginning of a new era of natively multimodal AI innovation. Blog post.">16</a>]</sup>.

## Servir un modelo que casi todo el tiempo descansa
{: id="serving-a-model-that-is-mostly-idle"}

El primer costo de una mezcla es la memoria. Todos los expertos tienen que estar a mano, porque cualquier token puede necesitar a cualquiera. DeepSeek-V3 pide sitio para sus 671 mil millones de parámetros, unos 671 GB a un byte por parámetro en FP8, más que los 640 GB de un servidor con ocho GPU de 80 GB.

OpenAI consiguió meter gpt-oss-120b en una sola GPU de 80 GB. Para eso guardó los expertos, que suman más del 90% de todos los parámetros, en un formato de 4 bits, MXFP4<sup class="cite">[<a href="#ref-17" id="cite-26" data-ref="17" aria-label="Referencia 17: OpenAI (2025). gpt-oss-120b &amp; gpt-oss-20b model card. arXiv.">17</a>]</sup>.

Un modelo con todos sus expertos en la memoria lee solo unos pocos para cada token. Con un lote de uno, que es el caso de un chatbot en una computadora portátil, un paso de decodificación lee los pesos de la atención y $$k$$ expertos por capa, y nada más.

En la decodificación el límite lo pone la velocidad a la que llegan los pesos de la memoria, y la aritmética espera, así que el paso cuesta más o menos lo mismo que en un modelo denso que tuviera solo los parámetros activos.

De ahí que en las portátiles gusten tanto modelos como Qwen3-30B-A3B. Necesitan la memoria de un modelo de 30 mil millones de parámetros, pero leen solo unos 3 mil millones por token. llama.cpp tiene incluso opciones para dejar los expertos en la memoria principal de la computadora mientras el resto del modelo vive en la GPU, `--cpu-moe` para todos y `--n-cpu-moe N` para los de las N primeras capas<sup class="cite">[<a href="#ref-18" id="cite-27" data-ref="18" aria-label="Referencia 18: llama.cpp (2025). llama : add --n-cpu-moe option. Pull request #15077.">18</a>]</sup>. La GPU guarda entonces lo que necesita cualquier token, y de la memoria lenta cada token lee solo sus pocos expertos.

Un servidor decodifica muchas conversaciones a la vez, y el token de cada una escoge sus propios expertos. Si el enrutador reparte los tokens por igual, un experto se libra de un token dado con probabilidad $$1 - k/E$$, y de los $$B$$ tokens del lote, con probabilidad $$(1 - k/E)^B$$. La parte de los expertos que un paso de decodificación tiene que leer es, en promedio,

$$1 - \left(1 - \frac{k}{E}\right)^{B}.$$

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/decode-light.png" width="760" alt="Cuantas más secuencias hay en el lote, más expertos lee cada paso de decodificación. Parte de los expertos de una capa que hay que leer, con lotes de 1 a 256 secuencias, si el enrutador reparte los tokens por igual: Mixtral 8x7B (2 de 8), 25% con 1, 99% con 16 y 100% con 256; Qwen3-235B-A22B (8 de 128), 6%, 64% y 100%; DeepSeek-V3 (8 de 256), 3%, 40% y 100%; Kimi K2 (8 de 384), 2%, 29% y 100%. En nuestro enrutador entrenado, de 8 entre 32 expertos, medido: 25% con 1, 68% con 4, 99% con 16, 100% con 64 y 100% con 256" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/decode-dark.png" width="760" alt="Cuantas más secuencias hay en el lote, más expertos lee cada paso de decodificación. Parte de los expertos de una capa que hay que leer, con lotes de 1 a 256 secuencias, si el enrutador reparte los tokens por igual: Mixtral 8x7B (2 de 8), 25% con 1, 99% con 16 y 100% con 256; Qwen3-235B-A22B (8 de 128), 6%, 64% y 100%; DeepSeek-V3 (8 de 256), 3%, 40% y 100%; Kimi K2 (8 de 384), 2%, 29% y 100%. En nuestro enrutador entrenado, de 8 entre 32 expertos, medido: 25% con 1, 68% con 4, 99% con 16, 100% con 64 y 100% con 256" loading="lazy">

Mi enrutador, con 8 de 32 expertos, cae justo sobre su curva. Un paso de decodificación necesita el 25% de los expertos con una secuencia, el 90% con 8 y todos a partir de 32, como si cada token los escogiera al azar.

En un modelo que reparte sus tokens entre más expertos el ahorro dura más. DeepSeek-V3, con 8 de 256, lee el 3% de sus expertos enrutados con una secuencia, el 40% con 16 y el 87% con 64; a partir de unas 128 secuencias, casi todos.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El ahorro en tráfico de memoria, que hace rápida a una mezcla cuando el lote es de uno, desaparece con los lotes de un servidor. Queda el ahorro en aritmética, porque cada experto multiplica solo los tokens que lo han escogido.
</div>

Para que ese ahorro se convierta en velocidad, a cada experto tienen que llegarle tokens suficientes, o sus productos serán demasiado pequeños para la GPU. De eso se ocupa el paralelismo de expertos. Los expertos se reparten entre muchas GPU, cada una guarda unos pocos, y los tokens viajan hasta los suyos y vuelven.

<img class="tfs-figure tfs-light" src="/assets/posts/mixture-of-experts/es/expert-parallel-light.png" width="760" alt="Paralelismo de expertos en cuatro GPU. Cada una guarda dos de los ocho expertos y una cuarta parte de los tokens; las flechas siguen a los de la GPU 0. Tras el enrutador, cada token se manda a las GPU que tienen sus dos expertos, en un intercambio de todas con todas; los expertos procesan lo que han recibido, y un segundo intercambio devuelve los resultados a la GPU 0, donde se suman los dos de cada token" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/mixture-of-experts/es/expert-parallel-dark.png" width="760" alt="Paralelismo de expertos en cuatro GPU. Cada una guarda dos de los ocho expertos y una cuarta parte de los tokens; las flechas siguen a los de la GPU 0. Tras el enrutador, cada token se manda a las GPU que tienen sus dos expertos, en un intercambio de todas con todas; los expertos procesan lo que han recibido, y un segundo intercambio devuelve los resultados a la GPU 0, donde se suman los dos de cada token" loading="lazy">

A principios de 2025 DeepSeek contó cómo tenía montados V3 y R1 en producción, y el razonamiento es el mismo: «la gran dispersión del modelo exige un lote total extremadamente grande. Así cada experto tiene un lote suficiente, con más caudal y menos latencia. El paralelismo de expertos (EP) a gran escala, entre nodos, es esencial».

Para leer un prompt, una unidad de despliegue abarca 4 nodos y reparte los expertos en 32 partes; para decodificar, 18 nodos y 144 partes, y cada GPU guarda 2 expertos enrutados y el compartido. Cada nodo de 8 GPU escribe unos 14 800 tokens por segundo<sup class="cite">[<a href="#ref-19" id="cite-28" data-ref="19" aria-label="Referencia 19: DeepSeek-AI (2025). Day 6: one more thing, DeepSeek-V3/R1 inference system overview. GitHub.">19</a>]</sup>.

El precio es la comunicación. Cada capa de mezcla manda cada token a otras GPU y lo trae de vuelta, dos viajes por capa y 58 capas por token en DeepSeek-V3, y para que ese ir y venir no se note hay que esconderlo detrás del cómputo.

DeepSeek solapa la comunicación de un lote con el cómputo de otro y, al entrenar, limita cada token a expertos de 4 nodos como mucho, porque NVLink, dentro de un nodo, es unas 3,2 veces más rápido que InfiniBand entre nodos<sup class="cite">[<a href="#ref-7" id="cite-29" data-ref="7" aria-label="Referencia 7: DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv.">7</a>]</sup>.

## Cuándo conviene una mezcla
{: id="when-a-mixture-is-the-right-choice"}

Una mezcla de expertos paga con memoria lo que ahorra en cómputo. Para la misma calidad necesita menos operaciones por token que un modelo denso; a cambio guarda todos los expertos en la memoria y, servida a gran escala, lleva y trae cada token entre las GPU en todas las capas.

En cómputo se gana de verdad, y mucho. El Switch Transformer alcanzó la calidad de un T5-Base denso «en la séptima parte del tiempo» con el mismo cómputo por token<sup class="cite">[<a href="#ref-5" id="cite-30" data-ref="5" aria-label="Referencia 5: Fedus, W., Zoph, B., &amp; Shazeer, N. (2022). Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120), 1–39.">5</a>]</sup>.

En tiempo de reloj se gana menos, porque enrutar y mover tokens lleva un tiempo que no sale en ningún recuento de operaciones. A la mezcla del equipo de OLMoE le bastó más o menos la tercera parte de los tokens para alcanzar la calidad del modelo denso, pero en tiempo fue solo el doble de rápida, aproximadamente<sup class="cite">[<a href="#ref-11" id="cite-31" data-ref="11" aria-label="Referencia 11: Muennighoff, N., et al. (2025). OLMoE: open mixture-of-experts language models. ICLR 2025.">11</a>]</sup>.

El trato conviene, pues, donde el cuello de botella es el cómputo y la memoria sobra. Así ocurre al entrenar modelos grandes y al servirlos a muchos usuarios a la vez, en clústeres donde a cada experto le llegan tokens suficientes para no parar. Conviene menos donde aprieta la memoria o hay poco tráfico.

Los autores de GLaM, una de las primeras mezclas grandes, ya advertían de que los modelos dispersos, como también se llama a las mezclas, necesitan más dispositivos, y eso encarece el servicio, sobre todo cuando hay poco tráfico<sup class="cite">[<a href="#ref-20" id="cite-32" data-ref="20" aria-label="Referencia 20: Du, N., et al. (2022). GLaM: efficient scaling of language models with mixture-of-experts. ICML 2022.">20</a>]</sup>.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

El ajuste fino también pide cuidado. En el estudio de ST-MoE los modelos dispersos se sobreajustaban con facilidad. En una tarea con 250 ejemplos de entrenamiento el disperso quedó por debajo del denso, y los dispersos necesitaron su propia configuración de ajuste, con lotes más pequeños y una tasa de aprendizaje mayor<sup class="cite">[<a href="#ref-9" id="cite-33" data-ref="9" aria-label="Referencia 9: Zoph, B., Bello, I., Kumar, S., Du, N., Huang, Y., Dean, J., Shazeer, N., &amp; Fedus, W. (2022). ST-MoE: designing stable and transferable sparse expert models. arXiv.">9</a>]</sup>.
</div>

Una portátil con mucha memoria y un procesador modesto es un caso aparte. En la memoria le caben todos los expertos, y con un lote de uno cada token lee solo los pocos que necesita.

## Fuentes
{: id="references"}

1. {:#ref-1} Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79). *Neural Computation*, 3(1), 79–87. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). *ICLR 2017*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). *EMNLP 2021*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Gale, T., Narayanan, D., Young, C., & Zaharia, M. (2023). [MegaBlocks: efficient sparse training with mixture-of-experts](https://arxiv.org/abs/2211.15841). *MLSys 2023*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity](https://arxiv.org/abs/2101.03961). *Journal of Machine Learning Research*, 23(120), 1–39. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). [Auxiliary-loss-free load balancing strategy for mixture-of-experts](https://arxiv.org/abs/2408.15664). arXiv. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., Krikun, M., Shazeer, N., & Chen, Z. (2021). [GShard: scaling giant models with conditional computation and automatic sharding](https://arxiv.org/abs/2006.16668). *ICLR 2021*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Zoph, B., Bello, I., Kumar, S., Du, N., Huang, Y., Dean, J., Shazeer, N., & Fedus, W. (2022). [ST-MoE: designing stable and transferable sparse expert models](https://arxiv.org/abs/2202.08906). arXiv. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Jiang, A. Q., et al. (2024). [Mixtral of experts](https://arxiv.org/abs/2401.04088). arXiv. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Muennighoff, N., et al. (2025). [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060). *ICLR 2025*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Dai, D., et al. (2024). [DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models](https://arxiv.org/abs/2401.06066). *ACL 2024*. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv. <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Krajewski, J., et al. (2024). [Scaling laws for fine-grained mixture of experts](https://arxiv.org/abs/2402.07871). *ICML 2024*. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Qwen Team (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Meta (2025). [The Llama 4 herd: the beginning of a new era of natively multimodal AI innovation](https://ai.meta.com/blog/llama-4-multimodal-intelligence/). Entrada de blog. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} llama.cpp (2025). [llama : add --n-cpu-moe option](https://github.com/ggml-org/llama.cpp/pull/15077). Pull request #15077. <a class="ref-back" href="#cite-27" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} DeepSeek-AI (2025). [Day 6: one more thing, DeepSeek-V3/R1 inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md). GitHub. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Du, N., et al. (2022). [GLaM: efficient scaling of language models with mixture-of-experts](https://arxiv.org/abs/2112.06905). *ICML 2022*. <a class="ref-back" href="#cite-32" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
