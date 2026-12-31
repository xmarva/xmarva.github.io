---
layout: post
lang: es
permalink: /es/blog/2026/hybrid-attention/
title: "Por qué los nuevos LLM reservan la atención completa para unas pocas capas"
date: 2026-01-15 12:00:00
last_updated: 2026-11-02
description: "Atención lineal, regla delta y Gated DeltaNet en PyTorch, con una prueba de memoria, tiempos de GPU y las cuentas de Qwen3-Next y Kimi Linear"
tags: [machine-learning, transformers, attention, linear-attention, llm]
categories: machine-learning
featured: false
thumbnail: /assets/posts/hybrid-attention/es/cover.png
og_image: https://modelsofmind.com/assets/posts/hybrid-attention/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

En Qwen3-Next, Kimi Linear y los demás modelos híbridos, la mayoría de las capas son recurrentes. Resumen lo que leen en un estado de tamaño fijo, no guardan caché y escribir un token les cuesta siempre lo mismo. A cambio pierden la memoria exacta, porque en un estado de $$d \times d$$ caben, sin pérdidas, $$d$$ pares de clave y valor como mucho.

Unas pocas capas de atención completa devuelven la capacidad de buscar, aunque importa dónde se coloquen. En una prueba pequeña, las mismas cuatro capas recordaron todos los valores con la atención en segundo lugar y muchos menos con la atención en el último.

Lo que ahorra un híbrido es caché. Queda cuatro veces más pequeña si una de cada cuatro capas conserva la atención completa, y ocho veces si la conserva una de cada ocho. El ahorro se nota donde los contextos son largos y muchas conversaciones comparten una GPU.

<div class="stats">
<div class="stat"><span class="stat-value">3 GiB</span><span class="stat-label">ocupa la caché de Qwen3-Next en una conversación de 128K tokens, frente a los 32 GiB de Qwen3-32B</span></div>
<div class="stat"><span class="stat-value">36%</span><span class="stat-label">de los valores recuerda DeltaNet cuando los pares son 32, y es el mejor de los modelos puramente recurrentes</span></div>
<div class="stat"><span class="stat-value">16×</span><span class="stat-label">más rápida es una capa recurrente que una de atención al escribir un token cuando ya hay 65K</span></div>
</div>
</aside>

Qwen3-32B, un modelo denso de abril de 2025, guarda 32 GiB de claves y valores para una sola conversación de 128 mil tokens, más o menos la mitad de lo que ocupan sus pesos. A Qwen3-Next, que el mismo equipo publicó unos meses después, le bastan 3 GiB para la misma longitud, y eso sin comprimir la caché ni saltarse tokens.

Sencillamente, tres de cada cuatro capas no tienen caché. Leen como una red recurrente, que va resumiendo el texto en un estado de tamaño fijo, y solo la cuarta es de atención corriente.

Qwen3-Next no está solo. Jamba, los modelos Nemotron-H, Kimi Linear y, durante un tiempo, MiniMax tomaron la misma decisión, la de conservar la atención completa en unas pocas capas y poner algo más barato en las demás.

En este artículo construyo desde cero la parte barata, de la atención lineal a la regla delta con compuertas, y pruebo qué es capaz de recordar y qué no. Después miro cómo combinan las dos partes los modelos de verdad y qué se gana con ello en una GPU.

## Lo que recuerda la atención
{: id="what-attention-remembers"}

Todas las capas de atención de un Transformer contestan, para cada token, a la misma pregunta: cuáles de los tokens anteriores importan aquí y qué dicen. La atención con softmax la contesta por fuerza bruta. Cada token deja a su paso una clave, que dice de qué trata, y un valor, que dice qué aporta.

El token nuevo llega con una consulta, la compara con todas las claves, convierte las puntuaciones en pesos con un softmax y se queda con la suma ponderada de los valores:

$$o_t = \sum_{j \le t} \frac{\exp(q_t \cdot k_j / \sqrt{d})}{\sum_{i \le t} \exp(q_t \cdot k_i / \sqrt{d})}\, v_j .$$

Aquí nunca se tira nada. Para escribir el token $$t$$, la capa necesita las claves y los valores de los $$t-1$$ tokens anteriores, y por eso los motores de inferencia los guardan en una *caché KV* en vez de calcularlos otra vez.

La memoria crece, por tanto, al mismo paso que el texto. Y como cada token nuevo la relee entera, leer un texto de $$n$$ tokens lleva un tiempo proporcional a $$n^2$$.

Imagine una biblioteca que conserva todos los libros que le han llegado y que, a cada pregunta, repasa el catálogo completo. Las respuestas son exactas, pero el edificio tiene que crecer con la colección.

## Atención sin softmax
{: id="attention-without-the-softmax"}

La culpa de tanta relectura la tiene el softmax, porque la exponencial ata cada consulta a cada clave. Katharopoulos y sus colegas pusieron en lugar de $$\exp(q \cdot k)$$ un producto escalar de características, $$\phi(q) \cdot \phi(k)$$, con una función positiva como $$\phi(x) = \mathrm{elu}(x) + 1$$, y vieron que del resto se encarga la propiedad asociativa<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Katharopoulos, A., Vyas, A., Pappas, N., &amp; Fleuret, F. (2020). Transformers are RNNs: fast autoregressive Transformers with linear attention. ICML 2020.">1</a>]</sup>:

$$o_t = \frac{\sum_{j \le t} \big(\phi(q_t)^\top \phi(k_j)\big) v_j}{\sum_{j \le t} \phi(q_t)^\top \phi(k_j)} = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}, \qquad S_t = \sum_{j \le t} \phi(k_j)\, v_j^\top, \quad z_t = \sum_{j \le t} \phi(k_j).$$

La consulta ya no está dentro de la suma. Todo lo que la capa necesita del pasado cabe ahora en $$S_t$$, una matriz de $$d \times d$$, y en $$z_t$$, un vector, y los dos se ponen al día sumando un término por token:

$$S_t = S_{t-1} + \phi(k_t)\, v_t^\top .$$

Esto es una red recurrente. Su estado mide lo mismo después de diez tokens que después de diez millones, escribir un token cuesta igual en cualquier posición y no hay caché. Si el mismo cálculo se hace para todas las posiciones a la vez, reaparece la fórmula de la atención con los paréntesis cambiados de sitio:

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/associativity-light.png" width="760" alt="El mismo producto calculado en dos órdenes. Con 32 768 tokens y cabezas de 128 dimensiones, multiplicar primero las consultas por las claves da una matriz de 32 768 por 32 768 puntuaciones, 1 073 741 824 números, antes de llegar a los valores; multiplicar primero las claves por los valores da una matriz de 128 por 128, 16 384 números, que luego leen todas las consultas. Sin el softmax en medio, el orden es libre" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/associativity-dark.png" width="760" alt="El mismo producto calculado en dos órdenes. Con 32 768 tokens y cabezas de 128 dimensiones, multiplicar primero las consultas por las claves da una matriz de 32 768 por 32 768 puntuaciones, 1 073 741 824 números, antes de llegar a los valores; multiplicar primero las claves por los valores da una matriz de 128 por 128, 16 384 números, que luego leen todas las consultas. Sin el softmax en medio, el orden es libre" loading="lazy">

Las dos formas calculan los mismos números en distinto orden. En el código, la recurrente recorre las posiciones en un bucle y la paralela construye la matriz de puntuaciones con la máscara puesta:

```python
def linear_recurrent(q, k, v):
    q, k = feature(q), feature(k)
    state = q.new_zeros(*q.shape[:2], q.shape[-1], v.shape[-1])  # S = sum of k v^T
    norm = q.new_zeros(*q.shape[:2], q.shape[-1])                # z = sum of k
    out = []
    for t in range(q.shape[2]):
        state = state + k[:, :, t, :, None] * v[:, :, t, None, :]
        norm = norm + k[:, :, t]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], state)
                   / torch.einsum("bhk,bhk->bh", q[:, :, t], norm)[..., None])
    return torch.stack(out, dim=2)

def linear_attention(q, k, v):
    q, k = feature(q), feature(k)
    causal = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool).tril()
    scores = (q @ k.transpose(-1, -2)).masked_fill(~causal, 0)
    return (scores @ v) / scores.sum(-1, keepdim=True)
```

Con entradas aleatorias y en precisión doble, las dos funciones coinciden hasta cerca de $$10^{-15}$$, puro error de redondeo. La forma recurrente le sirve a la capa para escribir, token a token; la paralela, para entrenarse con todas las posiciones a la vez.

La forma paralela deja ver también un inconveniente. Sigue construyendo una matriz de $$n \times n$$ puntuaciones, porque con la máscara causal cada posición necesita su propio trozo inicial de la suma y los paréntesis no se pueden mover sin más. Para entrenar con eficiencia una capa lineal hace falta una tercera forma, <a class="arrow-link" href="#training-a-recurrence-in-parallel">que llega más adelante</a>.

## Una memoria de tamaño fijo
{: id="a-memory-of-fixed-size"}

Lo que cuesta un estado fijo se lee en la propia fórmula. El estado es una sola matriz. Cada par $$(k_j, v_j)$$ se suma a los mismos $$d^2$$ números, y para recordar el valor guardado bajo una clave la capa multiplica el estado por ella:

$$S^\top k_i = \sum_j (k_j \cdot k_i)\, v_j = (k_i \cdot k_i)\, v_i + \sum_{j \ne i} (k_j \cdot k_i)\, v_j .$$

El primer término es el valor guardado. El segundo es la interferencia, es decir, todos los demás pares, cada uno con un peso según lo que se parezca su clave a $$k_i$$. Si las claves son ortogonales, la interferencia es exactamente cero, pero en un espacio de $$d$$ dimensiones solo caben $$d$$ direcciones ortogonales.

A partir de ahí, cada par nuevo emborrona los que ya estaban. La biblioteca se ha convertido en una hoja de cuaderno donde cada nota se escribe encima de las otras, y que se deja leer mientras hay pocas.

La atención con softmax no tiene ese límite porque nunca mezcla las notas. Las conserva todas, deja que la exponencial escoja la buena y lo paga con una caché que crece. Todo lo que sigue gira en torno a este dilema entre el estado fijo y el recuerdo exacto.

Arora y sus colegas lo midieron en varias arquitecturas eficientes y lo llamaron «un compromiso clave entre el tamaño del estado de un modelo y su capacidad de recordar»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Arora, S., et al. (2024). Simple linear attention language models balance the recall-throughput tradeoff. ICML 2024.">2</a>]</sup>. Cuanto menor es el estado que el modelo conserva mientras lee, peor recuerda.

## Escribir con la regla delta
{: id="writing-with-the-delta-rule"}

Sumar sin más tiene otro problema, más discreto. Si la misma clave vuelve con un valor nuevo, como una variable a la que se le asigna otra cosa, el estado guarda la suma del viejo y del nuevo, y al leerlo sale una mezcla de los dos. En este cuaderno no se puede tachar.

El remedio es de 1960. Widrow y Hoff entrenaban por entonces sus neuronas lineales con lo que acabaría llamándose la regla delta, que consiste en comparar la salida con el objetivo y mover los pesos en proporción al error<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Widrow, B., &amp; Hoff, M. E. (1960). Adaptive switching circuits. IRE WESCON Convention Record, 4, 96–104.">3</a>]</sup>.

Schlag, Irie y Schmidhuber se dieron cuenta de que el estado de la atención lineal es una matriz de pesos en la que se escribe a cada paso, y propusieron escribirla de la misma manera<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Schlag, I., Irie, K., &amp; Schmidhuber, J. (2021). Linear Transformers are secretly fast weight programmers. ICML 2021.">4</a>]</sup>. Antes de guardar $$v_t$$ bajo $$k_t$$, se lee lo que ya hay y se escribe solo la diferencia:

$$S_t = S_{t-1} + \beta_t\, k_t \big(v_t - S_{t-1}^\top k_t\big)^\top = (I - \beta_t k_t k_t^\top)\, S_{t-1} + \beta_t\, k_t v_t^\top ,$$

donde $$k_t$$ tiene longitud uno y $$\beta_t \in (0, 1)$$ es la fuerza de escritura, que la capa calcula para cada token. Esto es un paso de descenso de gradiente sobre el error de la memoria para esa clave, $$\tfrac12 \lVert S^\top k_t - v_t \rVert^2$$, con tasa de aprendizaje $$\beta_t$$; el gradiente respecto a $$S$$ es $$k_t (S^\top k_t - v_t)^\top$$.

Con $$\beta_t = 1$$ se borra el valor viejo de $$k_t$$ y el nuevo queda guardado con exactitud. Una capa que escribe así se llama *DeltaNet*. Vista en el espacio de los valores, una escritura tiene este aspecto:

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/delta-step-light.png" width="760" alt="Una escritura con la regla delta en el espacio de los valores. La memoria devuelve para la clave un valor viejo, el nuevo está en otro sitio y la línea discontinua que los une es el error. Una escritura de fuerza 0,5 lleva la respuesta de la memoria a mitad de camino, y una de fuerza 1, justo hasta el valor nuevo; la suma, en cambio, añadiría el valor nuevo al viejo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/delta-step-dark.png" width="760" alt="Una escritura con la regla delta en el espacio de los valores. La memoria devuelve para la clave un valor viejo, el nuevo está en otro sitio y la línea discontinua que los une es el error. Una escritura de fuerza 0,5 lleva la respuesta de la memoria a mitad de camino, y una de fuerza 1, justo hasta el valor nuevo; la suma, en cambio, añadiría el valor nuevo al viejo" loading="lazy">

Puestas una al lado de otra, las tres memorias se distinguen por lo que guardan y por cómo las cambia un par nuevo:

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/memories-light.png" width="760" alt="Tres maneras de recordar los tokens leídos. La atención con softmax guarda la clave y el valor de cada token, así que su memoria crece con el texto y cada consulta se compara con todas las claves; la atención lineal guarda una sola matriz de tamaño fijo y le suma el producto exterior de cada clave y su valor; la regla delta guarda la misma matriz, pero antes lee lo que hay bajo la clave nueva y escribe solo la diferencia" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/memories-dark.png" width="760" alt="Tres maneras de recordar los tokens leídos. La atención con softmax guarda la clave y el valor de cada token, así que su memoria crece con el texto y cada consulta se compara con todas las claves; la atención lineal guarda una sola matriz de tamaño fijo y le suma el producto exterior de cada clave y su valor; la regla delta guarda la misma matriz, pero antes lee lo que hay bajo la clave nueva y escribe solo la diferencia" loading="lazy">

¿Cuánto se gana con poder corregir? Un experimento pequeño enseña las dos caras del asunto. Tomé una memoria de $$64 \times 64$$ y unas claves y valores aleatorios de longitud uno, los escribí una vez sumando y otra con la regla delta, y al leer busqué el valor guardado más cercano. De referencia sirve la atención con softmax, que conserva todos los pares.

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/memory-light.png" width="760" alt="Cuántos pares caben en cada memoria y cuál se deja corregir. A la izquierda, la parte recordada de unos pares de 64 dimensiones con una memoria de 64 por 64; la atención con softmax, que los guarda todos, los recuerda siempre; la suma de productos exteriores recuerda el 98% de 128 pares y el 34% de 512, y la regla delta, el 53% y el 13%, los más recientes. A la derecha, después de 32 pares algunas claves reciben un valor nuevo; la regla delta devuelve el nuevo el 100% de las veces, y la suma y la atención con softmax, más o menos la mitad" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/memory-dark.png" width="760" alt="Cuántos pares caben en cada memoria y cuál se deja corregir. A la izquierda, la parte recordada de unos pares de 64 dimensiones con una memoria de 64 por 64; la atención con softmax, que los guarda todos, los recuerda siempre; la suma de productos exteriores recuerda el 98% de 128 pares y el 34% de 512, y la regla delta, el 53% y el 13%, los más recientes. A la derecha, después de 32 pares algunas claves reciben un valor nuevo; la regla delta devuelve el nuevo el 100% de las veces, y la suma y la atención con softmax, más o menos la mitad" loading="lazy">

El panel izquierdo trae una sorpresa. A partir de 64 pares, la simple suma recuerda más que la regla delta. Con $$\beta_t = 1$$, cada escritura hace que la memoria devuelva exactamente $$v_t$$ para $$k_t$$ y, como las claves aleatorias no son ortogonales, mueve de paso lo que devuelve para todas las claves anteriores que se solapan con $$k_t$$.

Cuando la memoria está llena, la regla delta conserva bien los pares recientes y mal los viejos. La suma conserva un borrón de todos, en el que el valor más cercano sigue siendo muchas veces el correcto.

En el panel derecho se ve para qué sirve la regla delta. Después de 32 pares, algunas claves reciben un valor nuevo, y ese es el que devuelve casi siempre.

La suma devuelve el viejo más el nuevo, un resultado que solo cae más cerca del nuevo la mitad de las veces, poco más o menos. La atención con softmax, tal como está escrita aquí, no lo hace mejor, porque ve dos claves idénticas y promedia sus valores.

Un Transformer entrenado puede distinguir por la posición qué par llegó después. Este juguete no tiene posiciones.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

La regla delta no agranda la memoria. Una matriz de $$d \times d$$ sigue siendo una matriz de $$d \times d$$, y en ella caben sin pérdidas $$d$$ pares como mucho, se escriban como se escriban. Lo que aporta la regla delta es la capacidad de corregir lo guardado, de la que la suma carece por completo.
</div>

## Olvidar a propósito
{: id="forgetting-on-purpose"}

Corregir sirve para los valores que cambian y no ayuda con el problema contrario. Un texto largo avanza, y buena parte de lo que guarda el estado deja de importar. Una memoria de tamaño fijo necesita alguna manera de soltar lastre.

Para eso están las compuertas. RetNet multiplicaba el estado en cada paso por un decaimiento fijo<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Sun, Y., et al. (2023). Retentive network: a successor to Transformer for large language models. arXiv.">5</a>]</sup>, Gated Linear Attention hizo que ese decaimiento dependiera del token<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Yang, S., Wang, B., Shen, Y., Panda, R., &amp; Kim, Y. (2024). Gated linear attention Transformers with hardware-efficient training. ICML 2024.">6</a>]</sup>, y los autores de Mamba-2 mostraron que su propio modelo de espacio de estados selectivo es atención lineal con una compuerta escalar que depende de los datos<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Dao, T., &amp; Gu, A. (2024). Transformers are SSMs: generalized models and efficient algorithms through structured state space duality. ICML 2024.">7</a>]</sup>. *Gated DeltaNet* junta la compuerta con la regla delta<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Yang, S., Kautz, J., &amp; Hatamizadeh, A. (2025). Gated delta networks: improving Mamba2 with delta rule. ICLR 2025.">8</a>]</sup>:

$$S_t = \alpha_t \,(I - \beta_t k_t k_t^\top)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad \alpha_t \in (0, 1).$$

Tanto $$\alpha_t$$ como $$\beta_t$$ se calculan a partir del token actual, de modo que la capa decide mientras lee cuándo olvidar y con cuánta firmeza escribir.

Las dos partes se reparten el trabajo. En palabras de los autores, la compuerta «puede vaciar enseguida la memoria con $$\alpha_t \to 0$$», y con $$\alpha_t \to 1$$ la capa «pasa a ser, a efectos prácticos, la regla delta pura» y corrige entradas sueltas sin tocar el resto.

Sobre esta capa está construido Qwen3-Next, y Kimi Delta Attention es la misma actualización con una compuerta para cada canal del estado en lugar de una por cabeza<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Kimi Team (2025). Kimi Linear: an expressive, efficient attention architecture. arXiv.">9</a>]</sup>.

## Entrenar una recurrencia en paralelo
{: id="training-a-recurrence-in-parallel"}

Una recurrencia que avanza posición a posición se lleva mal con las GPU, que son rápidas con productos de matrices grandes y lentas con bucles de diez mil actualizaciones diminutas. La solución es cortar la secuencia en trozos.

Dentro de un trozo de 64 tokens, las escrituras dependen unas de otras solo a través de un pequeño sistema triangular inferior, que se resuelve con productos de matrices. De un trozo al siguiente pasa solo el estado, de $$d \times d$$<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Yang, S., Wang, B., Zhang, Y., Shen, Y., &amp; Kim, Y. (2024). Parallelizing linear Transformers with the delta rule over sequence length. NeurIPS 2024.">10</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/chunks-light.png" width="760" alt="Cómo se entrena en paralelo una capa recurrente. La secuencia se corta en trozos de 64 tokens; dentro de cada uno, todas las posiciones se calculan a la vez con productos de matrices, y al siguiente pasa solo el estado, de d por d, con un paso por trozo en lugar de uno por token" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/chunks-dark.png" width="760" alt="Cómo se entrena en paralelo una capa recurrente. La secuencia se corta en trozos de 64 tokens; dentro de cada uno, todas las posiciones se calculan a la vez con productos de matrices, y al siguiente pasa solo el estado, de d por d, con un paso por trozo en lugar de uno por token" loading="lazy">

La forma por trozos es exacta. Mi versión en PyTorch puro coincide con el bucle token a token hasta $$1{,}4 \times 10^{-15}$$ en precisión doble, con compuerta o sin ella, y es la que uso para entrenar en los experimentos de más abajo. Los modelos de producción usan los kernels en Triton de [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), que hacen lo mismo mucho más rápido.

## Una prueba de recuerdo asociativo
{: id="a-test-of-memory-associative-recall"}

La pérdida de un modelo de lenguaje dice poco de su memoria, porque en buena medida la palabra siguiente se predice sin ella. Más directo es pedirle que recuerde lo que se le contó. En la prueba de recuerdo asociativo con varias consultas (multi-query associative recall), una secuencia enumera pares de clave y valor y después pregunta por los valores con las claves barajadas<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Arora, S., et al. (2023). Zoology: measuring and improving recall in efficient language models. ICLR 2024.">11</a>]</sup>:

```
k1 v1  k2 v2  ...  kN vN   |   q1 a1  q2 a2  ...  qN aN
```

Cada $$q_i$$ es una de las claves, y el modelo tiene que poner detrás el valor correcto. Es la habilidad que hace falta para contestar a una pregunta sobre un documento largo, usar un nombre definido cuarenta páginas atrás o llamar a una función con los argumentos descritos al principio del prompt.

En esta tarea entrené seis modelos pequeños, de cuatro capas de ancho 64 y dos cabezas, iguales en todo menos en la manera de mezclar los tokens. El primero lleva atención con softmax en las cuatro capas; los tres siguientes, atención lineal, DeltaNet y Gated DeltaNet; los dos últimos son híbridos, con tres capas Gated DeltaNet y una de atención con softmax.

En un híbrido la capa de atención es la segunda. En el otro es la de arriba del todo, el lugar que le toca en cada bloque de cuatro de Qwen3-Next.

Todas las capas, también la de atención, pasan antes sus consultas, claves y valores por una convolución corta sobre las cuatro últimas posiciones, como hacen Mamba y DeltaNet, para que cada valor pueda llevar consigo su clave.

Cada modelo vio 64 secuencias aleatorias recién hechas en cada uno de sus 4000 pasos y se examinó con otras que no había visto. Los que llevan capas Gated DeltaNet se entrenaron en un Apple M2 y los demás, en una T4 ([código](https://github.com/mlsamurai/articles/tree/main/hybrid_attention)).

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/mqar-light.png" width="760" alt="Qué parte de los valores recuerda cada modelo con 4, 8, 16, 32 y 64 pares de clave y valor. Son seis modelos de cuatro capas y ancho 64. Transformer: 100%, 100%, 100%, 100%, 100%; híbrido con la atención en la segunda capa: 100%, 100%, 100%, 100%, 100%; híbrido con la atención arriba: 100%, 100%, 26%, 12%, 1%; Gated DeltaNet: 100%, 98%, 19%, 2%, 0%; DeltaNet: 100%, 100%, 71%, 36%, 13%; atención lineal: 97%, 82%, 76%, 26%, 0%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/mqar-dark.png" width="760" alt="Qué parte de los valores recuerda cada modelo con 4, 8, 16, 32 y 64 pares de clave y valor. Son seis modelos de cuatro capas y ancho 64. Transformer: 100%, 100%, 100%, 100%, 100%; híbrido con la atención en la segunda capa: 100%, 100%, 100%, 100%, 100%; híbrido con la atención arriba: 100%, 100%, 26%, 12%, 1%; Gated DeltaNet: 100%, 98%, 19%, 2%, 0%; DeltaNet: 100%, 100%, 71%, 36%, 13%; atención lineal: 97%, 82%, 76%, 26%, 0%" loading="lazy">

El Transformer recuerda todos los valores en todos los tamaños del gráfico. Los tres modelos recurrentes aguantan mientras hay pocos pares y se vienen abajo entre 8 y 32. Con 32 pares, DeltaNet recuerda el 36% de los valores; la atención lineal, el 26%, y Gated DeltaNet, el 2%. Con 64, el mejor de los tres es otra vez DeltaNet, con el 13%.

Aquí cada cabeza trabaja con claves de 32 números, así que, por el límite de antes, en su estado caben sin pérdidas 32 pares como mucho, y ya con 16 los tres quedan lejos de recordarlo todo.

Con 128 pares ni siquiera el Transformer aprendió la tarea en 4000 pasos, y por eso el gráfico termina en 64.

Gated DeltaNet, el más nuevo de los tres, queda el último de 16 pares en adelante. Es menos raro de lo que parece, porque en esta prueba la compuerta no tiene nada que hacer. Hay que guardar cada par hasta que llegue su pregunta, y olvidar solo sirve para perder información.

Los autores de Gated DeltaNet entrenaron modelos de 1,3 mil millones de parámetros con 100 mil millones de tokens de texto real y vieron que «supera de manera sistemática a modelos existentes como Mamba2 y DeltaNet», también al recuperar datos del contexto<sup class="cite">[<a href="#ref-8" id="cite-12" data-ref="8" aria-label="Referencia 8: Yang, S., Kautz, J., &amp; Hatamizadeh, A. (2025). Gated delta networks: improving Mamba2 with delta rule. ICLR 2025.">8</a>]</sup>. Cuatro capas y 4000 pasos de una tarea sintética son otro mundo.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

La compuerta es lo más fácil de estropear. En mi primera versión empezaba cerca de un medio y el decaimiento de los pesos (weight decay) la devolvía allí una y otra vez, de modo que el estado perdía con cada token la mitad de lo que guardaba, y Gated DeltaNet y el híbrido no acertaban más que el azar. Lo arreglé inicializando la compuerta como en el código de Gated DeltaNet y de Mamba-2, donde una cabeza típica conserva cerca del 94% de su estado de un token al siguiente, y dejándola fuera del weight decay.
</div>

Los dos híbridos se distinguen solo por el orden de las capas. Con la atención en segundo lugar, el híbrido recuerda todos los valores en todos los tamaños, como el Transformer, aunque tres de sus cuatro capas sean Gated DeltaNet, que por su cuenta es el que menos recuerda.

Con la atención arriba, las mismas capas recuerdan el 26% de los valores con 16 pares y el 12% con 32, y eso con la mejor de dos tasas de aprendizaje. Es un poco más que Gated DeltaNet a solas y menos que DeltaNet.

Por qué, no lo sé con certeza. A la capa de atención de arriba no le falta nada, porque la convolución le entrega a cada valor su clave, y el otro híbrido enseña que una capa de atención entre tres de Gated DeltaNet es suficiente. Este, sencillamente, no aprende a buscar en 4000 pasos.

Un modelo de cuatro capas queda muy lejos de Qwen3-Next, donde doce capas de atención se reparten entre 48 y la mayoría tiene muchas recurrentes a ambos lados, así que de aquí no se deduce si su disposición es buena o mala.

<p class="takeaway" markdown="1">La proporción sola no describe un híbrido. Con las mismas capas en distinto orden, un modelo recordó todos los valores, como un Transformer, y el otro, con 32 pares, solo el 12%, como una red recurrente.</p>

## Por qué basta con una capa de atención
{: id="why-one-layer-of-attention-is-enough"}

La atención resuelve el recuerdo asociativo en una sola capa. La consulta por $$k_i$$ se encuentra con la clave guardada $$k_i$$, el softmax le da casi todo el peso y sale $$v_i$$, por muchos pares que haya habido antes.

Arora y sus colegas demostraron que, para esto, a la atención le basta una dimensión del modelo que no depende de la longitud de la secuencia. Las convoluciones con compuertas que estudiaron necesitan, en cambio, una que crezca con el texto.

Midieron también en texto real la distancia de calidad entre las dos clases de modelos y encontraron que «el 82% de la diferencia se explica por la capacidad de cada modelo de recordar información ya mencionada en el contexto»<sup class="cite">[<a href="#ref-11" id="cite-13" data-ref="11" aria-label="Referencia 11: Arora, S., et al. (2023). Zoology: measuring and improving recall in efficient language models. ICLR 2024.">11</a>]</sup>.

Al copiar pasa lo mismo. Jelassi y sus colegas demostraron que dos capas de atención pueden copiar cadenas de longitud exponencial, mientras que los modelos de estado fijo tienen «una limitación de raíz, el tamaño fijo de su estado latente»<sup class="cite">[<a href="#ref-12" id="cite-14" data-ref="12" aria-label="Referencia 12: Jelassi, S., Brandfonbrener, D., Kakade, S. M., &amp; Malach, E. (2024). Repeat after me: Transformers are better than state space models at copying. ICML 2024.">12</a>]</sup>.

Nada de esto obliga a poner atención en todas partes. Predecir el token siguiente es en buena parte un asunto local, o consiste en llevar al día un resumen de lo que va contando el texto, y eso una capa recurrente con compuertas lo hace bien y barato.

Las búsquedas exactas en un pasado lejano son más raras, y una capa capaz de hacerlas le sirve al modelo entero. Las recurrentes de alrededor llevan el contexto local, y la de atención encuentra lo que se busca. En nuestra biblioteca, la mayoría de los pisos se arreglan con su hoja de cuaderno, y cada pocos pisos hay alguien con permiso para entrar en el archivo.

Los autores de Mamba-2 probaron híbridos de este tipo y describieron igual el reparto del trabajo:

<blockquote class="pull" markdown="1">
Las capas de atención sirven de mecanismo de recuperación, para consultar enseguida los tokens anteriores de la secuencia en lugar de obligar al modelo a comprimir todo el contexto en su memoria.

<cite>Tri Dao y Albert Gu, autores de Mamba-2</cite>
</blockquote>

Según vieron, «lo que mejor funciona es que alrededor del 10% de las capas sean de atención»<sup class="cite">[<a href="#ref-7" id="cite-15" data-ref="7" aria-label="Referencia 7: Dao, T., &amp; Gu, A. (2024). Transformers are SSMs: generalized models and efficient algorithms through structured state space duality. ICML 2024.">7</a>]</sup>.

En un estudio de NVIDIA se entrenaron con los mismos datos un Transformer de 8 mil millones de parámetros, modelos Mamba y Mamba-2 puros y un híbrido con 4 capas de atención de un total de 56.

Los Mamba puros empezaban a fallar cuando tenían que buscar un número en una guía telefónica de más de unos 500 tokens. El híbrido superó al Transformer en las 12 tareas estándar que evaluaron los autores, por 2,65 puntos en promedio<sup class="cite">[<a href="#ref-13" id="cite-16" data-ref="13" aria-label="Referencia 13: Waleffe, R., et al. (2024). An empirical study of Mamba-based language models. arXiv.">13</a>]</sup>.

## Los híbridos en la práctica
{: id="hybrids-in-practice"}

El primer híbrido grande fue Jamba, de AI21, en marzo de 2024, con una capa de atención de cada ocho y Mamba en las demás<sup class="cite">[<a href="#ref-14" id="cite-17" data-ref="14" aria-label="Referencia 14: Lieber, O., et al. (2024). Jamba: a hybrid Transformer-Mamba language model. arXiv.">14</a>]</sup>. Después llegaron MiniMax, NVIDIA, Qwen y Moonshot, cada uno con su capa recurrente y su proporción.

MiniMax-Text-01 puso una capa con softmax tras cada siete de lightning attention, una forma rápida de atención lineal, después de comprobar que esta, a solas, «muestra una capacidad de recuperación limitada»<sup class="cite">[<a href="#ref-15" id="cite-18" data-ref="15" aria-label="Referencia 15: MiniMax (2025). MiniMax-01: scaling foundation models with lightning attention. arXiv.">15</a>]</sup>. Los modelos Nemotron-H de NVIDIA dejan para la atención «más o menos el 8% del total de capas», y el resto son Mamba-2 y MLP<sup class="cite">[<a href="#ref-16" id="cite-19" data-ref="16" aria-label="Referencia 16: NVIDIA (2025). Nemotron-H: a family of accurate and efficient hybrid Mamba-Transformer models. arXiv.">16</a>]</sup>.

Qwen3-Next usa Gated DeltaNet en tres de cada cuatro capas. Según el equipo de Qwen, con esta proporción «el modelo supera de manera sistemática a cualquier arquitectura monolítica»<sup class="cite">[<a href="#ref-17" id="cite-20" data-ref="17" aria-label="Referencia 17: Qwen Team (2025). Qwen3-Next: towards ultimate training &amp; inference efficiency. Alibaba Cloud blog.">17</a>]</sup>.

Kimi Linear usa Kimi Delta Attention, la variante con una compuerta por canal, también a 3:1. El orden de las palabras se lo deja entero a las capas recurrentes, y las de atención no llevan ninguna codificación de posiciones<sup class="cite">[<a href="#ref-9" id="cite-21" data-ref="9" aria-label="Referencia 9: Kimi Team (2025). Kimi Linear: an expressive, efficient attention architecture. arXiv.">9</a>]</sup>.

Aquí se ve dónde lleva cada modelo la atención completa, según los archivos de configuración con los que se publica:

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/patterns-light.png" width="760" alt="Las capas de los modelos reales, con una marca por cada capa que mezcla tokens, según sus archivos de configuración. Atención completa en 4 de las 32 capas de Jamba, 10 de las 80 de MiniMax-Text-01, 4 de las 28 de Nemotron-H-8B, 12 de las 48 de Qwen3-Next-80B-A3B, 7 de las 27 de Kimi Linear 48B-A3B, 15 de las 60 de Qwen3.5-397B-A17B y 24 de las 93 de Kimi K3; en gpt-oss-20b la tienen 12 de 24, con ventana deslizante en las otras 12, y en Gemma 4 31B, 10 de 60, con ventana en 50; en MiniMax-M2, sucesor de MiniMax-Text-01, las 62" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/patterns-dark.png" width="760" alt="Las capas de los modelos reales, con una marca por cada capa que mezcla tokens, según sus archivos de configuración. Atención completa en 4 de las 32 capas de Jamba, 10 de las 80 de MiniMax-Text-01, 4 de las 28 de Nemotron-H-8B, 12 de las 48 de Qwen3-Next-80B-A3B, 7 de las 27 de Kimi Linear 48B-A3B, 15 de las 60 de Qwen3.5-397B-A17B y 24 de las 93 de Kimi K3; en gpt-oss-20b la tienen 12 de 24, con ventana deslizante en las otras 12, y en Gemma 4 31B, 10 de 60, con ventana en 50; en MiniMax-M2, sucesor de MiniMax-Text-01, las 62" loading="lazy">

Dibujados a escala, los diseños se diferencian más de lo que anuncian sus proporciones. Jamba y MiniMax-Text-01 conservan una capa de atención de cada ocho; Nemotron-H-8B, 4 de las 28 que mezclan tokens; los modelos de Qwen y de Kimi, una de cada cuatro.

El Kimi Linear publicado tiene 27 capas, así que su 3:1 se traduce en 20 recurrentes y 7 de atención, la última entre ellas.

Kimi K3, que tiene 93, añade arriba otra más de atención «para garantizar que la última capa haga siempre atención global»<sup class="cite">[<a href="#ref-18" id="cite-22" data-ref="18" aria-label="Referencia 18: Kimi Team (2026). Kimi K3: open frontier intelligence. arXiv.">18</a>]</sup>. Todos reparten las capas de atención de manera uniforme, de abajo arriba.

El segundo grupo encoge la caché por otro camino. gpt-oss y Gemma usan atención con softmax en todas las capas, pero muchas solo ven una ventana deslizante con los tokens recientes. En gpt-oss la ventana es de 128 y las capas con ventana se alternan con las completas<sup class="cite">[<a href="#ref-19" id="cite-23" data-ref="19" aria-label="Referencia 19: OpenAI (2025). gpt-oss-120b &amp; gpt-oss-20b model card. arXiv.">19</a>]</sup>; en Gemma 3 es de 1024, y hay cinco capas con ventana por cada completa<sup class="cite">[<a href="#ref-20" id="cite-24" data-ref="20" aria-label="Referencia 20: Gemma Team (2025). Gemma 3 technical report. arXiv.">20</a>]</sup>.

Gemma 4 mantuvo la proporción. La ventana es el trato contrario al del estado recurrente. Conserva exactos los tokens recientes y olvida del todo los viejos, mientras que el estado conserva de todo un resumen borroso.

La última fila es MiniMax-M2, el sucesor de MiniMax-Text-01, con atención completa en las 62 capas. El equipo explicó el porqué en una entrada de blog.

Los híbridos pequeños habían igualado a la atención completa en las tablas de clasificación, pero «el precio que se pagaba se hizo evidente a mayor escala: el modelo tenía carencias claras en tareas de razonamiento complejas, de varios saltos»<sup class="cite">[<a href="#ref-21" id="cite-25" data-ref="21" aria-label="Referencia 21: MiniMax (2025). Why did MiniMax M2 end up as a full attention model? Hugging Face blog.">21</a>]</sup>.

Los híbridos de Qwen y de Kimi conservan más atención que MiniMax-Text-01, una capa de cada cuatro en vez de una de cada ocho, y usan la regla delta, que la lightning attention no tiene. Aun así, el episodio advierte con razón de que empatar en modelos pequeños y en tablas de clasificación no zanja la cuestión.

Lo que ahorran los híbridos se ve mejor en la memoria. El tamaño de la caché de cada modelo sale de su configuración, es decir, del número de capas de atención, de las cabezas de clave y valor y de la dimensión de cada cabeza.

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/kv-memory-light.png" width="760" alt="Las claves y los valores que guarda una secuencia de 128K tokens. Calculado en bf16 a partir de la configuración de cada modelo: Qwen3-32B, 32 GiB; MiniMax-M2, 31 GiB; Qwen3-8B, 18 GiB; MiniMax-Text-01, 5 GiB; gpt-oss-20b, 3 GiB; Qwen3-Next, 3 GiB; Jamba, 2 GiB; Kimi Linear, 0,98 GiB; Nemotron 3 Nano, 0,75 GiB. Qwen3-32B, MiniMax-M2 y Qwen3-8B usan atención completa en todas las capas; gpt-oss-20b, una ventana deslizante en la mitad; los demás, capas recurrentes con atención completa en unas pocas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/kv-memory-dark.png" width="760" alt="Las claves y los valores que guarda una secuencia de 128K tokens. Calculado en bf16 a partir de la configuración de cada modelo: Qwen3-32B, 32 GiB; MiniMax-M2, 31 GiB; Qwen3-8B, 18 GiB; MiniMax-Text-01, 5 GiB; gpt-oss-20b, 3 GiB; Qwen3-Next, 3 GiB; Jamba, 2 GiB; Kimi Linear, 0,98 GiB; Nemotron 3 Nano, 0,75 GiB. Qwen3-32B, MiniMax-M2 y Qwen3-8B usan atención completa en todas las capas; gpt-oss-20b, una ventana deslizante en la mitad; los demás, capas recurrentes con atención completa en unas pocas" loading="lazy">

Para una secuencia de 128K tokens, Qwen3-Next guarda 3 GiB de claves y valores, y Qwen3-32B, 32 GiB. El mérito de esas diez veces no es todo del híbrido. Cada capa de atención de Qwen3-Next conserva dos cabezas de clave y valor de 256 dimensiones, y las de Qwen3-32B, ocho de 128, lo que ya deja en la mitad la caché por capa.

El resto, un factor de 5,3, viene de tener 12 capas de atención en vez de 64. Las recurrentes añaden un estado de 36 MiB, que es el mismo para cualquier longitud.

Kimi Linear parte de la atención latente multicabeza (MLA), presentada en DeepSeek-V2<sup class="cite">[<a href="#ref-22" id="cite-26" data-ref="22" aria-label="Referencia 22: DeepSeek-AI (2024). DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model. arXiv.">22</a>]</sup>, que ya de por sí guarda por token y capa un solo vector comprimido de 576 números en lugar de las claves y los valores de todas las cabezas. Y solo la conserva en 7 de sus 27 capas.

Le queda así el 26% de la caché que tendría un modelo igual de profundo con MLA en todas las capas, y la cifra cuadra con la del artículo, que habla de «reducir el uso de la caché KV hasta en un 75%». MiniMax-M2, con 31 GiB, guarda seis veces más que su antecesor.

Con contextos largos, el número de conversaciones que caben a la vez en una GPU depende de la caché y ya no de los pesos, y de ahí sale también la velocidad de decodificación.

Los autores de Kimi Linear midieron la decodificación con un millón de tokens de contexto y atribuyeron el resultado a la memoria. La caché más pequeña «permite lotes mayores, y con 1M de tokens da un TPOT 6,3 veces más rápido que MLA (1,84 ms frente a 11,48 ms)»; TPOT es el tiempo por token de salida.

<p class="flow"><span>atención en 7 de 27 capas</span><span>el 26% de la caché</span><span>lotes mayores</span><span>decodificación 6,3 veces más rápida con 1M de tokens</span></p>

## Cuánto cuesta en una GPU
{: id="what-it-costs-on-a-gpu"}

La capa recurrente solo compensa cuando la caché se hace grande, y para ver a partir de qué longitud basta una capa suelta en una sola GPU.

Medí los tiempos de una capa con 16 cabezas de 128 dimensiones, del mismo orden que una capa Gated DeltaNet de Qwen3-Next, en dos situaciones: al leer de una vez un prompt de $$n$$ tokens y al escribir un token nuevo después de $$n$$ tokens.

La atención con softmax se ejecuta con el kernel fusionado de PyTorch, en media precisión. Gated DeltaNet, en precisión simple y con mi versión en PyTorch puro, que es un bucle de Python sobre trozos de 64. La comparación está amañada a propósito en contra de la capa recurrente. Si aun así gana, será por aritmética y no por ingeniería.

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/prefill-light.png" width="760" alt="Lo que tarda una capa de 16 cabezas de 128 en leer un prompt. Medido en una Tesla T4, con ejes logarítmicos: la atención con softmax tarda 0,18 ms con 512 tokens y 1579 ms con 65 536; Gated DeltaNet por trozos, en PyTorch puro, 3,0 ms y 377 ms. La atención es más rápida hasta 8K tokens, y la capa recurrente, desde 16K" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/prefill-dark.png" width="760" alt="Lo que tarda una capa de 16 cabezas de 128 en leer un prompt. Medido en una Tesla T4, con ejes logarítmicos: la atención con softmax tarda 0,18 ms con 512 tokens y 1579 ms con 65 536; Gated DeltaNet por trozos, en PyTorch puro, 3,0 ms y 377 ms. La atención es más rápida hasta 8K tokens, y la capa recurrente, desde 16K" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/hybrid-attention/es/decode-light.png" width="760" alt="Escribir un token tras un contexto de 512 a 65 536 tokens. A la izquierda, la atención con softmax pasa de 0,08 ms a 3,7 ms según crece el contexto, y Gated DeltaNet tarda unos 0,2 ms con cualquier longitud; a la derecha, la atención lee entre 4 y 512 MiB de claves y valores, y la capa recurrente, un estado de 1 MiB" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/hybrid-attention/es/decode-dark.png" width="760" alt="Escribir un token tras un contexto de 512 a 65 536 tokens. A la izquierda, la atención con softmax pasa de 0,08 ms a 3,7 ms según crece el contexto, y Gated DeltaNet tarda unos 0,2 ms con cualquier longitud; a la derecha, la atención lee entre 4 y 512 MiB de claves y valores, y la capa recurrente, un estado de 1 MiB" loading="lazy">

Al leer un prompt, la atención con softmax es más rápida hasta los 8K tokens, y no tiene nada de raro, porque su kernel es un solo programa fusionado y el mío, un bucle. Las pendientes, sin embargo, son distintas.

Al pasar de 512 a 65 536 tokens, una secuencia 128 veces más larga, la capa de atención se vuelve 8600 veces más lenta y la recurrente, 124. Las curvas se cruzan entre 8K y 16K tokens, y con 65K la capa recurrente es 4,2 veces más rápida.

Donde más cuesta la caché es al escribir un token. La atención lee las claves y los valores de todos los tokens anteriores, 512 MiB en esta única capa cuando hay 65K, y el tiempo crece con ellos, de 0,08 ms a 3,7 ms. La capa recurrente actualiza un estado de 1 MiB y tarda 0,2 ms con cualquier longitud; con ese tamaño, casi todo el tiempo se va en lanzar unos pocos kernels pequeños de GPU.

A partir de unos 2K tokens el paso recurrente es más rápido, y con 65K, 16 veces más rápido.

<p class="takeaway" markdown="1">En una GPU, la capa recurrente adelanta a la atención a partir de unos 2K tokens al escribir un token, y entre 8K y 16K al leer un prompt.</p>

Una capa y una secuencia se quedan cortas para mostrar la diferencia en un servidor de verdad. Allí tienen que caber a la vez en la memoria las cachés de todas las conversaciones del lote, así que un modelo con una caché cuatro u ocho veces más pequeña puede atender, en la misma proporción, más conversaciones igual de largas.

De ahí salen las 6,3 veces de Kimi Linear que cité antes. Las capas de atención de un híbrido siguen pagando el precio entero; las otras, tres de cada cuatro, dejan de pagarlo.

## Cuándo conviene un híbrido
{: id="when-a-hybrid-is-the-right-choice"}

Un híbrido compensa cuando los contextos son largos y hay muchos. Es el caso de los agentes que arrastran largas transcripciones de llamadas a herramientas, de los modelos de razonamiento que escriben decenas de miles de tokens, de las preguntas sobre documentos extensos y de un servidor con cientos de conversaciones así abiertas a la vez.

Ahí la caché ocupa la mayor parte de la memoria y leerla se lleva la mayor parte del tiempo de decodificación, de modo que, si se encoge entre cuatro y ocho veces, una misma GPU da para más usuarios.

Con contextos cortos se gana menos de lo que sugieren los titulares. Según Qwen, el caudal de decodificación de Qwen3-Next es casi 4 veces el de Qwen3-32B con 4K tokens, y más de 10 veces pasados los 32K<sup class="cite">[<a href="#ref-17" id="cite-27" data-ref="17" aria-label="Referencia 17: Qwen Team (2025). Qwen3-Next: towards ultimate training &amp; inference efficiency. Alibaba Cloud blog.">17</a>]</sup>.

Pero Qwen3-Next activa 3 mil millones de parámetros por token y Qwen3-32B, los 32 mil millones que tiene, así que la comparación mezcla dos ahorros, el de la mezcla de expertos y el del híbrido, y el blog no los separa. Al híbrido le corresponde la parte que crece con el contexto.

Los costos son de tres clases. El primero es la calidad en lo que la atención hace mejor, recuperar datos con precisión y razonar en varios saltos sobre entradas largas. Por esas carencias volvió MiniMax a la atención completa.

El segundo es la ingeniería. Las capas recurrentes necesitan sus propios kernels, y los trucos de servidor pensados para una caché de tokens separados se complican cuando una parte del modelo guarda un estado que los ha absorbido a todos.

Para reutilizar la caché de un prompt compartido hay que guardar copias del estado en posiciones escogidas, y para deshacer un token especulativo rechazado hace falta el estado de un paso antes.

El tercero es que el campo no se está quieto. Qwen3.8-Flash-Next cambió las capas de atención completa de su híbrido por atención dispersa<sup class="cite">[<a href="#ref-23" id="cite-28" data-ref="23" aria-label="Referencia 23: Qwen Team (2026). Qwen3.8-Flash-Next model card. Hugging Face.">23</a>]</sup>, y DeepSeek-V4 combina dos clases de atención comprimida en vez de añadir capas recurrentes<sup class="cite">[<a href="#ref-24" id="cite-29" data-ref="24" aria-label="Referencia 24: DeepSeek-AI (2026). DeepSeek-V4: towards highly efficient million-token context intelligence. arXiv.">24</a>]</sup>. Los dos caminos persiguen el mismo ahorro de caché.

El camino del híbrido consiste en dar a la mayoría de las capas una memoria de tamaño fijo y conservar unas pocas que todavía puedan leer todos los tokens.

## Fuentes
{: id="references"}

1. {:#ref-1} Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). [Transformers are RNNs: fast autoregressive Transformers with linear attention](https://arxiv.org/abs/2006.16236). *ICML 2020*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Arora, S., et al. (2024). [Simple linear attention language models balance the recall-throughput tradeoff](https://arxiv.org/abs/2402.18668). *ICML 2024*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Widrow, B., & Hoff, M. E. (1960). [Adaptive switching circuits](https://isl.stanford.edu/~widrow/papers/c1960adaptiveswitching.pdf). *IRE WESCON Convention Record*, 4, 96–104. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Schlag, I., Irie, K., & Schmidhuber, J. (2021). [Linear Transformers are secretly fast weight programmers](https://arxiv.org/abs/2102.11174). *ICML 2021*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Sun, Y., et al. (2023). [Retentive network: a successor to Transformer for large language models](https://arxiv.org/abs/2307.08621). arXiv. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Yang, S., Wang, B., Shen, Y., Panda, R., & Kim, Y. (2024). [Gated linear attention Transformers with hardware-efficient training](https://arxiv.org/abs/2312.06635). *ICML 2024*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Dao, T., & Gu, A. (2024). [Transformers are SSMs: generalized models and efficient algorithms through structured state space duality](https://arxiv.org/abs/2405.21060). *ICML 2024*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Yang, S., Kautz, J., & Hatamizadeh, A. (2025). [Gated delta networks: improving Mamba2 with delta rule](https://arxiv.org/abs/2412.06464). *ICLR 2025*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). [Parallelizing linear Transformers with the delta rule over sequence length](https://arxiv.org/abs/2406.06484). *NeurIPS 2024*. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Arora, S., et al. (2023). [Zoology: measuring and improving recall in efficient language models](https://arxiv.org/abs/2312.04927). *ICLR 2024*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: Transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). *ICML 2024*. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Waleffe, R., et al. (2024). [An empirical study of Mamba-based language models](https://arxiv.org/abs/2406.07887). arXiv. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Lieber, O., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} MiniMax (2025). [MiniMax-01: scaling foundation models with lightning attention](https://arxiv.org/abs/2501.08313). arXiv. <a class="ref-back" href="#cite-18" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} NVIDIA (2025). [Nemotron-H: a family of accurate and efficient hybrid Mamba-Transformer models](https://arxiv.org/abs/2504.03624). arXiv. <a class="ref-back" href="#cite-19" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Qwen Team (2025). [Qwen3-Next: towards ultimate training & inference efficiency](https://www.alibabacloud.com/blog/602580). Blog de Alibaba Cloud. <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Kimi Team (2026). [Kimi K3: open frontier intelligence](https://arxiv.org/abs/2607.24653). arXiv. <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv. <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). arXiv. <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} MiniMax (2025). [Why did MiniMax M2 end up as a full attention model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) Blog de Hugging Face. <a class="ref-back" href="#cite-25" aria-label="Volver al texto">&#8617;</a>
22. {:#ref-22} DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv. <a class="ref-back" href="#cite-26" aria-label="Volver al texto">&#8617;</a>
23. {:#ref-23} Qwen Team (2026). [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Hugging Face. <a class="ref-back" href="#cite-28" aria-label="Volver al texto">&#8617;</a>
24. {:#ref-24} DeepSeek-AI (2026). [DeepSeek-V4: towards highly efficient million-token context intelligence](https://arxiv.org/abs/2606.19348). arXiv. <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
