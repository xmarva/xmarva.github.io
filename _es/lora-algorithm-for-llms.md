---
layout: post
lang: es
permalink: /es/blog/2024/lora-algorithm-for-llms/
title: "El álgebra de LoRA, o por qué bastan dos matrices delgadas"
date: 2024-12-20 15:09:00
last_updated: 2026-11-02
description: "Qué puede hacer un producto de dos matrices delgadas y qué no. El rango, la SVD y la escala de LoRA, deducidos a mano y comprobados con 48 ajustes de BERT"
tags: [nlp, llm, lora, linear-algebra, fine-tuning]
categories: machine-learning
featured: false
thumbnail: /assets/posts/lora-algorithm-for-llms/es/cover.png
og_image: https://modelsofmind.com/assets/posts/lora-algorithm-for-llms/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

LoRA congela una matriz de pesos y entrena su actualización, una corrección que se le suma, como producto de dos matrices delgadas. Ese producto solo puede escribir en $$r$$ direcciones como mucho, y el teorema de Eckart–Young dice cuánto de una matriz completa cabe ahí.

La escala $$\alpha / r$$ parece un trámite, pero frena a los rangos altos. Con ella, al ajustar BERT en SST-2, todos los rangos de 4 a 256 acaban casi en la misma pérdida de entrenamiento. Con $$\alpha' / \sqrt{r}$$ la pérdida sigue bajando cuando sube el rango, y la exactitud llega al 91,4%, la misma del ajuste fino completo.

La actualización que hace el ajuste fino completo no es de rango bajo. El cambio que necesita una tarea suele estar cerca de serlo, y la distancia depende de la tarea.

<div class="stats">
<div class="stat"><span class="stat-value">6144×</span><span class="stat-label">menos números hay en la corrección de rango 1 de una matriz de consulta de GPT-3 que en la actualización completa</span></div>
<div class="stat"><span class="stat-value">14×</span><span class="stat-label">más pequeña es la corrección de rango 256 que la de rango 1 después de diez pasos con α/r</span></div>
<div class="stat"><span class="stat-value">193</span><span class="stat-label">direcciones reúnen el 90% de la energía de la actualización cuando BERT se ajusta entero</span></div>
</div>
</aside>

En la sección 7 del artículo que presentó LoRA hay una tabla que los autores introducen con un «Para nuestra sorpresa». Edward Hu y sus colegas de Microsoft habían adaptado GPT-3, con sus 175 mil millones de parámetros, sumándoles una matriz entrenable de rango bajo a las proyecciones de consulta y de valor de cada una de las 96 capas, y fueron probando rangos.

Con rango 1, el cambio de cada matriz de $$12\,288 \times 12\,288$$ es el producto de una columna por una fila, 24 576 números que hacen el trabajo de 151 millones.

Así GPT-3 llegó al 73,4% en WikiSQL y al 91,3% en MultiNLI. Con rango 64 se quedó en el 73,5% y el 91,4%. «Un rango tan pequeño como uno basta para adaptar tanto $$W_q$$ como $$W_v$$ en estos conjuntos de datos», concluye el pie de la tabla<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Hu et al., 2021. arxiv.org.">1</a>]</sup>.

Dos años después Damjan Kalajdzievski sostuvo que la tabla demuestra menos de lo que parece. La corrección que LoRA les suma a los pesos se escala de tal manera, mostró en su artículo, que los rangos altos aprenden muy despacio y no habrían podido hacerlo mejor<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Kalajdzievski, 2023. arxiv.org.">2</a>]</sup>.

Y en 2024 Dan Biderman y sus colegas midieron los cambios que el ajuste fino completo hace en Llama 2 y encontraron que tienen «un rango entre 10 y 100 veces mayor que el de las configuraciones típicas de LoRA»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Biderman et al., 2024. arxiv.org.">3</a>]</sup>.

¿Es de rango bajo, entonces, la actualización que el ajuste fino hace en los pesos, o no lo es? Este artículo recorre el álgebra lineal en la que se apoya LoRA: el rango, la descomposición en valores singulares y el teorema que dice hasta qué punto una matriz de rango bajo puede hacer las veces de una completa.

Después le llega el turno a la propia LoRA. Veremos por qué empieza como empieza, qué ven sus gradientes y cómo una constante con aspecto de trámite, la escala $$\alpha / r$$, decide de qué es capaz un rango más alto.

Todas las fórmulas están comprobadas, unas con pocas líneas de código y otras en un modelo real. Ajusté bert-base 48 veces en SST-2, con rangos de 1 a 256, dos reglas para la escala, dos proporciones entre tasas de aprendizaje y uno u otro factor congelado. (Si necesita refrescar el Transformer, en el curso [«Transformers desde cero hasta producción»](/teaching/transformers-from-scratch/) se construye uno. El artículo [«Adaptadores, LoRA y otras maneras de abaratar el ajuste fino»](/blog/2025/adapters/) presenta a los parientes de LoRA.)

## Lo que hace una matriz
{: id="what-a-matrix-does"}

Una matriz de pesos $$W$$ con $$m$$ filas y $$n$$ columnas es una máquina que convierte unos vectores en otros. Toma $$x$$, de $$n$$ coordenadas, y devuelve $$Wx$$, de $$m$$. En bert-base, la proyección de consulta de cada capa de atención recibe los 768 números que describen un token y devuelve otros 768.

Una matriz de ese tamaño no hay quien se la imagine, pero a una de $$2 \times 2$$ se la puede ver trabajar. Démosle todos los puntos de la circunferencia unidad y miremos dónde caen:

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/maps-light.png" width="760" alt="Una matriz de 2×2 convierte la circunferencia en una elipse o, si su rango es 1, en un segmento. A la izquierda, una matriz de rango completo; los semiejes de la elipse son sus valores singulares. En el centro, una casi degenerada, que la aplasta hasta dejar una elipse muy fina. A la derecha, una de rango uno, que la reduce a un segmento en el que los puntos caen de dos en dos en el mismo sitio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/maps-dark.png" width="760" alt="Una matriz de 2×2 convierte la circunferencia en una elipse o, si su rango es 1, en un segmento. A la izquierda, una matriz de rango completo; los semiejes de la elipse son sus valores singulares. En el centro, una casi degenerada, que la aplasta hasta dejar una elipse muy fina. A la derecha, una de rango uno, que la reduce a un segmento en el que los puntos caen de dos en dos en el mismo sitio" loading="lazy">

Sea cual sea la matriz, la circunferencia se convierte en una elipse, a veces aplastada del todo. Es un hecho general, y el más útil de este artículo.

Cualquier matriz, de cualquier forma, hace tres cosas seguidas. Gira la entrada, la estira a lo largo de unos ejes perpendiculares y gira el resultado. Eso es la *descomposición en valores singulares* (SVD):

$$
W = U \Sigma V^\top = \sum_{i=1}^{\min(m,n)} \sigma_i \, u_i v_i^\top .
$$

Las columnas $$v_i$$ de $$V$$ son vectores unitarios y perpendiculares del espacio de entrada (las flechas grises), y las columnas $$u_i$$ de $$U$$ lo son del espacio de salida. Los *valores singulares* $$\sigma_1 \ge \sigma_2 \ge \dots \ge 0$$ dicen cuánto se estira cada eje: $$W v_i = \sigma_i u_i$$, las flechas rosas. En el panel izquierdo los ejes de entrada se multiplican por 1,67 y por 0,75.

El *rango* de $$W$$ es el número de valores singulares distintos de cero, o sea, el número de direcciones independientes en las que la matriz puede escribir. En el panel derecho $$\sigma_2 = 0$$ y la circunferencia se queda en un segmento. Entre lo que entre, la salida cae siempre sobre la misma recta, y los puntos que solo se diferencian a lo largo de $$v_2$$ van a parar al mismo sitio.

El rango es también la dimensión del espacio que generan las columnas de $$W$$ y, lo que ya no es tan evidente, la del que generan las filas. La SVD aclara por qué coinciden. Las columnas son combinaciones de $$u_1, \dots, u_r$$ y las filas, de $$v_1, \dots, v_r$$, y en los dos casos hay el mismo número $$r$$ de vectores.

Para lo que sigue, el panel que más importa es el del centro. Su rango es 2, pero $$\sigma_2 = 0{,}03$$. Es una matriz de rango uno con un añadido tan pequeño que no se ve.

El rango es un precipicio, y los valores singulares, una cuesta. Las matrices que salen de un entrenamiento casi nunca son exactamente de rango bajo, pero a menudo les falta poco, y los valores singulares dicen cuánto.

### Rango uno, o leer en una dirección y escribir en otra
{: id="rank-one-read-one-direction-write-one-direction"}

La matriz más sencilla, sin contar la nula, es el producto de una columna por una fila, $$u v^\top$$. Aplicada a $$x$$ da

$$
u v^\top x = u \, (v^\top x) .
$$

Mide $$x$$ a lo largo de una dirección, $$v$$ (el producto escalar $$v^\top x$$ es un solo número), y escribe ese número a lo largo de otra, $$u$$. De lo que en $$x$$ es perpendicular a $$v$$ no se entera, y todo lo que sale apunta en la dirección de $$u$$.

Una matriz de rango $$r$$ es la suma de $$r$$ parejas así, de lectura y escritura. La SVD escribe cualquier matriz como una suma de ese tipo, con las parejas perpendiculares entre sí y ordenadas de la más fuerte a la más débil.

Un producto $$BA$$, con $$B$$ de $$m \times r$$ y $$A$$ de $$r \times n$$, es lo mismo con otra ropa. Como $$BAx = B(Ax)$$, la matriz $$A$$ lee $$r$$ números en $$x$$, y $$B$$ escribe cada uno a lo largo de una de sus $$r$$ columnas. De ahí la desigualdad en la que se apoya LoRA:

$$
\operatorname{rank}(BA) \le \min\big(\operatorname{rank}(B), \operatorname{rank}(A)\big) \le r .
$$

Cada columna de $$BA$$ es una combinación de las columnas de $$B$$, así que no puede haber en el producto más columnas independientes que en $$B$$. Con las filas y $$A$$ pasa lo mismo. Guardar $$B$$ y $$A$$ cuesta $$r(m + n)$$ números en lugar de $$mn$$.

Para ver qué aspecto tiene una suma de capas de rango uno conviene una matriz que se deje mirar, por ejemplo una fotografía en blanco y negro, de 512 por 512 números entre 0 y 1. Aquí está reconstruida con los $$k$$ primeros términos de su SVD:

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/photo-light.png" width="760" alt="Con dieciséis capas de rango uno ya se reconoce una cara. Fotografía en escala de grises de la astronauta Eileen Collins, reconstruida con los primeros 1, 4, 16 y 64 términos de su descomposición en valores singulares, junto a la original. El rango 1 es una cruz borrosa de franjas, y el 64 se parece mucho a la foto; los errores son del 46%, 31%, 17% y 7%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/photo-dark.png" width="760" alt="Con dieciséis capas de rango uno ya se reconoce una cara. Fotografía en escala de grises de la astronauta Eileen Collins, reconstruida con los primeros 1, 4, 16 y 64 términos de su descomposición en valores singulares, junto a la original. El rango 1 es una cruz borrosa de franjas, y el 64 se parece mucho a la foto; los errores son del 46%, 31%, 17% y 7%" loading="lazy">

El rango 1 es una tela de cuadros, un dibujo de columnas por un dibujo de filas, y una sola pareja de lectura y escritura no puede trazar otra cosa. Aun así conserva el 79% de la «energía» de la foto, $$\sum_i \sigma_i^2$$, que es sobre todo el brillo medio. Cada término nuevo añade otra pareja.

<p class="takeaway" markdown="1">Con rango 16 ya hay una cara, y con rango 64, que ocupa la cuarta parte de los números, el error es del 7%.</p>

## Lo mejor que se puede hacer con r direcciones
{: id="the-best-you-can-do-with-r-directions"}

¿Cortar la SVD después de $$k$$ términos da la mejor aproximación posible de rango $$k$$ o solo una que resulta cómoda? Da la mejor.

El teorema lleva los nombres de Carl Eckart y Gale Young, que lo demostraron para matrices en 1936, en el primer tomo de *Psychometrika*, una revista dedicada a la medición psicológica. Lo necesitaban para resumir tablas de resultados de tests en unos pocos factores<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Eckart &amp; Young, 1936. doi.org.">4</a>]</sup>.

Según cuenta G. W. Stewart en una historia de la SVD, habían redescubierto un resultado que Erhard Schmidt publicó en 1907 para las ecuaciones integrales<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Stewart, 1993. doi.org.">5</a>]</sup>.

Si $$M$$ es una matriz con valores singulares $$\sigma_1 \ge \sigma_2 \ge \dots$$ y $$M_k = \sum_{i \le k} \sigma_i u_i v_i^\top$$ es la suma cortada en el término $$k$$, entonces

$$
\min_{\operatorname{rank}(X) \le k} \lVert M - X \rVert_F = \lVert M - M_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \sigma_{k+2}^2 + \dots + \sigma_{\min(m,n)}^2} ,
$$

donde $$\lVert \cdot \rVert_F$$, la norma de Frobenius, es la raíz cuadrada de la suma de los cuadrados de todos los elementos. En 1960 Leon Mirsky extendió el teorema a todas las normas que no cambian cuando la matriz se gira<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Mirsky, 1960. doi.org.">6</a>]</sup>.

En la norma espectral, que es lo más que una matriz llega a estirar un vector unitario, el error mínimo se reduce a $$\sigma_{k+1}$$.

¿Por qué unos cuadrados debajo de una raíz? Porque las capas de rango uno son perpendiculares entre sí, como matrices. El producto escalar de dos matrices, elemento a elemento, es $$\langle u_i v_i^\top, u_j v_j^\top \rangle = (u_i^\top u_j)(v_i^\top v_j)$$, que vale 0 si $$i \ne j$$ y 1 si $$i = j$$.

Vale entonces el teorema de Pitágoras, $$\lVert M \rVert_F^2 = \sum_i \sigma_i^2$$, y al quitar unas cuantas capas queda un error cuyo cuadrado es la suma de los cuadrados de lo que se quitó.

Los cuadrados importan. La suma sin ellos, $$\sigma_{k+1} + \sigma_{k+2} + \dots$$, es el error en otra norma, la nuclear, y como error de Frobenius resulta una exageración. En la fotografía, con $$k = 16$$, da 509, casi el doble del tamaño de la foto entera, $$\lVert M \rVert_F = 272$$. El error verdadero es 45.

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/eckart-young-light.png" width="760" alt="Los errores medidos caen justo sobre la curva que promete el teorema. A la izquierda, los valores singulares de la fotografía en ejes logarítmicos, que bajan de 241 a 0,0005. A la derecha, el error de la aproximación de rango k. Los puntos son el error medido de la SVD cortada y la curva se calcula con los valores singulares que quedan fuera; con k direcciones al azar el error es mucho mayor" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/eckart-young-dark.png" width="760" alt="Los errores medidos caen justo sobre la curva que promete el teorema. A la izquierda, los valores singulares de la fotografía en ejes logarítmicos, que bajan de 241 a 0,0005. A la derecha, el error de la aproximación de rango k. Los puntos son el error medido de la SVD cortada y la curva se calcula con los valores singulares que quedan fuera; con k direcciones al azar el error es mucho mayor" loading="lazy">

Los puntos son errores medidos, los que salen al restarle $$M_k$$ a la fotografía. La línea se calcula solo con los valores singulares, sin mirar la aproximación. Coinciden, tal como dice el teorema. Los cuadraditos enseñan lo que se pierde por elegir mal las direcciones. Con 64 al azar en lugar de las 64 mejores, el error sube del 7% al 93%.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Si el cambio que necesita una tarea, $$\Delta W$$, tiene valores singulares que caen deprisa, en una matriz de rango $$r$$ cabe la mayor parte, y el teorema dice exactamente cuánto queda fuera. Ese es todo el argumento del álgebra lineal a favor de LoRA. Que los valores singulares de los cambios reales caigan deprisa o despacio ya es cosa del entrenamiento, y ahí el álgebra lineal no tiene nada que decir.
</div>

## La apuesta de LoRA
{: id="loras-bet"}

La apuesta tiene su historia. En 2018 Chunyuan Li y sus colegas entrenaron redes en las que el optimizador solo podía moverse por una rebanada del espacio de parámetros, cortada al azar y con pocas dimensiones.

A la dimensión más pequeña con la que aún se alcanzaba el 90% de la solución completa la llamaron *dimensión intrínseca* del problema, y resultó mucho menor que el número de parámetros. A una red pequeña para MNIST, de capas totalmente conectadas y con 199 210 pesos, le bastaron 750<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Li et al., 2018. arxiv.org.">7</a>]</sup>.

En 2020 Armen Aghajanyan, Luke Zettlemoyer y Sonal Gupta hicieron lo mismo con el ajuste fino. RoBERTa-Large, de 355 millones de parámetros, llegó en MRPC, una tarea de reconocer paráfrasis, al 90% de lo que daba el ajuste completo, y para eso bastó con entrenar unos 200 números en una rebanada así<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Aghajanyan et al., 2021. arxiv.org.">8</a>]</sup>.

Edward Hu y sus colegas convirtieron la observación en una manera de escribir los pesos<sup class="cite">[<a href="#ref-1" id="cite-9" data-ref="1" aria-label="Referencia 1: Hu et al., 2021. arxiv.org.">1</a>]</sup>. Según su hipótesis, «el cambio de los pesos durante la adaptación del modelo también tiene un “rango intrínseco” bajo». Así que $$W$$ se congela, y lo que se entrena es una actualización de rango bajo que se le suma y que por eso llamo también *corrección*:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{m \times r}, \; A \in \mathbb{R}^{r \times n} .
$$

El ahorro depende de la forma. En una matriz cuadrada de $$n \times n$$ la actualización completa tiene $$n^2$$ números, y la corrección de rango $$r$$ tiene $$2rn$$, es decir, $$n / 2r$$ veces menos:

| matriz | forma | actualización completa | rango $$r$$ | números de LoRA | proporción |
|---|---|---:|---:|---:|---:|
| bert-base, consulta | 768 × 768 | 589 824 | 8 | 12 288 | 48× |
| Llama 3 8B, `q_proj` | 4096 × 4096 | 16 777 216 | 16 | 131 072 | 128× |
| GPT-3 175B, $$W_q$$ | 12 288 × 12 288 | 150 994 944 | 1 | 24 576 | 6144× |

En el modelo entero la proporción es todavía mayor, porque LoRA suele tocar solo algunas matrices y todo lo demás está congelado. En GPT-3 175B, según Hu et al., quedaron 10 000 veces menos parámetros que entrenar, y la memoria de GPU necesaria fue 3 veces menor.

## Una capa, de ida y vuelta
{: id="one-layer-forward-and-back"}

Esto es lo que ocurre dentro de una capa adaptada, si a la escala la llamamos $$\gamma = \alpha / r$$:

$$
h = W_0 x + \gamma \, B (A x) .
$$

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/lora-graph-light.png" width="760" alt="Una capa LoRA, hacia delante y hacia atrás. La entrada x pasa por la matriz congelada W₀ y, en paralelo, por A, que la reduce a r números z = A x, y después por B y la escala α/r; las dos salidas se suman en h. Al volver, el gradiente g respecto de h le da a B el gradiente (α/r) g zᵀ y a A el gradiente (α/r) (Bᵀg) xᵀ" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/lora-graph-dark.png" width="760" alt="Una capa LoRA, hacia delante y hacia atrás. La entrada x pasa por la matriz congelada W₀ y, en paralelo, por A, que la reduce a r números z = A x, y después por B y la escala α/r; las dos salidas se suman en h. Al volver, el gradiente g respecto de h le da a B el gradiente (α/r) g zᵀ y a A el gradiente (α/r) (Bᵀg) xᵀ" loading="lazy">

Para entrenar hacen falta los gradientes de la pérdida $$L$$ respecto de $$B$$ y de $$A$$. Llamemos $$g = \partial L / \partial h$$ al gradiente que llega a la salida de la capa y $$z = Ax$$ a los $$r$$ números de en medio. Entonces $$h$$ depende de $$B$$ a través de $$\gamma B z$$, y de $$A$$ a través de $$z$$, y la regla de la cadena da

$$
\frac{\partial L}{\partial B} = \gamma \, g z^\top = \gamma \, g x^\top A^\top , \qquad
\frac{\partial L}{\partial A} = \gamma \, B^\top g \, x^\top .
$$

Sumado sobre un lote, $$\sum g x^\top$$ es exactamente $$G = \partial L / \partial W$$, el gradiente con el que el ajuste fino completo actualizaría $$W$$. Por tanto,

$$
\nabla_B L = \gamma \, G A^\top , \qquad \nabla_A L = \gamma \, B^\top G .
$$

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

LoRA calcula el mismo gradiente $$G$$ que el ajuste fino completo, pero cada factor lo ve a través del otro. $$B$$ ve $$G$$ por las $$r$$ direcciones que lee $$A$$, y $$A$$ lo ve por las $$r$$ direcciones en las que escribe $$B$$.
</div>

En fórmulas así es facilísimo perder una traspuesta por el camino. Aquí están comprobadas con el autograd de PyTorch:

```python
import torch

torch.manual_seed(0)
d_out, d_in, r, gamma = 6, 5, 2, 0.5
W0 = torch.randn(d_out, d_in)
A = torch.randn(r, d_in, requires_grad=True)
B = torch.randn(d_out, r, requires_grad=True)  # not zero here, so that both gradients are nonzero
x = torch.randn(d_in, 4)  # four inputs, as columns

h = W0 @ x + gamma * B @ (A @ x)
loss = h.square().sum() / 2  # any loss would do; for this one dL/dh = h
loss.backward()

G = h.detach() @ x.T  # dL/dW: the gradient full fine-tuning would get
print(torch.allclose(B.grad, gamma * G @ A.T), torch.allclose(A.grad, gamma * B.T @ G))
```

```
True True
```

### Por qué uno de los factores empieza en cero
{: id="why-one-factor-starts-at-zero"}

Hu et al. empiezan con $$A$$ al azar y $$B$$ en cero. Las fórmulas explican las dos mitades de esa elección.

Con $$B = 0$$ resulta $$\Delta W = BA = 0$$, así que el entrenamiento arranca exactamente en el modelo preentrenado, sin echarle ruido a una red que ya funciona.

¿Por qué no poner también $$A = 0$$? Porque entonces se anulan los dos gradientes, $$\nabla_B L = \gamma G A^\top = 0$$ y $$\nabla_A L = \gamma B^\top G = 0$$, y los factores no se mueven nunca. El cero es un punto estacionario del producto.

Si uno de los factores es aleatorio, el otro recibe gradiente. En el primer paso le toca a $$B$$. Como $$B = 0$$, también $$\nabla_A L = 0$$, de modo que $$A$$ se queda donde estaba y solo se mueve $$B$$.

Lo contrario, $$B$$ al azar y $$A$$ en cero, también empezaría en $$\Delta W = 0$$ y también aprendería, aunque ni Hu et al. ni las bibliotecas lo hacen así. En el artículo $$A$$ sale de una distribución gaussiana, y en las bibliotecas `loralib`, de Microsoft, y `peft`, de Hugging Face, de una Kaiming uniforme.

## El primer paso y la importancia de la escala
{: id="the-first-step-and-why-the-scale-matters"}

Sigamos los primeros pasos del entrenamiento con el descenso de gradiente más simple y una tasa de aprendizaje $$\eta$$. En el paso uno solo se mueve $$B$$, que pasa a $$B_1 = -\eta \gamma \, G A_0^\top$$, y la corrección queda en

$$
\Delta W_1 = \gamma B_1 A_0 = -\eta \gamma^2 \, G A_0^\top A_0 .
$$

El ajuste fino completo habría dado el paso $$-\eta G$$. LoRA toma ese gradiente y lo multiplica por la derecha por $$A_0^\top A_0$$, una matriz cuadrada de $$n \times n$$ y de rango $$r$$.

¿Cómo es esa matriz? Su elemento $$(j, k)$$ es $$\sum_{i=1}^{r} a_{ij} a_{ik}$$, una suma de $$r$$ productos de elementos de $$A_0$$.

Si los elementos son independientes, con media 0 y varianza $$\sigma^2$$, en la diagonal hay sumas de $$r$$ cuadrados, que en promedio valen $$r\sigma^2$$. Fuera de ella hay sumas de productos de números independientes, que en promedio valen 0. Por eso

$$
\mathbb{E}\big[A_0^\top A_0\big] = r \sigma^2 I , \qquad \mathbb{E}\big[\Delta W_1\big] = -\eta \, \gamma^2 r \sigma^2 \, G .
$$

En promedio, el primer paso de LoRA es el del ajuste fino completo, encogido o estirado por el factor $$\gamma^2 r \sigma^2$$. Pero una $$A_0$$ concreta, sacada al azar, no es el promedio:

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/projection-light.png" width="760" alt="Cuantas más filas tiene una A₀ aleatoria, más se parece A₀ᵀA₀ a la identidad. Mapas de calor de A₀ᵀA₀ dividida entre rσ² para una A₀ aleatoria de 48 columnas y 1, 4, 16, 64 y 1024 filas. Con una fila es un dibujo de franjas de rango uno; al crecer r el ruido se apaga y asoma la matriz identidad, una diagonal nítida" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/projection-dark.png" width="760" alt="Cuantas más filas tiene una A₀ aleatoria, más se parece A₀ᵀA₀ a la identidad. Mapas de calor de A₀ᵀA₀ dividida entre rσ² para una A₀ aleatoria de 48 columnas y 1, 4, 16, 64 y 1024 filas. Con una fila es un dibujo de franjas de rango uno; al crecer r el ruido se apaga y asoma la matriz identidad, una diagonal nítida" loading="lazy">

Con $$r$$ filas, $$A_0^\top A_0$$ conserva las componentes del gradiente a lo largo de $$r$$ direcciones al azar y descarta las demás. Lo que se aparta de la identidad se encoge como $$1/\sqrt{r}$$. En una capa de 768 dimensiones con $$r = 8$$, el primer paso ve el gradiente completo por ocho ventanas abiertas al azar.

Los pasos siguientes son menos sencillos, porque $$B$$ ya no es cero y $$A$$ empieza a moverse también. A primer orden en $$\eta$$, un paso cualquiera cambia la corrección en

$$
\Delta W_{t+1} - \Delta W_t \approx -\eta \gamma^2 \left( G A^\top A + B B^\top G \right) ,
$$

que es el gradiente completo, filtrado por la derecha con las direcciones que lee $$A$$ y por la izquierda con las direcciones en las que escribe $$B$$.

### La escala
{: id="the-scale"}

Fíjese ahora en el tamaño de aquel primer paso, que es proporcional a $$\gamma^2 r$$. Con la $$\gamma = \alpha / r$$ de Hu et al. es $$\alpha^2 / r$$. Al duplicar el rango, la tasa de aprendizaje efectiva se reduce a la mitad, y un adaptador de rango 256 arranca 256 veces más despacio que uno de rango 1.

Este es el argumento de rsLoRA, la propuesta de Damjan Kalajdzievski<sup class="cite">[<a href="#ref-2" id="cite-10" data-ref="2" aria-label="Referencia 2: Kalajdzievski, 2023. arxiv.org.">2</a>]</sup>. En su artículo demuestra, para el descenso de gradiente y en el límite de $$r$$ grande, que hay una sola escala con la que las salidas y los gradientes del adaptador ni se disparan ni se apagan cuando crece el rango. Es $$\gamma = \alpha / \sqrt{r}$$, que deja $$\gamma^2 r = \alpha^2$$ para todos los rangos.

Y saca de ahí la conclusión que nos devuelve al principio. La regla $$\alpha / r$$ «frena el aprendizaje de tal modo que el ajuste fino con LoRA rinde lo mismo con rangos grandes que con rangos muy pequeños», y eso «pudo llevar a los autores de (Hu et al., 2022) a la conclusión inexacta de que los rangos muy bajos (p. ej. 4, 8, 16) “bastan”».

<p class="flow"><span>un rango más alto</span><span>una escala α/r más pequeña</span><span>un arranque más lento</span><span>los rangos altos no parecen mejores</span></p>

Claro que casi nadie entrena LoRA con el descenso de gradiente más simple. El optimizador habitual es Adam, que divide el gradiente de cada coordenada entre una estimación de su tamaño, puesta al día en cada paso. Cada parámetro se mueve entonces más o menos $$\eta$$ por paso, sea cual sea la escala de su gradiente, y las cuentas cambian.

Ahora cada elemento de $$B$$ se mueve más o menos $$\eta$$, y cada elemento de $$\Delta W = \gamma B A$$ es una suma de $$r$$ de esos movimientos multiplicados por elementos de $$A$$, con unos signos que casi nunca se ponen de acuerdo.

Una suma de $$r$$ términos de signo aleatorio crece como $$\sqrt{r}$$. Con Adam, pues, el tamaño de la corrección crece como $$\gamma \sqrt{r}$$ en lugar de $$\gamma^2 r$$, y la conclusión es la misma. Con $$\alpha / r$$ la corrección se encoge como $$1/\sqrt{r}$$, y con $$\alpha / \sqrt{r}$$ se mantiene constante.

Así se entiende también una observación de Hu et al.: «Al optimizar con Adam, ajustar α es más o menos lo mismo que ajustar la tasa de aprendizaje si la inicialización se escala como corresponde». Con Adam, $$\gamma$$ multiplica el tamaño de cada paso, igual que $$\eta$$.

## Las mediciones
{: id="measuring-it"}

Todo esto se puede comprobar en un modelo real. Ajusté `bert-base-uncased` en SST-2, un conjunto de frases de reseñas de cine etiquetadas como positivas o negativas<sup class="cite">[<a href="#ref-9" id="cite-11" data-ref="9" aria-label="Referencia 9: Socher et al., 2013. aclanthology.org.">9</a>]</sup>, con LoRA en las proyecciones de consulta y de valor de las 12 capas. Como referencia, el ajuste fino completo, con los 110 millones de parámetros, llega al 91,4% de exactitud.

Los entrenamientos se diferencian solo en el álgebra:

- el rango, de 1 a 256;
- la escala, $$\alpha / r$$ con $$\alpha = 16$$, como en el artículo de LoRA, o $$\alpha' / \sqrt{r}$$, con una $$\alpha'$$ elegida para que las dos coincidan en $$r = 8$$;
- qué factor aprende, y a qué velocidad.

<details class="method" markdown="1">
<summary>Cómo se entrenó: datos, optimizador, semillas y código</summary>

Las condiciones son las del artículo sobre los adaptadores. Hay 10 000 frases de entrenamiento, tres épocas, AdamW con una tasa de aprendizaje de $$5 \times 10^{-4}$$, lotes de 32 y tres semillas por configuración. La exactitud se mide en las 872 frases de validación.

Los 48 entrenamientos llevaron 40 minutos en una T4 de Kaggle ([experiment.py](https://github.com/mlsamurai/articles/tree/main/lora/experiment.py)).
</details>

### El rango con las dos escalas
{: id="rank-under-the-two-scales"}

Lo primero es ver cómo crece la corrección durante el entrenamiento. Su tamaño es aquí $$\lVert \Delta W \rVert_F$$, promediado sobre las 24 matrices adaptadas:

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/scale-light.png" width="760" alt="Con la escala α/r los rangos bajos arrancan con ventaja, y con α′/√r todos salen a la par. Dos paneles con el tamaño de la corrección de LoRA durante el entrenamiento, para rangos de 1 a 256. Con α/r las curvas empiezan muy separadas, desde 0,045 en el rango 1 hasta 0,0032 en el rango 256, y los rangos bajos siguen por delante. Con α′/√r todos los rangos empiezan juntos, entre 0,016 y 0,018, y los altos terminan por delante" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/scale-dark.png" width="760" alt="Con la escala α/r los rangos bajos arrancan con ventaja, y con α′/√r todos salen a la par. Dos paneles con el tamaño de la corrección de LoRA durante el entrenamiento, para rangos de 1 a 256. Con α/r las curvas empiezan muy separadas, desde 0,045 en el rango 1 hasta 0,0032 en el rango 256, y los rangos bajos siguen por delante. Con α′/√r todos los rangos empiezan juntos, entre 0,016 y 0,018, y los altos terminan por delante" loading="lazy">

En el paso 10 la predicción se cumple casi al pie de la letra. Con $$\alpha / r$$ la corrección de rango 1 mide 0,045 y la de rango 256, 0,0032, catorce veces menos. La regla $$\gamma \sqrt{r}$$ anunciaba $$\sqrt{256} = 16$$. Con $$\alpha' / \sqrt{r}$$ los seis rangos salen entre 0,016 y 0,018.

A partir de ahí los dos paneles se separan. Con $$\alpha / r$$ el rango más bajo va en cabeza hasta el final. Con $$\alpha' / \sqrt{r}$$ se adelantan los más altos, que tienen más direcciones en las que crecer. ¿Y el aprendizaje lo nota?

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/ranks-light.png" width="760" alt="Subir el rango apenas sirve con la escala α/r y se nota con α′/√r. Pérdida de entrenamiento y exactitud de validación según el rango. Con α/r la pérdida final es casi plana, alrededor de 0,19, y la exactitud se queda entre el 90,3% y el 90,9%. Con α′/√r la pérdida baja de 0,23 a 0,12 y la exactitud sube al 91,4%, la misma del ajuste fino completo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/ranks-dark.png" width="760" alt="Subir el rango apenas sirve con la escala α/r y se nota con α′/√r. Pérdida de entrenamiento y exactitud de validación según el rango. Con α/r la pérdida final es casi plana, alrededor de 0,19, y la exactitud se queda entre el 90,3% y el 90,9%. Con α′/√r la pérdida baja de 0,23 a 0,12 y la exactitud sube al 91,4%, la misma del ajuste fino completo" loading="lazy">

En los datos de entrenamiento las dos reglas cuentan historias opuestas. Con $$\alpha / r$$ la pérdida final es casi la misma para todos los rangos de 4 a 256, alrededor de 0,19. Añadir rango no aporta nada, y sale una línea tan plana como la tabla de Hu et al.

Con $$\alpha' / \sqrt{r}$$ la pérdida no deja de bajar cuando sube el rango, desde 0,23 con $$r = 1$$ hasta 0,12 con $$r = 256$$. Las direcciones añadidas se aprovechan.

En frases que el modelo no ha visto el efecto es más pequeño, porque SST-2 es fácil para BERT y unas pocas direcciones bastan para distinguir el elogio de la queja. Con $$\alpha / r$$ la exactitud se queda entre el 90,3% y el 90,9% en todos los rangos, por debajo del ajuste fino completo en medio punto y a veces en algo más de uno. Con $$\alpha' / \sqrt{r}$$ sube en los rangos 64 y 256 al 91,4%, igual que con el ajuste completo.

La diferencia es pequeña. Detrás de cada punto hay tres semillas, y una sola frase de validación vale un 0,11%. Pero si en los rangos 64 y 256 se comparan los entrenamientos semilla a semilla, rsLoRA va por delante cinco veces de seis, y la sexta es un empate.

Los dos artículos tienen razón, cada uno en lo suyo. En esta tarea un rango bajo es suficiente, como encontraron Hu et al., y la regla $$\alpha / r$$ esconde lo que podrían aportar los rangos altos, como sostenía Kalajdzievski.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

Si sube el rango, cambie de escala o suba $$\alpha$$ con él.
</div>

En `peft`, de Hugging Face, la escala corregida se activa con una sola opción.

```python
from peft import LoraConfig

config = LoraConfig(r=64, lora_alpha=16, target_modules=["query", "value"],
                    use_rslora=True)  # scale lora_alpha / sqrt(r) instead of lora_alpha / r
```

### Dos factores y dos tasas de aprendizaje
{: id="two-factors-two-learning-rates"}

La inicialización no trata igual a los dos factores, y dos artículos posteriores defienden que el entrenamiento tampoco debería.

Jiacheng Zhu y sus colegas encontraron que «A extrae rasgos de la entrada, mientras que B usa esos rasgos para crear la salida deseada», y que «una A aleatoria y sin entrenar debería rendir casi tan bien como una ajustada»<sup class="cite">[<a href="#ref-10" id="cite-12" data-ref="10" aria-label="Referencia 10: Zhu et al., 2024. arxiv.org.">10</a>]</sup>.

Soufiane Hayou, Nikhil Ghosh y Bin Yu mostraron que en redes muy anchas una misma tasa de aprendizaje no puede ser la adecuada para los dos factores. Propusieron LoRA+, donde la tasa de $$B$$ es $$\lambda$$ veces la de $$A$$<sup class="cite">[<a href="#ref-11" id="cite-13" data-ref="11" aria-label="Referencia 11: Hayou et al., 2024. arxiv.org.">11</a>]</sup>.

La mejor $$\lambda$$ depende del modelo, de la tarea y de la inicialización. Con el comienzo habitual de LoRA les salió entre 4 y 8, más o menos, y hasta 16 con los papeles de los factores cambiados.

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/factors-light.png" width="760" alt="Aprenden los dos factores, y congelar cualquiera de ellos cuesta más de dos puntos. A la izquierda, A se aleja de su comienzo aleatorio durante el entrenamiento hasta un 70% de su tamaño inicial. A la derecha, la exactitud de validación con rango 8: A y B, es decir, LoRA, 90,9%; solo B, con A aleatoria, 88,7%; solo A, con B aleatoria y congelada, 88,4%; LoRA+ con la tasa de B 4 veces la de A, 91,0%; LoRA+ con la tasa de B 16 veces la de A, 90,8%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/factors-dark.png" width="760" alt="Aprenden los dos factores, y congelar cualquiera de ellos cuesta más de dos puntos. A la izquierda, A se aleja de su comienzo aleatorio durante el entrenamiento hasta un 70% de su tamaño inicial. A la derecha, la exactitud de validación con rango 8: A y B, es decir, LoRA, 90,9%; solo B, con A aleatoria, 88,7%; solo A, con B aleatoria y congelada, 88,4%; LoRA+ con la tasa de B 4 veces la de A, 91,0%; LoRA+ con la tasa de B 16 veces la de A, 90,8%" loading="lazy">

Con BERT y SST-2 ninguno de los dos atajos sale a cuenta.

$$A$$ no se queda cerca de su comienzo aleatorio. Al terminar el entrenamiento se ha movido un 70% de su tamaño inicial.

Congelarla cuesta 2,2 puntos (88,7% frente a 90,9%), con la mitad de números entrenados. Congelar $$B$$ y entrenar $$A$$ cuesta 2,6. La asimetría que describen Zhu et al. existe, pero es poca cosa al lado de lo que se paga por congelar cualquiera de los dos.

LoRA+ con $$\lambda = 4$$ llega al 91,0% frente al 90,9%, y después de la primera época iba por el 90,1% frente al 89,9%. Con $$\lambda = 16$$ sale un poco peor. Hayou et al. escriben que la ventaja es mayor «en tareas “difíciles” como MNLI … (en comparación con SST2, por ejemplo)», y nosotros estamos en SST-2.

### Qué aspecto tiene la actualización
{: id="what-the-update-looks-like"}

Hu et al. terminan su artículo con preguntas sobre la propia $$\Delta W$$. ¿Un rango más alto encuentra direcciones nuevas o las mismas? ¿Y qué relación tiene $$\Delta W$$ con $$W$$? Las dos se le pueden hacer a BERT.

Para la primera compararon los subespacios que genera $$A$$ en un entrenamiento de rango 8 y en otro de rango 64, con una medida que vale 1 cuando un subespacio contiene al otro y 0 cuando son perpendiculares:

$$
\varphi(i, j) = \frac{\lVert U_i^\top U_j' \rVert_F^2}{\min(i, j)} ,
$$

donde $$U_i$$ contiene los $$i$$ primeros vectores singulares por la derecha de una $$A$$, y $$U_j'$$, los $$j$$ primeros de la otra. En palabras corrientes, es el promedio del cuadrado del coseno entre los dos juegos de direcciones.

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/subspace-light.png" width="760" alt="Dos entrenamientos de LoRA coinciden en la dirección principal y cada vez menos en las siguientes. A la izquierda, mapas de calor de la similitud de subespacios de Hu et al. entre las direcciones de entrada de A con rango 8 y con rango 64, para las matrices de consulta y de valor de la capa 6; la dirección principal del rango 8 está contenida en gran parte en el rango 64, y las demás, mucho menos. A la derecha, la similitud de las i direcciones principales, mediana de 24 matrices: 0,54 en la primera entre los rangos 8 y 64, 0,33 entre dos semillas con rango 64, y las dos curvas bajan hacia el nivel del azar, i / 768" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/subspace-dark.png" width="760" alt="Dos entrenamientos de LoRA coinciden en la dirección principal y cada vez menos en las siguientes. A la izquierda, mapas de calor de la similitud de subespacios de Hu et al. entre las direcciones de entrada de A con rango 8 y con rango 64, para las matrices de consulta y de valor de la capa 6; la dirección principal del rango 8 está contenida en gran parte en el rango 64, y las demás, mucho menos. A la derecha, la similitud de las i direcciones principales, mediana de 24 matrices: 0,54 en la primera entre los rangos 8 y 64, 0,33 entre dos semillas con rango 64, y las dos curvas bajan hacia el nivel del azar, i / 768" loading="lazy">

El resultado repite el suyo. La dirección más fuerte del rango 8 está en gran parte dentro del subespacio del rango 64. La mediana de $$\varphi(1, 1)$$ en las 24 matrices es 0,54, y Hu et al. dan «> 0,5» para GPT-3.

Después el acuerdo se desvanece enseguida. En $$i = 8$$ es de 0,12, más de diez veces el 0,01 que darían unas direcciones al azar, pero muy lejos de 1. Dos entrenamientos de rango 64 con semillas distintas comparten todavía menos, 0,33 en la dirección principal.

Hu et al. ven en esto una señal de que la adaptación la sostienen las direcciones principales, mientras que las demás «contienen, posiblemente, sobre todo ruido aleatorio acumulado durante el entrenamiento».

Para la segunda pregunta se proyecta $$W$$ sobre las $$r$$ direcciones principales de la actualización, y el tamaño de lo que queda, $$\lVert U^\top W V \rVert_F$$, se compara con $$\lVert \Delta W \rVert_F$$. Aquí $$U, V$$ son los vectores singulares de la actualización. Hu et al. llaman a ese cociente *factor de amplificación*. Si es grande, la actualización hace un cambio grande justo donde $$W$$ es débil.

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/amplification-light.png" width="760" alt="La corrección de LoRA de rango 8 pesa más que W justo en las direcciones donde W es débil. Dos gráficos de puntos con las 24 matrices adaptadas. A la izquierda, con cuánta fuerza actúa W en las direcciones principales de la actualización en comparación con unas al azar: unas 1,2 veces más en LoRA de rango 8 y 2,3 veces más en el ajuste fino completo, mientras que en las direcciones principales de la propia W es unas 30 veces mayor. A la derecha, el factor de amplificación, el tamaño de la actualización entre el de W en esas direcciones: mediana de 4,9 en LoRA de rango 8, 0,5 en rango 64 y 0,3 en el ajuste fino completo" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/amplification-dark.png" width="760" alt="La corrección de LoRA de rango 8 pesa más que W justo en las direcciones donde W es débil. Dos gráficos de puntos con las 24 matrices adaptadas. A la izquierda, con cuánta fuerza actúa W en las direcciones principales de la actualización en comparación con unas al azar: unas 1,2 veces más en LoRA de rango 8 y 2,3 veces más en el ajuste fino completo, mientras que en las direcciones principales de la propia W es unas 30 veces mayor. A la derecha, el factor de amplificación, el tamaño de la actualización entre el de W en esas direcciones: mediana de 4,9 en LoRA de rango 8, 0,5 en rango 64 y 0,3 en el ajuste fino completo" loading="lazy">

El dibujo vuelve a parecerse al suyo, aunque con números más modestos. En las direcciones de la corrección de rango 8, $$W$$ actúa apenas más que en unas elegidas al azar, 1,2 veces, cuando en las 8 direcciones principales de la propia $$W$$ la fuerza es 30 veces mayor. La corrección, por tanto, no refuerza lo que $$W$$ ya hace con ganas.

En esas direcciones la corrección es unas cinco veces mayor que $$W$$. La mediana del factor es 4,9, y Hu et al. midieron 21,5 con rango 4 en GPT-3.

Con rango 64 el factor queda por debajo de 1; también en su artículo bajaba al subir el rango, hasta cerca de 2. El ajuste fino completo se comporta de otra manera. Sus 8 direcciones principales están más alineadas con $$W$$ (2,3 veces más que las del azar), y la actualización en ellas es pequeña, un tercio de lo que mide allí $$W$$.

Quedan los valores singulares, donde la desigualdad del rango que vimos al principio se hace visible:

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/spectra-light.png" width="760" alt="Los valores singulares de LoRA se acaban de golpe en su rango, y los del ajuste fino completo bajan poco a poco. Valores singulares, en ejes logarítmicos, de una matriz de valor de BERT y de tres actualizaciones. Los de la matriz preentrenada bajan despacio. La corrección de LoRA de rango 8 tiene ocho valores singulares y luego cae a cero; la de rango 64 cae después del 64; la actualización del ajuste fino completo desciende sin precipicio" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/spectra-dark.png" width="760" alt="Los valores singulares de LoRA se acaban de golpe en su rango, y los del ajuste fino completo bajan poco a poco. Valores singulares, en ejes logarítmicos, de una matriz de valor de BERT y de tres actualizaciones. Los de la matriz preentrenada bajan despacio. La corrección de LoRA de rango 8 tiene ocho valores singulares y luego cae a cero; la de rango 64 cae después del 64; la actualización del ajuste fino completo desciende sin precipicio" loading="lazy">

La corrección de rango 8 tiene ocho valores singulares y después un precipicio hasta $$10^{-9}$$, que ya es error de redondeo. Así se ve, medida, la desigualdad $$\operatorname{rank}(BA) \le 8$$.

<p class="takeaway" markdown="1">La actualización del ajuste fino completo no tiene precipicio. Sus 8 direcciones principales reúnen el 37% de la energía, las 64 principales, el 70%, y para llegar al 90% hacen falta 193.</p>

Son los mismos números que salieron, en otro entrenamiento, en el artículo sobre los adaptadores. La actualización completa es además pequeña. Su norma es la sexta parte de la de LoRA (0,31 frente a 1,9 en promedio), porque LoRA se entrena con una tasa de aprendizaje 25 veces mayor y concentra el cambio en menos direcciones.

Y las dos apuntan casi por entero a sitios distintos. En los subespacios que eligió la LoRA de rango 8 cae solo el 16% de la actualización completa (medida por su norma). En unos subespacios al azar del mismo tamaño caería el 1%.

Biderman et al. separan del mismo modo las dos preguntas: «el rango necesario para reconstruir la matriz de pesos es mayor que el rango necesario para una tarea concreta».

## Fusionar, intercambiar y sumar
{: id="after-training-merge-swap-add"}

Cuando termina el entrenamiento, $$\gamma BA$$ es una matriz de la misma forma que $$W_0$$ y nada más. Al sumarla, $$W = W_0 + \gamma BA$$, queda un modelo corriente, sin capas de más y sin costo adicional en la inferencia, o, como dicen Hu et al., «sin latencia de inferencia … por construcción».

<img class="tfs-figure tfs-light" src="/assets/posts/lora-algorithm-for-llms/es/merge-light.png" width="760" alt="Una corrección se puede fusionar con la matriz, y dos se pueden sumar en una. A la izquierda, la matriz congelada W₀ más la corrección entrenada γBA da una sola matriz W de la misma forma, así que el modelo fusionado no cuesta nada más. A la derecha, dos correcciones B₁A₁ y B₂A₂ suman un solo producto, el de B₁ y B₂ puestas una al lado de otra por A₁ y A₂ puestas una encima de otra, de rango r₁ + r₂ como mucho" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/lora-algorithm-for-llms/es/merge-dark.png" width="760" alt="Una corrección se puede fusionar con la matriz, y dos se pueden sumar en una. A la izquierda, la matriz congelada W₀ más la corrección entrenada γBA da una sola matriz W de la misma forma, así que el modelo fusionado no cuesta nada más. A la derecha, dos correcciones B₁A₁ y B₂A₂ suman un solo producto, el de B₁ y B₂ puestas una al lado de otra por A₁ y A₂ puestas una encima de otra, de rango r₁ + r₂ como mucho" loading="lazy">

La fusión es exacta. En el [artículo sobre los adaptadores](/blog/2025/adapters/) el BERT fusionado dio las mismas salidas que el original con adaptador, salvo diferencias de hasta $$2{,}1 \times 10^{-6}$$, el error de redondeo de la aritmética de 32 bits.

Sin fusionar, los factores son un archivo pequeño. En GPT-3, con $$r = 4$$ en $$W_q$$ y $$W_v$$, una tarea ocupa 35 MB en lugar de los 350 GB de una copia del modelo, y un modelo base con cien tareas ocupa 354 GB en lugar de 35 TB.

Como fusionar y deshacer la fusión son operaciones exactas, un servidor puede guardar un solo modelo base e ir poniéndole y quitándole correcciones. El inconveniente lo reconocen los propios Hu et al. Una vez que $$BA$$ se ha disuelto en $$W$$, «no es sencillo reunir en un lote entradas de tareas distintas, con A y B distintas, para una sola pasada hacia delante».

Si los factores se guardan aparte, cada solicitud del lote puede usar los suyos, y el cálculo $$h = W_0 x + \gamma B_k A_k x$$ cuesta dos productos delgados por solicitud. S-LoRA hizo de esa idea un sistema que mantiene en la memoria miles de adaptadores y reúne en un mismo lote solicitudes que usan adaptadores distintos<sup class="cite">[<a href="#ref-12" id="cite-14" data-ref="12" aria-label="Referencia 12: Sheng et al., 2023. arxiv.org.">12</a>]</sup>.

Las correcciones también se pueden sumar. Dos de ellas, $$\gamma B_1 A_1 + \gamma B_2 A_2$$, son una LoRA de rango $$r_1 + r_2$$:

$$
B_1 A_1 + B_2 A_2 = \begin{bmatrix} B_1 & B_2 \end{bmatrix} \begin{bmatrix} A_1 \\ A_2 \end{bmatrix} ,
$$

de modo que «apilar» adaptadores no da nada que no pudiera dar un rango mayor. El álgebra de la suma es exacta. Que la suma *funcione* es otra cuestión.

- Gabriel Ilharco y sus colegas sumaron actualizaciones enteras de ajuste fino («vectores de tarea») para distintas tareas con imágenes. Encontraron que son «por lo general casi ortogonales» y conjeturaron que gracias a eso se pueden sumar «con una interferencia mínima»<sup class="cite">[<a href="#ref-13" id="cite-15" data-ref="13" aria-label="Referencia 13: Ilharco et al., 2023. arxiv.org.">13</a>]</sup>.
- Cuando las actualizaciones se solapan, se pelean. TIES-Merging achaca lo que se pierde a los cambios redundantes y a los desacuerdos de signo<sup class="cite">[<a href="#ref-14" id="cite-16" data-ref="14" aria-label="Referencia 14: Yadav et al., 2023. arxiv.org.">14</a>]</sup>.
- LoraHub aprende, a partir de unos pocos ejemplos, con qué pesos combinar varios módulos LoRA, y mezcla los factores, $$(\sum_i w_i B_i)(\sum_j w_j A_j)$$<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Referencia 15: Huang et al., 2023. arxiv.org.">15</a>]</sup>. El resultado no es el mismo que al mezclar las correcciones, porque al desarrollar ese producto salen $$\sum_i w_i^2 B_i A_i$$ y unos términos cruzados $$w_i w_j B_i A_j$$ que no son de ninguno de los adaptadores.

## La familia
{: id="the-family"}

La mayoría de los descendientes de LoRA, que son muchos, cambian una sola pieza del álgebra anterior. Un mapa breve:

| método | qué cambia | la corrección |
|---|---|---|
| rsLoRA<sup class="cite">[<a href="#ref-2" id="cite-18" data-ref="2" aria-label="Referencia 2: Kalajdzievski, 2023. arxiv.org.">2</a>]</sup> | la escala | $$\frac{\alpha}{\sqrt{r}} BA$$ |
| LoRA+<sup class="cite">[<a href="#ref-11" id="cite-19" data-ref="11" aria-label="Referencia 11: Hayou et al., 2024. arxiv.org.">11</a>]</sup> | las tasas de aprendizaje | $$B$$ aprende $$\lambda$$ veces más deprisa que $$A$$ |
| AdaLoRA<sup class="cite">[<a href="#ref-16" id="cite-20" data-ref="16" aria-label="Referencia 16: 2023. arxiv.org.">16</a>]</sup> | el rango de cada matriz, durante el entrenamiento | $$P \Lambda Q$$, con los elementos de $$\Lambda$$ podados según su importancia |
| DoRA<sup class="cite">[<a href="#ref-17" id="cite-21" data-ref="17" aria-label="Referencia 17: 2024. arxiv.org.">17</a>]</sup> | la longitud y la dirección, por separado | $$m \, \frac{W_0 + BA}{\lVert W_0 + BA \rVert_c}$$ |
| VeRA<sup class="cite">[<a href="#ref-18" id="cite-22" data-ref="18" aria-label="Referencia 18: 2024. arxiv.org.">18</a>]</sup> | qué factores se entrenan | $$\Lambda_b B \Lambda_d A$$, con $$B, A$$ aleatorias, congeladas y compartidas |
| PiSSA<sup class="cite">[<a href="#ref-19" id="cite-23" data-ref="19" aria-label="Referencia 19: 2024. arxiv.org.">19</a>]</sup> | la inicialización | $$BA$$ empieza como la SVD de $$W_0$$ cortada en $$r$$ |
| QLoRA<sup class="cite">[<a href="#ref-20" id="cite-24" data-ref="20" aria-label="Referencia 20: 2023. arxiv.org.">20</a>]</sup> | la parte congelada | $$W_0$$ guardada en 4 bits |

Los dos primeros ya los hemos medido. De los demás, unas palabras.

*AdaLoRA* escribe la corrección con la forma de una SVD, $$P \Lambda Q$$, y con una penalización mantiene $$P$$ y $$Q$$ cerca de ser ortogonales. Durante el entrenamiento pone a cero los «valores singulares» de $$\Lambda$$ cuya falta menos notaría la pérdida, y así las matrices importantes acaban con un rango más alto<sup class="cite">[<a href="#ref-16" id="cite-25" data-ref="16" aria-label="Referencia 16: 2023. arxiv.org.">16</a>]</sup>.

*DoRA* separa cada columna de la matriz de pesos en una longitud $$m$$ y una dirección ($$\lVert \cdot \rVert_c$$ es la longitud de cada columna). Las longitudes las entrena directamente, y las direcciones, con LoRA<sup class="cite">[<a href="#ref-17" id="cite-26" data-ref="17" aria-label="Referencia 17: 2024. arxiv.org.">17</a>]</sup>.

*VeRA* va más lejos que el «solo B». Los dos factores son aleatorios, están congelados y los comparten todas las capas, y cada capa entrena dos vectores que escalan sus filas y sus columnas. Una capa cuesta entonces $$d + r$$ números en lugar de $$2dr$$<sup class="cite">[<a href="#ref-18" id="cite-27" data-ref="18" aria-label="Referencia 18: 2024. arxiv.org.">18</a>]</sup>.

*PiSSA* es Eckart–Young puesto a trabajar. $$B$$ y $$A$$ empiezan con las $$r$$ direcciones singulares principales de la propia $$W_0$$, y se congela el resto, la matriz de error de la mejor aproximación de rango $$r$$. El entrenamiento arranca así en las direcciones en las que $$W_0$$ es mayor<sup class="cite">[<a href="#ref-19" id="cite-28" data-ref="19" aria-label="Referencia 19: 2024. arxiv.org.">19</a>]</sup>.

LoftQ se sirve del mismo teorema para elegir $$B$$ y $$A$$ de manera que compensen el error de cuantizar $$W_0$$<sup class="cite">[<a href="#ref-21" id="cite-29" data-ref="21" aria-label="Referencia 21: Li et al., 2024. arxiv.org.">21</a>]</sup>.

*QLoRA* deja en paz el álgebra y cambia el almacén. La $$W_0$$ congelada se guarda en 4 bits y los factores, en 16, y con eso un modelo de 65 mil millones de parámetros se puede ajustar en una sola GPU de 48 GB<sup class="cite">[<a href="#ref-20" id="cite-30" data-ref="20" aria-label="Referencia 20: 2023. arxiv.org.">20</a>]</sup>.

## Lo que sacamos en limpio
{: id="summing-up"}

LoRA descansa en una desigualdad, $$\operatorname{rank}(BA) \le r$$, y en un teorema, el de Eckart y Young, que dice qué cabe y qué no cabe en una matriz de rango $$r$$.

El resto sale de escribir la corrección como un producto. Los dos factores ven el gradiente completo, cada uno por una ventana estrecha. Al empezar hay que poner a cero uno de ellos, y nunca los dos. Y la escala decide, sin hacer ruido, a qué velocidad aprende cada rango.

Las mediciones en BERT y SST-2 les dan la razón a los dos bandos. Con un rango entre 1 y 8 la distancia al ajuste fino completo es de poco más de un punto, como mucho, en la línea de lo que Hu et al. encontraron en GPT-3. Y con la $$\alpha / r$$ original parecen inútiles unos rangos altos que, escalados con $$\alpha / \sqrt{r}$$, siguen mejorando.

La actualización que hace el ajuste fino completo no es de rango bajo. El cambio que necesita una tarea suele estar cerca de serlo, y la distancia depende de la tarea. Los propios Hu et al. avisan de que «no esperamos que una r pequeña funcione en todas las tareas ni en todos los conjuntos de datos».

## Fuentes
{: id="references"}

1. {:#ref-1} Hu et al., 2021. [arxiv.org](https://arxiv.org/abs/2106.09685). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Kalajdzievski, 2023. [arxiv.org](https://arxiv.org/abs/2312.03732). <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Biderman et al., 2024. [arxiv.org](https://arxiv.org/abs/2405.09673). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Eckart & Young, 1936. [doi.org](https://doi.org/10.1007/BF02288367). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Stewart, 1993. [doi.org](https://doi.org/10.1137/1035134). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Mirsky, 1960. [doi.org](https://doi.org/10.1093/qmath/11.1.50). <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Li et al., 2018. [arxiv.org](https://arxiv.org/abs/1804.08838). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Aghajanyan et al., 2021. [arxiv.org](https://arxiv.org/abs/2012.13255). <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Socher et al., 2013. [aclanthology.org](https://aclanthology.org/D13-1170/). <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Zhu et al., 2024. [arxiv.org](https://arxiv.org/abs/2402.16842). <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Hayou et al., 2024. [arxiv.org](https://arxiv.org/abs/2402.12354). <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Sheng et al., 2023. [arxiv.org](https://arxiv.org/abs/2311.03285). <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Ilharco et al., 2023. [arxiv.org](https://arxiv.org/abs/2212.04089). <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Yadav et al., 2023. [arxiv.org](https://arxiv.org/abs/2306.01708). <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Huang et al., 2023. [arxiv.org](https://arxiv.org/abs/2307.13269). <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Zhang et al., 2023. [arxiv.org](https://arxiv.org/abs/2303.10512). <a class="ref-back" href="#cite-20" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Liu et al., 2024. [arxiv.org](https://arxiv.org/abs/2402.09353). <a class="ref-back" href="#cite-21" aria-label="Volver al texto">&#8617;</a>
18. {:#ref-18} Kopiczko et al., 2024. [arxiv.org](https://arxiv.org/abs/2310.11454). <a class="ref-back" href="#cite-22" aria-label="Volver al texto">&#8617;</a>
19. {:#ref-19} Meng et al., 2024. [arxiv.org](https://arxiv.org/abs/2404.02948). <a class="ref-back" href="#cite-23" aria-label="Volver al texto">&#8617;</a>
20. {:#ref-20} Dettmers et al., 2023. [arxiv.org](https://arxiv.org/abs/2305.14314). <a class="ref-back" href="#cite-24" aria-label="Volver al texto">&#8617;</a>
21. {:#ref-21} Li et al., 2024. [arxiv.org](https://arxiv.org/abs/2310.08659). <a class="ref-back" href="#cite-29" aria-label="Volver al texto">&#8617;</a>
{: .tfs-refs}

{% endraw %}
