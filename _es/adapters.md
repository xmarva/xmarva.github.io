---
layout: post
lang: es
permalink: /es/blog/2025/adapters/
title: "Adaptadores, LoRA y otras maneras de abaratar el ajuste fino"
date: 2025-04-17 10:00:00
last_updated: 2026-11-02
description: "Qué le cambian a un Transformer los adaptadores, LoRA, los prefijos, BitFit, (IA)³ y Compacter, escritos en PyTorch y medidos en una misma tarea"
tags: [machine-learning, transformers, peft, lora, adapters, fine-tuning]
categories: machine-learning
featured: false
thumbnail: /assets/posts/adapters/es/cover.png
og_image: https://modelsofmind.com/assets/posts/adapters/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Para adaptar un Transformer preentrenado a una tarea basta con cambiarlo muy poco, y el ajuste fino eficiente en parámetros entrena solo ese poco. Los pesos originales quedan congelados, y de aprender la tarea se encarga un grupo pequeño de parámetros, añadidos o escogidos.

En SST-2 y con bert-base, LoRA y los adaptadores de cuello de botella se quedaron a cosa de medio punto del ajuste fino completo. BitFit, Compacter y (IA)³, que entrenan menos de una milésima parte de los parámetros cada uno, perdieron entre uno y dos puntos.

Con cualquiera de ellos el pico de memoria fue entre un tercio y la mitad menor que con el ajuste completo. LoRA funciona aunque la actualización que hace el ajuste completo no sea de rango bajo, porque a la tarea le basta con un cambio de rango 8.

<div class="stats">
<div class="stat"><span class="stat-value">0,27%</span><span class="stat-label">de los parámetros de bert-base entrena LoRA, y se queda a medio punto del ajuste fino completo</span></div>
<div class="stat"><span class="stat-value">16</span><span class="stat-label">bytes de memoria cuesta cada parámetro si se entrenan todos los pesos con Adam en precisión mixta</span></div>
<div class="stat"><span class="stat-value">193</span><span class="stat-label">direcciones, de mediana, reúnen el 90% de la actualización del ajuste completo; en el ruido aleatorio hacen falta 392</span></div>
</div>
</aside>

En 2020 Armen Aghajanyan, Luke Zettlemoyer y Sonal Gupta ajustaron RoBERTa-Large, un modelo de 355 millones de parámetros, entrenando unos 200 números. Escogieron al azar un subespacio de 200 dimensiones dentro del espacio completo de parámetros, no dejaron que el optimizador saliera de él y llegaron al 90% de lo que consigue el ajuste fino completo en MRPC, una tarea de reconocer paráfrasis<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Aghajanyan, A., Zettlemoyer, L., &amp; Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. ACL-IJCNLP.">1</a>]</sup>.

A los modelos más grandes les bastaban subespacios todavía más pequeños. Casi dos años y medio después, Tim Dettmers y sus colegas ajustaron un modelo de 65 mil millones de parámetros en una sola GPU de 48 GB y en 24 horas. Salió de allí un chatbot al que GPT-4, en el papel de juez, le puso el 99,3% de la nota de ChatGPT; los propios autores avisan de que en esas pruebas los márgenes de error son anchos<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>.

Los dos resultados dicen lo mismo. Un modelo preentrenado apenas cambia cuando se adapta a una tarea. Casi todo lo que sabe se queda donde estaba, y el cambio que importa cabe en una cantidad minúscula de parámetros. (Si antes quiere repasar el Transformer mismo, en el curso [«Transformers desde cero hasta producción»](/teaching/transformers-from-scratch/) construimos uno.)

De esa observación salió toda una familia de métodos, el *ajuste fino eficiente en parámetros* (PEFT, de *parameter-efficient fine-tuning*). Aquí recorro los principales. De cada uno cuento qué le añade a un Transformer, con unas pocas líneas de PyTorch, y al final los comparo, entrenados todos en la misma tarea y con el mismo presupuesto.

## Cuánto cuesta el ajuste fino completo
{: id="what-full-fine-tuning-costs"}

Ajustar hasta el último peso es la referencia con la que se comparan los demás métodos, y sale caro por dos motivos.

El primero es la memoria que pide el entrenamiento. Con el optimizador Adam en precisión mixta, cada parámetro ocupa 16 bytes. El peso, en 16 bits, se lleva 2, y el gradiente, otros 2. Los 12 restantes son del optimizador, que guarda en su estado una copia maestra del peso en 32 bits y dos medias móviles<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Rajbhandari, S., Rasley, J., Ruwase, O., &amp; He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. SC20.">3</a>]</sup>. En un modelo de 8 mil millones de parámetros eso suma 128 GB antes de almacenar una sola activación:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/memory-light.png" width="760" alt="Cuánta memoria hace falta para entrenar Llama 3.1 8B sin contar las activaciones. Unos 128 GB con el ajuste fino completo y Adam, unos 17 GB con LoRA sobre una base de 16 bits y unos 4,8 GB con QLoRA, que guarda la base en 4 bits" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/memory-dark.png" width="760" alt="Cuánta memoria hace falta para entrenar Llama 3.1 8B sin contar las activaciones. Unos 128 GB con el ajuste fino completo y Adam, unos 17 GB con LoRA sobre una base de 16 bits y unos 4,8 GB con QLoRA, que guarda la base en 4 bits" loading="lazy">

Si congelamos el modelo base y entrenamos en su lugar unos pocos millones de parámetros, los gradientes y el estado del optimizador se quedan en casi nada y ya solo pesan los pesos. Guárdelos en 4 bits, como hace QLoRA, y el modelo de 8B se entrena en unos pocos gigabytes.

El segundo motivo es el disco. Cada versión ajustada por completo es una copia entera del modelo, así que cien tareas son cien copias. Con PEFT son un modelo base y cien archivos pequeños, a menudo de unos pocos megabytes, que se cargan, se cambian y se combinan a voluntad.

## Una sola idea en muchos sitios
{: id="one-idea-many-places-to-put-it"}

Todos los métodos que siguen usan la misma receta. Se congelan los pesos preentrenados y se añade, o se escoge, un conjunto pequeño de parámetros.

Se entrenan solo esos y, si la hay, la cabeza de la tarea. Junxian He y sus colegas mostraron que la mayoría de los métodos PEFT se puede escribir como una misma operación sobre un estado oculto<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., &amp; Neubig, G. (2022). Towards a unified view of parameter-efficient transfer learning. ICLR.">4</a>]</sup>:

$$
h \leftarrow h + \Delta h ,
$$

donde $$h$$ es alguna representación oculta del modelo y $$\Delta h$$, una corrección pequeña que calculan los parámetros nuevos. Esta es la versión más simple. LoRA multiplica además $$\Delta h$$ por una constante, y el ajuste del prefijo, escrito de esta manera, mezcla $$h$$ y $$\Delta h$$ con una compuerta, $$(1-\lambda) h + \lambda \Delta h$$.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Los métodos se distinguen por lo que responden a tres preguntas: *dónde* se suma $$\Delta h$$, *a partir de qué* se calcula y *con qué parámetros* se escribe la función que la calcula. Téngalas presentes, porque cada sección las contesta para un método.
</div>

Vladislav Lialin y sus colegas, en su repaso de la bibliografía, reparten los métodos en familias. Unos añaden parámetros, otros escogen una parte de los que ya hay y otros reparametrizan la actualización de los pesos, es decir, la escriben con menos números<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Lialin, V., Deshpande, V., Yao, X., &amp; Rumshisky, A. (2023). Scaling down to scale up: a guide to parameter-efficient fine-tuning. arXiv:2303.15647.">5</a>]</sup>:

<img class="tfs-output" src="/assets/posts/adapters/es/taxonomy.png" width="760" alt="Diagrama de Venn de los métodos PEFT, según Lialin y sus colegas. Añaden parámetros los adaptadores, los prompts blandos, (IA)³ y Ladder-Side Tuning; escogen una parte de los que hay BitFit, Attention Tuning, Diff-Pruning y los métodos dispersos; reparametrizan LoRA y sus variantes, KronA e Intrinsic-SAID; en los cruces quedan híbridos como Compacter, MAM Adapter y UniPELT" loading="lazy">

<p class="tfs-caption">Figura 2 de <a href="https://arxiv.org/abs/2303.15647">Lialin, Deshpande, Yao y Rumshisky, «Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning»</a> (versión 2, 2024), con los nombres de las familias traducidos.</p>

Para comparar los métodos en igualdad de condiciones, los escribí todos en PyTorch puro, como módulos pequeños que se enganchan a un `bert-base-uncased` preentrenado, y los entrené en la misma tarea, SST-2, que consiste en decidir si una frase sacada de una reseña de cine es positiva o negativa<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.">6</a>]</sup>.

Todos los entrenamientos usan las mismas 10 000 frases, tres épocas, tres semillas y una tasa de aprendizaje escogida para cada método dentro del intervalo que recomienda su artículo. Con cada método se entrena también la cabeza de clasificación que va encima de BERT, unos 592 mil parámetros.

El código es el mismo que verá más abajo, y lo ejecuté en una T4 de Kaggle ([experiment.py](https://github.com/mlsamurai/articles/tree/main/adapters/experiment.py)).

## Adaptadores
{: id="adapters"}

El primer método PEFT para Transformers, y uno de los más fiables todavía hoy, es el *adaptador* de Neil Houlsby y sus colegas<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Houlsby, N., et al. (2019). Parameter-efficient transfer learning for NLP. ICML.">7</a>]</sup>. En cada capa se inserta una red pequeña, se entrena solo esa red y lo demás se deja como estaba.

La red pequeña es un cuello de botella. Proyecta el estado oculto, que tiene $$d$$ dimensiones, a solo $$b \ll d$$ números, les aplica una función no lineal, los proyecta de vuelta y suma el resultado a la entrada:

$$
\text{Adaptador}(h) = h + W_{\text{up}} \, \sigma\!\left(W_{\text{down}} h + b_{\text{down}}\right) + b_{\text{up}} ,
$$

donde $$W_{\text{down}}$$, la matriz que baja, mide $$b \times d$$, y $$W_{\text{up}}$$, la que sube, $$d \times b$$. En bert-base $$d = 768$$, y con $$b = 64$$ cada adaptador tiene 99 136 parámetros.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/bottleneck-light.png" width="760" alt="Un adaptador con cuello de botella. El estado oculto h, de tamaño 768, baja a 64 números, pasa por GELU, vuelve a subir a 768 con una matriz que empieza en cero y se suma a h" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/bottleneck-dark.png" width="760" alt="Un adaptador con cuello de botella. El estado oculto h, de tamaño 768, baja a 64 números, pasa por GELU, vuelve a subir a 768 con una matriz que empieza en cero y se suma a h" loading="lazy">

Que esto funcione depende de dos detalles. El primero es la conexión residual, gracias a la cual el adaptador calcula una *corrección* de $$h$$ en lugar de sustituirlo. El segundo es la inicialización.

Si $$W_{\text{up}}$$ empieza en cero, la salida del adaptador es exactamente $$h$$. En el primer paso del entrenamiento el modelo calcula lo mismo que calculaba el preentrenado, y de ahí parte el optimizador.

Por eso Houlsby et al. inicializan cerca de la identidad y avisan de que «si la inicialización se aleja demasiado de la función identidad, el modelo puede no llegar a entrenarse». Con pesos aleatorios, la salida de cada capa estaría deformada antes de que el entrenamiento empezara.

```python
class Adapter(nn.Module):
    def __init__(self, d, bottleneck):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)  # the adapter adds nothing until training moves it
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))
```

¿Y dónde se ponen los adaptadores? Houlsby et al. colocan dos en cada capa, uno tras la proyección que sigue a la atención multicabeza y otro tras el bloque feed-forward, ambos antes de la conexión residual y de la normalización de capa.

En el BERT de Hugging Face esas proyecciones se llaman `attention.output.dense` y `output.dense`, y la manera más limpia de insertar un adaptador es cambiar cada una por «la proyección y, a continuación, el adaptador»:

```python
def add_adapters(model, bottleneck=64):
    for layer in model.bert.encoder.layer:
        # after attention and after the feed-forward block, before the residual and the layer norm
        for sub in (layer.attention.output, layer.output):
            sub.dense = nn.Sequential(sub.dense, Adapter(sub.dense.out_features, bottleneck))
```

En el resto del modelo no se toca nada. La suma residual y la normalización que van detrás de `dense` siguen en su sitio, solo que ahora les llega la salida ya corregida.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-sequential-light.png" width="760" alt="Una capa de BERT con dos adaptadores. Uno va tras W_o, la proyección de salida de la atención, y otro tras W_2, la segunda matriz del bloque feed-forward, los dos antes de la suma residual y la normalización de capa; en toda la red son 2 379 264 parámetros" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-sequential-dark.png" width="760" alt="Una capa de BERT con dos adaptadores. Uno va tras W_o, la proyección de salida de la atención, y otro tras W_2, la segunda matriz del bloque feed-forward, los dos antes de la suma residual y la normalización de capa; en toda la red son 2 379 264 parámetros" loading="lazy">

Houlsby et al. entrenaban también las normalizaciones de capa, y en el benchmark GLUE quedaron «a menos de un 0,4% del rendimiento del ajuste fino completo, con solo un 3,6% de parámetros añadidos por tarea».

Jonas Pfeiffer y sus colegas vieron más tarde que un solo adaptador por capa, tras el bloque feed-forward, rinde tanto como los dos y deja en la mitad los adaptadores nuevos<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., &amp; Gurevych, I. (2021). AdapterFusion: non-destructive task composition for transfer learning. EACL.">8</a>]</sup>. Durante mucho tiempo las bibliotecas llamaron a las dos disposiciones por el apellido, «Houlsby» y «Pfeiffer».

### Adaptadores en paralelo
{: id="parallel-adapters"}

Un adaptador secuencial está en mitad del camino, y el estado oculto de cada token tiene que pasar por él. He et al. lo apartaron a un lado. El *adaptador en paralelo* lee la misma entrada que el bloque feed-forward y suma su salida, multiplicada por una constante $$s$$, a la del bloque:

$$
y = \text{FFN}(x) + s \cdot W_{\text{up}} \, \sigma(W_{\text{down}} x) .
$$

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-parallel-light.png" width="760" alt="Una capa de BERT con un adaptador en paralelo. Recibe la misma entrada que el bloque feed-forward, y su salida, multiplicada por s, se suma a la del bloque antes de la suma residual y la normalización de capa" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-parallel-dark.png" width="760" alt="Una capa de BERT con un adaptador en paralelo. Recibe la misma entrada que el bloque feed-forward, y su salida, multiplicada por s, se suma a la del bloque antes de la suma residual y la normalización de capa" loading="lazy">

En el código esto obliga a reescribir el módulo de salida de BERT, que recibe el estado oculto del bloque feed-forward y también `x`, la entrada del bloque:

```python
class ParallelFeedForward(nn.Module):
    def __init__(self, output, bottleneck, scale=4.0):
        super().__init__()
        self.output = output  # BERT's: dense, dropout, LayerNorm(h + x)
        d = output.dense.out_features
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.scale = scale

    def forward(self, intermediate, x):
        h = self.output.dropout(self.output.dense(intermediate))
        h = h + self.scale * self.up(F.gelu(self.down(x)))
        return self.output.LayerNorm(h + x)
```

Los dos caminos ya no dependen uno del otro, así que en un hardware capaz de recorrerlos a la vez el adaptador retrasa menos el cálculo. He et al. comprobaron que la forma paralela acierta al menos tanto como la secuencial, sobre todo junto al bloque feed-forward.

La constante $$s$$ es un hiperparámetro que hay que afinar. Ellos usaron $$s = 4$$ para resumir textos, la biblioteca de AdapterHub trae 4 por defecto y nosotros hacemos lo mismo.

## LoRA
{: id="lora"}

Los adaptadores le añaden cálculos al modelo. *LoRA*, la adaptación de rango bajo (*low-rank adaptation*), no deja ninguno cuando el entrenamiento termina<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. ICLR 2022.">9</a>]</sup>. Al álgebra lineal que hay detrás le dediqué [un artículo entero](/blog/2024/lora-algorithm-for-llms/); aquí cuento qué hace LoRA dentro de un Transformer.

Todo parte de una hipótesis sobre la propia actualización. El ajuste fino convierte una matriz de pesos $$W$$ en $$W + \Delta W$$. LoRA supone que $$\Delta W$$ es de rango bajo, es decir, que se puede escribir como el producto de una matriz alta y delgada por otra baja y ancha,

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A ,
$$

donde $$W$$ mide $$d_{\text{out}} \times d_{\text{in}}$$ y está congelada, $$B$$ mide $$d_{\text{out}} \times r$$, $$A$$ mide $$r \times d_{\text{in}}$$ y el rango $$r$$ es pequeño, por ejemplo 8. La constante $$\alpha / r$$ gradúa la actualización para que al cambiar $$r$$ no haya que volver a buscar la tasa de aprendizaje.

Una matriz de rango $$r$$ lleva primero cada entrada a un subespacio de $$r$$ dimensiones ($$A x$$) y después la saca de allí (al multiplicarla por $$B$$). En palabras corrientes, LoRA deja que el ajuste fino cambie la respuesta de la capa en un puñado de direcciones y en ninguna más. En una proyección de $$768 \times 768$$ la actualización completa tiene 589 824 números, y una de rango 8 se arregla con 12 288:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/lora-shapes-light.png" width="760" alt="LoRA dibujada a escala, con una proyección de 768×768 de bert-base. La W congelada tiene 589 824 números. La actualización ΔW = B A es igual de grande, pero sale de multiplicar una matriz B de 768×8 por una matriz A de 8×768, y solo se entrenan 12 288 números" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/lora-shapes-dark.png" width="760" alt="LoRA dibujada a escala, con una proyección de 768×768 de bert-base. La W congelada tiene 589 824 números. La actualización ΔW = B A es igual de grande, pero sale de multiplicar una matriz B de 768×8 por una matriz A de 8×768, y solo se entrenan 12 288 números" loading="lazy">

Igual que en los adaptadores, la inicialización se ocupa de que el comienzo sea inofensivo. $$A$$ es aleatoria y $$B$$ es cero, así que $$BA = 0$$ y el modelo arranca justo donde estaba el preentrenado. En el artículo $$A$$ sale de una gaussiana; el código de referencia de Microsoft y la biblioteca `peft` de Hugging Face usan la inicialización uniforme de Kaiming, igual que aquí:

```python
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if not self.merged:
            y = y + (x @ self.A.T @ self.B.T) * self.scale
        return y

    @torch.no_grad()
    def merge(self):
        self.base.weight += self.scale * self.B @ self.A
        self.merged = True
```

Fíjese en el orden de las operaciones en `forward`, primero `x @ A.T` y después `@ B.T`. La entrada se encoge hasta $$r$$ números antes de volver a crecer, y el costo añadido se queda en dos productos por matrices delgadas, sin que aparezca nunca uno completo de $$d \times d$$.

El artículo original aplicó LoRA a las proyecciones de consulta y de valor de la atención, y nosotros también:

```python
def add_lora(model, r=8, alpha=16, targets=("query", "value")):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        for name in targets:
            setattr(attention, name, LoRALinear(getattr(attention, name), r, alpha))
```

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-lora-light.png" width="760" alt="Una capa de BERT con LoRA en las proyecciones de consulta y de valor. Junto a cada matriz congelada va un camino de rango bajo, B A, con 12 288 parámetros frente a los 589 824 de la matriz" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-lora-dark.png" width="760" alt="Una capa de BERT con LoRA en las proyecciones de consulta y de valor. Junto a cada matriz congelada va un camino de rango bajo, B A, con 12 288 parámetros frente a los 589 824 de la matriz" loading="lazy">

Lo mejor de LoRA es el método `merge`. Terminado el entrenamiento, $$\frac{\alpha}{r} BA$$ es una matriz del mismo tamaño que $$W$$, así que se suma a $$W$$ una sola vez y el modelo vuelve a ser uno corriente, sin capas ni latencia de más.

En el experimento, esa suma cambió las salidas del clasificador en $$2{,}1 \times 10^{-6}$$ como mucho, un simple error de redondeo de la aritmética de 32 bits.

Según Hu et al., con GPT-3 175B LoRA dejó 10 000 veces menos parámetros que entrenar y necesitó 3 veces menos memoria de GPU, 350 GB en lugar de 1,2 TB. El checkpoint de una tarea pasó de 350 GB a 35 MB.

### ¿De verdad es de rango bajo?
{: id="is-the-update-really-low-rank"}

La hipótesis de LoRA se puede comprobar. En el experimento, después del ajuste fino completo de BERT, tomé el cambio de cada matriz de consulta y de valor, $$\Delta W = W_{\text{ajustada}} - W_{\text{preentrenada}}$$, y calculé sus valores singulares. La parte de $$\|\Delta W\|^2$$ que recogen las $$k$$ primeras direcciones singulares dice hasta qué punto una matriz de rango $$k$$ podría aproximar la actualización:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/spectrum-light.png" width="760" alt="Cuánto de la actualización recogen las primeras direcciones singulares. Proporción acumulada de los cuadrados de los valores singulares en las actualizaciones del ajuste fino completo, para las matrices de consulta y de valor de las 12 capas; las 8 primeras direcciones reúnen una mediana del 37%, frente al 4% de una matriz aleatoria" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/spectrum-dark.png" width="760" alt="Cuánto de la actualización recogen las primeras direcciones singulares. Proporción acumulada de los cuadrados de los valores singulares en las actualizaciones del ajuste fino completo, para las matrices de consulta y de valor de las 12 capas; las 8 primeras direcciones reúnen una mediana del 37%, frente al 4% de una matriz aleatoria" loading="lazy">

La actualización tiene muy poco de aleatoria. Sus 8 primeras direcciones reúnen una mediana del 37%, y las de una matriz aleatoria del mismo tamaño, del 4%. Pero tampoco es de rango bajo, porque para llegar al 90% hace falta una mediana de 193 direcciones (entre 28 y 228, según la matriz), frente a las 392 del ruido.

Biderman et al. vieron lo mismo a una escala mucho mayor. El ajuste completo de Llama-2-7B produjo cambios de un rango entre 10 y 100 veces mayor que el que suele usarse en LoRA.

<p class="takeaway" markdown="1">El ajuste fino completo reparte su cambio entre muchas direcciones, y LoRA funciona de todos modos. A la tarea le basta con un cambio de rango 8, y más abajo, en el experimento, se ve a qué distancia se queda del ajuste completo.</p>

### QLoRA
{: id="qlora"}

QLoRA mantiene los adaptadores de LoRA en 16 bits y guarda en 4 el modelo base congelado<sup class="cite">[<a href="#ref-2" id="cite-10" data-ref="2" aria-label="Referencia 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>. Los pesos de la base se leen y nunca se actualizan, así que el error de cuantización entra en el cálculo hacia delante, pero al optimizador no llega.

Se apoya en tres ideas. *NF4* es un formato de 4 bits con los niveles colocados en los cuantiles de una distribución normal, que es más o menos como se reparten los pesos entrenados. La *doble cuantización* cuantiza también las constantes de escala y ahorra unos 0,37 bits por parámetro. Y los *optimizadores paginados* aprovechan la memoria unificada de NVIDIA para mudar el estado del optimizador a la CPU cuando un pico dejaría a la GPU sin memoria.

Los autores vieron también que, para igualar al ajuste fino completo, «hace falta LoRA en todas las capas lineales de los bloques del Transformer», mientras que el rango $$r$$ importaba poco.

## (IA)³ multiplica en lugar de sumar
{: id="ia-rescaling-instead-of-adding"}

Lo más pequeño que se le puede añadir a un modelo para que cambie de conducta es una multiplicación. (IA)³, de «Infused Adapter by Inhibiting and Amplifying Inner Activations», aprende tres vectores por capa y multiplica por ellos, elemento a elemento, las claves, los valores y las activaciones internas del bloque feed-forward<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Referencia 10: Liu, H., et al. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. NeurIPS.">10</a>]</sup>:

$$
\text{softmax}\!\left(\frac{Q \, (l_k \odot K)^\top}{\sqrt{d_k}}\right) (l_v \odot V), \qquad (l_{ff} \odot \gamma(W_1 x)) \, W_2 .
$$

Los vectores empiezan llenos de unos, y multiplicar por uno no cambia nada. Al entrenar, cada número sube de uno y amplifica un rasgo, o baja de uno y lo inhibe.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-ia3-light.png" width="760" alt="Una capa de BERT con los tres vectores de (IA)³. Las salidas de W_k y W_v y las activaciones que siguen a GELU se multiplican, elemento a elemento, por los vectores aprendidos l_k, l_v y l_ff, que empiezan en uno; son 55 296 parámetros" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-ia3-dark.png" width="760" alt="Una capa de BERT con los tres vectores de (IA)³. Las salidas de W_k y W_v y las activaciones que siguen a GELU se multiplican, elemento a elemento, por los vectores aprendidos l_k, l_v y l_ff, que empiezan en uno; son 55 296 parámetros" loading="lazy">

```python
class Rescale(nn.Module):
    def __init__(self, module, size):
        super().__init__()
        self.module = module
        self.scale = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return self.module(x) * self.scale


def add_ia3(model):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        attention.key = Rescale(attention.key, attention.key.out_features)  # l_k
        attention.value = Rescale(attention.value, attention.value.out_features)  # l_v
        hidden = layer.intermediate.dense.out_features
        layer.intermediate = Rescale(layer.intermediate, hidden)  # l_ff, after GELU
```

En bert-base son $$768 + 768 + 3072 = 4608$$ números por capa y 55 296 en total, cerca del 0,05% del modelo. Como en LoRA, al terminar el entrenamiento los vectores se pueden incorporar a los pesos, porque $$l \odot (W x) = (l \odot W) x$$.

## BitFit entrena los términos de sesgo
{: id="bitfit-train-the-biases"}

BitFit no añade nada. Entrena una parte de lo que ya había, los vectores de sesgo de cada capa lineal y de cada normalización de capa<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Referencia 11: Ben Zaken, E., Ravfogel, S., &amp; Goldberg, Y. (2022). BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models. ACL.">11</a>]</sup>. Un término de sesgo desplaza la salida de la capa en el mismo vector para todos los tokens, de modo que BitFit puede mover las representaciones, pero no cambiar la manera en que la capa mezcla sus entradas.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-bitfit-light.png" width="760" alt="Una capa de BERT en la que solo se entrenan los términos de sesgo. Son los de las capas lineales y las normalizaciones de capa, 101 376 parámetros en el codificador de bert-base" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-bitfit-dark.png" width="760" alt="Una capa de BERT en la que solo se entrenan los términos de sesgo. Son los de las capas lineales y las normalizaciones de capa, 101 376 parámetros en el codificador de bert-base" loading="lazy">

```python
def bitfit(model):
    for name, p in model.bert.named_parameters():
        if name.endswith("bias"):
            p.requires_grad = True
```

En el codificador de bert-base hay 101 376 de estos términos, y otros 768 en la normalización de los embeddings. No llegan al 0,1% del modelo.

## Ajustar el prompt o el prefijo
{: id="prompt-tuning-and-prefix-tuning"}

Los métodos anteriores cambian lo que una capa calcula. Los dos que siguen cambian lo que ve.

El *ajuste del prompt* (prompt tuning) pone delante de la entrada unos vectores aprendidos<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Referencia 12: Lester, B., Al-Rfou, R., &amp; Constant, N. (2021). The power of scale for parameter-efficient prompt tuning. EMNLP.">12</a>]</sup>. Un prompt de texto es una fila de embeddings sacados de una tabla. En un prompt blando (soft prompt) los embeddings son parámetros, y el optimizador puede colocarlos en cualquier punto del espacio, aunque allí no viva ninguna palabra.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-prompt-light.png" width="760" alt="La entrada de la primera capa de BERT con 20 embeddings aprendidos detrás de [CLS]. Todas las capas que vienen después los procesan como a los embeddings de los tokens de verdad" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-prompt-dark.png" width="760" alt="La entrada de la primera capa de BERT con 20 embeddings aprendidos detrás de [CLS]. Todas las capas que vienen después los procesan como a los embeddings de los tokens de verdad" loading="lazy">

```python
class SoftPrompt(nn.Module):
    def __init__(self, model, length=20):
        super().__init__()
        self.model = model
        vocabulary = model.get_input_embeddings().weight
        # begin from the embeddings of real words
        start = torch.randint(1000, vocabulary.shape[0], (length,))
        self.prompt = nn.Parameter(vocabulary[start].detach().clone())

    def forward(self, input_ids, attention_mask, labels=None):
        embeds = self.model.get_input_embeddings()(input_ids)
        prompt = self.prompt.expand(input_ids.shape[0], -1, -1)
        embeds = torch.cat([embeds[:, :1], prompt, embeds[:, 1:]], dim=1)
        mask = torch.cat([attention_mask[:, :1].expand(-1, prompt.shape[1]), attention_mask], dim=1)
        return self.model(inputs_embeds=embeds, attention_mask=mask, labels=labels)
```

El prompt va detrás de `[CLS]` porque BERT clasifica desde la primera posición. Veinte vectores de 768 números son 15 360 parámetros, de lejos la cifra más baja de todos los métodos, y se nota en el resultado. En el experimento de más abajo el ajuste del prompt se quedó en un 85,5% de aciertos en promedio, y la cabeza de clasificación, entrenada a solas, ya llega al 85,9%.

Lester et al. habían visto lo mismo a una escala mucho mayor, con modelos T5 de hasta 11 mil millones de parámetros. En los pequeños, el ajuste del prompt iba por detrás del ajuste completo, y solo lo alcanzaba cuando el modelo pasaba de unos pocos miles de millones.

El *ajuste del prefijo* (prefix tuning) les da más alcance a los vectores aprendidos<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Referencia 13: Li, X. L., &amp; Liang, P. (2021). Prefix-tuning: optimizing continuous prompts for generation. ACL-IJCNLP.">13</a>]</sup>. En vez de embeddings de entrada, aprende claves y valores para cada capa, y la atención de cada una ve $$p$$ pares de más, como si a esa altura la entrada llevara delante $$p$$ tokens invisibles:

$$
\text{cabeza} = \text{softmax}\!\left(\frac{Q \, [P_k ; K]^\top}{\sqrt{d_k}}\right) [P_v ; V] ,
$$

donde $$[\,\cdot\,;\,\cdot\,]$$ coloca las filas aprendidas $$P_k, P_v$$ delante de las claves y los valores reales. Las consultas siguen saliendo solo de los tokens de verdad.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/map-prefix-light.png" width="760" alt="Una capa de BERT cuya atención ve además 20 claves y 20 valores aprendidos. Son parámetros libres de la propia capa, como si delante de la entrada hubiera 20 tokens invisibles" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/map-prefix-dark.png" width="760" alt="Una capa de BERT cuya atención ve además 20 claves y 20 valores aprendidos. Son parámetros libres de la propia capa, como si delante de la entrada hubiera 20 tokens invisibles" loading="lazy">

Aquí hay que tocar la atención misma, y las versiones recientes de `transformers` dejan registrar una función de atención propia con el nombre que uno quiera. Todo el ajuste del prefijo cabe en una función así, que pone el prefijo de la capa delante de sus claves y valores y después llama a la implementación estándar:

```python
def prefix_attention(module, query, key, value, attention_mask, **kwargs):
    batch = key.shape[0]
    # (batch, heads, length, head_dim), in the precision of the keys
    prefix_k = module.prefix_key.expand(batch, -1, -1, -1).to(key.dtype)
    prefix_v = module.prefix_value.expand(batch, -1, -1, -1).to(value.dtype)
    key = torch.cat([prefix_k, key], dim=2)
    value = torch.cat([prefix_v, value], dim=2)
    # the mask is boolean, True where attention is allowed: the prefix is always visible
    if attention_mask is not None:
        visible = attention_mask.new_ones(*attention_mask.shape[:-1], prefix_k.shape[2])
        attention_mask = torch.cat([visible, attention_mask], dim=-1)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("prefix", prefix_attention)
AttentionMaskInterface.register("prefix", sdpa_mask)


def add_prefix(model, length=20):
    model.set_attn_implementation("prefix")
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        shape = (1, attention.num_attention_heads, length, attention.attention_head_size)
        attention.prefix_key = nn.Parameter(torch.randn(shape) * 0.02)
        attention.prefix_value = nn.Parameter(torch.randn(shape) * 0.02)
```

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Una función de atención propia necesita también una regla para construir la máscara de relleno, registrada con `AttentionMaskInterface` como en el código de arriba. Si falta, el modelo trabaja sin máscara y no avisa.
</div>

Li y Liang no entrenaban el prefijo directamente, porque optimizar los vectores en bruto resultaba inestable. Lo sacaban de un pequeño MLP, que se tira al terminar el entrenamiento, y se quedaban solo con el prefijo.

## Compacter y los productos de Kronecker
{: id="compacter-adapters-built-from-kronecker-products"}

Compacter encoge todavía más las dos matrices del adaptador<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Referencia 14: Karimi Mahabadi, R., Henderson, J., &amp; Ruder, S. (2021). Compacter: efficient low-rank hypercomplex adapter layers. NeurIPS.">14</a>]</sup>. Construye cada una como una suma de *productos de Kronecker*. El producto de Kronecker $$A \otimes B$$ de una matriz de $$m \times n$$ por otra de $$p \times q$$ es una matriz de $$mp \times nq$$ hecha de bloques, y en el bloque $$(i, j)$$ está $$B$$ multiplicada por el elemento $$a_{ij}$$.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/kronecker-light.png" width="760" alt="El producto de Kronecker de una matriz A de 2×2 y una matriz B de 3×4 y rango uno. El resultado mide 6×8 y tiene cuatro bloques, cada uno una copia de B multiplicada por un elemento de A" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/kronecker-dark.png" width="760" alt="El producto de Kronecker de una matriz A de 2×2 y una matriz B de 3×4 y rango uno. El resultado mide 6×8 y tiene cuatro bloques, cada uno una copia de B multiplicada por un elemento de A" loading="lazy">

Compacter escribe cada matriz del adaptador como

$$
W = \sum_{i=1}^{n} A_i \otimes B_i ,
$$

y la mantiene pequeña con dos trucos. Las matrices $$A_i$$, de $$n \times n$$, son las mismas en todos los adaptadores del modelo y recogen lo que las capas tienen en común. Y cada $$B_i$$ es de rango uno, $$B_i = s_i t_i^\top$$, de manera que solo cuesta lo que miden dos vectores.

Con $$n = 4$$, la proyección de bajada de un adaptador de 48 unidades en bert-base necesita 816 números en vez de 36 864. En T5-base, según el artículo, Compacter iguala en GLUE al ajuste fino completo con el 0,073% de los parámetros, o con el 0,047% en el caso de Compacter++, que conserva solo el adaptador de detrás del bloque feed-forward.

```python
class PHMLinear(nn.Module):
    def __init__(self, shared, d_in, d_out, zero=False):
        super().__init__()
        n = shared.shape[0]
        self.shared = shared  # (n, n, n): A_1 ... A_n, the same tensor in every layer
        if zero:
            self.s = nn.Parameter(torch.zeros(n, d_out // n, 1))
        else:
            self.s = nn.Parameter(torch.randn(n, d_out // n, 1) * 0.1)
        self.t = nn.Parameter(torch.randn(n, 1, d_in // n) * 0.1)
        self.bias = nn.Parameter(torch.zeros(d_out))

    def weight(self):
        B = self.s @ self.t  # (n, d_out / n, d_in / n), each of rank one
        return sum(torch.kron(self.shared[i], B[i]) for i in range(len(B)))

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)
```

El adaptador en sí no cambia, salvo que sus dos capas `nn.Linear` pasan a ser `PHMLinear`. En la que sube, los $$s_i$$ empiezan en cero, y así el adaptador vuelve a arrancar como la identidad.

## La misma tarea de diez maneras
{: id="the-same-task-ten-ways"}

Así quedan los métodos en SST-2, junto al número de parámetros que entrena cada uno además de la cabeza de clasificación:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/es/results-light.png" width="760" alt="Aciertos en la validación de SST-2 y número de parámetros entrenados. El ajuste fino completo llega al 91,4%; LoRA, con 294 912 parámetros, al 90,9%; los adaptadores secuenciales, al 90,9%; los paralelos, al 90,8%; BitFit, al 90,2%; Compacter, al 90,0%; (IA)³, al 89,6%; el ajuste del prefijo, al 88,3%; la cabeza sola, al 85,9%; el ajuste del prompt, al 85,5%" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/es/results-dark.png" width="760" alt="Aciertos en la validación de SST-2 y número de parámetros entrenados. El ajuste fino completo llega al 91,4%; LoRA, con 294 912 parámetros, al 90,9%; los adaptadores secuenciales, al 90,9%; los paralelos, al 90,8%; BitFit, al 90,2%; Compacter, al 90,0%; (IA)³, al 89,6%; el ajuste del prefijo, al 88,3%; la cabeza sola, al 85,9%; el ajuste del prompt, al 85,5%" loading="lazy">

| método | entrena además de la cabeza | aciertos, % (3 semillas) | tiempo por entrenamiento | pico de memoria de GPU |
|---|---|---|---|---|
| ajuste fino completo | todos, 109 millones | 91,4 (91,2–91,9) | 97 s | 2,28 GiB |
| LoRA, q y v, r = 8 | 294 912 (0,27%) | 90,9 (90,3–91,5) | 48 s | 1,26 GiB |
| adaptadores secuenciales | 2 379 264 (2,13%) | 90,9 (90,5–91,3) | 50 s | 1,28 GiB |
| adaptadores en paralelo | 1 189 632 (1,07%) | 90,8 (90,6–90,9) | 45 s | 1,19 GiB |
| BitFit | 102 144 (0,09%) | 90,2 (89,8–90,5) | 44 s | 1,20 GiB |
| Compacter | 58 816 (0,05%) | 90,0 (89,2–90,5) | 110 s | 1,25 GiB |
| (IA)³ | 55 296 (0,05%) | 89,6 (89,1–90,4) | 55 s | 1,44 GiB |
| ajuste del prefijo | 368 640 (0,34%) | 88,3 (87,7–88,8) | 44 s | 1,22 GiB |
| solo la cabeza | nada | 85,9 (84,7–86,7) | 22 s | 0,53 GiB |
| ajuste del prompt | 15 360 (0,01%) | 85,5 (84,7–86,0) | 60 s | 1,35 GiB |

<p class="takeaway" markdown="1">Tres métodos se quedan a cosa de medio punto del ajuste fino completo: LoRA, con el 0,27% de los parámetros del modelo, y los adaptadores en sus dos disposiciones, que necesitan entre el 1 y el 2%.</p>

BitFit, Compacter y (IA)³, con menos de una milésima parte cada uno, pierden entre uno y dos puntos. El ajuste del prefijo pierde tres. El del prompt no aprendió nada que la cabeza sola no supiera ya, y con un modelo tan pequeño eso era lo que cabía esperar después de leer a Lester et al.

En la columna de memoria el ahorro es menor que en el gráfico del principio, porque bert-base es pequeño. Con 110 millones de parámetros, las activaciones de un lote ocupan más o menos lo mismo que el estado del optimizador, y las activaciones siguen ahí.

Aun así, todos los métodos recortaron el pico de memoria del ajuste completo entre un tercio y la mitad, y la mayoría tardó también la mitad. Compacter, en cambio, tardó más que nadie, porque en cada paso reconstruye sus matrices con productos de Kronecker, un trabajo que los demás se ahorran.

Conviene no fiarse demasiado del orden de la tabla. Son un modelo, una tarea y tres semillas, con tasas de aprendizaje sacadas de los artículos y sin afinar para cada método, y los intervalos de los cuatro primeros se solapan casi todos. Lo que la tabla enseña de manera fiable es cómo se cambia ahorro por aciertos; para nombrar un ganador no alcanza.

## En la práctica
{: id="in-practice"}

En producción nadie escribe estos módulos a mano. La biblioteca [`peft`](https://huggingface.co/docs/peft) de Hugging Face reúne la mayoría detrás de una misma interfaz:

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
config = LoraConfig(
    r=8, lora_alpha=16, target_modules=["query", "value"], lora_dropout=0.1, task_type="SEQ_CLS"
)
model = get_peft_model(model, config)
model.print_trainable_parameters()
# ... train as usual, then:
model = model.merge_and_unload()  # LoRA folded into the weights; an ordinary model again
```

La biblioteca [`adapters`](https://docs.adapterhub.ml) de AdapterHub, que sustituyó a la vieja `adapter-transformers`, hace lo mismo con los adaptadores de cuello de botella, el ajuste del prefijo, Compacter y sus combinaciones:

```python
from adapters import AutoAdapterModel

model = AutoAdapterModel.from_pretrained("bert-base-uncased")
# "seq_bn": one adapter per layer; "double_seq_bn": Houlsby's two; also "par_bn", "compacter", ...
model.add_adapter("sst2", config="seq_bn")
model.add_classification_head("sst2", num_labels=2)
model.train_adapter("sst2")  # freezes everything but the adapter and the head
# ... train, then keep only the adapter:
model.save_adapter("./sst2_adapter", "sst2")
```

Antes de empezar conviene saber algunas cosas:

- *Dónde poner LoRA.* El artículo original adaptaba las proyecciones de consulta y de valor. El de QLoRA mostró que para alcanzar al ajuste fino completo hay que adaptar todas las capas lineales de los bloques, y para eso `peft` acepta `target_modules="all-linear"`.
- *Qué no aprende LoRA.* Dan Biderman y sus colegas la compararon con el ajuste completo de Llama-2-7B en código y matemáticas. Con los rangos bajos de costumbre, LoRA aprendió menos del campo nuevo y olvidó menos del viejo, y el ajuste completo cambió los pesos con «un rango entre 10 y 100 veces mayor que el de las configuraciones típicas de LoRA»<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Referencia 15: Biderman, D., et al. (2024). LoRA learns less and forgets less. TMLR.">15</a>]</sup>. Para enseñar a un modelo a seguir instrucciones en una tarea estrecha, el trato suele convenir; para enseñarle una disciplina nueva prolongando el preentrenamiento, quizá no.
- *Muchos adaptadores para un modelo.* Como los adaptadores son pequeños y la base es común, un servidor puede tener muchos cargados a la vez y aplicar uno distinto a cada solicitud. S-LoRA sirve miles de adaptadores LoRA en una sola GPU<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Referencia 16: Sheng, Y., et al. (2023). S-LoRA: serving thousands of concurrent LoRA adapters. MLSys 2024.">16</a>]</sup>, y [vLLM](https://docs.vllm.ai/en/latest/features/lora.html) los aplica solicitud por solicitud.

## Fuentes
{: id="references"}

1. {:#ref-1} Aghajanyan, A., Zettlemoyer, L., & Gupta, S. (2021). [Intrinsic dimensionality explains the effectiveness of language model fine-tuning](https://arxiv.org/abs/2012.13255). *ACL-IJCNLP*. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). *NeurIPS*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020). [ZeRO: memory optimizations toward training trillion parameter models](https://arxiv.org/abs/1910.02054). *SC20*. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., & Neubig, G. (2022). [Towards a unified view of parameter-efficient transfer learning](https://arxiv.org/abs/2110.04366). *ICLR*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv:2303.15647. <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Socher, R., et al. (2013). [Recursive deep models for semantic compositionality over a sentiment treebank](https://aclanthology.org/D13-1170/). *EMNLP*. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Houlsby, N., et al. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). *ICML*. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., & Gurevych, I. (2021). [AdapterFusion: non-destructive task composition for transfer learning](https://arxiv.org/abs/2005.00247). *EACL*. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Hu, E. J., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Liu, H., et al. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). *NeurIPS*. <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Ben Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). *ACL*. <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). *EMNLP*. <a class="ref-back" href="#cite-13" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). *ACL-IJCNLP*. <a class="ref-back" href="#cite-14" aria-label="Volver al texto">&#8617;</a>
14. {:#ref-14} Karimi Mahabadi, R., Henderson, J., & Ruder, S. (2021). [Compacter: efficient low-rank hypercomplex adapter layers](https://arxiv.org/abs/2106.04647). *NeurIPS*. <a class="ref-back" href="#cite-15" aria-label="Volver al texto">&#8617;</a>
15. {:#ref-15} Biderman, D., et al. (2024). [LoRA learns less and forgets less](https://arxiv.org/abs/2405.09673). *TMLR*. <a class="ref-back" href="#cite-16" aria-label="Volver al texto">&#8617;</a>
16. {:#ref-16} Sheng, Y., et al. (2023). [S-LoRA: serving thousands of concurrent LoRA adapters](https://arxiv.org/abs/2311.03285). *MLSys 2024*. <a class="ref-back" href="#cite-17" aria-label="Volver al texto">&#8617;</a>
17. {:#ref-17} Bibliotecas: [Hugging Face peft](https://huggingface.co/docs/peft), [AdapterHub adapters](https://docs.adapterhub.ml), [vLLM LoRA adapters](https://docs.vllm.ai/en/latest/features/lora.html).
{: .tfs-refs}

El experimento, con todos los métodos de este artículo, y las figuras están en [articles/adapters](https://github.com/mlsamurai/articles/tree/main/adapters).

{% endraw %}
