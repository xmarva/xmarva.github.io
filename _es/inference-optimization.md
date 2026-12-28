---
layout: post
lang: es
permalink: /es/blog/2025/inference-optimization/
title: "En qué se van el tiempo y la memoria cuando un LLM escribe"
date: 2025-05-07 10:00:00
last_updated: 2026-11-02
description: "Por qué al generar texto manda la memoria, con medidas en una GPU gratuita, y qué hacen vLLM y otros motores con la caché KV, los lotes y la cuantización"
tags: [machine-learning, transformers, production, optimization, high-load]
categories: [system-design, machine-learning]
featured: true
pin_order: 2
thumbnail: /assets/posts/inference-optimization/es/cover.png
og_image: https://modelsofmind.com/assets/posts/inference-optimization/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">En pocas palabras</p>

Al generar texto, el límite lo pone la memoria mucho antes que la aritmética. Cada paso de decodificación lee todos los pesos para producir un token por secuencia, de modo que con una sola secuencia las unidades de cálculo de la GPU están casi paradas.

Decodificar muchas secuencias en el mismo paso cuesta poco más que decodificar una. En una T4 gratuita, el paso tardó 15 ms con una secuencia y 20 ms con 64.

Casi toda la maquinaria de un motor de inferencia existe para formar lotes así, desde la caché KV paginada, en la que caben más conversaciones, hasta la cuantización, que lee menos bytes y deja memoria para la caché. La misma física asoma en la lista de precios de Anthropic, donde un token de salida cuesta cinco veces lo que uno de entrada.

<div class="stats">
<div class="stat"><span class="stat-value">0,3%</span><span class="stat-label">de la aritmética de la T4 en uso al generar para un solo usuario, mientras nvidia-smi marcaba 100%</span></div>
<div class="stat"><span class="stat-value">+30%</span><span class="stat-label">de tiempo por paso de decodificación con 64 secuencias en vez de una, en una T4</span></div>
<div class="stat"><span class="stat-value">320 KiB</span><span class="stat-label">de caché KV por cada token de cada conversación con Llama 3.1 70B</span></div>
</div>
</aside>

Abra la lista de precios de la API de un modelo grande y compare dos columnas. En [la de Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), un token de salida cuesta cinco veces lo que uno de entrada, y así con todos los modelos de la lista.

Un token de entrada que el proveedor ya ha visto, un acierto de la caché, cuesta la décima parte de uno nuevo, o menos. El departamento de marketing tiene poco que ver con estas proporciones.

Son la física de una GPU que ejecuta un Transformer, trasladada a la factura. Leer un prompt es barato, escribir una respuesta es caro, y recordar una conversación ocupa una memoria que alguien tiene que pagar.

La misma física se puede observar desde el otro lado. Tomé un modelo de mil quinientos millones de parámetros, [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), lo puse en la GPU T4 que Kaggle da gratis a todo el mundo y le pedí que generara texto para un usuario. `nvidia-smi` informó de que la GPU estaba ocupada al 100%.

La GPU hizo el 0,3% de la aritmética para la que está construida. Entonces le di 1024 usuarios a la vez. `nvidia-smi` siguió diciendo 100%, y esta vez la GPU hizo cien veces más trabajo.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/utilization-light.png" width="760" alt="Estar ocupada y trabajar son cosas distintas. nvidia-smi da la T4 por ocupada al 100% tanto si decodifica una secuencia como si decodifica 1024 a la vez; la aritmética que hace de verdad es el 0,3% de los 65 TFLOPS de la T4 con una secuencia y el 32% con 1024" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/utilization-dark.png" width="760" alt="Estar ocupada y trabajar son cosas distintas. nvidia-smi da la T4 por ocupada al 100% tanto si decodifica una secuencia como si decodifica 1024 a la vez; la aritmética que hace de verdad es el 0,3% de los 65 TFLOPS de la T4 con una secuencia y el 32% con 1024" loading="lazy">

De la distancia entre esas dos pruebas vive toda la optimización de la inferencia. Iremos por orden: qué hace una solicitud en la GPU, por qué al generar texto manda la memoria, adónde va esa memoria y qué hacen con cada parte los motores de inferencia, como [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang) y [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM).

Después vendrá lo que rodea al motor, es decir, la transmisión de la respuesta, las colas, el escalado y los números que hay que vigilar. Todas las medidas salen de [un solo script](https://github.com/mlsamurai/articles/tree/main/inference_optimization/experiment.py) que se ejecuta en esa misma GPU gratuita, y las figuras las dibuja a partir de sus resultados un [código](https://github.com/mlsamurai/articles/tree/main/inference_optimization/figures.py) que usted también puede poner en marcha.

## Las dos fases de una solicitud
{: id="two-phases-of-one-request"}

Una solicitud empieza con un prompt. El motor lo convierte en tokens y pasa el modelo por todos ellos de una sola vez. Es la fase de *prefill*, la lectura del prompt. Cada capa calcula en paralelo las claves y los valores de todos los tokens, y de la última posición salen las probabilidades del primer token nuevo.

Luego viene la *decodificación*. El modelo toma el token que acaba de producir, hace otra pasada y obtiene el siguiente. Sale un token por pasada, y cada pasada espera a la anterior, hasta que llega el token de fin de secuencia o se alcanza el límite de longitud.

En el código las dos fases son la misma llamada, `model(...)`. En el hardware no se parecen en nada. Esta es una solicitud en la T4, dibujada a escala, con un prompt de 1024 tokens y una respuesta de 64.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/phases-light.png" width="760" alt="Una solicitud en una T4, dibujada a escala. Leer el prompt de 1024 tokens tarda 275 ms y da el primer token; cada uno de los otros 63 cuesta un paso de decodificación de 37 ms, y en total son 2,6 s" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/phases-dark.png" width="760" alt="Una solicitud en una T4, dibujada a escala. Leer el prompt de 1024 tokens tarda 275 ms y da el primer token; cada uno de los otros 63 cuesta un paso de decodificación de 37 ms, y en total son 2,6 s" loading="lazy">

Leer el prompt llevó 275 ms, unos 3700 tokens por segundo. Cada token de la respuesta llevó 37 ms, 27 tokens por segundo.

<p class="takeaway" markdown="1">La respuesta es dieciséis veces más corta que el prompt y tardó ocho veces más.</p>

La rapidez que nota el usuario se describe con dos números, uno por fase:

- *Tiempo hasta el primer token (TTFT)*, lo que se espera antes de ver algo. Es el tiempo en la cola más el prefill, y por eso crece con el prompt.
- *Tiempo por token de salida (TPOT)*, también llamado latencia entre tokens, el ritmo al que sale el texto a partir de ahí. Equivale a un paso de decodificación.

El tercer número describe el servicio en su conjunto. Es el *caudal*, los tokens por segundo de todas las solicitudes sumadas.

El artículo de [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf) añade un cuarto, más cercano a lo que quiere un negocio, el *goodput* o caudal útil. Es el ritmo de solicitudes que una GPU puede atender mientras cumple, digamos, con el 90% de ellas los objetivos de TTFT y TPOT. Un servidor puede subir su caudal a costa de hacer esperar a todo el mundo; el goodput no se lo consiente.

La lista de precios se lee ahora de otra manera. Un token de entrada pasa por el prefill en compañía de miles.

Un token de salida se lleva una pasada entera para él solo. La sección siguiente cuenta por qué sale tan cara esa pasada.

## Por qué es lenta la decodificación
{: id="why-decoding-is-slow-the-memory-wall"}

Una GPU tiene dos recursos que aquí importan. Hace aritmética, que se mide en operaciones de coma flotante por segundo, y mueve datos entre la memoria y las unidades de cálculo, lo que se mide en bytes por segundo. Según las hojas de especificaciones:

| GPU | cálculo tensorial en 16 bits | ancho de banda de la memoria | FLOP por byte para no parar |
|---|---|---|---|
| [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) | 65 TFLOPS | 320 GB/s | 203 |
| [A100 80GB SXM](https://www.nvidia.com/en-us/data-center/a100/) | 312 TFLOPS | 2039 GB/s | 153 |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | 989 TFLOPS | 3350 GB/s | 295 |

Las páginas de la A100 y la H100 anuncian 624 y 1979 TFLOPS. Esas cifras suponen una dispersión estructurada que un modelo denso no aprovecha; sin ella el rendimiento es la mitad.

La última columna es el cociente de las otras dos, el *ridge point* o cumbrera. Un kernel (una función que ejecuta la GPU) que haga por byte leído menos operaciones que esa cifra se queda esperando a la memoria, por muchos TFLOPS que tenga la GPU. Si hace más, espera a la aritmética.

Hagamos ahora la cuenta de un paso de decodificación. Una matriz de pesos $$W$$ de tamaño $$d_{\text{out}} \times d_{\text{in}}$$ se aplica a $$B$$ vectores de tokens, uno por cada secuencia del lote. Cada número de la salida necesita $$d_{\text{in}}$$ multiplicaciones y otras tantas sumas. El paso hace, en total, $$2 B d_{\text{in}} d_{\text{out}}$$ operaciones.

Para hacerlas, la GPU lee la matriz de la memoria una vez, y eso son $$2 d_{\text{in}} d_{\text{out}}$$ bytes con precisión de 16 bits. Las entradas y las salidas son $$B$$ vectores cortos, poca cosa al lado de la matriz. La *intensidad aritmética*, o número de operaciones por byte, es

$$
I = \frac{2 B \, d_{\text{in}} d_{\text{out}}}{2 \, d_{\text{in}} d_{\text{out}}} = B .
$$

Con una secuencia, una operación por byte. La H100 necesita 295 para tener ocupados sus núcleos tensoriales, así que al decodificar una sola secuencia puede usar, como mucho, un tercio del uno por ciento de su aritmética.

El *modelo roofline*, el de la línea del tejado, junta los dos límites en una sola cota. Un paso que lee $$M$$ bytes y hace $$F$$ operaciones tarda al menos

$$
t \;\ge\; \max\left(\frac{M}{\text{ancho de banda}},\; \frac{F}{\text{pico}}\right).
$$

El primer término es el tiempo de leer los datos y el segundo, el de calcular con ellos. El mayor es el cuello de botella, y acelerar el otro no sirve de nada. Si se dibujan los FLOP/s alcanzables frente a la intensidad, la cota es una pendiente que se vuelve horizontal en la cumbrera:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/roofline-light.png" width="760" alt="El roofline de la T4, la A100 y la H100. Los TFLOP/s alcanzables suben con los FLOP por byte hasta las cumbreras, en 203, 153 y 295, y de ahí en adelante quedan planos; decodificar una secuencia cae en 1 FLOP por byte. Las medidas de la T4 siguen la pendiente por debajo de la línea de las especificaciones y se estabilizan cerca de los 22 TFLOP/s" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/roofline-dark.png" width="760" alt="El roofline de la T4, la A100 y la H100. Los TFLOP/s alcanzables suben con los FLOP por byte hasta las cumbreras, en 203, 153 y 295, y de ahí en adelante quedan planos; decodificar una secuencia cae en 1 FLOP por byte. Las medidas de la T4 siguen la pendiente por debajo de la línea de las especificaciones y se estabilizan cerca de los 22 TFLOP/s" loading="lazy">

Los puntos son las medidas de la T4, con todas las matrices de pesos de Qwen2.5-1.5B aplicadas a un lote de 1 a 2048 tokens nuevos y grabadas como un grafo de CUDA, para que el tiempo recoja solo el trabajo de la GPU (enseguida vuelvo sobre esto).

Suben por la pendiente y se doblan como predice el roofline, aunque por debajo de la línea y antes de lo que anuncian las especificaciones, en torno a los 100 FLOP por byte. El ancho de banda de la memoria llegó como máximo a 224 GB/s, el 70% de los 320 de la hoja, y la aritmética, a 22 TFLOP/s, un tercio de 65.

Durante la prueba la T4 estuvo pegada a su límite de potencia de 70 W, y `nvidia-smi` mostraba el reloj más o menos entre 600 y 850 MHz. Las cifras de las especificaciones son techos; para planificar, use las medidas.

En tiempo por paso, la misma medición se ve así:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/decode-batch-light.png" width="760" alt="Un lote de 64 cuesta poco más que un lote de 1. Un paso de decodificación de Qwen2.5-1.5B en una T4 tarda 15 ms con una secuencia y 20 ms con 64, y después crece en proporción al lote hasta los 285 ms con 2048; los tokens por segundo suben de 67 a 7189. El mismo paso, ejecutado por transformers en modo eager, tarda 37 ms" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/decode-batch-dark.png" width="760" alt="Un lote de 64 cuesta poco más que un lote de 1. Un paso de decodificación de Qwen2.5-1.5B en una T4 tarda 15 ms con una secuencia y 20 ms con 64, y después crece en proporción al lote hasta los 285 ms con 2048; los tokens por segundo suben de 67 a 7189. El mismo paso, ejecutado por transformers en modo eager, tarda 37 ms" loading="lazy">

Con una secuencia el paso tardó 15 ms y con 64, 20 ms. Sesenta y tres usuarios más cuestan un 30% más de tiempo, porque lo caro, leer 3,1 GB de pesos, ocurre una vez por paso sea cual sea el lote.

A partir de unas 256 secuencias el límite pasa a ser el cómputo. El tiempo del paso crece en proporción al lote, y el caudal se estabiliza en unos 7000 tokens por segundo.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

En esto se resume servir modelos de lenguaje. Una sola secuencia deja sin usar casi toda la aritmética de la GPU, y la manera de aprovecharla es decodificar muchas en el mismo paso. Casi todo lo que sigue trata de hacer posibles los lotes grandes: que quepan en la memoria, que estén siempre llenos y que una solicitud no retenga a las demás.
</div>

De ese mismo hecho sale un techo que puede calcular antes de alquilar nada. Una secuencia no se decodifica más deprisa de lo que la GPU lee todos los pesos:

```python
def decode_ceiling(params, bytes_per_param, bandwidth):
    # every decoding step reads every weight once
    return bandwidth / (params * bytes_per_param)

print(f"{decode_ceiling(8.03e9, 2, 3.35e12):.0f} tokens/s")  # Llama 3.1 8B, bf16, one H100
```

<pre class="tfs-printed" markdown="0"><code>209 tokens/s</code></pre>

Los motores reales se quedan por debajo, porque la atención añade las lecturas de la caché KV y ningún kernel alcanza el ancho de banda de las especificaciones.

*Qué mide `nvidia-smi`.* Su GPU-Util es, en [palabras de NVIDIA](https://docs.nvidia.com/deploy/nvidia-smi/index.html), el «porcentaje de tiempo del último periodo de muestreo en el que uno o más kernels se estaban ejecutando en la GPU». Cuenta tiempo, y del trabajo no dice nada.

Un kernel que va leyendo pesos a todo el ancho de banda mientras los núcleos tensoriales esperan cuenta como 100%. En las mismas pruebas, otra columna de `nvidia-smi`, el uso de la memoria, que es la parte del tiempo en que se leía o se escribía en ella, andaba más cerca de la verdad, con un 100% para una secuencia y un 36% para 1024.

Para ver qué parte del chip trabaja, use las métricas de perfilado de [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html): `DCGM_FI_PROF_SM_ACTIVE`; `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`, «la fracción de ciclos en que el conducto tensorial (HMMA / IMMA) estuvo activo», y `DCGM_FI_PROF_DRAM_ACTIVE`.

*Lo que cuesta Python.* El mismo paso de decodificación, ejecutado por `transformers` a la manera habitual, en modo *eager*, tardó 37 ms en vez de 15. En la figura anterior es el punto rojo.

El modelo y los kernels son los mismos. La diferencia está en que Python lanza cientos de kernels pequeños uno tras otro, y con una sola secuencia la GPU termina cada uno antes de que llegue el siguiente.

Los motores de inferencia graban el paso de decodificación una vez, como un [grafo de CUDA](https://developer.nvidia.com/blog/cuda-graphs/), y lo reproducen entero con un solo lanzamiento; vLLM lo hace por defecto para varios tamaños de lote. En un modelo pequeño los lanzamientos pueden costar más que las cuentas.

## Lo que el modelo tiene que recordar
{: id="the-kv-cache-what-the-model-has-to-remember"}

Con la atención, un token nuevo mira a todos los anteriores, y para eso necesita las claves y los valores de todos ellos en cada capa. Una vez calculados ya no cambian, porque un modelo causal nunca deja que un token vea a los que vienen detrás, así que el motor los guarda.

Ese almacén es la *caché KV*. Sin ella, cada paso de decodificación tendría que procesar el texto entero desde el principio. Esta es la misma respuesta de 1024 tokens generada de las dos maneras:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/cache-light.png" width="760" alt="Sin la caché KV, cada token obliga a releer todo el texto. Tiempo por token al generar 1024 en una T4: con la caché es siempre el mismo y suma 38 s; sin ella crece sin parar y suma 160 s" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/cache-dark.png" width="760" alt="Sin la caché KV, cada token obliga a releer todo el texto. Tiempo por token al generar 1024 en una T4: con la caché es siempre el mismo y suma 38 s; sin ella crece sin parar y suma 160 s" loading="lazy">

Con la caché, todos los pasos cuestan los mismos 37 ms. Sin ella, el paso $$t$$ vuelve a procesar los $$t$$ tokens, y la respuesta tarda 160 segundos en vez de 38. La caché ahorra ese cómputo a cambio de memoria, y la memoria es lo que se acaba.

¿Cuánta memoria? Cada capa guarda un vector de clave y uno de valor por cada cabeza KV y por cada token:

$$
\text{bytes por token} = 2 \cdot L \cdot H_{kv} \cdot d_{\text{head}} \cdot b ,
$$

donde el 2 cuenta claves y valores, $$L$$ es el número de capas, $$H_{kv}$$, el de cabezas de clave y valor, $$d_{\text{head}}$$, el tamaño de una cabeza, y $$b$$, los bytes por número, 2 en bf16.

Para Llama 3.1 70B salen $$2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327\,680$$ bytes, 320 KiB por cada token de cada conversación. Una sola conversación que llene los 128K de contexto del modelo ocupa 40 GiB, media H100.

A la fórmula le basta con el `config.json` del modelo:

```python
import json
from huggingface_hub import hf_hub_download

def kv_bytes_per_token(config, bytes_per_value=2):
    layers = config["num_hidden_layers"]
    if "kv_lora_rank" in config:  # MLA: one compressed vector plus the key's positional part
        per_layer = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    else:
        heads = config["num_attention_heads"]
        kv_heads = config.get("num_key_value_heads", heads)
        head_dim = config.get("head_dim") or config["hidden_size"] // heads
        per_layer = 2 * kv_heads * head_dim
    return layers * per_layer * bytes_per_value

config = json.load(open(hf_hub_download("unsloth/Meta-Llama-3.1-70B", "config.json")))
print(kv_bytes_per_token(config) // 1024, "KiB")
```

<pre class="tfs-printed" markdown="0"><code>320 KiB</code></pre>

La misma función, aplicada a unos cuantos modelos conocidos:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/kv-per-token-light.png" width="760" alt="Lo que cuesta recordar un token. Caché KV por token en bfloat16, según la configuración de cada modelo: Llama 2 7B, 512 KiB; Mistral 7B v0.3, 128 KiB; Llama 3.1 8B, 128 KiB; Qwen2.5 7B, 56 KiB; Llama 3.1 70B, 320 KiB; DeepSeek-V3, 69 KiB, y sin MLA serían 4880 KiB" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/kv-per-token-dark.png" width="760" alt="Lo que cuesta recordar un token. Caché KV por token en bfloat16, según la configuración de cada modelo: Llama 2 7B, 512 KiB; Mistral 7B v0.3, 128 KiB; Llama 3.1 8B, 128 KiB; Qwen2.5 7B, 56 KiB; Llama 3.1 70B, 320 KiB; DeepSeek-V3, 69 KiB, y sin MLA serían 4880 KiB" loading="lazy">

Llama 2 7B y Llama 3.1 8B tienen el mismo tamaño oculto, y el primero gasta en caché cuatro veces lo que el segundo. Una fórmula que verá a menudo, $$2 \cdot L \cdot d_{\text{model}} \cdot b$$ bytes por token, acierta con el primero y con el segundo da un resultado cuatro veces mayor que el real. Los modelos más nuevos ya no le dan a cada cabeza de atención sus propias claves y sus propios valores:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/attention-variants-light.png" width="760" alt="Cuatro maneras de dar claves y valores a las cabezas de atención. En la atención multicabeza, cada cabeza de consulta tiene su propia cabeza de clave y valor; en la de consultas agrupadas, un grupo de cabezas de consulta comparte una; en la multiconsulta, todas comparten la misma; en la latente multicabeza, la caché guarda un vector latente pequeño por token, y de él se calculan las claves y los valores de todas las cabezas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/attention-variants-dark.png" width="760" alt="Cuatro maneras de dar claves y valores a las cabezas de atención. En la atención multicabeza, cada cabeza de consulta tiene su propia cabeza de clave y valor; en la de consultas agrupadas, un grupo de cabezas de consulta comparte una; en la multiconsulta, todas comparten la misma; en la latente multicabeza, la caché guarda un vector latente pequeño por token, y de él se calculan las claves y los valores de todas las cabezas" loading="lazy">

- *Atención multicabeza (MHA)*, el diseño original. Cada cabeza de consulta tiene su propia cabeza de clave y valor.
- *Atención multiconsulta (MQA)*, de [Shazeer, 2019](https://arxiv.org/abs/1911.02150). Todas las cabezas comparten una clave y un valor. La caché se reduce tantas veces como cabezas haya, y la calidad se resiente algo.
- *Atención de consultas agrupadas (GQA)*, de [Ainslie et al., 2023](https://arxiv.org/abs/2305.13245), el término medio. Cada grupo de cabezas de consulta comparte una cabeza de clave y valor. Llama 3 tiene 8 de estas para 32 o 64 de consulta. Los autores muestran, además, que un modelo MHA ya entrenado se puede convertir si se sigue entrenando con un 5% del cómputo del preentrenamiento original.
- *Atención latente multicabeza (MLA)*, de [DeepSeek-V2](https://arxiv.org/abs/2405.04434). La caché guarda un vector comprimido por token y por capa, de 512 números en DeepSeek-V3, más otros 64 para la parte de la clave que lleva la posición. Las claves y los valores de cada cabeza se calculan a partir de ese vector cuando la atención los necesita. DeepSeek-V3 guarda 69 KiB por token; con la atención corriente, en sus 128 cabezas, necesitaría 4880 KiB, setenta veces más.

Unas palabras sobre una cifra que acompaña a MLA a todas partes. DeepSeek-V2 «reduce la caché KV en un 93,3%», pero ahí se compara el modelo completo, tal como se desplegó, con DeepSeek 67B, y la caché desplegada está además cuantizada a unos 6 bits por número. Si se cuentan solo los números, MLA da un 82%, 60 capas de 576 frente a 95 capas de $$2 \cdot 8 \cdot 128$$.

El tamaño de la caché importa por dos motivos. Decide cuántas conversaciones caben junto a los pesos y, con ello, lo grande que puede ser el lote.

Además, cada paso de decodificación lee entera la caché de cada secuencia, y esa lectura no se puede compartir. Los pesos se leen una vez para todo el lote; la caché, una vez por secuencia. Con 16 secuencias en la T4:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/context-light.png" width="760" alt="Con contextos largos, la caché pesa más que el modelo. En un paso de decodificación para 16 secuencias en una T4, leer los pesos tarda 16 ms con cualquier longitud de contexto, y leer la caché KV, desde 1,2 ms con 512 tokens hasta 37 ms con 16K" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/context-dark.png" width="760" alt="Con contextos largos, la caché pesa más que el modelo. En un paso de decodificación para 16 secuencias en una T4, leer los pesos tarda 16 ms con cualquier longitud de contexto, y leer la caché KV, desde 1,2 ms con 512 tokens hasta 37 ms con 16K" loading="lazy">

<p class="takeaway" markdown="1">Con 512 tokens de contexto la caché añade al paso menos de una décima parte; pasados unos 7000 cuesta más que el modelo entero, y con 16K se lleva más de dos tercios del paso.</p>

Por eso los contextos largos son lentos y caros por token, y algunas listas de precios lo dicen. [Claude Haiku 5.5](https://platform.claude.com/docs/en/about-claude/pricing) cobra cada token de entrada al quíntuple cuando el prompt pasa de 100 000 tokens.

## La caché por páginas
{: id="paging-the-cache"}

¿Cuánta caché se reserva para una respuesta de longitud desconocida? Los primeros sistemas reservaban el máximo, en una región contigua por solicitud, y la mayor parte se quedaba vacía.

Según midieron los autores del [artículo de vLLM](https://arxiv.org/abs/2309.06180), en esos sistemas solo entre el 20,4 y el 38,2% de la memoria de la caché KV guardaba de verdad claves y valores. El resto estaba reservado para tokens que nunca se generaron o se perdía en los huecos entre regiones.

La respuesta de vLLM, *PagedAttention*, le toma prestada la memoria virtual a los sistemas operativos. La caché se corta en bloques de tamaño fijo, de 16 tokens por defecto.

Cuando una secuencia llena su último bloque, recibe otro en cualquier lugar de la memoria, y una tabla relaciona los bloques lógicos con los físicos. El kernel de atención lee la caché a través de esa tabla.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/paged-light.png" width="760" alt="Reservar el máximo o repartir por páginas. Dos solicitudes, A con 10 tokens y B con 7. Si a cada una se le reserva la longitud máxima, 16, quedan 15 plazas sin usar; con bloques de 4 tokens, la tabla de cada solicitud apunta a bloques situados en cualquier lugar de la memoria y solo quedan sin usar 3 plazas, en el último bloque de cada una" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/paged-dark.png" width="760" alt="Reservar el máximo o repartir por páginas. Dos solicitudes, A con 10 tokens y B con 7. Si a cada una se le reserva la longitud máxima, 16, quedan 15 plazas sin usar; con bloques de 4 tokens, la tabla de cada solicitud apunta a bloques situados en cualquier lugar de la memoria y solo quedan sin usar 3 plazas, en el último bloque de cada una" loading="lazy">

Lo más que desperdicia ahora una secuencia es la parte vacía de su último bloque, menos del 4% de la memoria según las [mediciones](https://vllm.ai/blog/2023-06-20-vllm) de vLLM. En la memoria liberada caben lotes mayores, y un lote mayor, como hemos visto, es más caudal. Según el artículo, vLLM da entre 2 y 4 veces el caudal de FasterTransformer y Orca con la misma latencia.

Los bloques también se pueden compartir. Varias respuestas a un mismo prompt apuntan a los mismos bloques y copian uno solo cuando alguna escribe en él; es la copia al escribir (*copy-on-write*), la misma con que `fork()` comparte memoria entre procesos. El artículo midió entre un 6 y un 10% menos de memoria en el muestreo en paralelo y entre un 38 y un 55% menos en la búsqueda en haz.

Cuando se comparte así entre solicitudes distintas, se habla de *caché de prefijos*. Si una solicitud nueva empieza con tokens que el motor ya ha procesado (el mismo prompt de sistema, las mismas definiciones de herramientas, el mismo documento), aprovecha los bloques que ya existen y se salta ese prefill. vLLM los encuentra con un hash de cada bloque junto con los que lo preceden, y lo hace por defecto; [RadixAttention, de SGLang](https://arxiv.org/abs/2312.07104), guarda los prefijos en un árbol.

La caché de prefijos solo acorta el prefill y no hace nada por la decodificación<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: vLLM: automatic prefix caching, preemption, metrics.">1</a>]</sup>. De ella salen los aciertos de la caché que aparecen en la lista de precios.

<div class="callout" markdown="1">
<p class="callout-label">En la práctica</p>

Si trabaja con una API, ponga lo que no cambia al principio del prompt y lo que cambia, al final. Un solo token distinto invalida la caché de todo lo que viene después.
</div>

## Lotes que no esperan a nadie
{: id="batching-that-never-waits"}

Para que haya lotes grandes tiene que haber solicitudes que juntar, y las solicitudes no llegan juntas. Con *lotes estáticos*, el servidor reúne uno, lo ejecuta hasta el final y solo entonces toma el siguiente. El lote termina cuando termina su respuesta más larga, de modo que las plazas de las cortas quedan vacías mientras fuera esperan solicitudes nuevas.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/batching-light.png" width="760" alt="Lotes estáticos y lotes continuos. Ocho solicitudes de distinta longitud en cuatro plazas. Los lotes estáticos necesitan 17 pasos, porque cada grupo espera a su solicitud más larga; los continuos vuelven a llenar cada plaza en cuanto una solicitud termina y necesitan 14 pasos para los mismos 44 tokens" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/batching-dark.png" width="760" alt="Lotes estáticos y lotes continuos. Ocho solicitudes de distinta longitud en cuatro plazas. Los lotes estáticos necesitan 17 pasos, porque cada grupo espera a su solicitud más larga; los continuos vuelven a llenar cada plaza en cuanto una solicitud termina y necesitan 14 pasos para los mismos 44 tokens" loading="lazy">

[Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022) dejó de planificar por solicitudes y empezó a planificar por pasos. Después de cada paso de decodificación, el planificador puede retirar las secuencias terminadas y meter otras que esperan, y ninguna plaza se queda vacía mientras haya cola.

Esto es posible porque las secuencias de distinta longitud no tienen que rellenarse hasta caber en un solo tensor. Las multiplicaciones de matrices se hacen con todos los tokens de todas las secuencias a la vez, y solo la atención va secuencia por secuencia, cada una con su propia caché.

Orca anunció 36,9 veces el caudal de FasterTransformer con GPT-3 175B y la misma latencia. Con el nombre de *lotes continuos* (*continuous batching*), la idea es ya lo normal en los motores de inferencia.

En el ejemplo de la figura se pasa de 17 pasos a 14. Con tráfico real la ventaja es mayor, porque hay respuestas de una palabra y respuestas de miles de tokens, y un lote estático siempre espera a la más larga.

Los lotes continuos trajeron su propio problema. Una solicitud entra en el lote con su prefill, y el prefill de un prompt largo es un paso largo. Todas las secuencias del lote lo esperan, y los usuarios ven cómo el texto se queda congelado.

[Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf) (OSDI 2024) llama a estas pausas atascos de la generación y las elimina con el *prefill por trozos* (*chunked prefill*). El prompt se corta, y cada paso lleva un token de cada secuencia en marcha más un trozo, hasta llenar un presupuesto de tokens por paso.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/chunked-prefill-light.png" width="760" alt="Llega un prompt largo, entero o por trozos. Tres solicitudes se están decodificando cuando llega. Si se ejecuta entero, su prefill es un solo paso largo, y las tres lo esperan sin producir ni un token; si se corta en trozos, cada paso lleva un token de cada solicitud en marcha y un trozo del prompt, y las tres siguen produciendo tokens" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/chunked-prefill-dark.png" width="760" alt="Llega un prompt largo, entero o por trozos. Tres solicitudes se están decodificando cuando llega. Si se ejecuta entero, su prefill es un solo paso largo, y las tres lo esperan sin producir ni un token; si se corta en trozos, cada paso lleva un token de cada solicitud en marcha y un trozo del prompt, y las tres siguen produciendo tokens" loading="lazy">

Los pasos de decodificación se vuelven un poco más lentos, pero el texto ya no se congela. El artículo habla de 2,6 veces la capacidad de servicio de vLLM para Mistral-7B con los mismos objetivos de latencia, y hasta 5,6 veces para Falcon-180B. En vLLM el presupuesto se llama `max_num_batched_tokens` y es el mando que arbitra entre las dos fases. Si se sube, el prefill va más rápido y los pasos de decodificación, más lentos.

La otra salida es separar las fases. El *servicio desagregado* hace el prefill en un grupo de GPU y la decodificación en otro, y traslada de uno a otro la caché de cada solicitud.

Cada grupo se dimensiona y se ajusta para una sola clase de trabajo; con [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf), según sus autores, caben hasta 7,4 veces más solicitudes dentro de los mismos objetivos de latencia. El precio es mover la caché, que en una conversación larga con un modelo grande son gigabytes.

*Cuando se acaba la caché.* Un lote crece hasta que la caché está llena. Entonces las secuencias que siguen generando piden bloques nuevos y ya no queda ninguno. vLLM recurre al *desalojo* (*preemption*). Expulsa una solicitud, libera sus bloques y más tarde vuelve a calcular la caché a partir del texto, lo que cuesta otro prefill.

(El artículo de vLLM también describe el traslado de bloques a la memoria de la CPU; el planificador actual solo recalcula.) Unos pocos desalojos en los momentos de más carga son normales. Si son muchos, el lote es mayor que la memoria, y entonces toca bajar `max_num_seqs`, acortar el contexto máximo, cuantizar o añadir GPU.

¿Cuántas secuencias tendrá dentro el motor a la vez? Para cualquier cola estable lo dice la *ley de Little*:

$$
L = \lambda \, W ,
$$

el número medio de solicitudes en el sistema, $$L$$, es igual a su ritmo de llegada, $$\lambda$$, por el tiempo medio que cada una pasa dentro, $$W$$. Con 10 solicitudes por segundo y 12 segundos por solicitud, hay 120 en curso.

Si cada una trae a Llama 3.1 8B un contexto de 4096 tokens, la caché de todas ocupa $$120 \cdot 4096 \cdot 128\ \text{KiB} = 60\ \text{GiB}$$. En una H100 caben unos 57 GiB junto a los pesos (véase <a class="arrow-link" href="#fewer-bytes-per-weight-quantization">la sección siguiente</a>). Un servicio así empieza a desalojar con su carga media, antes de que llegue ningún pico.

## Menos bytes por peso
{: id="fewer-bytes-per-weight-quantization"}

La decodificación lee todos los pesos en cada paso, así que un peso guardado en menos bytes se lee antes. Mientras el límite sea la memoria, la ganancia es directa, y con la mitad de bytes salen hasta el doble de tokens por segundo. La cuantización libera, además, memoria para la caché, y en los modelos grandes esa suele ser la ventaja mayor:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/memory-budget-light.png" width="760" alt="Qué cabe junto a los pesos. Memoria de las GPU H100 que se le da al motor. Llama 3.1 8B con pesos de 16 bits en 1 GPU: los pesos ocupan 15 GiB, caben 467 mil tokens de caché KV y una secuencia sale, como mucho, a 209 tokens/s; Llama 3.1 70B de 16 bits en 2 GPU: 131 GiB, 41 mil tokens y 47 tokens/s; Llama 3.1 70B de 8 bits en 2 GPU: 66 GiB, 257 mil tokens y 95 tokens/s; Llama 3.1 70B de 4 bits en 1 GPU: 33 GiB, 128 mil tokens y 95 tokens/s" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/memory-budget-dark.png" width="760" alt="Qué cabe junto a los pesos. Memoria de las GPU H100 que se le da al motor. Llama 3.1 8B con pesos de 16 bits en 1 GPU: los pesos ocupan 15 GiB, caben 467 mil tokens de caché KV y una secuencia sale, como mucho, a 209 tokens/s; Llama 3.1 70B de 16 bits en 2 GPU: 131 GiB, 41 mil tokens y 47 tokens/s; Llama 3.1 70B de 8 bits en 2 GPU: 66 GiB, 257 mil tokens y 95 tokens/s; Llama 3.1 70B de 4 bits en 1 GPU: 33 GiB, 128 mil tokens y 95 tokens/s" loading="lazy">

Llama 3.1 70B en 16 bits cabe a duras penas en dos H100. Con el 90% de la memoria para el motor, que es lo que toma vLLM por defecto, queda sitio para 41 000 tokens de caché, cinco conversaciones de 8K. En 8 bits, en las mismas dos GPU cabe seis veces más caché, y el techo para una secuencia se duplica.

En 4 bits el modelo entra en una sola GPU, con sitio para 128 000 tokens. Las barras no cuentan la memoria que el motor gasta en las activaciones ni las escalas que guardan los formatos cuantizados, así que los números reales son algo menores.

Los métodos se diferencian en lo que cuantizan:

- *Solo los pesos.* Se guardan en 4 u 8 bits y se multiplican en 16. [GPTQ](https://arxiv.org/abs/2210.17323) decide cómo redondear cada peso con información de segundo orden y cuantiza un modelo de 175B en unas cuatro horas de GPU. [AWQ](https://arxiv.org/abs/2306.00978) parte de que «proteger solo el 1% de los pesos más destacados puede reducir mucho el error de cuantización», encuentra esos pesos con estadísticas de las activaciones y los protege con un cambio de escala, sin tener que guardarlos con más precisión. Los formatos que solo cuantizan los pesos aceleran la decodificación mientras el límite es la memoria. Con lotes grandes, cuando el límite es el cómputo, desempaquetar los pesos es trabajo añadido, y pueden resultar más lentos que los 16 bits.
- *Pesos y activaciones.* Con ambos en 8 bits, también la multiplicación la hace la aritmética de 8 bits de la GPU. [LLM.int8()](https://arxiv.org/abs/2208.07339) mostró dónde está la dificultad. A partir de unos 6700 millones de parámetros, unas pocas dimensiones ocultas llevan, en todas las capas, valores mucho mayores que las demás. El método deja esas dimensiones en 16 bits y multiplica en 8 el resto, más del 99,9% de los valores. En las H100, FP8 duplica el rendimiento tensorial denso, de 989 a 1979 TFLOPS, así que también el prefill va más rápido.
- *La caché KV.* Guardada en 8 bits ocupa la mitad, y cabe el doble de contexto o un lote el doble de grande.

Cuánta calidad cuesta un formato depende del modelo, del método y de la tarea.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Mida el modelo cuantizado en su propia tarea, antes y después. Una media sobre texto general, como la perplejidad, puede esconder pérdidas justo donde a usted le importan, por ejemplo en la aritmética, el código o un idioma menos común.
</div>

## La decodificación especulativa
{: id="guessing-ahead-speculative-decoding"}

El roofline trae un regalo extraño. Un paso de decodificación lee todos los pesos para producir un token, y leerlos para comprobar cinco cuesta más o menos lo mismo, porque en los dos casos el límite es la memoria.

La *decodificación especulativa*<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Leviathan et al. Fast Inference from Transformers via Speculative Decoding. ICML 2023.">2</a>, <a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Chen et al. Accelerating Large Language Model Decoding with Speculative Sampling. 2023.">3</a>]</sup> lo aprovecha. Un modelo pequeño y barato, el *borrador* (*draft*), propone $$\gamma$$ tokens uno a uno. El modelo grande, el *principal* (*target*), los lee todos en una sola pasada, que da su propia predicción en cada posición.

Las propuestas se aceptan hasta la primera en la que el principal no está de acuerdo, y ahí se pone el token que él habría elegido. Cada ronda da al menos un token y como mucho $$\gamma + 1$$.

Esta es una ronda real. Qwen2.5-0.5B hace de borrador para Qwen2.5-1.5B, y los dos eligen su token más probable:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/speculative-light.png" width="760" alt="Una ronda de decodificación especulativa con modelos reales. El borrador propone 5 tokens; el principal está de acuerdo con los 2 primeros y cambia el siguiente por el que él prefiere, «have»; los demás se descartan. Salen 3 tokens de una sola pasada del principal" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/speculative-dark.png" width="760" alt="Una ronda de decodificación especulativa con modelos reales. El borrador propone 5 tokens; el principal está de acuerdo con los 2 primeros y cambia el siguiente por el que él prefiere, «have»; los demás se descartan. Salen 3 tokens de una sola pasada del principal" loading="lazy">

Con decodificación voraz, aceptar significa que los dos modelos eligen el mismo token, y el texto es exactamente el que el principal habría escrito solo. Lo comprobé, y los 200 tokens obtenidos así son idénticos a los de la decodificación voraz corriente con el modelo principal.

Con muestreo, según los artículos, cada propuesta se acepta con probabilidad $$\min\left(1, p(x)/q(x)\right)$$, donde $$p$$ y $$q$$ son las probabilidades que el principal y el borrador dan al token propuesto, y si se rechaza, se saca otro de lo que queda de $$p$$. La salida sigue entonces con exactitud la distribución del principal, «dentro de la precisión numérica del hardware», como dicen Chen et al.

¿Cuántos tokens da una ronda? Si cada propuesta se acepta con probabilidad $$\alpha$$, con independencia de las demás, el número esperado de tokens por pasada del principal es ([Leviathan et al.](https://arxiv.org/abs/2211.17192), ecuación 1)

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha} .
$$

Léala como una suma. Un token es seguro. Hay un segundo si se acepta la primera propuesta, con probabilidad $$\alpha$$; un tercero si se aceptan las dos primeras, $$\alpha^2$$, y así hasta $$\alpha^\gamma$$.

La fórmula es esa serie geométrica ya sumada. Ni un borrador perfecto da más de $$\gamma + 1$$ tokens, y uno flojo no pasa de $$1/(1-\alpha)$$ por muy lejos que se aventure.

En una respuesta de 200 tokens, Qwen2.5-0.5B y Qwen2.5-1.5B coincidieron lo bastante para dar $$\alpha = 0{,}75$$, estimada a partir de las propuestas que se aceptaron en cada ronda. La fórmula predice entonces 3,29 tokens por pasada, y los 3,23 medidos quedan cerca:

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/speculative-gain-light.png" width="760" alt="Cuánto aporta un borrador. Tokens esperados por pasada del modelo principal según el número de tokens propuestos, con tasas de aceptación de 0,6, 0,75 y 0,9; el punto medido, 3,23 tokens por pasada con cinco propuestos, queda cerca de la curva de 0,75" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/speculative-gain-dark.png" width="760" alt="Cuánto aporta un borrador. Tokens esperados por pasada del modelo principal según el número de tokens propuestos, con tasas de aceptación de 0,6, 0,75 y 0,9; el punto medido, 3,23 tokens por pasada con cinco propuestos, queda cerca de la curva de 0,75" loading="lazy">

Tokens por pasada todavía no es velocidad. El borrador se ejecuta $$\gamma$$ veces por ronda, y si una pasada suya cuesta una fracción $$c$$ de una del principal, la aceleración esperada es (Leviathan et al., teorema 3.8)

$$
\text{aceleración} = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)} .
$$

Nuestra pareja está mal avenida para esto. Como en la decodificación manda la memoria, una pasada cuesta más o menos en proporción a los parámetros que lee. Aquí $$c \approx 0{,}49 / 1{,}54 = 0{,}32$$, y con $$\gamma = 5$$ la aceleración es $$3{,}29 / 2{,}6 \approx 1{,}26$$.

Con un borrador cien veces más pequeño que el principal y la misma $$\alpha$$, la aceleración llegaría a 3,1; en los experimentos de Leviathan et al., los mejores borradores eran casi siempre unos dos órdenes de magnitud menores que el principal.

En la práctica, muchas veces el borrador ni siquiera es un modelo aparte. [Medusa](https://arxiv.org/abs/2401.10774) y [EAGLE](https://arxiv.org/abs/2401.15077) le ponen al propio principal unas cabezas adicionales, pequeñas, que predicen más adelante; la búsqueda por n-gramas saca las propuestas del prompt, lo que funciona cuando la respuesta lo cita, como al editar código.

DeepSeek-V3 entrena junto con el modelo un módulo que predice un token más, y [su informe](https://arxiv.org/abs/2412.19437) da para ese token una tasa de aceptación del 85 al 90% y 1,8 veces los tokens por segundo.

El regalo tiene una condición. Comprobar $$\gamma$$ tokens sale casi gratis solo mientras el límite del paso es la memoria.

<p class="flow"><span>un lote grande</span><span>la GPU ya está ocupada calculando</span><span>las posiciones de más cuestan tiempo de verdad</span><span>la aceleración se encoge o se vuelve freno</span></p>

La decodificación especulativa mejora la latencia cuando hay poca carga; mídala con la carga que tenga de verdad.

## Los kernels de atención
{: id="attention-kernels"}

El prefill calcula la atención entre todos los pares de tokens del prompt. Escrita tal cual, la atención pone en la memoria de la GPU la matriz de puntuaciones, de $$T \times T$$ para cada cabeza, y la vuelve a leer para el softmax y otra vez para la suma ponderada de los valores.

[FlashAttention](https://arxiv.org/abs/2205.14135) calcula el mismo resultado por trozos (*tiles*) que caben en la SRAM del propio chip y nunca llega a escribir la matriz completa. El resultado es exacto, sin aproximaciones, y sus autores midieron en GPT-2 una atención 7,6 veces más rápida.

La parte cuadrática se ve en la T4. Leer un prompt de 8192 tokens llevó 9,9 s, 4,2 veces lo que uno de 4096, así que con esa longitud el tiempo lo marca la atención, por encima de los pesos.

En la decodificación hay una consulta por secuencia y ninguna matriz grande que evitar; lo que cuesta es leer la caché, como se vio al medir los contextos largos. Importa entonces cuántos núcleos de la GPU se reparten esa lectura.

Un kernel que asigna cada secuencia y cada cabeza a un solo bloque de hilos deja sin trabajo a casi toda la GPU cuando el lote es pequeño y el contexto, largo.

[Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) parte también la caché a lo largo, calcula la atención de los pedazos en paralelo y los combina con el log-sum-exp de cada uno, con lo que promete «una generación hasta 8 veces más rápida para secuencias muy largas».

El kernel importa incluso en este trabajo tan sencillo. En la T4, un kernel de atención fusionada leyó la caché a unos 200 GB/s, y la misma atención escrita como dos productos de matrices y un softmax, a 91 GB/s.

## Más de una GPU
{: id="more-than-one-gpu"}

Cuando los pesos no caben en una GPU, o una GPU decodifica demasiado despacio, el modelo se reparte. Dentro de un servidor lo habitual es el *paralelismo de tensores*, como en [Megatron-LM](https://arxiv.org/abs/1909.08053), donde cada GPU guarda una tajada de cada matriz de pesos.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/tensor-parallel-light.png" width="760" alt="Una capa de Transformer en dos GPU, según el reparto de Megatron-LM. Cada GPU guarda la mitad de las cabezas de atención y la mitad de las unidades ocultas de la red feed-forward y calcula un resultado parcial; los dos se suman con un all-reduce, dos veces por capa. Llama 3.1 70B tiene 80 capas, es decir, 160 all-reduce por token generado" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/tensor-parallel-dark.png" width="760" alt="Una capa de Transformer en dos GPU, según el reparto de Megatron-LM. Cada GPU guarda la mitad de las cabezas de atención y la mitad de las unidades ocultas de la red feed-forward y calcula un resultado parcial; los dos se suman con un all-reduce, dos veces por capa. Llama 3.1 70B tiene 80 capas, es decir, 160 all-reduce por token generado" loading="lazy">

Las cabezas de atención se reparten entre las GPU, y la red feed-forward también, la primera matriz por columnas y la segunda por filas. Cada GPU tiene entonces una suma parcial de la salida del bloque, y un *all-reduce* junta las partes, dos veces por capa en la pasada hacia delante.

Cada GPU lee solo su parte de los pesos, así que los anchos de banda se suman, y dos H100 decodifican Llama 3.1 70B más o menos el doble de rápido que una sola, si en una cupiera.

El precio son los all-reduce. Llama 3.1 70B hace 160 por cada token generado, y en cada uno todas las GPU esperan a la más lenta. Los mensajes son pequeños, de 8192 números por secuencia, así que la latencia del enlace importa tanto como su ancho de banda:

| enlace | ancho de banda por sentido |
|---|---|
| NVLink, H100 | 450 GB/s |
| NVLink, A100 | 300 GB/s |
| PCIe 5.0 x16 | 64 GB/s |
| PCIe 4.0 x16 | 32 GB/s |
| InfiniBand NDR, un puerto | 50 GB/s (400 Gb/s) |

NVIDIA anuncia NVLink sumando los dos sentidos, [900 GB/s](https://www.nvidia.com/en-us/data-center/h100/) en la H100 y [600](https://www.nvidia.com/en-us/data-center/a100/) en la A100. El paralelismo de tensores se queda dentro de un servidor, sobre NVLink.

Entre servidores el modelo se reparte por capas, y a eso se le llama *paralelismo por etapas* (*pipeline parallelism*). Cada grupo de GPU ejecuta un tramo de capas y pasa las activaciones al siguiente una vez por paso. Hace falta mucha menos comunicación, pero una etapa se queda sin trabajo si no hay varios lotes en camino a la vez.

Los modelos de mezcla de expertos añaden el *paralelismo de expertos*. DeepSeek-V3 manda cada token a 8 de sus 256 expertos enrutados en cada capa MoE, y los expertos viven en GPU distintas.

## Lo que rodea al motor
{: id="the-system-around-the-engine"}

El motor es una sola caja de un camino más largo, y cualquiera de las otras puede echar a perder su trabajo.

<img class="tfs-figure tfs-light" src="/assets/posts/inference-optimization/es/serving-light.png" width="760" alt="El camino de una solicitud. El cliente, un proxy inverso que no debe retener el texto, el servidor de la API, que autentica, limita el ritmo y tokeniza, una cola con control de admisión y el motor, cuyo planificador lleva la GPU paso a paso sobre una reserva de bloques de caché KV. Los tokens vuelven como eventos enviados por el servidor; debajo de cada etapa están los números que hay que vigilar" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/inference-optimization/es/serving-dark.png" width="760" alt="El camino de una solicitud. El cliente, un proxy inverso que no debe retener el texto, el servidor de la API, que autentica, limita el ritmo y tokeniza, una cola con control de admisión y el motor, cuyo planificador lleva la GPU paso a paso sobre una reserva de bloques de caché KV. Los tokens vuelven como eventos enviados por el servidor; debajo de cada etapa están los números que hay que vigilar" loading="lazy">

*La transmisión.* Los tokens vuelven al cliente a medida que se generan, casi siempre como [eventos enviados por el servidor](https://html.spec.whatwg.org/multipage/server-sent-events.html) (*server-sent events*) en una sola respuesta HTTP larga. Cualquier intermediario que retenga la respuesta convierte el flujo en unas pocas ráfagas.

El caso clásico es nginx, que por defecto acumula en un búfer todo lo que pasa por su proxy. Desactívelo en la ruta que transmite, o mande `X-Accel-Buffering: no` desde la aplicación<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: nginx: proxybuffering.">4</a>]</sup>:

```nginx
location /v1/ {
    proxy_pass http://engine:8000;
    proxy_http_version 1.1;
    proxy_buffering off;
    proxy_read_timeout 300s;  # the default 60 s can run out before the first token
}
```

Si los tokens siguen llegando a trompicones, mire más abajo. El [algoritmo de Nagle](https://www.rfc-editor.org/rfc/rfc1122) retiene una escritura pequeña hasta que se confirma la anterior, y Linux retrasa las confirmaciones entre 40 y 200 ms; el servidor desactiva Nagle en el socket con [`TCP_NODELAY`](https://man7.org/linux/man-pages/man7/tcp.7.html).

*Las colas y la contrapresión.* La ley de Little dice cuántas solicitudes hay dentro con un ritmo dado. Cuando llegan más deprisa de lo que las GPU las atienden, la cola crece sin límite, y todos los que están en ella acaban agotando el tiempo de espera, después de haber esperado lo máximo posible.

Es más amable una cola con tope que rechace rápido. Cuando la espera prevista supere lo que el cliente va a tolerar, responda `429` con una cabecera `Retry-After`, y el cliente decidirá si reintenta o busca otra salida.

Cuente los tokens además de las solicitudes, porque un prompt de 100 000 tokens le quita al motor tanto tiempo como cien solicitudes de mil, o más. Y cuando un cliente se desconecte, cancele su solicitud en el motor, o la GPU seguirá generando tokens que no lee nadie.

*El escalado.* El porcentaje de uso de la GPU no sirve de señal para escalar de forma automática; como mostró el primer gráfico, dice 100% con una sola secuencia. Escale según lo que notan los usuarios y lo que limita el lote, es decir, las solicitudes en espera, el uso de la caché KV y el TTFT.

Una réplica nueva tarda en arrancar. Llama 3.1 70B en bf16 son 141 GB; a 1 GB/s desde un almacenamiento en red, leerlos lleva más de dos minutos, y al motor todavía le falta grabar sus grafos de CUDA y calentar.

Tenga los pesos cerca de las GPU, guarde una réplica caliente en reserva y añada otras en cuanto la cola empiece a crecer, sin esperar a que sea larga.

*Qué vigilar.* vLLM exporta lo esencial como métricas de Prometheus<sup class="cite">[<a href="#ref-1" id="cite-5" data-ref="1" aria-label="Referencia 1: vLLM: automatic prefix caching, preemption, metrics.">1</a>]</sup>: `vllm:num_requests_waiting` y `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `vllm:num_preemptions`, `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, y `vllm:prefix_cache_hits` frente a `vllm:prefix_cache_queries`.

Vigile por separado el TTFT y el tiempo por token, y mire el percentil 99 además de la mediana. Si el presupuesto del prefill por trozos es demasiado grande, en el tiempo por token aparecen unos pocos valores altísimos mientras la mediana tiene buen aspecto.

De cada solicitud, registre el tiempo en la cola, en el prefill y en la decodificación, y el número de tokens de entrada y de salida.

## Fuentes
{: id="references"}

1. {:#ref-1} vLLM: [caché automática de prefijos](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html), [desalojo](https://docs.vllm.ai/en/latest/configuration/optimization.html#preemption), [métricas](https://docs.vllm.ai/en/latest/usage/metrics.html). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Leviathan et al. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). ICML 2023. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Chen et al. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). 2023. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} nginx: [proxy_buffering](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering). <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Kwon et al. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP 2023.
6. {:#ref-6} Yu et al. [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI 2022.
7. {:#ref-7} Agrawal et al. [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf). OSDI 2024.
8. {:#ref-8} Zhong et al. [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf). OSDI 2024.
9. {:#ref-9} Zheng et al. [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104). 2023.
10. {:#ref-10} Shazeer. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150). 2019.
11. {:#ref-11} Ainslie et al. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). EMNLP 2023.
12. {:#ref-12} DeepSeek-AI. [DeepSeek-V2](https://arxiv.org/abs/2405.04434), 2024, y [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), 2024.
13. {:#ref-13} Frantar et al. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). ICLR 2023.
14. {:#ref-14} Lin et al. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024.
15. {:#ref-15} Dettmers et al. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339). NeurIPS 2022.
16. {:#ref-16} Cai et al. [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774). 2024.
17. {:#ref-17} Li et al. [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077). 2024.
18. {:#ref-18} Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
19. {:#ref-19} Dao et al. [Flash-Decoding for long-context inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html). 2023.
20. {:#ref-20} Shoeybi et al. [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053). 2019.
21. {:#ref-21} NVIDIA: [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html), [métricas de perfilado de DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html), especificaciones de la [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [A100](https://www.nvidia.com/en-us/data-center/a100/) y la [H100](https://www.nvidia.com/en-us/data-center/h100/).
22. {:#ref-22} Anthropic: [precios de la API](https://platform.claude.com/docs/en/about-claude/pricing).
{: .tfs-refs}

Las mediciones están en [experiment.py](https://github.com/mlsamurai/articles/tree/main/inference_optimization/experiment.py) (T4 de Kaggle) y [speculative.py](https://github.com/mlsamurai/articles/tree/main/inference_optimization/speculative.py) (CPU), y las figuras, en [figures.py](https://github.com/mlsamurai/articles/tree/main/inference_optimization/figures.py), con los datos a partir de los que se dibujaron.

{% endraw %}
