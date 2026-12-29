---
layout: term
permalink: /es/glossary/attention-sink/
term: attention-sink
title: "Sumidero de atención"
aka: "Attention sink, StreamingLLM"
seo_title: "Attention sink, por qué el modelo mira el primer token"
seo_description: "Por qué un modelo de lenguaje da casi toda su atención al primer token, aunque no signifique nada. Una prueba con GPT-2, las causas y qué pasa sin él."
answer: "Un sumidero de atención es un token (una palabra o un trozo de palabra), casi siempre el primero del texto, al que el modelo da la mayor parte de su atención aunque no contenga nada útil. Ocurre porque toda la atención debe repartirse, incluso cuando no hay nada que mirar."
draw:
  label: "Cuánta atención recibe la primera palabra en las doce capas de GPT-2. 18% en la primera, alrededor de 70% o más a partir de la sexta y 82% en la undécima."
  rows:
    - { name: "capa 1", width: 18, text: "18%" }
    - { name: "capa 2", width: 33, text: "33%" }
    - { name: "capa 3", width: 32, text: "32%" }
    - { name: "capa 4", width: 48, text: "48%" }
    - { name: "capa 5", width: 54, text: "54%" }
    - { name: "capa 6", width: 72, text: "72%" }
    - { name: "capa 7", width: 70, text: "70%" }
    - { name: "capa 8", width: 79, text: "79%" }
    - { name: "capa 9", width: 71, text: "71%" }
    - { name: "capa 10", width: 78, text: "78%" }
    - { name: "capa 11", width: 82, text: "82%" }
    - { name: "capa 12", width: 68, text: "68%" }
    - { name: "por igual", width: 13, text: "13%", rest: true }
  note: "Qué parte de su atención dan las demás palabras de una frase a la primera, “The”, en cada una de las doce capas de GPT-2. La atención de cada capa tiene varias partes independientes, llamadas cabezas, y los números son promedios de todas las cabezas y todas las palabras. La última barra muestra cuánto recibiría la primera palabra si cada palabra repartiera su atención por igual entre ella misma y todas las anteriores."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Qué le ocurre a Qwen3-0.6B cuando no ve los primeros tokens"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Cómo funciona la atención en textos muy largos"
sources:
  - "Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). ICLR."
  - "Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., & Lin, M. (2025). [When attention sink emerges in language models: an empirical view](https://arxiv.org/abs/2410.10781). ICLR."
  - "Barbero, F., Arroyo, Á., Gu, X., Perivolaropoulos, C., Bronstein, M., Veličković, P., & Pascanu, R. (2025). [Why do LLMs attend to the first token?](https://arxiv.org/abs/2504.02732) arXiv."
near: [softmax, sliding-window-attention, self-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-attention-sink.png
og_image_alt: "Attention sink, por qué el modelo mira el primer token"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una prueba con GPT-2

Para entender una palabra, el modelo reúne información sobre las demás y decide cuánta [atención](/glossary/self-attention/) dar a cada una. Veamos cómo la reparte.

Damos a GPT-2 la misma frase sobre un tranvía cuatro veces, y cada vez le ponemos delante otra primera palabra. Son el artículo “The”, “Banana”, un signo de porcentaje y “Whereas” (mientras que). Después medimos qué parte de su atención dan las demás palabras a la primera.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()

text = " tram stopped in the middle of the bridge, and the driver got out to look at the river."
for first in ("The", "Banana", "%", "Whereas"):
    ids = tokenizer(first + text, return_tensors="pt")
    with torch.no_grad():
        layers = model(**ids, output_attentions=True).attentions
    share = [a[0, :, 1:, 0].mean().item() for a in layers]        # everyone's look at token 0
    print(f"{first}: layer 1 {share[0]:.0%}, layer 6 {share[5]:.0%}, layer 11 {share[10]:.0%}")
```

<pre class="gl-out" markdown="0"><code>The: layer 1 18%, layer 6 72%, layer 11 82%
Banana: layer 1 15%, layer 6 73%, layer 11 80%
%: layer 1 16%, layer 6 73%, layer 11 81%
Whereas: layer 1 19%, layer 6 71%, layer 11 79%</code></pre>

Cada línea muestra la primera palabra y su parte de la atención en las capas 1, 6 y 11. Una banana no tiene nada que ver con un tranvía, y un signo de porcentaje tampoco. Aun así, reciben casi tanta atención como un artículo común. Por lo tanto, no importa qué palabra sea. Importa que esté en primer lugar.

## Por qué ocurre

La atención se reparte con [softmax](/glossary/softmax/), y las proporciones que este da siempre suman uno. El modelo no tiene forma de decir “aquí no hay nada que necesite”.

Imagine una [cabeza de atención](/glossary/multi-head-attention/) que busca un paréntesis de apertura. Los paréntesis son poco frecuentes, y casi siempre no hay nada que encontrar. Pero su atención tiene que ir a algún lado, y durante el entrenamiento la cabeza se acostumbra a dársela al primer token. En un modelo que escribe texto, cada palabra [ve solo las que están antes](/glossary/causal-mask/). El primer token está antes que todas, y por eso todas lo ven.

Esta explicación se puso a prueba. Xiangming Gu y sus colegas entrenaron modelos en los que las proporciones no tenían que sumar uno. En ellos no aparecieron sumideros, ni siquiera en un modelo de mil millones de parámetros.

## Para qué sirve

Cada capa de atención añade a cada palabra un poco de información de las demás. En un modelo con decenas de capas, todas las palabras podrían acabar pareciéndose demasiado. Federico Barbero y sus colegas creen que el sumidero protege al modelo de eso. El modelo hace que lo que el primer token transmite a las demás palabras sea casi cero. Por eso una cabeza que le da toda su atención casi no añade nada a las palabras, y estas siguen siendo distintas.

Contaron esas cabezas en los modelos Llama 3.1. En el más grande, de 405 000 millones de parámetros, casi el 80% de las cabezas trabaja así.

## Qué pasa si se quita el primer token

Cuando una conversación con el modelo se hace demasiado larga, hay que borrar los tokens más antiguos, y el primero desaparece con ellos. La calidad cae de inmediato. Guangxuan Xiao y sus colegas lo midieron en el modelo Llama 2 13B. La tabla muestra su [perplejidad](/glossary/perplexity/), que indica cuán mal predice el modelo un texto, así que cuanto menor, mejor.

| Qué ve el modelo | Perplejidad |
|---|---|
| los últimos 1024 tokens | 5158 |
| los cuatro primeros tokens y los últimos 1020 | 5,40 |
| cuatro saltos de línea y los últimos 1020 tokens | 5,60 |

En la última fila de la tabla falta por completo el comienzo del texto. En su lugar hay cuatro saltos de línea, y el resultado es casi tan bueno como el de la segunda. Por lo tanto, el modelo no necesita lo que dicen los primeros tokens. Solo necesita que al comienzo haya algo a lo que pueda dar la atención que le sobra.

Si siempre se conservan los cuatro primeros tokens, el modelo puede leer un texto muy largo. En el experimento leyó cuatro millones de tokens seguidos sin que bajara la calidad. El método se llama StreamingLLM. No hace que el modelo recuerde más. Sigue viendo solo los cuatro primeros tokens y los últimos mil.

## Cómo leer las imágenes de la atención

La atención de un modelo suele mostrarse como una tabla en la que cada fila y cada columna es una palabra del texto. Cuanto más brillante es una celda, más atención da la palabra de esa fila a la palabra de esa columna. A causa del sumidero, la columna de la primera palabra casi siempre es la más brillante.

Ese brillo no dice nada sobre el significado de la primera palabra. Además, hace que todas las demás celdas parezcan pálidas. Para ver cómo se relacionan las otras palabras, quite la primera columna de la imagen y ajuste de nuevo los colores sin ella.
