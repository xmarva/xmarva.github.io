---
layout: term
permalink: /es/glossary/logit-lens/
term: logit-lens
title: "Lente de logits"
aka: "Logit lens"
seo_title: "Lente de logits, qué respondería un modelo tras cada capa"
seo_description: "Cómo muestra la lente de logits dónde aparece la respuesta dentro de un modelo de lenguaje, qué diría GPT-2 tras cada una de sus 12 capas y cuándo engaña."
answer: "La lente de logits es una forma de mirar dentro de un modelo de lenguaje. El modelo procesa un texto por pasos, llamados capas, y solo después de la última convierte en una palabra los números que obtuvo. La lente de logits lo hace después de una capa anterior, como si el modelo se hubiera detenido ahí. Así se ve en qué capa aparece la respuesta y qué iba a decir el modelo antes. El método se describió en 2020 en un blog firmado con el seudónimo nostalgebraist."
draw:
  label: "Qué respondería GPT-2 tras las capas 4, 8, 10 y 12. Para \"The opposite of hot is\" now, also, cooler, cold. Para \"The capital of Japan is the city of\" the, Ar, Tokyo, Tokyo. Para \"The first president of the United States was George\" George, Bush, Bush, Washington."
  cells:
    - { name: "capa 4", cells: ["-now", "-the", "-George"] }
    - { name: "capa 8", cells: ["-also", "-Ar", "-Bush"] }
    - { name: "capa 10", cells: ["-cooler", "+Tokyo", "-Bush"] }
    - { name: "capa 12", cells: ["+cold", "+Tokyo", "+Washington"] }
  note: "Qué respondería GPT-2 tras cuatro de sus doce capas. Las columnas son tres comienzos, «Lo contrario de caliente es…», «La capital de Japón es la ciudad de…» y «El primer presidente de Estados Unidos fue George…». En color están las respuestas correctas, <em>cold</em> («frío»), <em>Tokyo</em> y <em>Washington</em>. Lo demás son respuestas intermedias, <em>now</em> («ahora»), <em>also</em> («también»), <em>cooler</em> («más fresco»), el artículo <em>the</em> y <em>Ar</em>, un trozo de palabra."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "La lente de logits en GPT-2, con las probabilidades"
sources:
  - "nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
  - "Wendler, C., Veselovsky, V., Monea, G., & West, R. (2024). [Do Llamas work in English? On the latent language of multilingual transformers](https://arxiv.org/abs/2402.10588). ACL."
  - "Belrose, N., Furman, Z., Smith, L., et al. (2023). [Eliciting latent predictions from transformers with the tuned lens](https://arxiv.org/abs/2303.08112). arXiv."
near: [linear-probe, residual-connection, layernorm, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-logit-lens.png
og_image_alt: "Lente de logits, qué respondería un modelo tras cada capa"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo funciona

Dentro del modelo cada [token](/glossary/token/), es decir, una palabra o un trozo de palabra, se describe con un vector, una lista de números. El vector pasa por todas las capas, y cada una solo le añade algo. Esto se llama [conexión residual](/glossary/residual-connection/).

Después de la última capa el vector se multiplica por una tabla que tiene una fila para cada token del vocabulario, la lista de todos los tokens que conoce el modelo. El resultado es una puntuación para cada token, y esas puntuaciones se llaman logits. El token con la puntuación más alta es la respuesta.

El vector tiene la misma longitud después de cada capa, así que este último paso también se puede dar antes.

$$\text{logits}_l = W_U \, \text{LayerNorm}(h_l)$$

Aquí $$h_l$$ es el vector después de la capa número $$l$$, y $$W_U$$ es la tabla que lo convierte en puntuaciones. [LayerNorm](/glossary/layernorm/) lleva los números a su tamaño habitual, como hace el propio modelo antes del último paso.

## GPT-2, capa por capa

GPT-2 tiene 12 capas. Démosle tres comienzos de frase y miremos la respuesta después de cada capa. Son «Lo contrario de caliente es…», «La capital de Japón es la ciudad de…» y «El primer presidente de Estados Unidos fue George…».

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def lens(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    words = []
    for layer, state in enumerate(states):
        last = state[0, -1]
        if layer < 12:  # the last state has already been normalized
            last = gpt2.transformer.ln_f(last)
        words.append(tokenizer.decode(gpt2.lm_head(last).argmax()).strip())
    return words

prompts = ["The opposite of hot is", "The capital of Japan is the city of",
           "The first president of the United States was George"]
for layer, words in enumerate(zip(*map(lens, prompts))):
    print(f"{layer:2}", *(f"{word:8}" for word in words))
```

<pre class="gl-out" markdown="0"><code> 0 destro   destro   George  
 1 not      the      George  
 2 not      the      George  
 3 now      the      George  
 4 now      the      George  
 5 now      the      Bush    
 6 now      the      Bush    
 7 not      the      Bush    
 8 also     Ar       Bush    
 9 cold     Tokyo    Bush    
10 cooler   Tokyo    Bush    
11 cold     Tokyo    Washington
12 cold     Tokyo    Washington</code></pre>

Cada columna es un comienzo. La línea 0 muestra los vectores antes de la primera capa. Todavía no se ha calculado nada, así que ahí hay un trozo de palabra sin sentido, *destro*, o la propia última palabra del texto. La línea 12 es la respuesta final del modelo.

La palabra *cold*, «frío», aparece en la capa 9. En la capa 10 ocupa su lugar por un momento *cooler*, «más fresco», y después *cold* vuelve. Antes de la capa 9 solo hay palabras frecuentes que suelen ir después de *is*, como *not*, «no», y *now*, «ahora». La capital de Japón también aparece en la capa 9.

La tercera columna es la más interesante. Después de *George*, el modelo diría *Bush* desde la capa 5 hasta la 10. Solo la capa 11 pone en su lugar *Washington*. George Bush también fue presidente de Estados Unidos, así que la idea se entiende. Las últimas capas la corrigieron.

## Para qué sirve

La lente muestra de dónde viene un error. Si la respuesta correcta estaba en el medio y luego desapareció, hay que mirar las capas en las que desapareció. Si no apareció nunca, lo más probable es que el modelo no la sepa.

En 2024 Chris Wendler y sus colegas estudiaron con ella Llama 2, un modelo que ha leído sobre todo textos en inglés. Le daban tareas en otras lenguas, por ejemplo traducir una palabra del francés al chino. En las capas intermedias la lente mostraba la palabra correcta en inglés, y solo las últimas capas la cambiaban por la china.

## Cuándo engaña

El último paso se entrenó para leer los vectores de la última capa. En las capas intermedias la misma información puede estar escrita de otra manera. Entonces la lente muestra cosas sin sentido, aunque el modelo ya tenga la respuesta. En algunos modelos, como BLOOM, no muestra casi nada razonable.

En 2023 Nora Belrose y sus colegas propusieron una lente ajustada, *tuned lens*. Para cada capa entrenan una pequeña tabla adicional que traduce sus vectores a la forma que espera el último paso.

La lente responde a una sola pregunta, qué palabra diría ahora el modelo. Si necesita saber otra cosa, por ejemplo si el modelo se dio cuenta de que un sustantivo está en plural, le servirá una [sonda lineal](/glossary/linear-probe/), un programa sencillo que se entrena para encontrar esas propiedades en los vectores.
