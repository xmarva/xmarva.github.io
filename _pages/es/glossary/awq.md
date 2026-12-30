---
layout: term
permalink: /es/glossary/awq/
term: awq
title: "AWQ"
aka: "Activation-aware weight quantization, cuantización según activaciones"
seo_title: "AWQ, comprimir un modelo cuidando sus pesos clave"
seo_description: "AWQ comprime un modelo de lenguaje a 4 bits y cuida los pocos pesos que más influyen en la respuesta. Cómo se encuentran, con una prueba en GPT-2 y código."
answer: "AWQ es un método para comprimir un modelo de lenguaje ya entrenado a unos cuatro bits por peso. Los pesos son los números que el modelo aprendió. AWQ se apoya en la observación de que una pequeña parte de ellos, alrededor del uno por ciento, influye en las respuestas mucho más que el resto. Esos pesos se reconocen por sus entradas, los números por los que se multiplican. Las de los pesos importantes son mucho mayores que las del resto. AWQ los protege de un redondeo tosco, así que la calidad casi no baja."
draw:
  label: "Perplejidad de GPT-2 con los pesos redondeados a 3 bits. Sin conservar nada 127, 1% al azar 124, 1% con los pesos mayores 114, 1% con las entradas mayores 82,5."
  rows:
    - { name: "todo redondeado", width: 100, text: "127", rest: true }
    - { name: "1% al azar", width: 98, text: "124", rest: true }
    - { name: "1% por pesos", width: 89, text: "114", rest: true }
    - { name: "1% por entradas", width: 65, text: "82,5" }
  note: "Perplejidad del modelo de lenguaje GPT-2 tras redondear sus pesos a tres bits. Cuanto menor, mejor. El uno por ciento de las entradas de cada capa conservó sus pesos exactos, y lo que importa es cómo se eligió ese porcentaje."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué dan cuatro bits por peso cuando el modelo está en marcha"
sources:
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [gptq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-awq.png
og_image_alt: "AWQ, comprimir un modelo cuidando sus pesos clave"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué pesos importan

Una red multiplica sus entradas por los pesos y suma los productos. Si un peso se desvía en 0,1 y su entrada es 0,2, la suma se desvía en 0,02. Si la entrada es 50, la suma se desvía en 5. Así que el daño depende tanto del tamaño de la entrada como del error del peso.

En los modelos de lenguaje unas pocas entradas son siempre muchas veces mayores que las demás, sea cual sea el texto. Los pesos que les corresponden son los que hay que proteger. A las entradas también se les llama activaciones, y de ahí el nombre completo del método, *activation-aware weight quantization*, «cuantización de pesos según las activaciones».

## Una prueba con GPT-2

Comprobémoslo con GPT-2, un modelo de lenguaje pequeño de 2019. AWQ suele dejar cuatro bits, pero redondeamos todos los pesos de forma más tosca, a tres, para que el daño se vea bien, y medimos la calidad con la [perplejidad](/glossary/perplexity/). Muestra entre cuántas palabras igual de probables duda el modelo, y cuanto menor es, mejor.

Después dejamos que el uno por ciento de las entradas de cada capa conserve sus pesos exactos. Ese porcentaje se elige de tres maneras, al azar, por el tamaño de los pesos y por el tamaño de las entradas.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def rounded(w, bits=3, group=128):      # every 128 weights share one scale
    parts = w.reshape(-1, group)
    scale = parts.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return ((parts / scale).round() * scale).reshape(w.shape)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("\n".join(topics.values())[:24000], return_tensors="pt").input_ids[0, :5000].view(10, 500)
look, check = ids[:4], ids[4:]

layers = [m for name, m in gpt2.named_modules() if name.endswith(("c_attn", "c_proj", "c_fc"))]
size = {}                               # the average size of each input of a layer
hooks = [m.register_forward_hook(lambda m, i, o: size.__setitem__(m, i[0].abs().mean((0, 1)))) for m in layers]
with torch.no_grad():
    gpt2(look)
for hook in hooks:
    hook.remove()
first = {m: m.weight.detach().clone() for m in layers}    # inputs in rows, outputs in columns

def perplexity(choose):
    with torch.no_grad():
        for m in layers:
            w = first[m]
            packed = rounded(w.T).T.contiguous()
            keep = choose(m, w)         # these inputs keep their exact weights
            packed[keep] = w[keep]
            m.weight.copy_(packed)
        return gpt2(check, labels=check).loss.exp().item()

torch.manual_seed(0)
one = lambda w: max(1, len(w) // 100)   # one percent of the inputs
print("nothing kept          ", round(perplexity(lambda m, w: []), 1))
print("1% kept at random     ", round(perplexity(lambda m, w: torch.randperm(len(w))[:one(w)]), 1))
print("1% with largest weight", round(perplexity(lambda m, w: w.abs().mean(1).topk(one(w)).indices), 1))
print("1% with largest input ", round(perplexity(lambda m, w: size[m].topk(one(w)).indices), 1))
with torch.no_grad():
    for m in layers:
        m.weight.copy_(first[m])
    print("no rounding at all    ", round(gpt2(check, labels=check).loss.exp().item(), 1))
```

<pre class="gl-out" markdown="0"><code>nothing kept           127.3
1% kept at random      124.1
1% with largest weight 113.7
1% with largest input  82.5
no rounding at all     30.9</code></pre>

Sin redondeo (*no rounding at all*) la perplejidad es 30,9, y con él (*nothing kept*, «sin conservar nada»), 127,3. Un uno por ciento de pesos exactos elegido al azar (*at random*) casi no cambia nada. Si se eligen las entradas con los pesos mayores (*with largest weight*), ayuda un poco, 113,7. Y si se eligen las entradas mayores (*with largest input*), sale 82,5. Casi la mitad del daño desaparece, aunque el 99% de los pesos es tan tosco como antes.

## Cómo lo hace AWQ

Guardar un uno por ciento de los pesos en otro formato es incómodo, porque una tarjeta gráfica solo trabaja rápido con tablas uniformes. Por eso AWQ usa un truco.

Se puede duplicar un peso y reducir su entrada a la mitad, y el producto no cambia, $$w \cdot x = (2w) \cdot (x/2)$$. Los pesos se redondean por grupos. El paso, la distancia entre valores permitidos vecinos, depende del peso mayor del grupo, así que suele quedar casi igual. Pero comparado con el peso aumentado ahora es la mitad, y ese peso se redondea con el doble de precisión.

AWQ aumenta los pesos de las entradas importantes, busca un factor adecuado para cada una y después lo redondea todo de la forma normal. Para saber qué entradas son grandes basta con pasar por el modelo unos cien textos corrientes.

## AWQ y GPTQ

Los dos comprimen un modelo ya hecho, no necesitan entrenamiento y con cuatro bits dan una calidad parecida.

| | [GPTQ](/glossary/gptq/) | AWQ |
|---|---|---|
| Idea | los pesos restantes compensan el error | los pesos importantes se redondean con más precisión |
| Qué necesita saber | cómo se relacionan todas las entradas entre sí | qué tan grande es cada entrada |
| Depende de los textos con que se ajustó | más | menos |

Ji Lin y sus colegas del laboratorio de Song Han en el MIT publicaron AWQ en 2023. Los modelos ya comprimidos con AWQ en el nombre están en Hugging Face, un sitio donde se comparten modelos, y se ejecutan en una tarjeta gráfica con [vLLM](/glossary/vllm/), un programa para servidores, o con la biblioteca Transformers. Para una computadora portátil conviene más el formato [GGUF](/glossary/gguf/). Cómo funciona el redondeo en sí se cuenta en la página sobre la [cuantización](/glossary/quantization/).
