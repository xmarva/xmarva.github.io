---
layout: term
permalink: /es/glossary/gptq/
term: gptq
title: "GPTQ"
aka: "Un método de cuantización posterior al entrenamiento (PTQ)"
seo_title: "GPTQ, cómo redondear pesos para que el error se anule"
seo_description: "GPTQ comprime los pesos de un modelo ya entrenado a 3–4 bits. Los redondea uno por uno y corrige los demás para compensar el error. Ejemplo y código."
answer: "GPTQ es un método para comprimir un modelo de lenguaje ya entrenado guardando sus pesos en tres o cuatro bits. Los pesos son los números que el modelo aprendió, y al redondearlos aparecen errores. GPTQ los redondea uno por uno y después de cada uno cambia un poco los que aún no están redondeados, para que compensen el error. Algunos pesos se alejan del original más que con el redondeo normal, pero las respuestas del modelo quedan más cerca de las de antes."
draw:
  label: "Cuánto se aleja la salida de una capa de la exacta tras el redondeo. 4 bits, redondeo simple 8%, GPTQ 5%. 3 bits, simple 20%, GPTQ 11%."
  rows:
    - { name: "simple, 4 bits", width: 40, text: "8%", rest: true }
    - { name: "GPTQ, 4 bits", width: 25, text: "5%" }
    - { name: "simple, 3 bits", width: 100, text: "20%", rest: true }
    - { name: "GPTQ, 3 bits", width: 55, text: "11%" }
  note: "Cuánto se alejan de los exactos los números que da una capa, una etapa de procesamiento, del modelo de lenguaje GPT-2 después de redondear sus pesos de la forma normal y con GPTQ. Cuanto menor, mejor."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Qué otras formas hay de guardar los pesos en menos bytes"
sources:
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [awq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gptq.png
og_image_alt: "GPTQ, cómo redondear pesos para que el error se anule"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un ejemplo con dos pesos

Supongamos que una red calcula $$0{,}4a + 0{,}4b$$ y que solo podemos guardar números enteros. Los dos pesos están más cerca de cero que de uno, así que el redondeo normal los convierte en ceros. La red dará siempre 0.

Supongamos ahora que en todos los textos que lee el modelo $$a$$ y $$b$$ son casi iguales. Entonces la respuesta exacta es más o menos $$0{,}8a$$. GPTQ redondea el primer peso a 0 y ve que se ha perdido 0,4 de la suma. Se lo añade al segundo peso, que pasa a 0,8, y lo redondea a 1. La respuesta exacta es $$0{,}8a$$, y la red da ahora $$b$$. Está mucho más cerca de ella que cero.

El segundo peso cambió de 0,4 a 1, más que con el redondeo normal. Pero una red necesita sumas, y la suma mejoró.

## Qué tiene que saber

Para corregir a los vecinos hay que saber qué entradas, los números como $$a$$ y $$b$$ que llegan a una capa, suben y bajan juntas. Para eso se pasan por el modelo unos cien textos corrientes y se anota, para cada par de entradas, qué tan relacionadas están. No hace falta entrenar nada, ni tampoco respuestas correctas.

La corrección de todos los pesos restantes se halla después con una fórmula. El modelo se comprime capa por capa, es decir, una etapa de procesamiento tras otra.

## Una prueba con una capa de GPT-2

Tomemos una capa de GPT-2, un modelo de lenguaje pequeño de 2019. Tiene 768 entradas y 3072 salidas. Redondeamos sus pesos de dos maneras y comparamos las salidas en un texto que GPTQ no ha visto.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def scale_for(w, bits):
    return w.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)

def simple(w, bits):                    # every weight goes to the nearest step
    s = scale_for(w, bits)
    return (w / s).round() * s

def gptq(w, bits, x):                   # x is what comes into the layer on some text
    w, s = w.clone(), scale_for(w, bits)[:, 0]
    h = x.T @ x                         # how the inputs go together
    h += 0.01 * h.diagonal().mean() * torch.eye(len(h))
    u = torch.linalg.cholesky(torch.linalg.inv(h), upper=True)
    for i in range(w.shape[1]):
        before = w[:, i].clone()
        w[:, i] = (before / s).round() * s
        error = (before - w[:, i]) / u[i, i]
        w[:, i + 1:] -= error[:, None] * u[i, i + 1:]     # the rest make up for it
    return w

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = tokenizer("\n".join(topics.values())[:60000], return_tensors="pt").input_ids[0, :12000].view(24, 500)
layer = gpt2.transformer.h[5].mlp.c_fc
seen = []
layer.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].detach()))
with torch.no_grad():
    gpt2(text)
x = seen[0].reshape(-1, 768).double()
known, new = x[:9000], x[9000:]         # the first part is for GPTQ, the second for the check
w = layer.weight.detach().T.double()    # 3072 rows of 768 weights

for bits in (4, 3):
    for name, packed in (("simple rounding", simple(w, bits)), ("GPTQ", gptq(w, bits, known))):
        print(f"{bits} bits  {name:16} weights off by {(packed - w).norm() / w.norm():4.0%}"
              f"   output off by {(new @ (packed - w).T).norm() / (new @ w.T).norm():4.0%}")
```

<pre class="gl-out" markdown="0"><code>4 bits  simple rounding  weights off by  14%   output off by   8%
4 bits  GPTQ             weights off by  18%   output off by   5%
3 bits  simple rounding  weights off by  33%   output off by  20%
3 bits  GPTQ             weights off by  42%   output off by  11%</code></pre>

*Simple rounding* es el redondeo normal. La columna *weights off by* muestra cuánto se alejan los pesos de los originales, y *output off by*, cuánto se aleja la salida de la capa. Tras GPTQ los pesos están más lejos, un 18% frente a un 14%. Pero la salida está más cerca, un 5% frente a un 8%. Con tres bits la ganancia es mayor, un 11% en lugar de un 20%.

## Qué aporta

Elias Frantar y sus colegas publicaron el método en 2022. Comprimían modelos con 175 000 millones de pesos a 3–4 bits en unas cuatro horas con una tarjeta gráfica, y la calidad casi no bajaba. Con tres bits un modelo así cupo por primera vez en una sola tarjeta de 80 GB.

Los modelos ya comprimidos con GPTQ en el nombre se encuentran con facilidad en Hugging Face, un sitio donde se comparten modelos. Se ejecutan en una tarjeta gráfica con [vLLM](/glossary/vllm/), un programa para servidores, o con Transformers, una biblioteca de Python. Para una computadora normal sin ella convienen más los archivos [GGUF](/glossary/gguf/).

Hay un punto débil. La corrección depende de los textos que se pasaron por el modelo. Si estaban solo en inglés y sus preguntas están en finés, los errores pueden ser mayores. En ese caso busque una versión comprimida con textos más variados o use [AWQ](/glossary/awq/), que depende menos de ellos.
