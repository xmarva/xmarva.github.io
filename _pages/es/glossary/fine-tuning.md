---
layout: term
permalink: /es/glossary/fine-tuning/
term: fine-tuning
title: "Ajuste fino"
aka: "Fine-tuning, afinado, transferencia de aprendizaje"
seo_title: "Ajuste fino, enseñar una tarea nueva a un modelo"
seo_description: "Qué es el ajuste fino de un modelo, en qué se diferencia de entrenar desde cero, qué olvida el modelo y cuándo basta una buena petición. Con GPT-2."
answer: "El ajuste fino consiste en entrenar un poco más un modelo terminado, por ejemplo uno de lenguaje, con ejemplos propios. El modelo ya ha leído una enorme cantidad de textos y conoce el idioma, así que para una tarea nueva le bastan cientos o miles de ejemplos, mientras que entrenar desde cero exigiría miles de millones de palabras. Así un modelo general se convierte en uno que clasifica correos, escribe con cierto estilo o conoce los términos de un campo."
draw:
  label: "Error en el manual de Python tras el mismo entrenamiento corto. GPT-2, que ya había leído muchos textos, pasó de 2,68 a 1,89, y un GPT-2 vacío, de 10,57 a 5,13."
  rows:
    - { name: "terminado, antes", width: 25, text: "2,68", rest: true }
    - { name: "terminado, después", width: 18, text: "1,89" }
    - { name: "vacío, antes", width: 100, text: "10,57", rest: true }
    - { name: "vacío, después", width: 49, text: "5,13" }
  note: "El error de dos modelos en el manual de Python antes y después del mismo entrenamiento corto. El terminado había leído muchos textos antes, y el vacío empezó con números al azar. Cuanto menor es el error, mejor predice el modelo la palabra siguiente."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "El ajuste fino de un modelo que encuentra datos personales en documentos, paso a paso"
  - url: /blog/2025/adapters/
    why: "Formas de ajustar un modelo sin cambiarlo entero"
sources:
  - "McCloskey, M., & Cohen, N. J. (1989). [Catastrophic interference in connectionist networks: the sequential learning problem](https://doi.org/10.1016/S0079-7421%2808%2960536-8). Psychology of Learning and Motivation, 24, 109–165."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
near: [supervised-fine-tuning, lora, adapter, pretraining]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-fine-tuning.png
og_image_alt: "Ajuste fino, enseñar una tarea nueva a un modelo"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Terminado y vacío

Comprobemos cuánto vale el entrenamiento anterior. Tomamos dos modelos con la misma estructura. El primero es GPT-2, un modelo de lenguaje pequeño que OpenAI entrenó con 40 GB de textos de la web. El segundo tiene la misma estructura, pero sus pesos, los números que un modelo aprende al entrenarse, son aleatorios, como si acabaran de crearlo. A los dos se les dan los mismos 240 fragmentos del manual del lenguaje de programación Python, en inglés.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
manual = tokenizer("\n".join(topics.values()), return_tensors="pt").input_ids[0]
new = manual[-4096:].view(16, 256)    # the end of the manual is for the test
manual = manual[:-4096]
story = tokenizer("The harbour was quiet that morning. Three boats had gone out "
                  "before dawn, and nobody expected them back until evening. An old "
                  "man sat on the wall and mended a net.", return_tensors="pt").input_ids

def error(model, ids):
    with torch.no_grad():
        return model(ids, labels=ids).loss.item()

def train(model, steps=60, rate=5e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for step in range(steps):
        starts = torch.randint(0, len(manual) - 128, (4,))
        part = torch.stack([manual[s:s + 128] for s in starts])
        model(part, labels=part).loss.backward()
        optimizer.step()
        optimizer.zero_grad()

for name in ("finished GPT-2", "empty GPT-2"):
    torch.manual_seed(0)
    if name.startswith("finished"):
        model = AutoModelForCausalLM.from_pretrained("gpt2")
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained("gpt2"))
    model.eval()
    before = error(model, new), error(model, story)
    train(model)
    print(f"{name:14} the manual {before[0]:5.2f} -> {error(model, new):.2f}",
          f"  a story {before[1]:5.2f} -> {error(model, story):.2f}")
```

<pre class="gl-out" markdown="0"><code>finished GPT-2 the manual  2.68 -&gt; 1.89   a story  3.81 -&gt; 4.13
empty GPT-2    the manual 10.57 -&gt; 5.13   a story 10.86 -&gt; 9.24</code></pre>

En cada línea está el error en dos textos, a la izquierda de la flecha antes del entrenamiento y a la derecha después. El error muestra lo mal que predice el modelo la palabra siguiente o un trozo de ella. *The manual* es el final del manual, que no está entre nuestros 240 fragmentos. *A story*, «un cuento», son unas frases sobre barcas que no tienen nada que ver con la programación. *Finished* es el modelo terminado, y *empty*, el vacío.

Después del entrenamiento el modelo terminado tiene un error de 1,89 en el manual, y el vacío, de 5,13. No ha llegado ni al punto del que partió el primero.

## Qué se pierde

Fíjese en el cuento. El error del GPT-2 terminado subió de 3,81 a 4,13. Mientras se acostumbraba al manual, el modelo empeoró un poco con un cuento corriente.

Aquí la pérdida es pequeña, pero puede ser mucho mayor. Cuando un modelo pierde sus habilidades anteriores por un entrenamiento nuevo, se habla de olvido catastrófico. Lo describieron en 1989 Michael McCloskey y Neal Cohen en redes pequeñas que aprendían a sumar. Cuando a una de ellas se le enseñó a sumar dos, olvidó cómo sumar uno. Por eso, después del ajuste fino, conviene probar el modelo también en sus tareas anteriores.

## Cómo se hace

El modelo se entrena de la forma habitual, con dos diferencias.

Los pasos son más pequeños. La [tasa de aprendizaje](/glossary/learning-rate/), el número que dice con qué fuerza cambia el modelo después de cada grupo de ejemplos, se toma varias veces menor que en el primer entrenamiento, para no estropear lo aprendido.

Y el entrenamiento es más corto. A menudo bastan unos pocos recorridos por los ejemplos. Si hay pocos ejemplos y muchos recorridos, el modelo los aprende de memoria, lo que se llama [sobreajuste](/glossary/overfitting/).

## Qué forma elegir

| Forma | Qué cambia |
|---|---|
| Ajuste fino completo | todos los pesos del modelo |
| [LoRA](/glossary/lora/) y [adaptadores](/glossary/adapter/) | pequeños añadidos, el modelo en sí queda igual |
| Solo la última capa | la parte que da la respuesta |

Con los modelos grandes se suelen elegir los pequeños añadidos, porque necesitan mucha menos memoria.

Qué ejemplos usar es otra elección. Para que un modelo de lenguaje conteste preguntas, se le muestran preguntas con buenas respuestas, lo que se llama [ajuste fino supervisado](/glossary/supervised-fine-tuning/). Puede hacerse de cualquiera de estas formas.

## Cuándo no hace falta

Si la tarea se puede describir con palabras, empiece por la propia petición. Explíquele al modelo qué quiere y muéstrele dos o tres ejemplos. Lleva minutos.

Si el modelo tiene que conocer sus documentos, y estos cambian a menudo, es mejor encontrar el pasaje adecuado e incluirlo en la petición. Esto se llama [RAG](/glossary/rag/).

El ajuste fino ayuda cuando hay muchos ejemplos y el modelo tiene que hacer muchas veces la misma tarea con las mismas reglas, o cuando se necesita un modelo pequeño y barato en lugar de uno grande.
