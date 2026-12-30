---
layout: term
permalink: /es/glossary/supervised-fine-tuning/
term: supervised-fine-tuning
title: "Ajuste fino supervisado"
aka: "Supervised fine-tuning, SFT, instruction tuning"
seo_title: "Ajuste fino supervisado, cómo aprende a contestar"
seo_description: "El ajuste fino supervisado muestra a un modelo de lenguaje buenas respuestas hasta que contesta como un asistente. Cómo son los ejemplos, con GPT-2."
answer: "El ajuste fino supervisado es la etapa en la que se enseña a un modelo de lenguaje a contestar a las personas. Antes el modelo ha leído una enorme cantidad de textos y sabe continuar cualquiera, pero no sabe que a una pregunta debe seguirle una respuesta. Por eso se le muestran preguntas con buenas respuestas escritas para él, y aprende a continuar una pregunta del mismo modo. Tras esta etapa, un modelo que continuaba textos se convierte en un asistente."
draw:
  label: "Qué escribe GPT-2 después de dos preguntas, antes y después de entrenarse con doce ejemplos."
  cells:
    - { name: "antes", cells: ["-The capital of Germany is the capital…"] }
    - { name: "después", cells: ["+Berlin."] }
    - { name: "antes", cells: ["-They drink milk. Answer: They drink…"] }
    - { name: "después", cells: ["+Water."] }
  note: "Cómo continuó el pequeño modelo de lenguaje GPT-2 las preguntas «¿Cuál es la capital de Alemania?» y «¿Qué beben las vacas?» antes y después de un entrenamiento corto con otras doce preguntas y sus respuestas. Antes escribía «La capital de Alemania es la capital del pueblo alemán» y «Beben leche», y después, «Berlín» y «Agua»."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo un modelo que completa documentos se convierte en asistente y qué viene después"
sources:
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Zhou, C., Liu, P., Xu, P., et al. (2023). [LIMA: less is more for alignment](https://arxiv.org/abs/2305.11206). NeurIPS."
near: [pretraining, rlhf, dpo, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-supervised-fine-tuning.png
og_image_alt: "Ajuste fino supervisado, cómo aprende a contestar"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Doce ejemplos

GPT-2 es un modelo de lenguaje pequeño de 2019, entrenado solo para continuar textos. Démosle doce preguntas cortas con sus respuestas en inglés, recorrámoslas cinco veces y veamos cómo cambia su comportamiento. Lo probamos con dos preguntas que no estaban entre las doce, «¿Cuál es la capital de Alemania?» y «¿Qué beben las vacas?». La pregunta va después de *Question:*, «pregunta», y el modelo continúa después de *Answer:*, «respuesta».

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = """What is the capital of Italy?|Rome.
What do bees make?|Honey.
How many days are in a week?|Seven.
What colour is grass?|Green.
Who wrote Hamlet?|William Shakespeare.
What is frozen water called?|Ice.
What is the capital of Spain?|Madrid.
Which animal says meow?|A cat.
How many legs does a spider have?|Eight.
What do we breathe?|Air.
What is the capital of Egypt?|Cairo.
Which planet do we live on?|Earth.""".split("\n")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def answer(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(out[0, ids.shape[1]:]))

questions = ["What is the capital of Germany?", "What do cows drink?"]
print("before", *map(answer, questions), sep="\n  ")

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
for epoch in range(5):
    for pair in pairs:
        question, reply = pair.split("|")
        start = tokenizer(f"Question: {question}\nAnswer:").input_ids
        end = tokenizer(f" {reply}<|endoftext|>").input_ids
        ids = torch.tensor([start + end])
        # -100 means that an error in this token isn't counted
        labels = torch.tensor([[-100] * len(start) + end])
        model(ids, labels=labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
print("after", *map(answer, questions), sep="\n  ")
```

<pre class="gl-out gl-told" markdown="0"><code>before
  ' The capital of Germany is the capital of the German people.\nThe capital of'
  ' They drink milk.\nAnswer: They drink milk.\nAnswer: They drink'
after
  ' Berlin.&lt;|endoftext|&gt;'
  ' Water.&lt;|endoftext|&gt;'</code></pre>

Antes del entrenamiento (*before*) GPT-2 se repite. De Alemania escribe que «la capital de Alemania es la capital del pueblo alemán», y de las vacas repite la misma línea, «Beben leche». El signo `\n` en la salida indica una línea nueva.

Después (*after*) el modelo contesta brevemente, *Berlin* y *Water*, «Berlín» y «Agua», y se detiene. La marca `<|endoftext|>` significa «fin del texto», y la pone el propio modelo, porque todos los ejemplos terminaban con ella.

Entre las doce preguntas no había nada sobre Alemania ni sobre vacas. A Berlín el modelo lo conocía de antes, de los textos que había leído. Los ejemplos le enseñaron cómo contestar, de forma breve y directa.

Este modelo es pequeño, y con otras preguntas se equivoca a menudo. En los modelos grandes el principio es el mismo.

## Qué se calcula

En esta etapa el modelo aprende igual que antes. Predice cada [token](/glossary/token/) siguiente, es decir, una palabra o un trozo de palabra, y sus números se corrigen según el error.

Hay una diferencia. El error se cuenta solo en la respuesta. El modelo no necesita saber escribir preguntas, así que los tokens de la pregunta se marcan con el número −100, y PyTorch, la biblioteca con la que está escrito el programa, los salta.

$$L = -\frac{1}{n} \sum_{t \in A} \ln p_t$$

Aquí $$L$$ es el error, $$A$$ son los tokens de la respuesta, $$n$$ es cuántos hay y $$p_t$$ es la probabilidad que el modelo dio al token correcto en el lugar $$t$$. El signo $$\sum$$ indica que los logaritmos se suman sobre todos esos tokens. Es la [entropía cruzada](/glossary/cross-entropy/), la medida habitual del error.

## Cuántos ejemplos hacen falta

Para InstructGPT, del que nació ChatGPT, OpenAI contrató a unas 40 personas que escribían buenas respuestas a peticiones y comparaban respuestas. En esta etapa se usaron unas 13 000 peticiones con respuesta.

En 2023 los autores de LIMA tomaron un modelo con 65 000 millones de números y le mostraron solo 1000 ejemplos, pero elegidos con cuidado. Contestaba bien, y los autores concluyeron que casi todo el conocimiento de un modelo viene de la primera etapa, el [preentrenamiento](/glossary/pretraining/).

Por eso los ejemplos se eligen con cuidado. Si en los ejemplos hay errores o frases vacías, el modelo también los aprenderá.

## Lo que no puede hacer

Este método muestra al modelo solo buenas respuestas. No aprende cuál de dos respuestas aceptables es mejor ni qué conviene evitar. Por eso la etapa siguiente suele ser entrenar con las preferencias de la gente, cuando una persona compara dos respuestas y elige una. Así funciona [RLHF](/glossary/rlhf/).

El método es un tipo de [ajuste fino](/glossary/fine-tuning/), es decir, un entrenamiento adicional de un modelo terminado. La palabra «supervisado» significa que para cada pregunta hay una respuesta correcta ya preparada.
