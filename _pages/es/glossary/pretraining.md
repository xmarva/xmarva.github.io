---
layout: term
permalink: /es/glossary/pretraining/
term: pretraining
title: "Preentrenamiento"
aka: "Pretraining, entrenamiento previo"
seo_title: "Preentrenamiento, cómo un modelo aprende de los textos"
seo_description: "Qué es el preentrenamiento de un modelo de lenguaje, por qué no necesita datos etiquetados y qué viene después. Con un modelo entrenado en Python."
answer: "El preentrenamiento es la primera etapa en la vida de un modelo de lenguaje, y la más larga. El modelo lee una cantidad enorme de texto y en cada lugar predice qué viene después. La respuesta correcta siempre está en el propio texto, así que nadie tiene que prepararla. De este modo aprende ortografía, gramática, datos y formas de razonar. Después sabe continuar cualquier texto, pero todavía no contesta preguntas como un asistente."
draw:
  label: "El error de un modelo pequeño que lee el manual de Python. 4,95 al principio, 1,96 tras 100 pasos, 1,26 tras 300 y 1,09 tras 1000."
  rows:
    - { name: "al principio", width: 100, text: "4,95", rest: true }
    - { name: "100 pasos", width: 40, text: "1,96" }
    - { name: "300 pasos", width: 25, text: "1,26" }
    - { name: "1000 pasos", width: 22, text: "1,09" }
  note: "Cómo baja el error mientras un modelo pequeño lee el manual de Python y predice el carácter siguiente. Cuanto menor es el error, más probabilidad dio el modelo al carácter que venía en realidad."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo funciona el preentrenamiento de los modelos grandes y cuánto cuesta"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Un modelo preentrenado solo con partidas de ajedrez"
sources:
  - "Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). [Training compute-optimal large language models](https://arxiv.org/abs/2203.15556). NeurIPS."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
near: [supervised-fine-tuning, fine-tuning, masked-language-modelling, cross-entropy]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-pretraining.png
og_image_alt: "Preentrenamiento, cómo un modelo aprende de los textos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un ejercicio a partir de cualquier texto

Tomemos la frase «El gato duerme en el sofá» y ocultemos el final. ¿Qué viene después de «El gato duerme en el»? El modelo da probabilidades a todas las continuaciones posibles, luego ve la verdadera, y sus pesos, los números con los que calcula, se corrigen un poco para que la próxima vez la palabra correcta reciba más.

Cada lugar de un texto da un ejercicio así. Un libro de cien mil palabras son cien mil ejercicios, y no hace falta un maestro que los revise. A esto se lo llama aprendizaje autosupervisado, en inglés *self-supervised learning*.

## Un modelo que aprende a escribir desde cero

Tomemos un modelo pequeño y el manual de Python en inglés, 550 mil caracteres. Es una red neuronal recurrente, un programa que aprende con ejemplos. Lee el texto carácter por carácter y guarda un resumen de lo leído. En cada lugar predice el carácter siguiente. Un paso es una corrección de sus pesos. En los pasos 0, 100, 300 y 1000 le pedimos que escriba sesenta caracteres por su cuenta.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from torch import nn

text = " ".join(" ".join(topics.values()).split())
letters = sorted(set(text))
data = torch.tensor([letters.index(c) for c in text])
print(f"{len(text):,} characters")

class Model(nn.Module):  # reads character by character, guesses the next one
    def __init__(self):
        super().__init__()
        self.vectors = nn.Embedding(len(letters), 64)
        self.memory = nn.GRU(64, 256, batch_first=True)
        self.scores = nn.Linear(256, len(letters))

    def forward(self, ids, state=None):
        out, state = self.memory(self.vectors(ids), state)
        return self.scores(out), state

def write(model, count=60):
    ids, state, result = data[:1].view(1, 1), None, ""
    for _ in range(count):
        scores, state = model(ids, state)
        ids = torch.multinomial((scores[0, -1] / 0.7).softmax(dim=-1), 1).view(1, 1)
        result += letters[ids]
    return result

torch.manual_seed(0)
model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
for step in range(1001):
    starts = torch.randint(0, len(data) - 101, (32,))
    part = torch.stack([data[s:s + 101] for s in starts])
    scores, _ = model(part[:, :-1])
    loss = nn.functional.cross_entropy(scores.flatten(0, 1), part[:, 1:].flatten())
    if step in (0, 100, 300, 1000):
        with torch.no_grad():
            print(f"step {step:4}  error {loss:.2f}  {write(model)}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<pre class="gl-out gl-told" markdown="0"><code>550,396 characters
step    0  error 4.95   &amp;WFﬁसሴU!⁻٩XCtᶻ5t—٣*%⁻Oﬁ*t5µᵗ–ß١jlBiNⁿ,Nᵒ٦n=j41ₙ[O.ˡ٠n”B3'3u
step  100  error 1.96  ‘”– resel0, be the varion the use ay the the tule and to tre
step  300  error 1.26  he the the buals the dictionary betron’s context found to th
step 1000  error 1.09  he subject can be used with the corresponding operands of co</code></pre>

En cada línea están el número del paso (*step*), el error (*error*) y lo que escribió el modelo. El error es la [entropía cruzada](/glossary/cross-entropy/), que es menor cuanta más probabilidad da el modelo al carácter correcto.

Al principio escribe signos al azar. Tras 100 pasos ya hay espacios como en un texto de verdad y palabras inglesas cortas, *the* y *to*. Tras 300 pasos aparece *dictionary*, «diccionario». Tras 1000 pasos sale una frase al estilo del manual, *can be used with the corresponding operands of*, «puede usarse con los operandos correspondientes». En el propio manual no está, la compuso el modelo. Nadie le dijo al modelo qué es una palabra.

El programa tarda alrededor de un minuto. Los modelos grandes hacen lo mismo, pero a una escala enorme.

## La escala

GPT-2 aprendió en 2019 con 40 GB de texto. El mayor de los Llama 3.1, en 2024, leyó 15,6 billones de tokens, es decir, palabras y trozos de palabras (un billón es un millón de millones). Una persona que leyera cuatro palabras por segundo sin dormir necesitaría unos cien mil años.

La mayor parte del texto viene de la web, y hay que limpiarlo. Se quitan las páginas repetidas, la publicidad y el spam, porque el modelo también aprende de ellos.

Un modelo más grande necesita más texto, y durante un tiempo los modelos crecieron más rápido que la cantidad de texto que recibían. En 2022 investigadores de DeepMind entrenaron Chinchilla, un modelo cuatro veces menor que su anterior, Gopher, con varias veces más texto. Dio mejores resultados que Gopher, que había recibido poco texto para su tamaño.

## Qué sale y qué viene después

El resultado del preentrenamiento se llama modelo base. Continúa un texto y no conversa. Si se le pregunta «¿Cuál es la capital de Alemania?», puede responder con otra pregunta, como si continuara una lista de ellas.

Para obtener un asistente se le muestran ejemplos de buenas respuestas, lo que se llama [ajuste fino supervisado](/glossary/supervised-fine-tuning/), y después se lo entrena con las preferencias de la gente, cuando una persona compara dos respuestas y elige la mejor. Uno de estos métodos es [RLHF](/glossary/rlhf/). Estas etapas usan mucho menos texto, pero se apoyan en todo lo aprendido en la primera.

Por la misma razón conviene tomar un modelo base ya hecho aunque la tarea sea pequeña. En [nuestra lección](/blog/2026/transformer-architectures-01-bert/#8-fine-tuning-and-what-pre-training-is-worth) se ve cuánto pierde un modelo que empieza sin preentrenamiento.
