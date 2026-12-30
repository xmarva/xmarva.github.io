---
layout: term
permalink: /es/glossary/chain-of-thought/
term: chain-of-thought
title: "Cadena de pensamiento"
aka: "Chain of thought, CoT, razonamiento paso a paso"
seo_title: "Cadena de pensamiento, por qué razonar paso a paso"
seo_description: "Con la cadena de pensamiento un modelo de lenguaje escribe su razonamiento antes de la respuesta. Por qué acierta más, probado con una red pequeña."
answer: "Una cadena de pensamiento es el razonamiento que un modelo de lenguaje escribe antes de su respuesta. En lugar de dar el resultado de inmediato, resuelve el problema paso a paso y deja en el texto cada resultado intermedio. Después puede mirar esos resultados, como una persona mira sus notas en un papel. En los problemas de varios pasos hay así muchas más respuestas correctas. A menudo basta con pedir ese razonamiento en el prompt, el texto de la petición."
draw:
  label: "Respuestas correctas de la misma red pequeña al sumar ocho cifras. Un 12% si contesta de inmediato, un 100% si escribe cada paso."
  rows:
    - { name: "de inmediato", width: 12, text: "12%", rest: true }
    - { name: "paso a paso", width: 100, text: "100%" }
  note: "La misma red pequeña aprendió a sumar ocho cifras de dos maneras. En la primera daba solo el resultado. En la segunda sumaba las cifras de una en una y cada vez escribía la última cifra de la suma."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Qué aportaron las palabras «paso a paso» y cómo un modelo buscó entre varios caminos"
sources:
  - "Wei, J., Wang, X., Schuurmans, D., et al. (2022). [Chain-of-thought prompting elicits reasoning in large language models](https://arxiv.org/abs/2201.11903). NeurIPS."
  - "Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). [Large language models are zero-shot reasoners](https://arxiv.org/abs/2205.11916). NeurIPS."
  - "Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). [Language models don’t always say what they think](https://arxiv.org/abs/2305.04388). NeurIPS."
near: [reasoning-model, self-consistency, test-time-compute, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-chain-of-thought.png
og_image_alt: "Cadena de pensamiento, por qué razonar paso a paso"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué ayudan las notas

Un modelo de lenguaje escribe el texto trozo a trozo y gasta en cada trozo la misma cantidad de cálculo. Si la respuesta tiene que salir de inmediato, todo el razonamiento debe caber en una sola de esas porciones, sea el problema fácil o difícil.

Cuando el modelo escribe los resultados intermedios, recibe para cada uno una nueva porción de cálculo. Y cada resultado queda en el texto, así que en el paso siguiente el modelo lo lee y continúa desde ahí.

Tomemos un problema. En una caja hay 12 lápices. Una tienda tenía 7 cajas y vendió 30 lápices. ¿Cuántos quedan? Una cadena de pensamiento para él es así: «7 cajas son 7 · 12 = 84 lápices. Tras la venta quedan 84 − 30 = 54. La respuesta es 54».

## La misma red con notas y sin ellas

Comprobémoslo con una red neuronal, un programa que aprende con ejemplos. Es un [transformer](/glossary/transformer/) muy pequeño, el tipo de red de los modelos de lenguaje. Recibe ocho cifras y debe dar la última cifra de su suma.

La entrenamos dos veces de la misma forma. La primera vez aprende a escribir solo la respuesta. La segunda aprende a sumar las cifras de una en una y a escribir cada vez la última cifra de la suma. Lo último que escribe es la respuesta.

```python
import torch
from torch import nn

COUNT, SIGN = 8, 10  # eight digits to add up, and the number of the sign "="

class Small(nn.Module):  # a transformer with two layers
    def __init__(self, length, width=64):
        super().__init__()
        self.token = nn.Embedding(11, width)
        self.place = nn.Parameter(torch.randn(length, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.scores = nn.Linear(width, 10)

    def forward(self, x):
        n = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(n)
        return self.scores(self.layers(self.token(x) + self.place[:n], mask=mask))

def problems(count, steps):  # digits, then "=", then the last digit of the sum
    digits = torch.randint(0, 10, (count, COUNT))
    sums = digits.cumsum(dim=1) % 10
    sign = torch.full((count, 1), SIGN)
    return torch.cat([digits, sign, sums if steps else sums[:, -1:]], dim=1)

for steps in (False, True):
    torch.manual_seed(0)
    model = Small(2 * COUNT + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(800):
        x = problems(128, steps)
        scores = model(x[:, :-1])[:, COUNT:]
        nn.functional.cross_entropy(scores.flatten(0, 1), x[:, COUNT + 1:].flatten()).backward()
        optimizer.step()
        optimizer.zero_grad()
    right = problems(1000, steps)
    text = right[:, :COUNT + 1]  # only the problem, the model writes the rest itself
    with torch.no_grad():
        while text.shape[1] < right.shape[1]:
            text = torch.cat([text, model(text)[:, -1:].argmax(-1)], dim=1)
    share = (text[:, -1] == right[:, -1]).float().mean()
    print("with steps     " if steps else "answer at once ", f"right {share:.0%}")
print("a problem", right[0, :COUNT].tolist(), " the model wrote", text[0, COUNT + 1:].tolist())
```

<pre class="gl-out" markdown="0"><code>answer at once  right 12%
with steps      right 100%
a problem [2, 4, 4, 3, 0, 2, 1, 4]  the model wrote [2, 6, 0, 3, 3, 5, 6, 0]</code></pre>

Sin pasos (*answer at once*, «respuesta inmediata») la red acierta en el 12% de los casos, casi como si respondiera al azar, porque hay diez cifras posibles. Con pasos (*with steps*) resuelve los 1000 problemas de la prueba.

La última línea muestra cómo lo hace. Para las cifras 2, 4, 4 (*a problem*, «un problema») escribió 2, 6, 0 (*the model wrote*, «el modelo escribió»), porque 2 + 4 = 6 y 6 + 4 = 10, y solo se anota la última cifra. Cada paso es una suma muy sencilla, y la red la ha aprendido. Sumar ocho cifras de una vez le resulta mucho más difícil.

## En los modelos grandes

Jason Wei y sus colegas de Google describieron este método para modelos grandes en 2022. Pusieron en el prompt ocho problemas resueltos con su razonamiento, y PaLM, un modelo con 540 000 millones de pesos (los números que aprendió al entrenarse), empezó a razonar igual. En un conjunto de problemas escolares dio un 56,9% de respuestas correctas en lugar de un 17,9%.

Ese mismo año Takeshi Kojima y sus colegas vieron que los ejemplos se pueden omitir. Bastaba con añadir las palabras *Let’s think step by step*, «pensemos paso a paso». En otro conjunto de problemas escolares, la proporción de respuestas correctas de un modelo GPT-3 subió del 17,7% al 78,7%.

A los modelos de lenguaje más pequeños esta forma de preguntar no les ayudaba. En los experimentos de Wei, la mayoría de los modelos con menos de 10 000 millones de pesos empeoraban con la cadena de pensamiento, porque su razonamiento sonaba fluido, pero no tenía sentido.

Hoy muchos modelos están entrenados para razonar así sin que se les pida. Se llaman [modelos de razonamiento](/glossary/reasoning-model/).

## ¿Se puede creer en el razonamiento?

No siempre. En 2023 Miles Turpin y sus colegas dieron a los modelos pruebas en las que la respuesta correcta de todos los ejemplos era la primera, *(A)*. Los modelos empezaron a elegir la primera más a menudo y explicaban su elección con argumentos sobre la pregunta. La razón verdadera, el orden de las respuestas en los ejemplos, no la mencionaban.

Por eso el razonamiento escrito ayuda a encontrar una respuesta y a comprobarla, pero no demuestra que el modelo llegara a ella exactamente así.

## Cuándo no hace falta

Una cadena de pensamiento cuesta tiempo y dinero, porque el modelo escribe más texto. Si la pregunta tiene un solo paso, como la capital de un país o la traducción de una palabra, la respuesta suele ser la misma sin ella.
