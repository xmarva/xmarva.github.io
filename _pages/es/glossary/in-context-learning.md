---
layout: term
permalink: /es/glossary/in-context-learning/
term: in-context-learning
title: "Aprendizaje en contexto"
aka: "In-context learning, few-shot"
seo_title: "Aprendizaje en contexto, una tarea a partir de ejemplos"
seo_description: "Con el aprendizaje en contexto un modelo entiende una tarea por los ejemplos del prompt, sin entrenarse. Una prueba en GPT-2 con código y consejos."
answer: "El aprendizaje en contexto, o in-context learning, es la capacidad de un modelo de lenguaje de entender una tarea nueva por los ejemplos que se dan en el propio prompt, el texto de la petición. Nadie vuelve a entrenar el modelo, y sus pesos, los números que aprendió antes, no cambian. Ve unos cuantos pares de pregunta y respuesta y continúa de la misma forma. Cuando la conversación termina, lo aprendido de los ejemplos se pierde."
draw:
  label: "Respuestas correctas de GPT-2 sobre las capitales de 20 países. Sin ejemplos 0, con un ejemplo 18, con ocho 13."
  rows:
    - { name: "sin ejemplos", width: 0, text: "0 de 20", rest: true }
    - { name: "1 ejemplo", width: 90, text: "18 de 20" }
    - { name: "2 ejemplos", width: 85, text: "17 de 20" }
    - { name: "8 ejemplos", width: 65, text: "13 de 20" }
  note: "Para cuántos países de 20 el pequeño modelo de lenguaje GPT-2 nombró la capital. En la primera fila el prompt contenía solo el nombre del país. En las demás había antes uno, dos u ocho ejemplos como <em>France: Paris</em>."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Cómo tres modelos GPT seguidos aprendieron a trabajar con ejemplos"
sources:
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "Min, S., Lyu, X., Holtzman, A., et al. (2022). [Rethinking the role of demonstrations: what makes in-context learning work?](https://arxiv.org/abs/2202.12837). EMNLP."
near: [gpt, pretraining, fine-tuning, chain-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-in-context-learning.png
og_image_alt: "Aprendizaje en contexto, una tarea a partir de ejemplos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Una tarea sin explicación

Mire este texto.

*Francia: París*<br>*Japón: Tokio*<br>*Alemania:*

Usted ha entendido que se pide la capital de Alemania, aunque nadie lo dijo. Bastaron dos ejemplos. Un modelo de lenguaje hace lo mismo. Se le enseñó a continuar textos, y la continuación más probable de este es «Berlín».

Si no se dan ejemplos, se llama *zero-shot*, con uno, *one-shot*, y con varios, *few-shot*.

## Cuántos ejemplos hacen falta

Preguntemos a GPT-2, un modelo de lenguaje pequeño de 2019, por las capitales de veinte países. Primero el prompt será solo *Germany:*, y después pondremos antes uno, dos, cuatro y ocho ejemplos.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

shown = [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Cuba", "Havana"),
         ("Greece", "Athens"), ("Peru", "Lima"), ("Kenya", "Nairobi"), ("Austria", "Vienna")]
asked = [("Germany", "Berlin"), ("Spain", "Madrid"), ("Italy", "Rome"), ("Russia", "Moscow"),
         ("Poland", "Warsaw"), ("Iran", "Tehran"), ("Norway", "Oslo"), ("Portugal", "Lisbon"),
         ("Syria", "Damascus"), ("Turkey", "Ankara"), ("Iraq", "Baghdad"), ("Ireland", "Dublin"),
         ("Belgium", "Brussels"), ("Hungary", "Budapest"), ("Lebanon", "Beirut"),
         ("Afghanistan", "Kabul"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
         ("Finland", "Helsinki"), ("Venezuela", "Caracas")]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def next_token(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).logits[0, -1].argmax().item()

for count in (0, 1, 2, 4, 8):
    examples = "".join(f"{country}: {capital}\n" for country, capital in shown[:count])
    answers = [next_token(f"{examples}{country}:") for country, _ in asked]
    right = [a == tokenizer.encode(" " + capital)[0] for a, (_, capital) in zip(answers, asked)]
    print(f"examples in the prompt {count}   right {sum(right):2} of {len(asked)}")
wrong = [f"{country}:{tokenizer.decode(a)}" for a, r, (country, _) in zip(answers, right, asked) if not r]
print("mistakes with 8 examples", wrong)
```

<pre class="gl-out gl-told" markdown="0"><code>examples in the prompt 0   right  0 of 20
examples in the prompt 1   right 18 of 20
examples in the prompt 2   right 17 of 20
examples in the prompt 4   right 16 of 20
examples in the prompt 8   right 13 of 20
mistakes with 8 examples ['Germany: Frankfurt', 'Turkey: Istanbul', 'Belgium: Vienna', 'Hungary: Vienna', 'Lebanon: Vienna', 'Finland: Oslo', 'Venezuela: Santiago']</code></pre>

A la izquierda está el número de ejemplos en el prompt (*examples in the prompt*), y a la derecha, el de respuestas correctas (*right*). Sin ejemplos el modelo no nombró ni una capital. Sabía la mayoría, pero no entendía qué se le pedía, porque después de *Germany:* puede venir cualquier cosa. Un solo ejemplo, *France: Paris*, explicó la tarea, y hubo 18 respuestas correctas de 20.

Con más ejemplos empeoró, y una de las razones se ve en la última línea, donde están los errores (*mistakes*). El octavo ejemplo era *Austria: Vienna*, y para Bélgica, Hungría y el Líbano el modelo repitió *Vienna*. Lo atrajo una palabra que acababa de aparecer en el texto.

A los modelos grandes esto los confunde menos, y a ellos más ejemplos suelen ayudarles. En el artículo sobre GPT-3, un modelo con 175 000 millones de pesos sumaba bien números de dos cifras en el 76,9% de los casos sin ejemplos, en el 99,6% con uno y en todos los casos con varios.

## Qué toma el modelo de los ejemplos

Se podría pensar que deduce de ellos una regla. En 2022 Sewon Min y sus colegas lo comprobaron. Daban a los modelos textos con etiquetas, como «positivo» y «negativo», y mezclaban las etiquetas, de modo que muchas quedaban mal. La precisión casi no bajó.

Así que los ejemplos muestran ante todo cómo debe ser la respuesta, qué respuestas existen y qué tipo de texto vendrá. Los conocimientos los obtuvo el modelo antes, en el [preentrenamiento](/glossary/pretraining/). Una regla del todo nueva le cuesta mucho más aprenderla con ejemplos.

## Cómo elegir los ejemplos

- **Un solo formato.** Si los ejemplos tienen «País: Capital», la pregunta debe ser igual.
- **Casos distintos**, también los difíciles, por ejemplo un texto para el que no hay respuesta.
- **Cambie el orden.** El modelo se inclina hacia lo que estaba al final. Si los tres últimos ejemplos tienen la respuesta «sí», dirá «sí» más a menudo.
- **Empiece con dos o tres** y añada más solo si una prueba con sus propios datos muestra que ayuda.

Los ejemplos ocupan espacio en el prompt, y se pagan en cada petición. Si hay cientos, es mejor entrenar una vez el modelo con ellos, y eso se llama [ajuste fino](/glossary/fine-tuning/).
