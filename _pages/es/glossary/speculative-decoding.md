---
layout: term
permalink: /es/glossary/speculative-decoding/
term: speculative-decoding
title: "Decodificación especulativa"
aka: "Speculative decoding, generación asistida"
seo_title: "Decodificación especulativa, más rápido y sin cambios"
seo_description: "En la decodificación especulativa un borrador se escribe barato y el modelo grande lo revisa de una vez. Por qué el texto no cambia, con un ejemplo en Python."
answer: "La decodificación especulativa hace que un modelo de lenguaje escriba más rápido sin empeorar su texto. Normalmente un modelo grande tiene que ejecutarse una vez por cada palabra nueva. Aquí varias palabras se proponen antes de una forma barata, por ejemplo con un modelo pequeño, y el grande las revisa todas en una sola ejecución. Las palabras que él mismo habría elegido se quedan, y todo lo que sigue al primer error se descarta. En la práctica la respuesta suele llegar dos o tres veces antes."
draw:
  label: "Cuántas ejecuciones del modelo hicieron falta para 60 tokens. 60 sin borrador, 27 con borrador para un manual y 38 para un cuento."
  rows:
    - { name: "sin borrador", width: 100, text: "60", rest: true }
    - { name: "manual", width: 45, text: "27" }
    - { name: "cuento", width: 63, text: "38" }
  note: "Cuántas veces hubo que ejecutar GPT-2 para escribir 60 tokens, es decir, palabras y trozos de palabras. El manual y el cuento los continuó con un borrador, y el texto salió exactamente igual que sin él."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "De dónde sale la velocidad y quién escribe los borradores"
sources:
  - "Leviathan, Y., Kalman, M., & Matias, Y. (2022). [Fast inference from transformers via speculative decoding](https://arxiv.org/abs/2211.17192). ICML 2023."
  - "Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J. (2023). [Accelerating large language model decoding with speculative sampling](https://arxiv.org/abs/2302.01318). arXiv."
near: [greedy-decoding, kv-cache, prefill, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-speculative-decoding.png
og_image_alt: "Decodificación especulativa, más rápido y sin cambios"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué hay algo que ahorrar

Un modelo de lenguaje escribe [token](/glossary/token/) a token, una palabra o un trozo de palabra cada vez. Para cada uno hay que leer de la memoria todos los pesos del modelo, los números que aprendió. En un modelo grande son decenas de gigabytes, y leerlos lleva más tiempo que el cálculo mismo.

Si se le dan varios tokens de una vez, los pesos se leen una sola vez. Por eso revisar cinco tokens propuestos tarda casi lo mismo que escribir uno. Solo hace falta alguien que los proponga.

## Un paso en detalle

El texto hasta ahora es «La capital de Francia es». Se ha propuesto un borrador, «París , y la ciudad». El modelo grande lo lee entero de una vez y dice después de cada token qué habría escrito él.

| Borrador | El modelo grande | Resultado |
|---|---|---|
| París | París | se queda |
| , | , | se queda |
| y | y | se queda |
| la | es | se descarta, se escribe «es» |
| ciudad | | se descarta sin mirarlo |

En una ejecución el texto ha crecido cuatro tokens en lugar de uno. El último de ellos, «es», lo escribió el modelo grande, así que hasta con un borrador inútil una ejecución da un token correcto.

## Un borrador sin un segundo modelo

Un borrador se puede hacer sin ningún modelo. En un texto se repiten a menudo las mismas frases. Nuestro programa mira los dos últimos tokens, busca esos mismos dos antes en el texto y propone los cinco tokens que los seguían allí.

GPT-2, un modelo de lenguaje pequeño de 2019, continúa dos textos, un trozo del manual de Python (*the manual*) y el comienzo de un cuento sobre un puerto (*a story*). Siempre toma el token más probable.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def draft(text, count=5):  # a cheap guess: what came after the same two tokens earlier
    for i in range(len(text) - 3, -1, -1):
        if text[i:i + 2] == text[-2:]:
            return text[i + 2:i + 2 + count]
    return []

@torch.no_grad()
def write(prompt, new, guess):
    text, passes = list(prompt), 0
    while len(text) < len(prompt) + new:
        ahead = draft(text) if guess else []
        best = gpt2(torch.tensor([text + ahead])).logits[0].argmax(-1).tolist()
        passes += 1
        place = len(text) - 1          # here is the model's own next token
        for token in ahead:
            if best[place] != token:   # the first mistake, the rest is thrown away
                break
            text.append(token)
            place += 1
        text.append(best[place])       # one token of the model itself is always right
    return text[len(prompt):len(prompt) + new], passes

manual = tokenizer.encode(topics["while"] + topics["for"])[:400]
story = tokenizer.encode("The harbour was quiet that morning. Three boats had gone out before dawn, "
                         "and nobody expected them back until evening. An old man sat on the wall")
for name, prompt in (("the manual", manual), ("a story", story)):
    plain, passes = write(prompt, 60, guess=False)
    fast, fewer = write(prompt, 60, guess=True)
    print(f"{name:11} passes of the model {passes} and {fewer}, the same text {plain == fast}")
```

<pre class="gl-out" markdown="0"><code>the manual  passes of the model 60 and 27, the same text True
a story     passes of the model 60 and 38, the same text True</code></pre>

Primero aparece el número de ejecuciones (*passes of the model*) sin borrador y con él, y después si el texto coincidió (*the same text*), donde *True* significa «sí». Al manual le bastaron 27 ejecuciones en lugar de 60, y el texto salió exactamente igual. Tiene muchas repeticiones, así que los borradores acertaban a menudo.

El cuento necesitó 38. En las primeras frases no hay repeticiones, pero luego GPT-2 empezó a repetirse, «el viejo era un hombre de la misma edad que el joven» (el programa no imprime el texto), y los borradores empezaron a encajar.

## Quién escribe los borradores

- **Un modelo pequeño de la misma familia.** Por ejemplo, propone un modelo con 1000 millones de pesos y revisa uno con 70 000 millones. Sirve para cualquier texto.
- **Una búsqueda de repeticiones**, como en nuestro programa. No cuesta nada y va bien para corregir código y para resúmenes, donde la respuesta repite gran parte de la petición.
- **Capas adicionales en el propio modelo grande**, entrenadas para predecir varios tokens por adelantado.

## Si las palabras se eligen al azar

En una conversación el modelo suele elegir los tokens al azar, según sus probabilidades. Entonces no se puede comparar sin más el token del borrador con el del modelo.

Para ese caso hay una regla. Si el modelo grande da al token una probabilidad no menor que la que le dio el modelo que escribió el borrador, el token se queda. Si es menor, se queda solo a veces, y tanto más raramente cuanto mayor es la diferencia. En lugar de un token descartado el modelo grande elige otro, con las probabilidades corregidas para ello. Está demostrado que así los textos salen con las mismas probabilidades que sin borrador.

Dos grupos de Google publicaron el método por separado, Yaniv Leviathan y sus colegas en 2022 y Charlie Chen y sus colegas de DeepMind en 2023. Los primeros aceleraron el modelo T5-XXL dos o tres veces, los segundos, un modelo con 70 000 millones de pesos entre 2 y 2,5 veces.

## Cuándo no ayuda

Si los borradores rara vez aciertan, las revisiones se desperdician. Ocurre con textos poco habituales y con una [temperatura](/glossary/softmax/) alta, cuando la elección es muy aleatoria. Y si un servidor ya está ocupado con muchas peticiones a la vez, no le queda potencia libre para revisar borradores, y la ganancia desaparece.
