---
layout: term
permalink: /es/glossary/tool-calling/
term: tool-calling
title: "Llamada a herramientas"
aka: "Tool calling, function calling"
seo_title: "Tool calling, cómo un modelo de lenguaje usa programas"
seo_description: "Con la llamada a herramientas un modelo de lenguaje pide a un programa lo que no sabe hacer, como consultar un tipo de cambio. Cómo funciona paso a paso."
answer: "La llamada a herramientas, o tool calling, es la forma en que un modelo de lenguaje usa otros programas. Por sí mismo, el modelo solo sabe escribir texto. Por eso se le dice de antemano qué herramientas hay, y cuando hace falta una, el modelo escribe una petición en un formato acordado, con el nombre de la herramienta y los datos para ella. Un programa normal lee la petición, hace el trabajo y devuelve el resultado al modelo. Así un chatbot averigua qué tiempo hace hoy, calcula con exactitud o anota una cita en el calendario."
draw:
  label: "Quién escribe cada mensaje. La persona pregunta, el modelo escribe una petición, el programa devuelve el tipo de cambio, el modelo contesta."
  cells:
    - { name: "persona", cells: ["-¿Cuánto son 250 euros en dólares?"] }
    - { name: "modelo", cells: ["+exchange_rate(EUR, USD)"] }
    - { name: "programa", cells: ["-1,08"] }
    - { name: "modelo", cells: ["+270 dólares"] }
  note: "Cuatro mensajes de una conversación. El modelo escribió dos, la petición a la herramienta y la respuesta. El tipo de cambio lo halló un programa normal. El valor aquí es inventado."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo los modelos de lenguaje obtuvieron un buscador, una calculadora y otras herramientas"
  - url: /blog/2026/ai-crypto-trading/
    why: "Qué arriesga quien da a un agente acceso a su dinero"
sources:
  - "Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). [Toolformer: language models can teach themselves to use tools](https://arxiv.org/abs/2302.04761). NeurIPS."
near: [mcp, ai-agent, structured-output, prompt-injection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-tool-calling.png
og_image_alt: "Tool calling, cómo un modelo de lenguaje usa programas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cuatro pasos

1. **Se le describen al modelo las herramientas.** Cada una tiene un nombre, una descripción en palabras corrientes y una lista de los datos que necesita.
2. **El modelo pide una llamada.** Tras leer la pregunta, en lugar de una respuesta escribe el nombre de una herramienta y los datos.
3. **El programa hace el trabajo.** Comprueba la petición, ejecuta la función y obtiene un resultado.
4. **El modelo contesta.** El resultado se añade a la conversación, y el modelo escribe a partir de él una respuesta.

El modelo no ejecuta nada por sí mismo. Solo escribe una línea de texto, y qué hacer con ella lo decide el programa que rodea al modelo.

## Una conversación entera

Así se ve en código. Tenemos una sola herramienta, una tabla de tipos de cambio. La petición del modelo está escrita de antemano en el programa, para poder ejecutarlo sin un modelo de lenguaje.

```python
import json

def exchange_rate(source, target):                      # a made-up table instead of a real bank
    return {("EUR", "USD"): 1.08, ("USD", "EUR"): 0.93}[source, target]

tools = {"exchange_rate": exchange_rate}
description = {"name": "exchange_rate",
               "description": "How much of the target currency one unit of the source currency costs",
               "parameters": {"source": "three letters, such as EUR", "target": "three letters"}}

# the model has seen the description and the question "How much is 250 euros in dollars?" and wrote this
from_model = '{"name": "exchange_rate", "arguments": {"source": "EUR", "target": "USD"}}'

call = json.loads(from_model)
result = tools[call["name"]](**call["arguments"])
conversation = [
    {"role": "user", "content": "How much is 250 euros in dollars?"},
    {"role": "assistant", "content": from_model},
    {"role": "tool", "content": json.dumps({"rate": result})},
]
for message in conversation:
    print(f"{message['role']:9} | {message['content']}")
print("the model now has what it needs:", 250 * result)
```

<pre class="gl-out gl-told" markdown="0"><code>user      | How much is 250 euros in dollars?
assistant | {"name": "exchange_rate", "arguments": {"source": "EUR", "target": "USD"}}
tool      | {"rate": 1.08}
the model now has what it needs: 270.0</code></pre>

*Description* es la descripción que ve el modelo. Por ella entiende qué hace la herramienta y qué datos hay que darle. La línea *from_model* es su petición, con el nombre de la herramienta (*name*), la moneda de origen (*source*) y la de destino (*target*). El programa la convirtió en una llamada a la función `exchange_rate`, obtuvo 1,08 y lo añadió a la conversación en nombre de la herramienta (*tool*). La última línea (*the model now has what it needs*, «el modelo ya tiene lo que necesita») la imprime el propio programa, que multiplicó 250 por 1,08. En una conversación real estaría en su lugar el cuarto mensaje, la respuesta del modelo, «270 dólares».

A la izquierda de la salida se indica de quién es cada mensaje, *user* es la persona y *assistant*, el modelo.

Sin la herramienta, el modelo habría dicho un tipo de cambio de memoria, es decir, uno viejo, de los textos con que se entrenó, y con la misma seguridad.

## De dónde sale esta habilidad

A un modelo se le enseña a llamar a herramientas con ejemplos, como todo lo demás. En 2023 Timo Schick y sus colegas publicaron Toolformer, un modelo que decidía por sí mismo dónde insertar una consulta a una calculadora o a un buscador. Hoy casi todos los modelos grandes saben usar herramientas, y muchos pueden pedir varias llamadas a la vez.

La petición puede salir estropeada, por ejemplo sin el corchete final. De eso protege la [salida estructurada](/glossary/structured-output/), en la que el programa deja al modelo escribir solo lo que encaja en el formato fijado.

## En qué fijarse

- **Escriba una descripción clara.** El modelo elige una herramienta por su descripción, así que indique en ella cuándo hace falta y cuándo no.
- **Devuelva los errores en palabras.** La respuesta «no existe esa moneda, use tres letras» permite al modelo corregirse.
- **No dé demasiadas herramientas.** Entre decenas de herramientas parecidas el modelo se confunde más a menudo.
- **Compruebe lo peligroso.** Los pagos, los borrados y el envío de mensajes deben esperar el consentimiento de una persona, porque detrás de una petición puede haber una [inyección de prompts](/glossary/prompt-injection/) escondida en un texto ajeno.

Si un modelo usa herramientas una y otra vez hasta terminar la tarea, el modelo junto con el programa que lo rodea se llama [agente](/glossary/ai-agent/). Y para que cada programa no tenga que describir sus herramientas a su manera, hay un estándar común, [MCP](/glossary/mcp/).
