---
layout: term
permalink: /es/glossary/agent-harness/
term: agent-harness
title: "Arnés del agente"
aka: "Agent harness, andamiaje del agente"
seo_title: "Arnés del agente, el programa que rodea a un modelo de IA"
seo_description: "El arnés del agente ejecuta las herramientas, guarda la memoria y pide permiso mientras el modelo decide. Por qué el mismo modelo rinde más con un buen arnés."
answer: "El arnés del agente, o agent harness, es un programa normal dentro del cual un modelo de lenguaje lleva a cabo una tarea por sí mismo. El modelo decide qué hacer a continuación, y el arnés lo hace. Ejecuta las herramientas, le muestra al modelo sus resultados y errores, guarda notas, pide permiso a una persona y detiene el trabajo si se ha alargado demasiado. Un agente es un modelo junto con su arnés, y el resultado depende de ambos."
draw:
  label: "Proporción de tareas resueltas por el mismo modelo GPT-4 Turbo. 11% en una terminal normal y 18% en el arnés SWE-agent."
  rows:
    - { name: "terminal normal", width: 61, text: "11%", rest: true }
    - { name: "SWE-agent", width: 100, text: "18%" }
  note: "Qué proporción de 300 tareas resolvió un mismo modelo, GPT-4 Turbo. Cada tarea consistía en corregir un error real de un programa. En el primer caso el modelo trabajó en una terminal normal, la ventana donde se escriben órdenes para la computadora, y en el segundo, en el arnés SWE-agent."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo un modelo de lenguaje obtuvo sus primeras herramientas"
  - url: /blog/2026/ai-crypto-trading/
    why: "Qué hizo la gente con agentes a los que se confió dinero"
sources:
  - "Yang, J., Jimenez, C. E., Wettig, A., et al. (2024). [SWE-agent: agent-computer interfaces enable automated software engineering](https://arxiv.org/abs/2405.15793). NeurIPS."
near: [ai-agent, tool-calling, context-engineering, mcp]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-agent-harness.png
og_image_alt: "Arnés del agente, el programa que rodea a un modelo de IA"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué hace un arnés

Un modelo de lenguaje recibe un texto y escribe un texto, y nada más. Para que corrija un programa, alguien tiene que abrir archivos, ejecutar pruebas y darle al modelo lo que salió. Eso lo hace el arnés, paso a paso.

1. Arma una petición con la tarea, las reglas y lo que ha ocurrido hasta ahora.
2. Recibe la decisión del modelo, por ejemplo «abrir el archivo report.txt».
3. Comprueba si está permitido, lo hace y anota el resultado.
4. Lo repite hasta que el modelo diga que todo está listo o se acabe el límite de pasos.

## Un arnés pequeño

Este es un ejemplo de un programa así, de unas treinta líneas. En lugar de un modelo real tiene una lista de decisiones ya hecha, de modo que se ve lo que hace el propio arnés.

```python
files = {"report_2026.txt": "Income 120, costs 95"}

def read(name):
    return files[name]

def delete(name):
    del files[name]
    return "deleted"

tools, need_a_person = {"read": read, "delete": delete}, {"delete"}

# what the model wants at each step; here it is a ready list in place of a real model
wishes = iter([("read", "report.txt"), ("read", "report_2026.txt"), ("delete", "report_2026.txt"),
               ("finish", "Income is higher than costs by 25")])

def run(limit):
    for step in range(1, limit + 1):
        name, value = next(wishes)
        if name == "finish":
            print(step, "answer:", value)
            return
        if name in need_a_person:
            result = "refused, a person has to allow this"
        else:
            try:
                result = tools[name](value)
            except KeyError:
                result = f"no file {value}, there are {list(files)}"
        print(step, f"{name}({value}) ->", result)
    print("stopped, the limit of steps is reached")

run(limit=10)
```

<pre class="gl-out" markdown="0"><code>1 read(report.txt) -&gt; no file report.txt, there are ['report_2026.txt']
2 read(report_2026.txt) -&gt; Income 120, costs 95
3 delete(report_2026.txt) -&gt; refused, a person has to allow this
4 answer: Income is higher than costs by 25</code></pre>

En el primer paso el modelo pidió un archivo que no existe. El arnés no se detuvo. Contestó con palabras (*no file report.txt*, «no hay archivo report.txt») y nombró los que hay, y en el segundo paso el modelo abrió el correcto. Allí dice que los ingresos son 120 y los gastos, 95.

En el tercero el modelo quiso borrar el archivo (*delete*). Borrar está en la lista de acciones que necesitan el consentimiento de una persona, así que el arnés se negó (*refused, a person has to allow this*). En el cuarto el modelo dio su respuesta, que los ingresos superan a los gastos en 25, y el trabajo terminó. Si no la hubiera dado, el arnés lo habría detenido tras el décimo paso.

## Cuánto depende del arnés

En 2024 lo midieron John Yang y sus colegas de Princeton. Dieron al modelo GPT-4 Turbo 300 errores reales de programas de código abierto. Cuando trabajaba en una terminal normal corrigió el 11% de ellos. Después le hicieron un arnés, SWE-agent, con órdenes cómodas para ver y editar archivos y con una comprobación que rechaza un cambio si rompe la sintaxis del programa, es decir, las reglas con las que se escribe el código. El mismo modelo corrigió el 18%.

## Cómo es un buen arnés

- **Errores comprensibles.** El modelo tiene que saber qué está mal y qué se puede hacer.
- **Comprobaciones.** Tras un cambio el arnés ejecuta él mismo las pruebas y muestra el resultado.
- **Límites.** El número de pasos, el dinero y el tiempo están limitados, porque, si no, un agente puede repetir lo mismo durante horas.
- **Permisos.** Leer es libre, y los pagos, los borrados y el envío de mensajes necesitan el consentimiento de una persona.
- **Un registro.** Se anota cada paso, para poder encontrar dónde se equivocó el agente.

Qué mostrarle al modelo en cada paso es una cuestión aparte, que se llama [ingeniería de contexto](/glossary/context-engineering/). Las herramientas se conectan a un arnés con un estándar común, [MCP](/glossary/mcp/).

Cuando un agente trabaja mal, lea primero su registro. A menudo el modelo decidió con sensatez, pero el arnés le dio un mensaje incomprensible o no le mostró el error.
