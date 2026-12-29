---
layout: term
permalink: /es/glossary/mcp/
term: mcp
title: MCP
aka: Model Context Protocol, protocolo para herramientas
seo_title: MCP, qué es y cómo conecta un modelo con herramientas
seo_description: "Qué es el Model Context Protocol y en qué se distingue de la llamada a funciones. Una conversación mensaje por mensaje, código y la versión 2026-07-28."
answer: MCP es un idioma común en el que un programa con un modelo de lenguaje habla con las herramientas. Las herramientas están en un servidor. El servidor cuenta lo que sabe hacer, el modelo elige lo que necesita, y el programa lleva el pedido y trae la respuesta.
play:
  model: Modelo
  app: Programa
  server: Servidor
  next: Siguiente
  again: Desde el principio
  steps:
    - { way: app-server, name: tools/list, says: "El programa le pregunta al servidor qué sabe hacer.", wire: '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}' }
    - { way: server-app, name: tools, says: "El servidor nombra una herramienta, dice para qué sirve y qué campos hay que llenar.", wire: '{"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_weather", "description": "Current weather in a city.", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}}' }
    - { way: app-model, name: pregunta + tools, says: "El programa le pasa al modelo la pregunta de la persona y la lista de herramientas.", wire: "¿Hace falta paraguas hoy en Lima?\n\nget_weather(city) — Current weather in a city." }
    - { way: model-app, name: get_weather, says: "El modelo no ejecuta nada. Escribe qué llamar y con qué datos.", wire: '{"name": "get_weather", "arguments": {"city": "Lima"}}' }
    - { way: app-server, name: tools/call, says: "El programa revisa el pedido y se lo manda al servidor.", wire: '{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_weather", "arguments": {"city": "Lima"}}}' }
    - { way: server-app, name: result, says: "El servidor ejecuta la función y devuelve un texto.", wire: '{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "Lima: 21 °C, light rain"}], "isError": false}}' }
    - { way: app-model, name: result, says: "La respuesta del servidor entra en el contexto, y el modelo le contesta a la persona.", wire: "Sí, llévelo. En Lima hay 21 °C y llovizna." }
  note: Los mensajes entre el programa y el servidor se grabaron con la biblioteca oficial para Python, versión 2.4.1. Se quitaron los campos de servicio para que se vea lo principal.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Qué arriesga un agente al que le confiaron las llaves de una billetera"
sources:
  - "[Model Context Protocol, specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)."
  - "[Key changes in the version 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)."
  - "Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). [Toolformer: language models can teach themselves to use tools](https://arxiv.org/abs/2302.04761). NeurIPS."
near: [ai-agent, structured-output, prompt-injection, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mcp.png
og_image_alt: MCP, qué es y cómo conecta un modelo con herramientas
last_modified_at: 2026-12-29
---

{% include glossary/mcp.liquid %}

## Llamada a herramientas {#tool-calling}

El modelo solo sabe escribir texto, así que para él llamar a una función también es texto. Le muestran el nombre de una función, su descripción y los campos que hay que llenar, y él responde con una línea en la forma acordada. La función la ejecuta el programa. Así era antes de MCP y así sigue siendo.

El protocolo hizo falta por aritmética. Diez programas y veinte herramientas dan doscientas conexiones si cada par se une por separado. Con un protocolo común alcanzan treinta, una para cada uno.

Abajo hay un servidor entero con una herramienta y un cliente que pide la lista de herramientas y después llama a esa herramienta.

```python
import asyncio
from mcp import Client
from mcp.server.mcpserver import MCPServer

server = MCPServer("weather")

@server.tool()
def get_weather(city: str) -> str:
    """Current weather in a city."""
    return f"{city}: 21 °C, light rain"

async def main():
    async with Client(server) as client:
        for tool in (await client.list_tools()).tools:
            print(tool.name, "|", tool.description, "|", tool.input_schema)
        result = await client.call_tool("get_weather", {"city": "Lima"})
        print(result.content[0].text)

asyncio.run(main())
```

<pre class="gl-out" markdown="0"><code>get_weather | Current weather in a city. | {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}
Lima: 21 °C, light rain</code></pre>

## Qué hay en un servidor

| | Para qué | Quién decide cuándo usarlo |
|---|---|---|
| Herramientas | hacer algo | el modelo |
| Recursos | leer algo | el programa |
| Prompts | pedidos ya preparados | una persona |

## Qué cambió en 2026

MCP nació en Anthropic y se abrió a todos en noviembre de 2024. En la versión del 28 de julio de 2026 el servidor ya no guarda datos de con quién habla. Antes el programa y el servidor empezaban intercambiando mensajes de presentación, en los que acordaban la versión del protocolo y lo que el programa sabe hacer. Ahora cada pedido lleva esa información. Por eso puede atenderlo cualquier copia del servidor, y es más fácil ejecutar varias copias a la vez.

## Por qué un servidor ajeno puede ser peligroso

La descripción de una herramienta la escribe el autor del servidor, y el modelo la lee como cualquier otro texto. Por eso el autor de un servidor ajeno puede esconder en una descripción una orden para el modelo, y este puede cumplirla. Eso se llama [inyección de prompts](/blog/2024/llms-for-those-who-missed-out/#attacks). Conecte solo los servidores en los que confía.
