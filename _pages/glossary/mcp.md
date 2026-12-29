---
layout: term
permalink: /glossary/mcp/
term: mcp
title: MCP
aka: Model Context Protocol
seo_title: What MCP is and how a model gets connected to tools
seo_description: "What the Model Context Protocol is and how it differs from function calling. A whole conversation message by message, a server in Python, version 2026-07-28."
answer: MCP is a common language in which a program with a language model inside talks to tools. The tools live on a server. The server says what it can do, the model chooses what it needs, and the program passes the request on and brings back the answer.
play:
  model: Model
  app: Program
  server: Server
  next: Next
  again: From the start
  steps:
    - { way: app-server, name: tools/list, says: "The program asks the server what it can do.", wire: '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}' }
    - { way: server-app, name: tools, says: "The server names a tool, says what it is for and which fields to fill in.", wire: '{"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_weather", "description": "Current weather in a city.", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}}' }
    - { way: app-model, name: question + tools, says: "The program gives the model the person’s question and the list of tools.", wire: "Do I need an umbrella in Lima today?\n\nget_weather(city) — Current weather in a city." }
    - { way: model-app, name: get_weather, says: "The model runs nothing itself. It writes what to call and with what.", wire: '{"name": "get_weather", "arguments": {"city": "Lima"}}' }
    - { way: app-server, name: tools/call, says: "The program checks the request and sends it to the server.", wire: '{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_weather", "arguments": {"city": "Lima"}}}' }
    - { way: server-app, name: result, says: "The server runs the function and returns a text.", wire: '{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "Lima: 21 °C, light rain"}], "isError": false}}' }
    - { way: app-model, name: result, says: "The server’s answer goes into the context, and the model answers the person.", wire: "Yes, take one. It is 21 °C in Lima with light rain." }
  note: The messages between the program and the server were recorded with the official Python library, version 2.4.1. Service fields are left out so that the main thing can be seen.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "What an agent risks when it holds the keys to a wallet"
sources:
  - "[Model Context Protocol, specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)."
  - "[Key changes in the version 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)."
  - "Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). [Toolformer: language models can teach themselves to use tools](https://arxiv.org/abs/2302.04761). NeurIPS."
near: [ai-agent, structured-output, prompt-injection, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-mcp.png
og_image_alt: What MCP is and how a model gets connected to tools
last_modified_at: 2026-12-29
---

{% include glossary/mcp.liquid %}

## Tool calling {#tool-calling}

A model can only write text, so a function call is text too. The model is shown the name of a function, its description and the fields to fill in, and it answers with a line in the agreed form. The program runs the function. It was so before MCP, and it is so with it.

The protocol was needed because of arithmetic. Ten programs and twenty tools make two hundred connections when each pair is joined separately. With a common protocol thirty are enough, one for each.

Below is a whole server with one tool, and a client that asks for the list of tools and then calls the tool.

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

## What a server holds

| | What for | Who decides when to use it |
|---|---|---|
| Tools | to do something | the model |
| Resources | to read something | the program |
| Prompts | ready-made requests | a person |

## What changed in 2026

MCP was made at Anthropic and opened to everyone in November 2024. In the version of 28 July 2026 the server no longer keeps a record of who it is talking to. The program and the server used to begin by exchanging introductory messages, in which they agreed on the version of the protocol and on what the program can do. Now every request carries this information. So any copy of the server can handle it, and it has become easier to run several copies at once.

## Why someone else’s server can be dangerous

The description of a tool is written by the author of the server, and the model reads it like any other text. So the author of someone else’s server can hide an order for the model in a description, and the model may carry it out. This is called a [prompt injection](/blog/2024/llms-for-those-who-missed-out/#attacks). Connect only the servers you trust.
