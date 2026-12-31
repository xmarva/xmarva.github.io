---
layout: term
permalink: /ru/glossary/mcp/
term: mcp
title: MCP
aka: Model Context Protocol, протокол для инструментов
seo_title: MCP простыми словами, как модель подключают к инструментам
seo_description: "Что такое Model Context Protocol и чем он отличается от вызова функций. Весь разговор сообщение за сообщением, сервер на Python и версия от 28 июля 2026."
answer: "MCP — это общий язык, на котором программа со встроенной языковой моделью общается с инструментами, то есть с другими программами и данными. Инструменты собраны в отдельной программе, сервере, и он сам рассказывает, что умеет. Модель выбирает нужное, а программа передаёт её просьбу и приносит ответ. Благодаря общему языку один и тот же сервер подходит разным программам."
play:
  model: Модель
  app: Программа
  server: Сервер
  next: Дальше
  again: Сначала
  steps:
    - { way: app-server, name: tools/list, says: "Программа спрашивает сервер, что он умеет.", wire: '{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}' }
    - { way: server-app, name: tools, says: "Сервер называет инструмент, говорит, зачем он, и какие поля нужно заполнить.", wire: '{"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_weather", "description": "Current weather in a city.", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}}' }
    - { way: app-model, name: вопрос + tools, says: "Программа передаёт модели вопрос человека и список инструментов.", wire: "Нужен ли сегодня зонт в Лиме?\n\nget_weather(city) — Current weather in a city." }
    - { way: model-app, name: get_weather, says: "Модель сама ничего не запускает. Она пишет, что вызвать и с чем.", wire: '{"name": "get_weather", "arguments": {"city": "Lima"}}' }
    - { way: app-server, name: tools/call, says: "Программа проверяет просьбу и пересылает её серверу.", wire: '{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_weather", "arguments": {"city": "Lima"}}}' }
    - { way: server-app, name: result, says: "Сервер выполняет функцию и возвращает текст.", wire: '{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "Lima: 21 °C, light rain"}], "isError": false}}' }
    - { way: app-model, name: result, says: "Ответ сервера попадает в контекст, и модель отвечает человеку.", wire: "Да, возьмите. В Лиме 21 °C и небольшой дождь." }
  note: Сообщения между программой и сервером настоящие, их отправила официальная библиотека для Python версии 2.4.1. Служебные поля убраны, чтобы было видно главное.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Чем рискует агент, которому доверили ключи от кошелька"
sources:
  - "[Model Context Protocol, specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)."
  - "[Key changes in the version 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)."
  - "Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). [Toolformer: language models can teach themselves to use tools](https://arxiv.org/abs/2302.04761). NeurIPS."
near: [ai-agent, structured-output, prompt-injection, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mcp.png
og_image_alt: MCP простыми словами, как модель подключают к инструментам
last_modified_at: 2026-12-30
---

{% include glossary/mcp.liquid %}

## Вызов инструментов {#tool-calling}

За погодой модель сама не сходит. Она умеет только писать текст, поэтому и [вызов инструмента](/glossary/tool-calling/) для неё — строчка текста. Ей показывают имя инструмента, его описание и поля, которые нужно заполнить, а она отвечает в условленном виде. Запускает инструмент программа. Так было и до MCP, и так осталось с ним.

## Зачем понадобился общий протокол

Из-за арифметики. Если у нас десять программ и двадцать инструментов и каждую пару соединять отдельно, выйдет двести соединений. С общим протоколом хватает тридцати, по одному на каждого.

Ниже целый сервер с одним инструментом и клиент, то есть программа, которая к нему обращается. Она спрашивает список инструментов, а потом вызывает единственный.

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

В первой строке то, что сервер рассказал об инструменте: имя, описание («погода в городе сейчас») и поля, которые нужно заполнить. Поле одно, *city*, «город», и оно обязательное (*required*). Во второй строке ответ на вызов, в Лиме 21 °C и небольшой дождь. Верить ему не стоит, эта функция обещает такую погоду любому городу.

## Что есть на сервере

Кроме инструментов, сервер может предложить ещё ресурсы и промпты.

| | Зачем | Кто решает, когда это использовать |
|---|---|---|
| Инструменты | что-то сделать | модель |
| Ресурсы | что-то прочесть | программа |
| Промпты | спросить по готовому образцу | человек |

## Что изменилось в 2026 году

MCP придумали в Anthropic и открыли для всех в ноябре 2024 года. Тогда программа и сервер сначала обменивались вводными сообщениями, договаривались о версии протокола и о возможностях программы, и сервер помнил, с кем он разговаривает.

В версии от 28 июля 2026 года сервер этих сведений больше не хранит, они приходят с каждым запросом. Поэтому запрос может обработать любая копия сервера, и запустить сразу несколько копий стало проще.

## Чем опасен чужой сервер

Описание инструмента пишет автор сервера, а модель читает его как любой другой текст. Поэтому автор чужого сервера может спрятать в описании приказ для модели, и она может его выполнить. Это называют [промпт-инъекцией](/glossary/prompt-injection/), о ней и о других атаках на модели есть [раздел в статье о языковых моделях](/blog/2024/llms-for-those-who-missed-out/#attacks). Подключайте только те серверы, которым доверяете.
