---
layout: term
permalink: /ru/glossary/agent-harness/
term: agent-harness
title: "Обвязка агента"
aka: "Agent harness, scaffolding"
seo_title: "Обвязка агента, программа вокруг языковой модели"
seo_description: "Обвязка агента запускает инструменты, хранит память и спрашивает разрешения, пока языковая модель принимает решения. Почему с хорошей та же модель сильнее."
answer: "Обвязка агента — это обычная программа, внутри которой языковая модель сама выполняет задачу. Модель решает, что делать дальше, а обвязка это делает. Она запускает инструменты, показывает модели их результаты и ошибки, хранит заметки, спрашивает у человека разрешения и останавливает работу, если та затянулась. Агент — это модель вместе с обвязкой, и результат зависит от обеих."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как у языковой модели появились первые инструменты"
  - url: /blog/2026/ai-crypto-trading/
    why: "Что люди делали с агентами, которым доверили деньги"
sources:
  - "Yang, J., Jimenez, C. E., Wettig, A., et al. (2024). [SWE-agent: agent-computer interfaces enable automated software engineering](https://arxiv.org/abs/2405.15793). NeurIPS."
near: [ai-agent, tool-calling, context-engineering, mcp]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-agent-harness.png
og_image_alt: "Обвязка агента, программа вокруг языковой модели"
last_modified_at: 2026-12-29
---

{% include glossary/art/ru/agent-harness.liquid %}

## Что делает обвязка

Языковая модель получает текст и пишет текст, больше ничего. Чтобы она исправила программу, кто-то должен открывать файлы, запускать проверки и отдавать модели то, что вышло. Это и делает обвязка, шаг за шагом.

1. Собирает запрос из задания, правил и того, что уже произошло.
2. Получает решение модели, например «открыть файл report.txt».
3. Проверяет, можно ли это, выполняет и записывает результат.
4. Повторяет, пока модель не скажет, что всё готово, или пока не кончится лимит шагов.

## Маленькая обвязка

Вот пример такой программы, в ней около тридцати строк. Вместо настоящей модели в ней готовый список решений, поэтому видно, что делает сама обвязка.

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

На первом шаге модель попросила файл, которого нет. Обвязка не сломалась. Она ответила словами (*no file report.txt*, «нет файла report.txt») и назвала те, что есть, и на втором шаге модель открыла нужный. Там написано, что доход 120, а расходы 95.

На третьем модель захотела удалить файл (*delete*). Удаление есть в списке действий, для которых нужно согласие человека, поэтому обвязка отказала (*refused, a person has to allow this*). На четвёртом модель дала ответ, что доход больше расходов на 25, и работа закончилась. Если бы не дала, обвязка остановила бы её после десятого шага.

## Насколько это важно

В 2024 году это измерили Джон Янг с коллегами из Принстона. Они дали модели GPT-4 Turbo 300 настоящих ошибок из открытых программ. Когда она работала в обычном терминале, то исправила 11 % из них. Потом для неё сделали обвязку SWE-agent, с удобными командами для просмотра и правки файлов и с проверкой, которая отклоняет правку, если после неё программа записана с ошибкой. Та же модель исправила 18 %.

## Какая обвязка хорошая

- **Понятные ошибки.** Модель должна узнать, что не так и что можно сделать.
- **Проверки.** После правки обвязка сама запускает тесты и показывает результат.
- **Пределы.** Число шагов, деньги и время ограничены, иначе агент может часами повторять одно и то же.
- **Разрешения.** Читать можно свободно, а для платежей, удаления и отправки нужно согласие человека.
- **Запись.** Каждый шаг сохраняется, чтобы можно было найти, где агент ошибся.

Что показывать модели на каждом шаге — отдельное искусство, его называют [инженерией контекста](/glossary/context-engineering/). Инструменты подключают к обвязке по общему стандарту, [MCP](/glossary/mcp/).

Когда агент работает плохо, сначала прочитайте его запись. Часто модель решила разумно, но обвязка дала ей непонятное сообщение или не показала ошибку.
