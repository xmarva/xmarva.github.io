---
layout: term
permalink: /es/glossary/ai-agent/
term: ai-agent
title: Agente de IA
aka: AI agent, LLM agent, IA agéntica
seo_title: Agente de IA, qué es y por qué falla en tareas largas
seo_description: "Cómo funciona el bucle de un agente de IA, por qué un 95% de éxito por paso se vuelve 36% en veinte pasos y qué son la ingeniería de contexto y el arnés."
answer: Un agente de IA es un modelo de lenguaje que trabaja en un bucle y puede ejecutar herramientas, es decir, otros programas. Elige una acción, mira el resultado y decide qué hacer después. Así sigue hasta que la tarea esté lista o alguien lo detenga.
play:
  blind: Va a ciegas
  checked: Nota el fallo y prueba otra vez
  steps: Pasos de la tarea
  chance: Un paso sale bien
  says: "Llegarán al final {reach} de 100."
  note: Cada círculo es un intento de hacer la tarea completa. Cada paso sale bien o mal sin depender de los demás, y basta un solo fallo para perderlo todo.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Agentes que manejan dinero, y cómo la gente los convence de entregarlo"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo los modelos de lenguaje consiguieron herramientas"
sources:
  - "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). [ReAct: synergizing reasoning and acting in language models](https://arxiv.org/abs/2210.03629). ICLR 2023."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
  - "Lopopolo, R. (2026). [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/). OpenAI."
near: [mcp, prompt-injection, reasoning-model, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-ai-agent.png
og_image_alt: Agente de IA, qué es y por qué falla en tareas largas
last_modified_at: 2026-12-29
---

{% include glossary/ai-agent.liquid %}

## Por qué fallan las tareas largas

$$P = p^{\,n}$$

Aquí $$p$$ es la probabilidad de que salga bien un paso, $$n$$ es el número de pasos y $$P$$, la probabilidad de llegar al final.

Un paso que sale bien el 95% de las veces parece confiable. Veinte pasos así seguidos salen bien el 36% de las veces. Si el agente nota el fallo y prueba una vez más, el paso se pierde solo después de dos fallos seguidos. Entonces la misma tarea llega al final en el 95% de los casos.

```python
import random

random.seed(0)

def run(steps, p, retries=0):
    return all(any(random.random() < p for _ in range(retries + 1)) for _ in range(steps))

for steps in (5, 20, 50):
    plain = sum(run(steps, 0.95) for _ in range(100_000)) / 100_000
    checked = sum(run(steps, 0.95, retries=1) for _ in range(100_000)) / 100_000
    print(steps, f"0.95 ** steps = {0.95 ** steps:.3f}   simulated {plain:.3f}   one retry {checked:.3f}")
```

<pre class="gl-out" markdown="0"><code>5 0.95 ** steps = 0.774 simulated 0.776 one retry 0.987
20 0.95 ** steps = 0.358 simulated 0.358 one retry 0.951
50 0.95 ** steps = 0.077 simulated 0.078 one retry 0.881</code></pre>

Cada línea muestra el número de pasos, el resultado de la fórmula, la parte de 100 000 tareas simuladas que llegó al final (simulated) y la misma parte cuando un paso fallido se intenta otra vez (one retry). Por eso un buen agente necesita comprobaciones. Las pruebas, una revisión automática del código y una mirada al propio resultado cuestan menos que hacer todo el trabajo de nuevo.

## Qué tener a la vista {#context}

El modelo solo ve su contexto, el texto que le pasaron en esa llamada. Cuanto más largo es, peor recuerda lo del medio, así que lo que sobra hace daño. La ingeniería de contexto decide qué mostrar ahora mismo. Las respuestas viejas de las herramientas se resumen, las notas van a un archivo y los documentos se abren cuando les toca.

## El arnés {#harness}

Todo lo que rodea al modelo se llama arnés, en inglés harness. Ejecuta las herramientas, lleva la memoria, pide permiso, cuida el presupuesto y ayuda al modelo a continuar después de un fallo. El mismo modelo con un arnés bueno y con uno malo se comporta como dos empleados distintos.

| | Chat | Agente |
|---|---|---|
| Cuántas veces se llama al modelo | una por respuesta | muchas, hasta que la tarea está hecha |
| Quién decide qué sigue | una persona | el modelo |
| Qué puede estropear | un texto | archivos, correos, dinero |
