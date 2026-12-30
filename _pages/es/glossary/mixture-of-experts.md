---
layout: term
permalink: /es/glossary/mixture-of-experts/
term: mixture-of-experts
title: "Mezcla de expertos"
aka: "Mixture of experts, MoE"
seo_title: "Mezcla de expertos, por qué un modelo usa pocos de sus pesos"
seo_description: "Cómo funciona una mezcla de expertos, cuántos de sus pesos usa DeepSeek-V3 para un token, en qué se especializan los expertos y una capa en PyTorch."
answer: "Una mezcla de expertos es una forma de construir un modelo de lenguaje que guarda mucho y calcula poco. Sus capas contienen muchas redes pequeñas, llamadas expertos. Para cada token, es decir, una palabra o un trozo de palabra, el modelo elige unas pocas, y las demás no hacen nada. Así puede tener muchos más números aprendidos que un modelo corriente sin tardar más en cada palabra. Mixtral, OLMoE y DeepSeek-V3 están hechos de esta manera."
draw:
  label: "Mixtral tiene 47 000 millones de pesos y usa 13 000 millones para un token. DeepSeek-V3 tiene 671 000 millones y usa 37 000 millones para un token."
  rows:
    - { name: "Mixtral", width: 100, text: "47 000", rest: true }
    - { name: "por token", width: 28, text: "13 000" }
    - { name: "DeepSeek-V3", width: 100, text: "671 000", rest: true }
    - { name: "por token", width: 6, text: "37 000" }
  note: "Cuántos pesos, es decir, números aprendidos, tienen en total dos modelos (en gris) y cuántos usan para un token, en millones."
lessons:
  - url: /blog/2026/mixture-of-experts/
    why: "Entrenamos mezclas y modelos corrientes y los comparamos"
  - url: /blog/2026/transformer-architectures-07-moe/
    why: "OLMoE en PyTorch, y con qué tokens trabaja cada experto"
sources:
  - "Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79). Neural Computation, 3(1), 79–87."
  - "Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). ICLR."
  - "Jiang, A. Q., Sablayrolles, A., Roux, A., et al. (2024). [Mixtral of experts](https://arxiv.org/abs/2401.04088). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
  - "Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060). arXiv."
near: [expert-router, feed-forward, transformer, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-mixture-of-experts.png
og_image_alt: "Mezcla de expertos, por qué un modelo usa pocos de sus pesos"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué hay dentro de una capa

Los modelos de lenguaje están hechos de capas, y el texto pasa por ellas una tras otra. En cada capa, la [atención](/glossary/self-attention/) reúne para un token información de los demás y después una [red feed-forward](/glossary/feed-forward/) procesa cada token por separado. Las redes feed-forward guardan la mayor parte de los pesos del modelo, los números que ha aprendido.

En una mezcla de expertos, una red así se sustituye por muchas, por ejemplo 8 o 256. Un pequeño [enrutador](/glossary/expert-router/) da a cada experto una puntuación para el token. Trabajan los que tienen las más altas, y sus resultados se suman.

$$y = \sum_{i \in \text{chosen}} g_i \, E_i(x)$$

Aquí $$x$$ es el vector de un token, la lista de números que lo describe. $$E_i(x)$$ es lo que obtuvo con él el experto número $$i$$, y $$g_i$$ es la parte que el enrutador dio a ese experto. Solo se suman los elegidos (*chosen*), y sus partes suman 1.

```python
import torch
from torch import nn

class Mixture(nn.Module):
    def __init__(self, width, inner, experts, chosen):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
            for _ in range(experts))
        self.chosen = chosen

    def forward(self, x):  # x: one vector for each token
        chances = self.router(x).softmax(dim=-1)
        top, numbers = chances.topk(self.chosen, dim=-1)
        shares = top / top.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for number, expert in enumerate(self.experts):
            # the tokens that were sent to this expert
            token, place = torch.where(numbers == number)
            out[token] += shares[token, place, None] * expert(x[token])
        return out, numbers

torch.manual_seed(0)
layer = Mixture(width=64, inner=256, experts=8, chosen=2)
out, numbers = layer(torch.randn(5, 64))
for token, pair in enumerate(numbers.tolist()):
    print(f"token {token} goes to experts {sorted(pair)}")
one = sum(p.numel() for p in layer.experts[0].parameters())
print(f"weights in the experts {8 * one:,}, used for a token {2 * one:,}")
```

<pre class="gl-out" markdown="0"><code>token 0 goes to experts [3, 6]
token 1 goes to experts [2, 5]
token 2 goes to experts [1, 2]
token 3 goes to experts [1, 7]
token 4 goes to experts [3, 6]
weights in the experts 264,704, used for a token 66,176</code></pre>

Esta capa tiene ocho expertos y elige dos para cada token. La línea *token 0 goes to experts [3, 6]* significa que el primer token lo procesan los expertos 3 y 6, contando desde cero. La capa no está entrenada, así que su elección todavía no significa nada, pero salen parejas distintas. Los ocho expertos guardan juntos 264 704 pesos, y cada token usa la cuarta parte.

## Qué parte de un modelo grande trabaja

Contemos los pesos de los expertos de dos modelos publicados a partir de los archivos con su configuración. En ellos un experto consta de tres tablas de pesos, así que su tamaño es el triple del de una tabla.

```python
import json
from huggingface_hub import hf_hub_download

for name in ("allenai/OLMoE-1B-7B-0924", "deepseek-ai/DeepSeek-V3"):
    with open(hf_hub_download(name, "config.json")) as file:
        c = json.load(file)
    experts = c.get("n_routed_experts") or c["num_experts"]
    width = c.get("moe_intermediate_size") or c["intermediate_size"]
    plain = c.get("first_k_dense_replace", 0)  # the first layers without experts
    layers = c["num_hidden_layers"] - plain
    one = 3 * c["hidden_size"] * width  # an expert has three tables of weights
    used = c["num_experts_per_tok"]
    print(f"{name.split('/')[1]:19} {layers} layers, {used} of {experts} experts,",
          f"{layers * used * one / 1e9:.1f} of {layers * experts * one / 1e9:.0f} billion")
```

<pre class="gl-out" markdown="0"><code>OLMoE-1B-7B-0924    16 layers, 8 of 64 experts, 0.8 of 6 billion
DeepSeek-V3         58 layers, 8 of 256 experts, 20.4 of 654 billion</code></pre>

El programa cuenta en miles de millones (*billion*). En OLMoE, un modelo pequeño, trabajan 800 millones de pesos de 6000 millones, la octava parte. En DeepSeek-V3 tienen expertos 58 de las 61 capas, 256 en cada una, y cada token va a 8 de ellos. Trabajan entonces unos 20 000 millones de pesos de un total de 654 000 millones, cerca del 3%. Con la atención y todo lo demás, el modelo tiene 671 000 millones de pesos y usa 37 000 millones para cada token.

Calcula más o menos lo mismo que un modelo corriente de 37 000 millones de pesos, y tiene mucho más sitio para guardar conocimientos. Los autores de Mixtral lo compararon con Llama 2 70B, un modelo corriente que usa sus 70 000 millones de pesos para cada token. Mixtral usa 13 000 millones, cinco veces menos, y en la mayoría de las pruebas no quedó por detrás.

## En qué se especializan los expertos

Por el nombre parece que un experto sabe de medicina y otro de derecho. Pero nadie les asigna temas. El modelo aprende por sí mismo qué tokens enviar a cada uno.

Los autores de Mixtral buscaron expertos en temas concretos y no los encontraron. En modelos pequeños es fácil ver un reparto por idiomas. Entrenamos [un modelo así](/blog/2026/mixture-of-experts/#what-the-experts-learn) con textos en inglés y en ruso y con código en Python. En su última capa, cinco de los ocho expertos recibían sobre todo una cosa, dos de ellos código, dos ruso y uno inglés. Eso era entre el 83 y el 96% de sus tokens.

## Qué cuesta

Todos los expertos tienen que estar en la memoria, porque para el token siguiente puede hacer falta cualquiera. Con un byte por peso, DeepSeek-V3 ocupa 671 GB, más de lo que cabe en ocho tarjetas gráficas de 80 GB.

También es más difícil de entrenar. Si el enrutador envía casi todo a unos pocos favoritos, los demás no aprenden nada, así que hay que repartir el trabajo a propósito.

Robert Jacobs, Michael Jordan, Steven Nowlan y Geoffrey Hinton describieron la idea en 1991. En 2017 Noam Shazeer y sus colegas construyeron con ella un modelo de lenguaje, y hoy muchos de los modelos más grandes que cualquiera puede descargar son mezclas.
