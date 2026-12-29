---
layout: term
permalink: /es/glossary/swiglu/
term: swiglu
title: "SwiGLU"
aka: "Swish-gated linear unit, GLU"
seo_title: "SwiGLU, la red feed-forward de Llama y Qwen"
seo_description: "En qué se distingue SwiGLU de una red feed-forward corriente, qué hace su compuerta, por qué sus listas en Llama 2 tienen 11 008 números, y código en PyTorch."
answer: "SwiGLU es una forma de construir la red feed-forward, la parte de un modelo de lenguaje que procesa los tokens (palabras o trozos de palabras) de uno en uno. La lista de números que describe un token se multiplica por dos tablas de números aprendidos, los pesos. El primer resultado pasa por una curva suave y se llama compuerta. Se multiplica por el segundo resultado. Donde la compuerta es casi cero, casi nada sigue adelante. Así están hechos los modelos Llama, Qwen, Mistral y DeepSeek."
draw:
  label: "Cuatro números dentro de SwiGLU. La compuerta es 2, 0, 1, 0, el contenido es 3, 5, menos 4, 6, y su producto es 6, 0, menos 4, 0."
  cells:
    - { name: "compuerta", cells: ["+2", "-0", "+1", "-0"] }
    - { name: "contenido", cells: ["-3", "-5", "-−4", "-6"] }
    - { name: "producto", cells: ["+6", "-0", "+−4", "-0"] }
  note: "Cuatro números dentro de SwiGLU, redondos para el ejemplo. La compuerta se multiplica por el contenido, número a número. Donde la compuerta es cero no pasa nada, y donde es mayor que uno el número aumenta."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Qué le dio SwiGLU al modelo de traducción del curso"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Qwen3 escrito en PyTorch, con SwiGLU en cada capa"
sources:
  - "Shazeer, N. (2020). [GLU variants improve transformer](https://arxiv.org/abs/2002.05202). arXiv."
  - "Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2017). [Language modeling with gated convolutional networks](https://arxiv.org/abs/1612.08083). ICML."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [feed-forward, gelu, activation-functions, rmsnorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-swiglu.png
og_image_alt: "SwiGLU, la red feed-forward de Llama y Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

La [red feed-forward](/glossary/feed-forward/) del primer transformer, de 2017, tiene dos tablas de pesos. La primera convierte el vector de un token, la lista de números que lo describe, en una lista más larga. Después los números negativos se cambian por ceros, y la segunda tabla devuelve la longitud anterior. SwiGLU tiene tres tablas.

$$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\mathrm{gate}}) \odot x W_{\mathrm{up}}\big)\, W_{\mathrm{down}}$$

Aquí $$x$$ es el vector del token. Las tablas $$W_{\mathrm{gate}}$$ y $$W_{\mathrm{up}}$$ hacen con él dos listas largas. El signo $$\odot$$ indica que las listas se multiplican número a número. La tabla $$W_{\mathrm{down}}$$ vuelve a acortar el resultado.

SiLU es una curva suave. Los números positivos grandes pasan por ella casi sin cambios, y los negativos grandes quedan casi en cero. También se llama Swish, y GLU significa *gated linear unit*, «unidad lineal con compuerta». De ahí sale el nombre SwiGLU.

## Por qué las listas de Llama 2 tienen 11 008 números

En una red feed-forward corriente la lista interior es cuatro veces más larga que el vector del token. Para un vector de 4096 números, como en Llama 2 7B, son 16 384. En la propia Llama 2 son 11 008. Contemos cuántos pesos hacen falta en cada caso.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def count(net):
    return sum(p.numel() for p in net.parameters())

ordinary = nn.Sequential(nn.Linear(4096, 16384, bias=False), nn.ReLU(),
                         nn.Linear(16384, 4096, bias=False))
print(f"two matrices, 16,384 inside {count(ordinary):,}")
print(f"SwiGLU, 16,384 inside       {count(SwiGLU(4096, 16384)):,}")
print(f"SwiGLU, 11,008 inside       {count(SwiGLU(4096, 11008)):,}")
```

<pre class="gl-out" markdown="0"><code>two matrices, 16,384 inside 134,217,728
SwiGLU, 16,384 inside       201,326,592
SwiGLU, 11,008 inside       135,266,304</code></pre>

La primera línea es la red corriente de dos tablas (*two matrices*), y las otras dos son SwiGLU.

Una tercera tabla de la misma anchura haría la red un 50% más grande. Por eso las listas largas se recortan a unos dos tercios. Dos tercios de 16 384 son 10 923, y Llama 2 lo redondea hacia arriba hasta 11 008, el número más cercano divisible entre 256. Con números así los procesadores trabajan más rápido. El número de pesos queda entonces casi igual que en la red corriente.

## Qué aporta la multiplicación

Una red con [ReLU](/glossary/relu/) multiplica los números de entrada solo por sus pesos, los suma y cambia los negativos por ceros. SwiGLU, además, puede multiplicar un número de entrada por otro. Comprobémoslo con una tarea pequeña, en la que la red tiene que aprender a multiplicar dos números entre −1 y 1.

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, width, inner, out):
        super().__init__()
        self.gate, self.up = nn.Linear(width, inner), nn.Linear(width, inner)
        self.down = nn.Linear(inner, out)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def train(net):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(3000):
        x = torch.rand(256, 2) * 2 - 1  # pairs of numbers from -1 to 1
        loss = ((net(x)[:, 0] - x[:, 0] * x[:, 1]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.rand(10_000, 2) * 2 - 1
    miss = (net(x)[:, 0] - x[:, 0] * x[:, 1]).abs().mean().item()
    weights = sum(p.numel() for p in net.parameters())
    return f"{weights} weights, off by {miss:.4f}"

for seed in (0, 1, 2):
    torch.manual_seed(seed)
    relu = nn.Sequential(nn.Linear(2, 12), nn.ReLU(), nn.Linear(12, 1))
    print("ReLU  ", train(relu))
    print("SwiGLU", train(SwiGLU(2, 7, 1)))
```

<pre class="gl-out" markdown="0"><code>ReLU   49 weights, off by 0.0249
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0234
SwiGLU 50 weights, off by 0.0007
ReLU   49 weights, off by 0.0220
SwiGLU 50 weights, off by 0.0019</code></pre>

Las dos redes tienen unos 50 pesos (*weights*), y cada una se entrenó tres veces. El último número muestra cuánto se aleja la respuesta de la correcta en promedio. SwiGLU es más de diez veces más precisa en las tres pruebas.

Elegimos una tarea que le conviene a SwiGLU. Muestra qué le resulta fácil a una red así. Si los modelos de lenguaje mejoran por la misma razón sigue siendo una pregunta abierta.

## ¿Ayuda a los modelos de lenguaje?

En 2020 Noam Shazeer comparó varias versiones de la red feed-forward en un modelo de lenguaje. Las que tienen compuerta dieron mejor resultado que las demás. El artículo reconoce que no tiene explicación y, en broma, atribuye el éxito a la «benevolencia divina».

Un año después, Sharan Narang y sus colegas probaron decenas de cambios del transformer en igualdad de condiciones. La mayoría no aportó nada. SwiGLU estuvo entre los pocos que ayudaron. En SuperGLUE, un conjunto de tareas de comprensión de textos, la puntuación subió de 71,66 a 76,00.

## Dónde se usa

| Modelo | Números en un vector | Dentro de SwiGLU |
|---|---|---|
| Llama 2 7B | 4096 | 11 008 |
| Llama 3.1 8B | 4096 | 14 336 |
| Mistral 7B | 4096 | 14 336 |
| Qwen3 0.6B | 1024 | 3072 |
| DeepSeek-V3, tres primeras capas | 7168 | 18 432 |

Los dos tercios no son una regla estricta. Llama 3.1 y Mistral usan una lista más larga, de 14 336 números, y sus redes tienen más pesos. Después de la tercera capa, DeepSeek-V3 tiene una [mezcla de expertos](/blog/2026/mixture-of-experts/), muchas redes SwiGLU pequeñas de las que se eligen unas pocas para cada token.

La misma red con [GELU](/glossary/gelu/) en lugar de SiLU se llama GEGLU. La usa ModernBERT, una versión más nueva del modelo BERT.
