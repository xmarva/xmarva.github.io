---
layout: term
permalink: /es/glossary/adapter/
term: adapter
title: Adaptadores y PEFT
aka: Parameter-efficient fine-tuning, ajuste eficiente en parámetros
seo_title: Adaptadores y PEFT, dónde van y cuánto cuestan
seo_description: "Qué son un adaptador y PEFT. Dónde ponen sus pesos LoRA, los adaptadores, (IA)³, BitFit, prefix y prompt tuning, cuántos entrenan y cuánto aciertan. Con código."
answer: Un adaptador es una red pequeña que se inserta en un modelo ya hecho y se entrena en vez de él. Ajustar un modelo es seguir entrenándolo para una tarea nueva, y las formas económicas de hacerlo, como esta, se conocen como PEFT. Entrenan cerca del dos por ciento de los pesos, o mucho menos, y el modelo queda como estaba.
play:
  text: texto
  attention: Atención
  feedforward: Red feed-forward
  head: Clasificador
  trained: Pesos que se entrenan
  share: Parte del modelo
  accuracy: Aciertos en SST-2
  methods:
    - { id: full, name: Modelo entero, trained: 109483778, share: "100", score: "91.4", what: "Ajuste completo. Se entrenan todas las matrices, y cada tarea termina con su propia copia del modelo." }
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "Junto a cada una de las matrices que calculan las consultas y los valores de la atención hay dos matrices estrechas. Su producto se suma a la grande como corrección." }
    - { id: adapters, name: Adaptadores, trained: 2379264, share: "2.13", score: "90.9", what: "Después de la atención y después de la red feed-forward se inserta un cuello de botella. Comprime 768 números a 64 y los vuelve a expandir." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "No hay pesos nuevos. Se entrenan solo los sesgos, los números que la capa suma después de multiplicar por su matriz. Ya estaban en cada capa." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Tres vectores por capa. Por ellos se multiplican las claves, los valores y los números del centro de la red feed-forward, y unas señales se refuerzan mientras otras se debilitan." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "Delante de las claves y los valores de cada capa van veinte vectores aprendidos." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Veinte vectores aprendidos van delante del texto. Dentro del modelo todo sigue igual." }
    - { id: head, name: Solo la salida, trained: 0, share: "0", score: "85.9", what: "El modelo está congelado. Se entrena solo el clasificador que viene después." }
  note: Es una de las doce capas del modelo de lenguaje bert-base. Los aciertos se midieron en el conjunto SST-2, donde el modelo decide si una reseña elogia la película o no. Elija un método y se encenderán los lugares donde pone sus pesos. El clasificador de la salida se entrena siempre, por eso no se cuenta.
lessons:
  - url: /blog/2025/adapters/
    why: "Todos estos métodos en código y en una sola comparación"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "El más popular de ellos, en detalle"
sources:
  - "Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). ICML."
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., & Raffel, C. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). NeurIPS."
  - "Ben-Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). ACL."
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv."
near: [lora, ia3, qlora, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-adapter.png
og_image_alt: Adaptadores y PEFT, dónde van y cuánto cuestan
last_modified_at: 2026-12-29
---

{% include glossary/adapter.liquid %}

## Cómo funciona un adaptador

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

Aquí $$h$$ es el vector de un token. La matriz $$W_{\text{down}}$$ lo comprime de 768 números a 64, $$\sigma$$ es una [función de activación](/glossary/activation-functions/) y $$W_{\text{up}}$$ vuelve a expandir el resultado. A eso se le suma el $$h$$ original. Al comienzo del entrenamiento $$W_{\text{up}}$$ solo tiene ceros, así que el adaptador no añade nada y el modelo funciona como antes.

```python
import torch
import torch.nn.functional as F
from torch import nn


class Adapter(nn.Module):
    def __init__(self, d=768, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)  # adds nothing until training moves it
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))


adapter = Adapter()
h = torch.randn(1, 9, 768)
print(torch.equal(adapter(h), h))
one = sum(p.numel() for p in adapter.parameters())
print(one, "in one adapter,", 24 * one, "in the 12 layers of BERT")
```

<pre class="gl-out" markdown="0"><code>True
99136 in one adapter, 2379264 in the 12 layers of BERT</code></pre>

En el artículo de Neil Houlsby y sus colegas hay dos adaptadores por capa. Uno va después de la [atención](/glossary/self-attention/), con la que las palabras intercambian información, y el otro después de la red feed-forward, que procesa cada palabra por separado. Los dos van antes del punto donde al resultado se le suma la entrada de esa parte de la capa (la [conexión residual](/blog/2026/transformers-from-scratch-02-transformer/#9-the-rest-of-a-layer)) y se igualan los números del vector (la normalización).

## Los métodos, comparados

Las consultas, las claves y los valores de la tabla son [tres vectores](/glossary/query-key-value/) que la atención calcula para cada token.

| Método | Dónde van sus pesos | Se entrenan | Aciertos |
|---|---|---|---|
| Modelo entero | en todas partes | 109 millones | 91,4% |
| [LoRA](/glossary/lora/), rango 8 | junto a consultas y valores | 294 912 | 90,9% |
| Adaptadores, dos por capa | después de la atención y de la red feed-forward | 2 379 264 | 90,9% |
| BitFit | en los sesgos, que ya estaban | 102 144 | 90,2% |
| (IA)³ | multiplicadores en las claves, los valores y la red feed-forward | 55 296 | 89,6% |
| Prefix tuning | delante de claves y valores | 368 640 | 88,3% |
| Prompt tuning | delante del texto | 15 360 | 85,5% |

Es bert-base después de tres épocas, es decir, tres pasadas por 10 000 frases de SST-2, con la media de tres entrenamientos. El ajuste completo tardó 97 segundos y ocupó 2,28 GiB de memoria de la GPU. LoRA, 48 segundos y 1,26 GiB.

## Qué biblioteca usar

En [`peft`](https://huggingface.co/docs/peft), de Hugging Face, están LoRA, (IA)³, prefix tuning y prompt tuning. Para los adaptadores en sentido estricto vaya a [`adapters`](https://docs.adapterhub.ml), de AdapterHub.

```python
import adapters
from transformers import BertConfig, BertModel

model = BertModel(BertConfig())  # bert-base, untrained
adapters.init(model)
model.add_adapter("sst2", config="double_seq_bn")  # two in every layer, as in the paper
model.train_adapter("sst2")  # freezes everything else
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

<pre class="gl-out" markdown="0"><code>1789056</code></pre>

Son menos pesos que en la tabla, porque la biblioteca comprime el vector a 48 números de forma predeterminada, y nosotros lo comprimimos a 64.

En ejemplos viejos aparece `from transformers.adapters import AdapterConfig`. Hoy esa importación falla con ModuleNotFoundError, porque los adaptadores tienen ahora su propia biblioteca, `adapters`. Escriba `from adapters import AdapterConfig`.
