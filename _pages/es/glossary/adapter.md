---
layout: term
permalink: /es/glossary/adapter/
term: adapter
title: Adaptadores y PEFT
aka: Parameter-efficient fine-tuning, ajuste eficiente en parámetros
seo_title: Adaptadores y PEFT, dónde van y cuánto cuestan
seo_description: "Qué son un adaptador y PEFT. Dónde ponen sus pesos LoRA, los adaptadores, (IA)³, BitFit, prefix y prompt tuning, cuántos entrenan y cuánto aciertan. Con código."
answer: Un adaptador es una red pequeña que se inserta en un modelo ya hecho y se entrena en su lugar. Estas formas de ajuste se conocen como PEFT. Entrenan cerca del dos por ciento de los pesos, o mucho menos, y el modelo queda como estaba.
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
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "Junto a las matrices de consultas y valores hay dos estrechas. Su producto sirve de corrección." }
    - { id: adapters, name: Adaptadores, trained: 2379264, share: "2.13", score: "90.9", what: "Después de la atención y después de la red feed-forward se inserta un cuello de botella. Comprime 768 números a 64 y los vuelve a expandir." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "No hay pesos nuevos. Se entrenan solo los sesgos, que ya estaban en cada capa." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Tres vectores por capa. Amplifican y atenúan las claves, los valores y el centro de la red feed-forward." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "Delante de las claves y los valores de cada capa van veinte vectores aprendidos." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Veinte vectores aprendidos van delante del texto. Dentro del modelo todo sigue igual." }
    - { id: head, name: Solo la salida, trained: 0, share: "0", score: "85.9", what: "El modelo está congelado. Se entrena solo el clasificador que viene después." }
  note: Una de las doce capas de bert-base. Elija un método y se encenderán los lugares donde pone sus pesos. El clasificador de la salida se entrena siempre, por eso no se cuenta.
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
last_modified_at: 2026-12-28
---

{% include glossary/adapter.liquid %}

## Cómo funciona un adaptador

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

Un vector de 768 números se comprime a 64, pasa por una no linealidad y se vuelve a expandir. El propio vector va por fuera y se suma a lo que sale. La matriz $$W_{\text{up}}$$ empieza en cero, así que el primer paso del entrenamiento encuentra el modelo tal como era.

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

En el artículo de Neil Houlsby y sus colegas hay dos adaptadores por capa, uno después de la atención y otro después de la red feed-forward. Los dos van antes de la conexión residual y de la normalización.

## Los métodos, comparados

| Método | Dónde van sus pesos | Se entrenan | Aciertos |
|---|---|---|---|
| Modelo entero | en todas partes | 109 millones | 91,4% |
| LoRA, rango 8 | junto a consultas y valores | 294 912 | 90,9% |
| Adaptadores, dos por capa | después de la atención y de la red | 2 379 264 | 90,9% |
| BitFit | en los sesgos, que ya estaban | 102 144 | 90,2% |
| (IA)³ | multiplicadores en claves, valores y red | 55 296 | 89,6% |
| Prefix tuning | delante de claves y valores | 368 640 | 88,3% |
| Prompt tuning | delante del texto | 15 360 | 85,5% |

Es bert-base después de tres épocas con 10 000 frases de SST-2, con la media de tres entrenamientos. El ajuste completo tardó 97 segundos y ocupó 2,28 GiB de memoria de la GPU. LoRA, 48 segundos y 1,26 GiB.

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

En ejemplos viejos aparece `from transformers.adapters import AdapterConfig`. Hoy esa importación falla con ModuleNotFoundError, porque la biblioteca se independizó. Escriba `from adapters import AdapterConfig`.
