---
layout: term
permalink: /es/glossary/lora/
term: lora
title: LoRA
aka: Low-rank adaptation, adaptación de rango bajo
seo_title: LoRA, la fórmula, el código y el rango
seo_description: "Cómo LoRA ajusta un modelo grande sin cambiar sus pesos. La fórmula W + BA, código en PyTorch y en peft, qué rango elegir y qué significan r y alpha."
answer: LoRA ajusta un modelo y deja sus pesos como estaban. Junto a una matriz grande se ponen dos estrechas, solo se entrenan ellas, y su producto sirve de corrección.
play:
  rank: Rango
  trained: Números que se entrenan
  share: Parte de la matriz W
  accuracy: Aciertos en SST-2
  start: ["12 288", "2,1%", "90,9%"]
  note: Todo está dibujado a la misma escala. La B, alta y estrecha, y la A, ancha y baja, se multiplican y dan una corrección del tamaño de W. Los aciertos se midieron con bert-base y LoRA en las consultas y los valores de las doce capas. El ajuste completo da un 91,4%. Con rango 384 las dos estrechas igualarían a la grande, y ya no tendrían sentido.
lessons:
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Por qué bastan dos matrices estrechas, con fórmulas y experimentos"
  - url: /blog/2025/adapters/
    why: "LoRA junto a otras formas de ajustar un modelo con poco"
sources:
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Kalajdzievski, D. (2023). [A rank stabilization scaling factor for fine-tuning with LoRA](https://arxiv.org/abs/2312.03732). arXiv."
near: [qlora, adapter, ia3, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-lora.png
og_image_alt: LoRA, la fórmula, el código y el rango
last_modified_at: 2026-12-28
---

{% include glossary/lora.liquid %}

## La fórmula

$$W' = W + \frac{\alpha}{r}\, B A$$

- $$W$$ es la matriz grande y está congelada.
- $$A$$ comprime la entrada a $$r$$ números y $$B$$ los vuelve a expandir. Ese $$r$$ es el rango.
- $$B$$ empieza en cero, así que el modelo da su primer paso exactamente desde donde estaba.
- $$\alpha$$ fija la fuerza de la corrección. Se divide por $$r$$ para no tener que buscar otra tasa de aprendizaje cada vez que cambia el rango.

## En PyTorch

```python
import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)  # the old weights stay as they are
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # so W + BA starts as W
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


layer = LoRA(nn.Linear(768, 768))
trained = sum(p.numel() for p in layer.parameters() if p.requires_grad)
print(trained, "of", layer.base.weight.numel())

x = torch.randn(4, 768)
print(torch.equal(layer(x), layer.base(x)))  # nothing has changed yet

nn.init.normal_(layer.B, std=0.01)  # as if it had been trained
before = layer(x)
with torch.no_grad():
    layer.base.weight += layer.scale * layer.B @ layer.A  # merge
print(torch.allclose(before, layer.base(x), atol=1e-4))
```

<pre class="gl-out" markdown="0"><code>12288 of 589824
True
True</code></pre>

Al terminar el entrenamiento, la corrección se vierte en la matriz grande y el modelo funciona tan rápido como antes.

## En la biblioteca peft

```python
from peft import LoraConfig, get_peft_model
from transformers import BertConfig, BertForSequenceClassification

model = BertForSequenceClassification(BertConfig(num_labels=2))  # bert-base, untrained
config = LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"])
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

<pre class="gl-out" markdown="0"><code>trainable params: 294,912 || all params: 109,778,690 || trainable%: 0.2686</code></pre>

| Parámetro | Por defecto | Qué hace |
|---|---|---|
| `r` | 8 | el rango, el ancho de las dos matrices nuevas |
| `lora_alpha` | 8 | la fuerza de la corrección |
| `target_modules` | depende del modelo | qué capas reciben LoRA, `"all-linear"` toma todas las lineales |
| `lora_dropout` | 0 | qué parte de la entrada se apaga al entrenar |
| `use_rslora` | False | dividir $$\alpha$$ por $$\sqrt{r}$$ en lugar de $$r$$ |

Si peft responde «Please specify target_modules», no conoce su arquitectura. Nombre usted mismo las capas, `print(model)` muestra cómo se llaman.

## Qué rango elegir

Aciertos de bert-base en SST-2, en porcentaje, con la media de tres entrenamientos. El ajuste completo da un 91,4%.

| Rango | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Dividido por $$r$$ | 90,3 | 90,7 | 90,9 | 90,6 | 90,9 | 90,6 |
| Dividido por $$\sqrt{r}$$ | 90,5 | 90,6 | 90,9 | 90,9 | 91,4 | 91,4 |

En una tarea sencilla basta con ocho. Si sube más, active `use_rslora`, porque de lo contrario la división por $$r$$ se come lo que añadió.

## Cuánto ahorra

- Para ajustar Llama 3.1 8B entero, solo los pesos, los gradientes y el estado del optimizador ocupan 128 GB. Con LoRA son unos 17 GB, y con QLoRA, menos de cinco.
- En GPT-3 se entrenaron diez mil veces menos pesos, y el archivo con el resultado pasó de 350 GB a 35 MB.
