---
layout: term
permalink: /ru/glossary/lora/
term: lora
title: LoRA
aka: Low-rank adaptation, низкоранговая адаптация
seo_title: LoRA, формула, код и выбор ранга
seo_description: "Как LoRA дообучает большую модель, не меняя её весов. Формула W + BA, код на PyTorch и в библиотеке peft, какой ранг выбрать и что значат r и alpha."
answer: LoRA дообучает модель, оставляя её веса как есть. К большой матрице пристраивают две узкие, учатся только они, а их произведение служит поправкой к ней.
play:
  rank: Ранг
  trained: Обучаемых чисел
  share: Доля от матрицы W
  accuracy: Точность на SST-2
  start: ["12 288", "2,1 %", "90,9 %"]
  note: Всё нарисовано в одном масштабе. Высокая узкая матрица B и широкая низкая A перемножаются в поправку того же размера, что и W. Точность измерена на bert-base, где поправку получили запросы и значения всех двенадцати слоёв. Полное дообучение даёт 91,4 %. На ранге 384 две узкие матрицы сравнялись бы с большой, и вся затея потеряла бы смысл.
lessons:
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Почему хватает двух узких матриц, с формулами и опытами"
  - url: /blog/2025/adapters/
    why: "LoRA рядом с другими способами экономно дообучить модель"
sources:
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Kalajdzievski, D. (2023). [A rank stabilization scaling factor for fine-tuning with LoRA](https://arxiv.org/abs/2312.03732). arXiv."
near: [qlora, adapter, ia3, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-lora.png
og_image_alt: LoRA, формула, код и выбор ранга
last_modified_at: 2026-12-28
---

{% include glossary/lora.liquid %}

## Формула

$$W' = W + \frac{\alpha}{r}\, B A$$

- $$W$$ — большая матрица, она заморожена.
- $$A$$ сжимает вход до $$r$$ чисел, $$B$$ разворачивает их обратно. Число $$r$$ и называют рангом.
- $$B$$ начинается с нулей, поэтому первый шаг модель делает ровно с того места, где стояла.
- $$\alpha$$ задаёт силу поправки. На $$r$$ делят затем, чтобы при другом ранге не подбирать заново скорость обучения.

## На PyTorch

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

После обучения поправку вливают в большую матрицу, и модель работает с прежней скоростью, будто её никто не трогал.

## В библиотеке peft

```python
from peft import LoraConfig, get_peft_model
from transformers import BertConfig, BertForSequenceClassification

model = BertForSequenceClassification(BertConfig(num_labels=2))  # bert-base, untrained
config = LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"])
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

<pre class="gl-out" markdown="0"><code>trainable params: 294,912 || all params: 109,778,690 || trainable%: 0.2686</code></pre>

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `r` | 8 | ранг, ширина двух новых матриц |
| `lora_alpha` | 8 | сила поправки |
| `target_modules` | зависит от модели | к каким слоям пристроить, `"all-linear"` берёт все линейные |
| `lora_dropout` | 0 | какую долю входа гасить при обучении |
| `use_rslora` | False | делить $$\alpha$$ на $$\sqrt{r}$$ вместо $$r$$ |

Если peft отвечает «Please specify target_modules», архитектура ему незнакома. Назовите слои сами, их имена покажет `print(model)`.

## Какой ранг выбрать

Точность bert-base на SST-2, среднее по трём запускам. Полное дообучение даёт 91,4 %.

| Ранг | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Делим на $$r$$ | 90,3 | 90,7 | 90,9 | 90,6 | 90,9 | 90,6 |
| Делим на $$\sqrt{r}$$ | 90,5 | 90,6 | 90,9 | 90,9 | 91,4 | 91,4 |

На простой задаче хватает и восьми. Если поднимаете ранг выше, включите `use_rslora`, иначе деление на $$r$$ съест всё, что вы прибавили.

## Сколько это экономит

- Чтобы дообучить Llama 3.1 8B целиком, одних весов, градиентов и состояния оптимизатора наберётся на 128 ГБ. С LoRA получается около 17 ГБ, с QLoRA меньше пяти.
- У GPT-3 обучаемых весов стало в десять тысяч раз меньше, а файл с результатом ужался с 350 ГБ до 35 МБ.
