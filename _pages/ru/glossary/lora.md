---
layout: term
permalink: /ru/glossary/lora/
term: lora
title: LoRA
aka: Low-rank adaptation, низкоранговая адаптация
seo_title: LoRA, формула, код и выбор ранга
seo_description: "Как LoRA дообучает большую модель, не меняя её весов. Формула W + BA, код на PyTorch и в библиотеке peft, какой ранг выбрать и что значат r и alpha."
answer: "LoRA — это способ научить готовую модель новой задаче, не трогая её весов, уже выученных чисел. К большой матрице, таблице весов, пристраивают две узкие. Учатся только они, а их произведение служит поправкой к большой. Чисел в узких матрицах мало, поэтому памяти на обучение нужно в разы меньше."
play:
  rank: Ранг
  trained: Обучаемых чисел
  share: Доля от матрицы W
  accuracy: Точность на отзывах (SST-2)
  start: ["12 288", "2,1 %", "90,9 %"]
  note: Всё нарисовано в одном масштабе. Высокая узкая матрица B и широкая низкая A перемножаются в поправку того же размера, что и W. Точность измерена на модели bert-base. В каждом из двенадцати её слоёв поправку прибавляли к двум матрицам внимания, которые делают из слов запросы и значения. Полное дообучение даёт 91,4 %. На ранге 384 в двух узких матрицах было бы столько же чисел, сколько в большой, и вся затея потеряла бы смысл.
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
last_modified_at: 2026-12-30
---

{% include glossary/lora.liquid %}

## Формула LoRA

Возьмём матрицу 768 × 768, в ней 589 824 веса. Поправка нужна такого же размера, но целиком её не учат. Перемножьте две узкие матрицы, $$B$$ (768 × 8) и $$A$$ (8 × 768), и снова выйдет 768 × 768, а чисел в них вместе только 12 288.

$$W' = W + \frac{\alpha}{r}\, B A$$

Большая матрица $$W$$ заморожена, то есть при обучении не меняется, а $$W'$$ — это она же с поправкой. $$A$$ сжимает вход до $$r$$ чисел (у нас их 8, это и есть ранг), $$B$$ разворачивает их обратно. Вначале $$B$$ заполнена нулями, поэтому поправка $$BA$$ тоже равна нулю, и до первого шага обучения модель отвечает так же, как раньше.

Силу поправки задаёт $$\alpha$$. На $$r$$ её делят затем, чтобы при другом ранге не подбирать заново [скорость обучения](/glossary/learning-rate/), то есть длину шага, на который меняются веса.

## LoRA на PyTorch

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

Первая строка повторяет наш счёт. Первое True значит, что до обучения слой отвечает точно так же, как без LoRA.

После обучения поправку прибавляют к большой матрице. Второе True показывает, что ответы от этого не меняются. Лишних умножений больше нет, и модель работает с прежней скоростью.

## LoRA в библиотеке peft

То же самое для bert-base, маленькой модели, которая читает тексты.

```python
from peft import LoraConfig, get_peft_model
from transformers import BertConfig, BertForSequenceClassification

model = BertForSequenceClassification(BertConfig(num_labels=2))  # bert-base, untrained
config = LoraConfig(r=8, lora_alpha=16, target_modules=["query", "value"])
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

<pre class="gl-out" markdown="0"><code>trainable params: 294,912 || all params: 109,778,690 || trainable%: 0.2686</code></pre>

Обучаются (*trainable*) меньше трети процента всех чисел.

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `r` | 8 | ранг, ширина двух новых матриц |
| `lora_alpha` | 8 | сила поправки |
| `target_modules` | зависит от модели | к каким матрицам пристроить. Здесь `query` и `value` вычисляют [запросы и значения](/glossary/query-key-value/) внимания, а `"all-linear"` берёт матрицы всех линейных слоёв |
| `lora_dropout` | 0 | какую долю чисел на входе случайно обнулять при обучении |
| `use_rslora` | False | делить $$\alpha$$ на $$\sqrt{r}$$ вместо $$r$$ |

Если peft отвечает «Please specify target_modules», архитектура ему незнакома. Назовите слои сами, их имена покажет `print(model)`.

## Какой ранг выбрать

Ту же bert-base учили отличать хорошие отзывы о фильмах от плохих, на наборе SST-2. В таблице точность в процентах, среднее по трём запускам, при двух способах делить $$\alpha$$. Полное дообучение даёт 91,4 %.

| Ранг | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| Делим на $$r$$ | 90,3 | 90,7 | 90,9 | 90,6 | 90,9 | 90,6 |
| Делим на $$\sqrt{r}$$ | 90,5 | 90,6 | 90,9 | 90,9 | 91,4 | 91,4 |

На простой задаче хватает и восьми. Если поднимаете ранг выше, включите `use_rslora`. На больших рангах обычное деление на $$r$$ уже мешает: множитель $$\alpha / r$$ становится слишком мал, и поправка слабеет.

## Сколько памяти экономит LoRA

- Чтобы дообучить Llama 3.1 8B целиком, одних весов, градиентов, которые говорят, куда эти веса менять, и записей оптимизатора о прошлых шагах наберётся на 128 ГБ, если хранить каждое число в 32 битах. Можно и экономнее, тогда выйдет 96. С LoRA, когда сама модель лежит в 16 битах, получается около 17 ГБ. С [QLoRA](/glossary/qlora/), где большую модель вдобавок сжимают до 4 бит на вес, меньше пяти.
- У GPT-3 обучаемых весов стало в десять тысяч раз меньше, а файл с результатом ужался с 350 ГБ до 35 МБ.
