---
layout: term
permalink: /ru/glossary/rmsnorm/
term: rmsnorm
title: "RMSNorm"
aka: "Root mean square normalization"
seo_title: "RMSNorm, упрощённая LayerNorm в Llama и Qwen"
seo_description: "Чем RMSNorm отличается от LayerNorm, почему модель обходится без вычитания среднего, что происходит в 16 битах, и проверка на GPT-2 с кодом."
answer: "RMSNorm приводит список чисел внутри нейросети к стандартному размеру. Каждое число делят на одну и ту же величину, которая показывает, насколько велики числа в этом списке. Без этого числа от слоя к слою растут, пока вычисление не сломается. LayerNorm, способ постарше, сначала ещё вычитает среднее. RMSNorm этот шаг пропускает, поэтому считается быстрее, а качество модели остаётся примерно таким же. Она стоит в языковых моделях Llama, Qwen, Mistral и DeepSeek."
draw:
  label: "Список 2, 4, 6, 8. После RMSNorm это 0,37, 0,73, 1,10, 1,46. После LayerNorm это минус 1,34, минус 0,45, 0,45, 1,34."
  cells:
    - { name: "список", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "RMSNorm", cells: ["+0,37", "+0,73", "+1,10", "+1,46"] }
    - { name: "LayerNorm", cells: ["-−1,34", "-−0,45", "-0,45", "-1,34"] }
  note: "Один список чисел после RMSNorm и после LayerNorm. RMSNorm только уменьшила числа, и последнее по-прежнему вчетверо больше первого. LayerNorm ещё и сдвинула их, чтобы среднее стало нулём."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "RMSNorm в коде и её место в Llama"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Какая нормализация стоит в нынешних небольших моделях"
sources:
  - "Zhang, B., & Sennrich, R. (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). NeurIPS."
  - "Narang, S., Chung, H. W., Tay, Y., et al. (2021). [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972). EMNLP."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
near: [layernorm, swiglu, number-formats, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-rmsnorm.png
og_image_alt: "RMSNorm, упрощённая LayerNorm в Llama и Qwen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}$$

Здесь $$x$$ — список из $$d$$ чисел, например вектор, который описывает один токен. Под чертой их среднее квадратичное, по-английски *root mean square*, отсюда буквы RMS. Каждое число возводят в квадрат, берут среднее этих квадратов, а из него корень. Получается обычная величина чисел без учёта знака. Крошечное число $$\epsilon$$ нужно, чтобы никогда не делить на ноль.

Буквой $$\gamma$$ обозначен список выученных чисел, по одному на каждое число в $$x$$. С его помощью модель выбирает нужный ей масштаб. Знак $$\odot$$ значит, что списки перемножают число за числом.

```python
import torch
from torch import nn

def rms_norm(x, scale, eps=1e-6):
    size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)
    return scale * x / size

show = lambda v: [round(n, 2) for n in v.tolist()]
for x in (torch.tensor([2., 4., 6., 8.]), torch.tensor([3., -5., 4., -2.])):
    print("vector   ", show(x))
    print("RMSNorm  ", show(rms_norm(x, torch.ones(4))))
    print("PyTorch  ", show(nn.RMSNorm(4, eps=1e-6)(x)))
    print("LayerNorm", show(nn.LayerNorm(4)(x)))
```

<pre class="gl-out" markdown="0"><code>vector    [2.0, 4.0, 6.0, 8.0]
RMSNorm   [0.37, 0.73, 1.1, 1.46]
PyTorch   [0.37, 0.73, 1.1, 1.46]
LayerNorm [-1.34, -0.45, 0.45, 1.34]
vector    [3.0, -5.0, 4.0, -2.0]
RMSNorm   [0.82, -1.36, 1.09, -0.54]
PyTorch   [0.82, -1.36, 1.09, -0.54]
LayerNorm [0.82, -1.36, 1.09, -0.54]</code></pre>

Наша функция даёт то же, что и функция из PyTorch. Для первого списка RMSNorm и [LayerNorm](/glossary/layernorm/) дают разные результаты. У второго списка среднее равно нулю, вычитать нечего, и результаты одинаковы.

## Почему среднее можно не трогать

RMSNorm предложили в 2019 году Бяо Чжан и Рико Зеннрих. Они предположили, что LayerNorm помогает, потому что следит за величиной чисел, а вычитать среднее не нужно.

Проверим это на языковой модели GPT-2. Её обучали с LayerNorm. Мы перестанем вычитать среднее и ничего не будем доучивать.

```python
import torch
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

means = []

class NoMean(nn.Module):  # LayerNorm that no longer subtracts the mean
    def __init__(self, old):
        super().__init__()
        self.old = old

    def forward(self, x):
        means.append((x.mean(dim=-1).abs() / x.std(dim=-1)).median().item())
        size = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        return self.old.weight * x / size + self.old.bias

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)
body = gpt2.transformer
with torch.no_grad():
    print(f"LayerNorm      error {gpt2(ids, labels=ids).loss:.2f}")
    for layer in body.h:
        layer.ln_1, layer.ln_2 = NoMean(layer.ln_1), NoMean(layer.ln_2)
    body.ln_f = NoMean(body.ln_f)
    print(f"without mean   error {gpt2(ids, labels=ids).loss:.2f}")
print(f"the mean is {min(means):.3f} to {max(means):.3f} of the spread")
```

<pre class="gl-out" markdown="0"><code>LayerNorm      error 3.05
without mean   error 3.18
the mean is 0.010 to 0.023 of the spread</code></pre>

Ошибка (*error*) показывает, насколько плохо модель угадывает следующий токен в длинном тексте. Она выросла с 3,05 до 3,18, то есть модель работает почти как прежде. Для сравнения, если в той же модели заменить [функцию активации](/glossary/gelu/), ошибка на том же тексте становится больше 5.

Последняя строка объясняет почему. В векторах внутри GPT-2 среднее составляет всего 1–2 % от разброса, то есть от того, насколько числа обычно отстоят от среднего. Оно так близко к нулю, что его вычитание мало что меняет.

Небольшая потеря здесь возникла, потому что веса GPT-2 подобраны под LayerNorm. Если обучать модель с RMSNorm с самого начала, она под неё и подстроится. В 2021 году Шаран Наранг с коллегами проверили десятки изменений трансформера, и RMSNorm оказалась среди немногих, которые улучшили результат. Обучение с ней к тому же шло быстрее.

Авторы RMSNorm измерили и выигрыш во времени. Трансформер-переводчик с ней обучался примерно на 7 % быстрее.

## Квадраты не помещаются в 16 бит

Чтобы сберечь память, под каждое число модели часто отводят 16 бит, то есть 16 нулей и единиц. Чем меньше бит, тем меньше самое большое число, которое можно записать. В одном из таких [форматов](/glossary/number-formats/), float16, это 65 504. RMSNorm возводит числа в квадрат, а квадрат 300 — это уже 90 000.

```python
import torch

x = torch.tensor([300., -200., 100., 50.])
print("16 bits", (x.half() ** 2).mean().sqrt().item())
print("32 bits", round((x ** 2).mean().sqrt().item(), 1))
```

<pre class="gl-out" markdown="0"><code>16 bits inf
32 bits 188.7</code></pre>

В 16 битах (*16 bits*) получается `inf`, то есть бесконечность, а в 32 битах ответ верный. Поэтому в готовых моделях числа для RMSNorm переводят в 32 бита, а после неё обратно. Если пишете её сами, сделайте так же.

## Где она встречается

RMSNorm стоит в Llama, Qwen, Mistral и DeepSeek. Узнать её можно по файлу с настройками модели, `config.json`, в нём есть строка `rms_norm_eps`. В ней записана $$\epsilon$$ из формулы. В PyTorch есть готовая функция, `nn.RMSNorm`.
