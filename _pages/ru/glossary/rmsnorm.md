---
layout: term
permalink: /ru/glossary/rmsnorm/
term: rmsnorm
title: "RMSNorm"
aka: "Root mean square normalization"
seo_title: "RMSNorm, упрощённая LayerNorm в Llama и Qwen"
seo_description: "Чем RMSNorm отличается от LayerNorm, почему модель обходится без вычитания среднего, что происходит в 16 битах, и проверка на GPT-2 с кодом."
answer: "RMSNorm — это шаг внутри нейросети, который держит числа в одном масштабе, иначе от слоя к слою они вырастут так, что вычисление сломается. Слово описано списком чисел, и весь этот список делят на обычную величину его чисел. LayerNorm, способ постарше, сначала ещё вычитает среднее, а RMSNorm этот шаг пропускает. Считать так быстрее, а модель работает примерно так же хорошо."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/rmsnorm.liquid %}

## На что RMSNorm делит числа

Языковая модель описывает каждый токен, то есть слово или его кусочек, списком чисел. От слоя к слою эти числа растут, поэтому их то и дело возвращают к прежнему масштабу, делят на обычную для этого списка величину.

Считают её так. Каждое число возводят в квадрат, чтобы не мешал знак, берут среднее квадратов, а из него корень. По-английски это *root mean square*, «среднее квадратичное», отсюда и буквы RMS.

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}$$

Под чертой стоит обычная величина чисел из списка $$x$$, всего их $$d$$. Крошечное $$\epsilon$$ не даёт поделить на ноль. Результат умножают, число за числом (это и значит $$\odot$$), на выученный список $$\gamma$$, так модель выбирает нужный ей масштаб.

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

Наша функция даёт то же, что и готовая `nn.RMSNorm` из PyTorch. Первый список она сжала, но все числа остались положительными, а [LayerNorm](/glossary/layernorm/) передвинула его середину в ноль, и два числа ушли в минус. У второго списка среднее и без того нулевое, вычитать нечего, поэтому все три ответа совпали.

## Почему среднее можно не вычитать

В 2019 году Бяо Чжан и Рико Зеннрих предположили, что LayerNorm помогает, потому что следит за величиной чисел, а среднее вычитает зря. Без вычитания и получилась RMSNorm.

Проверим догадку на языковой модели GPT-2. Её обучали с LayerNorm, а мы перестанем вычитать среднее и ничего не будем доучивать.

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

Ошибка (*error*) показывает, насколько плохо модель угадывает следующий токен в длинном тексте. Она выросла с 3,05 до 3,18, и это немного. Если в той же модели заменить [функцию активации](/glossary/gelu/), ошибка на том же тексте перевалит за 5.

Почему GPT-2 почти не заметила подмены, видно по последней строке. Среднее в её списках и так рядом с нулём, это всего 1–2 % от разброса, то есть от того, насколько числа обычно отстоят от среднего.

Небольшая потеря всё же есть, потому что веса GPT-2, выученные ею числа, подобраны под LayerNorm. Модель, которую обучают с RMSNorm с самого начала, под неё и подстроится.

В 2021 году Шаран Наранг с коллегами проверили десятки изменений [трансформера](/glossary/transformer/), нейросети, на которой построены языковые модели. Результат улучшили немногие, и RMSNorm среди них. Обучение с ней к тому же шло быстрее. У самих авторов RMSNorm трансформер-переводчик обучался быстрее примерно на 7 %.

## Почему в 16 битах получается бесконечность

Чтобы сберечь память, под каждое число модели часто отводят 16 бит, то есть 16 нулей и единиц, и большие числа туда не помещаются. В [формате](/glossary/number-formats/) float16 предел — 65 504, а RMSNorm возводит числа в квадрат, и уже из 300 получается 90 000.

```python
import torch

x = torch.tensor([300., -200., 100., 50.])
print("16 bits", (x.half() ** 2).mean().sqrt().item())
print("32 bits", round((x ** 2).mean().sqrt().item(), 1))
```

<pre class="gl-out" markdown="0"><code>16 bits inf
32 bits 188.7</code></pre>

В 16 битах (*16 bits*) вышло `inf`, бесконечность, а в 32 битах ответ верный. Поэтому в готовых моделях числа перед RMSNorm переводят в 32 бита, а после неё обратно. Если пишете её сами, сделайте так же.

## Как узнать, что в модели стоит RMSNorm

Она есть в Llama, Qwen, Mistral и DeepSeek. Выдаёт её строка `rms_norm_eps` в файле с настройками модели, `config.json`, там записано то самое $$\epsilon$$ из формулы.
