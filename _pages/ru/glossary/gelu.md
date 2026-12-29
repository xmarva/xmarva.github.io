---
layout: term
permalink: /ru/glossary/gelu/
term: gelu
title: "GELU"
aka: "Gaussian error linear unit"
seo_title: "GELU, плавная функция активации в BERT и GPT-2"
seo_description: "Как устроена GELU, чем она отличается от ReLU, почему у неё три варианта и что будет с GPT-2, если заменить кривую на похожую. С кодом."
answer: "GELU — это функция активации, то есть кривая, через которую нейросеть пропускает каждое число между двумя слоями. Без такой кривой два слоя подряд умели бы не больше, чем один. Большие положительные числа проходят через GELU почти без изменений, большие отрицательные становятся почти нулём, а около нуля кривая плавно изгибается. Она стоит в языковых моделях BERT и GPT-2 и во многих моделях для картинок и звука."
draw:
  label: "Четыре числа после ReLU и после GELU. Минус 3 становится 0 и минус 0,004, минус 1 становится 0 и минус 0,16, 1 становится 1 и 0,84, 3 почти не меняется."
  cells:
    - { name: "до", cells: ["-−3", "-−1", "-1", "-3"] }
    - { name: "ReLU", cells: ["-0", "-0", "+1", "+3"] }
    - { name: "GELU", cells: ["-−0,004", "+−0,16", "+0,84", "+2,996"] }
  note: "Четыре числа до кривой, после ReLU и после GELU. ReLU, функция попроще, превращает в ноль каждое отрицательное число. GELU сделала из −1 число −0,16, то есть часть прошла. Закрашены числа, от которых осталось что-то заметное."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Где GELU стоит в BERT"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2, написанная с нуля, вместе с её GELU"
sources:
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "PyTorch. [GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html). Documentation."
  - "OpenCLIP. [Notes on QuickGELU](https://github.com/mlfoundations/open_clip). GitHub."
near: [relu, activation-functions, swiglu, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gelu.png
og_image_alt: "GELU, плавная функция активации в BERT и GPT-2"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

$$\text{GELU}(x) = x \cdot \Phi(x)$$

Число $$x$$ умножают на долю от нуля до единицы, $$\Phi(x)$$. Чтобы понять, что это за доля, представьте, что мы берём случайные числа из стандартного нормального распределения. Это кривая в форме колокола со средним 0 и стандартным отклонением 1. Большинство чисел лежит около нуля, и чем дальше от нуля, тем реже они встречаются. $$\Phi(x)$$ — это доля случайных чисел, которые меньше $$x$$.

Почти все они меньше 3, поэтому 3 умножают на 0,999 и получают 2,996. Меньше −3 почти ни одного, поэтому −3 умножают на 0,00135 и получают −0,004.

```python
import math
import torch
import torch.nn.functional as F

x = torch.tensor([-3., -2., -1., -0.5, 0., 0.5, 1., 2., 3.])
# the share of random numbers that are smaller than x
below = (1 + torch.erf(x / math.sqrt(2))) / 2
show = lambda v: [round(n, 3) for n in v.tolist()]
print("share", show(below))
print("GELU ", show(x * below))
print("tanh ", show(F.gelu(x, approximate="tanh")))
assert torch.allclose(x * below, F.gelu(x), atol=1e-6)
```

<pre class="gl-out" markdown="0"><code>share [0.001, 0.023, 0.159, 0.309, 0.5, 0.691, 0.841, 0.977, 0.999]
GELU  [-0.004, -0.046, -0.159, -0.154, 0.0, 0.346, 0.841, 1.954, 2.996]
tanh  [-0.004, -0.045, -0.159, -0.154, 0.0, 0.346, 0.841, 1.955, 2.996]</code></pre>

В первой строке (*share*) доля для каждого из девяти чисел, округлённая до трёх знаков, во второй сама GELU. Третья строка посчитана по приближённой формуле, о ней ниже.

## Откуда взялась идея

GELU предложили в 2016 году Дэн Хендрикс и Кевин Гимпел. Они начали с [дропаута](/blog/2026/transformers-from-scratch-02-transformer/#9-the-rest-of-a-layer), приёма, при котором во время обучения часть чисел внутри сети случайно заменяют нулями.

Они предложили решать случайно, оставить число или заменить его нулём, и оставлять с вероятностью $$\Phi(x)$$. Число 1 тогда остаётся в 84 % случаев, а в остальных становится нулём, и в среднем получается 0,84. Это среднее и есть GELU.

## Чем она отличается от ReLU

[ReLU](/glossary/relu/) превращает в ноль каждое отрицательное число, и на её графике в нуле острый угол. График GELU плавный, и небольшие отрицательные числа частично проходят. Самая низкая точка кривой — примерно −0,17, при $$x$$ около −0,75.

При обучении это помогает. Сеть учится, понемногу поправляя свои веса, то есть числа, на которые она умножает, и величина поправки зависит от наклона кривой. Ниже нуля у ReLU наклон нулевой, и поправка пропадает. У GELU около нуля наклон есть, и поправка доходит.

## Три варианта одной функции

У GELU есть точная формула, та, что выше, с ней обучали BERT. Есть и две приближённые, которые раньше считались быстрее.

В первой стоит гиперболический тангенс $$\tanh$$, плавная кривая, которая переводит любое число в промежуток от −1 до 1. С этим вариантом обучали GPT-2.

$$\begin{aligned} y &= x + 0{,}044715\,x^3 \\ \text{GELU}(x) &\approx \frac{x}{2}\,\big(1 + \tanh(y\sqrt{2/\pi})\big) \end{aligned}$$

Вторая называется QuickGELU. Её формула — $$x \cdot \sigma(1{,}702x)$$, где $$\sigma$$ — сигмоида, плавная кривая, которая переводит любое число в промежуток от 0 до 1.

В PyTorch точный вариант — это `nn.GELU()`, а вариант с тангенсом — `nn.GELU(approximate="tanh")`.

Когда запускаете готовую модель, берите тот вариант, с которым её обучали. Например, модель CLIP от OpenAI, которая сопоставляет картинки с подписями, обучали с QuickGELU. Авторы OpenCLIP, её открытой версии, предупреждают, что с обычной GELU такая модель отвечает менее точно.

## Можно ли заменить её в готовой модели?

Заменим кривую в GPT-2, а всё остальное оставим как есть. Попробуем точную GELU, [ReLU](/glossary/relu/) и SiLU, ещё одну плавную кривую с формулой $$x \cdot \sigma(x)$$. Модель читает длинный текст и угадывает каждый следующий токен, а ошибка (*error*) показывает, насколько плохо у неё это получается. Чем ошибка меньше, тем лучше.

```python
import torch
import torch.nn.functional as F
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class Curve(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)

curves = {"GELU, tanh formula": lambda x: F.gelu(x, approximate="tanh"),
          "GELU, exact": F.gelu, "SiLU": F.silu, "ReLU": F.relu}
for name, function in curves.items():
    for layer in gpt2.transformer.h:
        layer.mlp.act = Curve(function)
    with torch.no_grad():
        print(f"{name:20} error {gpt2(ids, labels=ids).loss:.3f}")
```

<pre class="gl-out" markdown="0"><code>GELU, tanh formula   error 3.045
GELU, exact          error 3.045
SiLU                 error 5.772
ReLU                 error 7.262</code></pre>

Между двумя вариантами GELU разницы здесь нет. С SiLU ошибка почти вдвое больше, хотя эта кривая похожа на GELU. Она тоже плавная, только опускается ниже, до −0,28. С ReLU ошибка ещё больше.

SiLU от этого не становится плохой функцией. Языковую модель Llama с самого начала обучали с SiLU, и Llama работает хорошо. Веса модели подобраны под одну определённую кривую, и с другой их пришлось бы доучивать.
