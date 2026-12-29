---
layout: term
permalink: /ru/glossary/layernorm/
term: layernorm
title: "LayerNorm"
aka: "Layer normalization, нормализация слоя"
seo_title: "Как LayerNorm не даёт числам в модели разрастись"
seo_description: "Что LayerNorm делает с числами внутри модели, что будет с GPT-2 без неё, где она стоит в слое и чем отличается от BatchNorm. С примерами кода."
answer: "LayerNorm приводит список чисел внутри нейросети к стандартному виду. Она вычитает из них среднее и делит их на разброс. После этого среднее равно нулю, а обычная величина числа — единице. В языковой модели это делают в каждом слое. Без этого числа от слоя к слою растут, пока вычисление не сломается."
draw:
  label: "Два списка чисел, 2, 4, 6, 8 и 200, 400, 600, 800. После LayerNorm оба превращаются в минус 1,34, минус 0,45, 0,45, 1,34."
  cells:
    - { name: "список", cells: ["-2", "-4", "-6", "-8"] }
    - { name: "в 100 раз больше", cells: ["-200", "-400", "-600", "-800"] }
    - { name: "после LayerNorm", cells: ["+−1,34", "+−0,45", "+0,45", "+1,34"] }
  note: "Два списка, второй в сто раз больше первого. После LayerNorm оба превращаются в один и тот же, он в нижней строке."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "LayerNorm в трансформере, написанном с нуля"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Нормализация до вычисления и после него, сравнение"
sources:
  - "Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer normalization](https://arxiv.org/abs/1607.06450). arXiv."
  - "Ioffe, S., & Szegedy, C. (2015). [Batch normalization: accelerating deep network training by reducing internal covariate shift](https://arxiv.org/abs/1502.03167). ICML."
  - "Xiong, R., Yang, Y., He, D., et al. (2020). [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745). ICML."
  - "Zhu, J., Chen, X., He, K., LeCun, Y., & Liu, Z. (2025). [Transformers without normalization](https://arxiv.org/abs/2503.10622). CVPR."
near: [rmsnorm, residual-connection, warmup, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-layernorm.png
og_image_alt: "Как LayerNorm не даёт числам в модели разрастись"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

Здесь $$x$$ — список чисел, например вектор, который описывает один токен. $$\mu$$ — среднее этих чисел, а $$\sigma^2$$ — их дисперсия, то есть средний квадрат расстояния до $$\mu$$. Корень из дисперсии — это разброс, он показывает, насколько числа обычно отстоят от среднего. Крошечное число $$\epsilon$$ нужно, чтобы никогда не делить на ноль.

Буквами $$\gamma$$ и $$\beta$$ обозначены два списка выученных чисел. После нормализации каждое число умножают на свою $$\gamma$$ и сдвигают на свою $$\beta$$, так что модель может выбрать удобный для себя масштаб. Знак $$\odot$$ значит, что списки перемножают число за числом.

```python
import torch
from torch import nn

def layer_norm(x, scale, shift, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return scale * (x - mean) / torch.sqrt(variance + eps) + shift

x = torch.tensor([[2., 4., 6., 8.]])
norm = nn.LayerNorm(4)  # at the start the scale is 1 and the shift is 0
show = lambda v: [round(n, 2) for n in v[0].tolist()]
print("by hand  ", show(layer_norm(x, norm.weight, norm.bias)))
print("PyTorch  ", show(norm(x)))
print("100 times", show(norm(100 * x)))
print("plus 50  ", show(norm(x + 50)))
```

<pre class="gl-out" markdown="0"><code>by hand   [-1.34, -0.45, 0.45, 1.34]
PyTorch   [-1.34, -0.45, 0.45, 1.34]
100 times [-1.34, -0.45, 0.45, 1.34]
plus 50   [-1.34, -0.45, 0.45, 1.34]</code></pre>

В первых двух строках наша функция (*by hand*) даёт то же, что и функция из PyTorch. В двух следующих мы увеличили все числа в сто раз (*100 times*) или прибавили к каждому 50 (*plus 50*). Результат не изменился.

## Что бывает без неё

Каждый слой языковой модели прибавляет свой результат к вектору токена, и числа в векторе постепенно растут. Измерим это в языковой модели GPT-2, а потом отключим LayerNorm внутри слоёв.

```python
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "Ada Lovelace wrote the first program for a machine never built."
ids = tokenizer(text, return_tensors="pt").input_ids

sizes = []  # the mean size of a number in the last vector, signs ignored
for layer in gpt2.transformer.h:
    layer.register_forward_pre_hook(lambda module, given:
        sizes.append(given[0][0, -1].abs().mean().item()))
with torch.no_grad():
    print("with LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.1f}" for size in sizes])
    sizes.clear()
    for layer in gpt2.transformer.h:
        layer.ln_1 = layer.ln_2 = nn.Identity()  # does nothing
    print("without LayerNorm")
    print("error", round(gpt2(ids, labels=ids).loss.item(), 2))
    print("sizes", *[f"{size:.0e}" for size in sizes])
```

<pre class="gl-out" markdown="0"><code>with LayerNorm
error 4.45
sizes 0.1 0.7 0.7 0.8 0.9 1.0 1.2 1.5 1.8 2.2 2.7 3.5
without LayerNorm
error nan
sizes 8e-02 5e+01 9e+03 7e+06 1e+09 1e+12 8e+13 2e+16 4e+18 nan nan nan</code></pre>

Число *error* показывает, насколько плохо модель угадывает каждый следующий токен. *Sizes* — это средняя величина чисел без учёта знака в векторе последнего токена перед каждым из двенадцати слоёв.

С LayerNorm (*with LayerNorm*) числа выросли с 0,1 до 3,5. Перед каждым вычислением их выравнивают, поэтому такой рост не вредит.

Без неё (*without LayerNorm*) каждый слой получает числа больше привычных и выдаёт ещё большие. Перед девятым слоем это уже 4e+18, то есть четвёрка с восемнадцатью нулями. При дальнейших умножениях получаются числа, которые не помещаются в отведённую им память. Вместо ответа выходит `nan`, *not a number*, «не число».

GPT-2 обучали с LayerNorm, и она от неё зависит. Модель можно обучить и без неё, если числа сдерживает что-то другое. В 2025 году Цзячэнь Чжу с коллегами заменили нормализацию гиперболическим тангенсом, простой кривой, которая переводит любое число в промежуток от −1 до 1, и качество не упало.

## До вычисления или после

Языковые модели построены на трансформере. В первом, 2017 года, LayerNorm стояла после сложения, в котором результат слоя прибавляют к вектору. Это называют post-norm. Так же устроена модель BERT.

GPT-2 и большинство более поздних моделей нормализуют числа перед вычислением. Это называют pre-norm. В 2020 году Жуйбинь Сюн с коллегами показали, что это даёт. С post-norm в начале обучения веса приходится менять совсем понемногу, иначе оно срывается. Это называется [разогревом](/blog/2026/transformers-from-scratch-05-llama/#first-warm-up). С pre-norm можно обойтись без него.

## LayerNorm и BatchNorm

BatchNorm — более старая нормализация, она часто встречается в сетях для картинок. Разница в том, по каким числам берут среднее.

| | LayerNorm | BatchNorm |
|---|---|---|
| Что усредняют | все числа одного списка | числа на одном и том же месте списка во всех примерах, которые обрабатывают вместе |
| Зависит ли результат от других примеров? | нет | да, при обучении |
| Когда моделью пользуются | работает как при обучении | берёт средние, сохранённые при обучении |
| Где встречается | языковые модели | сети для картинок, например ResNet |

Тексты бывают разной длины, и до дальних мест доходят лишь немногие из них. Среднее по нескольким примерам там ненадёжно, поэтому языковым моделям больше подходит нормализация, которой другие примеры не нужны.

Во многих новых моделях стоит [RMSNorm](/glossary/rmsnorm/), вариант попроще, который не вычитает среднее.
