---
layout: term
permalink: /ru/glossary/qlora/
term: qlora
title: "QLoRA"
aka: "Quantized LoRA, дообучение в 4 битах"
seo_title: "QLoRA, дообучение большой модели на одной видеокарте"
seo_description: "QLoRA сжимает веса модели до 4 бит и обучает рядом с ними небольшую добавку. Сколько памяти это экономит и как выглядят 4-битные числа, с кодом."
answer: "QLoRA — это способ научить готовую большую модель новой задаче на одной видеокарте. Числа самой модели, её веса, сжимают с обычных 16 бит до 4, места они занимают вчетверо меньше, и больше их не меняют. Рядом ставят небольшую добавку с обычными числами и обучают только её. Так модель с 65 миллиардами весов дообучили на видеокарте, у которой 48 ГБ памяти."
draw:
  label: "Память для дообучения модели с 70 миллиардами весов. Все веса 847 ГБ, LoRA 142 ГБ, QLoRA 38 ГБ."
  rows:
    - { name: "все веса", width: 100, text: "847 ГБ", rest: true }
    - { name: "LoRA", width: 17, text: "142 ГБ", rest: true }
    - { name: "QLoRA", width: 5, text: "38 ГБ" }
  note: "Сколько примерно памяти нужно, чтобы дообучить модель с 70 миллиардами весов. В первом случае меняют все веса, во втором только небольшую добавку, а в третьем ещё и саму модель сжимают до 4 бит."
lessons:
  - url: /blog/2025/adapters/
    why: "QLoRA среди других способов обучать лишь малую часть модели"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "LoRA, та самая небольшая добавка, которую обучает QLoRA"
sources:
  - "Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). NeurIPS."
  - "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
near: [lora, quantization, number-formats, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-qlora.png
og_image_alt: "QLoRA, дообучение большой модели на одной видеокарте"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## На что уходит память

Дополнительное обучение готовой модели называется [дообучением](/glossary/fine-tuning/). При обычном способе на каждый вес нужны четыре числа. Это сам вес, градиент, который показывает, как его поправить, и два средних, которые хранит способ обучения [Adam](/glossary/adam/). Первые два занимают по 2 байта, средние по 4, вместе 12 байт на вес.

[LoRA](/glossary/lora/) саму модель не трогает и обучает рядом с некоторыми большими таблицами чисел по две узкие. Чисел в них мало, поэтому градиенты и средние почти ничего не занимают. Остаются веса модели, по 2 байта.

QLoRA идёт на шаг дальше и хранит эти веса в половине байта, в 4 битах. Такое сжатие называется [квантованием](/glossary/quantization/), отсюда и буква Q в названии.

```python
for name, billions, layers, width in (("8 billion", 8.03, 32, 4096),
                                      ("70 billion", 70.55, 80, 8192)):
    # LoRA of rank 16 on the four square tables of attention (a rough count)
    lora = layers * 4 * 2 * width * 16 / 1e9
    full = billions * (2 + 2 + 8)            # weights, gradients, two averages of Adam
    adapter = billions * 2 + lora * 16       # frozen weights, everything for LoRA
    squeezed = billions * 4.127 / 8 + lora * 16
    print(f"{name:10}  all weights {full:4.0f} GB   LoRA {adapter:4.0f} GB",
          f"  QLoRA {squeezed:3.0f} GB")
```

<pre class="gl-out" markdown="0"><code>8 billion   all weights   96 GB   LoRA   16 GB   QLoRA   4 GB
70 billion  all weights  847 GB   LoRA  142 GB   QLoRA  38 GB</code></pre>

В каждой строке размер модели (*8 billion* — 8 миллиардов весов) и память в гигабайтах при трёх способах, когда меняют все веса (*all weights*), с LoRA и с QLoRA. Для модели с 70 миллиардами весов выходит 38 ГБ вместо 847. Это приблизительный расчёт. Память занимают ещё и числа, которые получаются по пути через сеть, здесь их нет.

## Шестнадцать значений

В 4 битах можно записать только 16 разных чисел. Поэтому веса делят на группы по 64, и для каждой группы хранят наибольшую величину веса, одно обычное число. Каждый вес группы делят на неё и заменяют ближайшим из 16 значений. Когда модель работает, их умножают обратно. Вместе с этим числом на вес уходит 4,127 бита, это видно в программе выше.

Какие 16 значений взять? В нейросети большинство весов близки к нулю, а большие редки. Поэтому около нуля значения стоит расставить гуще. Такой набор называется NF4, от *normal float*, потому что веса распределены примерно по нормальному закону, то есть по кривой в форме колокола.

```python
import torch
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
weights = gpt2.transformer.h[5].mlp.c_fc.weight.detach().T.reshape(-1, 64)
largest = weights.abs().amax(dim=1, keepdim=True)  # one number for 64 weights

# sixteen values placed evenly, and sixteen placed where the weights are
even = torch.linspace(-1, 1, 16)
nf4 = torch.tensor([-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1])

for name, values in (("even", even), ("NF4", nf4)):
    code = (weights / largest).unsqueeze(-1).sub(values).abs().argmin(dim=-1)
    restored = values[code] * largest
    print(f"{name:5} mean error {(weights - restored).abs().mean():.4f}")
print(f"mean size of a weight {weights.abs().mean():.4f}")
print("the first codes", code[0, :10].tolist())
```

<pre class="gl-out" markdown="0"><code>even  mean error 0.0107
NF4   mean error 0.0091
mean size of a weight 0.0996
the first codes [6, 8, 6, 5, 12, 4, 3, 10, 1, 5]</code></pre>

Возьмём одну таблицу весов из небольшой языковой модели GPT-2, сожмём её и восстановим. Если расставить 16 значений равномерно (*even*), восстановленный вес отличается от настоящего в среднем на 0,0107 (*mean error*), а с NF4 на 0,0091. Средняя величина веса (*mean size of a weight*) — около 0,1, то есть вес сбивается примерно на десятую часть.

В последней строке (*the first codes*) показано, что хранится на самом деле. Для каждого веса это место его значения в списке из шестнадцати, от 0 до 15.

## Почему модель всё равно работает

Ошибка в десятую часть каждого веса звучит страшно. Но ошибки бывают в обе стороны и отчасти гасят друг друга, когда складывают тысячи чисел. К тому же добавку обучают поверх сжатой модели, и она может возместить часть потерянного.

Способ опубликовали в 2023 году Тим Деттмерс с коллегами. Они обучили семейство моделей Guanaco, и лучшая из них набрала 99,3 % от результата ChatGPT в сравнении ответов. Обучение заняло один день на одной видеокарте. Оценки ставила GPT-4, и сами авторы советовали относиться к таким сравнениям с осторожностью.

## Что нужно иметь в виду

Обучение идёт медленнее, чем с LoRA, потому что веса на каждом шаге приходится превращать обратно в обычные числа.

Добавка остаётся отдельной. Она занимает десятки или сотни мегабайт, и рядом с одной моделью можно хранить несколько добавок для разных задач.

Если модель вместе с LoRA помещается в память и без сжатия, QLoRA не нужна. Она полезна, когда иначе модель не помещается.
