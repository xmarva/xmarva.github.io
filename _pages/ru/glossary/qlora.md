---
layout: term
permalink: /ru/glossary/qlora/
term: qlora
title: "QLoRA"
aka: "Quantized LoRA, дообучение в 4 битах"
seo_title: "QLoRA, дообучение большой модели на одной видеокарте"
seo_description: "QLoRA сжимает веса модели до 4 бит и обучает рядом с ними небольшую добавку. Сколько памяти это экономит и как выглядят 4-битные числа, с кодом."
answer: "QLoRA — это способ научить готовую большую модель новой задаче на одной видеокарте. Веса модели, то есть числа, которые она выучила, сжимают с обычных 16 бит до 4 и больше не трогают. Рядом ставят небольшую добавку с обычными числами и обучают только её. Так модель с 65 миллиардами весов дообучили на карте, у которой 48 ГБ памяти."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/qlora.liquid %}

## На что уходит память при дообучении

Когда модель [дообучают](/glossary/fine-tuning/) целиком, её собственные веса занимают не больше шестой части памяти. На каждый вес нужны четыре числа: он сам, градиент, который показывает, как его поправить, и два средних по прошлым градиентам, которые хранит способ обучения [Adam](/glossary/adam/). Первые два занимают по 2 байта, средние по 4, вместе 12 байт на вес.

[LoRA](/glossary/lora/) саму модель не меняет и обучает рядом с некоторыми большими таблицами чисел по две узкие. Чисел в них мало, поэтому градиенты и средние почти ничего не занимают. Теперь память съедает сама модель, по 2 байта на вес.

За неё и берётся QLoRA. Она хранит каждый вес в половине байта, в 4 битах. Такое сжатие называется [квантованием](/glossary/quantization/), по-английски *quantization*, отсюда буква Q в названии.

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

В каждой строке размер модели (*8 billion* — 8 миллиардов весов) и память в гигабайтах при трёх способах, когда меняют все веса (*all weights*), с LoRA и с QLoRA. Модели с 70 миллиардами весов вместо 847 ГБ хватает 38. Расчёт приблизительный, в нём нет чисел, которые получаются по пути через сеть, а память они тоже занимают.

## Как вес помещается в 4 бита

В 4 битах можно записать только 16 разных значений. Чтобы их хватило и для больших весов, и для маленьких, веса делят на группы по 64 и для каждой запоминают наибольшую величину веса. Каждый вес делят на неё и заменяют ближайшим из 16 значений, а когда модель работает, умножают обратно. Наибольшую величину тоже сжимают, и вместе с ней на вес уходит 4,127 бита, это число стоит в программе выше.

Сами 16 значений расставляют неравномерно. В нейросети большинство весов близки к нулю, а большие редки, поэтому около нуля значения стоят гуще. Такой набор называется NF4, от *normal float*, потому что веса распределены примерно по нормальному закону, то есть по кривой в форме колокола.

Сожмём и восстановим одну таблицу весов из небольшой языковой модели GPT-2.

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

Если расставить 16 значений равномерно (*even*), восстановленный вес отличается от настоящего в среднем на 0,0107 (*mean error*), а с NF4 на 0,0091. Средняя величина веса (*mean size of a weight*) около 0,1, так что вес сбивается примерно на десятую часть.

В последней строке (*the first codes*) показано, что хранится на самом деле. Для каждого веса это место его значения в списке из шестнадцати, от 0 до 15.

## Почему сжатая модель всё равно работает

Ошибка в десятую часть каждого веса звучит страшно. Но ошибки бывают в обе стороны и отчасти гасят друг друга, когда складывают тысячи чисел. К тому же добавку обучают поверх уже сжатой модели, и она может возместить часть потерянного.

Способ опубликовали в 2023 году Тим Деттмерс с коллегами. Они обучили семейство моделей Guanaco, и лучшая из них набрала 99,3 % от результата ChatGPT в сравнении ответов. Обучение заняло один день на одной видеокарте. Оценки, правда, ставила GPT-4, и сами авторы советовали относиться к таким сравнениям с осторожностью.

## Когда выбирать QLoRA

Когда модель иначе не помещается в память. Если она помещается вместе с LoRA и без сжатия, QLoRA не нужна: обучение с ней идёт медленнее, потому что веса на каждом шаге приходится превращать обратно в обычные числа.

После обучения добавка остаётся отдельной и занимает десятки или сотни мегабайт, поэтому рядом с одной моделью можно держать несколько таких для разных задач.
