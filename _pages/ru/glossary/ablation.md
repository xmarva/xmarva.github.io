---
layout: term
permalink: /ru/glossary/ablation/
term: ablation
title: "Абляционное исследование"
aka: "Абляция, ablation study"
seo_title: "Абляция, как узнать, зачем нужна часть модели"
seo_description: "При абляции из модели убирают по одной части и измеряют, что стало хуже. Как это делают, проверка на GPT-2 без одного слоя и как читать результаты."
answer: "Абляционное исследование, или абляция, — это проверка, при которой из системы убирают одну часть и смотрят, насколько хуже она стала работать. Если почти ничего не изменилось, система может обойтись без этой части, пока остальные на месте. В новых моделях машинного обучения обычно сразу несколько нововведений, и такая проверка помогает понять, какие из них действительно помогли. Слово пришло из медицины и биологии, там абляцией называют удаление ткани."
draw:
  label: "Ошибка GPT-2 без одного из слоёв. Все 12 слоёв 3,41, без слоя 1 7,46, без слоя 6 3,47, без слоя 12 4,51."
  rows:
    - { name: "все слои", width: 46, text: "3,41", rest: true }
    - { name: "без 1-го", width: 100, text: "7,46" }
    - { name: "без 6-го", width: 47, text: "3,47", rest: true }
    - { name: "без 12-го", width: 60, text: "4,51" }
  note: "Ошибка всей языковой модели GPT-2 и той же модели без одного из двенадцати слоёв, то есть этапов обработки. Измерена на коротком рассказе. Чем меньше ошибка, тем лучше модель предсказывает следующее слово."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Лестница абляций на пути от первого трансформера к Llama"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Как на тот же вопрос отвечают для настроек, например скорости обучения"
sources:
  - "Veit, A., Wilber, M., & Belongie, S. (2016). [Residual networks behave like ensembles of relatively shallow networks](https://arxiv.org/abs/1605.06431). NeurIPS."
  - "Newell, A. (1975). A tutorial on speech understanding systems. In D. R. Reddy (Ed.), Speech recognition (pp. 3–54). Academic Press."
near: [residual-connection, learning-rate, logit-lens, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-ablation.png
og_image_alt: "Абляция, как узнать, зачем нужна часть модели"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Двенадцать слоёв, по одному

GPT-2 — небольшая языковая модель 2019 года. Она проводит текст через двенадцать слоёв, то есть двенадцать этапов обработки, и предсказывает продолжение. Посмотрим, без какого из них она может обойтись. Возьмём короткий рассказ на английском, уберём один слой, измерим ошибку, вернём слой на место и уберём следующий.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

text = ("The harbour was quiet that morning. Three boats had gone out before dawn, "
        "and nobody expected them back until evening. An old man sat on the wall and "
        "mended a net. When the wind changed, he looked at the sky, put the net down "
        "and walked to the lighthouse to warn the keeper. By noon the sea was white "
        "with foam, and the first boat came home.")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(text, return_tensors="pt").input_ids
layers = list(gpt2.transformer.h)

def error(chosen):  # the error in guessing the next token, with these layers only
    gpt2.transformer.h = torch.nn.ModuleList(chosen)
    with torch.no_grad():
        return gpt2(ids, labels=ids, use_cache=False).loss.item()

print(f"all 12 layers       error {error(layers):.2f}")
for number in range(12):
    left = layers[:number] + layers[number + 1:]
    print(f"without layer {number + 1:2}    error {error(left):.2f}")
print(f"without layers 4-8  error {error(layers[:3] + layers[8:]):.2f}")
```

<pre class="gl-out" markdown="0"><code>all 12 layers       error 3.41
without layer  1    error 7.46
without layer  2    error 3.40
without layer  3    error 3.52
without layer  4    error 3.50
without layer  5    error 3.49
without layer  6    error 3.47
without layer  7    error 3.52
without layer  8    error 3.54
without layer  9    error 3.52
without layer 10    error 3.56
without layer 11    error 3.45
without layer 12    error 4.51
without layers 4-8  error 4.50</code></pre>

Ошибка (*error*) — это [кросс-энтропия](/glossary/cross-entropy/). Она растёт, когда модель даёт меньшую вероятность слову, которое на самом деле шло дальше.

У целой модели (*all 12 layers*) ошибка 3,41. Без первого слоя (*without layer 1*) она равна 7,46, то есть модель почти перестаёт понимать текст. Без последнего — 4,51. Без любого из остальных десяти ошибка от 3,40 до 3,56, почти как раньше.

Значит, первый слой самый важный, а средние не нужны? Это отсюда ещё не следует. В последней строке убраны сразу пять средних слоёв, с четвёртого по восьмой (*without layers 4-8*), и ошибка выросла до 4,50. По одному модель обходится без любого из них, а без всех пяти ошибается примерно так же, как без последнего слоя. Значит, их работа всё-таки нужна.

В 2016 году то же самое обнаружили Андреас Вейт с коллегами в сетях для фотографий. Они убирали отдельные слои из обученной сети с [остаточными связями](/glossary/residual-connection/), где каждый слой прибавляет свой результат к тому, что получил, и сеть работала почти так же хорошо. Чем больше слоёв убирали, тем чаще она ошибалась.

## Два способа

В нашем примере часть убрали из готовой модели. Это быстро и показывает, на что модель опирается сейчас.

Когда хотят узнать, нужна ли деталь вообще, модель обучают заново без неё. Это дольше, но ответ честнее, потому что у остальных частей была возможность взять её работу на себя.

В нашем [уроке о Llama](/blog/2026/transformers-from-scratch-05-llama/#10-the-ablation-ladder), семействе языковых моделей компании Meta, модели тоже обучают заново, только в обратную сторону. Начинают с трансформера 2017 года, сети, на которой построены нынешние языковые модели, и добавляют современные детали по одной. После каждой модель обучают с самого начала и смотрят, что эта деталь дала.

## Как читать результаты

| На что смотреть | Зачем |
|---|---|
| Изменили ли только что-то одно | иначе непонятно, что помогло |
| Повторяли ли обучение с другого случайного начала | обучение начинают со случайных чисел, поэтому разница в десятую долю процентного пункта может быть случайной |
| Подбирали ли настройки заново | с новой частью модели может понадобиться другая [скорость обучения](/glossary/learning-rate/), то есть другой размер поправок, а со старой эта часть покажется бесполезной |
| Есть ли проверки, где убрано сразу несколько частей | две части могут заменять друг друга |

В последней строке таблицы речь о частой ошибке. Если две части делают одно и то же, то без любой из них ничего не меняется, и можно решить, что не нужна ни одна.

## Откуда это слово

В искусственный интеллект слово пришло от Аллена Ньюэлла. Он использовал его в 1970-х годах, когда писал о программах, которые распознают речь. Он сравнил такие проверки с опытами в биологии, где у организма удаляют часть, чтобы узнать, что она делает.
