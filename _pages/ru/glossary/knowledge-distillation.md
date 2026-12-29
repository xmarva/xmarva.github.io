---
layout: term
permalink: /ru/glossary/knowledge-distillation/
term: knowledge-distillation
title: Дистилляция знаний
aka: Knowledge distillation, model distillation, учитель и ученик
seo_title: Дистилляция моделей, как большая нейросеть учит маленькую
seo_description: "Почему сомнения учителя полезнее правильных ответов. Цифры, над которыми сомневается нейросеть, формула с температурой и опыт со ста примерами."
answer: Маленькую модель учат повторять за большой, со всеми её сомнениями. Возьмём сеть, которая узнаёт написанные цифры. В учебных данных к картинке приложен только правильный ответ, метка «это тройка». Учитель, то есть большая модель, говорит «это тройка, но сильно похожа на восьмёрку», и из этого можно узнать гораздо больше.
play:
  digit: Цифра
  temperature: Температура
  label: На самом деле это
  note: Цифры из набора scikit-learn, восемь на восемь точек. Вероятности дал учитель, пять небольших сетей вместе. Прибавьте температуру, и станет видно, на что ещё, по его мнению, похожа цифра.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "MiniLM, которую Microsoft дистиллировала из большой модели, ищет статьи"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Distil-Whisper и другие быстрые наследники Whisper"
sources:
  - "Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531). arXiv."
  - "Buciluǎ, C., Caruana, R., & Niculescu-Mizil, A. (2006). [Model compression](https://doi.org/10.1145/1150402.1150464). KDD."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [softmax, label-smoothing, cross-entropy, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-knowledge-distillation.png
og_image_alt: Дистилляция моделей, как большая нейросеть учит маленькую
last_modified_at: 2026-12-29
---

{% include glossary/knowledge-distillation.liquid %}

## Формула

$$L = \alpha\, T^2\, \text{KL}\big(p^{T} \,\|\, q^{T}\big) + (1 - \alpha)\, \text{CE}(y, q)$$

Здесь $$L$$ — ошибка, которую уменьшают при обучении, $$p$$ — вероятности учителя, $$q$$ — вероятности ученика, а $$y$$ — метка. KL показывает, насколько ученик расходится с учителем, CE — насколько он ошибается в метке, а $$\alpha$$ решает, что из этого важнее. Температура $$T$$ сближает вероятности, и маленькие сомнения становятся заметными. Значок $$T$$ сверху значит, что вероятности посчитаны при этой температуре. От высокой температуры [градиент](/glossary/gradient-descent/) становится меньше, и множитель $$T^2$$ возвращает ему прежний размер.

```python
import torch
import torch.nn.functional as F

teacher = torch.tensor([-9.18, -9.17, 1.15, 9.61, -12.68, -8.18, -9.38, -2.17, 9.47, 1.59])   # what it thinks of a 3

for T in (1, 4):
    print(T, [round(p, 3) for p in (teacher / T).softmax(0).tolist()])

def loss(student, teacher, label, T=4.0, alpha=0.5):
    soft = F.kl_div((student / T).log_softmax(-1), (teacher / T).softmax(-1), reduction="batchmean") * T * T
    hard = F.cross_entropy(student, label)
    return alpha * soft + (1 - alpha) * hard

print(loss(torch.zeros(1, 10), teacher[None], torch.tensor([3])))    # a student that knows nothing yet
```

<pre class="gl-out" markdown="0"><code>1 [0.0, 0.0, 0.0, 0.535, 0.0, 0.0, 0.0, 0.0, 0.465, 0.0]
4 [0.004, 0.004, 0.052, 0.432, 0.002, 0.005, 0.004, 0.023, 0.417, 0.058]
tensor(9.6961)</code></pre>

В скобках вероятности десяти цифр, от нуля до девяти. При температуре 1 видны только тройка и восьмёрка. При температуре 4 становится заметно, что цифра немного похожа ещё на двойку и на девятку. Последнее число — ошибка ученика, который пока ничего не знает.

## Сколько это даёт

Мы взяли сто цифр и крошечного ученика на 610 параметров. Учитель в 157 раз больше. Так вышло в среднем по двадцати запускам.

| Кто | Угадал на новых цифрах |
|---|---|
| Учитель | 96,5 % |
| Ученик, которому дали только метки | 82,0 % |
| Ученик, которому дали сомнения учителя | 86,8 % |

Примеры были одни и те же, и начальные веса тоже. Второй ученик победил во всех двадцати запусках.

## Как это делают с языковыми моделями

Часто вероятности учителя недоступны, и учатся прямо на его текстах. Он пишет решения, а маленькая модель их повторяет. Так компания DeepSeek передала рассуждения своей большой модели R1 меньшим моделям Qwen и Llama. Имя «дистилляция» дал Джеффри Хинтон с коллегами в 2015 году, а саму идею испытали ещё в 2006-м.
