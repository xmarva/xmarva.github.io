---
layout: term
permalink: /ru/glossary/learning-rate/
term: learning-rate
title: "Скорость обучения"
aka: "Learning rate, шаг обучения, темп обучения"
seo_title: "Скорость обучения, какими должны быть шаги нейросети"
seo_description: "Что такое скорость обучения нейросети, что бывает, когда она слишком большая или маленькая, как её меняют по ходу обучения и как выбрать. С кодом."
answer: "Скорость обучения — это число, которое задаёт, насколько сильно нейросеть меняет свои веса после каждой порции примеров. Веса — это числа, с которыми она работает. Если поправки слишком большие, сеть всё время проскакивает хорошее решение, а если слишком маленькие, обучение тянется без конца. Обычно эту настройку выбирают первой."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Какую скорость берут для модели, которая переводит тексты, и почему её меняют по ходу обучения"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Как выбирали скорость, с графиком всех попыток"
sources:
  - "Bengio, Y. (2012). [Practical recommendations for gradient-based training of deep architectures](https://arxiv.org/abs/1206.5533). arXiv."
  - "Loshchilov, I., & Hutter, F. (2016). [SGDR: stochastic gradient descent with warm restarts](https://arxiv.org/abs/1608.03983). ICLR."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [warmup, adam, gradient-descent, gradient-clipping]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-learning-rate.png
og_image_alt: "Скорость обучения, какими должны быть шаги нейросети"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/learning-rate.liquid %}

## Почему быстрее не значит лучше

Название обманывает. Хочется выкрутить скорость обучения на полную, чтобы сеть скорее выучилась, но это число задаёт только длину шага. А длинным шагом легко перемахнуть через то место, куда вы шли.

$$w \leftarrow w - \eta \, g$$

Так меняется один вес сети, $$w$$, а стрелка значит, что его заменяют тем, что стоит справа. Градиент $$g$$ говорит, как изменится ошибка сети, если этот вес чуть-чуть увеличить. Находит его вычисление, которое идёт по сети от конца к началу, [обратное распространение ошибки](/glossary/backpropagation/). Скорость обучения $$\eta$$ (греческая буква «эта») — это множитель. Скажем, если градиент равен 2, а скорость 0,1, вес уменьшится на 0,2.

Минус стоит потому, что ошибку мы хотим уменьшить. Отсюда и название всего способа, [градиентный спуск](/glossary/gradient-descent/).

## Шесть скоростей для одной сети

Шесть раз научим небольшую сеть читать рукописные цифры. Меняться будет только скорость, а примеры сеть всегда просматривает по двадцать раз.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=1000, random_state=0)

for rate in (0.0001, 0.001, 0.01, 0.1, 1, 10):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    for epoch in range(20):
        for part in torch.randperm(1000).split(50):
            loss = nn.functional.cross_entropy(net(x[part]), y[part])
            net.zero_grad()
            loss.backward()
            with torch.no_grad():
                for w in net.parameters():
                    w -= rate * w.grad  # the step
    right = (net(x_new).argmax(dim=-1) == y_new).float().mean()
    print(f"learning rate {rate:6}   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>learning rate 0.0001   right answers 10%
learning rate  0.001   right answers 14%
learning rate   0.01   right answers 66%
learning rate    0.1   right answers 93%
learning rate      1   right answers 97%
learning rate     10   right answers 10%</code></pre>

Справа доля верных ответов (*right answers*) на цифрах, которых сеть не видела. При скорости (*learning rate*) 0,0001 двадцати просмотров не хватает, и сеть почти ничему не учится. При 0,01 она на верном пути, но ещё не дошла. При 1 она читает 97 % новых цифр. А при 10 шаги такие большие, что сеть ломается, и верных ответов у неё не больше, чем если отвечать наугад.

Скорость, в десять раз большая или меньшая, может дать совсем другой результат. Поэтому сначала пробуют числа, которые отличаются в десять раз, например 0,01, 0,1 и 1, а потом числа между лучшими из них.

Только не спешите ставить единицу у себя. Она подошла этой сети и этому способу. С [Adam](/glossary/adam/) и его разновидностями, самыми распространёнными сейчас способами, берут числа гораздо меньше, около 0,001 для небольшой сети и 0,0001 для большой языковой модели.

## Почему скорость меняют по ходу обучения

Числа в новой сети случайные, и большая поправка может её испортить, поэтому первые шаги делают маленькими. Потом до хорошего решения ещё далеко, и полезны большие. А в конце с большим шагом сеть это решение проскакивает. Поэтому скорость меняют по плану, его называют расписанием.

```python
import math

peak, warmup, total = 0.001, 1000, 10_000

def rate(step):
    if step < warmup:
        return peak * step / warmup               # the rate grows
    part = (step - warmup) / (total - warmup)     # how much is behind, from 0 to 1
    return peak * (1 + math.cos(math.pi * part)) / 2  # and slowly goes down

for step in (0, 100, 500, 1000, 3000, 5500, 8000, 10_000):
    print(f"step {step:6,}   rate {rate(step):.6f}")
```

<pre class="gl-out" markdown="0"><code>step      0   rate 0.000000
step    100   rate 0.000100
step    500   rate 0.000500
step  1,000   rate 0.001000
step  3,000   rate 0.000883
step  5,500   rate 0.000500
step  8,000   rate 0.000117
step 10,000   rate 0.000000</code></pre>

Первую тысячу шагов (*step*) скорость (*rate*) растёт с нуля, это называется [разогревом](/glossary/warmup/). Потом она снижается по кривой, похожей на половину волны, сначала медленно, в середине быстрее, а ближе к концу снова медленно. Такой план называют косинусным, по функции `math.cos` в программе.

По нему обучали GPT-3, большую языковую модель 2020 года. Скорость росла, пока модель читала первые 375 миллионов токенов, то есть кусочков текста, а потом снижалась по косинусу до одной десятой от наибольшей.

## Как выбрать скорость обучения

| Что видно | Что попробовать |
|---|---|
| Ошибка с самого начала падает очень медленно | скорость в десять раз больше |
| Ошибка падает, а потом скачет вверх и вниз | скорость в два-три раза меньше |
| Ошибка растёт, или программа печатает `nan` («не число») | скорость в десять раз меньше и разогрев |
| Ошибка быстро упала и остановилась | снижать скорость ближе к концу |

Если вы меняете размер порции, то есть число примеров перед каждой поправкой, подберите скорость заново. Чем больше примеров, тем точнее градиент, и шаги обычно можно делать больше.
