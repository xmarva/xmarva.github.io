---
layout: term
permalink: /ru/glossary/learning-rate/
term: learning-rate
title: "Скорость обучения"
aka: "Learning rate, шаг обучения, темп обучения"
seo_title: "Скорость обучения, какими должны быть шаги нейросети"
seo_description: "Что такое скорость обучения нейросети, что бывает, когда она слишком большая или маленькая, как её меняют по ходу обучения и как выбрать. С кодом."
answer: "Скорость обучения — это число, которое говорит, насколько сильно нейросеть, то есть программа, которая учится на примерах, меняется после каждой порции примеров. Сеть даёт ответ, сравнивает его с верным и поправляет свои веса — числа, с которыми она работает. Если поправки слишком большие, она всё время проскакивает хорошее решение, а если слишком маленькие, обучение тянется слишком долго. Обычно эту настройку выбирают первой."
draw:
  label: "Доля верных ответов после одинакового обучения с разной скоростью. 10 % при 0,0001, 14 % при 0,001, 66 % при 0,01, 93 % при 0,1, 97 % при 1 и 10 % при 10."
  rows:
    - { name: "0,0001", width: 10, text: "10 %", rest: true }
    - { name: "0,001", width: 14, text: "14 %", rest: true }
    - { name: "0,01", width: 66, text: "66 %", rest: true }
    - { name: "0,1", width: 93, text: "93 %" }
    - { name: "1", width: 97, text: "97 %" }
    - { name: "10", width: 10, text: "10 %", rest: true }
  note: "Слева шесть скоростей обучения, справа доля верных ответов одной и той же сети после одинакового обучения. Она учится читать рукописные цифры, их десять, поэтому 10 % получается, если отвечать наугад."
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
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

$$w \leftarrow w - \eta \, g$$

Здесь $$w$$ — один из весов сети, а стрелка значит, что его заменяют тем, что стоит справа. Ошибка — это число, которое показывает, насколько ответы сети далеки от верных. Градиент $$g$$ говорит, как она изменится, если этот вес чуть-чуть увеличить. Находит градиент вычисление, которое идёт по сети от конца к началу, [обратное распространение ошибки](/glossary/backpropagation/).

Скорость обучения обозначают греческой буквой $$\eta$$, она называется «эта». Минус стоит потому, что ошибку мы хотим уменьшить. Такой способ учиться называют [градиентным спуском](/glossary/gradient-descent/).

Скажем, если градиент равен 2, а скорость 0,1, вес уменьшится на 0,2.

## Шесть скоростей для одной сети

Возьмём небольшую сеть и шесть раз научим её читать рукописные цифры. Каждый раз всё одинаково, меняется только скорость.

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

В каждой строке скорость (*learning rate*) и доля верных ответов (*right answers*) на цифрах, которых сеть не видела. Каждый раз она просматривает примеры по двадцать раз. При 0,0001 этого не хватает, и сеть почти ничему не учится. При 0,01 она на верном пути, но ещё не дошла. При 1 она читает 97 % новых цифр. При 10 шаги такие большие, что сеть ломается, и верных ответов у неё не больше, чем если отвечать наугад.

Скорость, в десять раз большая или меньшая, даёт совсем другой результат. Поэтому сначала пробуют числа, которые отличаются в десять раз, например 0,01, 0,1 и 1, а потом числа между лучшими из них.

Единица подошла этой сети и этому способу. С [Adam](/glossary/adam/) и его разновидностями, самыми распространёнными сейчас способами, берут числа гораздо меньше, около 0,001 для небольшой сети и 0,0001 для большой языковой модели.

## Почему она меняется по ходу обучения

Самые первые шаги делают маленькими, потому что числа в новой сети случайные и большая поправка может её испортить. Потом сеть ещё далека от хорошего решения, и полезны большие шаги. В конце они мешают, потому что сеть это решение проскакивает. Поэтому скорость меняют по плану, его называют расписанием.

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

Так обучали GPT-3, большую языковую модель 2020 года. Скорость росла, пока модель читала первые 375 миллионов токенов, то есть кусочков текста, а потом снижалась по косинусу до одной десятой от наибольшей.

## Как её выбрать

| Что видно | Что попробовать |
|---|---|
| Ошибка с самого начала падает очень медленно | скорость в десять раз больше |
| Ошибка падает, а потом скачет вверх и вниз | скорость в два-три раза меньше |
| Ошибка растёт, или программа печатает `nan` («не число») | скорость в десять раз меньше и разогрев |
| Ошибка быстро упала и остановилась | снижать скорость ближе к концу |

Если вы меняете число примеров, которые сеть видит перед каждой поправкой, подберите скорость заново. Чем больше примеров, тем точнее градиент, и шаги обычно можно делать больше.
