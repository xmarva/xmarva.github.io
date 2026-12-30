---
layout: term
permalink: /ru/glossary/label-smoothing/
term: label-smoothing
title: "Сглаживание меток"
aka: "Label smoothing"
seo_title: "Сглаживание меток, почему модели вредна полная уверенность"
seo_description: "Сглаживание меток просит у модели уверенность 91 % вместо 100 %. Формула, небольшой опыт с рукописными цифрами и случаи, когда оно вредит. С кодом."
answer: "Сглаживание меток — это небольшое изменение в обучении модели, которая выбирает один ответ из нескольких. Обычно её учат давать верному ответу 100 %, а остальным 0. Со сглаживанием её учат давать верному чуть меньше, например 91 %, а остаток делить между другими. Модель становится менее самоуверенной и на новых примерах нередко ошибается реже."
draw:
  label: "Чего просят от модели, которая узнаёт десять цифр. Без сглаживания 100 % для верной цифры и 0 для остальных. Со сглаживанием 91 % для верной и по 1 % для остальных."
  rows:
    - { name: "верная", width: 100, text: "100 %", rest: true }
    - { name: "каждая другая", width: 0, text: "0 %", rest: true }
    - { name: "верная, со сглаж.", width: 91, text: "91 %" }
    - { name: "другая, со сглаж.", width: 1, text: "1 %" }
  note: "Чего просят от модели, которая должна сказать, какая из десяти цифр на картинке. Две верхние строки — обычное обучение, две нижние — обучение со сглаживанием 0,1."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Сглаживание меток при обучении модели, которая переводит тексты"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Сколько сглаживания выбрать, проверка на серии запусков"
sources:
  - "Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2015). [Rethinking the Inception architecture for computer vision](https://arxiv.org/abs/1512.00567). CVPR."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Müller, R., Kornblith, S., & Hinton, G. (2019). [When does label smoothing help?](https://arxiv.org/abs/1906.02629). NeurIPS."
near: [cross-entropy, softmax, knowledge-distillation, overfitting]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-label-smoothing.png
og_image_alt: "Сглаживание меток, почему модели вредна полная уверенность"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Формула

$$q = (1 - \varepsilon) \cdot \text{label} + \frac{\varepsilon}{K}$$

Здесь $$q$$ — вероятность, которой добиваются от модели для этого ответа. Метка (*label*) равна 1 для верного ответа и 0 для остальных, а $$K$$ — число возможных ответов. Число $$\varepsilon$$ (эпсилон) говорит, какую долю уверенности отнять у верного ответа, и эту долю раздают поровну всем ответам, включая верный.

Чаще всего $$\varepsilon$$ равно 0,1. Тогда из десяти цифр верная получает 0,9 + 0,01 = 0,91, а каждая из остальных 0,01.

## Чем плохи 100 %

Каждому ответу модель сначала даёт оценку, любое число, а функция [softmax](/glossary/softmax/) превращает оценки в вероятности. Чтобы получилось ровно 100 %, оценка верного ответа должна быть бесконечно больше остальных. Поэтому обучение продолжает разводить оценки всё дальше, даже когда все ответы уже верны. В итоге модель почти полностью уверена во всём, что говорит, и в своих ошибках тоже.

Сравним ошибку в двух случаях. Ошибка здесь — это [кросс-энтропия](/glossary/cross-entropy/), число, которое при обучении уменьшают. При обычном обучении она зависит только от вероятности верного ответа. Со сглаживанием учитывают все десять ответов, верный с весом 0,91, а каждый из остальных с весом 0,01. Остаток вероятности программа делит поровну между девятью неверными.

```python
import math

classes, smoothing = 10, 0.1
low = smoothing / classes            # 0.01 for each class
high = 1 - smoothing + low           # 0.91 for the right one

print("chance   plain  smoothed")
for p in (0.5, 0.8, 0.91, 0.99, 0.9999):
    rest = (1 - p) / (classes - 1)   # the other nine share what is left
    plain = -math.log(p)
    smoothed = -high * math.log(p) - 9 * low * math.log(rest)
    print(f"{p:6}   {plain:5.2f}  {smoothed:8.2f}")
```

<pre class="gl-out" markdown="0"><code>chance   plain  smoothed
   0.5    0.69      0.89
   0.8    0.22      0.55
  0.91    0.09      0.50
  0.99    0.01      0.62
0.9999    0.00      1.03</code></pre>

Столбец *chance* — вероятность, которую модель даёт верному ответу. При обычном обучении (*plain*) ошибка всё уменьшается, пока вероятность приближается к 1. Со сглаживанием (*smoothed*) она меньше всего при 0,91, а потом снова растёт. Модель, уверенная на 99,99 %, получает ошибку 1,03, больше, чем модель, уверенная наполовину. Быть слишком уверенной становится невыгодно.

## Проверка на цифрах

Возьмём 500 картинок с рукописными цифрами, пять раз обучим на них небольшую нейросеть без сглаживания и пять раз с ним, а проверим на 1297 других картинках.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)

for smoothing in (0, 0.1):
    right, sure, wrong = [], [], []
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        loss = nn.CrossEntropyLoss(label_smoothing=smoothing)
        for step in range(500):
            optimizer.zero_grad()
            loss(net(x), y).backward()
            optimizer.step()
        with torch.no_grad():
            chance, answer = net(x_new).softmax(dim=-1).max(dim=-1)
        right.append((answer == y_new).float().mean())
        sure.append(chance[answer == y_new].mean())
        wrong.append(chance[answer != y_new].mean())
    print(f"smoothing {smoothing:3}   right {sum(right) / 5:.1%}",
          f"  sure when right {sum(sure) / 5:.0%}, when wrong {sum(wrong) / 5:.0%}")
```

<pre class="gl-out" markdown="0"><code>smoothing   0   right 96.2%   sure when right 98%, when wrong 75%
smoothing 0.1   right 98.1%   sure when right 84%, when wrong 38%</code></pre>

Со сглаживанием (*smoothing 0.1*) сеть в среднем была права (*right*) в 98,1 % случаев, без него в 96,2 %.

Два других числа — это средняя вероятность, которую сеть давала своим ответам, когда была права (*sure when right*) и когда ошибалась (*when wrong*). У обычной сети это 98 и 75 %, у обученной со сглаживанием 84 и 38 %. Разница стала больше, и по ней легче понять, какие ответы стоит проверить.

## Где его используют

Способ предложили в 2015 году Кристиан Сегеди с коллегами для сети, которая узнаёт, что изображено на фотографии. Доля ошибок уменьшилась примерно на 0,2 процентного пункта.

Авторы первого [трансформера](/glossary/transformer/), вида нейросетей, на котором построены нынешние языковые модели, применили его в 2017 году с $$\varepsilon = 0{,}1$$ в модели, которая переводит тексты. Они заметили, что модель менее уверена в каждом следующем слове, зато переводы стали лучше.

## Когда оно вредит

В 2019 году Рафаэль Мюллер, Саймон Корнблит и Джеффри Хинтон нашли случай, когда сглаживание мешает. При [дистилляции знаний](/glossary/knowledge-distillation/) маленькая модель учится по вероятностям большой. Ей полезно узнать, что вот эта тройка похожа на восьмёрку и совсем не похожа на единицу. Сглаживание приучает большую модель считать все неверные ответы одинаково неверными, и такие подсказки пропадают.

Меняется и смысл вероятностей. Теперь даже самая уверенная модель говорит примерно 91 %, если ответов десять, и это нужно учитывать, если по её вероятностям принимают решения.
