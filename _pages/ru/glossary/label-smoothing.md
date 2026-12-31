---
layout: term
permalink: /ru/glossary/label-smoothing/
term: label-smoothing
title: "Сглаживание меток"
aka: "Label smoothing"
seo_title: "Сглаживание меток, почему модели вредна полная уверенность"
seo_description: "Сглаживание меток просит у модели уверенность 91 % вместо 100 %. Формула, небольшой опыт с рукописными цифрами и случаи, когда оно вредит. С кодом."
answer: "Сглаживание меток — это приём, который отучает модель от полной уверенности. Обычно модель, которая выбирает один ответ из нескольких, учат давать верному 100 %, а остальным 0. Со сглаживанием у неё просят для верного чуть меньше, например 91 %, а остаток раздают другим ответам. Модель становится не такой самоуверенной и на новых примерах часто отвечает точнее."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/label-smoothing.liquid %}

## Чем плохи сто процентов

Требовать от модели 100 % — значит требовать невозможного. Каждому ответу она сначала даёт оценку, любое число, а функция [softmax](/glossary/softmax/) превращает оценки в вероятности. Чтобы верному досталось всё, его оценка должна быть бесконечно больше остальных. Поэтому обучение разводит оценки всё дальше, даже когда все ответы уже верны.

В итоге модель почти полностью уверена во всём, что говорит, и в своих ошибках тоже.

## Сколько уверенности отнять

Сглаживание просит чуть меньше. Пусть модель узнаёт цифры, и на картинке тройка. Каждой цифре назначают вероятность $$q$$, которой будут добиваться от модели.

$$q = (1 - \varepsilon) \cdot \text{label} + \frac{\varepsilon}{K}$$

Метка (*label*) равна 1 для тройки и 0 для остальных цифр. Число $$\varepsilon$$ (эпсилон) говорит, какую долю уверенности отнять у верного ответа, и эту долю раздают поровну всем $$K$$ ответам, включая верный. Чаще всего $$\varepsilon$$ равно 0,1. Тогда $$q$$ для тройки равна 0,9 + 0,01 = 0,91, а для каждой из девяти других цифр 0,01.

Вместе с целью меняется и ошибка, которую уменьшают при обучении, [кросс-энтропия](/glossary/cross-entropy/). Обычно она зависит только от вероятности верного ответа. Со сглаживанием учитывают все десять, верный с весом 0,91, а каждый из остальных с весом 0,01. Вероятность, которая не досталась верному, программа делит поровну между девятью неверными.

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

Столбец *chance* — вероятность, которую модель даёт верному ответу. При обычном обучении (*plain*) ошибка уменьшается до самого конца. Со сглаживанием (*smoothed*) ошибка меньше всего при 0,91, а потом снова растёт. Модель, уверенная на 99,99 %, получает 1,03, больше, чем модель, уверенная наполовину. Самоуверенность становится невыгодной.

## Проверка на рукописных цифрах

Обучим небольшую нейросеть на 500 картинках с цифрами, пять раз без сглаживания и пять раз с ним, а проверим на 1297 других картинках.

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

Дальше в строке средняя вероятность, которую сеть давала своим ответам, когда была права (*sure when right*) и когда ошибалась (*when wrong*). У обычной сети это 98 и 75 %, у обученной со сглаживанием 84 и 38 %. Разница стала больше, и по ней легче понять, какие ответы стоит проверить.

## Кто придумал сглаживание меток

Способ предложили в 2015 году Кристиан Сегеди с коллегами для сети, которая узнаёт, что изображено на фотографии. Доля ошибок уменьшилась примерно на 0,2 процентного пункта.

В 2017 году его взяли авторы первого [трансформера](/glossary/transformer/), вида нейросетей, на котором построены нынешние языковые модели. Их модель переводила тексты, и обучали её с $$\varepsilon = 0{,}1$$. Она стала менее уверена в каждом следующем слове, а переводы стали лучше.

## Когда сглаживание вредит

Неверные ответы неверны по-разному. Тройка похожа на восьмёрку и совсем не похожа на единицу, и по вероятностям обычной модели это видно. При [дистилляции знаний](/glossary/knowledge-distillation/) такие подсказки нужны, потому что маленькая модель учится по вероятностям большой. А сглаживание приучает большую модель считать все неверные ответы одинаково неверными, и подсказки пропадают. Это обнаружили в 2019 году Рафаэль Мюллер, Саймон Корнблит и Джеффри Хинтон.

Меняется и смысл вероятностей. Если ответов десять, даже самая уверенная модель говорит примерно 91 %, и это нужно учитывать, когда по её вероятностям принимают решения.
