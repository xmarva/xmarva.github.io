---
layout: term
permalink: /ru/glossary/dropout/
term: dropout
title: "Дропаут"
aka: "Dropout, прореживание, исключение нейронов"
seo_title: "Дропаут, зачем при обучении отключают часть нейросети"
seo_description: "Дропаут при обучении обнуляет часть чисел внутри нейросети, чтобы она меньше заучивала. Как он работает, опыт с неверными метками и код на Python."
answer: "Дропаут — это приём обучения нейросети, при котором на каждом шаге часть чисел внутри неё случайно заменяют нулями. Положиться на какое-то одно число сеть не может и распределяет выученное между многими. Поэтому она меньше заучивает примеры наизусть и обычно реже ошибается на новых. В готовой сети дропаут выключают, и работают все числа."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Как дропаут виден по ошибкам во время обучения"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Сколько дропаута выбрать, проверка на серии запусков"
sources:
  - "Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580). arXiv."
  - "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html). JMLR, 15, 1929–1958."
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [overfitting, fine-tuning, label-smoothing, adamw]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-dropout.png
og_image_alt: "Дропаут, зачем при обучении отключают часть нейросети"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/dropout.liquid %}

## Как дропаут обнуляет числа

Нейросеть состоит из слоёв, этапов обработки, и каждый передаёт следующему список чисел. Дропаут проделывает в этом списке дыры. Их долю задают заранее. Если она равна 0,5, каждое число с вероятностью одна вторая превращается в ноль, а на следующей порции примеров жребий бросают заново.

```python
import torch

torch.manual_seed(1)
values = torch.tensor([2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5])

def dropout(x, share, training):
    if not training:
        return x                         # all the numbers at work
    kept = torch.rand(x.shape) >= share  # each survives with the chance 1 - share
    return x * kept / (1 - share)        # the survivors grow, to keep the sum

for step in range(3):
    print("training", dropout(values, 0.5, training=True).tolist())
print("at work ", dropout(values, 0.5, training=False).tolist())
```

<pre class="gl-out" markdown="0"><code>training [4.0, 0.0, 0.0, 6.0, 0.0, 4.0, 0.0, 3.0]
training [4.0, 0.0, 1.0, 6.0, 2.0, 0.0, 0.0, 0.0]
training [4.0, 0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0]
at work  [2.0, 1.0, 0.5, 3.0, 1.0, 2.0, 4.0, 1.5]</code></pre>

В строках *training* («обучение») один и тот же список на трёх шагах подряд, и дыры каждый раз в других местах. Двойка в самом начале уцелела, но превратилась в четвёрку. Так и задумано: около половины чисел пропадает, а остальные удваивают, чтобы следующий слой получил примерно столько же, сколько обычно. В готовой сети (*at work*, «в работе») ничего не обнуляют и не удваивают.

## Проверка с неверными метками

Польза дропаута лучше всего видна там, где заучивать вредно. Возьмём 500 картинок с рукописными цифрами. У каждой есть метка, то есть записанный для неё верный ответ, и примерно 30 % меток мы заменим случайными (около одной из десяти таких всё же окажется верной). Сеть, которая вызубрит эти метки, вызубрит и ошибки.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)
y = torch.tensor(digits.target)
x, x_new, y, y_new = train_test_split(x, y, train_size=500, random_state=0)
torch.manual_seed(0)
spoiled = torch.rand(500) < 0.3  # three labels in ten become random
y = torch.where(spoiled, torch.randint(0, 10, (500,)), y)

for share in (0, 0.2, 0.5, 0.8):
    seen, new = 0, 0
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Dropout(share),
                            nn.Linear(512, 10))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        for step in range(1000):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            optimizer.step()
        net.eval()  # dropout is switched off
        seen += (net(x).argmax(dim=-1) == y).float().mean() / 3
        new += (net(x_new).argmax(dim=-1) == y_new).float().mean() / 3
    print(f"dropout {share:3}   training labels {seen:4.0%}   new digits {new:.0%}")
```

<pre class="gl-out" markdown="0"><code>dropout   0   training labels 100%   new digits 72%
dropout 0.2   training labels 100%   new digits 75%
dropout 0.5   training labels 100%   new digits 80%
dropout 0.8   training labels  89%   new digits 88%</code></pre>

*Training labels* — это доля меток, вместе с неверными, которые сеть повторяет после обучения. *New digits* — доля верных ответов на 1297 незнакомых картинках, где все метки правильные. Каждое число усреднено по трём запускам.

Без дропаута сеть запомнила всё, вместе с ошибками, и на новых цифрах права в 72 % случаев. С 0,2 и 0,5 она по-прежнему повторяет все метки, но новые цифры читает уже лучше. С 0,8, когда обнуляют четыре числа из пяти, она осиливает только 89 % меток, а на новых цифрах права в 88 % случаев.

Ставить 0,8 везде не спешите. Здесь он полезен потому, что неверны больше четверти меток. В обычных задачах хватает от 0,1 до 0,5, а если переборщить, сеть не выучит и нужного.

## Почему нули помогают учиться

Способ предложили в 2012 году Джеффри Хинтон с коллегами. Они писали, что без него части сети слишком тесно приспосабливаются друг к другу. Одна ошибается, другая исправляет именно эту ошибку, и вместе они годятся только для примеров из обучения. Сговор распадается, если сосед в любой момент может исчезнуть. Каждой части приходится быть полезной самой по себе.

Авторы сравнили это с половым размножением. Ребёнок получает случайную половину генов каждого из родителей, и тесно связанные сочетания генов в каждом поколении распадаются. Поэтому ген должен хорошо работать в разной компании.

Есть и другое объяснение. На каждом шаге учится немного другая сеть, а готовая работает как среднее множества таких сетей, в котором случайные ошибки каждой отчасти гасятся.

## Где используют дропаут

С дропаутом 0,1 в 2017 году обучали первый [трансформер](/glossary/transformer/), вид нейросети, на котором построены нынешние языковые модели. Так же обучали BERT и первый GPT. А вот в опубликованных настройках языковых моделей Llama дропаут равен нулю. Они читают столько, что большинство текстов видят один или несколько раз, и опасность заучить их наизусть невелика.

Когда примеров мало, дропаут по-прежнему выручает, например при [дообучении](/glossary/fine-tuning/) готовой модели для новой задачи.

В PyTorch перед использованием сети не забудьте вызвать `net.eval()`. Иначе дропаут продолжит работать, и на один и тот же вопрос сеть может каждый раз отвечать по-разному.
