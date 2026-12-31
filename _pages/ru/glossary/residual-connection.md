---
layout: term
permalink: /ru/glossary/residual-connection/
term: residual-connection
title: "Остаточная связь"
aka: "Residual connection, skip connection"
seo_title: "Как остаточная связь помогает обучать глубокие сети"
seo_description: "Что такое остаточная связь, почему сеть из 20 слоёв без неё ничему не учится и что называют остаточным потоком в языковой модели. С кодом."
answer: "Остаточная связь — это обход вокруг слоя нейросети. К тому, что слой вычислил, прибавляют то, что он получил на вход. Поэтому слою нужно найти только то, что стоит добавить, а всё прежнее сохраняется. С такими обходами обучают сети из десятков и сотен слоёв, а без них такие сети часто не учатся совсем."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Остаточные связи в трансформере, написанном с нуля"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Как GPT-2 от слоя к слою меняет свою догадку"
sources:
  - "He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385). CVPR."
  - "Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). [Highway networks](https://arxiv.org/abs/1505.00387). arXiv."
  - "Elhage, N., Nanda, N., Olsson, C., et al. (2021). [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html). Transformer Circuits Thread."
near: [layernorm, transformer, logit-lens, backpropagation]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-residual-connection.png
og_image_alt: "Как остаточная связь помогает обучать глубокие сети"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/residual-connection.liquid %}

## Почему связь называют остаточной

Слой берёт список чисел и вычисляет из него новый. Обычно дальше идёт только новый, а с остаточной связью его складывают со старым.

$$y = x + F(x)$$

Список $$x$$ пришёл на вход, $$F(x)$$ вычислил слой, а сумма $$y$$ идёт дальше. Если на входе 5, а получиться должно 5,2, от слоя требуется 0,2. Эту разницу между тем, что должно получиться, и тем, что уже есть, называют остатком, и выучить слою нужно только её. А если менять ничего не нужно, ему достаточно выдать нули.

## Проверка на 20 слоях

Обучим маленькую сеть узнавать рукописные цифры, сначала с 2 слоями, потом с 20, без остаточной связи (*without*) и с ней (*with*). Два варианта отличаются одной строкой кода.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

x, y = load_digits(return_X_y=True)  # 1,797 handwritten digits, 8 x 8
x, y = torch.tensor(x / 16).float(), torch.tensor(y)
seen, unseen = slice(0, 1400), slice(1400, None)

class Net(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(depth))
        self.out = nn.Linear(64, 10)
        self.residual = residual

    def forward(self, x):
        for layer in self.layers:
            new = torch.relu(layer(x))
            x = x + new if self.residual else new  # the whole difference
        return self.out(x)

print("layers  residual   right  gradient")
for depth in (2, 20):
    for residual in (False, True):
        torch.manual_seed(0)
        net = Net(depth, residual)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        for step in range(300):
            rows = torch.randint(0, 1400, (64,))
            loss = nn.functional.cross_entropy(net(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            if step == 0:
                push = net.layers[0].weight.grad.norm().item()
            optimizer.step()
        right = (net(x[unseen]).argmax(dim=1) == y[unseen]).float().mean()
        print(f"{depth:6}  {'with' if residual else 'without':10}",
              f"{right:4.0%}  {push:.0e}")
```

<pre class="gl-out" markdown="0"><code>layers  residual   right  gradient
     2  without     87%  1e-01
     2  with        88%  3e-01
    20  without     10%  1e-08
    20  with        92%  3e+01</code></pre>

В столбце *right* доля правильных ответов на 397 цифрах, которых сеть при обучении не видела. С двумя слоями разницы почти нет. С двадцатью сеть без остаточной связи просто угадывает, а с ней права в 92 % случаев.

Причина видна в столбце *gradient*, «градиент». Сеть учится, поправляя свои веса, то есть числа, на которые она умножает, и градиент показывает, насколько сильно нужно поправить веса первого слоя. Запись 1e-08 значит 0,00000001, а 3e+01 — это 30.

Поправку вычисляют от конца сети к началу, и по дороге она проходит через каждый слой. Без остаточной связи она в каждом уменьшается, и до первого почти ничего не доходит. С ней у поправки есть второй путь назад, через сложение, и там её ничто не уменьшает. До первого слоя она доходит даже выросшей, потому что к ней прибавляется вклад всех остальных.

## Как ResNet дошла до 152 слоёв

В 2015 году Каймин Хэ с коллегами из Microsoft заметили странную вещь. Обычная сеть из 56 слоёв, без остаточных связей, узнавала картинки хуже, чем такая же из 20. Она ошибалась чаще даже на тех картинках, на которых её обучали, значит, ей не удавалось как следует научиться.

С остаточными связями они обучили сеть из 152 слоёв и назвали её ResNet. Группа таких сетей выиграла в том году ImageNet, соревнование по распознаванию картинок. На каждую картинку они давали пять догадок, и только для 3,57 % картинок правильной среди них не было.

За несколько месяцев до этого Рупеш Шривастава, Клаус Грефф и Юрген Шмидхубер описали похожее устройство, highway networks, «сети с магистралями». Там сеть сама учится, какую часть входа пропустить мимо слоя.

## Остаточный поток в языковой модели

В [трансформере](/glossary/transformer/), на котором построены языковые модели, таких обходов в каждом слое два. [Внимание](/glossary/self-attention/) собирает сведения из других слов, [полносвязная сеть](/glossary/feed-forward/) их перерабатывает, и результат каждого прибавляют к тому, что было на входе. Поэтому вектор токена, то есть список чисел, который описывает слово или его кусочек, проходит через всю модель, а слои по дороге только дописывают к нему своё. Этот путь называют остаточным потоком (*residual stream*).

В конце модель превращает вектор в догадку о следующем слове. Длина у него после каждого слоя та же, поэтому последний шаг можно сделать на полпути и посмотреть, что модель ответила бы уже там. В [уроке о GPT](/blog/2026/transformer-architectures-04-gpt/#6-the-logit-lens-gpt-2-changing-its-mind) мы сделали это с GPT-2 и увидели, как от слоя к слою меняется её ответ.

## Чего требует сложение

Складывать можно только списки одинаковой длины. Если слой меняет длину, вход сначала пропускают через ещё одну таблицу весов, которая приводит его к нужному размеру.

К тому же с каждым сложением числа в векторе обычно растут. Поэтому остаточную связь используют вместе с нормализацией, которая возвращает их к обычной величине, например с [LayerNorm](/glossary/layernorm/).
