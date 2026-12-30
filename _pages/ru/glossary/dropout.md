---
layout: term
permalink: /ru/glossary/dropout/
term: dropout
title: "Дропаут"
aka: "Dropout, прореживание, исключение нейронов"
seo_title: "Дропаут, зачем при обучении отключают часть нейросети"
seo_description: "Дропаут при обучении обнуляет часть чисел внутри нейросети, чтобы она меньше заучивала. Как он работает, опыт с неверными метками и код на Python."
answer: "Дропаут — это приём обучения нейросети, то есть программы, которая учится на примерах. На каждом шаге часть чисел, с которыми она считает, выбранную случайно, заменяют нулями. Сеть не может положиться ни на одно из них и вынуждена распределять выученное между многими. Поэтому она меньше заучивает примеры наизусть и обычно реже ошибается на новых. Когда обучение закончено, дропаут выключают, и в работе участвуют все числа."
draw:
  label: "Восемь чисел внутри сети на трёх шагах обучения с дропаутом в половину и в готовой сети. При обучении около половины из них нули, в работе участвуют все восемь."
  cells:
    - { name: "шаг 1", cells: ["+4", "-0", "-0", "+6", "-0", "+4", "-0", "+3"] }
    - { name: "шаг 2", cells: ["+4", "-0", "+1", "+6", "+2", "-0", "-0", "-0"] }
    - { name: "шаг 3", cells: ["+4", "-0", "+1", "+6", "-0", "-0", "-0", "-0"] }
    - { name: "в работе", cells: ["+2", "+1", "+0,5", "+3", "+1", "+2", "+4", "+1,5"] }
  note: "Одни и те же восемь чисел на трёх шагах обучения и в готовой сети. При обучении каждое становится нулём с вероятностью одна вторая, а оставшиеся удваивают, чтобы сумма была примерно прежней."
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
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как он работает

Каждый слой сети, то есть каждый этап обработки, выдаёт список чисел. При дропауте 0,5 каждое из них с вероятностью одна вторая заменяют нулём. На следующей порции примеров выбирают заново.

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

Строки *training*, «обучение», — это три шага подряд. Первое число, 2, превращается в 4, когда остаётся. Примерно половина чисел пропадает, поэтому остальные удваивают, чтобы следующий слой получил примерно столько же, сколько обычно. В готовой сети (*at work*, «в работе») ничего не обнуляют и не удваивают.

## Проверка с неверными метками

Нарочно сделаем так, чтобы заучивать было вредно. Возьмём 500 картинок с рукописными цифрами. У каждой есть метка, то есть записанный для неё верный ответ. Примерно 30 % меток заменим случайными. Около одной из десяти таких меток случайно окажется верной. Если сеть заучит эти метки, она заучит ошибки.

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

*Training labels* — это доля меток, вместе с неверными, которые сеть повторяет после обучения. *New digits* — доля верных ответов на 1297 картинках, которых она не видела и у которых метки правильные.

Каждое число — среднее по трём запускам.

Без дропаута сеть запомнила всё, вместе с ошибками, и на новых цифрах права в 72 % случаев. С 0,2 и 0,5 она ещё повторяет все метки, но новые цифры читает лучше. С 0,8, когда обнуляют четыре числа из пяти, она повторяет только 89 % меток, то есть часть их не выучила, и на новых цифрах права в 88 % случаев.

Большой дропаут полезен здесь потому, что неверны больше четверти меток. В обычных задачах хватает от 0,1 до 0,5. Если его слишком много, сеть не может выучить даже нужное.

## Почему это помогает

Способ предложили в 2012 году Джеффри Хинтон с коллегами. Они писали, что без него части сети слишком тесно приспосабливаются друг к другу. Одна ошибается, другая исправляет именно эту ошибку, и вместе они подходят только к примерам из обучения. Если сосед в любой момент может исчезнуть, каждой части приходится быть полезной самой по себе.

Авторы сравнили это с половым размножением. Ребёнок получает случайную половину генов каждого из родителей, поэтому ген должен хорошо работать в разной компании, а тесно связанные сочетания генов в каждом поколении распадаются.

Есть и другое объяснение. На каждом шаге учится немного другая сеть, а готовая работает как среднее огромного числа таких сетей.

## Где его используют

Первый [трансформер](/glossary/transformer/), вид нейросети, на котором построены нынешние языковые модели, обучали в 2017 году с дропаутом 0,1. Так же обучали языковые модели BERT и первый GPT. В опубликованных настройках языковых моделей Llama он равен нулю. Они читают огромное количество текстов, большинство один или несколько раз, и опасность заучить их наизусть невелика.

Дропаут по-прежнему полезен, когда примеров мало, например при [дообучении](/glossary/fine-tuning/), когда готовую модель немного доучивают для новой задачи.

В PyTorch перед использованием сети нужно не забыть вызвать `net.eval()`. Иначе дропаут продолжит работать, и на один и тот же вопрос сеть может каждый раз отвечать по-разному.
