---
layout: term
permalink: /ru/glossary/test-time-compute/
term: test-time-compute
title: Вычисления на ответе
aka: Test-time compute, inference-time compute, best-of-n
seo_title: Test-time compute, почему модели полезно подумать подольше
seo_description: "Как голосование и проверка поднимают точность той же модели, когда голосование вредит и что делают рассуждающие модели. Живая картинка и код."
answer: Модель можно улучшить, ничему её больше не уча, а просто потратив больше вычислений на вопрос. Ей дают подумать подольше или решить задачу много раз, а потом выбирают лучший ответ.
play:
  chance: Одна попытка верна
  tries: Попыток
  vote: Верно большинство
  check: Верна хотя бы одна
  won: "Верных {right} из {n}, большинство не ошиблось."
  lost: "Верных {right} из {n}, большинство ошиблось."
  again: Решить ещё раз
  note: Закрашенные кружки — верные решения. Считаем худший случай, когда все, кто ошибся, назвали одно и то же число. Обычно ошибаются вразнобой, и голосование работает ещё лучше.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как модель научили думать вслух и пробовать разные пути"
sources:
  - "Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2022). [Self-consistency improves chain of thought reasoning in language models](https://arxiv.org/abs/2203.11171). ICLR 2023."
  - "Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). [Scaling LLM test-time compute optimally can be more effective than scaling model parameters](https://arxiv.org/abs/2408.03314). ICLR 2025."
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
near: [chain-of-thought, grpo, softmax, beam-search]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-test-time-compute.png
og_image_alt: Test-time compute, почему модели полезно подумать подольше
last_modified_at: 2026-12-28
---

{% include glossary/test-time-compute.liquid %}

## Голосование {#votes}

$$P = \sum_{k > n/2} \binom{n}{k}\, p^k (1-p)^{n-k}$$

Задачу решают много раз и берут ответ, который выпал чаще. Так работает self-consistency. DeepSeekMath 7B с одной попытки решала 51,7 % задач из набора MATH, а голосованием по 64 попыткам 60,9 %, и ни один вес при этом не изменился.

```python
from math import comb

def vote(p, n):        # the right answer gets more than half of n attempts
    return sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n // 2 + 1, n + 1))

def verify(p, n):      # one right attempt is enough if something can recognise it
    return 1 - (1 - p) ** n

for p in (0.4, 0.6):
    for n in (1, 5, 25):
        print(p, n, f"vote {vote(p, n):.3f}   check {verify(p, n):.3f}")
```

<pre class="gl-out" markdown="0"><code>0.4 1 vote 0.400 check 0.400
0.4 5 vote 0.317 check 0.922
0.4 25 vote 0.154 check 1.000
0.6 1 vote 0.600 check 0.600
0.6 5 vote 0.683 check 0.990
0.6 25 vote 0.846 check 1.000</code></pre>

Голосование усиливает то, что есть. Если модель права в 60 случаях из 100, толпа почти всегда права. Если в 40, толпа уверенно ошибается, и чем она больше, тем увереннее.

## Проверка

Иногда верный ответ легко узнать. Программа проходит тесты, доказательство сходится, число подходит в уравнение. Тогда хватит одной удачной попытки, и даже слабая модель с 40 % доходит до 92 % за пять проб. Поэтому в коде и математике всё это работает лучше, чем в сочинениях.

## Рассуждающие модели {#reasoning-models}

Вместо многих коротких попыток можно дать одну длинную. Рассуждающую модель обучением с подкреплением приучают писать черновик, сомневаться, возвращаться и проверять себя. Сколько ей думать, часто задают отдельной настройкой, reasoning effort. Токены черновика тоже стоят денег и времени, поэтому на простых вопросах её лучше убавить.
