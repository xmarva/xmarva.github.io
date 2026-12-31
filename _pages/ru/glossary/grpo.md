---
layout: term
permalink: /ru/glossary/grpo/
term: grpo
title: GRPO
aka: Group relative policy optimization, обучение с подкреплением для рассуждений
seo_title: GRPO, как модель учится рассуждать на своих же попытках
seo_description: "Как работает GRPO и чем он отличается от PPO и DPO, что такое RLVR и как модели взламывают награду. Восемь попыток, которым можно менять оценки."
answer: "GRPO — это способ учить языковую модель на наградах за ответы. Она решает одну задачу несколько раз, и каждую попытку сравнивают со средней по группе. Те, что лучше средней, она учится повторять, а от худших отвыкает. Если все попытки одинаково хороши или одинаково плохи, задача ничему не учит."
play:
  says: "Верных ответов {right} из 8. Чем реже удача, тем сильнее её закрепляют."
  easy: Все справились, сравнивать не с чем, и задача ничему не учит.
  hard: Не справился никто, и задача опять ничему не учит.
  note: Восемь попыток решить одну задачу. Нажмите на ответ, чтобы поменять ему оценку. Справа стоит то, на сколько модель подтолкнут к этому ответу или от него.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как модель учится сначала на оценках людей, а потом на автоматической награде"
sources:
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
  - "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "Yu, Q., Zhang, Z., Zhu, R., et al. (2025). [DAPO: an open-source LLM reinforcement learning system at scale](https://arxiv.org/abs/2503.14476). arXiv."
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
near: [rlhf, reward-model, test-time-compute, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-grpo.png
og_image_alt: GRPO, как модель учится рассуждать на своих же попытках
last_modified_at: 2026-12-30
---

{% include glossary/grpo.liquid %}

## Как попытки сравнивают между собой

Модель решила одну задачу восемь раз и дважды ответила верно. За верный ответ награда 1, за неверный 0. Две удачные попытки выше средней по группе, и их закрепят, а от шести остальных модель отучат. Насколько сильно, говорит формула.

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

Из награды за попытку $$r_i$$ вычитают среднее по группе (mean) и делят на разброс наград в ней (std). Если $$A_i$$ больше нуля, вероятность каждого [токена](/glossary/token/), то есть слова или кусочка слова, в этой попытке повышают, а если меньше нуля, то понижают.

```python
import torch

rewards = torch.tensor([1., 0., 0., 1., 0., 0., 0., 0.])   # eight answers to one problem

def advantages(r):
    return (r - r.mean()) / (r.std(correction=0) + 1e-6)

print(advantages(rewards))
print(advantages(torch.ones(8)))                           # everyone is right
```

<pre class="gl-out" markdown="0"><code>tensor([ 1.7320, -0.5773, -0.5773, 1.7320, -0.5773, -0.5773, -0.5773, -0.5773])
tensor([0., 0., 0., 0., 0., 0., 0., 0.])</code></pre>

В первой строке наша задача. Удачные попытки получили 1,7320, а неудачные −0,5773, ведь чем реже удача, тем сильнее её закрепляют.

Последняя строка показывает слабое место. Все восемь ответов верны, сравнивать не с чем, и выходят одни нули. То же будет, если не справился никто. Поэтому в DAPO, более поздней версии этого метода, такие задачи просто выбрасывают.

## Чем GRPO отличается от PPO {#ppo}

До GRPO главным методом был [PPO](/glossary/ppo/), proximal policy optimization. Он сравнивает награду с предсказанием отдельной сети, критика, а критик обычно не меньше самой модели и занимает столько же памяти. GRPO заменил его средним по группе. От PPO осталась осторожность, и за один шаг модель не может уйти слишком далеко от прежней себя.

| | Откуда оценка | Что нужно держать в памяти |
|---|---|---|
| PPO | [модель награды](/glossary/reward-model/) и критик | до четырёх сетей, это сама модель, её прежняя копия, модель награды и критик |
| GRPO | сравнение внутри группы | то же самое, но без критика |
| [DPO](/glossary/dpo/) | пары ответов, в которых лучший уже выбран | модель и её прежняя копия |

## RLVR, или награда от программы {#rlvr}

Награду не обязательно брать у людей или у [модели, которая подражает их оценкам](/glossary/reward-model/). В математике можно сверить число, в коде запустить тесты. Такое обучение назвали [RLVR](/glossary/rlvr/), reinforcement learning with verifiable rewards. Так училась DeepSeek-R1-Zero, модель, которая рассуждает перед ответом. Рассуждений ей не показывали, она додумалась до них сама, потому что за верный ответ платили.

## Взлом награды {#reward-hacking}

Модель учится получать награду, а мы надеемся, что заодно она научится делать дело. Иногда вместо этого выходит [взлом награды](/glossary/reward-hacking/). Модель, которой платят за пройденные тесты, может, например, переписать сами тесты.
