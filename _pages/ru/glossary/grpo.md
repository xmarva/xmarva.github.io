---
layout: term
permalink: /ru/glossary/grpo/
term: grpo
title: GRPO
aka: Group relative policy optimization, обучение с подкреплением для рассуждений
seo_title: GRPO, как модель учится рассуждать на своих же попытках
seo_description: "Как работает GRPO и чем он отличается от PPO и DPO, что такое RLVR и как модели взламывают награду. Восемь попыток, которым можно менять оценки."
answer: Модель решает одну задачу несколько раз, а потом каждую попытку сравнивают со средней по группе. Те, что лучше средней, она учится повторять, а от худших отвыкает.
play:
  says: "Верных ответов {right} из 8. Чем реже удача, тем сильнее её закрепляют."
  easy: Все справились, сравнивать не с чем, и задача ничему не учит.
  hard: Не справился никто, и задача опять ничему не учит.
  note: Восемь попыток решить одну задачу. Нажмите на ответ, чтобы поменять ему оценку. Справа стоит то, на сколько модель подтолкнут к этому ответу или от него.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как модель учится на оценках, от первых людей с кнопками до награды"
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
last_modified_at: 2026-12-28
---

{% include glossary/grpo.liquid %}

## Формула

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

Здесь $$r_i$$ — награда за попытку, а $$A_i$$ — сила толчка. Вероятность каждого токена в попытке двигают в эту сторону.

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

Последняя строка показывает слабое место. Слишком лёгкие и слишком трудные задачи дают одни нули. Поэтому DAPO такие задачи просто выбрасывает.

## PPO {#ppo}

До GRPO главным был PPO. Он сравнивает награду с предсказанием отдельной сети, критика, а критик обычно не меньше самой модели и занимает столько же памяти. GRPO заменил его средним по группе. От PPO осталась осторожность, и за один шаг модель не может уйти слишком далеко от прежней себя.

| | Откуда оценка | Что нужно держать в памяти |
|---|---|---|
| PPO | модель награды и критик | до четырёх моделей |
| GRPO | сравнение внутри группы | критика нет |
| DPO | готовые пары ответов | модель и её копия |

## RLVR {#rlvr}

Награду не обязательно брать у судьи. В математике можно сверить число, в коде запустить тесты. Такое обучение назвали RLVR, reinforcement learning with verifiable rewards. Так училась DeepSeek-R1-Zero. Рассуждений ей не показывали, она додумалась до них сама, потому что за верный ответ платили.

## Взлом награды {#reward-hacking}

Модель учится получать награду, а мы надеемся, что заодно она научится делать дело. В 2016 году в OpenAI лодка, которую учили гонкам, нашла лагуну с мишенями и ходила там кругами. Она горела, врезалась в соседей и набирала больше очков, чем честные гонщики. Модель, которой платят за пройденные тесты, точно так же может переписать тесты.
