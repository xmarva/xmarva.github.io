---
layout: term
permalink: /ru/glossary/rlhf/
term: rlhf
title: RLHF и DPO
aka: Reinforcement learning from human feedback, обучение с подкреплением на отзывах людей
seo_title: RLHF и DPO, как модель учат на предпочтениях людей
seo_description: "Как работает RLHF, что такое модель вознаграждения и чем отличается DPO. Формулы, функции потерь на PyTorch, что нашли Циглер и авторы InstructGPT и живая модель."
answer: RLHF учит модель на вкусе людей. Им показывают два ответа на один вопрос, они выбирают лучший, и модель привыкает писать то, что выбирают. DPO добивается того же самого короче, без отдельной модели вознаграждения.
play:
  question: Почему небо синее?
  pieces:
    - Отличный вопрос!
    - Воздух рассеивает синий свет сильнее, чем красный.
    - Так короткие волны отскакивают от сваи, а длинные прокатываются мимо.
    - Синий с длиной волны 450 нм рассеивается почти в шесть раз сильнее, чем красный с 700 нм.
  start: Какой ответ вам больше по душе? Нажмите на него.
  first: Первый выбор есть. До него модель ничего о вас не знала.
  even: Тут она могла только гадать, шансы были равны.
  right: "Этого она и ждала, с вероятностью {n}."
  wrong: "Удивили. Такому выбору она давала {n}."
  done: Модель сложилась. Из восьми возможных ответов она выбрала бы для вас вот какой.
  best: Лучший, на её взгляд
  worst: Худший
  round: "{n} из {all}"
  taste: Что модель поняла о вашем вкусе
  features: [Похвалить вопрос, Привести сравнение, Дать числа]
  restart: Сначала
  note: Это модель вознаграждения в миниатюре. В ней три веса, и после каждого вашего выбора она подбирает их заново по формуле с этой страницы. Всё считается у вас в браузере и никуда не отправляется.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Все три этапа, которые проходит чат-модель"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs](https://doi.org/10.1093/biomet/39.3-4.324). *Biometrika*, 39(3–4), 324–345."
  - "Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., & Amodei, D. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
  - "Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., & Irving, G. (2019). [Fine-tuning language models from human preferences](https://arxiv.org/abs/1909.08593). arXiv."
  - "Ouyang, L., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [lora, prompt-tuning, beam-search, qlora]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-rlhf.png
og_image_alt: RLHF и DPO, как модель учат на предпочтениях людей
last_modified_at: 2026-12-28
---

{% include glossary/rlhf.liquid %}

## Как это делают

1. Берут модель, которая уже умеет отвечать, и просят у неё по нескольку ответов на каждый вопрос.
2. Люди сравнивают ответы парами. Для Llama 2 таких сравнений собрали 1 418 091.
3. На сравнениях обучают модель вознаграждения. Она читает ответ и ставит ему оценку.
4. Языковую модель доучивают с подкреплением, чтобы оценки росли. Далеко от прежней себя её при этом не отпускают.

## Как из выбора получается оценка

$$P(a \text{ лучше } b) = \sigma\big(r(a) - r(b)\big) \qquad L = -\log \sigma\big(r(a) - r(b)\big)$$

Здесь $$r$$ — оценка ответа, $$\sigma$$ — сигмоида. Важна только разница оценок, и чем она больше, тем увереннее предсказание. Ральф Брэдли и Милтон Терри придумали это ещё в 1952 году, когда компьютеры ни о чём не рассуждали.

## Чем отличается DPO {#rlhf-vs-dpo}

| | RLHF | DPO |
|---|---|---|
| Данные | сравнения ответов | они же |
| Модель вознаграждения | обучается отдельно | не нужна |
| Как учится языковая модель | пишет новые ответы и получает за них оценки | читает готовые пары, как при обычном обучении |
| Примеры | InstructGPT, Llama 2-Chat | TinyLlama-Chat |

```python
import torch
import torch.nn.functional as F


def reward_loss(better, worse):  # the reward model's scores of the two answers
    return -F.logsigmoid(better - worse).mean()


def dpo_loss(better, worse, old_better, old_worse, beta=0.1):
    # log-probabilities of the two answers: of the model in training and of its frozen copy
    gain = (better - old_better) - (worse - old_worse)
    return -F.logsigmoid(beta * gain).mean()


t = torch.tensor
print(reward_loss(t([2.0]), t([0.5])))  # the scores agree with the person
print(reward_loss(t([0.5]), t([2.0])))  # and disagree
print(dpo_loss(t([-40.0]), t([-42.0]), t([-40.0]), t([-42.0])))  # before the first step
print(dpo_loss(t([-35.0]), t([-50.0]), t([-40.0]), t([-42.0])))  # the better one grew likelier
```

<pre class="gl-out" markdown="0"><code>tensor(0.2014)
tensor(1.7014)
tensor(0.6931)
tensor(0.2410)</code></pre>

Чем вернее модель вознаграждения угадала выбор человека, тем меньше потеря. У DPO она начинается с $$\log 2 \approx 0{,}6931$$, потому что модель и её замороженная копия ещё одинаковы.

## Что показали первые работы

- **Кристиано с коллегами, 2017.** Программа научилась играть в игры Atari и управлять виртуальными роботами по сравнениям коротких роликов. Люди посмотрели меньше процента того, что она делала.
- **Циглер с коллегами, 2019, Fine-Tuning Language Models from Human Preferences.** Тот же приём перенесли на языковую модель. Чтобы поменять стиль рассказа, хватило 5000 сравнений, и в 86 % случаев люди предпочли новую модель исходной. На пересказы ушло 60 000, и модель приноровилась копировать предложения целиком.
- **InstructGPT, 2022.** Ответы модели с 1,3 млрд параметров понравились людям больше, чем ответы GPT-3, у которой их 175 млрд.

## Согласны ли люди друг с другом

Далеко не всегда. Разметчики InstructGPT сходились между собой в 73 % случаев. Авторы статьи Циглера выбирали лучший ответ из четырёх и сошлись примерно в 60 %. Модель перенимает вкус тех, кого спросили, вместе с их разногласиями.
