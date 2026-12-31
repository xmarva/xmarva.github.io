---
layout: term
permalink: /ru/glossary/cross-entropy/
term: cross-entropy
title: "Кросс-энтропия"
aka: "Cross-entropy, перекрёстная энтропия, логарифмическая функция потерь"
seo_title: "Кросс-энтропия, как измеряют ошибку модели"
seo_description: "Кросс-энтропия показывает, насколько ошиблась модель, по вероятности, которую она дала верному ответу. Формула простыми словами, примеры с GPT-2 и на Python."
answer: "Кросс-энтропия — это число, которое показывает, насколько сильно ошиблась модель. Модель раздаёт вероятности всем возможным ответам, а кросс-энтропия смотрит, сколько досталось верному. Если почти 100 %, ошибка близка к нулю, и чем меньше эта вероятность, тем ошибка больше. На уменьшении этого числа держится обучение языковых моделей и большинства программ, которые выбирают один ответ из нескольких."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Кросс-энтропия при обучении модели, которая переводит тексты"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Откуда берётся эта ошибка в языковой модели"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html). MIT Press."
near: [perplexity, label-smoothing, softmax, knowledge-distillation]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-cross-entropy.png
og_image_alt: "Кросс-энтропия, как измеряют ошибку модели"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/cross-entropy.liquid %}

## За что наказывают сильнее всего

Один синоптик уверенно обещал дождь, другой сказал «может быть». Пошёл дождь, и первый ошибся меньше. А если бы весь день светило солнце, первому досталось бы сильнее, ведь такого он совсем не ждал. Кросс-энтропия судит модель так же, по вероятности, которую та дала верному ответу.

$$L = -\ln p$$

Эту вероятность обозначают $$p$$, а ошибку $$L$$. В машинном обучении её обычно называют [функцией потерь](/glossary/loss-function/), по-английски *loss*. Натуральный [логарифм](/glossary/logarithm/) $$\ln p$$ — это степень, в которую нужно возвести число $$e \approx 2{,}718$$, чтобы получить $$p$$. Для чисел меньше 1 он отрицательный, поэтому перед ним стоит минус.

```python
import math

for chance in (0.99, 0.9, 0.5, 0.1, 0.01, 0.001):
    print(f"chance of the right answer {chance:<5}   error {-math.log(chance):.2f}")
```

<pre class="gl-out" markdown="0"><code>chance of the right answer 0.99    error 0.01
chance of the right answer 0.9     error 0.11
chance of the right answer 0.5     error 0.69
chance of the right answer 0.1     error 2.30
chance of the right answer 0.01    error 4.61
chance of the right answer 0.001   error 6.91</code></pre>

Слева вероятность верного ответа (*chance of the right answer*), справа ошибка (*error*). Между 0,99 и 0,9 она едва меняется, а между 0,01 и 0,001 вырастает на 2,3. Дороже всего модели обходится уверенность, что верный ответ невозможен.

В формулу входит только вероятность верного ответа. Как модель поделила остальное между неверными, на ошибку не влияет.

## Ошибка GPT-2 на каждом слове

В каждом месте текста языковая модель даёт вероятности всем возможным продолжениям, а потом ей показывают, что там стояло. Текст режут на [токены](/glossary/token/), то есть слова, кусочки слов и знаки препинания, и ошибку считают для каждого.

Дадим GPT-2, небольшой языковой модели, которую OpenAI выпустила в 2019 году, предложение *The capital of France is Paris, and the capital of Japan is Tokyo*, «Столица Франции — Париж, а столица Японии — Токио».

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def errors(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, :-1].softmax(dim=-1)
    right = ids[0, 1:]  # the token that really came next
    p = chances[torch.arange(len(right)), right]
    return right, p, -torch.log(p)

text = "The capital of France is Paris, and the capital of Japan is Tokyo"
for token, p, error in zip(*errors(text)):
    print(f"{tokenizer.decode(token):9} chance {p:6.1%}   error {error:.2f}")
print(f"mean error {errors(text)[2].mean():.2f}")
```

<pre class="gl-out" markdown="0"><code> capital  chance   0.0%   error 9.07
 of       chance  16.4%   error 1.81
 France   chance   0.7%   error 5.03
 is       chance  12.2%   error 2.11
 Paris    chance   3.2%   error 3.43
,         chance  45.0%   error 0.80
 and      chance  19.4%   error 1.64
 the      chance  16.2%   error 1.82
 capital  chance  20.9%   error 1.57
 of       chance  64.0%   error 0.45
 Japan    chance   0.1%   error 7.33
 is       chance  68.4%   error 0.38
 Tokyo    chance  67.1%   error 0.40
mean error 2.76</code></pre>

В строках токен, вероятность, которую ему дала GPT-2 (*chance*), и ошибка. Первого слова, *The*, в списке нет, потому что перед ним ничего не стоит.

После *The* может идти почти что угодно, поэтому *capital* получила около 0,01 % (программа округляет это до 0,0 %), и ошибка равна 9,07. А теперь сравните два города. *Paris* получил 3,2 %, *Tokyo* 67,1 %. После первого *is* могло идти многое, например *a* или *the*. Ко второму *is* в предложении уже есть образец, страна, а за ней её столица, и модель довольно уверенно ждёт город.

Средняя ошибка (*mean error*) — 2,76. Именно такое число имеют в виду, когда говорят, что функция потерь языковой модели уменьшилась. Если возвести $$e$$ в эту степень, получится примерно 16. В среднем модель сомневалась так, как если бы выбирала из 16 одинаково вероятных токенов. Это число называют [перплексией](/glossary/perplexity/).

## Зачем нужен логарифм

Пусть модель прочла предложение из трёх слов и дала им вероятности 0,5, 0,2 и 0,1. Вероятность всего предложения — это их произведение, 0,01. У длинного текста оно такое маленькое, что компьютер округляет его до нуля.

Логарифм превращает умножение в сложение. Ошибки трёх слов, 0,69, 1,61 и 2,30, дают в сумме 4,60. Ошибка для 0,01 такая же, а первая программа напечатала 4,61 только потому, что эти три числа округлены. Поэтому, когда модель уменьшает сумму ошибок, весь текст становится для неё вероятнее.

## Откуда такое название

До сих пор верный ответ был один. Полная формула сравнивает два списка вероятностей, верный $$q$$ и тот, что дала модель, $$p$$.

$$H(q, p) = -\sum_i q_i \ln p_i$$

Знак $$\sum$$ велит сложить такие произведения для всех возможных ответов $$i$$, а $$H$$ и есть кросс-энтропия.

Слово «[энтропия](/glossary/entropy/)» взяли из теории информации, которую в 1948 году создал Клод Шеннон. Чем реже событие, тем больше $$-\ln$$ его вероятности, и энтропия — это среднее таких чисел. «Кросс», то есть «перекрёстная», значит, что в расчёте участвуют два списка. События происходят с вероятностями $$q$$, а числа для них считают по вероятностям $$p$$.

При обучении у верного ответа $$q$$ обычно равно 1, у всех остальных 0, и от суммы остаётся $$-\ln p$$ верного ответа, с которого мы начали. Если заменить единицу числом чуть поменьше, а остаток раздать другим ответам, получится [сглаживание меток](/glossary/label-smoothing/).
