---
layout: term
permalink: /ru/glossary/mamba/
term: mamba
title: "Mamba"
aka: "Selective state space model, селективная модель пространства состояний"
seo_title: "Mamba, языковая модель с памятью постоянного размера"
seo_description: "Как Mamba читает текст без внимания, почему её память не растёт, как она выбирает, что запомнить, и с чем справляется хуже трансформера. С кодом."
answer: "Mamba — это языковая модель, которая работает без внимания, механизма, с помощью которого GPT и похожие модели оглядываются на все предыдущие слова. Mamba хранит краткую запись прочитанного, список чисел постоянной длины, и обновляет его после каждого слова. Поэтому длинный текст занимает столько же памяти, сколько короткий. Но точные подробности она воспроизводит хуже. Модель опубликовали в декабре 2023 года Альберт Гу и Три Дао (Tri Dao)."
draw:
  label: "Память для прочитанного текста. С вниманием 37 мегабайт после 1000 токенов и 369 после 10 000. Mamba в обоих случаях нужно 1,5 мегабайта."
  rows:
    - { name: "внимание, 1000", width: 10, text: "37 МБ", rest: true }
    - { name: "внимание, 10 000", width: 100, text: "369 МБ", rest: true }
    - { name: "Mamba, 1000", width: 1, text: "1,5 МБ" }
    - { name: "Mamba, 10 000", width: 1, text: "1,5 МБ" }
  note: "Сколько памяти нужно модели для текста из 1000 и из 10 000 токенов (слов и кусочков слов). «Внимание» — это модель размером с GPT-2, <em>Mamba</em> — самая маленькая модель этого семейства."
lessons:
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, написанная на PyTorch шаг за шагом"
  - url: /blog/2026/hybrid-attention/
    why: "Модели, в которых слои вроде Mamba соседствуют с вниманием"
sources:
  - "Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv."
  - "Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). [Repeat after me: transformers are better than state space models at copying](https://arxiv.org/abs/2402.01032). ICML."
  - "Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv."
  - "Mistral AI (2024). [Codestral Mamba](https://mistral.ai/news/codestral-mamba). Mistral blog."
near: [state-space-model, hybrid-attention, kv-cache, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mamba.png
og_image_alt: "Mamba, языковая модель с памятью постоянного размера"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что Mamba хранит вместо всех прочитанных слов

Языковая модель пишет текст токен за токеном, то есть словами и кусочками слов. Обрабатывает она его шагами, их называют слоями. [Трансформер](/glossary/transformer/), вид нейросети, на котором построена GPT, хранит в каждом слое два списка чисел для каждого прочитанного токена и для каждого нового просматривает их все. Это хранилище называют [KV-кэшем](/glossary/kv-cache/). Чем длиннее текст, тем больше нужно памяти и работы.

У Mamba в каждом слое есть состояние, список чисел постоянной длины. Она читает токен, меняет состояние и переходит к следующему.

```python
from transformers import AutoConfig

mamba = AutoConfig.from_pretrained("state-spaces/mamba-130m-hf")
gpt2 = AutoConfig.from_pretrained("gpt2")

# in every layer 1,536 rows, each of 16 numbers of state and the last 4 inputs
state = mamba.num_hidden_layers * mamba.intermediate_size * (
    mamba.state_size + mamba.conv_kernel)
# for every layer and token: a key and a value of 768 numbers each
per_token = gpt2.n_layer * 2 * gpt2.n_embd

for tokens in (10, 100, 1000, 10_000, 100_000):
    print(f"{tokens:7,} tokens   attention {tokens * per_token * 2 / 1e6:7.1f} MB",
          f"  Mamba {state * 2 / 1e6:.1f} MB")  # 2 bytes for a number
```

<pre class="gl-out" markdown="0"><code>     10 tokens   attention     0.4 MB   Mamba 1.5 MB
    100 tokens   attention     3.7 MB   Mamba 1.5 MB
  1,000 tokens   attention    36.9 MB   Mamba 1.5 MB
 10,000 tokens   attention   368.6 MB   Mamba 1.5 MB
100,000 tokens   attention  3686.4 MB   Mamba 1.5 MB</code></pre>

Программа берёт размеры двух моделей из их настроек, GPT-2 со 124 миллионами весов, то есть выученных чисел, и самой маленькой Mamba со 130 миллионами, и считает память. Состояние Mamba — это 1536 строк по 20 чисел в каждом из 24 слоёв, всего 737 280 чисел по 2 байта, отсюда 1,5 МБ. Сама GPT-2 читает не больше 1024 токенов, поэтому для длинных текстов столбец *attention*, «внимание», показывает, сколько понадобилось бы модели её размера.

## Как она выбирает, что запомнить

Mamba — это [модель пространства состояний](/glossary/state-space-model/). В более ранних моделях такого рода состояние обновлялось после каждого токена одинаково, и важное слово забывалось так же быстро, как неважное. В Mamba у каждого токена свой шаг, который говорит, какую часть состояния заменить.

$$h_t = e^{-\Delta_t}\, h_{t-1} + (1 - e^{-\Delta_t})\, x_t$$

Это упрощённая формула, в ней и токен, и состояние — это по одному числу. Здесь $$h_t$$ — состояние после токена с номером $$t$$, $$x_t$$ — новое число, а $$\Delta_t$$ — шаг. Множитель $$e^{-\Delta_t}$$ лежит между 0 и 1 и показывает, какая часть старого состояния сохранится. Если шаг близок к нулю, состояние остаётся прежним. Если он большой, новое число встаёт на место старого.

```python
import math

inputs = [0, 7, 0.4, -0.3, 0.5, 3, -0.2, 0.1, 0.4]
important = [abs(x) > 1 for x in inputs]

def read(steps):
    state = 0
    for x, step in zip(inputs, steps):
        keep = math.exp(-step)  # the part of the state that survives
        state = keep * state + (1 - keep) * x
        yield round(state, 1)

print("input    ", *(f"{x:5}" for x in inputs))
print("same step", *(f"{x:5}" for x in read([0.5] * len(inputs))))
print("selective", *(f"{x:5}" for x in read([5 if i else 0.01 for i in important])))
```

<pre class="gl-out" markdown="0"><code>input         0     7   0.4  -0.3   0.5     3  -0.2   0.1   0.4
same step   0.0   2.8   1.8   1.0   0.8   1.7   0.9   0.6   0.5
selective   0.0   7.0   6.9   6.8   6.8   3.0   3.0   3.0   2.9</code></pre>

На входе (*input*) важны числа 7 и 3, остальное — шум. Во второй строке (*same step*) шаг для всех одинаковый. Семёрка попадает в состояние лишь частично, оно становится 2,8, а ещё через три числа падает до 0,8. В третьей строке (*selective*) для важных чисел шаг большой, а для шума крошечный. Состояние хранит семёрку почти без изменений, пока не приходит тройка.

Важные числа мы отметили сами, по правилу «больше 1». Mamba учится по текстам, какой шаг дать каждому токену. Поэтому её называют селективной, то есть избирательной.

## Что у неё получается хуже

Запись постоянного размера не вмещает всего. В 2024 году Сами Джеласси с коллегами давали моделям телефонную книгу прямо в запросе и спрашивали один из номеров. Когда книга была достаточно длинной, трансформер с 410 миллионами весов справлялся лучше, чем Mamba с 2,8 миллиарда.

А вот продолжать длинный связный текст у неё получается хорошо. В нашем [уроке](/blog/2026/transformer-architectures-10-mamba/) мы дали самой маленькой Mamba отрывки книг вчетверо длиннее текстов, на которых её обучали. Ошибку в угадывании следующего токена измеряют числом, и чем оно меньше, тем лучше. В конце отрывков у Mamba было 3,16, а ближе к началу 3,05, почти столько же. У Pythia-160m, трансформера похожего размера, ошибка выросла с 3,22 до 7,65.

## Где её используют

По измерениям авторов, Mamba выдаёт в пять раз больше токенов в секунду, чем трансформеры похожего размера. Компания Mistral опубликовала Codestral Mamba, модель, которая пишет код.

Чаще две архитектуры соединяют. В модели Jamba компании AI21 на каждые семь слоёв Mamba приходится один слой с вниманием. Слои Mamba дёшево читают длинный текст, а внимание находит в нём точные подробности. Такие модели называют [гибридными](/glossary/hybrid-attention/).
