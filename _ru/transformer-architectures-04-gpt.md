---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-04-gpt/
title: "GPT-2 с нуля и маленький GPT-шахматист"
date: 2026-04-28 13:00:00
last_updated: 2026-11-03
description: "GPT-2 на PyTorch с весами OpenAI, KV-кэш, логит-линза и маленький GPT, который выучил шахматы по чужим партиям с Lichess и держит доску в уме"
tags: [transformer-architectures, gpt-2, gpt, chess, interpretability, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/04/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/04/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 4 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-04-gpt-chess">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a04_gpt.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

В сентябре 2023 года OpenAI выпустила gpt-3.5-turbo-instruct, ничем не примечательную модель для дописывания текста. Через несколько дней люди заметили, что она играет в шахматы.

Николас Карлини давал ей начало партии в PGN, записи, принятой в шахматных книгах и базах, и просил сделать следующий ход. «GPT-4, например, не может даже доиграть со мной партию, не сделав нескольких невозможных ходов. А GPT-3.5-turbo-instruct способна меня обыграть» <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Carlini, N. (2023). Playing chess with large language models.">1</a>]</sup>.

Позже в игре против ботов Lichess она набрала рейтинг 1755, уровень хорошего любителя <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., &amp; Genewein, T. (2024). Amortized planning with large-scale transformers: a case study on chess. NeurIPS 2024.">2</a>]</sup>. Год спустя в блоге Dynomight проверили ещё дюжину языковых моделей, среди них открытые и более новые чат-модели OpenAI, и всем до единой поставили оценку «Ужасно» <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Dynomight (2024). Something weird is happening with LLMs and chess.">3</a>]</sup>.

Отчасти разгадка прячется в приложении к одной из статей OpenAI. В данных, на которых предобучали GPT-4, «были шахматные партии, записанные последовательностью ходов в формате Portable Game Notation (PGN)», причём брали только партии игроков с рейтингом 1800 и выше <sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Burns, C., Izmailov, P., Kirchner, J. H., Baker, B., Gao, L., Aschenbrenner, L., Chen, Y., Ecoffet, A., Joglekar, M., Leike, J., Sutskever, I., &amp; Wu, J. (2023). Weak-to-strong generalization: eliciting strong capabilities with weak supervision. arXiv:2312.09390.">4</a>]</sup>.

Правилам этих моделей никто не учил. Они читали записи партий, а это странный текст: ходы в нём перечислены все до одного, а позиция не показана ни разу.

Чтобы сделать ход по правилам, нужно знать, где стоят фигуры, а в тексте об этом ни слова. Неужели модель, которая всю жизнь только и делала, что предсказывала следующий символ в записях партий, держит где-то внутри себя доску? Чтобы это выяснить, хватит бесплатной видеокарты.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/hero-light.png" width="760" alt="Шахматный GPT читает запись партии по одному символу и предсказывает следующий. На вход идут точка с запятой, 1, точка, e, 4, пробел, e, 5 и так далее, а где стоят фигуры, нигде не сказано. Линейный пробник, то есть одна матрица, читает остаточный поток после одного из средних слоёв и восстанавливает, что стоит на каждой из 64 клеток" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/hero-dark.png" width="760" alt="Шахматный GPT читает запись партии по одному символу и предсказывает следующий. На вход идут точка с запятой, 1, точка, e, 4, пробел, e, 5 и так далее, а где стоят фигуры, нигде не сказано. Линейный пробник, то есть одна матрица, читает остаточный поток после одного из средних слоёв и восстанавливает, что стоит на каждой из 64 клеток" loading="lazy">

Все эти модели — из семейства GPT, потомки модели, которую OpenAI в 2018 году учила одному-единственному делу: предсказывать следующий токен. В этом уроке вы сами напишете GPT-2, загрузите в свой код веса OpenAI и увидите, как она сочиняет текст и как от слоя к слою меняет мнение.

Потом вы за 25 минут обучите на партиях с Lichess собственный маленький GPT, проверите, хорошо ли он играет, и заглянете к нему внутрь поискать доску.

**Что мы сделаем**

1. Узнаем, чему учат модель из одного декодера и почему ей хватило единственного правила.
2. Прочтём в конфигурациях чертежи GPT-1 и четырёх GPT-2 и посчитаем, где живут параметры.
3. Напишем GPT-2 на PyTorch, загрузим в неё веса OpenAI и получим те же числа, что у Hugging Face.
4. Научим её писать текст с KV-кэшем и измерим, сколько он экономит.
5. Через логит-линзу подсмотрим, как GPT-2 слой за слоем меняет мнение.
6. Попросим GPT-2 сыграть в шахматы, а потом обучим на партиях с Lichess собственный GPT и проверим, часто ли он ходит по правилам.
7. Вскроем шахматную модель и линейным пробником найдём внутри доску.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает GPT-2 (550 МБ) и гигабайт партий с Lichess, а потом 25 минут будет обучать шахматную модель. На T4 всё вместе займёт около 40 минут.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

```python
import importlib.util
import subprocess
import sys

TFS = "git+https://github.com/mlsamurai/transformers-from-scratch@main"
if importlib.util.find_spec("tfs") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", TFS])

from tfs import env
from tfs.viz import table, token_chips, use_course_style

env.quiet()  # no progress bars or environment warnings in the outputs
SEED = 42
env.seed_everything(SEED)
COLORS = use_course_style()
WORK_DIR = env.work_dir()
```

```python
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter

# python-chess knows the rules of chess; our models will never be told them
if importlib.util.find_spec("chess") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "chess==1.11.2"])
import chess
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import get_safetensors_metadata, hf_hub_download
from IPython.display import display
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer
# the reference implementation, for the check
from transformers import GPT2LMHeadModel

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains a model for 25 minutes: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Угадай следующий токен
{: id="1-one-rule-predict-the-next-token"}

В первом уроке BERT читал предложение с пропусками и заполнял их, поглядывая в обе стороны.

GPT читает текст слева направо и на каждой позиции угадывает следующий токен. Больше его ничему не учат. Вероятность текста $$x_1, \dots, x_T$$ записывают как цепочку таких догадок,

$$p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}),$$

и это не приближение: по цепному правилу теории вероятностей так раскладывается любое распределение над последовательностями. Модели остаётся вычислить каждый множитель. При обучении берут вероятность, которую она дала токену, действительно оказавшемуся следующим, и минимизируют её отрицательный логарифм, усреднённый по всему тексту:

$$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}).$$

Здесь $$\theta$$ — веса, а $$x_{<t}$$ — всё, что стоит до позиции $$t$$. Если потеря равна $$\mathcal{L}$$, значит, правильному токену модель давала в среднем (геометрическом) вероятность $$e^{-\mathcal{L}}$$.

Учить по такому правилу дёшево, и причин тому две. Во-первых, правильными ответами служит сам текст, сдвинутый на одну позицию, поэтому для обучения годится любой текст и размечать его никому не нужно.

Во-вторых, за один проход по последовательности из $$T$$ токенов модель учится на всех $$T$$ предсказаниях сразу. Подглядеть ответ, который у неё спрашивают, ей не даёт каузальная маска: позиция $$t$$ видит позиции с $$1$$ по $$t$$ и ничего после них.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/objective-light.png" width="760" alt="Правильный ответ на каждой позиции — следующее слово того же текста. На входе текст, в ответах он же, сдвинутый на одну позицию. Каузальная маска нарисована нижним треугольником: каждая позиция смотрит на себя и на все предыдущие и никогда на последующие. Поэтому за один проход предсказания получаются сразу на всех позициях, и каждое опирается только на левый контекст" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/objective-dark.png" width="760" alt="Правильный ответ на каждой позиции — следующее слово того же текста. На входе текст, в ответах он же, сдвинутый на одну позицию. Каузальная маска нарисована нижним треугольником: каждая позиция смотрит на себя и на все предыдущие и никогда на последующие. Поэтому за один проход предсказания получаются сразу на всех позициях, и каждое опирается только на левый контекст" loading="lazy">

После обучения у того же правила начинается вторая жизнь. Чтобы написать текст, модель предсказывает распределение следующего токена, один токен из него выбирают и дописывают в конец, а удлинившийся текст снова подают на вход. Всё, что пишет чат-бот, рождается вот так, по одному токену.

## 2. Три GPT за два года
{: id="2-three-gpts"}

Первая GPT, которую OpenAI выпустила в июне 2018 года, была декодером трансформера из 12 слоёв. Обучали её на BooksCorpus, собрании из «более чем 7000 разных неизданных книг», а выбрали его потому, что «в нём есть длинные куски непрерывного текста» <sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Radford, A., Narasimhan, K., Salimans, T., &amp; Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI.">5</a>]</sup>.

Предобучение заняло «1 месяц на 8 GPU». Затем под каждую задачу дообучали отдельную копию модели, и в 9 из 12 задач она превзошла лучший на то время результат.

Четыре месяца спустя BERT, читавший в обе стороны, обошёл её на наборе тестов GLUE, и два года казалось, что победил энкодер.

GPT-2, вышедшая в феврале 2019 года, была той же GPT, только увеличенной: «параметров в 10 с лишним раз больше, обучающих данных тоже в 10 с лишним раз больше» <sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: OpenAI, 2019. openai.com.">6</a>]</sup>.

Данные назывались WebText. Это тексты страниц, на которые ссылались посты Reddit, набравшие хотя бы 3 очка кармы. Статья называет карму «эвристическим признаком того, что другие пользователи сочли ссылку интересной, познавательной или просто смешной». Так пользователи Reddit собрали для GPT-2 библиотеку: 8 млн документов, 40 ГБ.

Самую большую модель, на 1,5 млрд параметров, ни под что не дообучали, и всё же она показала лучший результат на 7 из 8 тестов языкового моделирования. Она даже пересказывала статьи, стоило закончить промпт пометкой «TL;DR:», за которой в интернете обычно следует краткий пересказ <sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., &amp; Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.">7</a>]</sup>.

Отдавать её публике OpenAI не стала: «Мы опасаемся, что технологию используют во вред, и поэтому не выпускаем обученную модель».

Газеты сделали из этого модель, которую «слишком опасно выпускать», хотя сама OpenAI таких слов не произносила. Веса вышли в четыре приёма: в феврале самая маленькая модель, в ноябре 2019 года полная.

GPT-3 в мае 2020 года сохранила устройство GPT-2, только слои внимания в ней чередуются: одни полные, другие видят лишь узкую полосу соседних токенов. Зато она выросла до 175 млрд параметров в 96 слоях, а прочла при обучении 300 млрд токенов <sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Brown, T. B., Mann, B., Ryder, N., Subbiah, M., et al. (2020). Language models are few-shot learners. NeurIPS 2020.">8</a>]</sup>.

В статье о ней появилось название *обучение в контексте* (in-context learning): покажите модели в промпте несколько примеров задачи, и она справится, хотя её веса никто не трогал.

Людей просили отличить её новости от настоящих, и угадывали они в «∼ 52 %» случаев, чуть чаще, чем если бы бросали монетку. Веса GPT-3 так и не опубликовали. Чат-модели, которые пришли следом, от ChatGPT до Llama, Qwen и DeepSeek, все из того же рода: стопка слоёв декодера, которая предсказывает следующий токен.

Конфигурации GPT-1 и четырёх GPT-2 лежат на Hugging Face Hub, а файлы safetensors ещё до скачивания признаются, сколько в них чисел:

```python
GPT_FAMILY = ["openai-gpt", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
rows = []
for name in GPT_FAMILY:
    repo = "openai-community/" + name
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    stored = sum(get_safetensors_metadata(repo).parameter_count.values())
    rows.append({"model": name, "layers": c["n_layer"], "width": c["n_embd"],
                 "heads": c["n_head"], "context": c["n_positions"],
                 "vocabulary": c["vocab_size"], "numbers stored": stored})
family = pd.DataFrame(rows)
table(family)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">context</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">numbers stored</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">openai-gpt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,478</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119,680,512</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">137,022,720</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-medium</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">379,988,992</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">811,778,816</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-xl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,607,942,848</td></tr></tbody></table></div>

Размер модели задают ширина $$d$$, число слоёв $$L$$ и словарь $$V$$. В каждом слое четыре матрицы внимания ($$Q$$, $$K$$, $$V$$ и выходная проекция, $$4d^2$$ весов) и две матрицы полносвязной сети, $$d \times 4d$$ и $$4d \times d$$ ($$8d^2$$). Вместе со смещениями и двумя LayerNorm выходит $$12d^2 + 13d$$ на слой. Эмбеддинги добавляют $$Vd$$ на токены и $$Cd$$ на позиции, где $$C$$ — длина контекста. Выходной слой не добавляет ничего, и почему, мы скоро увидим. Сверим формулу с файлами:

```python
def gpt_parameters(layers, d, vocab, context):
    per_layer = 12 * d * d + 13 * d
    embeddings = vocab * d + context * d
    final_norm = 2 * d  # GPT-2 has one more LayerNorm at the end
    return layers * per_layer + embeddings + final_norm


family["by the formula"] = [gpt_parameters(r.layers, r.width, r.vocabulary, r.context)
                            for r in family.itertuples()]
family["gap"] = family["numbers stored"] - family["by the formula"]
family["one mask per layer"] = family["layers"] * family["context"] ** 2
table(family[["model", "numbers stored", "by the formula", "gap", "one mask per layer"]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">numbers stored</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">by the formula</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">one mask per layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">openai-gpt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119,680,512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">116,536,320</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,144,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,145,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">137,022,720</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">124,439,808</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12,582,912</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12,582,912</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-medium</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">379,988,992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">354,823,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25,165,824</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25,165,824</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-large</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">811,778,816</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">774,030,080</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,748,736</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,748,736</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt2-xl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,607,942,848</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,557,611,200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,331,648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,331,648</td></tr></tbody></table></div>

Формула верна, а у остатка в столбце `gap` объяснение забавное. Каузальную маску, треугольник из единиц и нулей размером $$C \times C$$, чекпойнты OpenAI хранят тензором в каждом слое, поэтому в файлах GPT-2 набирается по миллиону чисел на слой, которые вовсе не веса. У GPT-1 остаток на $$2d$$ меньше, чем чисел в её масках: последней LayerNorm, которую посчитала формула, в этой модели нет.

В самой маленькой GPT-2 на самом деле 124 млн параметров. В статье о ней значится 117 млн, а у моделей побольше 345 и 762 млн. Позже OpenAI признала в своём репозитории, что «первоначально мы посчитали параметры неверно» ([openai/gpt-2](https://github.com/openai/gpt-2)). 117 млн параметров было у GPT-1, под размер которой самую маленькую GPT-2 и подгоняли, а почти восемь миллионов сверх того дали словарь побольше и контекст подлиннее.

Где живут параметры, зависит от размера модели. В самой маленькой GPT-2 почти треть занимают эмбеддинги токенов, а в GPT-2 XL им достаётся всего несколько процентов, и почти вся модель состоит из слоёв:

```python
fig, ax = plt.subplots(figsize=(6.4, 2.6))
names = family["model"][1:]
for k, r in enumerate(family[1:].itertuples()):
    embed = (r.vocabulary + r.context) * r.width / 1e6
    layers_part = r.layers * (12 * r.width ** 2 + 13 * r.width) / 1e6
    ax.barh(k, embed, color=COLORS["data"], label="embeddings" if k == 0 else None)
    ax.barh(k, layers_part, left=embed, color=COLORS["dec"],
            label="layers" if k == 0 else None)
    share = embed / (embed + layers_part)
    ax.text(embed + layers_part + 20, k, f"embeddings {share:.0%}", va="center",
            color=COLORS["muted"])
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel("millions of parameters")
ax.set_xlim(0, 2100)
ax.legend(loc="upper right", frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-01.png" alt="Чем больше GPT-2, тем меньшая её доля уходит на эмбеддинги. У gpt2 это 32 % параметров, у gpt2-medium 15 %, у gpt2-large 8 %, у gpt2-xl 5 %, а всё остальное приходится на слои" loading="lazy">

## 3. GPT-2 на PyTorch
{: id="3-gpt-2-in-pytorch"}

Слой GPT-2, как и любой слой трансформера, собран из двух частей, самовнимания и полносвязной сети, и каждая обёрнута в остаточную связь. По сравнению с BERT изменились две вещи.

Маска стала каузальной, а LayerNorm переехала. BERT сначала прибавляет остаточную связь, а потом нормализует сумму (это называется post-norm). GPT-2 нормализует вход каждой части, а сам остаточный путь не трогает (pre-norm). Статья о GPT-2 уделяет переезду одну фразу и добавляет финальную LayerNorm после последнего слоя.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/prenorm-light.png" width="760" alt="У BERT нормализация стоит на главном пути, а у GPT-2 — на ответвлениях. В слое BERT (post-norm) LayerNorm идёт после каждого сложения и заново нормализует выход. В слое GPT-2 (pre-norm) она стоит перед вниманием и перед полносвязной сетью, а на главном пути, в остаточном потоке, от эмбеддингов до финальной LayerNorm нет ничего, кроме сложений" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/prenorm-dark.png" width="760" alt="У BERT нормализация стоит на главном пути, а у GPT-2 — на ответвлениях. В слое BERT (post-norm) LayerNorm идёт после каждого сложения и заново нормализует выход. В слое GPT-2 (pre-norm) она стоит перед вниманием и перед полносвязной сетью, а на главном пути, в остаточном потоке, от эмбеддингов до финальной LayerNorm нет ничего, кроме сложений" loading="lazy">

Когда обучают глубокую модель, эта разница сказывается. В стопке слоёв post-norm градиент, пока доберётся до первого слоя, проходит через LayerNorm каждого слоя над ним.

В стопке pre-norm от функции потерь до эмбеддингов ведёт чистая дорога из одних сложений, *остаточный поток* (residual stream), и каждый слой только прибавляет к нему своё. Глубокие модели с pre-norm обходятся без бережного разогрева скорости обучения, который нужен моделям с post-norm <sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., &amp; Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. ICML 2020.">9</a>]</sup>, и почти все большие декодеры после GPT-2 устроены так же.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

В модели с pre-norm каждый слой читает остаточный поток и прибавляет к нему свой результат. Поток похож на черновик, куда вписано всё, до чего модель успела додуматься. Поэтому и линза из раздела 6, и пробники из раздела 11 могут читать его после любого слоя.
</div>

Внимание возьмём из первого курса, с каузальной маской. Один раз напишем его вручную, а дальше доверимся функции `scaled_dot_product_attention` из PyTorch: она считает то же самое за одну слитную операцию и нигде не хранит матрицу весов размером $$T \times T$$. Проверим, что ответы совпали:

```python
def attention_by_hand(q, k, v):
    length = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(dim=-1) @ v


# batch 1, 2 heads, 5 positions, 4 dimensions
q, k, v = torch.randn(3, 1, 2, 5, 4).unbind(0)
fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("largest difference:", (attention_by_hand(q, k, v) - fused).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference: 5.960464477539063e-08</code></pre>

У слоя внимания есть необязательный `cache`, словарь, куда он складывает посчитанные ключи и значения. До раздела 5 словарь лежит без дела, а там ускорит генерацию.

```python
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["n_embd"]
        self.heads = config["n_head"]
        self.qkv = nn.Linear(d, 3 * d)  # queries, keys and values in one matrix
        self.out = nn.Linear(d, d)

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, cache=None):
        q, k, v = self.qkv(x).split(x.shape[-1], dim=-1)
        q, k, v = self.split(q), self.split(k), self.split(v)
        if cache is not None and "k" in cache:  # the keys and values of earlier tokens
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v
        # one new token may look at everything; several new tokens need the causal mask
        y = F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1)
        y = y.transpose(1, 2).reshape(x.shape)
        return self.out(y)
```

В полносвязной сети, как и у BERT, стоит GELU, только в том приближении через tanh, которое было в коде OpenAI:

$$\text{GELU}(x) \approx \tfrac{1}{2}\,x\left(1 + \tanh\!\left(\sqrt{2/\pi}\,\left(x + 0{,}044715\,x^3\right)\right)\right).$$

Точной GELU, $$x\,\Phi(x)$$, нужна функция ошибок, а на оборудовании 2018 года она вычислялась медленно. Вариант с tanh нигде не расходится с точным даже на 0,001. Но для пересадки нужна та же функция, с которой веса обучались, иначе ответы поплывут. В PyTorch есть обе, а какую ждёт модель, сказано в конфигурации:

```python
x = torch.linspace(-6, 6, 10001)
print("largest gap, tanh GELU against exact:",
      f"{(F.gelu(x, approximate='tanh') - F.gelu(x)).abs().max().item():.1e}")


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["n_embd"], config["layer_norm_epsilon"]
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.attention = Attention(config)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)
        # OpenAI's "gelu_new" is the tanh approximation
        self.approximate = "tanh" if config["activation_function"] == "gelu_new" else "none"

    def forward(self, x, cache=None):
        x = x + self.attention(self.norm1(x), cache)
        hidden = F.gelu(self.up(self.norm2(x)), approximate=self.approximate)
        return x + self.down(hidden)
```

<pre class="tfs-printed" markdown="0"><code>largest gap, tanh GELU against exact: 4.7e-04</code></pre>

Вокруг слоёв соберём остальную модель. Сначала эмбеддинги токенов складываются с выученными эмбеддингами позиций, по вектору на каждую позицию в пределах контекста, как у BERT. Затем идут слои, финальная LayerNorm и, наконец, выходной слой, который на самом деле никакой не слой.

Чтобы оценить токен словаря, GPT-2 скалярно умножает последнее скрытое состояние на *входной* эмбеддинг этого токена: одна и та же матрица и читает токены, и пишет их.

Такая *общая матрица* (weight tying) экономит $$V \times d$$ параметров, 38,6 млн в самой маленькой GPT-2. Работает это потому, что хорошее представление мысли «следующим будет токен *Paris*» и должно походить на эмбеддинг *Paris* <sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Press, O., &amp; Wolf, L. (2017). Using the output embedding to improve language models. EACL 2017.">10</a>]</sup>.

Ещё `forward` умеет отдавать остаточный поток после каждого слоя, если попросить: `keep_states=True`. Поток понадобится в разделах 6 и 11.

```python
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["n_embd"]
        self.tokens = nn.Embedding(config["vocab_size"], d)
        self.positions = nn.Embedding(config["n_positions"], d)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config["n_layer"]))
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_epsilon"])

    def forward(self, ids, caches=None, keep_states=False):
        past = 0
        if caches is not None and "k" in caches[0]:
            past = caches[0]["k"].shape[2]  # tokens already in the cache
        positions = torch.arange(past, past + ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        states = [x]
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches is not None else None)
            states.append(x)
        logits = self.unembed(x)
        return (logits, states) if keep_states else logits

    def unembed(self, x):
        return self.norm(x) @ self.tokens.weight.T  # tied: the input table, read backwards
```

## 4. Веса OpenAI в нашем коде
{: id="4-openais-weights-in-our-code"}

Чекпойнт OpenAI называет тензоры по-своему, поэтому запишем, какой куда попадёт. Ещё одно отличие прячется в размерах.

Линейные слои в коде OpenAI хранились как `Conv1D`; название досталось в наследство от кода GPT-1. Веса такой слой держит в виде (входы, выходы), тогда как у `nn.Linear` порядок обратный, (выходы, входы). Поэтому четыре матрицы каждого слоя мы кладём транспонированными. Если чего-то не хватит или что-то окажется лишним, `load_state_dict` откажется работать:

```python
GPT2 = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(GPT2)
with open(hf_hub_download(GPT2, "config.json")) as f:
    config = json.load(f)


def openai_names(config):
    names = {"tokens.weight": "wte.weight", "positions.weight": "wpe.weight",
             "norm.weight": "ln_f.weight", "norm.bias": "ln_f.bias"}
    parts = {"norm1": "ln_1", "attention.qkv": "attn.c_attn",
             "attention.out": "attn.c_proj", "norm2": "ln_2",
             "up": "mlp.c_fc", "down": "mlp.c_proj"}
    for i in range(config["n_layer"]):
        for ours, theirs in parts.items():
            for kind in ("weight", "bias"):
                names[f"blocks.{i}.{ours}.{kind}"] = f"h.{i}.{theirs}.{kind}"
    return names


CONV1D = ("qkv.weight", "out.weight", "up.weight", "down.weight")
weights = load_file(hf_hub_download(GPT2, "model.safetensors"))
state = {}
for ours, theirs in openai_names(config).items():
    tensor = weights[theirs]
    if ours.endswith(CONV1D):
        tensor = tensor.T
    state[ours] = tensor
gpt2 = GPT(config)
gpt2.load_state_dict(state, strict=True)
gpt2 = gpt2.to(device).eval()
left_over = sorted(set(weights) - set(openai_names(config).values()))
print(f"loaded {sum(p.numel() for p in gpt2.parameters()):,} parameters")
example = left_over[0]
print(f"not loaded: {len(left_over)} tensors, e.g. {example}, "
      f"of shape {tuple(weights[example].shape)}")
```

<pre class="tfs-printed" markdown="0"><code>loaded 124,439,808 parameters
not loaded: 12 tensors, e.g. h.0.attn.bias, of shape (1, 1, 1024, 1024)</code></pre>

Лишними оказались старые знакомые, каузальные маски из раздела 2. Теперь сверимся с эталоном, `GPT2LMHeadModel` из Hugging Face: пропустим через обе модели один и тот же текст и сравним оценки всех 50 257 токенов на каждой позиции.

```python
reference = GPT2LMHeadModel.from_pretrained(GPT2).to(device).eval()
CHECK = ("In 1997 Deep Blue beat Garry Kasparov, the world chess champion, "
         "in a six-game match.")
check = tokenizer(CHECK, return_tensors="pt").to(device)
with torch.no_grad():
    theirs = reference(**check).logits
    ours = gpt2(check["input_ids"])
gap = (ours - theirs).abs().max().item()
print(f"largest difference in the scores: {gap:.1e}")
print(f"the scores themselves reach {theirs.abs().max():.0f}")
assert gap < 1e-2
del reference
```

<pre class="tfs-printed" markdown="0"><code>largest difference in the scores: 6.1e-05
the scores themselves reach 181</code></pre>

Вся разница снова в округлении: две реализации складывают те же числа в разном порядке. Наша сотня строк и есть GPT-2.

Узнать, что модель думает о тексте, помогает teacher forcing, приём, при котором ей на каждом шаге показывают правильное начало. За один проход выясняется, какую вероятность модель давала каждому токену, действительно оказавшемуся следующим. Возьмём предложение из новости 2016 года, которую GPT-2 вполне могла читать:

```python
def next_token_probabilities(text):
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        logits = gpt2(ids)
    probs = logits[0, :-1].float().softmax(dim=-1)
    targets = ids[0, 1:]
    chosen = probs[torch.arange(len(targets)), targets]
    return tokenizer.convert_ids_to_tokens(ids[0]), chosen.cpu()


TEXT = ("AlphaGo, a program developed by Google DeepMind, beat Lee Sedol "
        "four games to one in Seoul.")
tokens, chosen = next_token_probabilities(TEXT)
print(f"loss {-chosen.log().mean():.2f}")
print("the probability of each token, given the ones before it:")
labels = [token.replace("Ġ", "␣") for token in tokens[1:]]
heatmap(chosen[None].numpy(), cols=labels, role="dec", vmin=0, vmax=1, annotate=True,
        cell=0.42)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>loss 3.88
the probability of each token, given the ones before it:</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/output-02.png" alt="Чем темнее клетка, тем увереннее GPT-2 ждала этот токен. Предложение о том, как AlphaGo обыграла Ли Седоля со счётом четыре к одному, разбито на токены. Самые тёмные клетки у ol, Mind, to и by, почти белые у Lee, Sed и Seoul" loading="lazy">

За потерей 3,88 прячутся очень разные догадки. Там, где следующий токен ясен из того, что стоит слева, GPT-2 почти уверена: *Mind* после *Deep*, *ol* из *Sedol*, когда *Sed* уже есть, *to* после *four games*.

Там, где предложение сообщает новость, модель теряется. *Lee*, *Sed* и *Seoul* не получают почти ничего, хотя тексты, на которых её учили, доходят до конца 2017 года, а матч сыграли намного раньше. В этих токенах и заключено всё, что предложение сообщает, и потеря на них самая высокая. Языковая модель, помимо прочего, измеряет удивление.

## 5. KV-кэш, чтобы не считать дважды
{: id="5-generating-text-and-the-kv-cache"}

Генерация устроена как цикл:

<p class="flow"><span>оценки на последней позиции</span><span>выбрать токен</span><span>дописать его</span><span>запустить снова</span></p>

Проще всего каждый раз брать самый вероятный токен. Это *жадное декодирование*. Вот как GPT-2 продолжает самое знаменитое начало в шахматах, испанскую партию, записанную так, как её пишут в англоязычных книгах и на сайтах (N здесь конь, B слон):

```python
@torch.no_grad()
def generate(model, ids, steps, use_cache=True, temperature=0.0, generator=None):
    caches = [{} for _ in model.blocks] if use_cache else None
    new = ids
    for _ in range(steps):
        logits = model(new if use_cache else ids, caches)[:, -1].float()
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = (logits / temperature).softmax(dim=-1)
            token = torch.multinomial(probs, 1, generator=generator)
        ids = torch.cat([ids, token], dim=1)
        new = token  # with a cache, only the new token goes in
    return ids


RUY_LOPEZ = "1. e4 e5 2. Nf3 Nc6 3. Bb5"
prompt = tokenizer(RUY_LOPEZ, return_tensors="pt")["input_ids"].to(device)
print(tokenizer.decode(generate(gpt2, prompt, 40)[0]))
```

<pre class="tfs-printed" markdown="0"><code>1. e4 e5 2. Nf3 Nc6 3. Bb5 Nc6 4. Nf3 Nc6 5. Bd3 Nc6 6. Bd2 Nc6 7. Bd3 Nc6 8. Bd2</code></pre>

Как выглядит запись партии, GPT-2 знает: номер, точка, буква и клетка. О самой игре она не знает ничего.

Первым же ходом, 3...Nc6, она отправляет коня на клетку, где конь чёрных уже стоит. Белые отвечают 4.Nf3 с той же ошибкой, и дальше обе стороны двигают фигуры, которых на доске нет. Жадное декодирование только затягивает петлю: стоит узору повториться, и самым вероятным продолжением становится ещё один повтор.

Присмотритесь, сколько лишнего считает этот цикл. На шаге $$t$$ модель проходит по всем $$t$$ токенам, хотя ключи и значения первых $$t-1$$ вычислены ещё на прошлом шаге и с тех пор не изменились. Измениться они и не могли: каузальное внимание не даёт ранней позиции увидеть позднюю.

*KV-кэш* (от key и value, «ключ» и «значение») хранит ключи и значения каждого слоя. На каждом шаге в модель входит только один новый токен, и его запрос обращается к сохранённым ключам.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/kvcache-light.png" width="760" alt="С KV-кэшем модель на каждом шаге обрабатывает только новый токен. Без кэша каждый шаг заново прогоняет через модель всю последовательность, поэтому работа на шаге t растёт вместе с t и шаги замедляются. С кэшем каждый слой хранит ключи и значения уже прочитанных токенов, а для нового вычисляет запрос, ключ и значение, дописывает ключ и значение в кэш и смотрит на всё, что там лежит" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/kvcache-dark.png" width="760" alt="С KV-кэшем модель на каждом шаге обрабатывает только новый токен. Без кэша каждый шаг заново прогоняет через модель всю последовательность, поэтому работа на шаге t растёт вместе с t и шаги замедляются. С кэшем каждый слой хранит ключи и значения уже прочитанных токенов, а для нового вычисляет запрос, ключ и значение, дописывает ключ и значение в кэш и смотрит на всё, что там лежит" loading="lazy">

Результат от кэша меняться не должен. Проверим это на том же промпте, жадным декодированием с кэшем и без него:

```python
with_cache = generate(gpt2, prompt, 40, use_cache=True)
without_cache = generate(gpt2, prompt, 40, use_cache=False)
print("same tokens with and without the cache:", torch.equal(with_cache, without_cache))
assert torch.equal(with_cache, without_cache)
```

<pre class="tfs-printed" markdown="0"><code>same tokens with and without the cache: True</code></pre>

А теперь то, ради чего всё затевалось. Измерим, сколько времени уходит на каждый новый токен с кэшем и без него по мере того, как текст растёт:

```python
@torch.no_grad()
def time_per_token(use_cache, steps):
    caches = [{} for _ in gpt2.blocks] if use_cache else None
    ids = prompt
    new = prompt
    times = []
    for _ in range(steps):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = gpt2(new if use_cache else ids, caches)[:, -1]
        token = logits.argmax(dim=-1, keepdim=True)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        ids = torch.cat([ids, token], dim=1)
        new = token
    return np.array(times) * 1000


STEPS = 60 if SMOKE else 900
time_per_token(True, 5)  # warm up the GPU
slow = time_per_token(False, STEPS)
fast = time_per_token(True, STEPS)
print(f"{STEPS} tokens: {slow.sum() / 1000:.1f} s without the cache, "
      f"{fast.sum() / 1000:.1f} s with it")

fig, ax = plt.subplots(figsize=(6.4, 3.0))
length = prompt.shape[1] + np.arange(STEPS)
ax.plot(length, slow, color=COLORS["line"], label="no cache: the whole text every step")
ax.plot(length, fast, color=COLORS["dec"], label="KV cache: one token every step")
ax.set_xlabel("tokens in the text")
ax.set_ylabel("ms for the next token")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>900 tokens: 36.1 s without the cache, 4.9 s with it</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-03.png" alt="Без кэша каждый следующий токен обходится дороже, с кэшем цена не меняется. Слева направо растёт число токенов в тексте, снизу вверх — миллисекунды на следующий токен. Серая линия без кэша взбирается ступеньками выше 80 миллисекунд, малиновая с KV-кэшем всё время держится чуть выше 5" loading="lazy">

Без кэша каждый шаг заново прогоняет весь текст, поэтому время на токен растёт вместе с длиной, а общее время — вместе с её квадратом. Лесенка на графике оттого, что видеокарта работает блоками постоянного размера и цена подскакивает через равные промежутки.

С кэшем токен номер 900 стоит столько же, сколько токен номер 20. На 900 токенов T4 тратит 36,1 секунды без кэша и 4,9 с кэшем, и с каждым токеном разрыв растёт.

Платить за это приходится памятью: по два вектора ширины $$d$$ на каждый токен в каждом слое. У GPT-2 выходит немного, а у нынешних моделей именно кэш сильнее всего ограничивает число разговоров, которые помещаются на одну видеокарту, и о нём пойдёт речь в уроке 8 этого курса. Прикинем размер в 16-битных числах:

```python
def kv_bytes_per_token(layers, d):
    return 2 * layers * d * 2  # keys and values, every layer, 2 bytes per number


for name, layers, d in [("GPT-2", 12, 768), ("GPT-2 XL", 48, 1600), ("GPT-3", 96, 12288)]:
    per_token = kv_bytes_per_token(layers, d)
    print(f"{name:9s} {per_token / 1024:7,.0f} KB per token, "
          f"{per_token * 2048 / 2**30:5.2f} GB for 2,048 tokens")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2          36 KB per token,  0.07 GB for 2,048 tokens
GPT-2 XL      300 KB per token,  0.59 GB for 2,048 tokens
GPT-3       4,608 KB per token,  9.00 GB for 2,048 tokens</code></pre>

Числа GPT-3 взяты из статьи о ней, открытых весов у неё нет. Один-единственный разговор на 2048 токенов занимает у неё девять гигабайт кэша, и это ещё до того, как она займётся кем-нибудь другим.

Прозу жадным декодированием лучше не писать. Оно каждый раз берёт самый безопасный токен, а безопасные тексты повторяются, в чём мы и убедились на шахматах GPT-2.

*Сэмплирование* вытягивает следующий токен по жребию, из распределения самой модели, которое обычно заостряют *температурой* $$\tau$$. Оценки делят на $$\tau$$ до softmax, поэтому при $$\tau < 1$$ вероятные токены становятся ещё вероятнее, а при $$\tau \to 0$$ получается жадное декодирование. Вот три продолжения одного и того же начала при $$\tau = 0{,}8$$:

```python
generator = torch.Generator(device=device).manual_seed(SEED)
START = "The strangest chess game ever played"
start = tokenizer(START, return_tensors="pt")["input_ids"].to(device)
for _ in range(3):
    sample = generate(gpt2, start, 30, temperature=0.8, generator=generator)
    print("·", tokenizer.decode(sample[0]).replace("\n", " "))
```

<pre class="tfs-printed" markdown="0"><code>· The strangest chess game ever played, the only way to receive the prize?  I have been making chess updates since last November, and when it comes to chess, the most
· The strangest chess game ever played for a mere four years in a single day.  I&#x27;m not speaking of the grand tournament, here, about the Russian chess grandmaster —
· The strangest chess game ever played is Chess Guides. It&#x27;s a game of chess, at least, but it could be more apt to be released on consoles right now. </code></pre>

## 6. Логит-линза, или Как GPT-2 меняет мнение
{: id="6-the-logit-lens-gpt-2-changing-its-mind"}

После любого слоя в остаточном потоке лежит вектор той же ширины, что и после последнего, и ничто не мешает раньше времени применить к нему финальную LayerNorm и выходную матрицу.

Получится догадка модели о следующем токене, *какой она сложилась* к этому слою. Приём называется *логит-линзой* (logit lens) <sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: nostalgebraist (2020). interpreting GPT: the logit lens. LessWrong.">11</a>]</sup>. С GPT-2 он удаётся потому, что в стопке pre-norm слои только прибавляют к потоку и каждый уточняет одну и ту же догадку.

Смотреть будем на последнее слово каждого промпта. Какого продолжения GPT-2 ждёт после каждого слоя?

```python
@torch.no_grad()
def logit_lens(text):
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    _, states = gpt2(ids, keep_states=True)
    rows = []
    for layer, state in enumerate(states):
        probs = gpt2.unembed(state[0, -1]).float().softmax(dim=-1)
        best = probs.argmax().item()
        rows.append((layer, tokenizer.decode(best), probs[best].item()))
    return rows


PROMPTS = ["In 1997, IBM's Deep Blue defeated the world chess champion Garry",
           "Bobby Fischer won the 1972 World Chess Championship against Boris"]
lens = {text: logit_lens(text) for text in PROMPTS}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
for ax, text in zip(axes, PROMPTS):
    rows = lens[text]
    layers = [layer for layer, _, _ in rows]
    top = [p for _, _, p in rows]
    ax.barh(layers, top, color=COLORS["dec"], height=0.7)
    for layer, word, p in rows:
        ax.text(p + 0.02, layer, repr(word), va="center", fontsize=9, color=COLORS["ink"])
    ax.set_xlim(0, 1.45)
    ax.set_title("… " + " ".join(text.split()[-5:]), fontsize=10)
    ax.set_xlabel("probability of the top token")
axes[0].set_ylabel("after layer (0 = embeddings)")
axes[0].set_yticks(range(len(lens[PROMPTS[0]])))
axes[0].invert_yaxis()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-04.png" alt="По слоям видно, как складывается догадка GPT-2 о следующем слове. Слева промпт о сопернике Deep Blue. По седьмой слой включительно самым вероятным остаётся повтор слова Garry, с восьмого появляется Kas и к концу получает вероятность почти 1. Справа промпт о сопернике Бобби Фишера: сначала повторяется Boris, в средних слоях побеждает Johnson, а в последнем Becker с вероятностью около 0,15" loading="lazy">

В первом промпте речь о сопернике Deep Blue, и семь слоёв подряд просто повторяют последнее слово, *Garry*. Ранние слои пока несут в основном то, что пришло на вход, это линза из них и вычитывает. С восьмого слоя верх берёт *Kas*, начало фамилии Каспарова. На девятом эта догадка ненадолго уступает слову *Chess*, но к последнему слою уверенность уже полная.

Второй промпт спрашивает о сопернике Бобби Фишера в 1972 году, Борисе Спасском. Средние слои ставят на *Johnson*, Бориса из британской политики, а последний без особой уверенности останавливается на *Becker*, то есть на теннисисте.

Спасский лучшей догадкой не становится ни в одном слое. Самая маленькая GPT-2 его не знает, и линза показывает, как именно она выкручивается: соскальзывает с одного знаменитого Бориса на другого.

У линзы есть перекос. Финальную LayerNorm и выходную матрицу учили читать последний слой, средние им в новинку, поэтому ранние догадки выглядят хуже, чем то, что слой на самом деле знает. *Настроенная линза* (tuned lens) исправляет это: для каждого слоя в ней обучают небольшое аффинное преобразование <sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., &amp; Steinhardt, J. (2023). Eliciting latent predictions from transformers with the tuned lens. arXiv:2303.08112.">12</a>]</sup>.

Но и простая линза читает GPT-2 достаточно хорошо, чтобы показать главное: ответ собирается постепенно, и в остаточном потоке за этим можно наблюдать. В разделе 11 мы будем читать остаточный поток собственным пробником.

## 7. Гигабайт шахмат
{: id="7-a-gigabyte-of-chess"}

Lichess, бесплатный шахматный сервер с открытым кодом, каждый месяц выкладывает все сыгранные на нём рейтинговые партии под лицензией CC0, то есть отказывается от всех прав на них. К ноябрю 2026 года в базе набралось больше 8,3 млрд партий в обычные шахматы, а с апреля 2017 года в них записано и время на часах каждого игрока <sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Lichess (2026). Lichess open database. CC0.">13</a>]</sup>.

На Hugging Face лежит копия этой базы в файлах Parquet, разложенных по годам и месяцам. Мы возьмём январь 2025 года. Он разбит на 72 файла примерно по гигабайту, и одного нам хватит с избытком.

```python
LICHESS = "Lichess/standard-chess-games"
SHARD = "data/year=2025/month=01/train-00000-of-00072.parquet"
path = hf_hub_download(LICHESS, SHARD, repo_type="dataset")
lichess = pd.read_parquet(path, columns=["Event", "WhiteElo", "BlackElo", "movetext"])
if SMOKE:
    lichess = lichess.head(100_000)
print(f"{len(lichess):,} games")
print(lichess["movetext"][0][:240], "…")
```

<pre class="tfs-printed" markdown="0"><code>1,394,617 games
1. Nc3 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. e4 { [%clk 0:02:59] } 2... Bc5 { [%clk 0:02:59] } 3. Qh5 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:58] } 4. Qxe5+ { [%clk 0:02:56] } 4... Be7 { [%clk 0:02:55] } 5. d3 { [%clk 0:02:55] } …</code></pre>

При каждом ходе указано, сколько времени осталось у игрока на часах, `{ [%clk 0:02:59] }`, а перед ходом чёрных номер повторяется в виде `1...`. Партии попадаются всякие, от пули (bullet), где у игрока бывает минута на всю партию, до классики:

```python
# "Rated Blitz game", "Blitz swiss https://lichess.org/swiss/…" -> "Blitz"
SPEEDS = r"(UltraBullet|Bullet|Blitz|Rapid|Classical|Correspondence)"
kind = lichess["Event"].str.extract(SPEEDS)[0]
table(kind.value_counts().rename_axis("time control").reset_index(name="games"))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">time control</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">games</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Blitz</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">652,645</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Bullet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">505,274</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Rapid</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">212,558</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">UltraBullet</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13,939</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Classical</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,846</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Correspondence</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,355</td></tr></tbody></table></div>

В пуле исход решают часы не меньше, чем ходы, и модель, обученная на таких партиях, научится зевать в цейтноте. Мы оставим блиц, рапид и классику, где у обоих игроков рейтинг 1800 и выше.

Затем уберём часы и запишем каждую партию так, как делал Адам Карвонен для своего GPT-шахматиста <sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Karvonen, A. (2024). Emergent world models and latent variable estimation in chess-playing language models. COLM 2024.">14</a>]</sup>: `;` отмечает начало, номера приклеены к ходам белых, и больше ничего.

```python
CLOCK = re.compile(r"\{[^}]*\}")  # { [%clk 0:02:59] } and the like
BLACK_NUMBER = re.compile(r"\d+\.\.\. ")  # "1... " before Black's moves
GLYPHS = re.compile(r"[?!]")  # annotations such as ?? and !?
NUMBER = re.compile(r"(\d+)\. ")  # "1. e4" -> "1.e4"
RESULT = re.compile(r" ?(1-0|0-1|1/2-1/2|\*)$")


def clean(movetext):
    text = CLOCK.sub("", movetext)
    text = BLACK_NUMBER.sub("", text)
    text = GLYPHS.sub("", text)
    text = NUMBER.sub(r"\1.", text)
    text = " ".join(text.split())  # one space between moves
    text = RESULT.sub("", text)
    return ";" + text


slow = kind.isin(["Blitz", "Rapid", "Classical"])
strong = (lichess["WhiteElo"] >= 1800) & (lichess["BlackElo"] >= 1800)
games = [clean(movetext) for movetext in lichess["movetext"][slow & strong]]
games = [game for game in games if game.count(" ") >= 10]  # at least five moves each
print(f"{len(games):,} games kept, e.g.\n{games[0][:200]} …")
```

<pre class="tfs-printed" markdown="0"><code>250,635 games kept, e.g.
;1.e4 c6 2.d4 d5 3.exd5 cxd5 4.Bd3 Nf6 5.h3 Nc6 6.c3 e5 7.dxe5 Nxe5 8.Be2 Bd6 9.Nf3 Nxf3+ 10.Bxf3 Be6 11.O-O Qc7 12.Nd2 Rd8 13.Nb3 h6 14.Nd4 O-O 15.Re1 a6 16.Rxe6 fxe6 17.Nxe6 Qa5 18.Nxf8 Rxf8 19.Be3  …</code></pre>

Весь язык этих партий умещается в несколько десятков символов:

```python
VOCAB = sorted(set("".join(games)))
print(len(VOCAB), "characters:", "".join(VOCAB))
stoi = {char: i for i, char in enumerate(VOCAB)}
lengths = np.array([len(game) for game in games])
print(f"a game is {np.median(lengths):.0f} characters long in the median, "
      f"{np.percentile(lengths, 90):.0f} at the 90th percentile")
```

<pre class="tfs-printed" markdown="0"><code>32 characters:  #+-.0123456789;=BKNOQRabcdefghx
a game is 387 characters long in the median, 663 at the 90th percentile</code></pre>

Символов тридцать два. Это вертикали от `a` до `h`, горизонтали от `1` до `8`, фигуры `K Q R B N` (король, ферзь, ладья, слон и конь), `x` для взятия, `+` и `#` для шаха и мата, `O-O` для рокировки, `=` для превращения пешки, цифры в номерах ходов, точка, пробел и `;`.

Модели, которая читает этот алфавит, никто не объясняет, что такое конь. Она снова и снова видит `N` и следом клетку, всякий раз там, где в партии ходил конь.

Отложим 4000 партий для проверки, а остальные сошьём в одну длинную ленту из номеров символов. Обучающий пример — окно этой ленты, которое открывается началом какой-нибудь партии.

```python
CONTEXT = 512  # characters the model reads at once: most games fit
rng = np.random.default_rng(SEED)
order = rng.permutation(len(games))
test_games = [games[i] for i in order[:4000]]
train_games = [games[i] for i in order[4000:]]

lookup = np.zeros(128, dtype=np.uint8)
for char, i in stoi.items():
    lookup[ord(char)] = i
stream = lookup[np.frombuffer("".join(train_games).encode("ascii"), dtype=np.uint8)]
stream = torch.from_numpy(stream.astype(np.int64))
starts = np.flatnonzero(stream.numpy() == stoi[";"])
starts = starts[starts + CONTEXT + 1 <= len(stream)]  # every window must fit in the stream
print(f"{len(train_games):,} training games, {len(stream) / 1e6:.0f} million characters; "
      f"{len(test_games):,} held out")
```

<pre class="tfs-printed" markdown="0"><code>246,635 training games, 102 million characters; 4,000 held out</code></pre>

## 8. GPT-2 за шахматной доской
{: id="8-gpt-2-at-the-chessboard"}

Шахматная запись рассыпана по всему интернету, в отчётах о партиях, на форумах и в файлах PGN, так что кое-что GPT-2 читала. В типичной позиции «порядка 30 возможных ходов», как в 1950 году оценил Клод Шеннон, а строк, похожих на ход, тысячи. Часто ли GPT-2 попадёт в возможный?

Часть беды видна ещё до запуска модели. Токенизатор GPT-2 кроили под английскую прозу, и шахматную запись он режет, не считаясь с границами ходов:

```python
LINE = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7"
pieces = [tokenizer.decode([i]) for i in tokenizer(LINE)["input_ids"]]
token_chips([pieces], labels=["GPT-2 tokens"], max_width=640)
plt.show()
print(f"10 moves, {len(pieces)} tokens")
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-05.png" alt="Токенизатор GPT-2 искрошил десять ходов на 35 токенов. Ход Nf3 распадается на N, f и 3, ход Ba4 на Ba и 4, а рокировка O-O на O, дефис и ещё одну O" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>10 moves, 35 tokens</code></pre>

Чтобы проверить игрока, будь то шахматная модель или языковая, возьмём позиции из отложенных партий. Партию обрываем на случайном ходу, всё сыгранное до него даём как промпт и спрашиваем, что дальше. Библиотека `python-chess` повторяет ходы на своей доске и судит ответ. Те же позиции потом достанутся и нашей модели, только записанные так, как привыкла она.

```python
def moves_of(game):
    return [word.split(".")[-1] for word in game[1:].split(" ")]  # "12.Nf3" -> "Nf3"


def prompt_for(moves, upto, spaced):
    # the game before move number `upto` (counted from 0), ready for that move
    text = ""
    for i in range(upto):
        if i % 2 == 0:
            text += f"{i // 2 + 1}." + (" " if spaced else "")
        text += moves[i] + " "
    if upto % 2 == 0:  # White to move: the move number comes first
        text += f"{upto // 2 + 1}."
    return text


def test_positions(games, n, seed):
    rng = random.Random(seed)
    positions = []
    for game in games:
        moves = moves_of(game)
        upto = rng.randrange(1, min(len(moves), 70))
        if len(prompt_for(moves, upto, spaced=False)) > CONTEXT - 10:
            continue  # longer than our model's context
        board = chess.Board()
        for move in moves[:upto]:
            board.push_san(move)
        positions.append({"moves": moves, "upto": upto, "board": board,
                          "played": moves[upto]})
        if len(positions) == n:
            break
    return positions


positions = test_positions(test_games, 100 if SMOKE else 1000, SEED)
example = positions[0]
moves, upto = example["moves"], example["upto"]
print("GPT-2 gets:    ", repr(prompt_for(moves, upto, spaced=True).rstrip()))
print("our model gets:", repr(";" + prompt_for(moves, upto, spaced=False)))
print("the player played:", example["played"])
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 gets:     &#x27;1. d4 Nf6 2. c4 e6 3. Nf3 d5 4. Bg5 Bb4+ 5. Nbd2 dxc4 6. Qa4+ Nc6 7. a3 Bxd2+ 8. Nxd2 Qxd4 9. Nxc4 O-O 10. Rd1 Qc5 11. Bxf6&#x27;
our model gets: &#x27;;1.d4 Nf6 2.c4 e6 3.Nf3 d5 4.Bg5 Bb4+ 5.Nbd2 dxc4 6.Qa4+ Nc6 7.a3 Bxd2+ 8.Nxd2 Qxd4 9.Nxc4 O-O 10.Rd1 Qc5 11.Bxf6 &#x27;
the player played: gxf6</code></pre>

Испортить ход можно по-разному, и `python-chess` эти случаи различает. Ответ может вообще не быть ходом. Он может назвать ход, которого не сделает ни одна фигура: конём туда, куда конь не допрыгнет, или пешкой сквозь другую фигуру. Бывает ход, который фигура сделала бы, не стой король под шахом и не будь она сама связана; шахматные программисты называют такие ходы *псевдолегальными*. И, наконец, запись может подойти сразу двум фигурам.

```python
def judge(board, move):
    try:
        board.parse_san(move)
        return "legal"
    except chess.InvalidMoveError:
        return "not a move"
    except chess.AmbiguousMoveError:
        return "ambiguous"
    except chess.IllegalMoveError:
        pass
    pseudo_legal = {board.san(m).rstrip("+#") for m in board.pseudo_legal_moves}
    if move.rstrip("+#") in pseudo_legal:
        return "leaves the king in check"
    return "no piece can do that"


def score(make_move, positions):
    verdicts, same_as_player = [], 0
    for position in positions:
        move = make_move(position)
        verdicts.append(judge(position["board"], move))
        same_as_player += move.rstrip("+#") == position["played"].rstrip("+#")
    shares = {}
    for verdict, count in Counter(verdicts).items():
        shares[verdict] = count / len(positions)
    return shares, same_as_player / len(positions)


@torch.no_grad()
def gpt2_move(position):
    prompt = prompt_for(position["moves"], position["upto"], spaced=True).rstrip()
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    continuation = tokenizer.decode(generate(gpt2, ids, 5)[0, ids.shape[1]:])
    words = continuation.split()
    return words[0] if words else ""


gpt2_shares, gpt2_same = score(gpt2_move, positions)
print(f"GPT-2: {gpt2_shares.get('legal', 0.0):.1%} legal moves, "
      f"{gpt2_same:.1%} the same move as the player")
table(pd.DataFrame({"verdict": list(gpt2_shares), "share": list(gpt2_shares.values())}))
```

<pre class="tfs-printed" markdown="0"><code>GPT-2: 27.8% legal moves, 3.2% the same move as the player</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">verdict</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no piece can do that</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">legal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">leaves the king in check</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not a move</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td></tr></tbody></table></div>

GPT-2 почти всегда пишет что-то похожее на ход: лишь 2 % её ответов ходами не оказались. Но 68 % не под силу ни одной фигуре на доске, и по правилам сделаны только 28 % ходов. Запись она выучила, игру нет.

## 9. GPT, который не читал ничего, кроме шахмат
{: id="9-a-gpt-that-has-read-nothing-but-chess"}

Возьмём тот же класс `GPT`, но со словарём из 32 символов и телом поменьше: 8 слоёв шириной 512, 8 голов, контекст в 512 символов. Если не считать контекста, таких же размеров и меньшая из шахматных моделей Карвонена, что нам ещё пригодится.

Начальные веса зададим так же, как у GPT-2: возьмём их из нормального распределения со стандартным отклонением 0,02, а две матрицы каждого слоя, которые пишут в остаточный поток, вдобавок умножим на $$1/\sqrt{2L}$$, чтобы в начале обучения поток не рос с глубиной.

```python
chess_config = {"vocab_size": len(VOCAB), "n_positions": CONTEXT, "n_embd": 512,
                "n_head": 8, "n_layer": 8, "layer_norm_epsilon": 1e-5,
                "activation_function": "gelu_new"}


def init_like_gpt2(model, layers):
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)
    for block in model.blocks:  # the two matrices that add to the residual stream
        nn.init.normal_(block.attention.out.weight, std=0.02 / math.sqrt(2 * layers))
        nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * layers))


torch.manual_seed(SEED)
chess_gpt = GPT(chess_config)
init_like_gpt2(chess_gpt, chess_config["n_layer"])
chess_gpt = chess_gpt.to(device)
print(f"{sum(p.numel() for p in chess_gpt.parameters()) / 1e6:.1f} million parameters")
```

<pre class="tfs-printed" markdown="0"><code>25.5 million parameters</code></pre>

Цикл обучения взят из первого курса, а настройки обычны для моделей вроде GPT-2: AdamW с $$\beta_2 = 0{,}95$$ и затуханием весов (weight decay) 0,1, только для матриц, короткий разогрев, спад скорости обучения по косинусу и обрезка градиента до нормы 1. В 16-битных числах T4 считает быстро, поэтому прямой проход идёт под `autocast`, а `GradScaler` следит, чтобы маленькие градиенты в этом формате не округлялись до нуля. `torch.compile` на время обучения превращает модель в слитные операции на видеокарте, а генерация и проверки идут на обычной модели. Раз в несколько минут будем останавливаться и проверять модель на 200 отложенных позициях. Функция, которая берёт у неё ход, написана ниже.

```python
@torch.no_grad()
def chess_move(model, position, generator=None):
    prompt = ";" + prompt_for(position["moves"], position["upto"], spaced=False)
    ids = torch.tensor([[stoi[char] for char in prompt]], device=device)
    caches = [{} for _ in model.blocks]
    move = ""
    for _ in range(8):  # the longest move, "exd8=Q+", has 7 characters
        logits = model(ids, caches)[0, -1].float()
        if generator is None:
            char = logits.argmax().item()
        else:
            char = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator).item()
        if VOCAB[char] == " ":
            break
        move += VOCAB[char]
        ids = torch.tensor([[char]], device=device)
    return move


def windows(rng, size):
    picked = starts[rng.integers(0, len(starts), size)]
    rows = torch.stack([stream[s:s + CONTEXT + 1] for s in picked]).to(device)
    return rows[:, :-1], rows[:, 1:]  # inputs, and the same characters shifted by one


BATCH, PEAK_LR, WARMUP = 64, 1e-3, 300
STEPS = 30 if SMOKE else 3400
EVAL_EVERY = 10 if SMOKE else 500


def learning_rate(step):
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return PEAK_LR * (0.1 + 0.9 * cosine)  # down to a tenth of the peak


matrices = [p for p in chess_gpt.parameters() if p.dim() == 2]
others = [p for p in chess_gpt.parameters() if p.dim() < 2]
groups = [{"params": matrices, "weight_decay": 0.1},
          {"params": others, "weight_decay": 0.0}]
optimizer = torch.optim.AdamW(groups, lr=PEAK_LR, betas=(0.9, 0.95))
scaler = torch.amp.GradScaler(enabled=device == "cuda")
# the compiler fuses the training passes into fewer GPU kernels; the first steps wait for it
compiled = torch.compile(chess_gpt) if device == "cuda" else chess_gpt
quick_test = positions[:200]

rng = np.random.default_rng(SEED)
curve = []
start = time.time()
for step in range(STEPS):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)
    inputs, targets = windows(rng, BATCH)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        logits = compiled(inputs)
    loss = F.cross_entropy(logits.float().view(-1, len(VOCAB)), targets.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(chess_gpt.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    if (step + 1) % EVAL_EVERY == 0 or step + 1 == STEPS:
        chess_gpt.eval()
        shares, _ = score(lambda position: chess_move(chess_gpt, position), quick_test)
        chess_gpt.train()
        minutes = (time.time() - start) / 60
        curve.append({"step": step + 1, "minutes": minutes, "loss": loss.item(),
                      "legal": shares.get("legal", 0.0)})
        print(f"step {step + 1:5d}  {minutes:5.1f} min  loss {loss.item():.3f}  "
              f"legal moves {shares.get('legal', 0.0):.1%}")
chess_gpt = chess_gpt.eval()
```

<pre class="tfs-printed" markdown="0"><code>step   500    4.3 min  loss 0.789  legal moves 52.5%
step  1000    8.2 min  loss 0.611  legal moves 75.0%
step  1500   12.1 min  loss 0.559  legal moves 84.5%
step  2000   16.0 min  loss 0.530  legal moves 87.5%
step  2500   19.8 min  loss 0.482  legal moves 91.0%
step  3000   23.7 min  loss 0.460  legal moves 91.5%
step  3400   26.9 min  loss 0.447  legal moves 92.0%</code></pre>

Двадцать пять минут, 111 миллионов символов, примерно один проход по обучающим партиям. Через четыре минуты модель уже находит ход по правилам в половине проверочных позиций, намного чаще GPT-2, а через двадцать выходит на плато, около девяти из десяти. Что такое конь, ей так никто и не сказал.

```python
curve = pd.DataFrame(curve)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.0))
left.plot(curve["minutes"], curve["loss"], color=COLORS["dec"], marker="o", markersize=3)
left.set_xlabel("minutes of training")
left.set_ylabel("loss per character")
right.plot(curve["minutes"], curve["legal"], color=COLORS["dec"], marker="o", markersize=3,
           label="our chess GPT")
right.axhline(gpt2_shares.get("legal", 0.0), color=COLORS["line"], linestyle="--",
              label="GPT-2")
right.set_xlabel("minutes of training")
right.set_ylabel("legal moves, 200 positions")
right.set_ylim(0, 1)
right.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-06.png" alt="Меньше чем за полчаса доля ходов по правилам дорастает с половины до девяти десятых. Слева потеря на символ падает с 0,79 до 0,45, справа доля ходов по правилам на 200 позициях поднимается с 0,53 до 0,92; серый пунктир отмечает GPT-2 с её 0,28" loading="lazy">

## 10. Умеет ли наш GPT играть в шахматы?
{: id="10-does-it-play-chess"}

Пора устроить полную проверку на тех же 1000 позициях, что достались GPT-2, только записанных на языке нашей модели:

```python
chess_shares, chess_same = score(lambda p: chess_move(chess_gpt, p), positions)
print(f"our chess GPT: {chess_shares.get('legal', 0.0):.1%} legal moves, "
      f"{chess_same:.1%} the same move as the player")
```

<pre class="tfs-printed" markdown="0"><code>our chess GPT: 89.5% legal moves, 32.5% the same move as the player</code></pre>

Девять ходов из десяти сделаны по правилам. А каждый третий совпал с тем, который сыграл человек, притом что выбирать в этих позициях есть из чего: возможных ходов около тридцати. Вместе с правилами модель усвоила и то, как любят играть люди с рейтингом 1800.

А если учить подольше? Карвонен выложил модели из своей статьи на Hugging Face Hub под лицензией MIT. У той из них, что на 8 слоёв, контекст вдвое длиннее нашего, а всё остальное такое же: 8 слоёв шириной 512, 8 голов, те же 32 символа.

Обучали её с помощью [nanoGPT](https://github.com/karpathy/nanoGPT) на 16 млн партий с Lichess, и «обучение заняло 72 часа на одной GPU RTX 3090». Ещё одна пересадка, и она заработает в нашем классе.

От чекпойнта GPT-2 её отличают три вещи. Линейные слои в nanoGPT сделаны как `nn.Linear`, поэтому транспонировать ничего не нужно. Смещений у них нет, так что свои мы обнулим, и функция получится та же самая. И GELU в nanoGPT точная, это мы запишем в конфигурацию.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Чекпойнт PyTorch хранится в формате pickle, а при распаковке pickle может выполниться любой код, который лежит в файле. С `weights_only=True` функция `torch.load` не примет ничего, кроме тензоров и простых значений. Без этого флага чекпойнты из интернета не загружайте никогда.
</div>

```python
path = hf_hub_download("adamkarvonen/chess_llms", "lichess_8layers_ckpt_no_optimizer.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
args = checkpoint["model_args"]
print(args)
seen = checkpoint["iter_num"] * checkpoint["config"]["batch_size"] * args["block_size"]
print(f"characters seen in training: {seen / 1e9:.0f} billion; "
      f"ours: {STEPS * BATCH * CONTEXT / 1e6:.0f} million")

assert "".join(VOCAB) == " #+-.0123456789;=BKNOQRabcdefghx"  # his alphabet, in his order
karvonen_config = {"vocab_size": args["vocab_size"], "n_positions": args["block_size"],
                   "n_embd": args["n_embd"], "n_head": args["n_head"],
                   "n_layer": args["n_layer"], "layer_norm_epsilon": 1e-5,
                   "activation_function": "gelu"}  # the exact GELU
weights = checkpoint["model"]
karvonen = GPT(karvonen_config)
state = karvonen.state_dict()
zeroed = 0
for ours, theirs in openai_names(karvonen_config).items():
    key = "_orig_mod.transformer." + theirs  # torch.compile added "_orig_mod."
    if key in weights:
        state[ours] = weights[key]
    else:  # trained without biases: a zero bias is the same thing
        state[ours] = torch.zeros_like(state[ours])
        zeroed += 1
karvonen.load_state_dict(state, strict=True)
karvonen = karvonen.to(device).eval()
output_layer = weights["_orig_mod.lm_head.weight"]
tied = torch.equal(output_layer, weights["_orig_mod.transformer.wte.weight"])
print(f"{len(weights)} tensors in the file; {zeroed} biases of ours set to zero; "
      f"output layer tied to the embeddings: {tied}")
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;n_layer&#x27;: 8, &#x27;n_head&#x27;: 8, &#x27;n_embd&#x27;: 512, &#x27;block_size&#x27;: 1023, &#x27;bias&#x27;: False, &#x27;vocab_size&#x27;: 32, &#x27;dropout&#x27;: 0.0}
characters seen in training: 61 billion; ours: 111 million
52 tensors in the file; 49 biases of ours set to zero; output layer tied to the embeddings: True</code></pre>

Устроим всем трём моделям одну и ту же проверку:

```python
karvonen_shares, karvonen_same = score(lambda p: chess_move(karvonen, p), positions)
verdicts = ["legal", "leaves the king in check", "no piece can do that", "ambiguous",
            "not a move"]
by_model = {"GPT-2, 124M": gpt2_shares, "ours, 25 minutes": chess_shares,
            "Karvonen's, 72 hours": karvonen_shares}
comparison = pd.DataFrame({"verdict": verdicts})
for name, shares in by_model.items():
    comparison[name] = [shares.get(verdict, 0.0) for verdict in verdicts]
display(table(comparison, digits=3))
print(f"the move the player actually made: GPT-2 {gpt2_same:.1%}, ours {chess_same:.1%}, "
      f"Karvonen's {karvonen_same:.1%}")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">verdict</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GPT-2, 124M</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ours, 25 minutes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Karvonen&#x27;s, 72 hours</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">legal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.278</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.895</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.996</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">leaves the king in check</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.009</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no piece can do that</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.682</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.002</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.005</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.008</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not a move</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.021</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>the move the player actually made: GPT-2 3.2%, ours 32.5%, Karvonen&#x27;s 52.1%</code></pre>

Модель Карвонена ходит по правилам в 99,6 % позиций, а больше чем в половине повторяет ход самого игрока. Наша устроена так же, но обучалась в 550 раз меньше. В правила она укладывается в 89,5 % случаев, а подавляющее большинство её ошибок — ходы, на которые не способна ни одна фигура. Запись она знает, не хватает ей доски.

<p class="takeaway" markdown="1">Параметров те же 25 млн, а обучения в 550 раз больше, и там, где наша модель портит каждый десятый ход, модель Карвонена ошибается в нескольких ходах на тысячу.</p>

Сделать ход по правилам в позиции из человеческой партии — ещё полдела. Целая партия труднее, потому что позицию, в которой модель должна разобраться, строят её же ходы. Пусть каждая модель играет белыми против соперника, который выбирает случайный ход из возможных.

Если модель предлагает невозможный ход, у неё остаётся ещё четыре попытки, уже с сэмплированием вместо жадного выбора. После пяти неудач ей засчитывают поражение. Партию, которая переросла контекст модели, останавливаем и считаем неоконченной, как и ту, что дошла до 150 полуходов (полуходом называют ход одной из сторон).

```python
def play_against_random(model, seed, max_moves=150):
    rng = random.Random(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    limit = model.positions.num_embeddings  # the model's context
    board = chess.Board()
    moves, illegal = [], 0
    while not board.is_game_over() and len(moves) < max_moves:
        if board.turn == chess.WHITE:
            if len(prompt_for(moves, len(moves), spaced=False)) > limit - 10:
                return "unfinished", moves, illegal
            position = {"moves": moves, "upto": len(moves)}
            move = None
            for attempt in range(5):
                candidate = chess_move(model, position, generator if attempt > 0 else None)
                if judge(board, candidate) == "legal":
                    move = candidate
                    break
                illegal += 1
            if move is None:
                return "forfeit", moves, illegal
        else:
            move = board.san(rng.choice(list(board.legal_moves)))
        move = board.san(board.parse_san(move))  # the standard spelling, + where it checks
        board.push_san(move)
        moves.append(move)
    if not board.is_game_over():
        return "unfinished", moves, illegal
    return board.result(), moves, illegal


played = []
for name, model in [("ours, 25 minutes", chess_gpt), ("Karvonen's, 72 hours", karvonen)]:
    for seed in range(10 if SMOKE else 100):
        result, moves, illegal = play_against_random(model, seed)
        played.append({"model": name, "result": result, "half-moves": len(moves),
                       "illegal tries": illegal, "game": moves})
played = pd.DataFrame(played)
outcomes = pd.crosstab(played["model"], played["result"])
outcomes["illegal tries per game"] = played.groupby("model")["illegal tries"].mean()
table(outcomes.reset_index())
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1-0</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1/2-1/2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">forfeit</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">unfinished</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">illegal tries per game</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Karvonen&#x27;s, 72 hours</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, 25 minutes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.95</td></tr></tbody></table></div>

Здесь трещина превращается в пропасть. Модель Карвонена ставит случайному сопернику мат в 74 партиях из 100 и ещё 18 сводит вничью. Нашей примерно в половине партий засчитано поражение за пять невозможных ходов подряд, а большинство остальных перерастает её контекст раньше, чем кто-нибудь победит.

Виноват, скорее всего, соперник. Случайный игрок строит позиции, до каких человек с рейтингом 1800 дела бы не довёл: фигуры висят, король разгуливает по доске. Ничего похожего наша модель никогда не видела, и своими 89,5 % на человеческих позициях она во многом обязана привычкам людей.

Модель Карвонена прочла 61 млрд символов, и этого хватило, чтобы не терять ориентиров, когда партия выходит за край карты. Непривычные партии сбивали и gpt-3.5-turbo-instruct. Позиция может быть та же самая, но если к ней привела неправдоподобная цепочка ходов, заметил Карлини, «она играет вдвое хуже!»

Вот самая короткая из всех побед и позиция, на которой она закончилась:

```python
# White in capitals, Black in small letters; class 0 is an empty square
PIECES = "PNBRQKpnbrqk"


def board_classes(board):
    classes = np.zeros(64, dtype=np.int64)  # square 0 is a1, 7 is h1, 63 is h8
    for square, piece in board.piece_map().items():
        classes[square] = 1 + PIECES.index(piece.symbol())
    return classes


def draw_board(ax, classes, title, truth=None):
    for square in range(64):
        file, rank = square % 8, square // 8
        light = (file + rank) % 2 == 1
        color = COLORS["card"] if light else COLORS["grid"]
        ax.add_patch(plt.Rectangle((file, rank), 1, 1, color=color))
        if truth is not None and classes[square] != truth[square]:
            ax.add_patch(plt.Rectangle((file + 0.04, rank + 0.04), 0.92, 0.92, fill=False,
                                       edgecolor=COLORS["dec"], linewidth=2))
        if classes[square] > 0:
            piece = PIECES[classes[square] - 1]
            ax.text(file + 0.5, rank + 0.47, piece, ha="center", va="center", fontsize=13,
                    weight="bold", family="monospace",
                    color=COLORS["ink"] if piece.isupper() else COLORS["muted"])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks(np.arange(8) + 0.5, list("abcdefgh"))
    ax.set_yticks(np.arange(8) + 0.5, range(1, 9))
    ax.tick_params(length=0)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title(title, fontsize=10)


wins = played[played["result"] == "1-0"]
if len(wins):
    shortest = wins.loc[wins["half-moves"].idxmin()]
    game = shortest["game"]
    print(shortest["model"] + ":", prompt_for(game, len(game), spaced=True).strip())
    board = chess.Board()
    for move in game:
        board.push_san(move)
    fig, ax = plt.subplots(figsize=(3.2, 3.4))
    draw_board(ax, board_classes(board), f"after {len(game)} half-moves: checkmate")
    plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Karvonen&#x27;s, 72 hours: 1. e4 f5 2. exf5 a6 3. Qh5+ g6 4. fxg6 Nc6 5. g7#</code></pre>

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-07.png" alt="Самая короткая победа закончилась матом после девяти полуходов. Белые фигуры обозначены заглавными буквами, чёрные строчными. Белая пешка ушла с g6 на g7 и открыла диагональ ферзю на h5, который и ставит мат королю на e8" loading="lazy">

## 11. Где же доска?
{: id="11-where-is-the-board"}

Чаще всего модель ходит по правилам, а можно ли так пойти, зависит от того, где стоит каждая фигура. На входе об этом ничего нет: в тексте перечислены ходы, и клетка упоминается, только когда на неё кто-то пошёл.

Чтобы после двадцати ходов верно написать `Nc6`, модель должна была проследить, где какой конь и какие клетки свободны. Держит ли она где-то доску или обходится какой-нибудь уловкой?

Этим вопросом задавались и до нас. В 2022 году Кеннет Ли с соавторами обучили GPT из 8 слоёв на записях партий в реверси, или «Отелло», весь словарь которых состоит из 60 слов, и спросили, держит ли модель в себе доску <sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., &amp; Wattenberg, M. (2023). Emergent world representations: exploring a sequence model trained on a synthetic task. ICLR 2023.">15</a>]</sup>.

Линейные пробники, о которых чуть ниже, доску не нашли: их ошибка «ни разу не опускается ниже 20 %». Авторы заключили, что доска внутри есть, но хранится нелинейно.

Год спустя Нил Нанда с соавторами обнаружили, что доска всё-таки линейна, надо только верно задать вопрос. На чёрные и белые модель фишки не делит. Клетки она хранит «относительно игрока, чей сейчас ход (МОЯ, ТВОЯ, ПУСТАЯ)», и линейный пробник, которого спросили именно об этом, читает доску с точностью 99,6 % <sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Nanda, N., Lee, A., &amp; Wattenberg, M. (2023). Emergent linear representations in world models of self-supervised sequence models. BlackboxNLP 2023.">16</a>]</sup>.

Затем Адам Карвонен проделал то же с шахматами, на модели вроде нашей, которую 72 часа обучали на 16 млн партий с Lichess, и в варианте на 8 слоёв прочёл доску с точностью 99,1 % <sup class="cite">[<a href="#ref-14" id="cite-17" data-ref="14" aria-label="Источник 14: Karvonen, A. (2024). Emergent world models and latent variable estimation in chess-playing language models. COLM 2024.">14</a>]</sup>. Наша училась 25 минут.

*Линейный пробник* (linear probe) задаёт вопрос самым простым способом. Берём остаточный поток после какого-нибудь слоя в какой-нибудь точке партии, то есть вектор $$h \in \mathbb{R}^{512}$$, и обучаем линейное отображение $$W h + b$$ выбирать для каждой из 64 клеток один из 13 вариантов: на ней пусто, стоит одна из шести белых фигур или одна из шести чёрных.

Если линейное отображение может прочесть доску из потока, значит, она *там есть*, причём в самом простом виде, в каком сеть вообще умеет что-то хранить: как направления в своём пространстве <sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Alain, G., &amp; Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. arXiv:1610.01644.">17</a>]</sup>. Пробник обучают на состояниях замороженной модели, её собственные веса не меняются.

Поток мы читаем на точке после номера каждого хода, когда ходить собираются белые, и берём партии, которых модель при обучении не видела.

В этот момент «мои» — всегда белые, поэтому оба способа размечать доску, по цвету и по хозяину, совпадают. Для контроля такой же пробник приставим к модели того же устройства, которую вообще не обучали. Всё, что он там прочтёт, берётся из самого входа: выучить такая модель ничего не успела.

```python
@torch.no_grad()
def residual_states(model, games):
    features = [[] for _ in range(len(model.blocks) + 1)]
    labels = []
    for game in games:
        board = chess.Board()
        text, dots, boards = ";", [], []
        for i, move in enumerate(moves_of(game)):
            if i % 2 == 0:
                text += f"{i // 2 + 1}."
                if len(text) > CONTEXT:
                    break
                dots.append(len(text) - 1)  # the dot: White is about to move
                boards.append(board_classes(board))
            text += move + " "
            board.push_san(move)
        ids = torch.tensor([[stoi[char] for char in text[:CONTEXT]]], device=device)
        _, states = model(ids, keep_states=True)
        for layer, state in enumerate(states):
            features[layer].append(state[0, dots].float().cpu())
        labels.append(torch.from_numpy(np.stack(boards)))
    return [torch.cat(layer) for layer in features], torch.cat(labels)


def train_probe(features, labels, epochs=12):
    mean, std = features.mean(dim=0), features.std(dim=0) + 1e-5  # standardised features
    x, y = ((features - mean) / std).to(device), labels.to(device)
    probe = nn.Linear(features.shape[1], 64 * 13).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=device).split(1024):
            logits = probe(x[batch]).view(-1, 13)
            loss = F.cross_entropy(logits, y[batch].view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    def read(h):
        logits = probe(((h - mean) / std).to(device)).view(-1, 64, 13)
        return logits.argmax(dim=-1).cpu()
    return read


def probe_scores(read, features, labels):
    with torch.no_grad():
        predicted = read(features)
    correct = predicted == labels
    return {"all squares": correct.float().mean().item(),
            "occupied squares": correct[labels > 0].float().mean().item(),
            "whole board right": correct.all(dim=1).float().mean().item()}


probe_train, probe_test = test_games[:400 if SMOKE else 3000], test_games[3000:3600]
if SMOKE:
    probe_test = test_games[400:480]
torch.manual_seed(SEED)
untrained = GPT(chess_config)
init_like_gpt2(untrained, chess_config["n_layer"])
untrained = untrained.to(device).eval()

MODELS = {"untrained": untrained, "ours, 25 minutes": chess_gpt,
          "Karvonen's, 72 hours": karvonen}
rows, readers, test_features = [], {}, {}
for name, model in MODELS.items():
    train_x, train_y = residual_states(model, probe_train)
    test_x, test_y = residual_states(model, probe_test)
    for layer in range(len(train_x)):
        read = train_probe(train_x[layer], train_y)
        readers[name, layer] = read
        scores = probe_scores(read, test_x[layer], test_y)
        rows.append({"model": name, "layer": layer, **scores})
    test_features[name] = test_x
probes = pd.DataFrame(rows)
print(f"{len(train_y):,} positions to train each probe, {len(test_y):,} to test it")
```

<pre class="tfs-printed" markdown="0"><code>103,308 positions to train each probe, 20,693 to test it</code></pre>

Посмотрим, какую часть доски выдаёт каждый слой на занятых клетках. Пустые не в счёт, угадывать их легко, ведь большая часть доски почти всегда пуста:

```python
fig, ax = plt.subplots(figsize=(6.4, 3.4))
styles = {"untrained": COLORS["line"], "ours, 25 minutes": COLORS["data"],
          "Karvonen's, 72 hours": COLORS["dec"]}
for name, color in styles.items():
    part = probes[probes["model"] == name]
    ax.plot(part["layer"], part["occupied squares"], marker="o", color=color, label=name)
ax.set_xlabel("residual stream after layer (0 = embeddings)")
ax.set_ylabel("probe accuracy, occupied squares")
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right")
plt.show()
best_rows = probes.loc[probes.groupby("model")["occupied squares"].idxmax()]
table(best_rows.set_index("model").loc[list(MODELS)].reset_index(), digits=3)
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-08.png" alt="Точнее всего доска читается после шестого слоя модели Карвонена. Слева направо идут слои, снизу вверх растёт точность пробника на занятых клетках. Необученная модель останавливается на 0,52, наша к восьмому слою доходит до 0,69, а модель Карвонена на шестом достигает 0,97 и дальше немного спускается" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">all squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">occupied squares</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">whole board right</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">untrained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.769</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.523</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.055</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, 25 minutes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.842</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.691</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.113</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Karvonen&#x27;s, 72 hours</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.984</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.972</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.523</td></tr></tbody></table></div>

Нижнюю границу задаёт необученная модель. Около половины занятых клеток можно прочесть в потоке любой сети, потому что вход и сам выдаёт многое: фигура, которой ни разу не ходили, стоит на исходном месте, а последний ход говорит, куда пришла ещё одна.

Модель Карвонена в средних слоях поднимается намного выше этой границы. После слоя 6 пробник верно читает 97,2 % занятых клеток и 98,4 % всех, а в 52 % позиций восстанавливает доску целиком, без единой ошибки. Последние два слоя немного теряют: им уже пора превращать доску в следующий ход.

В статье самого Карвонена вершина нашлась на том же месте: «модель на 8 слоёв достигает наибольшей точности на слое 6».

У нашей модели после 25 минут обучения читается 69 % занятых клеток, и на последнем слое кривая всё ещё ползёт вверх: доска пока строится. Доску ни у одной из двух моделей никто не просил. Она завелась сама, пока модели предсказывали следующий символ в записи партии, и, чтобы её прочесть, хватает одной-единственной матрицы.

А вот что пробники видят в одной позиции из отложенной партии. Рядом с настоящей доской стоят две другие, прочитанные из остаточного потока обученных моделей на том слое, где модель Карвонена держит доску лучше всего. Клетки, в которых пробник ошибся, обведены.

```python
layer = int(best_rows.set_index("model").loc["Karvonen's, 72 hours", "layer"])
index = len(test_y) // 2
truth = test_y[index].numpy()
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
draw_board(axes[0], truth, "the real board")
for ax, name in zip(axes[1:], ["ours, 25 minutes", "Karvonen's, 72 hours"]):
    features = test_features[name][layer][index:index + 1]
    board_read = readers[name, layer](features)[0].numpy()
    draw_board(ax, board_read, f"{name}, layer {layer}", truth)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/04/ru/output-09.png" alt="Пробник нашей модели ошибся только в одной пешке. Слева настоящая доска, посередине доска из нашей модели, справа доска из модели Карвонена, обе прочитаны после слоя 6. На средней обведены a4 и a2: пешка стоит на a4, а пробник находит её на a2" loading="lazy">

Из модели Карвонена эта позиция читается без единой ошибки. Из нашей читается всё, кроме одной пешки, и ошибка эта красноречива: пешка давным-давно ушла с a2 на a4, а пробник по-прежнему видит её на a2, где она стояла в начале партии.

Модель, которая научилась следить за доской лишь наполовину, в остальном полагается на то, как доски обычно выглядят.

## 12. Чем GPT занят сегодня
{: id="12-where-gpt-is-the-right-tool-today"}

Сама GPT-2 ушла на покой со всех должностей, кроме двух. Во-первых, она служит лабораторной мышью у тех, кто изучает, что творится внутри моделей. Она открытая, запустится где угодно и исследована так подробно, что новые методы обычно сначала показывают на ней, как было и с логит-линзой.

Во-вторых, это образцовый декодер, который собирают заново, чтобы понять, как он работает, и вы только что так и сделали. А чтобы писать, отвечать на вопросы и выполнять инструкции, возьмите новую открытую модель. Что в новых моделях изменилось, расскажет урок 6.

Зато само устройство из одного декодера теперь повсюду. Так сделаны все чат-модели, а ещё модели, которые пишут код или читают белки, музыку и клики как последовательности токенов.

Почему это устройство так разошлось, видно по шахматной модели. Дайте GPT последовательность символов, в которой есть закономерности, и он выучит их, просто предсказывая следующий токен. В нашем случае это правила и доска, хотя никто ему ничего не объяснял. По той же модели виден и предел.

Предсказывать следующий ход игроков с рейтингом 1800 и хорошо играть — совсем не одно и то же. У Карлини gpt-3.5-turbo-instruct на один из худших дебютов в шахматах ответила тем же дебютом.

<blockquote class="pull" markdown="1">
Важно, однако, помнить, что эта модель не пытается выиграть. Она старается, чтобы текст PGN, который ей дали, выглядел как можно правдоподобнее.

<cite>Николас Карлини, 2023</cite>
</blockquote>

В DeepMind обучили трансформер на 270 млн параметров, но вместо ходов людей дали ему оценки позиций от шахматного движка Stockfish. Без всякого перебора вариантов он набрал в блице против людей на Lichess рейтинг 2895 <sup class="cite">[<a href="#ref-2" id="cite-19" data-ref="2" aria-label="Источник 2: Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., &amp; Genewein, T. (2024). Amortized planning with large-scale transformers: a case study on chess. NeurIPS 2024.">2</a>]</sup>.

В августе 2025 года Kaggle и Google DeepMind устроили шахматный турнир передовых языковых моделей. В финале o3 обыграла Grok 4 со счётом 4:0, а организаторы написали, что движки вроде Stockfish «без всяких сомнений победили бы любую из передовых моделей» <sup class="cite">[<a href="#ref-18" id="cite-20" data-ref="18" aria-label="Источник 18: Google, 2025. blog.google.">18</a>]</sup>. Языковая модель играет в ту игру, в которую играют её данные.

Вот паспорт GPT-2 и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/passport-light.png" width="760" alt="Всё главное о GPT-2 умещается на одной карточке. Опубликована в феврале 2019 года, OpenAI, полная модель вышла в ноябре 2019 года. Декодер. Предобучение: предсказание следующего токена на WebText, 40 ГБ веб-страниц. Внимание каузальное, в самой маленькой модели по 12 голов на слой. Позиции выученные, до 1024 токенов. LayerNorm перед каждым подслоем и ещё одна в конце. Активация GELU, приближение через tanh. Словарь: байтовый BPE, 50 257 токенов, матрица на выходе та же, что на входе. Размеры 124 млн, 355 млн, 774 млн и 1,5 млрд параметров. Хороша для исследований интерпретируемости, учёбы и как малая модель для сравнения, не годится для фактов, инструкций и длинных текстов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/passport-dark.png" width="760" alt="Всё главное о GPT-2 умещается на одной карточке. Опубликована в феврале 2019 года, OpenAI, полная модель вышла в ноябре 2019 года. Декодер. Предобучение: предсказание следующего токена на WebText, 40 ГБ веб-страниц. Внимание каузальное, в самой маленькой модели по 12 голов на слой. Позиции выученные, до 1024 токенов. LayerNorm перед каждым подслоем и ещё одна в конце. Активация GELU, приближение через tanh. Словарь: байтовый BPE, 50 257 токенов, матрица на выходе та же, что на входе. Размеры 124 млн, 355 млн, 774 млн и 1,5 млрд параметров. Хороша для исследований интерпретируемости, учёбы и как малая модель для сравнения, не годится для фактов, инструкций и длинных текстов" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/04/ru/family-light.png" width="760" alt="На семейном древе выделен GPT, герой этого урока. Энкодеры из первых трёх уроков, BERT, его потомки и поиск, пройдены; впереди современные LLM и другие декодеры, энкодер в паре с декодером и модели, которые работают не только с текстом" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/04/ru/family-dark.png" width="760" alt="На семейном древе выделен GPT, герой этого урока. Энкодеры из первых трёх уроков, BERT, его потомки и поиск, пройдены; впереди современные LLM и другие декодеры, энкодер в паре с декодером и модели, которые работают не только с текстом" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Carlini, N. (2023). [Playing chess with large language models](https://nicholas.carlini.com/writing/2023/chess-llm.html). <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., & Genewein, T. (2024). [Amortized planning with large-scale transformers: a case study on chess](https://arxiv.org/abs/2402.04494). *NeurIPS 2024*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Dynomight (2024). [Something weird is happening with LLMs and chess](https://dynomight.net/chess/). <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Burns, C., Izmailov, P., Kirchner, J. H., Baker, B., Gao, L., Aschenbrenner, L., Chen, Y., Ecoffet, A., Joglekar, M., Leike, J., Sutskever, I., & Wu, J. (2023). [Weak-to-strong generalization: eliciting strong capabilities with weak supervision](https://arxiv.org/abs/2312.09390). arXiv:2312.09390. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} OpenAI, 2019. [openai.com](https://openai.com/index/better-language-models/). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Brown, T. B., Mann, B., Ryder, N., Subbiah, M., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). *NeurIPS 2020*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). [On layer normalization in the Transformer architecture](https://arxiv.org/abs/2002.04745). *ICML 2020*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Press, O., & Wolf, L. (2017). [Using the output embedding to improve language models](https://arxiv.org/abs/1608.05859). *EACL 2017*. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., & Steinhardt, J. (2023). [Eliciting latent predictions from transformers with the tuned lens](https://arxiv.org/abs/2303.08112). arXiv:2303.08112. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Lichess (2026). [Lichess open database](https://database.lichess.org/). CC0. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Karvonen, A. (2024). [Emergent world models and latent variable estimation in chess-playing language models](https://arxiv.org/abs/2403.15498). *COLM 2024*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2023). [Emergent world representations: exploring a sequence model trained on a synthetic task](https://arxiv.org/abs/2210.13382). *ICLR 2023*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Nanda, N., Lee, A., & Wattenberg, M. (2023). [Emergent linear representations in world models of self-supervised sequence models](https://arxiv.org/abs/2309.00941). *BlackboxNLP 2023*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644). arXiv:1610.01644. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Google, 2025. [blog.google](https://blog.google/technology/ai/kaggle-game-arena/). <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Toshniwal, S., Wiseman, S., Livescu, K., & Gimpel, K. (2022). [Chess as a testbed for language model state tracking](https://arxiv.org/abs/2102.13249). *AAAI 2022*.
20. {:#ref-20} Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-03-search/">← Урок 3. Семантический поиск от Sentence-BERT до ColBERT</a> <a href="/blog/2026/transformer-architectures-05-t5/">Урок 5. T5 и BART с нуля и перевод с английского на SQL →</a></p>

{% endraw %}
