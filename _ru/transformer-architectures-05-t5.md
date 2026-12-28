---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-05-t5/
title: "T5 и BART с нуля и перевод с английского на SQL"
date: 2026-05-15 14:00:00
last_updated: 2026-11-08
description: "T5 на PyTorch с весами Google, перекрёстное внимание, относительные позиции, пропуски BART и дообученный T5, чьи запросы SQL проверяет сама база данных"
tags: [transformer-architectures, t5, bart, encoder-decoder, text-to-sql, spider, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/05/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/05/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 5 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-05-t5-bart">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a05_t5.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Переводить вопросы с английского на язык, понятный машине, пробовали ещё в 1961 году. Четверо исследователей из Лаборатории Линкольна при MIT скармливали компьютеру перфокарты с вопросами вроде «Где „Ред Сокс“ играли 7 июля?». Их программа BASEBALL превращала вопрос в список `Place = ? Team = Red Sox Month = July Day = 7`, искала ответ среди результатов бейсбольной Американской лиги за один сезон и печатала его <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Green, B. F., Wolf, A. K., Chomsky, C., &amp; Laughery, K. (1961). Baseball: an automatic question-answerer. Western Joint IRE-AIEE-ACM Computer Conference, 219–224.">1</a>]</sup>.

Бейсболом авторы ограничиваться не собирались: «Руководителю фирмы, военачальнику и учёному нужно задавать компьютеру вопросы на обыкновенном английском языке».

Прошло шестьдесят пять лет, и расспросить базу данных по-английски предлагает теперь множество программ. Успехи все мерили на одном тесте, Spider. В 2018 году лучшая модель писала точь-в-точь верно 12,4 % запросов, а в 2023-м GPT-4 с тщательно составленным промптом получала верный результат в 86,6 % случаев.

Потом вышел Spider 2.0, собранный из настоящих корпоративных баз, где «часто больше 1000 столбцов», и ликование поутихло: o1-preview решила 21,3 % его задач <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Lei, F., Chen, J., Ye, Y., et al. (2025). Spider 2.0: evaluating language models on real-world enterprise text-to-SQL workflows. ICLR 2025.">2</a>]</sup>.

Вопрос по-английски и запрос на SQL написаны на двух разных языках, а для перевода с языка на язык и придумали архитектуру из энкодера и декодера. Самый влиятельный её представитель — T5, модель Google 2019 года, которая свела все задачи к одной: на входе текст, на выходе текст.

Какое-то время энкодеры-декодеры шли первыми и на Spider. В 2021 году T5-3B, декодеру которого не давали нарушать правила SQL, набрал на тестовой части 75,1 %. Потом вперёд вырвались модели из одного декодера, но T5 никуда не делся. Его энкодер превращает ваш промпт в векторы, по которым рисуют Stable Diffusion 3 и FLUX, а в 2025 году Google переделал в энкодер-декодер собственную Gemma.

В этом уроке мы сами напишем T5, загрузим в него веса Google, разберёмся, чем он отличается от BERT и GPT, и за 20 минут на бесплатной видеокарте дообучим его на Spider. А потом выполним все запросы, какие он сочинит, и узнаем, много ли среди них верных.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/hero-light.png" width="760" alt="В T5 входят вопрос и схема базы, а выходит SQL-запрос. Энкодер читает целиком вопрос и схему, то есть перечень таблиц и столбцов. Декодер пишет запрос токен за токеном и через перекрёстное внимание сверяется с выходом энкодера. Готовый запрос выполняют в SQLite, и строки, которые он вернул, сравнивают со строками верного запроса" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/hero-dark.png" width="760" alt="В T5 входят вопрос и схема базы, а выходит SQL-запрос. Энкодер читает целиком вопрос и схему, то есть перечень таблиц и столбцов. Декодер пишет запрос токен за токеном и через перекрёстное внимание сверяется с выходом энкодера. Готовый запрос выполняют в SQLite, и строки, которые он вернул, сравнивают со строками верного запроса" loading="lazy">

**Что мы сделаем**

1. Увидим, как T5 сводит любую задачу к тексту на входе и тексту на выходе, и одними префиксами заставим самый маленький T5 переводить, судить о грамматике и оценивать сходство предложений.
2. Разберём энкодер-декодер на части. Энкодер читает весь вход, декодер пишет, а перекрёстное внимание их соединяет.
3. Напишем T5 на PyTorch со всеми его странностями: нормализация не вычитает среднее, внимание обходится без масштабирования, а позиции умещаются в 32 выученные поправки. Загрузим веса Google и сверимся с Hugging Face.
4. Посмотрим, что T5 усвоил о расстояниях между словами, и подглядим, как декодер при переводе отыскивает слова исходного предложения.
5. Испортим текст так, как его портили при предобучении T5 и BART, и попросим обе модели его починить.
6. Научим T5 писать SQL для баз данных, которых он никогда не видел, проверим каждый запрос на деле и поручим SQLite выбирать лучшую из нескольких попыток.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает t5-small и t5-base (1,1 ГБ), BART (560 МБ) и базы данных Spider (200 МБ), а потом 20 минут будет дообучать T5. На T4 всё вместе занимает около 45 минут.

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
import json
import math
import random
import re
import sqlite3
import time
import zipfile
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib.colors import LinearSegmentedColormap
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer
# the reference implementations, for the checks
from transformers import BartForConditionalGeneration, T5ForConditionalGeneration

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson fine-tunes a model for 20 minutes: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Текст на входе, текст на выходе
{: id="1-every-task-as-text"}

В октябре 2019 года команда Google выложила исследование на 67 страницах, и держалось оно на одной мысли: «Любую задачу, за какую мы берёмся, будь то перевод, ответы на вопросы или классификация, мы решаем так: подаём модели на вход текст и учим её порождать в ответ нужный текст» <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., &amp; Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140), 1–67.">3</a>]</sup>. Модель назвали Text-to-Text Transfer Transformer. В названии пять слов на T, отсюда и T5.

Какую задачу решать, модель узнаёт из префикса, написанного обычными словами. `translate English to German:` велит перевести с английского на немецкий, `cola sentence:` требует проверить грамматику. Класс модель тоже называет словом: *acceptable* («приемлемо») или *not acceptable* («неприемлемо»). Текстом стала даже регрессия, хотя её дело — предсказывать числа.

Возьмём задачу STS-B, где нужно оценить по шкале до 5, насколько похожи два предложения. Авторы T5 округлили оценки с шагом 0,2 и записали их строками вроде «3.8», после чего регрессия обернулась «задачей классификации с 21 классом».

Статью помнят за её метод не меньше, чем за саму мысль. Авторы поставили в одинаковые условия почти всё, о чём спорили в 2019 году: архитектуры, задачи для предобучения, наборы данных, обучение многим задачам сразу, размер модели. А набор данных, собранный ради этих опытов, и сам стал стандартом.

Зовут его C4, Colossal Clean Crawled Corpus. Это около 750 ГБ английского текста, вырезанного из архива интернета Common Crawl за один месяц, апрель 2019 года. Правила отбора были топорными. Строку оставляли, если она кончалась точкой или похожим знаком. Страницу выбрасывали, если в ней набиралось меньше трёх предложений, если на ней попадалось любое слово из «Списка грязных, неприличных, непристойных и прочих нехороших слов» или «lorem ipsum» и, наконец, если на ней стояла хоть одна фигурная скобка: она, объясняют авторы, «встречается во многих языках программирования […], но не в обычном тексте».

Программный код в C4 никого не интересовал, и один из счетов за это придёт в разделе 8.

Первые чекпойнты T5 предобучали на смеси C4 и размеченных задач из статьи, среди которых были перевод и краткий пересказ. Поэтому свои префиксы помнит даже самый маленький T5. Проверим его на пяти промптах с четырьмя разными префиксами. Модель на всех одна, и ни одного слоя под отдельную задачу в ней нет:

```python
T5_SMALL = "google-t5/t5-small"
tokenizer = AutoTokenizer.from_pretrained(T5_SMALL)
reference = T5ForConditionalGeneration.from_pretrained(T5_SMALL).to(device).eval()

prompts = [
    "translate English to German: The guards arrive at the museum at seven in the morning.",
    "translate English to French: The night train to Vienna leaves at eleven.",
    "cola sentence: The guards arrives at the museum at seven.",
    "stsb sentence1: The night train leaves at eleven. "
    "sentence2: At eleven the night train departs.",
    "stsb sentence1: The night train leaves at eleven. "
    "sentence2: The museum opens at nine.",
]
batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    answers = reference.generate(**batch, max_new_tokens=40, num_beams=1, do_sample=False)
answers = tokenizer.batch_decode(answers, skip_special_tokens=True)
table(pd.DataFrame({"prompt": prompts, "answer": answers}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">prompt</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">answer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate English to German: The guards arrive at the museum at seven in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Die Wachen kommen morgens um sieben Uhr im Museum an.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translate English to French: The night train to Vienna leaves at eleven.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Le train de nuit à Vienne quitte à 11 heures.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cola sentence: The guards arrives at the museum at seven.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">acceptable</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">stsb sentence1: The night train leaves at eleven. sentence2: At eleven the night train departs.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">stsb sentence1: The night train leaves at eleven. sentence2: The museum opens at nine.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.0</td></tr></tbody></table></div>

Немецкий перевод верен. Французский понятен, хотя вместо *quitte* там должно стоять *part*, а вместо *à Vienne* лучше сказать *pour Vienne*. Оценки сходства приходят текстом: «5.0» за пересказ той же мысли другими словами и «0.0» за два предложения, у которых нет ничего общего. А в грамматике модель промахнулась.

«The guards arrives at the museum at seven» она сочла приемлемым, хотя глагол там не согласован с подлежащим. Префикс только просит выполнить задачу и не ручается, что модель с ней справится. К тому же перед нами самый маленький T5, всего 60 млн параметров.

## 2. Две стопки слоёв и мост между ними
{: id="2-two-stacks-and-a-bridge"}

BERT из первого урока был энкодером: он читал весь текст сразу, каждый токен смотрел на все остальные, и на выходе получались векторы. GPT из четвёртого урока была декодером: она писала текст по одному токену, и каждый токен видел только своих предшественников.

Трансформер 2017 года был энкодером и декодером сразу, потому что строили его для перевода, где на входе один текст, а на выходе другой. BERT и GPT взяли себе по половине. T5 и BART вернулись к целому.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/encdec-light.png" width="760" alt="Энкодер читает вход один раз, а декодер трудится заново ради каждого токена. Слева энкодер, стопка слоёв с самовниманием в обе стороны и полносвязной сетью; вход он превращает в последовательность векторов H. Справа декодер, и в каждом его слое по три части: каузальное самовнимание по уже написанному, перекрёстное внимание, где запросы приходят из декодера, а ключи и значения из H, и полносвязная сеть" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/encdec-dark.png" width="760" alt="Энкодер читает вход один раз, а декодер трудится заново ради каждого токена. Слева энкодер, стопка слоёв с самовниманием в обе стороны и полносвязной сетью; вход он превращает в последовательность векторов H. Справа декодер, и в каждом его слое по три части: каузальное самовнимание по уже написанному, перекрёстное внимание, где запросы приходят из декодера, а ключи и значения из H, и полносвязная сеть" loading="lazy">

Энкодер один раз превращает $$S$$ входных токенов в матрицу $$H \in \mathbb{R}^{S \times d}$$. А в каждом слое декодера есть часть, какой не было ни у BERT, ни у GPT: *перекрёстное внимание* (cross-attention). Устроено оно как обычное, только запросы берёт из потока самого декодера $$Y \in \mathbb{R}^{T \times d}$$, а ключи и значения — с выхода энкодера:

$$\begin{aligned} &\text{CrossAttention}(Y, H) \\ &\quad = \text{softmax}\!\left(\frac{(Y W_Q)(H W_K)^\top}{\sqrt{d_k}}
\right) H W_V. \end{aligned}$$

Матрица оценок имеет размер $$T \times S$$: каждая из $$T$$ позиций, которые пишет декодер, смотрит на все $$S$$ позиций входа. Маска не нужна, потому что вход готов целиком ещё до первого написанного слова. Самовнимание в декодере остаётся каузальным, как в GPT.

Отсюда два следствия, и оба нам ещё понадобятся. Во-первых, вход читается с полным контекстом в обе стороны, как у BERT, и читается однажды: чтобы написать $$T$$ токенов, энкодер запускают один раз, а декодер $$T$$ раз. Во-вторых, параметры поделены между двумя стопками. В t5-small 6 слоёв энкодера и 6 слоёв декодера, поэтому каждый написанный токен проходит лишь через половину модели.

## 3. T5 на PyTorch
{: id="3-t5-in-pytorch"}

Слой T5 выглядит знакомо: как в GPT-2, перед каждой частью стоит нормализация (pre-norm), а в обход каждой части идёт остаточная связь. Отличий четыре, и на каждое авторы T5 пошли сознательно.

**Нормализация без среднего.** LayerNorm вычитает из вектора среднее, делит его на стандартное отклонение, а потом растягивает и сдвигает. T5 довольствуется одним масштабом:

$$\text{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}.$$

Здесь $$g$$ — выученный вектор масштабов, а $$\varepsilon = 10^{-6}$$ бережёт от деления на ноль. Среднее не вычитается, смещение не прибавляется.

У этой идеи есть собственное имя, RMSNorm, и собственная статья <sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Zhang, B., &amp; Sennrich, R. (2019). Root mean square layer normalization. NeurIPS 2019.">4</a>]</sup>. По мнению её авторов, LayerNorm работает благодаря изменению масштаба, а центрирование тут ни при чём. Судя по тому, что такая нормализация стоит в Llama, в Qwen и почти в каждой модели, вышедшей с тех пор, им поверили. В PyTorch она уже встроена, так что проверить себя легко:

```python
class Norm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x.float() * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(self.weight.dtype)


x = torch.randn(2, 5, 8)
mine, builtin = Norm(8, 1e-6), nn.RMSNorm(8, eps=1e-6)
print("largest difference from nn.RMSNorm:", (mine(x) - builtin(x)).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference from nn.RMSNorm: 0.0</code></pre>

**Внимание без $$\sqrt{d_k}$$.** Обычно оценки внимания делят на $$\sqrt{d_k}$$. T5 этого не делает и ничего не теряет. Матрицу запросов Google при инициализации заполняет числами, у которых стандартное отклонение в $$\sqrt{d_k}$$ раз меньше, чем у матрицы ключей. В начале обучения это даёт тот же эффект, а дальше веса подстраиваются сами.

При пересадке весов о делении тоже надо забыть, иначе каждая оценка выйдет в восемь раз меньше, чем нужно.

**Позиции как поправка к оценке.** Эмбеддингов позиций в T5 нет вовсе. Вместо них каждая голова внимания прибавляет к каждой оценке выученную поправку (bias), и зависит эта поправка только от того, на каком расстоянии от запроса стоит ключ:

$$s_{ij} = q_i \cdot k_j + b_h\big(\text{bucket}(j - i)\big).$$

Расстояния разложены по 32 корзинам (buckets). Энкодер смотрит в обе стороны, поэтому половина корзин отведена у него ключам слева, а половина ключам справа.

В каждой половине первым 8 расстояниям достаётся по собственной корзине. Остальные, до 128, теснятся в 8 оставшихся, поделённых по логарифмической шкале, а всё, что ещё дальше, падает в последнюю.

Поэтому о близких словах модель точно знает, где они стоят, а о дальних лишь то, что они где-то «далеко». Декодер смотрит только назад, и все 32 корзины достаются у него расстояниям влево.

Запишем это для энкодера. Пусть $$n = \lvert j - i \rvert$$ — расстояние между ключом и запросом. Тогда номер корзины внутри одной половины равен

$$b(n) = \begin{cases} n, & n < 8, \\ \min\big(15,\; f(n)\big), & n \ge 8, \end{cases}$$

где

$$f(n) = 8 + \left\lfloor 8 \cdot \dfrac{\ln(n/8)}{\ln(128/8)} \right\rfloor,$$

а ключи справа от запроса получают номер $$b(n) + 16$$. Из-за логарифма каждая следующая из восьми дальних корзин примерно в 1,4 раза шире предыдущей: в первую попадают расстояния с 8 по 11, во вторую с 12 по 15, в третью с 16 по 22, а последняя начинается с 91 и забирает всё остальное.

Декодер живёт по тому же правилу, только точных расстояний у него 16 и дальних корзин тоже 16. Номер дальней корзины равен $$16 + \lfloor 16 \cdot \ln(n/16) / \ln(128/16) \rfloor$$, но не больше 31.

```python
def position_bucket(relative, bidirectional, buckets=32, max_distance=128):
    bucket = torch.zeros_like(relative)
    if bidirectional:
        buckets = buckets // 2
        # keys to the right of the query get the upper half of the buckets
        bucket = bucket + (relative > 0).long() * buckets
        distance = relative.abs()
    else:
        distance = (-relative).clamp(min=0)  # the decoder only looks back
    exact = buckets // 2
    log_distance = torch.log(distance.clamp(min=1).float() / exact)
    scaled = log_distance / math.log(max_distance / exact)
    far = exact + (scaled * (buckets - exact)).long()
    far = far.clamp(max=buckets - 1)
    return bucket + torch.where(distance < exact, distance, far)


relative = torch.tensor([-300, -128, -64, -20, -9, -8, -7, -1,
                         0, 1, 7, 8, 20, 64, 128, 300])
table(pd.DataFrame({"key minus query": relative.tolist(),
                    "encoder bucket": position_bucket(relative, True).tolist(),
                    "decoder bucket": position_bucket(relative, False).tolist()}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">key minus query</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">encoder bucket</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">decoder bucket</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

Расстояния 1 и 7 энкодер различает, а 64 и 90 для него уже одно и то же: они лежат в одной корзине. Любой ключ справа от запроса декодер складывает в корзину 0, к самому запросу, но беды в этом нет, потому что каузальная маска такие ключи всё равно прячет. Вот вся карта для расстояний до 150 в обе стороны:

```python
distances = torch.arange(-150, 151)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.step(distances, position_bucket(distances, True), where="mid", color=COLORS["enc"],
        label="encoder: both directions")
ax.step(distances, position_bucket(distances, False), where="mid", color=COLORS["dec"],
        label="decoder: only back")
ax.axvspan(-7.5, 7.5, color=COLORS["grid"], zorder=0)
ax.text(0, 33.5, "one bucket per distance", ha="center", color=COLORS["muted"], fontsize=9)
ax.set_xlabel("key position minus query position")
ax.set_ylabel("bucket")
ax.set_ylim(-1, 36)
ax.legend(loc="lower right", frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-01.png" alt="Ближним расстояниям достаётся по отдельной корзине, а дальние живут в тесноте. Слева направо идёт позиция ключа минус позиция запроса, снизу вверх растёт номер корзины. Энкодер (бирюзовая линия) раскладывает расстояния в обе стороны, декодер (малиновая) только назад, а всё, что стоит впереди, складывает в корзину 0" loading="lazy">

Таблица поправок, где строк 32, по числу корзин, а столбцов столько, сколько голов, хранится в первом слое энкодера и в первом слое декодера. Остальные слои пользуются ею же, поэтому модель из шести слоёв тратит на позиции всего $$2 \times 32 \times 8 = 512$$ чисел. У GPT-2 на эмбеддинги позиций ушло 786 432.

**Выходной слой.** Чтобы оценить все токены словаря, декодер T5 берёт матрицу входных эмбеддингов (у входа и выхода она общая, как в GPT-2), но сначала умножает скрытое состояние на $$d^{-1/2}$$.

Код Google на Mesh TensorFlow делает так всякий раз, когда входные и выходные эмбеддинги общие, а код Hugging Face послушно за ним повторяет. Забудьте об этом множителе, и все логиты t5-small окажутся в $$\sqrt{512} \approx 23$$ раза больше, чем нужно.

У слоя внимания ниже есть необязательный аргумент `source`. Без него получается самовнимание, а с ним ключи и значения приходят из энкодера, и внимание становится перекрёстным.

Второй необязательный аргумент, `cache`, хранит KV-кэш из четвёртого урока, но с одним дополнением. В перекрёстном внимании ключи и значения приходят из энкодера, а его выход, пока декодер пишет, не меняется, поэтому вычислить их достаточно один раз на весь ответ. Ещё слой умеет отдавать веса внимания: они понадобятся для картинок раздела 5.

```python
class Attention(nn.Module):
    def __init__(self, config, relative=False, bidirectional=True):
        super().__init__()
        d = config["d_model"]
        self.heads, self.head_dim = config["num_heads"], config["d_kv"]
        inner = self.heads * self.head_dim
        self.q = nn.Linear(d, inner, bias=False)
        self.k = nn.Linear(d, inner, bias=False)
        self.v = nn.Linear(d, inner, bias=False)
        self.o = nn.Linear(inner, d, bias=False)
        self.buckets = config["relative_attention_num_buckets"]
        self.bidirectional = bidirectional
        if relative:  # only the first layer has the table; the others reuse its biases
            self.relative_bias = nn.Embedding(self.buckets, self.heads)

    def position_bias(self, queries, keys):
        relative = keys[None, :] - queries[:, None]
        buckets = position_bucket(relative, self.bidirectional, self.buckets)
        return self.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)  # 1, heads, q, k

    def split(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, source=None, bias=None, cache=None, keep_weights=False):
        q = self.split(self.q(x))
        if source is not None and cache is not None and "k" in cache:
            # cross-attention: the encoder's keys and values never change
            k, v = cache["k"], cache["v"]
        else:
            k = self.split(self.k(x if source is None else source))
            v = self.split(self.v(x if source is None else source))
            if source is None and cache is not None and "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v
        weights = None
        if keep_weights:
            scores = q @ k.transpose(-2, -1) + bias  # no division by the square root of d_k
            weights = scores.float().softmax(dim=-1).to(q.dtype)
            y = weights @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        y = y.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.o(y), weights
```

Полносвязная сеть в первой версии T5 — это две матрицы с ReLU между ними. Смещений в ней нет, как нет их и во всём T5. Dropout понадобится только при обучении, в разделе 8.

```python
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wi = nn.Linear(config["d_model"], config["d_ff"], bias=False)
        self.wo = nn.Linear(config["d_ff"], config["d_model"], bias=False)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, x):
        return self.wo(self.drop(F.relu(self.wi(x))))


class EncoderLayer(nn.Module):
    def __init__(self, config, first):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.norm1, self.attention = Norm(d, eps), Attention(config, relative=first)
        self.norm2, self.ff = Norm(d, eps), FeedForward(config)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, x, bias):
        x = x + self.drop(self.attention(self.norm1(x), bias=bias)[0])
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, config, first):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.norm1 = Norm(d, eps)
        self.attention = Attention(config, relative=first, bidirectional=False)
        self.norm2, self.cross = Norm(d, eps), Attention(config)
        self.norm3, self.ff = Norm(d, eps), FeedForward(config)
        self.drop = nn.Dropout(config["dropout_rate"])

    def forward(self, y, memory, self_bias, cross_bias, cache=None, keep_weights=False):
        own = cache["self"] if cache is not None else None
        other = cache["cross"] if cache is not None else None
        y = y + self.drop(self.attention(self.norm1(y), bias=self_bias, cache=own)[0])
        out, weights = self.cross(self.norm2(y), source=memory, bias=cross_bias,
                                  cache=other, keep_weights=keep_weights)
        y = y + self.drop(out)
        return y + self.drop(self.ff(self.norm3(y))), weights
```

Осталось собрать обе стопки в одну модель. Заполнители на входе энкодера прячет поправка $$-\infty$$ (на деле это самое большое по модулю отрицательное число, какое помещается во float). Её получают ключи всех заполнителей, и в самом энкодере, и в перекрёстном внимании. Декодер прибавляет к своим поправкам на позицию ещё и каузальную маску.

`decode` принимает `past`, число уже написанных токенов. По нему единственный новый токен узнаёт своё место и получает верные поправки на позицию, хотя все предыдущие лежат в кэше.

```python
def padding_bias(mask):
    blocked = torch.finfo(torch.float32).min
    return (1.0 - mask[:, None, None, :].float()) * blocked  # batch, 1, 1, keys


class T5(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["d_model"], config["layer_norm_epsilon"]
        self.d = d
        self.embed = nn.Embedding(config["vocab_size"], d)
        layers = config["num_layers"]
        self.encoder = nn.ModuleList(EncoderLayer(config, i == 0) for i in range(layers))
        self.encoder_norm = Norm(d, eps)
        layers = config.get("num_decoder_layers", config["num_layers"])
        self.decoder = nn.ModuleList(DecoderLayer(config, i == 0) for i in range(layers))
        self.decoder_norm = Norm(d, eps)
        self.drop = nn.Dropout(config["dropout_rate"])

    def encode(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        bias = self.encoder[0].attention.position_bias(positions, positions)
        bias = bias + padding_bias(mask)
        x = self.drop(self.embed(ids))
        for layer in self.encoder:
            x = layer(x, bias)
        return self.drop(self.encoder_norm(x))

    def decode(self, targets, memory, mask, caches=None, past=0, keep_weights=False):
        length = targets.shape[1]
        queries = torch.arange(past, past + length, device=targets.device)
        keys = torch.arange(past + length, device=targets.device)
        self_bias = self.decoder[0].attention.position_bias(queries, keys)
        future = keys[None, :] > queries[:, None]
        self_bias = self_bias.masked_fill(future, torch.finfo(torch.float32).min)
        cross_bias = padding_bias(mask)
        y = self.drop(self.embed(targets))
        cross = []
        for i, layer in enumerate(self.decoder):
            cache = caches[i] if caches is not None else None
            y, weights = layer(y, memory, self_bias, cross_bias, cache, keep_weights)
            cross.append(weights)
        y = self.drop(self.decoder_norm(y))
        logits = (y * self.d ** -0.5) @ self.embed.weight.T  # tied, and rescaled first
        return (logits, cross) if keep_weights else logits
```

## 4. Пересаживаем веса Google
{: id="4-googles-weights-in-our-code"}

Имена в чекпойнте повторяют устройство кода Google, `block.{i}.layer.{j}`, где части слоя пронумерованы. В декодере 0 — самовнимание, 1 — перекрёстное внимание, 2 — полносвязная сеть. Распишем, что куда переносится. Если чего-то не хватит или что-то останется лишним, `load_state_dict` откажется работать.

```python
def transplant(model, state):
    mine = {"embed.weight": state["shared.weight"],
            "encoder_norm.weight": state["encoder.final_layer_norm.weight"],
            "decoder_norm.weight": state["decoder.final_layer_norm.weight"]}
    for i in range(len(model.encoder)):
        old, new = f"encoder.block.{i}.layer.", f"encoder.{i}."
        for name in "qkvo":
            weight = state[old + f"0.SelfAttention.{name}.weight"]
            mine[new + f"attention.{name}.weight"] = weight
        mine[new + "norm1.weight"] = state[old + "0.layer_norm.weight"]
        mine[new + "ff.wi.weight"] = state[old + "1.DenseReluDense.wi.weight"]
        mine[new + "ff.wo.weight"] = state[old + "1.DenseReluDense.wo.weight"]
        mine[new + "norm2.weight"] = state[old + "1.layer_norm.weight"]
    for i in range(len(model.decoder)):
        old, new = f"decoder.block.{i}.layer.", f"decoder.{i}."
        for name in "qkvo":
            weight = state[old + f"0.SelfAttention.{name}.weight"]
            mine[new + f"attention.{name}.weight"] = weight
            weight = state[old + f"1.EncDecAttention.{name}.weight"]
            mine[new + f"cross.{name}.weight"] = weight
        for part in range(3):
            mine[new + f"norm{part + 1}.weight"] = state[old + f"{part}.layer_norm.weight"]
        mine[new + "ff.wi.weight"] = state[old + "2.DenseReluDense.wi.weight"]
        mine[new + "ff.wo.weight"] = state[old + "2.DenseReluDense.wo.weight"]
    for side in ["encoder", "decoder"]:
        key = f"{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
        mine[f"{side}.0.attention.relative_bias.weight"] = state[key]
    model.load_state_dict(mine)
    return model


def load_t5(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    state = load_file(hf_hub_download(repo, "model.safetensors"))
    return transplant(T5(config), state), config


t5, t5_config = load_t5(T5_SMALL)
t5 = t5.to(device).eval()
print(f"t5-small: {sum(p.numel() for p in t5.parameters()) / 1e6:.1f} million parameters")
```

<pre class="tfs-printed" markdown="0"><code>t5-small: 60.5 million parameters</code></pre>

Проверим, прижились ли веса. Дадим обеим моделям один и тот же вход и один и тот же готовый ответ, который декодер читает вместо собственных догадок (teacher forcing), и сравним сразу все позиции. Первым на вход декодера идёт токен-заполнитель, который у T5 обозначает ещё и начало ответа.

```python
batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
written = tokenizer(answers, return_tensors="pt", padding=True).input_ids.to(device)
# the padding token is also T5's start token
start = torch.zeros(len(prompts), 1, dtype=torch.long, device=device)
decoder_input = torch.cat([start, written[:, :-1]], dim=1)
with torch.no_grad():
    ours = t5.decode(decoder_input, t5.encode(batch.input_ids, batch.attention_mask),
                     batch.attention_mask)
    theirs = reference(**batch, decoder_input_ids=decoder_input).logits
print("largest difference in logits:", (ours - theirs).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference in logits: 3.814697265625e-05</code></pre>

Генерация повторяет цикл из четвёртого урока, только впереди стоит энкодер. Вход кодируем один раз, декодер запускаем с токена-заполнителя, а потом раз за разом возвращаем ему самый вероятный токен, пока в каждой строке батча не появится токен конца текста `</s>`.

```python
@torch.no_grad()
def generate(model, ids, mask, max_new_tokens=64, eos=1, pad=0, temperature=0.0,
             generator=None):
    memory = model.encode(ids, mask)
    caches = [{"self": {}, "cross": {}} for _ in model.decoder]
    token = torch.full((ids.shape[0], 1), pad, device=ids.device)
    written = []
    done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    for step in range(max_new_tokens):
        logits = model.decode(token, memory, mask, caches, past=step)[:, -1].float()
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)  # greedy
        else:
            probs = (logits / temperature).softmax(dim=-1)
            token = torch.multinomial(probs, 1, generator=generator)
        token = token.masked_fill(done[:, None], pad)  # finished rows write padding
        written.append(token)
        done = done | (token[:, 0] == eos)
        if done.all():
            break
    return torch.cat(written, dim=1)


ours = tokenizer.batch_decode(generate(t5, batch.input_ids, batch.attention_mask),
                              skip_special_tokens=True)
print("our generation matches Hugging Face's:", ours == answers)
for text in ours[:2]:
    print(" ", text)
```

<pre class="tfs-printed" markdown="0"><code>our generation matches Hugging Face&#x27;s: True
  Die Wachen kommen morgens um sieben Uhr im Museum an.
  Le train de nuit à Vienne quitte à 11 heures.</code></pre>

## 5. Что T5 знает о порядке слов и куда смотрит декодер
{: id="5-what-the-positions-learned-and-where-the-decoder-looks"}

Всё, что T5 знает о порядке слов, умещается в 32 поправки на каждую голову. Это так мало, что хватит одной картинки.

Каждая её строка отдана одной из восьми голов энкодера t5-small, каждый столбец — расстоянию от запроса, от 20 токенов слева до 20 справа. Цвет говорит, какую поправку голова прибавляет к оценке ключа на таком расстоянии.

```python
def bias_by_distance(attention, distances):
    zero = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        bias = attention.position_bias(zero, distances.to(device))
    return bias[0, :, 0].cpu()  # heads, distances


distances = torch.arange(-20, 21)
encoder_bias = bias_by_distance(t5.encoder[0].attention, distances)
limit = encoder_bias.abs().max().item()
# negative biases in teal, positive in rose, zero white
ends = [COLORS["enc"], COLORS["card"], COLORS["dec"]]
diverging = LinearSegmentedColormap.from_list("bias", ends)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
image = ax.imshow(encoder_bias, cmap=diverging, vmin=-limit, vmax=limit, aspect="auto")
ax.set_xticks(range(0, 41, 5), [str(d) for d in range(-20, 21, 5)])
ax.set_yticks(range(8), [f"head {h}" for h in range(8)])
ax.set_xlabel("key position minus query position")
ax.grid(False)
fig.colorbar(image, ax=ax, label="bias added to the score")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-02.png" alt="Головы поделили между собой стороны и расстояния. Слева направо идёт позиция ключа минус позиция запроса, от −20 до 20, сверху вниз головы с 0 по 7. Малиновые поправки притягивают внимание, бирюзовые отталкивают. Голова 2 избегает собственной позиции запроса, а голове 3 расстояние почти безразлично" loading="lazy">

Головы явно поделили обязанности. Одни предпочитают левую сторону, другие правую. У одной поправка резко подскакивает на токене прямо перед запросом, у другой на токене сразу после него. Есть голова, которая шарахается от позиции самого запроса и читает кого угодно, только не себя. И есть такая, которой расстояние почти безразлично: она выбирает по содержанию.

Кроме этих 32 чисел на голову, модели о порядке слов не сообщают ничего, и всё-таки она понимает, где лево, где право и кто живёт по соседству. Дальше десятка токенов поправки почти не меняются: корзины там широкие, и далеко значит просто далеко.

Энкодер и декодер встречаются в перекрёстном внимании, и эту встречу можно подсмотреть. Ещё раз переведём нашей моделью предложение из раздела 1, сохраним веса перекрёстного внимания из каждого слоя декодера и усредним восемь голов одного слоя. Каждая строка рисунка соответствует немецкому токену, который пишет модель, каждый столбец — английскому токену на входе.

```python
source = tokenizer([prompts[0]], return_tensors="pt").to(device)
german = generate(t5, source.input_ids, source.attention_mask)
start = torch.zeros(1, 1, dtype=torch.long, device=device)
decoder_input = torch.cat([start, german[:, :-1]], dim=1)
with torch.no_grad():
    memory = t5.encode(source.input_ids, source.attention_mask)
    _, cross = t5.decode(decoder_input, memory, source.attention_mask, keep_weights=True)
# SentencePiece marks a word's start with "▁"; we show it as a space
def readable(ids):
    return [t.replace("▁", " ") for t in tokenizer.convert_ids_to_tokens(ids)]


source_tokens, german_tokens = readable(source.input_ids[0]), readable(german[0])
LAYER = 4
weights = cross[LAYER][0].mean(dim=0).cpu()  # rows: German tokens, columns: English tokens
heatmap(weights, rows=german_tokens, cols=source_tokens, cell=0.3)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/output-03.png" alt="Тёмные клетки связывают немецкие токены с их английскими источниками. Сверху вниз идут токены перевода, слева направо токены входа вместе с префиксом задачи; чем темнее клетка, тем сильнее внимание. Wach смотрит на guard, kommen на arrive, sieben на seven, Museum на museum, а заметная доля внимания уходит на to и двоеточие" loading="lazy">

Большинство немецких токенов находит свой английский источник: *Wach* смотрит на *guard*, *kommen* на *arrive*, *sieben* на *seven*, *Museum* на *museum*. Приставку глагола *ankommen* («прибывать») немецкий язык уносит в самый конец предложения, и последнее слово, *an*, честно оглядывается на *arrive*. Никто не показывал модели, какое слово какому соответствует. Она дошла до этого сама, потому что иначе не перевести.

Впрочем, почти в каждой строке изрядная доля внимания достаётся префиксу задачи, токену *to* и двоеточию. Голове, которой нечего прочесть с пользой, надо куда-то девать свой вес, и она отдаёт его токену без содержания. Та же привычка порождает стоки внимания, до которых мы доберёмся в девятом уроке.

## 6. Как T5 и BART учатся чинить текст
{: id="6-pre-training-by-repair-t5-and-bart"}

Энкодеру-декодеру нужна задача, в которой есть вход и выход, а в сыром тексте нет ни того ни другого. T5 и BART выкручиваются одинаково: портят текст, отдают испорченный энкодеру и учат декодер исправлять порчу. Но портит каждый по-своему.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/objectives-light.png" width="760" alt="T5 восстанавливает только вырезанное, а BART переписывает заново всё предложение. T5 ставит на место отрезков токены-заглушки extra_id_0 и extra_id_1, и в ответе у него лишь вырезанные отрезки, каждый после своей заглушки, поэтому ответ короткий. BART ставит на место каждого отрезка один токен mask, под которым может прятаться сколько угодно слов, и в ответе у него исходное предложение целиком" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/objectives-dark.png" width="760" alt="T5 восстанавливает только вырезанное, а BART переписывает заново всё предложение. T5 ставит на место отрезков токены-заглушки extra_id_0 и extra_id_1, и в ответе у него лишь вырезанные отрезки, каждый после своей заглушки, поэтому ответ короткий. BART ставит на место каждого отрезка один токен mask, под которым может прятаться сколько угодно слов, и в ответе у него исходное предложение целиком" loading="lazy">

У T5 это называется *порчей отрезков* (span corruption). Из текста вырезают 15 % токенов, отрезками в среднем по 3, и на место каждого отрезка ставят токен-заглушку (sentinel): `<extra_id_0>`, `<extra_id_1>` и так далее. С декодера спрашивают только вырезанное: каждый отрезок после своей заглушки и ещё одну заглушку в конце.

Ответы выходят короткими, ради этого всё и затевалось: авторы хотели «снизить вычислительную стоимость предобучения». Они перепробовали много вариантов, и подробности порчи мало на что влияли. Важно было другое: «задачи на восстановление текста обошли языковое моделирование».

BART, который Facebook AI опубликовал в том же месяце, устроен так же, но авторы смотрят на него с другой стороны. Для них это «шумоподавляющий автоэнкодер для предобучения моделей, которые превращают последовательность в последовательность». Двунаправленный энкодер вместе с декодером, пишущим слева направо, по их словам, «можно считать обобщением BERT […], GPT […] и других недавних схем предобучения» <sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., &amp; Zettlemoyer, L. (2020). BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. ACL 2020.">5</a>]</sup>.

Лучшим видом порчи у BART оказалось *заполнение пропусков* (text infilling). Длины отрезков берут из распределения Пуассона со средним 3, и каждый отрезок, даже нулевой длины, превращается в один-единственный токен маски. Модели приходится ещё и «предсказывать, сколько токенов в отрезке пропущено».

Большой модели вдобавок перемешивали предложения. Декодер BART пишет заново весь документ, и генератор из него вышел сильный. На XSum, наборе для краткого пересказа, где, по словам авторов, пересказывать надо очень вольно, он обошёл лучшую из прежних моделей «примерно на 3,5 пункта по всем метрикам ROUGE».

Внутри BART остался трансформером 2017 года, только ReLU уступила место GELU из GPT, отчего слои у него ближе к BERT, чем к T5. Эмбеддинги позиций выученные, самое большее на 1024 позиции. LayerNorm, со средним и смещением, стоит после каждой части слоя, смещения есть и в каждом линейном слое. Словарь достался BART от GPT-2 и работает с байтами, поэтому токен в нём найдётся для любого символа, в том числе для `<`. Запомните этот знак: T5 на нём ещё споткнётся.

Ниже мы загрузим bart-base, у которого по 6 слоёв с каждой стороны и ширина 768.

Весь рецепт порчи у T5 умещается в два числа: вырезать 15 % токенов, отрезками в среднем по 3 токена. Места выбирает случай.

Код Google сначала решает, сколько токенов вырезать и на сколько отрезков их разбить. Потом он делит и вырезанные, и оставшиеся токены на столько же кусков случайной длины и чередует одни с другими. Проделаем это с предложением, на котором показывают порчу сами авторы T5:

```python
def random_split(total, parts, rng):
    # a random way to write `total` as a sum of `parts` positive whole numbers
    cuts = sorted(rng.sample(range(1, total), parts - 1))
    edges = [0] + cuts + [total]
    return [edges[i + 1] - edges[i] for i in range(parts)]


def span_corruption(tokens, rng, density=0.15, mean_span=3):
    n = len(tokens)
    dropped = min(max(round(n * density), 1), n - 1)
    spans = max(round(dropped / mean_span), 1)
    dropped_lengths = random_split(dropped, spans, rng)
    kept_lengths = random_split(n - dropped, spans, rng)
    source, target, i = [], [], 0
    for k in range(spans):
        source += tokens[i:i + kept_lengths[k]]
        i += kept_lengths[k]
        sentinel = f"<extra_id_{k}>"
        source.append(sentinel)
        target.append(sentinel)
        target += tokens[i:i + dropped_lengths[k]]
        i += dropped_lengths[k]
    target.append(f"<extra_id_{spans}>")  # the last sentinel says: nothing more
    return source, target


paper_sentence = tokenizer.tokenize("Thank you for inviting me to your party last week.")
paper_sentence = [t.replace("▁", " ") for t in paper_sentence]
source, target = span_corruption(paper_sentence, random.Random(3), density=0.3, mean_span=2)
token_chips([source, target], labels=["encoder reads", "decoder writes"],
            strong=lambda row, col, token: token.startswith("<extra"))
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-04.png" alt="Энкодер читает предложение с дырами, а декодер пишет то, чего в нём не хватает. Токен to заменён на extra_id_0, week и точка на extra_id_1. В ответе декодера за каждой заглушкой стоит то, что она закрыла, а в конце extra_id_2" loading="lazy">

Сколько бы токенов ни пропало в дыре, закрывает её одна заглушка. Декодер по порядку перечисляет всё недостающее, а последней ставит ещё одну заглушку в знак того, что больше ничего не пропало.

При той доле, что принята в T5, предложение из 11 токенов лишилось бы всего двух, поэтому в нашем коде доля удвоена. А в отрывке C4 на 512 токенов настоящий рецепт проделывает дюжины две дыр, и в самых разных местах.

Умеет ли предобученный T5 чинить текст? Попросим его вернуть на место отрезки, вырезанные в примере из статьи, и заодно починить два предложения от нас. Берём t5-base: он понадобится и в разделе 8, а самая маленькая модель заполняет пропуски не так надёжно.

```python
T5_BASE = "google-t5/t5-base"
base_reference = T5ForConditionalGeneration.from_pretrained(T5_BASE).to(device).eval()
damaged = ["Thank you <extra_id_0> me to your party <extra_id_1> week.",
           "The guards <extra_id_0> at the museum at <extra_id_1> in the morning.",
           "The night train to <extra_id_0> leaves at eleven and arrives in <extra_id_1> "
           "the next morning."]
batch = tokenizer(damaged, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    repaired = base_reference.generate(**batch, max_new_tokens=16, num_beams=1,
                                       do_sample=False)
def fill_spans(damaged_text, written):
    # the output is "<extra_id_0> span <extra_id_1> span …"; each span goes back in place
    pieces = re.split(r"<extra_id_\d+>", written.replace("<pad>", "").replace("</s>", ""))
    filled = damaged_text
    for k in range(damaged_text.count("<extra_id_")):
        span = pieces[k + 1].strip() if k + 1 < len(pieces) else "?"
        filled = filled.replace(f"<extra_id_{k}>", f"[{span}]")
    return filled


rows = []
for text, ids in zip(damaged, repaired):
    written = tokenizer.decode(ids, skip_special_tokens=False)
    shown = written.replace("<pad>", "")[:48] + "…"
    rows.append({"damaged": text, "t5-base writes": shown,
                 "the spans put back": fill_spans(text, written)})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">damaged</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">t5-base writes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the spans put back</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you &lt;extra_id_0&gt; me to your party &lt;extra_id_1&gt; week.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; for inviting&lt;extra_id_1&gt; this&lt;extra…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you [for inviting] me to your party [this] week.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards &lt;extra_id_0&gt; at the museum at &lt;extra_id_1&gt; in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; arrive&lt;extra_id_1&gt; 8&lt;extra_id_2&gt; ar…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards [arrive] at the museum at [8] in the morning.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to &lt;extra_id_0&gt; leaves at eleven and arrives in &lt;extra_id_1&gt; the next morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;extra_id_0&gt; London&lt;extra_id_1&gt; London&lt;extra_id_…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to [London] leaves at eleven and arrives in [London] the next morning.</td></tr></tbody></table></div>

t5-base справляется разумно: в предложение из статьи ставит *for inviting* и *this*, охранникам подбирает глагол и время, а поезду город.

Что он пишет на самом деле, видно в среднем столбце. После последнего пропуска он и не думает останавливаться. Ответ при порче отрезков должен заканчиваться ещё одной заглушкой, а эта модель проскакивает её, придумывает новые пропуски и повторяется, поэтому мы читаем ровно столько отрезков, сколько в предложении дыр.

Скорее всего, одинокого короткого предложения с двумя дырами опубликованный t5-base ни разу не видел: учили его на длинных отрывках C4 вперемешку с размеченными задачами.

Вариант BART ближе к маскированной языковой модели BERT и к тому, чем занимался декодер из четвёртого урока. Каждый отрезок, какой бы длины он ни был, превращается в один `<mask>`, а декодер пишет весь текст заново и заодно решает, сколько слов спрятано под каждой маской:

```python
BART = "facebook/bart-base"
bart_tokenizer = AutoTokenizer.from_pretrained(BART)
bart = BartForConditionalGeneration.from_pretrained(BART).to(device).eval()
masked = ["Thank you <mask> me to your party <mask> week.",
          "The guards <mask> at the museum at <mask> in the morning.",
          "The night train to <mask> leaves at eleven and arrives in <mask> "
          "the next morning."]
batch = bart_tokenizer(masked, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    repaired = bart.generate(**batch, max_new_tokens=32, num_beams=1, do_sample=False)
written = bart_tokenizer.batch_decode(repaired, skip_special_tokens=True)
table(pd.DataFrame({"masked": masked, "BART writes": written}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">masked</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">BART writes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you &lt;mask&gt; me to your party &lt;mask&gt; week.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Thank you for inviting me to your party this week.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards &lt;mask&gt; at the museum at &lt;mask&gt; in the morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The guards were at the museum at about 2:30 in the morning.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to &lt;mask&gt; leaves at eleven and arrives in &lt;mask&gt; the next morning.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The night train to the airport leaves at eleven and arrives in New York the next morning.</td></tr></tbody></table></div>

BART возвращает каждое предложение целиком и сам решает, какой длины был пропуск: из одной маски выходит одно слово, из другой два. А ночному поезду он сочиняет целый маршрут: в одиннадцать отправиться в аэропорт, наутро прибыть в Нью-Йорк.

Починка вышла гладкой и правдоподобной, хотя и не обязательно верной. Большего от задачи для предобучения и требовать нельзя: в испорченном тексте ничто не подсказывает, какие слова убрали. На миллионах таких догадок модель узнаёт, на чём держится связный текст, а дообучение потом пускает это знание в дело.

## 7. Вопросы к незнакомым базам
{: id="7-spider-questions-about-databases-the-model-has-never-seen"}

Тест Spider («паук») сплели в Йеле в 2018 году. Одиннадцать студентов потратили «в общей сложности 1 000 человеко-часов» и написали «10 181 вопрос и 5 693 уникальных сложных SQL-запроса к 200 базам данных из 138 разных областей, по нескольку таблиц в каждой» <sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Yu, T., Zhang, R., Yang, K., et al. (2018). Spider: a large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task. EMNLP 2018. Data: yale-lily.github.io/spider, CC BY-SA 4.0.">6</a>]</sup>.

Трудным этот тест сделало разделение данных. Базы из тестовой части в обучающей не встречаются, поэтому модели приходится читать схему, которой она никогда не видела.

Лучшая модель из статьи о Spider написала в точности верно 12,4 % тестовых запросов. В 2021 году T5-3B работал уже в паре с PICARD, декодером, который отвергает любой токен, если с ним запрос станет недопустимым, и вернул верный результат на 75,1 % вопросов тестовой части.

Без PICARD, как заметили его авторы, «12 % SQL-запросов, которые модель T5-3B пишет на валидационной части Spider, заканчиваются ошибкой выполнения» <sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Scholak, T., Schucher, N., &amp; Bahdanau, D. (2021). PICARD: parsing incrementally for constrained auto-regressive decoding from language models. EMNLP 2021.">7</a>]</sup>. В 2023 году GPT-4 с тщательно составленными промптами подняла планку в таблице лидеров до 85,3 %, затем до 86,6 %, а в феврале 2024 года авторы таблицу закрыли.

Базы данных авторы Spider раздают файлами SQLite. Мы берём с Hugging Face копию официального архива, привязанную к одной версии, под той же лицензией CC BY-SA 4.0.

```python
SPIDER = "HAL-9001/spider-databases"
SPIDER_REVISION = "4a01bbac6520cd35b216db9e1724e5e1ada60aa4"
archive = hf_hub_download(SPIDER, "spider_data.zip", repo_type="dataset",
                          revision=SPIDER_REVISION)
with zipfile.ZipFile(archive) as z:
    z.extractall(WORK_DIR)
SPIDER_DIR = WORK_DIR / "spider_data"

with open(SPIDER_DIR / "train_spider.json") as f:
    train_set = json.load(f)
with open(SPIDER_DIR / "dev.json") as f:
    dev_set = json.load(f)
with open(SPIDER_DIR / "tables.json") as f:
    schemas = {db["db_id"]: db for db in json.load(f)}
train_dbs = {e["db_id"] for e in train_set}
dev_dbs = {e["db_id"] for e in dev_set}
print(f"training: {len(train_set):,} questions on {len(train_dbs)} databases")
print(f"development: {len(dev_set):,} questions on {len(dev_dbs)} databases")
print("databases in both:", len(train_dbs & dev_dbs))
```

<pre class="tfs-printed" markdown="0"><code>training: 7,000 questions on 140 databases
development: 1,034 questions on 20 databases
databases in both: 0</code></pre>

Общих баз у двух частей нет ни одной, о чём и сообщает последняя строка. Первый валидационный вопрос обращён к базе `concert_singer`. Вот он сам и таблица, о которой в нём спрашивают:

```python
example = dev_set[0]
print("question:", example["question"])
print("query:   ", example["query"])
database = SPIDER_DIR / "database" / example["db_id"] / (example["db_id"] + ".sqlite")
with sqlite3.connect(database) as connection:
    singers = pd.read_sql_query("SELECT * FROM singer", connection)
table(singers)
```

<pre class="tfs-printed" markdown="0"><code>question: How many singers do we have?
query:    SELECT count(*) FROM singer</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Singer_ID</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Country</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Song_Name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Song_release_year</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Age</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Is_male</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Joe Sharp</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Netherlands</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1992</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">F</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Timbaland</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">United States</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Dangerous</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2008</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Justin Brown</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Hey Oh</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Rose White</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sun</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2003</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">F</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">John Nizinik</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gentleman</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tribal King</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">France</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Love</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">T</td></tr></tbody></table></div>

Модель получает вопрос и схему одной строкой текста. За вопросом идёт имя базы, за ним все таблицы, каждая со своими столбцами, и имена записаны в точности так, как их требует SQL.

И больше ничего: ни строк, ни типов, ни ключей. Вход от этого короче, зато модели приходится по одним именам догадываться, что `Singer_ID` в `singer_in_concert` указывает на `singer`.

```python
def schema_text(db_id, only=None):
    db = schemas[db_id]
    columns = {}
    for table_index, column in db["column_names_original"][1:]:  # the first is "*"
        columns.setdefault(table_index, []).append(column)
    parts = []
    for i, name in enumerate(db["table_names_original"]):
        if only is None or name.lower() in only:
            parts.append(name + " : " + " , ".join(columns.get(i, [])))
    return db_id + " | " + " | ".join(parts)


def model_input(example, only=None):
    return example["question"] + " | " + schema_text(example["db_id"], only)


def model_target(example):
    # Spider's queries have stray spaces and line breaks
    return " ".join(example["query"].split())


print(model_input(example))
print(model_target(example))
lengths = [len(tokenizer(model_input(e)).input_ids) for e in train_set]
print("input tokens: median", int(np.median(lengths)), "longest", max(lengths))
print("training inputs longer than 512 tokens:", sum(n > 512 for n in lengths))
dev_lengths = [len(tokenizer(model_input(e)).input_ids) for e in dev_set]
print("development inputs longer than 512 tokens:", sum(n > 512 for n in dev_lengths))

# a schema cut at 512 tokens would teach the model about tables it was never shown,
# so a long one keeps only the tables its query uses
shortened = 0
for e, n in zip(train_set, lengths):
    e["input"] = model_input(e)
    if n > 512:
        words = set(re.findall(r"[a-z_][a-z0-9_]*", e["query"].lower()))
        e["input"] = model_input(e, only=words)
        shortened += 1
for e in dev_set:
    e["input"] = model_input(e)
lengths = [len(tokenizer(e["input"]).input_ids) for e in train_set]
print("training schemas shortened to the tables of their query:", shortened)
print("training inputs still longer than 512 tokens:", sum(n > 512 for n in lengths))
```

<pre class="tfs-printed" markdown="0"><code>How many singers do we have? | concert_singer | stadium : Stadium_ID , Location , Name , Capacity , Highest , Lowest , Average | singer : Singer_ID , Name , Country , Song_Name , Song_release_year , Age , Is_male | concert : concert_ID , concert_Name , Theme , Stadium_ID , Year | singer_in_concert : concert_ID , Singer_ID
SELECT count(*) FROM singer
input tokens: median 140 longest 1892
training inputs longer than 512 tokens: 323
development inputs longer than 512 tokens: 0
training schemas shortened to the tables of their query: 323
training inputs still longer than 512 tokens: 0</code></pre>

У нескольких обучающих баз схемы не помещаются в 512 токенов. Если обрезать их на 512, модель научится писать о таблицах, которых ей не показали, а этому мы меньше всего хотим её учить. Если же выбросить вопросы к таким базам, пропадут одни из самых трудных соединений таблиц (join) во всём наборе.

Поэтому для таких вопросов, и только для них, в схеме оставлены лишь таблицы, нужные эталонному запросу. Все валидационные схемы помещаются целиком, так что при проверке мы к этой уловке не прибегаем.

Дороже всего нам обойдётся отсутствие ключей. В файле `tables.json` из Spider записано, какой столбец на какой указывает, а для соединения таблиц только это и нужно. Но вместе с ключами за 512 токенов вышли бы сотни обучающих входов и десятки валидационных, и от ключей пришлось отказаться. Чего это стоило, покажет раздел 9.

## 8. Учим T5 писать SQL
{: id="8-a-t5-that-writes-sql"}

Прежде чем что-нибудь обучать, разберёмся с одной неприятностью. Дадим токенизатору прочесть запрос со сравнением:

```python
query = "SELECT count(*) FROM singer WHERE Age < 30"
ids = tokenizer(query).input_ids
print(tokenizer.convert_ids_to_tokens(ids))
print("back to text:", tokenizer.decode(ids, skip_special_tokens=True))
with_less = sum("<" in model_target(e) for e in train_set)
print(f"training queries with '<': {with_less} of {len(train_set):,}")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁&#x27;, &#x27;SEL&#x27;, &#x27;ECT&#x27;, &#x27;▁count&#x27;, &#x27;(&#x27;, &#x27;*&#x27;, &#x27;)&#x27;, &#x27;▁FROM&#x27;, &#x27;▁singer&#x27;, &#x27;▁W&#x27;, &#x27;HER&#x27;, &#x27;E&#x27;, &#x27;▁Age&#x27;, &#x27;▁&#x27;, &#x27;&lt;unk&gt;&#x27;, &#x27;▁30&#x27;, &#x27;&lt;/s&gt;&#x27;]
back to text: SELECT count(*) FROM singer WHERE Age  30
training queries with &#x27;&lt;&#x27;: 320 of 7,000</code></pre>

Вот и обещанный счёт за C4: T5 не умеет писать знак «меньше». Его словарь составляли по прозе, и `<` туда не попал. Токенизатор подставляет вместо этого знака `<unk>`, токен для всего неизвестного, а при обратном переводе в текст и от него не остаётся следа.

Сравнение исчезает из запроса, и никто об этом не сообщает: `Age < 30` превращается в `Age 30`. Модель, дообученная на таких ответах, научилась бы писать невыполнимые запросы на каждый вопрос, где нужно «меньше».

К счастью, починка ничего не стоит. Строк в матрице эмбеддингов больше, чем токенов у токенизатора: размер словаря округлили вверх до числа, кратного 128, и последними строками никто никогда не пользовался. Добавим `<` в токенизатор. Он получит первый свободный номер, а строка для него в модели уже есть:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/vocab-light.png" width="760" alt="В матрице эмбеддингов t5-small нашлись свободные строки. Строки с 0 по 31 999 занимает словарь SentencePiece, от служебных токенов (заполнитель, конец текста, неизвестное) до последнего кусочка. В строках с 32 000 по 32 099 лежат 100 заглушек, от extra_id_99 до extra_id_0. Последние 28 строк, с 32 100 по 32 127, не нужны ни одному токену и появились оттого, что размер матрицы округлили до числа, кратного 128. Новый токен для знака «меньше» занимает строку 32 100. Масштаб не соблюдён" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/vocab-dark.png" width="760" alt="В матрице эмбеддингов t5-small нашлись свободные строки. Строки с 0 по 31 999 занимает словарь SentencePiece, от служебных токенов (заполнитель, конец текста, неизвестное) до последнего кусочка. В строках с 32 000 по 32 099 лежат 100 заглушек, от extra_id_99 до extra_id_0. Последние 28 строк, с 32 100 по 32 127, не нужны ни одному токену и появились оттого, что размер матрицы округлили до числа, кратного 128. Новый токен для знака «меньше» занимает строку 32 100. Масштаб не соблюдён" loading="lazy">

```python
print("vocabulary rows in the model:", t5.embed.weight.shape[0])
print("tokens the tokenizer knows:  ", len(tokenizer))
sql_tokenizer = AutoTokenizer.from_pretrained(T5_SMALL)
sql_tokenizer.add_tokens(["<"])
print("id of the new token '<':     ", sql_tokenizer.convert_tokens_to_ids("<"))
ids = sql_tokenizer(query).input_ids
print(sql_tokenizer.convert_ids_to_tokens(ids))
```

<pre class="tfs-printed" markdown="0"><code>vocabulary rows in the model: 32128
tokens the tokenizer knows:   32100
id of the new token &#x27;&lt;&#x27;:      32100
[&#x27;▁&#x27;, &#x27;SEL&#x27;, &#x27;ECT&#x27;, &#x27;▁count&#x27;, &#x27;(&#x27;, &#x27;*&#x27;, &#x27;)&#x27;, &#x27;▁FROM&#x27;, &#x27;▁singer&#x27;, &#x27;▁W&#x27;, &#x27;HER&#x27;, &#x27;E&#x27;, &#x27;▁Age&#x27;, &#x27;&lt;&#x27;, &#x27;▁30&#x27;, &#x27;&lt;/s&gt;&#x27;]</code></pre>

Новый токен попал в строку, которую никогда не обучали, поэтому поначалу там один шум. Смысл в неё вложит дообучение: знак «меньше» встречается в нескольких сотнях обучающих запросов. Токенизатор у T5 всех размеров один, так что `sql_tokenizer` подойдёт и для t5-base.

Дообучать будем t5-base. Архитектура у него та же, что у t5-small, но слоёв с каждой стороны по 12, а ширина 768. Он загружается в тот же наш класс `T5`, и в пересадке весов ничего менять не приходится.

На каждом шаге берём случайный батч вопросов. Энкодер читает входы, декодер — запросы, сдвинутые вправо на стартовый токен, а мы уменьшаем перекрёстную энтропию каждого токена запроса, не считая заполнителей. Всё в точности как в четвёртом уроке.

```python
del base_reference, bart  # the reference models have done their job
if device == "cuda":
    torch.cuda.empty_cache()
model, model_config = load_t5(T5_BASE)
model = model.to(device)
print(f"t5-base: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters")


def make_batch(examples):
    inputs = sql_tokenizer([e["input"] for e in examples], max_length=512,
                           truncation=True, padding=True, return_tensors="pt")
    targets = sql_tokenizer([model_target(e) for e in examples], max_length=256,
                            truncation=True, padding=True, return_tensors="pt").input_ids
    start = torch.zeros(len(examples), 1, dtype=torch.long)  # the start token
    decoder_input = torch.cat([start, targets[:, :-1]], dim=1)
    labels = targets.masked_fill(targets == sql_tokenizer.pad_token_id, -100)
    return inputs.input_ids, inputs.attention_mask, decoder_input, labels


def loss_on(model, batch):
    ids, mask, decoder_input, labels = [t.to(device) for t in batch]
    logits = model.decode(decoder_input, model.encode(ids, mask), mask)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)


held_out = random.Random(SEED).sample(dev_set, 256 if not SMOKE else 16)
with torch.no_grad():
    model.eval()
    before = loss_on(model, make_batch(held_out[:32])).item()
print(f"loss on development queries before training: {before:.2f}")
```

<pre class="tfs-printed" markdown="0"><code>t5-base: 223 million parameters
loss on development queries before training: 4.94</code></pre>

План такой: 1100 шагов, около 20 минут на T4. В батче до 16 вопросов похожей длины и не больше 4096 входных токенов, чтобы и самые длинные схемы помещались в память T4.

Оптимизатор — AdamW, скорость обучения после короткого разогрева постоянна, градиент обрезается до нормы 1. Через каждые 200 шагов измеряем потерю на 256 отложенных валидационных вопросах.

Учим в формате float32. Сам T5 обучали на TPU с активациями в bfloat16, а у него диапазон такой же, как у float32. В обычном float16 выходы полносвязной сети переполняются: в 2021 году «t5-small была единственной моделью T5, которая работала в fp16» <sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Hugging Face forum (2021). T5 fp16 issue is fixed.">8</a>]</sup>. Быстрого bfloat16 у T4 нет, так что остаётся float32.

```python
STEPS = 3 if SMOKE else 1100  # about 20 minutes on a T4
BATCH = 16
LR = 3e-4
WARMUP = 100
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)


TOKEN_BUDGET = 4096  # input tokens per batch: 16 questions of 256 tokens, or 8 of 512
input_tokens = {}
for e, n in zip(train_set, lengths):
    input_tokens[e["question"] + e["query"]] = min(n, 512)


def batches_by_length(examples, size, rng):
    shuffled = examples[:]
    rng.shuffle(shuffled)
    batches = []
    for i in range(0, len(shuffled), size * 50):
        pool = sorted(shuffled[i:i + size * 50],
                      key=lambda e: input_tokens[e["question"] + e["query"]])
        batch = []
        for e in pool:
            longest = input_tokens[e["question"] + e["query"]]  # the pool is sorted
            if len(batch) == size or (len(batch) + 1) * longest > TOKEN_BUDGET:
                batches.append(batch)
                batch = []
            batch.append(e)
        batches.append(batch)
    rng.shuffle(batches)  # similar lengths within a batch, random order of batches
    return batches


def dev_loss(model):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(held_out), 32):
            chunk = held_out[i:i + 32]
            total += loss_on(model, make_batch(chunk)).item() * len(chunk)
    model.train()
    return total / len(held_out)


rng = random.Random(SEED)
history = []
model.train()
started, step = time.time(), 0
while step < STEPS:
    for examples in batches_by_length(train_set, BATCH, rng):
        if step == STEPS:
            break
        for group in optimizer.param_groups:
            group["lr"] = LR * min(1.0, (step + 1) / WARMUP)
        loss = loss_on(model, make_batch(examples))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if step % 200 == 0:
            history.append({"step": step, "minutes": (time.time() - started) / 60,
                            "train loss": loss.item(), "dev loss": dev_loss(model)})
        step += 1
history.append({"step": step, "minutes": (time.time() - started) / 60,
                "train loss": loss.item(), "dev loss": dev_loss(model)})
model.eval()
history = pd.DataFrame(history)
minutes = (time.time() - started) / 60
passes = step * BATCH / len(train_set)
print(f"{step:,} steps in {minutes:.0f} minutes, about {passes:.1f} passes over the data")
```

<pre class="tfs-printed" markdown="0"><code>1,100 steps in 21 minutes, about 2.5 passes over the data</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(history["step"], history["train loss"], color=COLORS["enc"], label="training batch")
ax.plot(history["step"], history["dev loss"], color=COLORS["dec"],
        label="development questions")
ax.set_xlabel("step")
ax.set_ylabel("cross-entropy per token")
ax.set_ylim(0, None)
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-05.png" alt="За первые 200 шагов потеря рушится, а дальше две линии расходятся. Слева направо идут шаги, снизу вверх растёт перекрёстная энтропия на токен. На обучающих батчах (бирюзовая линия) она почти всё время снижается и к концу уходит ниже 0,2, а на валидационных вопросах (малиновая) застревает около 0,6" loading="lazy">

Потеря падает быстро. За первые 200 шагов от начальной валидационной потери остаётся малая доля, а потом она почти не двигается, хотя обучающая продолжает снижаться. С этого места модель скорее зубрит обучающие вопросы, чем осваивает SQL. Так начинается переобучение.

## 9. Запрос проверяют делом
{: id="9-checking-by-running"}

Потеря говорит, насколько вероятным модель считает эталонный запрос, токен за токеном. Верен ли запрос, который пишет сама модель, по ней не узнать: записанный иначе, чем эталон, он может быть маловероятным и всё же вернуть нужные строки.

Для SQL есть судья получше, чем сверка текста: запрос можно выполнить. Базы данных Spider хранятся в настоящих файлах SQLite, поэтому мы запустим на одной и той же базе запрос модели и верный запрос и сравним, что они вернут.

Такую меру называют *точностью по результату* (execution accuracy). Безупречных судей здесь нет, но ошибаются они в разные стороны. Два верных запроса могут различаться как строки, `AGE > 34` и `AGE >= 35`, поэтому сверка текста занижает заслуги моделей.

А неверный запрос может случайно вернуть нужные строки на какой-нибудь одной базе. Поэтому официальная метрика Spider с 2020 года прогоняет каждый запрос на целом наборе баз, составленном так, чтобы подобное везение разоблачать <sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Zhong, R., Yu, T., &amp; Klein, D. (2020). Semantic evaluation for text-to-SQL with distilled test suites. EMNLP 2020.">9</a>]</sup>. Мы обойдёмся той единственной базой, которую раздаёт сам Spider.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/execmatch-light.png" width="760" alt="Сверка текста бракует верный запрос, а проверка выполнением может пропустить неверный. В таблице для примера четыре человека в возрасте 41, 29, 35 и 52 лет, и эталон ищет тех, у кого AGE больше 34. Первый запрос, «AGE не меньше 35», записан другой строкой, но возвращает тех же троих, и он верен. Второй, «AGE больше 30», на этой таблице тоже возвращает тех же троих, поэтому проверка выполнением его принимает, хотя он неверен. Различить их помогла бы вторая таблица, где есть человек 32 лет" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/execmatch-dark.png" width="760" alt="Сверка текста бракует верный запрос, а проверка выполнением может пропустить неверный. В таблице для примера четыре человека в возрасте 41, 29, 35 и 52 лет, и эталон ищет тех, у кого AGE больше 34. Первый запрос, «AGE не меньше 35», записан другой строкой, но возвращает тех же троих, и он верен. Второй, «AGE больше 30», на этой таблице тоже возвращает тех же троих, поэтому проверка выполнением его принимает, хотя он неверен. Различить их помогла бы вторая таблица, где есть человек 32 лет" loading="lazy">

Два результата считаем одинаковыми, если в них одни и те же строки. Порядок важен, только когда его требует сам верный запрос, то есть когда в нём есть `ORDER BY`, иначе мы сравниваем отсортированные списки строк. Запрос, который работает дольше пяти секунд, останавливаем и засчитываем как неверный. Так же поступаем и с тем, который закончился ошибкой.

```python
def run_query(db_id, query, seconds=5.0):
    path = SPIDER_DIR / "database" / db_id / (db_id + ".sqlite")
    connection = sqlite3.connect(path)
    # a few databases hold text that isn't valid UTF-8
    connection.text_factory = lambda raw: raw.decode(errors="replace")
    deadline = time.time() + seconds
    # SQLite calls the handler every 10,000 steps; returning True stops the query
    connection.set_progress_handler(lambda: time.time() > deadline, 10_000)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def same_result(db_id, predicted, gold):
    expected = run_query(db_id, gold)
    try:
        got = run_query(db_id, predicted)
    except Exception as error:
        return False, str(error)  # SQLite's message
    if "order by" in gold.lower():
        return got == expected, "ran"
    return sorted(map(repr, got)) == sorted(map(repr, expected)), "ran"


print(same_result("concert_singer", "SELECT count(*) FROM singer WHERE Age < 30",
                  "SELECT count(*) FROM singer WHERE age < 30"))
print(same_result("concert_singer", "SELECT count(*) FROM singer WHERE Age <= 30",
                  "SELECT count(*) FROM singer WHERE age < 30"))
print(same_result("concert_singer", "SELECT count(*) FROM singers",
                  "SELECT count(*) FROM singer WHERE age < 30"))
```

<pre class="tfs-printed" markdown="0"><code>(True, &#x27;ran&#x27;)
(True, &#x27;ran&#x27;)
(False, &#x27;no such table: singers&#x27;)</code></pre>

Теперь зададим модели все 1034 валидационных вопроса о 20 базах, которых она никогда не видела. Пишет запросы, батч за батчем, наша собственная `generate` с KV-кэшем.

```python
evaluated = dev_set if not SMOKE else dev_set[:24]
predictions = []
started = time.time()
for i in range(0, len(evaluated), 64):
    chunk = evaluated[i:i + 64]
    batch = sql_tokenizer([e["input"] for e in chunk], max_length=512, truncation=True,
                          padding=True, return_tensors="pt").to(device)
    written = generate(model, batch.input_ids, batch.attention_mask, max_new_tokens=192)
    predictions += sql_tokenizer.batch_decode(written, skip_special_tokens=True)
print(f"{len(predictions):,} queries written in {time.time() - started:.0f} s")

def normalized(query):
    query = " ".join(query.lower().replace('"', "'").split())
    return re.sub(r"\s*([,()<>=!])\s*", r"\1", query)  # spaces around , ( ) and < > = !


results = []
for e, predicted in zip(evaluated, predictions):
    correct, status = same_result(e["db_id"], predicted, model_target(e))
    results.append({"db_id": e["db_id"], "question": e["question"], "gold": model_target(e),
                    "predicted": predicted, "correct": correct, "status": status,
                    "as written": predicted == model_target(e),
                    "exact": normalized(predicted) == normalized(model_target(e)),
                    "no rows": len(run_query(e["db_id"], model_target(e))) == 0})
results = pd.DataFrame(results)
print(f"execution accuracy:                     {results['correct'].mean():.1%}")
print(f"the same string as the reference:       {results['as written'].mean():.1%}")
print(f"the same up to spaces, quotes and case: {results['exact'].mean():.1%}")
print("queries that failed to run:", (results["status"] != "ran").sum())
lucky = results["correct"] & results["no rows"] & ~results["exact"]
print("right only in that both return no rows:", lucky.sum())
```

<pre class="tfs-printed" markdown="0"><code>1,034 queries written in 87 s
execution accuracy:                     42.6%
the same string as the reference:       11.2%
the same up to spaces, quotes and case: 32.0%
queries that failed to run: 406
right only in that both return no rows: 7</code></pre>

Верные строки возвращает чуть больше двух запросов из пяти. И это на двадцати незнакомых базах, после 20 минут дообучения модели на 220 млн параметров.

Считали мы тремя способами и услышали три разные истории. Если сравнивать символ за символом, с эталоном совпадает лишь примерно один запрос из девяти, но виновато в этом большей частью оформление. Токенизатор T5 теряет пробел перед запятой, а разметчики Spider ставили то одни кавычки, то другие и писали то заглавными буквами, то строчными.

Если привести всё это к одному виду, совпадёт около трети. Проверка выполнением засчитывает сверх того ещё примерно десятую часть всех запросов: записаны они иначе, но означают то же самое.

Горстке из них просто повезло: на этой базе ни эталон, ни ответ модели не возвращают ни одной строки. Это та же ложная удача, что на рисунке выше. И почти два запроса из пяти не выполняются вовсе.

Где модель ошибается? Собственные скрипты Spider подсчитывают части запроса и по их числу относят его к одному из четырёх уровней трудности. Есть способ погрубее, зато понятнее: посмотреть, что есть в верном запросе: соединение таблиц (join), вложенный `SELECT`, `GROUP BY`, `ORDER BY` или ничего из перечисленного.

```python
def query_parts(query):
    q = " " + query.lower() + " "
    return {"join": " join " in q, "nested select": q.count("select ") > 1,
            "group by": " group by " in q, "order by": " order by " in q}


rows = []
for name in ["join", "nested select", "group by", "order by", "none of these"]:
    if name == "none of these":
        chosen = [not any(query_parts(g).values()) for g in results["gold"]]
    else:
        chosen = [query_parts(g)[name] for g in results["gold"]]
    part = results[chosen]
    rows.append({"correct query has": name, "questions": len(part),
                 "execution accuracy": part["correct"].mean()})
parts = pd.DataFrame(rows)
table(parts)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">correct query has</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">questions</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">execution accuracy</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">join</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">408</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">nested select</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">159</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.28</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">group by</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">277</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">order by</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">237</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none of these</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">333</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(parts["correct query has"], parts["execution accuracy"], color=COLORS["enc"])
for k in range(len(parts)):
    accuracy, count = parts["execution accuracy"][k], parts["questions"][k]
    ax.text(accuracy + 0.01, k, f"{accuracy:.0%} of {count}", va="center",
            color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("execution accuracy")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-06.png" alt="Хуже всего модели даются соединения таблиц. Верный результат возвращают 19 % из 408 запросов с join, 28 % из 159 запросов с вложенным select, 39 % из 277 с group by, 40 % из 237 с order by и 63 % из 333, где ничего этого нет" loading="lazy">

Spider и создавали, чтобы такая картина стала видна. Запросы попроще, где всего одна таблица с фильтром или подсчётом, верны почти в двух случаях из трёх.

За каждую добавленную конструкцию приходится платить, и дороже всего обходятся соединения таблиц: с ними верен меньше чем каждый пятый запрос. Чтобы соединить две таблицы, нужно знать, какой столбец одной указывает на какой столбец другой. Во входе у нас этого нет, и модель гадает по именам.

Доли долями, а сами запросы интереснее. Рассмотрим поштучно три рода запросов: верные, хотя и не похожие на эталон, невыполнимые и такие, которые выполняются, но возвращают не то.

```python
right_but_different = results[results["correct"] & ~results["exact"]]  # really different
failed = results[results["status"] != "ran"]
wrong = results[(results["status"] == "ran") & ~results["correct"]]
for title, frame in [("right, but not the reference string", right_but_different),
                     ("does not run", failed), ("runs, wrong result", wrong)]:
    print(f"== {title}: {len(frame)}")
    for row in frame.head(3).itertuples():
        print("  question: ", row.question)
        print("  reference:", row.gold)
        note = "" if row.status == "ran" else f"({row.status})"
        print("  model:    ", row.predicted, note)
        print()
```

<pre class="tfs-printed" markdown="0"><code>== right, but not the reference string: 117
  question:  Show the stadium name and capacity with most number of concerts in year 2014 or after.
  reference: SELECT T2.name , T2.capacity FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year &gt;= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1
  model:     SELECT T1.name, max(T1.capacity) FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year &gt;= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1 

  question:  What is the name and capacity of the stadium with the most concerts after 2013 ?
  reference: select t2.name , t2.capacity from concert as t1 join stadium as t2 on t1.stadium_id = t2.stadium_id where t1.year &gt; 2013 group by t2.stadium_id order by count(*) desc limit 1
  model:     SELECT T1.name, T1.capacity FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year &gt; 2013 GROUP BY T1.name ORDER BY count(*) DESC LIMIT 1 

  question:  Show names for all stadiums except for stadiums having a concert in year 2014.
  reference: SELECT name FROM stadium EXCEPT SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year = 2014
  model:     SELECT name FROM stadium EXCEPT SELECT T1.name FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.year = 2014 

== does not run: 406
  question:  Show the name and the release year of the song by the youngest singer.
  reference: SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1
  model:     SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1 (no such column: T2.singer_id)

  question:  What are the names and release years for all the songs of the youngest singer?
  reference: SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1
  model:     SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1 (no such column: T2.singer_id)

  question:  Show location and name for all stadiums with a capacity between 5000 and 10000.
  reference: SELECT LOCATION , name FROM stadium WHERE capacity BETWEEN 5000 AND 10000
  model:     SELECT T1.location, T1.name FROM stadium AS T1 JOIN concert AS T2 ON T1.stadium_id = T2.stadium_id WHERE T2.capacity BETWEEN 5000 AND 10000 (no such column: T2.capacity)

== runs, wrong result: 187
  question:  Show name, country, age for all singers ordered by age from the oldest to the youngest.
  reference: SELECT name , country , age FROM singer ORDER BY age DESC
  model:     SELECT name, country FROM singer ORDER BY age 

  question:  How many singers are from each country?
  reference: SELECT country , count(*) FROM singer GROUP BY country
  model:     SELECT count(*), Country FROM singer GROUP BY Country 

  question:  What is the maximum capacity and the average of all stadiums ?
  reference: select max(capacity), average from stadium
  model:     SELECT max(capacity), avg(capacity) FROM stadium </code></pre>

Ради первых точность по результату и придумали. Модель группирует по имени вместо id, соединяет таблицы с другого конца или вставляет агрегатную функцию там, где эталон обходится без неё, а строки выходят те же. Часть этих запросов верна только на этой базе, и набор тестовых баз кое-какие из них отсеял бы.

Во второй группе видна главная беда модели, и SQL тут ни при чём. Запросы построены грамотно, но обращаются к столбцу или таблице, которых не существует, и часто добираются до них через соединение, которого вопрос и не требовал.

На третьей группе спотыкается уже наша собственная проверка. На вопрос «How many singers are from each country?» («Сколько певцов из каждой страны?») модель ответила `SELECT count(*), Country`, и это верно: числа в ответе те же, только столбцы идут в другом порядке. Но наше сравнение придирчиво и к порядку столбцов, поэтому засчитало ошибку.

Последний пример упирается в разметку. Эталон прочёл «the average» («среднее») как столбец с именем `Average`, модель — как `avg(capacity)`, и человек мог бы понять вопрос и так и этак. От подобных случаев не свободна ни одна метрика перевода вопросов в SQL (text-to-SQL), и важно знать, в какую сторону ошибается каждая из них.

А вот на что жаловалась SQLite, когда запрос не выполнялся:

```python
def error_kind(message):
    for kind in ["no such column", "syntax error", "no such table", "ambiguous column",
                 "interrupted"]:
        if kind in message:
            return kind
    return "other"


kinds = Counter(error_kind(message) for message in failed["status"])
table(pd.DataFrame(kinds.most_common(), columns=["SQLite says", "queries"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">SQLite says</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">queries</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no such column</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">343</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no such table</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">syntax error</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ambiguous column</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td></tr></tbody></table></div>

Пять неудач из шести одного рода: в запросе назван столбец, которого в таблице нет. Синтаксические ошибки редки. За 20 минут модель освоила грамматику SQL, но надёжно читать схему так и не научилась.

В литературе о text-to-SQL это умение называют *привязкой к схеме* (schema linking). Ради него лучшие на Spider системы на основе T5 показывали модели, кроме имён, ещё и часть содержимого каждой базы. Вот одна из неудач рядом с настоящей схемой:

```python
invented = failed[failed["status"].str.startswith("no such column")]
if len(invented) > 0:
    case = invented.iloc[0]
    db = schemas[case["db_id"]]
    print("question:", case["question"])
    print("model:   ", case["predicted"])
    print("SQLite:  ", case["status"])
    rows, labels = [], []
    for i, name in enumerate(db["table_names_original"]):
        rows.append([c for t, c in db["column_names_original"][1:] if t == i])
        labels.append(name)
    rows.append([case["status"].split(": ", 1)[1]])
    labels.append("the model wrote")
    token_chips(rows, labels=labels, mark_spaces=False,
                strong=lambda row, col, token: row == len(rows) - 1)
    plt.show()
```

<pre class="tfs-printed" markdown="0"><code>question: Show the name and the release year of the song by the youngest singer.
model:    SELECT T1.name, T1.song_release_year FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id ORDER BY T2.age LIMIT 1
SQLite:   no such column: T2.singer_id</code></pre>

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-07.png" alt="Столбца singer_id в таблице concert нет. Сверху вниз перечислены таблицы stadium, singer, concert и singer_in_concert вместе со своими столбцами, а в последней строке тёмным выделено то, что написала модель, T2.singer_id" loading="lazy">

Рассуждение модели можно понять: у певца есть id, в концертах участвуют певцы, значит, `singer` надо соединить с `concert` по `singer_id`. Но в `concert` такого столбца нет. Певцы и концерты встречаются в третьей таблице, `singer_in_concert`, а во входе об этом не сказано ни слова.

Внешние ключи, от которых мы отказались, подсказали бы дорогу. Впрочем, соединять тут ничего и не требовалось: песня самого молодого певца записана прямо в `singer`.

## 10. Пусть выбирает SQLite
{: id="10-letting-sqlite-choose"}

Дешевле всего поймать запрос, который не выполняется. SQLite сообщает об этом за миллисекунду, и правильный ответ ей знать не нужно. PICARD пользовался тем же прямо внутри декодера и отвергал любой токен, после которого запрос уже нельзя было бы разобрать.

Ещё до PICARD Ван с соавторами выполняли недописанные запросы прямо по ходу лучевого поиска и выбрасывали лучи, на которых выполнение срывалось. Они назвали это *декодированием с проверкой выполнением* (execution-guided decoding) <sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Wang, C., Tatwawadi, K., Brockschmidt, M., Huang, P.-S., Mao, Y., Polozov, O., &amp; Singh, R. (2018). Robust text-to-SQL generation with execution-guided decoding. arXiv:1807.03100.">10</a>]</sup>.

Мы возьмём простейший вариант этой идеи. На каждый вопрос сэмплируем ещё четыре запроса при температуре 0,7, ставим впереди жадный и оставляем первый, который SQLite выполнит без ошибки. Такой выбор смотрит только в базу и никогда не заглядывает в эталонный ответ, так что проверка честная.

Последняя строка вывода, *at least one of five is right* («верен хотя бы один из пяти»), никакой не метод, потому что подглядывает в эталон. Зато по ней видно, сколько выжал бы из тех же пяти кандидатов безупречный судья.

```python
SAMPLES = 4
generator = torch.Generator(device=device).manual_seed(SEED)
candidates = [[query] for query in predictions]  # the greedy query comes first
started = time.time()
for i in range(0, len(evaluated), 64):
    chunk = evaluated[i:i + 64]
    batch = sql_tokenizer([e["input"] for e in chunk], max_length=512, truncation=True,
                          padding=True, return_tensors="pt").to(device)
    for _ in range(SAMPLES):
        written = generate(model, batch.input_ids, batch.attention_mask, max_new_tokens=192,
                           temperature=0.7, generator=generator)
        queries = sql_tokenizer.batch_decode(written, skip_special_tokens=True)
        for j, query in enumerate(queries):
            candidates[i + j].append(query)
print(f"{SAMPLES} more queries per question in {time.time() - started:.0f} s")


def first_that_runs(db_id, queries):
    for query in queries:
        try:
            run_query(db_id, query)
            return query
        except Exception:
            continue
    return queries[0]  # none runs: keep the greedy one


chosen, any_right = [], []
for e, queries in zip(evaluated, candidates):
    chosen.append(first_that_runs(e["db_id"], queries))
    any_right.append(any(same_result(e["db_id"], q, model_target(e))[0] for q in queries))
results["chosen"] = chosen
results["chosen correct"] = [same_result(e["db_id"], q, model_target(e))[0]
                             for e, q in zip(evaluated, chosen)]
results["any of 5 correct"] = any_right
still_failing = 0
for e, q in zip(evaluated, chosen):
    try:
        run_query(e["db_id"], q)
    except Exception:
        still_failing += 1
print(f"greedy:                      {results['correct'].mean():.1%}")
print(f"first of 5 that runs:        {results['chosen correct'].mean():.1%}")
print(f"at least one of 5 is right:  {results['any of 5 correct'].mean():.1%}")
print("queries that still fail to run:", still_failing)
```

<pre class="tfs-printed" markdown="0"><code>4 more queries per question in 348 s
greedy:                      42.6%
first of 5 that runs:        48.8%
at least one of 5 is right:  52.8%
queries that still fail to run: 260</code></pre>

```python
labels = ["greedy", "first of 5\nthat runs", "any of 5\nis right"]
values = [results["correct"].mean(), results["chosen correct"].mean(),
          results["any of 5 correct"].mean()]
fig, ax = plt.subplots(figsize=(6.4, 2.4))
ax.barh(labels, values, color=[COLORS["enc"], COLORS["enc"], COLORS["line"]])
for k, value in enumerate(values):
    ax.text(value + 0.01, k, f"{value:.1%}", va="center", color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("execution accuracy on 1,034 development questions")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/05/ru/output-08.png" alt="Если выбирает SQLite, верных ответов становится больше примерно на шесть пунктов. Точность по результату на 1034 валидационных вопросах у жадного запроса 42,6 %, у первого из пяти, который выполняется, 48,8 %. Хотя бы один из пяти верен в 52,8 % случаев" loading="lazy">

Стоило разрешить SQLite отбраковывать неудачные запросы, и точность по результату выросла примерно на шесть пунктов. Доучивать модель не пришлось, хватило слова самой базы, что запрос выполняется.

Больше чем трети неудачных запросов нашлась работающая замена среди четырёх дополнительных. По последнему столбику видно, что осталось на долю судьи получше: безупречный выбор из тех же пяти кандидатов прибавил бы всего пункта четыре.

Почти для половины вопросов среди пяти кандидатов нет ни одного верного, и выбирать тут не из чего. Помогли бы модель побольше, обучение подольше или же ключи схемы и часть значений из базы на входе.

## 11. Почему же победили декодеры
{: id="11-why-decoder-only-models-won-anyway"}

В сравнении, которое провели сами авторы T5, первым пришёл энкодер-декодер: «На всех задачах лучше всего показала себя архитектура энкодер-декодер, которую обучали восстанавливать текст». А спустя три года все самые большие модели были декодерами. Причины стоит знать, потому что ни одна из них не сводится к тому, что энкодер-декодер хуже.

Первая причина в том, что именно измеряли. Авторы T5 измеряли перенос обучения: модель предобучают, а потом дообучают под каждую задачу. С моделями, которые всё перевернули, обходились иначе: им давали промпт и ничего не дообучали.

Участники проекта BigScience проверили ровно это, прежде чем выбрать архитектуру BLOOM. Они обучили на 170 млрд токенов модели с 5 млрд параметров и обнаружили, что «лучшая обучающая задача и лучшая архитектура в этих двух случаях противоположны». Сразу после предобучения лучше всех справлялся каузальный декодер, который учили обычному языковому моделированию. Но стоило добавить дообучение на многих задачах, и вперёд выходил энкодер-декодер, который учили восстанавливать спрятанные токены <sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Wang, T., Roberts, A., Hesslow, D., Le Scao, T., et al. (2022). What language model architecture and pretraining objective work best for zero-shot generalization? ICML 2022.">11</a>]</sup>.

Приговор рынка записан в отчёте о BLOOM <sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: BigScience Workshop (2022). BLOOM: a 176B-parameter open-access multilingual language model. arXiv:2211.05100.">12</a>]</sup>: «все передовые языковые модели, в которых больше 100 миллиардов параметров, состоят из одного каузального декодера».

Вторая причина в памяти. Каждый токен проходит только через одну стопку, поэтому вычислений энкодеру-декодеру нужно примерно столько же, сколько одиночному декодеру, у которого параметров вдвое меньше. Но хранить приходится обе стопки: у него «вдвое больше параметров, чем у модели из одного декодера, а значит, он занимает и вдвое больше памяти». Когда всё упирается в то, что поместится на видеокартах, это существенно.

Третья причина в том, сколько пользы извлекают из каждого токена. Восстановление текста учит модель только на тех 15 % токенов, что спрятаны, а языковое моделирование почти на всех. Yi Tay, первый автор [UL2](https://arxiv.org/abs/2205.05131), называет это нехваткой «встреч с функцией потерь» (loss exposure) <sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Tay, Y. (2024). What happened to BERT &amp; T5? On Transformer encoders, PrefixLM and denoising objectives.">13</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/cost-light.png" width="760" alt="На каждый токен энкодер-декодер тратит столько же работы, сколько одиночный декодер, а весов у него вдвое больше. У одиночного декодера одна стопка из P параметров, и через неё проходят все токены, и входные, и выходные. У энкодера-декодера две стопки по P параметров: входные токены идут через энкодер, выходные через декодер. В обоих случаях токен встречает P параметров, поэтому вычислений примерно поровну, но держать в памяти энкодеру-декодеру приходится вдвое больше" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/cost-dark.png" width="760" alt="На каждый токен энкодер-декодер тратит столько же работы, сколько одиночный декодер, а весов у него вдвое больше. У одиночного декодера одна стопка из P параметров, и через неё проходят все токены, и входные, и выходные. У энкодера-декодера две стопки по P параметров: входные токены идут через энкодер, выходные через декодер. В обоих случаях токен встречает P параметров, поэтому вычислений примерно поровну, но держать в памяти энкодеру-декодеру приходится вдвое больше" loading="lazy">

Есть и инженерный довод, но он наш собственный, статьи за ним нет: одна стопка проще. Разговор в чате растёт одной последовательностью, и каждый ответ в нём становится частью следующего входа.

Декодер читает весь разговор с одним KV-кэшем. Энкодеру-декодеру приходится решать, что считать входом, и заново кодировать этот вход, пока разговор растёт. А потом быстрые вычислительные ядра, серверы для моделей и инструменты дообучения написали под ту единственную форму, которая победила, и она стала ещё дешевле.

Приговор, впрочем, не окончательный. В 2025 году Google превратил предобученные декодеры Gemma 2 в энкодеры-декодеры и сообщил, что «при сходном бюджете на инференс LLM из энкодера и декодера после предобучения сравнимы с такими же моделями из одного декодера (а часто и лучше их), а после дообучения существенно их превосходят» <sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Zhang, B., Moiseev, F., Ainslie, J., et al. (2025). Encoder-decoder Gemma: improving the quality-efficiency trade-off via adaptation. arXiv:2504.06225.">14</a>]</sup>.

В объявлении Google сказано ещё, что модель с энкодером 9B и декодером 2B работает почти с той же задержкой, что модель 2B <sup class="cite">[<a href="#ref-15" id="cite-15" data-ref="15" aria-label="Источник 15: Google (2025). T5Gemma: a new collection of encoder-decoder Gemma models. Google Developers Blog.">15</a>]</sup>. В декабре 2025 года вышла [T5Gemma 2](https://arxiv.org/abs/2512.14856), мультимодальная, размерами от 270M-270M до 4B-4B.

## 12. Где энкодер-декодер хорош и сегодня
{: id="12-where-the-encoderdecoder-is-the-right-tool-today"}

Всюду, где вход длинный или совсем другого рода, чем выход, а сам выход короткий. Таково распознавание речи: Whisper построен как энкодер-декодер, потому что «эта архитектура хорошо проверена и надёжно масштабируется» <sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., &amp; Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. arXiv:2212.04356.">16</a>]</sup>.

Таков перевод, где работают [NLLB-200](https://arxiv.org/abs/2207.04672) от Meta и модели MarianMT от Helsinki-NLP. Рисованию по описанию хватает и половины: замороженный энкодер T5-XXL превращает промпт в векторы для Imagen, Stable Diffusion 3 и [FLUX.1](https://github.com/black-forest-labs/flux).

Авторы Imagen обнаружили, что «увеличение текстового энкодера даёт гораздо больше, чем увеличение U-Net» <sup class="cite">[<a href="#ref-17" id="cite-17" data-ref="17" aria-label="Источник 17: Saharia, C., Chan, W., Saxena, S., et al. (2022). Photorealistic text-to-image diffusion models with deep language understanding. NeurIPS 2022.">17</a>]</sup>. Авторы Stable Diffusion 3 увидели, что без T5 почти ничего не теряется, пока в промпте не просят вывести на картинке какую-нибудь надпись <sup class="cite">[<a href="#ref-18" id="cite-18" data-ref="18" aria-label="Источник 18: Esser, P., Kulal, S., Blattmann, A., et al. (2024). Scaling rectified flow transformers for high-resolution image synthesis. ICML 2024.">18</a>]</sup>.

Сюда же относятся задачи со строгим форматом ответа вроде нашей: превратить вопрос в SQL, разложить документ по полям, отнести заявку в поддержку к одной из категорий и объяснить почему. Маленький энкодер-декодер, дообученный на нескольких тысячах примеров, обходится на таких задачах дёшево, и превзойти его при том же размере, по нашему опыту, трудно.

Не годится он для свободного разговора и для обучения на примерах прямо в промпте. Люди беседуют с декодерами, а что изменилось у декодеров внутри со времён GPT-2, расскажет урок 6.

Паспорт T5 и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/passport-light.png" width="760" alt="Паспорт T5 умещается на одной карточке. Опубликован в октябре 2019 года, Google. Энкодер-декодер. Предобучение: порча отрезков на C4, а в версии 1.0 ещё и смесь размеченных задач. Внимание двунаправленное в энкодере, каузальное и перекрёстное в декодере. Эмбеддингов позиций нет, вместо них у каждой головы выученные поправки по 32 корзинам расстояний с логарифмическим шагом. Нормализация перед каждой частью, только масштаб, без среднего и без смещения. Активация ReLU в версии 1.0, GELU с вентилем начиная с версии 1.1. Словарь SentencePiece на 32 128 строк, без знака «меньше» и фигурных скобок. Размеры 60, 220 и 770 млн, 3 и 11 млрд параметров. Хорош для задач, где вход превращают в выход, то есть для перевода, извлечения данных, SQL, и как энкодер текста. Не годится для свободного разговора, долгой генерации и обучения на примерах в промпте" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/passport-dark.png" width="760" alt="Паспорт T5 умещается на одной карточке. Опубликован в октябре 2019 года, Google. Энкодер-декодер. Предобучение: порча отрезков на C4, а в версии 1.0 ещё и смесь размеченных задач. Внимание двунаправленное в энкодере, каузальное и перекрёстное в декодере. Эмбеддингов позиций нет, вместо них у каждой головы выученные поправки по 32 корзинам расстояний с логарифмическим шагом. Нормализация перед каждой частью, только масштаб, без среднего и без смещения. Активация ReLU в версии 1.0, GELU с вентилем начиная с версии 1.1. Словарь SentencePiece на 32 128 строк, без знака «меньше» и фигурных скобок. Размеры 60, 220 и 770 млн, 3 и 11 млрд параметров. Хорош для задач, где вход превращают в выход, то есть для перевода, извлечения данных, SQL, и как энкодер текста. Не годится для свободного разговора, долгой генерации и обучения на примерах в промпте" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/05/ru/family-light.png" width="760" alt="T5 и BART открывают ветвь, где энкодер работает вместе с декодером. Кроме неё, от трансформера 2017 года отходят энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 5, бирюзовым пройденные уроки с 1 по 4" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/05/ru/family-dark.png" width="760" alt="T5 и BART открывают ветвь, где энкодер работает вместе с декодером. Кроме неё, от трансформера 2017 года отходят энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 5, бирюзовым пройденные уроки с 1 по 4" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Green, B. F., Wolf, A. K., Chomsky, C., & Laughery, K. (1961). [Baseball: an automatic question-answerer](https://doi.org/10.1145/1460690.1460714). *Western Joint IRE-AIEE-ACM Computer Conference*, 219–224. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Lei, F., Chen, J., Ye, Y., et al. (2025). [Spider 2.0: evaluating language models on real-world enterprise text-to-SQL workflows](https://arxiv.org/abs/2411.07763). *ICLR 2025*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). [Exploring the limits of transfer learning with a unified text-to-text transformer](https://arxiv.org/abs/1910.10683). *Journal of Machine Learning Research*, 21(140), 1–67. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Zhang, B., & Sennrich, R. (2019). [Root mean square layer normalization](https://arxiv.org/abs/1910.07467). *NeurIPS 2019*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020). [BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension](https://aclanthology.org/2020.acl-main.703/). *ACL 2020*. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Yu, T., Zhang, R., Yang, K., et al. (2018). [Spider: a large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task](https://aclanthology.org/D18-1425/). *EMNLP 2018*. Данные: [yale-lily.github.io/spider](https://yale-lily.github.io/spider), CC BY-SA 4.0. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Scholak, T., Schucher, N., & Bahdanau, D. (2021). [PICARD: parsing incrementally for constrained auto-regressive decoding from language models](https://arxiv.org/abs/2109.05093). *EMNLP 2021*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Форум Hugging Face (2021). [T5 fp16 issue is fixed](https://discuss.huggingface.co/t/t5-fp16-issue-is-fixed/3139). <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Zhong, R., Yu, T., & Klein, D. (2020). [Semantic evaluation for text-to-SQL with distilled test suites](https://arxiv.org/abs/2010.02840). *EMNLP 2020*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Wang, C., Tatwawadi, K., Brockschmidt, M., Huang, P.-S., Mao, Y., Polozov, O., & Singh, R. (2018). [Robust text-to-SQL generation with execution-guided decoding](https://arxiv.org/abs/1807.03100). arXiv:1807.03100. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Wang, T., Roberts, A., Hesslow, D., Le Scao, T., et al. (2022). [What language model architecture and pretraining objective work best for zero-shot generalization?](https://arxiv.org/abs/2204.05832) *ICML 2022*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} BigScience Workshop (2022). [BLOOM: a 176B-parameter open-access multilingual language model](https://arxiv.org/abs/2211.05100). arXiv:2211.05100. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Tay, Y. (2024). [What happened to BERT & T5? On Transformer encoders, PrefixLM and denoising objectives](https://www.yitay.net/blog/model-architecture-blogpost-encoders-prefixlm-denoising). <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Zhang, B., Moiseev, F., Ainslie, J., et al. (2025). [Encoder-decoder Gemma: improving the quality-efficiency trade-off via adaptation](https://arxiv.org/abs/2504.06225). arXiv:2504.06225. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Google (2025). [T5Gemma: a new collection of encoder-decoder Gemma models](https://developers.googleblog.com/en/t5gemma/). Google Developers Blog. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). arXiv:2212.04356. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Saharia, C., Chan, W., Saxena, S., et al. (2022). [Photorealistic text-to-image diffusion models with deep language understanding](https://arxiv.org/abs/2205.11487). *NeurIPS 2022*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Esser, P., Kulal, S., Blattmann, A., et al. (2024). [Scaling rectified flow transformers for high-resolution image synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Tay, Y., Dehghani, M., Tran, V. Q., et al. (2023). [UL2: unifying language learning paradigms](https://arxiv.org/abs/2205.05131). *ICLR 2023*.
20. {:#ref-20} Zhang, B., Suganthan, P., Liu, G., et al. (2025). [T5Gemma 2: seeing, reading, and understanding longer](https://arxiv.org/abs/2512.14856). arXiv:2512.14856.
21. {:#ref-21} NLLB Team (2022). [No language left behind: scaling human-centered machine translation](https://arxiv.org/abs/2207.04672). arXiv:2207.04672.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-06-modern/">Урок 6. Современная LLM изнутри на примере Qwen3 →</a></p>

{% endraw %}
