---
layout: post
lang: ru
permalink: /ru/blog/2025/building-a-transformer/
title: "Собираем трансформер на PyTorch слой за слоем"
date: 2025-03-07 15:00:00
last_updated: 2026-10-31
description: "Трансформер по деталям. Позиционное кодирование, самовнимание, несколько голов, перекрёстное внимание, а в конце энкодер и декодер целиком"
tags: [machine-learning, transformers, multihead-attention, positional-encoding, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/02/ru/cover.png
---
{% raw %}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/implementing-transformer-en) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1m34XYFZZTt-jbHo2OXlUfxR33zvFbXJZ?usp=sharing)

*Эта статья осталась от первой версии моего курса о трансформерах. В нынешнем курсе трансформер собран заново, строка за строкой, и сверен с настоящими моделями: [Трансформер с нуля на PyTorch](/blog/2026/transformers-from-scratch-02-transformer/).*

## Модель, которая читает всё сразу
{: id="building-a-transformer"}

Прежние нейросети, RNN и LSTM, читали последовательность так, как мы читаем книгу: по одному элементу, от начала к концу. Трансформер с этим покончил. С помощью внимания он обрабатывает всю последовательность сразу, параллельно, и потому учится гораздо быстрее, да и результаты выходят лучше. Его мы и соберём, слой за слоем.

Главное новшество трансформера — **самовнимание**. Благодаря ему модель учитывает окружение каждого слова или токена, где бы тот ни стоял. На этой архитектуре выросли BERT, GPT и многие другие современные модели, и задачи обработки естественного языка они решают намного лучше предшественников.

Для начала придётся установить несколько библиотек и импортировать ещё больше, а дальше этот список будет только расти. Вникать в подготовительные ячейки необязательно. Просто выполните их и приберегите внимание для кода самой модели.

```python
%%capture
!pip install -q torchdata==0.3.0 torchtext==0.12 spacy==3.2 altair==5.5.0 GPUtil==1.4.0
!python -m spacy download de_core_news_sm
!python -m spacy download en_core_web_sm
```

```python
import os
import time
import math
import copy
import spacy
import GPUtil
import pandas as pd
from typing import *
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

import altair as alt
from altair import Chart

alt.data_transformers.disable_max_rows()
```

## Как модель узнаёт порядок слов
{: id="positional-encoding"}

Трансформер работает с числами, поэтому текст сначала нужно перевести на понятный ему числовой язык. Его разбивают на токены (подробнее об этом в статье о токенизации), а каждый токен превращают в вектор. Такие векторы называются **эмбеддингами**.

**Эмбеддинг** — это набор чисел, в котором записан смысл слова или его части.

До трансформера порядок слов доставался моделям даром. RNN и LSTM шли по элементам один за другим, и он сохранялся сам собой. Но пошаговая работа медленна и почти не поддаётся распараллеливанию, поэтому исследователи стали искать ей замену.

Трансформер обрабатывает всё параллельно и от этой беды избавлен, зато и порядок ему больше никто не дарит. Без сведений о позиции он не отличил бы друг от друга два предложения из одних и тех же слов, расставленных по-разному. В русском связи между словами часто видны по падежным окончаниям, а в английском и многих других языках порядок слов решает очень многое.

Сообщить модели, где какое слово стоит, поручено **позиционному кодированию** (positional encoding).

К эмбеддингу каждого токена прибавляют особый сигнал, который зависит от места токена в последовательности. Длина у сигнала та же, что у эмбеддинга, иначе их было бы не сложить. С такой добавкой модель отличит «кошку» на позиции 1 от «кошки» на позиции 5, хотя смысловые эмбеддинги у них совершенно одинаковы. Сам сигнал вычисляют по формуле, в которой соединились синусы и косинусы разных частот:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

где $$pos$$ — позиция, $$d_{\text{model}}$$ — длина эмбеддинга, а $$i$$ — номер пары элементов вектора.

Синусоиды выбраны неспроста: с ними модель может обращать внимание на **относительные позиции**, то есть на то, как далеко слова стоят друг от друга.

### Чем хороша эта странная формула
{: id="why-does-this-strange-formula-encode-relative-positions"}

#### Во-первых, с ней можно замахнуться на последовательности длиннее, чем при обучении
{: id="first-the-model-can-generalize-to-sequences-longer-than-those-seen-during-training"}

Представьте числовую прямую, на которой каждая позиция отмечена точкой. Если сигнал для позиции $$pos$$ построен из синуса и косинуса, то сигнал для позиции $$pos + k$$ можно составить из тех же самых значений. Достаточно вспомнить школьную формулу синуса суммы:

$$\sin(pos + k) = \sin(pos)\cos(k) + \cos(pos)\sin(k)$$

Выходит, что сдвиг на $$k$$ позиций записывается как взвешенная сумма исходных синуса и косинуса. Поэтому модель может догадаться, что слово, стоящее «тремя позициями дальше», связано с исходным, даже если таких длинных последовательностей при обучении не встречала.

#### Во-вторых, расстояние между двумя позициями всюду выглядит одинаково
{: id="second-the-distance-between-any-two-time-steps-is-consistent-across-the-sequence"}

Знаменатель $$10000^{2i/d_{\text{model}}}$$ заставляет частоты убывать от пары к паре, и разные части вектора описывают позицию с разной подробностью. При малых $$i$$, то есть в начале вектора, знаменатель близок к единице, и аргумент синуса и косинуса быстро растёт вместе с $$pos$$. Колебания выходят частые, по ним можно различить даже соседей, скажем позиции 101 и 102. При больших $$i$$ знаменатель огромен, аргумент растёт медленно, и плавные колебания помогают различать далёкие друг от друга места: например, начало текста (позиции 1–100) и его середину (позиции 101–200).

#### В-третьих, у каждой позиции получается свой, неповторимый код
{: id="third-this-formula-yields-unique-encodings-for-each-position"}

Для этого синусы и косинусы чередуются: чётные элементы вектора заняты синусами, а нечётные косинусами. Будь там одни синусы, коды разных позиций могли бы случайно оказаться почти одинаковыми, ведь функция периодическая ($$\sin(pos)$$ и $$\sin(pos + 2\pi)$$ равны). Косинус по соседству эту симметрию нарушает, и сочетание $$\sin(f(pos))$$ и $$\cos(f(pos))$$ на разных частотах $$f$$ даёт каждой позиции $$pos$$ собственный вектор. А в сотнях измерений хватает места и смыслу слова, и его позиции, поэтому модель может научиться обрабатывать их порознь.

---

Сложить $$\text{Embedding} + PE$$ можно потому, что длина у эмбеддингов слов и у позиционных кодов одна и та же, $$d_{\text{model}}$$. Обучаемых параметров сложение не требует: модель получает общий сигнал, в котором смысл слова окрашен его местом. Градиенты проходят через сложение без искажений, ведь производная суммы равна сумме производных. Поэтому при обучении модель сама подстраивает и смысловые эмбеддинги, и то, как внимание пользуется сведениями о позиции, причём одно другому не мешает.

Можно взять и **обучаемые позиционные эмбеддинги**. Авторы исходной статьи предпочли синусоиды в расчёте на то, что с ними модель осилит последовательности длиннее тех, что встречались при обучении. В опытах оба варианта сыграли почти вничью.

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].detach()
        return self.dropout(x)
```

## Внимание во всех видах
{: id="attention-self-attention-multi-head-attention"}

### Пятьдесят экспертов за одним столом
{: id="attention"}

С помощью **внимания** модель взвешивает, насколько важен каждый элемент входной последовательности.

Строго говоря, это функция, которая принимает **запрос** и набор пар **ключ-значение**, а возвращает взвешенную сумму значений. Чем лучше запрос подошёл к ключу, тем больший вес получает соответствующее значение.

Представьте, что вы сидите за одним столом с 50 экспертами. Поначалу никто ничего не знает ни о себе, ни о других, и за время встречи каждому нужно выяснить:

* $$V$$ — что он сам знает (это его **значение**, value, то есть знания или мнение),
* $$K$$ — как лучше всего описать то, в чём он силён (это его **ключ**, key),
* $$Q$$ — как лучше всего спросить о том, что ему нужно (это его **запрос**, query).

С одними $$Q$$ и $$K$$ модель находила бы связи, но не могла бы превратить их в новые признаки. Матрица $$V$$ добавляет ей гибкости: теперь значения можно заново взвешивать в зависимости от контекста.

Допустим, вы один из этих экспертов, и у вас есть вопрос, то есть запрос:

> «Мне нужно чьё-нибудь мнение о японских автомобилях».

Вы оглядываетесь по сторонам. Перед каждым экспертом стоит табличка, на которой он коротко себя описал, и это его ключ:

* «Механик, чиню японские машины»
* «Повар, знаю толк в итальянской кухне»
* «Водитель, была Subaru»

Вы сверяете свой запрос с чужими ключами. Чем лучше ключ подошёл, тем внимательнее вы слушаете значение, то есть мнение этого эксперта. Самый большой вес, вероятно, достанется механику, водителю поменьше, а повар пока может помолчать.

По ходу обучения вы уточняете свой запрос. Может статься, в следующий раз окажется, что к японским автомобилям вы остыли и ищете теперь **итальянские швейные машинки**. И тут обнаруживается, что повар, который поначалу считал себя знатоком итальянской кухни, на самом деле прекрасно разбирается в швейных машинках.

Тогда вы меняете веса внимания и учитесь слушать того, кого следует.

---

### Самовнимание шаг за шагом
{: id="self-attention"}

**Самовниманием** называют тот вид внимания в трансформере, при котором запросы, ключи и значения берутся из одной и той же последовательности. В исходном трансформере работает **масштабированное внимание на скалярных произведениях** (scaled dot-product attention). Название внушительное, а шагов всего шесть:

1. **Строим запрос, ключ и значение.** Для каждого входного вектора $$x$$ (скажем, эмбеддинга слова) вычисляем три вектора:

$$Q = xW_q,\quad K = xW_k,\quad V = xW_v$$

Здесь $$W_q$$, $$W_k$$ и $$W_v$$ — обучаемые матрицы весов. Длина у $$Q$$ и $$K$$ должна быть одинаковой, её обозначают $$d_k$$.

2. **Считаем оценки.** Запрос $$Q_i$$, который принадлежит позиции $$i$$, скалярно умножаем на каждый из ключей $$K_j$$:

$$\text{score}(i, j) = Q_i \cdot K_j^T$$

3. **Масштабируем оценки.** Чем длиннее векторы, тем крупнее скалярные произведения. Чтобы они не разрастались, делим оценки на $$\sqrt{d_k}$$:

$$\text{scaled\_score}(i, j) = \frac{Q_i \cdot K_j^T}{\sqrt{d_k}}$$

4. **Применяем softmax.** Он превращает каждую строку оценок в доли, которые в сумме дают единицу:

$$\alpha_{ij} = \text{softmax}\left( \frac{Q_i \cdot K_j^T}{\sqrt{d_k}} \right)$$

Эти $$\alpha_{ij}$$ и есть веса внимания.

5. **Складываем значения с этими весами.** Каждый вектор значения $$V_j$$ умножаем на вес внимания $$\alpha_{ij}$$, а результаты суммируем:

$$\text{Attention}(Q_i, K, V) = \sum_j \alpha_{ij} V_j$$

6. **Получаем выходной вектор.** В нём собрано всё, что контекст может сообщить позиции $$i$$. Для целой последовательности все шаги укладываются в одну формулу:

$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right)V$$

На деле позиции друг друга не ждут: всё вычисляется параллельно, матричными операциями, поэтому внимание работает быстро и хорошо масштабируется.

---

### Зачем вниманию несколько голов
{: id="multi-head-attention"}

**Многоголовое внимание** (multi-head attention) развивает ту же мысль. Одна голова сосредоточена на связях какого-нибудь одного рода, например на синтаксисе или на смысле. Когда голов несколько, модель может следить сразу и за грамматическими связями, и за тем, к чему отсылают местоимения, и за перекличками смысла.

Пусть на вход подана матрица эмбеддингов $$X \in \mathbb{R}^{n \times d_{\text{model}}}$$, где $$n$$ — длина последовательности, а $$d_{\text{model}}$$ — длина эмбеддинга.

Для каждой головы $$h \in \{1, \dots, H\}$$ вход $$X$$, как и прежде, превращается в запросы, ключи и значения, только обучаемые матрицы у каждой головы свои:

$$Q_h = X W_h^Q,\quad K_h = X W_h^K,\quad V_h = X W_h^V$$

Обычно берут $$d_k = d_v = \frac{d_{\text{model}}}{H}$$, чтобы после склейки всех голов снова получилась исходная длина $$d_{\text{model}}$$.

Дальше каждая голова считает обычное внимание:

$$\text{Attention}_h(Q_h, K_h, V_h) = \text{softmax}\left( \frac{Q_h K_h^T}{\sqrt{d_k}} \right) V_h$$

Выходы всех $$H$$ голов склеиваются по последнему измерению:

$$\text{Concat}( \text{head}_1, \dots, \text{head}_H ) \in \mathbb{R}^{n \times (H \cdot d_v)}$$

Последний линейный слой возвращает склеенное к длине $$d_{\text{model}}$$:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O$$

где $$W^O \in \mathbb{R}^{(H \cdot d_v) \times d_{\text{model}}}$$ — обучаемая матрица весов этого последнего слоя.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q: [batch_size, num_heads, seq_len, head_dim]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        return output
        
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.W_o(attn_output)
        return output
```

## Полносвязная сеть, или Обдумать услышанное
{: id="feedforward"}

Внимание своё дело сделало: к тому, что известно о каждом токене, примешалось то, что знают остальные токены предложения. Теперь эти сведения нужно **обработать и уточнить для каждого токена в отдельности**.

Этим занята **полносвязная сеть** (feed-forward network, FFN), которая стоит после внимания в каждом слое энкодера и декодера.

Устроена она просто: два линейных преобразования, а между ними нелинейная функция активации, обычно **ReLU**. Получается маленькая нейросеть из двух слоёв.

Важно, что **применяется она к каждой позиции по отдельности**. *Одна и та же* сеть обрабатывает **каждый токен** последовательности **независимо** от остальных.

Внутренний слой такой сети обычно **шире** самой модели ($$d_{\text{model}}$$). В исходной статье *Attention Is All You Need* его ширина ($$d_{\text{ff}}$$) была **вчетверо больше** $$d_{\text{model}}$$: у базовой модели 2048 против 512. Встречаются и другие отношения, например двукратное.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.dropout(F.relu(self.linear1(x)))
        x = self.linear2(x)
        return x
```

## Энкодер читает
{: id="encoderlayer"}

Сильные модели, которые превращают одну последовательность в другую, по большей части состоят из **энкодера и декодера**.

**Энкодер** получает вход и строит его представление, то есть признаки.

Складывают его из **одинаковых слоёв**, поставленных друг на друга. В исходной статье таких слоёв **6**, но бывает и другое число. В каждом слое **две части**:

1. **Многоголовое самовнимание**
2. **Полносвязная сеть (FFN)**, о которой мы только что говорили

В обход каждой части проложена **остаточная связь**, а за ней следует **нормализация слоя**.

Остаточные связи помогают градиентам свободно проходить через очень глубокие модели при обучении и не дают растерять по дороге то, что было в исходной последовательности.

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, mask=None):
        # Self attention
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x
```

## Декодер пишет
{: id="decoderlayer"}

**Декодер** берёт представления, построенные энкодером, и вместе с остальными входами превращает их в **выходную последовательность**.

Он тоже сложен из **одинаковых слоёв**, и обычно их столько же, сколько в энкодере.

Две части каждого слоя нам уже знакомы, многоголовое самовнимание и полносвязная сеть. К ним добавляется **третья**, **перекрёстное внимание** (encoder-decoder attention). С его помощью декодер сосредоточивается на нужных местах входной последовательности, а точнее, на том, что из неё сделал энкодер.

Самовнимание в декодере **изменено**: ни одной позиции нельзя смотреть на **будущие**, иначе модель подглядывала бы в ответ. За этим следит **маска**, которая перед softmax заменяет оценки запрещённых связей на $$-\infty$$ (в коде её заменяет минус миллиард). Поэтому предсказание для позиции $$i$$ зависит только от уже известных выходов на позициях меньше $$i$$.

Вокруг каждой части, как и в энкодере, стоят **остаточная связь** и **нормализация слоя**.

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, enc_output, src_mask, tgt_mask):
        # Self attention (маскированное)
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Cross attention (с выходом энкодера)
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x
```

## Трансформер целиком
{: id="transformer"}

Все части готовы: энкодер, декодер, внимание и позиционное кодирование. Остаётся соединить их в одну модель, которую можно обучать на парах последовательностей, скажем на тексте и его переводе.

И **энкодер**, и **декодер** построены как **стопка из `num_layers` слоёв**. Каждый `EncoderLayer` понемногу уточняет представление входа: самовнимание ловит связи по всей последовательности, полносвязная сеть вносит нелинейность, а остаточные связи с нормализацией не дают вычислениям пойти вразнос.

Каждый `DecoderLayer` делает то же, только частей в нём три: самовнимание с маской, перекрёстное внимание к выходу энкодера и полносвязная сеть. От слоя к слою представление становится точнее, как будто модель снова и снова перечитывает данные, всякий раз на новом уровне абстракции.

**Последний слой** `fc_out` превращает вектор длины $$d_{\text{model}}$$ в вектор длиной со словарь выходного языка. Числа в нём называют **логитами**. Это оценки всех токенов словаря, пока ещё не нормированные:

$$\text{output} = W_{\text{out}} \cdot \text{dec\_output} + b_{\text{out}}$$

Softmax (в коде его не видно, он спрятан в функции потерь) превращает логиты в распределение вероятностей по всему словарю, и по этому распределению выбирают следующий токен.

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, num_layers=6):
        super().__init__()
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout=0.1)
        
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads) for _ in range(num_layers)])
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_emb = self.positional_encoding(self.encoder_embedding(src))
        enc_output = src_emb
        for layer in self.encoder_layers:
            enc_output = layer(enc_output, src_mask)
        
        tgt_emb = self.positional_encoding(self.decoder_embedding(tgt))
        dec_output = tgt_emb
        for layer in self.decoder_layers:
            dec_output = layer(dec_output, enc_output, src_mask, tgt_mask)
        
        output = self.fc_out(dec_output)
        return output
```

## Проверяем, что всё работает (просто запустите)
{: id="testing-transformer-just-run-it"}

```python
def test_transformer():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    src_vocab_size = 100
    tgt_vocab_size = 100
    num_layers = 2

    # Generate synthetic data
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))
    
    # Generate masks (example)
    src_mask = torch.ones(batch_size, 1, 1, seq_len)  # No masking
    tgt_mask = torch.tril(torch.ones(seq_len, seq_len)).expand(batch_size, 1, seq_len, seq_len)  # Causal mask

    # Initialize the model
    transformer = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )

    print("=" * 50)
    print("1. Positional Encoding Test")
    pe = PositionalEncoding(d_model, dropout=0.1)
    x = torch.randn(1, seq_len, d_model)
    print(f"Before PE: mean={x.mean().item():.4f}, std={x.std().item():.4f}")
    x_pe = pe(x)
    print(f"After PE: mean={x_pe.mean().item():.4f}, std={x_pe.std().item():.4f}")
    print(f"PE Shape: {x_pe.shape} (should be [1, {seq_len}, {d_model}])")

    print("\n2. Multi-Head Attention Test")
    mha = MultiHeadAttention(d_model, num_heads)
    q = k = v = torch.randn(batch_size, seq_len, d_model)
    attn_output = mha(q, k, v)
    print(f"Attention output shape: {attn_output.shape} (should match {q.shape})")
    print(f"Max value: {attn_output.max().item():.4f}")
    print(f"Min value: {attn_output.min().item():.4f}")

    print("\n3. Encoder Layer Test")
    encoder_layer = EncoderLayer(d_model, num_heads)
    enc_input = torch.randn(batch_size, seq_len, d_model)
    enc_output = encoder_layer(enc_input)
    print(f"Encoder output shape: {enc_output.shape} (should match {enc_input.shape})")
    print(f"Data changed: {torch.allclose(enc_input, enc_output, atol=1e-4)} (should be False)")

    print("\n4. Decoder Layer Test")
    decoder_layer = DecoderLayer(d_model, num_heads)
    dec_input = torch.randn(batch_size, seq_len, d_model)
    dec_output = decoder_layer(dec_input, enc_output, src_mask, tgt_mask)
    print(f"Decoder output shape: {dec_output.shape} (should match {dec_input.shape})")
    print(f"Output norm: {dec_output.norm().item():.4f}")

    print("\n5. Full Transformer Test")
    print("Input data:")
    print(f"src: {src.shape} (max={src.max().item()}, min={src.min().item()})")
    print(f"tgt: {tgt.shape} (max={tgt.max().item()}, min={tgt.min().item()})")

    output = transformer(src, tgt, src_mask, tgt_mask)
    print("\nOutput shape check:")
    print(f"Expected shape: ({batch_size}, {seq_len}, {tgt_vocab_size})")
    print(f"Actual shape:   {output.shape}")

    print("\nGradient check:")
    dummy_loss = output.sum()
    dummy_loss.backward()
    has_gradients = any(p.grad is not None for p in transformer.parameters())
    print(f"Gradients computed: {has_gradients} (should be True)")

    print("\n6. Model Parameters Check:")
    total_params = sum(p.numel() for p in transformer.parameters())
    print(f"Total parameters: {total_params}")
    print(f"Encoder embedding params: {sum(p.numel() for p in transformer.encoder_embedding.parameters())}")
    print(f"Decoder embedding params: {sum(p.numel() for p in transformer.decoder_embedding.parameters())}")

    print("\nTest completed!")
```

{% endraw %}
