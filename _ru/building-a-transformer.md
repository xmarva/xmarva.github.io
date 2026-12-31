---
layout: post
lang: ru
permalink: /ru/blog/2025/building-a-transformer/
title: "Собираем трансформер на PyTorch слой за слоем"
date: 2025-03-07 15:00:00
last_updated: 2026-10-31
description: "Трансформер читает всё предложение сразу, а не слово за словом. Собираем его по частям, от внимания до энкодера и декодера, и проверяем каждую"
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

Прежние нейросети, RNN и LSTM, читали последовательность так, как мы читаем книгу: по одному элементу, от начала к концу. Трансформер, описанный в 2017 году в статье *Attention Is All You Need*, с этим покончил. Он обрабатывает всю последовательность сразу, параллельно, и потому учится гораздо быстрее.

Помогает ему в этом **самовнимание**: каждое слово может обратиться к любому другому, где бы то ни стояло. На этой архитектуре выросли BERT и GPT. Соберём её слой за слоем.

Для начала установим и импортируем библиотеки. Вникать в эти две ячейки необязательно: самой модели понадобятся только `torch` и `math`.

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

Трансформер работает с числами, поэтому текст сначала разбивают на токены (подробнее об этом в статье о токенизации), а каждый токен превращают в вектор. Такой вектор называется **эмбеддингом**: это набор чисел, в котором записан смысл слова или его части.

RNN и LSTM порядок слов доставался даром, ведь они шли по элементам один за другим. Трансформер читает всё сразу, и порядок ему никто не дарит. Без сведений о позиции он не отличил бы «dog bites man» («собака кусает человека») от «man bites dog», где всё наоборот.

Сообщить модели, где какое слово стоит, поручено **позиционному кодированию** (positional encoding). К эмбеддингу каждого токена прибавляют особый сигнал той же длины, который зависит от места в последовательности. С такой добавкой «кошка» на позиции 1 отличается от «кошки» на позиции 5. Сигнал вычисляют по формуле, в которой соединились синусы и косинусы разных частот:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

где $$pos$$ — позиция, $$d_{\text{model}}$$ — длина эмбеддинга, а $$i$$ — номер пары элементов вектора.

### Чем хороша эта странная формула
{: id="why-does-this-strange-formula-encode-relative-positions"}

#### С ней видно, как далеко слова стоят друг от друга
{: id="first-the-model-can-generalize-to-sequences-longer-than-those-seen-during-training"}

Если сигнал для позиции $$pos$$ построен из синуса и косинуса, то сигнал для позиции $$pos + k$$ можно составить из тех же самых значений. Достаточно вспомнить школьную формулу синуса суммы:

$$\sin(pos + k) = \sin(pos)\cos(k) + \cos(pos)\sin(k)$$

Сдвиг на $$k$$ позиций записывается как взвешенная сумма исходных синуса и косинуса, причём веса зависят только от $$k$$. Поэтому «тремя позициями дальше» выглядит для модели одинаково и в начале текста, и в конце. Авторы статьи надеялись, что благодаря этому она осилит и последовательности длиннее тех, что встречались при обучении. (В нашем коде предел всё-таки есть, `max_len=5000`.)

#### Разные части вектора видят позицию с разной подробностью
{: id="second-the-distance-between-any-two-time-steps-is-consistent-across-the-sequence"}

Знаменатель $$10000^{2i/d_{\text{model}}}$$ заставляет частоты убывать от пары к паре. В начале вектора, при малых $$i$$, он близок к единице, колебания частые, и по ним можно различить даже соседей, скажем позиции 101 и 102. К середине вектора волна растягивается на сотни позиций. Соседей по ней не отличить, а вот первую сотню позиций от второй можно. В самом конце она длиннее ещё в сто раз.

#### У каждой позиции получается свой код
{: id="third-this-formula-yields-unique-encodings-for-each-position"}

Одного синуса мало: на каждом подъёме и на каждом спуске волны он принимает одни и те же значения. Косинус в этих двух точках разный, и вместе они указывают место на волне точно. А частот много, и повторить всё сочетание целиком другой позиции не удаётся.

---

Обучаемых параметров такое сложение не требует. Можно, впрочем, взять и **обучаемые позиционные эмбеддинги**: в опытах авторов оба варианта сыграли почти вничью.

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

Слой `Dropout` здесь и дальше при обучении случайно обнуляет часть чисел, чтобы модель не заучивала примеры.

## Внимание во всех видах
{: id="attention-self-attention-multi-head-attention"}

### Пятьдесят экспертов за одним столом
{: id="attention"}

Представьте, что вы сидите за одним столом с 50 экспертами, и у каждого есть вопрос к остальным. Ваш вопрос такой:

> «Мне нужно чьё-нибудь мнение о японских автомобилях».

Это ваш **запрос** (query, $$Q$$). Перед каждым экспертом стоит табличка, на которой он коротко себя описал, и это его **ключ** (key, $$K$$). На одной написано «Механик, чиню японские машины», на другой «Повар, знаю толк в итальянской кухне», на третьей «Водитель, была Subaru». А то, что эксперт скажет, если его спросить, это его **значение** (value, $$V$$).

Вы сверяете свой запрос с чужими ключами. Чем лучше ключ подошёл, тем внимательнее вы слушаете. Самый большой вес, вероятно, достанется механику, водителю поменьше, а повар пока может помолчать. Из услышанного, взвешенного таким образом, и складывается ваш ответ.

Так же устроено **внимание**: функция принимает запрос и набор пар ключ-значение, а возвращает взвешенную сумму значений.

Запросы и таблички модель учится составлять сама. Может статься, по ходу обучения повар перепишет свою табличку, потому что выяснится, что лучше всего он разбирается в швейных машинках.

---

### Самовнимание шаг за шагом
{: id="self-attention"}

**Самовниманием** называют внимание, при котором запросы, ключи и значения берутся из одной и той же последовательности: каждое слово расспрашивает своих же соседей. В исходном трансформере работает **масштабированное внимание на скалярных произведениях** (scaled dot-product attention). Название внушительное, а шагов немного.

Для каждого входного вектора $$x$$ (скажем, эмбеддинга слова) вычисляем запрос, ключ и значение:

$$Q = xW_q,\quad K = xW_k,\quad V = xW_v$$

Здесь $$W_q$$, $$W_k$$ и $$W_v$$ — обучаемые матрицы весов. Длина у $$Q$$ и $$K$$ должна быть одинаковой, её обозначают $$d_k$$.

Запрос $$Q_i$$, который принадлежит позиции $$i$$, скалярно умножаем на каждый из ключей $$K_j$$. Чем больше произведение, тем лучше ключ подошёл:

$$\text{score}(i, j) = Q_i \cdot K_j^T$$

Чем длиннее векторы, тем крупнее скалярные произведения, а при больших оценках softmax на следующем шаге отдаст почти весь вес одному слову и модель перестанет учиться. Поэтому делим оценки на $$\sqrt{d_k}$$:

$$\text{scaled\_score}(i, j) = \frac{Q_i \cdot K_j^T}{\sqrt{d_k}}$$

Softmax превращает каждую строку оценок в доли, которые в сумме дают единицу. Это и есть веса внимания:

$$\alpha_{ij} = \text{softmax}\left( \frac{Q_i \cdot K_j^T}{\sqrt{d_k}} \right)$$

Остаётся сложить значения $$V_j$$ с этими весами:

$$\text{Attention}(Q_i, K, V) = \sum_j \alpha_{ij} V_j$$

Получился новый вектор для позиции $$i$$, в котором собрано всё, что ей сообщил контекст. Для целой последовательности все шаги укладываются в одну формулу:

$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right)V$$

Позиции друг друга не ждут: всё это матричные операции, и вычисляются они параллельно.

---

### Зачем вниманию несколько голов
{: id="multi-head-attention"}

Одному слову бывает нужно спросить о разном: с каким глаголом оно согласовано, к чему отсылает местоимение рядом. Поэтому внимание заводят в нескольких экземплярах, **головах**, и каждая учится задавать свои вопросы. Всё вместе называется **многоголовым вниманием** (multi-head attention).

Пусть на вход подана матрица эмбеддингов $$X \in \mathbb{R}^{n \times d_{\text{model}}}$$, где $$n$$ — длина последовательности, а $$d_{\text{model}}$$ — длина эмбеддинга. Для каждой головы $$h \in \{1, \dots, H\}$$ вход $$X$$, как и прежде, превращается в запросы, ключи и значения, только обучаемые матрицы у каждой головы свои:

$$Q_h = X W_h^Q,\quad K_h = X W_h^K,\quad V_h = X W_h^V$$

Обычно берут $$d_k = d_v = \frac{d_{\text{model}}}{H}$$, чтобы после склейки всех голов снова получилась исходная длина $$d_{\text{model}}$$. Дальше каждая голова считает обычное внимание, то самое, что выше. Выходы всех $$H$$ голов склеиваются по последнему измерению:

$$\text{Concat}( \text{head}_1, \dots, \text{head}_H ) \in \mathbb{R}^{n \times (H \cdot d_v)}$$

Последний линейный слой перемешивает то, что узнали разные головы, и возвращает вектор длины $$d_{\text{model}}$$:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O$$

где $$W^O \in \mathbb{R}^{(H \cdot d_v) \times d_{\text{model}}}$$ — обучаемая матрица весов этого последнего слоя.

В коде матрицы всех голов сложены в одну большую, `W_q`, `W_k` и `W_v`, а на головы результат разрезает `view`:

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

Токены расспросили соседей. Теперь каждому нужно обдумать услышанное в одиночку. Этим занята **полносвязная сеть** (feed-forward network, FFN), которая стоит после внимания в каждом слое энкодера и декодера.

Устроена она просто: два линейных преобразования, а между ними нелинейная функция активации, обычно **ReLU**, которая заменяет отрицательные числа нулём. Одна и та же сеть обрабатывает каждый токен независимо от остальных.

Внутренний слой у неё обычно **шире** самой модели. В исходной статье *Attention Is All You Need* его ширина ($$d_{\text{ff}}$$) была вчетверо больше $$d_{\text{model}}$$: у базовой модели 2048 против 512.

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

Исходный трансформер переводил с языка на язык и состоял из двух половин. **Энкодер** читает входную последовательность и строит для каждого токена вектор, в котором учтён контекст. **Декодер** по этим векторам пишет ответ.

Энкодер складывают из одинаковых слоёв, поставленных друг на друга, в исходной статье их 6. В каждом слое две уже знакомые нам части: многоголовое самовнимание и полносвязная сеть.

В обход каждой части проложена **остаточная связь**: вход части прибавляется к её выходу. Так градиентам легче пройти через глубокую модель при обучении, а то, что было в исходной последовательности, не теряется по дороге. За сложением следует **нормализация слоя**, которая держит числа в разумных пределах.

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

Маска `src_mask` закрывает от внимания пустые токены, которыми дополняют короткие предложения.

## Декодер пишет
{: id="decoderlayer"}

Декодер тоже сложен из одинаковых слоёв, и обычно их столько же, сколько в энкодере. К самовниманию и полносвязной сети в каждом добавляется третья часть, **перекрёстное внимание** (encoder-decoder attention). Запросы в нём берутся у декодера, а ключи и значения у энкодера. Так декодер, выбирая очередное слово перевода, смотрит на нужные места исходного текста.

Самовнимание в декодере изменено: ни одной позиции нельзя смотреть на будущие, иначе модель подглядывала бы в ответ. За этим следит **маска**, которая перед softmax заменяет оценки запрещённых связей на $$-\infty$$ (в коде вместо бесконечности стоит минус миллиард). Передать её нужно самим, как в проверке в конце статьи.

Саму себя позиция видит, поэтому при обучении вход декодера ещё и сдвигают на один токен вправо, а в начало ставят `<BOS>`. Тогда предсказание для позиции $$i$$ зависит только от уже известных выходов на позициях меньше $$i$$.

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

Остаётся соединить всё в одну модель, которую можно обучать на парах последовательностей, скажем на тексте и его переводе. И энкодер, и декодер построены как стопка из `num_layers` слоёв, `EncoderLayer` и `DecoderLayer`.

**Последний слой** `fc_out` превращает вектор длины $$d_{\text{model}}$$ в вектор длиной со словарь выходного языка. Числа в нём называют **логитами**. Это оценки всех токенов словаря, пока ещё не нормированные:

$$\text{output} = W_{\text{out}} \cdot \text{dec\_output} + b_{\text{out}}$$

Softmax превращает логиты в распределение вероятностей по всему словарю, и по этому распределению выбирают следующий токен. В коде его нет: при обучении softmax берёт на себя функция потерь, например `nn.CrossEntropyLoss`.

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

## Проверяем размеры (просто запустите)
{: id="testing-transformer-just-run-it"}

Прогоним через каждую часть случайные числа и посмотрим, те ли размеры получаются на выходе. Переводить модель ещё не умеет, её никто не обучал:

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
