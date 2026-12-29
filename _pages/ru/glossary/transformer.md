---
layout: term
permalink: /ru/glossary/transformer/
term: transformer
title: Трансформер
aka: Transformer, архитектура языковых моделей
seo_title: Трансформер простыми словами, как устроены нейросети
seo_description: "Как устроен трансформер, из чего состоит его блок и что GPT-2 думает после каждого слоя. Интерактивная картинка, рабочий код блока и история архитектуры."
answer: Трансформер — это нейросеть из одинаковых блоков, поставленных друг на друга. В каждом блоке слова сначала обмениваются сведениями друг с другом, а потом каждое обрабатывается отдельно. На этом устройстве держатся GPT, Llama, Qwen и почти всё, что сегодня пишет и переводит.
play:
  names: [Башня, Утро, Противоположность]
  block: Блок
  says:
    - - { from: 1, text: "Пока одна грамматика. После of чаще всего идёт the, вот она его и ставит." }
      - { from: 6, text: "Проступает география. Англия, Рим, Лондон, а Парижа всё ещё нет." }
      - { from: 10, text: "Лондон впереди, но Париж дышит ему в спину." }
      - { from: 11, text: "Париж обошёл Лондон на волосок и до конца не уступил." }
    - - { from: 1, text: "О завтраке речи нет, одна привычка к артиклям." }
      - { from: 5, text: "Пошли прилагательные. Сухой, лёгкий, белый, будто выбирают вино." }
      - { from: 6, text: "Наконец напитки, и первым подают чай." }
      - { from: 8, text: "Кофе обогнал чай и первенства больше не отдаст." }
    - - { from: 1, text: "Модель тянет время и подставляет слова, которые годятся куда угодно." }
      - { from: 9, text: "Вопрос наконец понят. «Холодный» и «прохладнее» идут голова в голову." }
      - { from: 11, text: "Холодный. А в последнем блоке уверенности почему-то поубавится." }
  note: Пять самых вероятных следующих слов, если остановить GPT-2 на полпути и спросить, что она думает. После каждого из двенадцати блоков вектор последнего слова сразу переводили в вероятности следующего слова. Числа настоящие.
draw:
  label: "Один блок трансформера. Слова проходят через внимание и через полносвязную сеть, и мимо каждой из них ведёт обходной путь."
  words: слова
  vectors: векторы
  attention: внимание
  together: слова вместе
  network: сеть
  alone: каждое само
  next: следующее
  word: слово
  times: и так 12 раз
  note: Один блок. Пунктиром показан обходной путь, по нему слово идёт дальше таким, каким пришло, а внимание и сеть только добавляют к нему своё.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Все детали по очереди, а в конце модель-переводчик, собранная своими руками"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Настоящая GPT-2 внутри, с весами и всеми двенадцатью блоками"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Phuong, M., & Hutter, M. (2022). [Formal algorithms for transformers](https://arxiv.org/abs/2207.09238). arXiv."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
near: [self-attention, feed-forward, residual-connection, positional-encoding, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-transformer.png
og_image_alt: Трансформер простыми словами, как устроены нейросети
last_modified_at: 2026-12-29
---

{% include glossary/transformer.liquid %}

## Что происходит внутри блока

{% include glossary/transformer-block.liquid %}

Слово приходит в блок вектором, строкой из 768 чисел, если это GPT-2. Дальше у него две остановки.

**[Внимание](/glossary/self-attention/)** собирает сведения у соседей. Местоимение находит своё существительное, глагол находит того, кто всё это натворил. Это единственное место во всём трансформере, где слова узнают друг о друге.

**Полносвязная сеть** работает с каждым словом отдельно. Она расширяет вектор вчетверо, пропускает через [функцию активации](/glossary/activation-functions/) и сжимает обратно. Почти половина весов GPT-2 лежит здесь, и многие знания о мире, судя по всему, тоже.

Важно, что ни внимание, ни сеть не заменяют вектор новым. Они прибавляют к нему поправку. Поэтому слово «чашка» после двенадцатого блока остаётся чашкой, просто за дорогу обрастает подробностями: утренняя, с чем-то горячим, скорее всего с кофе.

## Блок целиком

Вот он весь, строк на двадцать. Чтобы убедиться, что ничего не забыто, вложим в него веса первого блока настоящей GPT-2 и сравним ответы.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

class Block(nn.Module):
    def __init__(self, width=768, heads=12):
        super().__init__()
        self.heads = heads
        self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.wide = nn.Linear(width, 4 * width)
        self.back = nn.Linear(4 * width, width)

    def attention(self, x):                 # the words look at each other
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(0, 1)
                   for part in self.qkv(x).chunk(3, -1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(mixed.transpose(0, 1).flatten(-2))

    def network(self, x):                   # each one thinks alone
        return self.back(F.gelu(self.wide(x), approximate="tanh"))

    def forward(self, x):                   # both only add to the word
        x = x + self.attention(self.ln_1(x))
        return x + self.network(self.ln_2(x))

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").transformer
theirs, ours = gpt2.h[0], Block()
pairs = [(ours.ln_1, theirs.ln_1), (ours.ln_2, theirs.ln_2),
         (ours.qkv, theirs.attn.c_attn), (ours.out, theirs.attn.c_proj),
         (ours.wide, theirs.mlp.c_fc), (ours.back, theirs.mlp.c_proj)]
for mine, other in pairs:                   # GPT-2 stores its weight matrices transposed
    mine.weight.data = other.weight.data.t().contiguous()
    mine.bias.data = other.bias.data

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Every morning I drink a cup of"
ids = tokenizer(text, return_tensors="pt").input_ids[0]
with torch.no_grad():
    x = gpt2.wte(ids) + gpt2.wpe(torch.arange(len(ids)))
    a, b = ours(x), theirs(x[None])[0].squeeze(0)
apart = (a - b).abs().max()
print(f"numbers up to {a.abs().max():.0f}, apart by {apart:.0e}")
print(f"weights in a block: {sum(p.numel() for p in ours.parameters()):,}")
```

<pre class="gl-out" markdown="0"><code>numbers up to 83, apart by 8e-06
weights in a block: 7,087,872</code></pre>

Наш блок сравнили с готовым. Числа в ответе доходят до 83, а разошлись ответы самое большее на восемь миллионных. Весов в одном блоке чуть больше семи миллионов.

Двенадцать таких блоков, на входе таблица [эмбеддингов](/glossary/embedding/), где у каждого токена и у каждой позиции свой вектор, а на выходе [softmax](/glossary/softmax/). Вот и вся GPT-2.

## Куда уходят веса

| Часть GPT-2 | Весов, млн | Доля |
|---|---|---|
| Полносвязные сети | 56,7 | 46 % |
| Векторы токенов | 38,6 | 31 % |
| Внимание | 28,3 | 23 % |
| Векторы позиций | 0,8 | 1 % |

Архитектура прославилась вниманием, но больше всего весов у неё в полносвязных слоях. В больших моделях перекос ещё заметнее. Поэтому именно эти слои делят на несколько меньших сетей, которые называют [экспертами](/blog/2026/mixture-of-experts/).

## Почему он всех победил

До 2017 года тексты читали рекуррентные сети, по слову за раз, слева направо. К концу длинной фразы начало успевало выветриться, а видеокарта, созданная делать тысячу дел сразу, скучала без работы.

Трансформер берёт весь текст разом. Порядок слов он при этом теряет, и его приходится возвращать [отдельной подсказкой](/glossary/positional-encoding/). Зато каждое слово может напрямую посмотреть на любое другое, и всё считается параллельно. Базовая модель из статьи «Attention is all you need», в которой в 2017 году и появился трансформер, училась переводить двенадцать часов на восьми видеокартах, большая — три с половиной дня. По тем временам это было неприлично быстро.

## Три семейства

| | Что видит слово | Чем занимается | Пример |
|---|---|---|---|
| Энкодер | весь текст | понимает и ищет | BERT |
| Декодер | только то, что слева | пишет | GPT, Llama |
| Энкодер с декодером | весь оригинал, а в своём тексте только то, что слева | переводит, пересказывает | T5, Whisper |
