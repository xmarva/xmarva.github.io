---
layout: term
permalink: /ru/glossary/adapter/
term: adapter
title: Адаптеры и PEFT
aka: Parameter-efficient fine-tuning, экономное дообучение
seo_title: Адаптеры и PEFT, куда встают и сколько весят
seo_description: "Что такое адаптер и PEFT. Куда LoRA, адаптеры, (IA)³, BitFit, prefix и prompt tuning ставят свои веса, сколько их и какая выходит точность. С кодом на PyTorch."
answer: "Адаптер — это маленькая сеть, которую вставляют в готовую модель, чтобы научить её новой задаче. Учится только эта вставка, а сама модель остаётся прежней. Такие экономные способы, при которых обучают пару процентов весов, а то и меньше, объединяют под именем PEFT."
play:
  text: текст
  attention: Внимание
  feedforward: Полносвязная сеть
  head: Классификатор
  trained: Обучаемых весов
  share: Доля от модели
  accuracy: Точность на SST-2
  methods:
    - { id: full, name: Вся модель, trained: 109483778, share: "100", score: "91.4", what: "Полное дообучение. Учится каждая матрица, и для каждой задачи получается своя копия модели." }
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "Рядом с матрицами, которые вычисляют запросы и значения внимания, стоит по две узкие матрицы. Их произведение прибавляют к большой матрице как поправку." }
    - { id: adapters, name: Адаптеры, trained: 2379264, share: "2.13", score: "90.9", what: "После внимания и после полносвязной сети вставлено по бутылочному горлышку. Оно сжимает 768 чисел до 64 и разворачивает обратно." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "Новых весов нет. Учатся только смещения, то есть числа, которые слой прибавляет после умножения на матрицу. Они были в каждом слое и раньше." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Три вектора на слой. На них умножают ключи, значения и числа в середине полносвязной сети, и одни сигналы становятся сильнее, а другие слабее." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "К ключам и значениям каждого слоя приписано по двадцать выученных векторов." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Двадцать выученных векторов стоят перед текстом. Внутри модели всё как было." }
    - { id: head, name: Только выход, trained: 0, share: "0", score: "85.9", what: "Модель заморожена. Учится только классификатор, который стоит после неё." }
  note: Показан один из двенадцати слоёв языковой модели bert-base. Точность измерена на наборе SST-2, где модель решает, хвалит отзыв фильм или ругает. Выберите метод, и загорятся места, куда он ставит свои веса. Классификатор на выходе учится всегда, поэтому в счёт не идёт.
lessons:
  - url: /blog/2025/adapters/
    why: "Все эти методы в коде и в одном сравнении"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "Самый популярный из них, подробно"
sources:
  - "Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). ICML."
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., & Raffel, C. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). NeurIPS."
  - "Ben-Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). ACL."
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv."
near: [lora, ia3, qlora, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-adapter.png
og_image_alt: Адаптеры и PEFT, куда встают и сколько весят
last_modified_at: 2026-12-30
---

{% include glossary/adapter.liquid %}

## Как устроен адаптер

Каждое слово внутри модели записано вектором, списком чисел. У bert-base, небольшой модели для чтения текстов, их 768. Адаптер перехватывает вектор по пути, сжимает до 64 чисел, разворачивает обратно и прибавляет к исходному.

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

Вектор $$h$$ сжимает матрица $$W_{\text{down}}$$, разворачивает $$W_{\text{up}}$$, а между ними стоит [функция активации](/glossary/activation-functions/) $$\sigma$$. В начале обучения в $$W_{\text{up}}$$ одни нули, поэтому адаптер ничего не добавляет, и модель работает как раньше.

```python
import torch
import torch.nn.functional as F
from torch import nn


class Adapter(nn.Module):
    def __init__(self, d=768, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)  # adds nothing until training moves it
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))


adapter = Adapter()
h = torch.randn(1, 9, 768)
print(torch.equal(adapter(h), h))
one = sum(p.numel() for p in adapter.parameters())
print(one, "in one adapter,", 24 * one, "in the 12 layers of BERT")
```

<pre class="gl-out" markdown="0"><code>True
99136 in one adapter, 2379264 in the 12 layers of BERT</code></pre>

*True* значит, что необученный адаптер вернул вектор нетронутым. Во второй строке число весов, 99 136 в одном адаптере и 2 379 264 во всех двенадцати слоях BERT.

В статье Нила Хоулсби, откуда взята эта схема, таких адаптеров два на слой. Один стоит после [внимания](/glossary/self-attention/), с помощью которого слова обмениваются сведениями, другой после полносвязной сети, которая обрабатывает каждое слово отдельно. Сразу после каждого из них к результату прибавляют вход этой части слоя (это [остаточная связь](/glossary/residual-connection/)) и выравнивают числа в векторе (это нормализация).

## Методы PEFT и их точность

Вставлять новый слой не обязательно, другие методы пристраивают свои веса иначе. Запросы, ключи и значения в таблице — это [три вектора](/glossary/query-key-value/), которые внимание вычисляет для каждого слова.

| Метод | Куда ставит веса | Обучаемых | Точность |
|---|---|---|---|
| Вся модель | везде | 110 млн | 91,4 % |
| [LoRA](/glossary/lora/), ранг 8 | рядом с запросами и значениями | 294 912 | 90,9 % |
| Адаптеры, два на слой | после внимания и после полносвязной сети | 2 379 264 | 90,9 % |
| BitFit | в смещения, слагаемые, которые в каждом слое уже есть | 102 144 | 90,2 % |
| [(IA)³](/glossary/ia3/) | множители у ключей, у значений и в полносвязной сети | 55 296 | 89,6 % |
| Prefix tuning | перед ключами и значениями | 368 640 | 88,3 % |
| [Prompt tuning](/glossary/prompt-tuning/) | перед текстом | 15 360 | 85,5 % |

Здесь bert-base училась отличать хорошие отзывы о фильмах от плохих (набор SST-2). Она прошла по 10 000 предложений три раза, то есть три эпохи, а точность усреднена по трём запускам. Полное дообучение заняло 97 секунд и 2,28 ГиБ видеопамяти, LoRA 48 секунд и 1,26 ГиБ.

## Какую библиотеку взять

В [`peft`](https://huggingface.co/docs/peft) от Hugging Face живут LoRA, (IA)³, prefix и prompt tuning. За адаптерами в узком смысле слова идите в [`adapters`](https://docs.adapterhub.ml) от AdapterHub.

```python
import adapters
from transformers import BertConfig, BertModel

model = BertModel(BertConfig())  # bert-base, untrained
adapters.init(model)
model.add_adapter("sst2", config="double_seq_bn")  # two in every layer, as in the paper
model.train_adapter("sst2")  # freezes everything else
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

<pre class="gl-out" markdown="0"><code>1789056</code></pre>

Весов вышло меньше, чем в таблице, потому что библиотека по умолчанию сжимает вектор до 48 чисел, а мы сжимали до 64.

В старых примерах встречается `from transformers.adapters import AdapterConfig`. Сейчас этот импорт падает с ModuleNotFoundError, потому что адаптеры переехали в отдельную библиотеку `adapters`. Пишите `from adapters import AdapterConfig`.
