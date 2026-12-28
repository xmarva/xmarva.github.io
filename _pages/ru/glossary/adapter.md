---
layout: term
permalink: /ru/glossary/adapter/
term: adapter
title: Адаптеры и PEFT
aka: Parameter-efficient fine-tuning, экономное дообучение
seo_title: Адаптеры и PEFT, куда встают и сколько весят
seo_description: "Что такое адаптер и PEFT. Куда LoRA, адаптеры, (IA)³, BitFit, prefix и prompt tuning ставят свои веса, сколько их и какая выходит точность. С кодом на PyTorch."
answer: Адаптер — маленькая сеть, которую вставляют в готовую модель и обучают вместо неё. Такие способы дообучения объединяют под именем PEFT. Все они обучают пару процентов весов, а то и меньше, а сама модель остаётся прежней.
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
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "К матрицам запросов и значений пристроено по две узкие. Их произведение служит поправкой." }
    - { id: adapters, name: Адаптеры, trained: 2379264, share: "2.13", score: "90.9", what: "После внимания и после полносвязной сети вставлено по бутылочному горлышку. Оно сжимает 768 чисел до 64 и разворачивает обратно." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "Новых весов нет. Учатся одни смещения, которые и так были в каждом слое." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Три вектора на слой. Они усиливают и приглушают ключи, значения и середину полносвязной сети." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "К ключам и значениям каждого слоя приписано по двадцать выученных векторов." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Двадцать выученных векторов стоят перед текстом. Внутри модели всё как было." }
    - { id: head, name: Только выход, trained: 0, share: "0", score: "85.9", what: "Модель заморожена. Учится только классификатор, который стоит после неё." }
  note: Один из двенадцати слоёв bert-base. Выберите метод, и загорятся места, куда он ставит свои веса. Классификатор на выходе учится всегда, поэтому в счёт не идёт.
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
last_modified_at: 2026-12-28
---

{% include glossary/adapter.liquid %}

## Как устроен адаптер

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

Вектор из 768 чисел сжимают до 64, пропускают через нелинейность и разворачивают обратно. Сам вектор идёт в обход и складывается с тем, что вышло. Матрица $$W_{\text{up}}$$ начинается с нулей, и первый шаг обучения застаёт модель такой, какой она была.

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

В статье Нила Хоулсби таких адаптеров два на слой, один после внимания, другой после полносвязной сети. Оба стоят до сложения с обходной связью и до нормализации.

## Какие бывают методы

| Метод | Куда ставит веса | Обучаемых | Точность |
|---|---|---|---|
| Вся модель | везде | 109 млн | 91,4 % |
| LoRA, ранг 8 | рядом с запросами и значениями | 294 912 | 90,9 % |
| Адаптеры, два на слой | после внимания и после сети | 2 379 264 | 90,9 % |
| BitFit | в смещения, которые уже есть | 102 144 | 90,2 % |
| (IA)³ | множители у ключей, значений и в сети | 55 296 | 89,6 % |
| Prefix tuning | перед ключами и значениями | 368 640 | 88,3 % |
| Prompt tuning | перед текстом | 15 360 | 85,5 % |

Это bert-base после трёх эпох на 10 000 предложений из SST-2, среднее по трём запускам. Полное дообучение заняло 97 секунд и 2,28 ГиБ видеопамяти, LoRA 48 секунд и 1,26 ГиБ.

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

В старых примерах встречается `from transformers.adapters import AdapterConfig`. Сейчас этот импорт падает с ModuleNotFoundError, потому что библиотека стала самостоятельной. Пишите `from adapters import AdapterConfig`.
