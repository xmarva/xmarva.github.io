---
layout: term
permalink: /ru/glossary/mixture-of-experts/
term: mixture-of-experts
title: "Смесь экспертов"
aka: "Mixture of experts, MoE"
seo_title: "Смесь экспертов, почему работает лишь часть весов модели"
seo_description: "Как устроена смесь экспертов, какую часть весов DeepSeek-V3 использует для одного токена, в чём разбираются эксперты и как написать такой слой на PyTorch."
answer: "Смесь экспертов — это способ построить языковую модель, которая много хранит и мало вычисляет. В каждом её слое много небольших сетей, их называют экспертами. Для каждого токена, то есть слова или кусочка слова, модель выбирает несколько из них, а остальные ничего не делают. Поэтому выученных чисел в ней может быть намного больше, чем в обычной модели, а времени на каждое слово уходит столько же. Так устроены Mixtral, OLMoE и DeepSeek-V3."
draw:
  label: "В Mixtral 47 миллиардов весов, для одного токена она использует 13 миллиардов. В DeepSeek-V3 671 миллиард, для одного токена 37 миллиардов."
  rows:
    - { name: "Mixtral", width: 100, text: "47 млрд", rest: true }
    - { name: "на токен", width: 28, text: "13 млрд" }
    - { name: "DeepSeek-V3", width: 100, text: "671 млрд", rest: true }
    - { name: "на токен", width: 6, text: "37 млрд" }
  note: "Сколько всего весов, то есть выученных чисел, в двух моделях (серым) и сколько из них работает для одного токена."
lessons:
  - url: /blog/2026/mixture-of-experts/
    why: "Сравниваем смеси с обычными моделями"
  - url: /blog/2026/transformer-architectures-07-moe/
    why: "OLMoE на PyTorch и на каких токенах работает каждый её эксперт"
sources:
  - "Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79). Neural Computation, 3(1), 79–87."
  - "Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). ICLR."
  - "Jiang, A. Q., Sablayrolles, A., Roux, A., et al. (2024). [Mixtral of experts](https://arxiv.org/abs/2401.04088). arXiv."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
  - "Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060). arXiv."
near: [expert-router, feed-forward, transformer, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-mixture-of-experts.png
og_image_alt: "Смесь экспертов, почему работает лишь часть весов модели"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что внутри слоя

Языковые модели состоят из слоёв, текст проходит через них по очереди. В каждом слое [внимание](/glossary/self-attention/) собирает для токена сведения из других токенов, а потом [полносвязная сеть](/glossary/feed-forward/) обрабатывает каждый токен отдельно. В полносвязных сетях лежит бо́льшая часть весов модели, то есть чисел, которые она выучила.

В смеси экспертов вместо одной такой сети стоит много, например 8 или 256. Небольшой [маршрутизатор](/glossary/expert-router/) ставит каждому эксперту оценку для этого токена. Работают те, у кого она выше, и их результаты складывают.

$$y = \sum_{i \in \text{chosen}} g_i \, E_i(x)$$

Здесь $$x$$ — вектор токена, то есть список чисел, который его описывает. $$E_i(x)$$ — то, что получилось из него у эксперта с номером $$i$$, а $$g_i$$ — доля, которую маршрутизатор дал этому эксперту. Складывают результаты только выбранных экспертов (*chosen*), их доли в сумме дают 1.

```python
import torch
from torch import nn

class Mixture(nn.Module):
    def __init__(self, width, inner, experts, chosen):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
            for _ in range(experts))
        self.chosen = chosen

    def forward(self, x):  # x: one vector for each token
        chances = self.router(x).softmax(dim=-1)
        top, numbers = chances.topk(self.chosen, dim=-1)
        shares = top / top.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for number, expert in enumerate(self.experts):
            # the tokens that were sent to this expert
            token, place = torch.where(numbers == number)
            out[token] += shares[token, place, None] * expert(x[token])
        return out, numbers

torch.manual_seed(0)
layer = Mixture(width=64, inner=256, experts=8, chosen=2)
out, numbers = layer(torch.randn(5, 64))
for token, pair in enumerate(numbers.tolist()):
    print(f"token {token} goes to experts {sorted(pair)}")
one = sum(p.numel() for p in layer.experts[0].parameters())
print(f"weights in the experts {8 * one:,}, used for a token {2 * one:,}")
```

<pre class="gl-out" markdown="0"><code>token 0 goes to experts [3, 6]
token 1 goes to experts [2, 5]
token 2 goes to experts [1, 2]
token 3 goes to experts [1, 7]
token 4 goes to experts [3, 6]
weights in the experts 264,704, used for a token 66,176</code></pre>

В этом слое восемь экспертов, и для каждого токена он выбирает двух. Строка *token 0 goes to experts [3, 6]* значит, что токен номер 0 обрабатывают эксперты 3 и 6, счёт идёт с нуля. Слой не обучен, поэтому его выбор пока ничего не значит, но пары получаются разные. У восьми экспертов вместе 264 704 веса, и каждый токен использует четверть из них.

## Какая часть большой модели работает

Посчитаем веса экспертов в двух опубликованных моделях по файлам с их настройками.

```python
import json
from huggingface_hub import hf_hub_download

for name in ("allenai/OLMoE-1B-7B-0924", "deepseek-ai/DeepSeek-V3"):
    with open(hf_hub_download(name, "config.json")) as file:
        c = json.load(file)
    experts = c.get("n_routed_experts") or c["num_experts"]
    width = c.get("moe_intermediate_size") or c["intermediate_size"]
    plain = c.get("first_k_dense_replace", 0)  # the first layers without experts
    layers = c["num_hidden_layers"] - plain
    one = 3 * c["hidden_size"] * width  # an expert has three tables of weights
    used = c["num_experts_per_tok"]
    print(f"{name.split('/')[1]:19} {layers} layers, {used} of {experts} experts,",
          f"{layers * used * one / 1e9:.1f} of {layers * experts * one / 1e9:.0f} billion")
```

<pre class="gl-out" markdown="0"><code>OLMoE-1B-7B-0924    16 layers, 8 of 64 experts, 0.8 of 6 billion
DeepSeek-V3         58 layers, 8 of 256 experts, 20.4 of 654 billion</code></pre>

У небольшой OLMoE работают 0,8 миллиарда весов из 6, восьмая часть. В DeepSeek-V3 эксперты есть в 58 слоях из 61, по 256 в каждом, и каждый токен идёт к восьми. Работают 20 миллиардов весов из 654, около 3 %. Вместе с вниманием и всем остальным в модели 671 миллиард весов, и для каждого токена она использует 37 миллиардов.

Вычислений в ней примерно столько же, сколько в обычной модели с 37 миллиардами весов, а места для знаний гораздо больше. Авторы Mixtral сравнили её с обычной моделью Llama 2 70B, в которой 70 миллиардов весов. Mixtral использует для токена 13 миллиардов, впятеро меньше, и в большинстве проверок справилась не хуже.

## В чём разбираются эксперты

По названию кажется, что один эксперт знает медицину, а другой право. Но темы им никто не назначает. Модель сама учится, какие токены куда отправлять.

Авторы Mixtral искали экспертов по отдельным темам и не нашли. В небольших моделях легко заметить разделение по языкам. Мы обучили [одну такую модель](/blog/2026/mixture-of-experts/#what-the-experts-learn) на английских и русских текстах и на коде на Python. В её последнем слое пять экспертов из восьми получали в основном что-то одно, двое код, двое русский текст и один английский. На это приходилось от 83 до 96 % их токенов.

## Чем за это платят

В памяти нужно держать всех экспертов, потому что для следующего токена может понадобиться любой. Если отвести на каждый вес один байт, DeepSeek-V3 займёт 671 ГБ, это больше, чем помещается в восемь видеокарт по 80 ГБ.

Обучать такую модель тоже труднее. Если маршрутизатор отправляет почти всё нескольким любимчикам, остальные ничему не учатся, поэтому работу приходится специально распределять.

Идею описали в 1991 году Роберт Джейкобс, Майкл Джордан, Стивен Ноулан и Джеффри Хинтон. В 2017 году Ноам Шазир с коллегами построили по ней языковую модель, а сейчас многие из самых больших моделей, веса которых опубликованы, — это смеси экспертов.
