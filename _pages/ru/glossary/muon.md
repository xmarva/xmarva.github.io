---
layout: term
permalink: /ru/glossary/muon/
term: muon
title: Muon
aka: Muon optimizer, MomentUm Orthogonalized by Newton–Schulz
seo_title: Оптимизатор Muon, чем он отличается от AdamW
seo_description: "Как Muon выравнивает направления градиента и почему его берут вместо AdamW. Настоящий градиент GPT-2 за восемь шагов и код на PyTorch."
answer: Muon — это оптимизатор, то есть правило, по которому при обучении меняют веса модели. Поправку к большой матрице весов можно разложить на сотни направлений, и почти вся её сила обычно приходится на несколько из них. Перед каждым шагом обучения Muon выравнивает силу направлений, и модель учится сразу по всем.
play:
  loud: сильные направления
  quiet: слабые
  steps: Шагов выравнивания
  share: Доля силы у десяти самых сильных направлений из 768
  note: Высота столбика — это сила направления, показано каждое двадцать пятое. Матрица настоящая. Это градиент шестого слоя GPT-2, то есть поправка к его весам, посчитанная на куске статьи этого блога. В самом Muon выравнивание повторяют пять раз.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Как модель-переводчик из курса учится с Adam, когда длина шага сначала плавно растёт"
sources:
  - "Jordan, K. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)."
  - "Liu, J., Su, J., Yao, X., et al. (2025). [Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982). arXiv."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv."
near: [adam, svd, gradient-descent, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-muon.png
og_image_alt: Оптимизатор Muon, чем он отличается от AdamW
last_modified_at: 2026-12-29
---

{% include glossary/muon.liquid %}

## Формула

$$X \leftarrow a\,X - b\,X X^{\top} X + c\,(X X^{\top})^2 X$$

Здесь $$X$$ — матрица поправки, поделённая на свою длину, то есть на корень из суммы квадратов всех её чисел, а $$a = 3{,}4445$$, $$b = 4{,}7750$$ и $$c = 2{,}0315$$ — постоянные числа. Значок ⊤ означает, что строки таблицы сделали столбцами. Если применить формулу несколько раз подряд, сильные направления почти не меняются, а слабые подрастают, пока почти не сравняются с ними. Силы получаются равными лишь приблизительно, и этого хватает. В формуле одни умножения матриц, поэтому видеокарта считает её быстро.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer(open("article.txt").read(), return_tensors="pt").input_ids[:, :512]
model(ids, labels=ids).loss.backward()
G = model.transformer.h[5].attn.c_proj.weight.grad            # 768 x 768

def orthogonalize(G, steps=5):
    X = G / G.norm()
    for _ in range(steps):
        X = 3.4445 * X - 4.7750 * X @ X.T @ X + 2.0315 * X @ X.T @ X @ X.T @ X
    return X

for name, M in (("gradient", G), ("after five steps", orthogonalize(G))):
    s = torch.linalg.svdvals(M) ** 2
    print(f"{name}: the ten strongest directions hold {s[:10].sum() / s.sum():.1%}")
```

<pre class="gl-out" markdown="0"><code>gradient: the ten strongest directions hold 87.0%
after five steps: the ten strongest directions hold 4.1%</code></pre>

[Градиент](/glossary/gradient-descent/) почти целиком держался на десяти направлениях из 768. После пяти повторений на них приходится 4,1 %.

## AdamW {#adamw}

Adam — самый привычный оптимизатор. Он хранит для каждого веса два числа о том, как этот вес менялся раньше. Веса, которые менялись редко, он сдвигает сильнее. AdamW вдобавок на каждом шаге немного приближает все веса к нулю. Это уменьшение он считает отдельно от поправки по градиенту. Он до сих пор стоит по умолчанию почти везде.

| | AdamW | Muon |
|---|---|---|
| На что смотрит | на каждый вес отдельно | на матрицу целиком |
| Сколько чисел хранит о каждом весе | два | одно |
| Что им учат | всё | матрицы внутри слоёв |

[Эмбеддинги](/glossary/embedding/), слои нормализации и выходной слой обычно обучают с помощью AdamW, а матрицы внутри слоёв с помощью Muon. Так в одной модели работают оба оптимизатора.

## Кто им пользуется

Келлер Джордан описал Muon в декабре 2024 года, когда с ним ставили рекорды скорости обучения на маленькой GPT. В феврале 2025-го в компании Moonshot показали, что он годится и для больших моделей и тратит примерно вдвое меньше вычислений, чем AdamW. Потом так обучили Kimi K2 с триллионом параметров.
