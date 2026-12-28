---
layout: term
permalink: /ru/glossary/muon/
term: muon
title: Muon
aka: Muon optimizer, MomentUm Orthogonalized by Newton–Schulz
seo_title: Оптимизатор Muon, чем он отличается от AdamW
seo_description: "Как Muon выравнивает направления градиента и почему его берут вместо AdamW. Настоящий градиент GPT-2 за восемь шагов и код на PyTorch."
answer: В обновлении большой матрицы обычно кричат несколько направлений, а остальных не слышно. Muon перед каждым шагом уравнивает их силу, и модель учится сразу по всем.
play:
  loud: громкие направления
  quiet: тихие
  steps: Шагов выравнивания
  share: Десять самых громких направлений из 768 забирают
  note: Высота столбика — это сила направления, показано каждое двадцать пятое. Матрица настоящая, это градиент шестого слоя GPT-2 на куске статьи этого блога. В самом Muon делают пять шагов.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Adam с разогревом, на котором учится переводчик из первого курса"
sources:
  - "Jordan, K. (2024). [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)."
  - "Liu, J., Su, J., Yao, X., et al. (2025). [Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982). arXiv."
  - "Loshchilov, I., & Hutter, F. (2017). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019."
  - "Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv."
near: [adam, svd, gradient-descent, learning-rate]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-muon.png
og_image_alt: Оптимизатор Muon, чем он отличается от AdamW
last_modified_at: 2026-12-28
---

{% include glossary/muon.liquid %}

## Формула

$$X \leftarrow a\,X - b\,X X^{\top} X + c\,(X X^{\top})^2 X$$

Здесь $$a = 3{,}4445$$, $$b = 4{,}7750$$ и $$c = 2{,}0315$$. Если повторить это несколько раз, сильные направления почти не меняются, а слабые подрастают, пока не сравняются с ними. Точного равенства никто не ждёт. Зато нужны только умножения матриц, и видеокарта делает их быстро.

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

Градиент почти целиком держался на десяти направлениях из 768. После пяти шагов на них приходится 4,1 %.

## AdamW {#adamw}

Adam ведёт счёт для каждого веса отдельно и тем, кто редко двигался, даёт шаг побольше. AdamW вдобавок понемногу тянет все веса к нулю, и делает это в стороне от градиента, чтобы одно не мешало другому. Он до сих пор стоит по умолчанию почти везде.

| | AdamW | Muon |
|---|---|---|
| На что смотрит | на каждый вес отдельно | на матрицу целиком |
| Что помнит | два числа на вес | одно число на вес |
| Что им учат | всё | матрицы внутри слоёв |

Эмбеддинги, нормализации и выходной слой обычно оставляют AdamW, и работают они вместе.

## Кто на нём учит

Келлер Джордан описал Muon в декабре 2024 года, когда им ставили рекорды скорости на маленькой GPT. В феврале 2025-го в Moonshot показали, что он годится и для больших моделей и тратит примерно вдвое меньше вычислений, чем AdamW. Потом так обучили Kimi K2 с триллионом параметров.
