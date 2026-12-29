---
layout: term
permalink: /ru/glossary/feed-forward/
term: feed-forward
title: "Полносвязная сеть"
aka: "Feed-forward network, FFN, MLP"
seo_title: "Полносвязная сеть в трансформере и что она хранит"
seo_description: "Что полносвязная сеть делает после внимания, сколько весов модели в ней лежит и на что откликается один её нейрон в GPT-2. С примерами кода."
answer: "Полносвязная сеть — это сеть, в которой каждое число на выходе зависит от всех чисел на входе. В трансформере, на котором построены GPT и другие языковые модели, такая сеть стоит в каждом слое и обрабатывает каждый токен, то есть слово или кусочек слова, отдельно. Сначала механизм внимания собирает сведения из других токенов, потом полносвязная сеть перерабатывает собранное. В GPT-2 на неё приходится две трети весов каждого слоя, то есть чисел, которые модель выучила."
draw:
  label: "Веса GPT-2. В полносвязных сетях 56,7 миллиона, во внимании 28,3 миллиона, во всём остальном 39,4 миллиона."
  rows:
    - { name: "Полносвязные сети", width: 100, text: "56,7 млн" }
    - { name: "Внимание", width: 50, text: "28,3 млн", rest: true }
    - { name: "Всё остальное", width: 70, text: "39,4 млн", rest: true }
  note: "Где лежат выученные числа (веса) самой маленькой версии GPT-2, языковой модели OpenAI. Больше всего их в полносвязных сетях. «Всё остальное» — это в основном таблица, которая превращает каждый токен в список чисел."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Как написать полносвязную сеть и поставить её в трансформер"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "Что меняется, если сеть 2017 года заменить на SwiGLU"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). [Locating and editing factual associations in GPT](https://arxiv.org/abs/2202.05262). NeurIPS."
  - "Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). arXiv."
near: [swiglu, activation-functions, self-attention, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-feed-forward.png
og_image_alt: "Полносвязная сеть в трансформере и что она хранит"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Где она стоит в модели

Языковая модель превращает каждый токен в список чисел, то есть в вектор. Трансформер — это стопка слоёв, и каждый слой меняет эти векторы в два шага.

Первый шаг — [внимание](/glossary/self-attention/), в нём токены берут сведения друг у друга. Во фразе «у девушки длинная коса» вектор слова «коса» берёт что-то от вектора слова «девушки», и модель понимает, что речь о причёске.

Второй шаг — полносвязная сеть. Она берёт векторы по одному и соседей совсем не видит. Каждый токен текста обрабатывает одна и та же сеть с одними и теми же весами.

## Что происходит внутри

В векторе GPT-2 768 чисел. Первая таблица весов делает из них 3072, в четыре раза больше. Каждое новое число — это сумма всех 768 старых, умноженных на свои веса. Потом все они проходят через [функцию активации](/glossary/activation-functions/), кривую, которая пропускает большие положительные числа и придерживает отрицательные. Вторая таблица снова делает из них 768 чисел.

$$\text{FFN}(x) = f(x W_1 + b_1)\, W_2 + b_2$$

Здесь $$x$$ — вектор токена, $$W_1$$ и $$W_2$$ — две таблицы, а $$f$$ — функция активации. Буквами $$b_1$$ и $$b_2$$ обозначены ещё два списка выученных чисел, их просто прибавляют.

Кривая посередине необходима. Две таблицы подряд, между которыми ничего нет, делают ту же работу, что и одна. Умножить на одну таблицу, а потом на другую — то же самое, что один раз умножить на их произведение.

Посчитаем, сколько весов занимают эти сети в GPT-2.

```python
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")

def count(parts):
    return sum(p.numel() for part in parts for p in part.parameters())

layers = gpt2.transformer.h
parts = {"feed-forward networks": [layer.mlp for layer in layers],
         "attention": [layer.attn for layer in layers],
         "the whole model": [gpt2]}
for name, part in parts.items():
    print(f"{name:21} {count(part):>11,}")
```

<pre class="gl-out" markdown="0"><code>feed-forward networks  56,669,184
attention              28,348,416
the whole model       124,439,808</code></pre>

В полносвязных сетях (*feed-forward networks*) всех двенадцати слоёв 56,7 миллиона весов из 124 миллионов, вдвое больше, чем во внимании (*attention*). Это почти половина всей модели.

## Что делает один нейрон

Каждое из 3072 чисел посередине называют нейроном. Когда это число становится большим, говорят, что нейрон откликнулся. От первой таблицы зависит, на какой текст он откликается, а от второй — что он тогда прибавит к вектору.

В 2021 году Мор Гева с коллегами показали, что это похоже на память из пар. Первая таблица узнаёт в тексте определённую закономерность, а вторая делает более вероятными определённые следующие слова.

Вот один нейрон GPT-2. Программа считает слои и нейроны с нуля, поэтому слой 10 — это одиннадцатый из двенадцати.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER, NEURON = 10, 391
mlp = gpt2.transformer.h[LAYER].mlp

# the words this neuron makes more likely
words = gpt2.lm_head.weight - gpt2.lm_head.weight.mean(0)
best = (words @ mlp.c_proj.weight[NEURON]).topk(7).indices
print("suggests", [tokenizer.decode(i).strip() for i in best])

# how strongly it answers to the end of a sentence
answers = []
mlp.act.register_forward_hook(
    lambda module, given, out: answers.append(out[0, -1, NEURON].item()))
for text in ["She lives with her parents and", "He wrote to his mother and",
             "The engine has two valves and", "She bought bread and"]:
    gpt2(**tokenizer(text, return_tensors="pt"))
    print(f"{answers[-1]:5.2f}", text)
```

<pre class="gl-out gl-told" markdown="0"><code>suggests ['relatives', 'brother', 'cousins', 'siblings', 'family', 'cousin', 'nephew']
 2.30 She lives with her parents and
 1.88 He wrote to his mother and
-0.11 The engine has two valves and
-0.13 She bought bread and</code></pre>

В первой строке слова, которые этот нейрон делает более вероятными: родственники, брат, кузены, братья и сёстры, семья, кузен, племянник. Все семь о семье.

Ниже четыре незаконченных предложения и отклик нейрона после последнего слова каждого. Если в предложении говорится о родителях (*parents*) или о матери (*mother*), отклик около двух. Если о двигателе (*engine*) или о хлебе (*bread*), он почти ноль.

Мы выбрали этот нейрон, потому что его легко понять. Многие другие откликаются сразу на несколько не связанных вещей, и короткого названия для них не подобрать.

## Здесь же хранятся факты

В 2022 году Кевин Мэн с коллегами искали, где модель держит факт, который нужен, чтобы закончить предложение «Спейс-Нидл находится в городе…» (это башня в Сиэтле). Главную роль играли полносвязные сети средних слоёв.

Потом они изменили веса в одной из этих сетей, и модель стала отвечать, что Спейс-Нидл стоит в Париже.

## Как она выглядит в разных моделях

| Модель | Чисел в векторе | Внутри сети | Как устроена сеть |
|---|---|---|---|
| GPT-2 | 768 | 3072 | две таблицы и кривая [GELU](/glossary/gelu/) |
| BERT | 768 | 3072 | две таблицы и кривая GELU |
| Llama 2 7B | 4096 | 11 008 | [SwiGLU](/glossary/swiglu/), три таблицы |
| Qwen3 0.6B | 1024 | 3072 | SwiGLU, три таблицы |

В некоторых больших моделях в одном слое стоит много полносвязных сетей, и каждый токен отправляют только в несколько из них. Это называется [смесью экспертов](/blog/2026/mixture-of-experts/).
