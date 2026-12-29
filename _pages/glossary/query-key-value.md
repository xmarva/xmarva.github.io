---
layout: term
permalink: /glossary/query-key-value/
term: query-key-value
title: "Query, key and value"
aka: "QKV, the three vectors of attention"
seo_title: "Query, key and value in attention, with an example"
seo_description: "What query, key and value mean in attention. An example with a menu and its prices, the word vectors of GPT-2 and code in Python with its output."
answer: "Query, key and value are three vectors, three sets of numbers that a language model computes for every word. The query says what the word is looking for. The key says how other words can find it. The value is what the word passes on to them."
draw:
  label: "How the question “espresso” is shared out over the menu. Coffee gets 96%, pizza 3%, soup and cake 1% each."
  rows:
    - { name: "coffee", width: 96, text: "96%" }
    - { name: "pizza", width: 3, text: "3%" }
    - { name: "soup", width: 1, text: "1%" }
    - { name: "cake", width: 1, text: "1%" }
  note: "There is no espresso on the menu. The bars show what share of attention each line of the menu gets when we ask for “espresso”. The shares are rounded, so they add up to 101%. Almost everything goes to coffee. The shares come from GPT-2’s word vectors, the code is below."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Attention built step by step in Python, up to a small translator"
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "How attention in a model compares with human attention"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Miller, A., Fisch, A., Dodge, J., Karimi, A.-H., Bordes, A., & Weston, J. (2016). [Key-value memory networks for directly reading documents](https://arxiv.org/abs/1606.03126). EMNLP."
  - "Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473). ICLR."
  - "Daniluk, M., Rocktäschel, T., Welbl, J., & Riedel, S. (2017). [Frustratingly short attention spans in neural language modeling](https://arxiv.org/abs/1702.04521). ICLR."
near: [self-attention, scaled-dot-product, multi-head-attention, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-query-key-value.png
og_image_alt: "Query, key and value in attention, with an example"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A dictionary that understands meaning

Suppose a menu is written down in a Python dictionary. Soup costs 7, pizza 12, cake 6 and coffee 3. Ask the dictionary for soup, and it answers 7. Ask it for broth, and it finds nothing. A dictionary compares letters, and there is no entry with exactly this word.

[Attention](/glossary/self-attention/) is the part of a language model with which every word gathers information about the others. It compares meanings. Words in a model are written as vectors, that is [rows of numbers](/glossary/embedding/), and words with similar meanings have similar numbers.

The word we ask about is the query, the names of the dishes are the keys, and the prices are the values. Attention measures how close the query is to every key and turns the closeness into shares that add up to one. The answer is a mix of all the prices in these shares.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
table = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach()
table = table - table.mean(0)                                # GPT-2's vectors of words

def vector(word):
    v = table[tokenizer.encode(" " + word)].mean(0)
    return v / v.norm()

menu = {"soup": 7, "pizza": 12, "cake": 6, "coffee": 3}
keys = torch.stack([vector(dish) for dish in menu])
values = torch.tensor([7.0, 12.0, 6.0, 3.0])

for query in ("soup", "broth", "espresso"):
    weights = (12 * keys @ vector(query)).softmax(0)
    shares = {dish: round(w, 2) for dish, w in zip(menu, weights.tolist())}
    print(query, menu.get(query), shares, round((weights @ values).item(), 1))
```

<pre class="gl-out gl-told" markdown="0"><code>soup 7 {'soup': 1.0, 'pizza': 0.0, 'cake': 0.0, 'coffee': 0.0} 7.0
broth None {'soup': 0.94, 'pizza': 0.01, 'cake': 0.02, 'coffee': 0.03} 6.9
espresso None {'soup': 0.01, 'pizza': 0.03, 'cake': 0.01, 'coffee': 0.96} 3.3</code></pre>

Every line shows the query, the dictionary’s answer, the share of each dish and the answer of attention. The dictionary knows nothing about broth and espresso, hence the `None`. But in GPT-2 the vector of broth lies close to the vector of soup, and espresso lies close to coffee. Attention therefore says 6.9 for broth and 3.3 for espresso, almost the price of the nearest dish.

The number 12 in the code says how strict the search is. The larger it is, the more goes to the closest key. In a real [transformer](/glossary/transformer/), the neural network behind language models, the strictness depends on how large the numbers in the vectors are and on [the division by √d](/glossary/scaled-dot-product/).

## Where the three vectors come from

In a transformer the words of the text itself take the place of the menu. The vector $$x$$ of every word is multiplied by three matrices, and out come its query, its key and its value.

$$q = xW^Q \qquad k = xW^K \qquad v = xW^V$$

The numbers in the matrices are found during training. Take the sentence “The nails in the old fence are rusty” and the word *are*. To choose between *is* and *are*, the model has to find the subject.

| Vector | What it says | In the example |
|---|---|---|
| Query | what the word is looking for | *are* is looking for a subject |
| Key | what the word can be found by | *nails* says that it is a plural noun |
| Value | what the word passes on | *nails* passes on its meaning |

The descriptions in the last column are ours, to make the idea clear. The model itself works with numbers only and gives them no names.

## Why one vector is not enough

To find out how strongly one word looks at another, the query of the first is multiplied by the key of the second. Suppose the same vector served as both the query and the key. Then the first word would look at the second exactly as hard as the second looks at the first, because a product doesn’t depend on the order of its factors. Let us check it on random numbers.

```python
import torch

torch.manual_seed(1)
x = torch.randn(3, 8)                          # three words, eight numbers each
W_q, W_k = torch.randn(8, 4), torch.randn(8, 4)

one = (x @ W_q) @ (x @ W_q).T                  # the same matrix for queries and keys
two = (x @ W_q) @ (x @ W_k).T                  # a matrix for each
for name, scores in (("one matrix", one), ("two matrices", two)):
    print(f"{name}: {scores[0, 1]:.1f} and {scores[1, 0]:.1f}")
```

<pre class="gl-out" markdown="0"><code>one matrix: 5.8 and 5.8
two matrices: -13.2 and 40.8</code></pre>

Each line shows how strongly the first word looks at the second and how strongly the second looks at the first. With one matrix the two numbers are always equal. With two they can be as different as you like.

Sentences need this. In “rusty nails” the word *rusty* has to find out what is rusty, while *nails* makes sense without *rusty*.

The value is separate for another reason. What a word is found by and what it passes on may be different things. In our example the verb finds its subject by the plural and receives its meaning. A book is found in the same way, by the title on its spine, and what we read is inside.

## Where the idea comes from

In 2014 Dzmitry Bahdanau and colleagues added attention to a translation program, and one vector served there both as the key and as the value. In 2016 Alexander Miller and colleagues separated them. Their program looked for a suitable fact by one text and took the answer from another. In 2017 the transformer gave every word a query, a key and a value of its own.

## What is kept in memory

A model writes one word at a time. The query of a word is needed once, at the moment when the next word is being chosen. The keys and values of all the earlier words are needed again at every step, so they are stored. This store is called [the KV cache](/glossary/kv-cache/), after the first letters of *key* and *value*.
