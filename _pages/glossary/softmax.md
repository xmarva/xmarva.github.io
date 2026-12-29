---
layout: term
permalink: /glossary/softmax/
term: softmax
title: Softmax and temperature
aka: Softmax, sampling temperature, top-p
seo_title: Softmax and temperature, how a language model picks a word
seo_description: "What softmax does, what temperature changes and how top-p differs. The formula, PyTorch code and the real probabilities of GPT-2, which you can heat up."
answer: A language model gives a score to every token, a word or a piece of a word, that could come next. Softmax turns these scores into probabilities that add up to one. Temperature is a number by which the scores are divided before that. At a low temperature the model keeps repeating itself, and the higher the temperature, the stranger its choices.
play:
  other: 50,250 others
  temperature: Temperature
  drawn: Eight words it drew at this temperature
  again: Eight more
  half: Tokens that hold 90% of the probability
  note: The probabilities and the words are real, from the GPT-2 with 124 million parameters. A token can be a scrap of a word, so at a high temperature the model starts to write nonsense.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Temperature and top-p on a translator built from scratch"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 writes, and the temperature changes what it writes"
sources:
  - "Bridle, J. S. (1989). [Training stochastic model recognition algorithms as networks can lead to maximum mutual information estimation of parameters](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). NeurIPS."
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
near: [greedy-decoding, nucleus-sampling, perplexity, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-softmax.png
og_image_alt: Softmax and temperature, how a language model picks a word
last_modified_at: 2026-12-29
---

{% include glossary/softmax.liquid %}

## The formula

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}$$

Here $$p_j$$ is the probability of token number $$j$$, $$z_j$$ is its score and $$\tau$$ is the temperature. The sum runs over all the tokens $$k$$ of the vocabulary. At $$\tau = 1$$ the probabilities stay as the model learned them. As $$\tau \to 0$$ everything goes to the token with the highest score, which is greedy decoding. The higher the temperature, the closer all the chances come to each other. The output below shows the four likeliest words after “Every morning I drink a cup of” at three temperatures.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = tokenizer("Every morning I drink a cup of", return_tensors="pt")
with torch.no_grad():
    scores = model(**prompt).logits[0, -1]

for temperature in (0.5, 1.0, 1.5):
    chances = torch.softmax(scores / temperature, dim=0)
    best = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*chances.topk(4))]
    print(temperature, *best)
```

<pre class="gl-out" markdown="0"><code>0.5 coffee 84% tea 15% water 1% milk 0%
1.0 coffee 47% tea 19% water 5% milk 2%
1.5 coffee 9% tea 5% water 2% milk 1%</code></pre>

## How top-p differs

Temperature reshapes every probability at once, and top-p cuts off the tail, the long list of unlikely tokens. Tokens are taken in order, from the likeliest down, until together they hold, say, 90%, and the choice is made among those only. After the phrase “Every morning I drink a cup of” that takes 149 tokens at temperature 1 and 15,397 at temperature 2.

| | Temperature | Top-p |
|---|---|---|
| What it does | pulls all the probabilities together or apart | drops the unlikely tokens |
| When it changes nothing | at 1 | at 1 |
| When it is close to zero | one token is left | one token is left |

The trouble with the tail is its length. Each token in it is next to impossible, but there are tens of thousands of them, and together they carry real weight. One such token is enough to lead a whole sentence astray.

## Where the name comes from

The formula is much older than neural networks. In the nineteenth century Ludwig Boltzmann used it to describe how the particles of a gas share their energy, and there the temperature is a real one. John Bridle named it softmax in 1989. An ordinary maximum gives everything to the winner, and the soft one leaves something for the rest.
