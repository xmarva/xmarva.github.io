---
layout: term
permalink: /glossary/perplexity/
term: perplexity
title: Perplexity
aka: Perplexity of a language model
seo_title: Perplexity of a language model and how to compute it
seo_description: "What perplexity is, how to compute it in PyTorch and why you can’t compare it between different models. The formula and three sentences that surprised GPT-2."
answer: Perplexity shows how much a text surprises a model. If it is 13, the model might as well have been choosing among thirteen equally likely tokens, words or pieces of words, at every step. The lower the number, the better the model knew what was coming.
play:
  kinds:
    - { id: famous, name: Hamlet }
    - { id: plain, name: A cat on a mat }
    - { id: mixed, name: The same words shuffled }
  says: "GPT-2 gave “{token}” a probability of {p}. Its own pick would have been “{best}”."
  same: "GPT-2 guessed “{token}”. It gave it {p}."
  value: Perplexity
  read: As if choosing among
  note: The stronger the colour, the more a token surprised GPT-2. Press any of them. The model has clearly read Hamlet, it can picture a cat on a mat, and shuffled words drive it to despair.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The perplexity of a translator trained from scratch"
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "What a translation is judged by besides the loss"
sources:
  - "Jelinek, F., Mercer, R. L., Bahl, L. R., & Baker, J. K. (1977). [Perplexity, a measure of the difficulty of speech recognition tasks](https://doi.org/10.1121/1.2016299). *Journal of the Acoustical Society of America*, 62(S1), S63."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [cross-entropy, label-smoothing, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-perplexity.png
og_image_alt: Perplexity of a language model and how to compute it
last_modified_at: 2026-12-29
---

{% include glossary/perplexity.liquid %}

## The formula

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \ln p(w_i \mid w_1, \dots, w_{i-1})\right)$$

Here $$w_i$$ is token number $$i$$, $$N$$ is the number of tokens, and $$p$$ is the probability the model gave this token when it knew everything before it. The exponent holds the average penalty per token. It is called cross-entropy, and it is the same loss that is brought down when a language model is trained. So there is nothing extra to compute, just take the exponential of the loss.

Our course has a [translation model](/blog/2026/transformers-from-scratch-03-training/). Its loss is 1.063, which makes its perplexity 2.9.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def perplexity(text):
    ids = tokenizer(tokenizer.bos_token + text, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss  # mean of −ln p
    return math.exp(loss)

print(f"{perplexity('To be, or not to be, that is the question.'):.1f}")
print(f"{perplexity('The cat sat on the mat and fell asleep.'):.1f}")
print(f"{perplexity('mat the asleep on and cat sat fell The.'):,.0f}")
```

<pre class="gl-out" markdown="0"><code>12.8
46.6
5,768</code></pre>

These are the perplexities of three phrases in order, Hamlet, the cat on the mat and the same words shuffled.

## How to read the number

| Perplexity | What it means |
|---|---|
| 1 | the model knew every token in advance |
| 12.8 | Hamlet, as GPT-2 sees it |
| 50,257 | all the tokens in GPT-2’s vocabulary look equally likely to it, and it is guessing blindly |

It can be worse than blind guessing, if the model puts its money firmly on the wrong token.

## When it can’t be compared

- **The vocabularies differ.** One model cuts a word into three tokens and another takes it whole. The first averages over pieces and the second over whole words, and such averages can’t be compared.
- **The texts differ.** A weather report is more predictable than a poem, whatever the model.
- **You care about the quality of the answers.** The authors of the transformer used [label smoothing](/blog/2026/transformers-from-scratch-03-training/#4-the-loss-smoothed), which teaches a model never to be fully sure of one word. It made perplexity worse and the translations better. A model can be excellent at guessing words and still say things that aren’t true.

## Where it comes from

It was invented in 1977 at IBM, where Frederick Jelinek and his colleagues were teaching machines to recognise speech. They needed a number that says how hard the task itself is. A vocabulary of a thousand words can be easy, if the next word is nearly always obvious.
