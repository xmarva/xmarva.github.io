---
layout: term
permalink: /glossary/cross-entropy/
term: cross-entropy
title: "Cross-entropy"
aka: "Cross-entropy loss, log loss"
seo_title: "Cross-entropy, how a model’s mistakes are measured"
seo_description: "Cross-entropy measures how wrong a model was by the probability it gave to the right answer. The formula in plain words, with GPT-2 and Python examples."
answer: "Cross-entropy is a number that shows how wrong a model was. The model gives a probability to every possible answer, and cross-entropy looks at the probability of the right one. If it was close to 100%, the error is close to zero. The smaller it was, the larger the error. Language models and most programs that choose one of several answers are trained to make this number smaller."
draw:
  label: "The error for different probabilities of the right answer. 0.01 at 99%, 0.11 at 90%, 0.69 at 50%, 2.30 at 10%, 4.61 at 1%."
  rows:
    - { name: "gave it 99%", width: 1, text: "0.01", rest: true }
    - { name: "gave it 90%", width: 2, text: "0.11", rest: true }
    - { name: "gave it 50%", width: 15, text: "0.69", rest: true }
    - { name: "gave it 10%", width: 50, text: "2.30" }
    - { name: "gave it 1%", width: 100, text: "4.61" }
  note: "On the left is the probability that the model gave to the right answer, on the right its error. The error of a model that hardly believed in the right answer is much larger."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Cross-entropy in the training of a translator"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Where this error comes from in a language model"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html). MIT Press."
near: [perplexity, label-smoothing, softmax, knowledge-distillation]
og_image: https://modelsofmind.com/assets/img/glossary/card-cross-entropy.png
og_image_alt: "Cross-entropy, how a model’s mistakes are measured"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$L = -\ln p$$

Here $$p$$ is the probability the model gave to the right answer, and $$L$$ is the error. The natural logarithm $$\ln p$$ is the power to which the number $$e \approx 2.718$$ has to be raised to get $$p$$. For numbers below 1 it is negative, so there is a minus sign before it. In machine learning the error is usually called the loss.

```python
import math

for chance in (0.99, 0.9, 0.5, 0.1, 0.01, 0.001):
    print(f"chance of the right answer {chance:<5}   error {-math.log(chance):.2f}")
```

<pre class="gl-out" markdown="0"><code>chance of the right answer 0.99    error 0.01
chance of the right answer 0.9     error 0.11
chance of the right answer 0.5     error 0.69
chance of the right answer 0.1     error 2.30
chance of the right answer 0.01    error 4.61
chance of the right answer 0.001   error 6.91</code></pre>

Between 0.99 and 0.9 the error hardly changes, but between 0.01 and 0.001 it grows by 2.3. So the model is punished most for being almost certain that the right answer was impossible.

Only the probability of the right answer counts, and it makes no difference how the model divided the rest among the wrong ones.

## GPT-2 word by word

A language model is trained on texts. At every place it gives probabilities to all possible continuations and is told what really came next. The text is cut into [tokens](/glossary/token/), that is, words, pieces of words and punctuation marks, and the error is computed for each of them.

Let us look at the errors of GPT-2, a small language model that OpenAI released in 2019, in the sentence *The capital of France is Paris, and the capital of Japan is Tokyo*.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def errors(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, :-1].softmax(dim=-1)
    right = ids[0, 1:]  # the token that really came next
    p = chances[torch.arange(len(right)), right]
    return right, p, -torch.log(p)

text = "The capital of France is Paris, and the capital of Japan is Tokyo"
for token, p, error in zip(*errors(text)):
    print(f"{tokenizer.decode(token):9} chance {p:6.1%}   error {error:.2f}")
print(f"mean error {errors(text)[2].mean():.2f}")
```

<pre class="gl-out" markdown="0"><code> capital  chance   0.0%   error 9.07
 of       chance  16.4%   error 1.81
 France   chance   0.7%   error 5.03
 is       chance  12.2%   error 2.11
 Paris    chance   3.2%   error 3.43
,         chance  45.0%   error 0.80
 and      chance  19.4%   error 1.64
 the      chance  16.2%   error 1.82
 capital  chance  20.9%   error 1.57
 of       chance  64.0%   error 0.45
 Japan    chance   0.1%   error 7.33
 is       chance  68.4%   error 0.38
 Tokyo    chance  67.1%   error 0.40
mean error 2.76</code></pre>

Each line is a token, the probability GPT-2 gave to it, and the error. The first word, *The*, isn’t there, because nothing comes before it.

After *The* almost anything could follow, so *capital* got about 0.01%, which is shown as 0.0%, and the error is 9.07. The two names of cities are the interesting part. *Paris* got 3.2%, and *Tokyo* got 67.1%. After the first *is* many things could follow, for example *a* or *the*. By the second *is* the sentence already had a pattern, a country and then its capital, and the model was fairly sure that a city would come next.

The mean error is 2.76. This is the kind of number people have in mind when they say that the loss of a language model has gone down. If you raise $$e$$ to this power, you get about 16. On average the model was as unsure as if it chose among 16 equally likely tokens. This second number is called [perplexity](/glossary/perplexity/).

## Why a logarithm

Suppose a model reads a sentence of three words and gives them the probabilities 0.5, 0.2 and 0.1. The probability of the whole sentence is their product, 0.01. For a long text such a product becomes so small that a computer rounds it to zero.

The logarithm turns multiplication into addition. The errors of the words, 0.69, 1.61 and 2.30, add up to 4.60. The error for 0.01 is the same, and the program above printed 4.61 only because the three numbers here are rounded. So when a model makes the sum of the errors smaller, it makes the whole text more probable.

## Why it is called cross-entropy

The full formula compares two lists of probabilities, the right one $$q$$ and the model’s $$p$$.

$$H(q, p) = -\sum_i q_i \ln p_i$$

Here $$i$$ goes through all the possible answers, the sign $$\sum$$ means that everything is added up, and $$H$$ is the cross-entropy.

The word *entropy* came from Claude Shannon’s theory of information of 1948. The rarer an event, the larger $$-\ln$$ of its probability, and entropy is the average of these numbers. *Cross* means that two lists take part. The events happen with the probabilities $$q$$, and the numbers for them are computed from the probabilities $$p$$.

In training there is usually one right answer. Its $$q$$ is 1, all the others have 0, and only $$-\ln p$$ of the right answer is left of the sum. If you replace the 1 with a slightly smaller number and divide the rest among the other answers, you get [label smoothing](/glossary/label-smoothing/).
