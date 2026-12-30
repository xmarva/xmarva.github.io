---
layout: term
permalink: /glossary/greedy-decoding/
term: greedy-decoding
title: "Greedy decoding"
aka: "Greedy search, argmax decoding"
seo_title: "Greedy decoding, always taking the likeliest word"
seo_description: "Greedy decoding takes the likeliest word at every step. Why it is simple and repeatable, why it falls into loops and misses better phrases, with GPT-2 code."
answer: "Greedy decoding is the simplest way of getting a text out of a language model. At every step the model gives a probability to each possible continuation, and the likeliest one is taken. The choice is never changed afterwards. So the same question normally gives the same answer, which is convenient in calculations and code. In long texts this way often falls into a loop and repeats one phrase."
draw:
  label: "Two continuations of She put the letter in. Greedy decoding finds the mail with a probability of 3.3%, and front of has 5.4%."
  rows:
    - { name: "the mail", width: 62, text: "3.3%", rest: true }
    - { name: "front of", width: 100, text: "5.4%" }
  note: "Two continuations of <em>She put the letter in</em> and their probabilities for GPT-2. Greedy decoding chooses <em>the mail</em>, though <em>front of</em> is likelier as a whole."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Greedy decoding next to a search that keeps several variants"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR 2020."
near: [beam-search, nucleus-sampling, softmax, speculative-decoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-greedy-decoding.png
og_image_alt: "Greedy decoding, always taking the likeliest word"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

A language model writes a text piece by piece. These pieces are called [tokens](/glossary/token/), and each is a word or a part of a word. Before every step the model gives a probability to each token it knows. GPT-2, a small language model from 2019, knows about 50 thousand of them.

Greedy decoding takes the token with the largest probability, adds it to the text and goes on to the next step. The method is called greedy because at each step it takes the best it can see and doesn’t think about what comes later.

## Where the best phrase gets lost

Let us check whether the likeliest first word leads to the likeliest phrase. We take the beginning of a sentence, look at the greedy pair of tokens and compare it with the best pair, which we find by going through the 300 likeliest first tokens.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def chances(texts):  # the probabilities of the next token
    with torch.no_grad():
        return gpt2(texts).logits[:, -1].softmax(-1)

for start in ("The nicest thing about the house is", "She put the letter in",
              "In the morning he went to", "The dog ran after"):
    ids = tokenizer(start, return_tensors="pt").input_ids
    first = chances(ids)[0]
    values, tokens = first.topk(300)                    # 300 likeliest first tokens
    texts = torch.cat([ids.repeat(300, 1), tokens[:, None]], dim=1)
    second, following = chances(texts).max(-1)          # the best second one for each
    both = values * second
    best = both.argmax()
    pair = lambda i: tokenizer.decode([tokens[i], following[i]])
    print(f"{start} ...")
    print(f"   greedy {pair(0)!r:18} {values[0]:.1%} x {second[0]:.1%} = {both[0]:.2%}")
    print(f"   best   {pair(best)!r:18} {values[best]:.1%} x {second[best]:.1%} = {both[best]:.2%}")
```

<pre class="gl-out" markdown="0"><code>The nicest thing about the house is ...
   greedy ' that it'         30.3% x 33.3% = 10.10%
   best   ' that it'         30.3% x 33.3% = 10.10%
She put the letter in ...
   greedy ' the mail'        18.0% x 18.6% = 3.34%
   best   ' front of'        5.4% x 99.5% = 5.41%
In the morning he went to ...
   greedy ' the house'       24.2% x 3.2% = 0.79%
   best   ' bed and'         7.7% x 24.3% = 1.86%
The dog ran after ...
   greedy ' the dog'         29.5% x 14.0% = 4.12%
   best   ' him,'            16.1% x 32.0% = 5.14%</code></pre>

The probability of a pair is the product of two numbers, that of the first token and that of the second after it. For *She put the letter in* the greedy way takes *the*, whose probability is 18.0%. After it many different words can come, and the likeliest, *mail*, has only 18.6%. The pair gets 3.34%.

The word *front* looked worse at the first step, 5.4%. But after it there is almost always *of*, 99.5%, and the pair gets 5.41%. The program multiplies the numbers before they are rounded for printing. Greedy decoding can’t find it, because it had already chosen *the* and never goes back.

In the last two sentences the greedy way missed a better pair too. In the first both ways gave the same one. So a greedy choice isn’t always wrong, it just gives no guarantee.

To make such misses rarer, one can keep several variants at once. This is called [beam search](/glossary/beam-search/).

## Loops

The second trouble shows in long texts. Here GPT-2 continues one phrase twice, first greedily and then choosing at random among the likeliest tokens, those that together have 90% of the probability.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("The old man opened the door and", return_tensors="pt").input_ids

for name, choice in (("greedy", dict(do_sample=False)),
                     ("random", dict(do_sample=True, top_p=0.9))):
    torch.manual_seed(1)
    out = gpt2.generate(ids, max_new_tokens=60, pad_token_id=50256, **choice)
    print(name, "|", " ".join(tokenizer.decode(out[0]).split()))
```

<pre class="gl-out gl-told" markdown="0"><code>greedy | The old man opened the door and saw the man in the black suit and the man in the white suit. He said, "I am the man who has been sent to you. I am the man who has been sent to you by the Lord. I am the man who has been sent to you by the Lord. I am
random | The old man opened the door and said, "Come in, you little old man, I am afraid we are going to be in trouble at the moment." I laughed and said, "Surely you are kidding me. You don't really want us to be in trouble, do you?" He said, "No,</code></pre>

The greedy text got stuck on *I am the man who has been sent to you by the Lord*. Each repetition makes the phrase likelier in the eyes of the model, because it is already in the text, and there is no way out. The random text isn’t very sensible either, but it doesn’t repeat itself.

In 2019 Ari Holtzman and colleagues showed that human texts aren’t like this. People often choose words that aren’t the likeliest, and a text made only of the likeliest words sounds dull and repeats itself. They proposed choosing at random among the likely words, and this is called [nucleus sampling](/glossary/nucleus-sampling/).

## When to choose it

| Task | What to use |
|---|---|
| Pull a date or a sum out of a document | greedy decoding |
| Sort emails by topic | greedy decoding |
| Write code or solve a problem in one attempt | greedy decoding or a low temperature |
| A story, a letter, a conversation | random choice |

In settings of language models greedy decoding is usually switched on by setting the [temperature](/glossary/softmax/) to zero. This number sets how much is left to chance. Even then the answers of a large service may sometimes differ a little, because numbers are added there in a varying order, and rounding then gives slightly different sums.
