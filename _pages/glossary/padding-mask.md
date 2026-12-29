---
layout: term
permalink: /glossary/padding-mask/
term: padding-mask
title: "Padding mask"
aka: "attention_mask, key_padding_mask"
seo_title: "Padding mask and attention_mask, what they hide"
seo_description: "What a padding mask hides, on which side to put the empty tokens, and how GPT-2’s answer changes without the mask. Code for transformers and PyTorch."
answer: "A graphics card processes sentences in batches. A batch is a table with one sentence in every row, and all the rows of a table must have the same length. So the short sentences are filled up with empty tokens. The padding mask says which tokens are empty, and attention gives them exactly zero."
draw:
  label: "Three sentences of one batch. The first has two tokens and five empty ones, the second four and three, the third fills all seven places."
  cells:
    - { cells: ["+Thanks", "+!", "-", "-", "-", "-", "-"] }
    - { cells: ["+See", "+you", "+at", "+six", "-", "-", "-"] }
    - { cells: ["+The", "+tram", "+is", "+late", "+again", "+today", "+."] }
  note: "Three sentences in one batch. The empty cells are empty tokens, added to make all the rows equally long. The mask tells the model to take no notice of them."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "The padding mask and the causal mask written in code and tested"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How sentences are put into batches when a translator is trained"
sources:
  - "Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021). [Efficient sequence packing without cross-contamination: accelerating large language models without impacting performance](https://arxiv.org/abs/2107.02027). arXiv."
  - "Hugging Face. [Padding and truncation](https://huggingface.co/docs/transformers/pad_truncation). Transformers documentation."
  - "PyTorch. [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html). Documentation."
near: [causal-mask, token, special-tokens, continuous-batching]
og_image: https://modelsofmind.com/assets/img/glossary/card-padding-mask.png
og_image_alt: "Padding mask and attention_mask, what they hide"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What GPT-2 says without the mask

We send GPT-2 two sentences at once. The first has five tokens and the second seventeen, so twelve empty tokens are put in front of the first.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

prompts = ["The capital of France is",
           "My grandmother kept her recipes in a tin box, and the first card in it said"]
batch = tokenizer(prompts, return_tensors="pt", padding=True)
print(batch.attention_mask[0].tolist())

def write(**inputs):
    ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:]))

print("alone        ", write(**tokenizer(prompts[0], return_tensors="pt")))
print("with the mask", write(**batch))
print("without it   ", write(input_ids=batch.input_ids, attention_mask=torch.ones_like(batch.input_ids)))
```

<pre class="gl-out" markdown="0"><code>[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
alone         ' the capital of the French Republic, and'
with the mask ' the capital of the French Republic, and'
without it    " now home to the world's largest concentration"</code></pre>

The first line is the mask of the first sentence. The zeros stand for the empty tokens, the ones for the real tokens. Below are three continuations of “The capital of France is”. The first was made when the sentence was sent alone, the second in a batch with the mask, the third in a batch without it.

With the mask the continuation is the same as for the sentence alone. Without the mask GPT-2 takes the twelve empty tokens for part of the text and writes something else. The program reports no error, and the wrong answer looks like ordinary text, so the mistake is easy to miss.

## How it works

[Attention](/glossary/self-attention/) is the part of a model with which every word gathers information about the others. It first gives every token a score, and then [softmax](/glossary/softmax/) turns the scores into shares of attention. Between these two steps the scores of the empty tokens are replaced with minus infinity. Softmax raises the number *e* to the power of the score, and for minus infinity that gives zero.

```python
import torch

scores = torch.tensor([2.0, 0.5, 1.0, 1.0])              # the last two are blanks
hide = torch.tensor([False, False, True, True])
print(scores.softmax(0))
print(scores.masked_fill(hide, float("-inf")).softmax(0))
```

<pre class="gl-out" markdown="0"><code>tensor([0.5105, 0.1139, 0.1878, 0.1878])
tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

There are four tokens here, and the last two are empty. The first line shows the shares without the mask, the second with it. The empty tokens get zero, and what they had goes to the real ones.

## Left or right

A model that writes always continues from the last place. If there is an empty token there, the model has to continue an empty token. So for generation the empty tokens are put in front of the text. In `transformers` this is done with `padding_side="left"`.

In training they are usually put at the end. There the model learns to predict the next word at every place, and the places with empty tokens are simply left out when the error is counted. In PyTorch the number −100 is put there in place of the right answer, and the function that counts the error skips them.

GPT-2 and Llama have no special empty token. The token that marks the end of a text is used in its place. In code this is written `tokenizer.pad_token = tokenizer.eos_token`. The same token then means both the end of a text and an empty place, and only the mask tells them apart. So always pass it to the model.

## Different functions mark tokens differently

| Function | Argument | How a real token is marked |
|---|---|---|
| models in `transformers` | `attention_mask` | 1 |
| `nn.MultiheadAttention` | `key_padding_mask` | False |
| `nn.Transformer` | `src_key_padding_mask`, `tgt_key_padding_mask` | False |
| `F.scaled_dot_product_attention` | `attn_mask` | True |

The last two rows are both PyTorch, and yet they mean opposite things. It is easy to pass the mask the wrong way round and hide the real words. The page about [the causal mask](/glossary/causal-mask/) says more about this.

## Empty tokens take time

Thanks to the mask, empty tokens don’t affect the answer, but the graphics card still spends time on them. Mario Krell and colleagues measured this on the Wikipedia texts used to train the language model BERT. The texts were laid out in rows of 512 tokens, and half of all the tokens turned out to be empty. When several short texts were put into each row, training became twice as fast.

There is a simpler way too. If the sentences are sorted by length, each batch gets sentences of nearly the same length, and few empty tokens are needed.
