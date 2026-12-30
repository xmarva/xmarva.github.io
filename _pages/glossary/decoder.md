---
layout: term
permalink: /glossary/decoder/
term: decoder
title: "Decoder"
aka: "Transformer decoder"
seo_title: "Decoder in a transformer, how a model writes text"
seo_description: "How a decoder writes a text token by token, why it can’t look ahead, how it works together with an encoder and why GPT has only a decoder. With code."
answer: "A decoder is a neural network that writes text piece by piece. At each step it takes everything written so far, gives every possible next piece a probability, chooses one and adds it to the text. Then it does the same with the longer text. The language models GPT, Llama and Qwen are decoders."
draw:
  label: "The sentence \"The cat sleeps\". The word The sees only itself, cat sees The and cat, sleeps sees all three words."
  cells:
    - { name: "The", cells: ["+The", "-cat", "-sleeps"] }
    - { name: "cat", cells: ["+The", "+cat", "-sleeps"] }
    - { name: "sleeps", cells: ["+The", "+cat", "+sleeps"] }
  note: "What each word of <em>The cat sleeps</em> sees inside a decoder. Each row is one word, and the filled cells are the words it can take information from. These are the word itself and those before it. The later words are hidden, because when the model writes, they don’t exist yet."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "How the decoder of today’s language models is built"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "A decoder that writes a database query for a question"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Raffel, C., Shazeer, N., Roberts, A., et al. (2020). [Exploring the limits of transfer learning with a unified text-to-text transformer](https://arxiv.org/abs/1910.10683). JMLR."
  - "Wang, T., Roberts, A., Hesslow, D., et al. (2022). [What language model architecture and pretraining objective work best for zero-shot generalization?](https://arxiv.org/abs/2204.05832) ICML."
near: [encoder, causal-mask, cross-attention, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-decoder.png
og_image_alt: "Decoder in a transformer, how a model writes text"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## One token at a time

A decoder works with [tokens](/glossary/token/), that is, words and pieces of words. Here GPT-2 continues a list of days. The program takes the token with the highest score at each step and adds it to the text.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("Monday, Tuesday, Wednesday,", return_tensors="pt").input_ids

for step in range(8):
    with torch.no_grad():
        scores = gpt2(ids).logits[0, -1]  # one for every token it knows
    best = scores.argmax()
    # the answer becomes a part of the input
    ids = torch.cat([ids, best.view(1, 1)], dim=1)
    print(step + 1, tokenizer.decode(ids[0]))
```

<pre class="gl-out" markdown="0"><code>1 Monday, Tuesday, Wednesday, Thursday
2 Monday, Tuesday, Wednesday, Thursday,
3 Monday, Tuesday, Wednesday, Thursday, Friday
4 Monday, Tuesday, Wednesday, Thursday, Friday,
5 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday
6 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,
7 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday
8 Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday,</code></pre>

Every line is one step, and every step adds one token. A comma is a token too, so four days took eight steps.

Real programs add two things. They store intermediate results, so that the whole text doesn’t have to be computed again at every step. This store is called a [KV cache](/glossary/kv-cache/). And they often choose at random among the likely tokens, so that the texts are more varied. One of the ways to do this is [nucleus sampling](/glossary/nucleus-sampling/), which chooses at random among the most probable tokens only.

## Why it doesn’t look ahead

In training the model receives finished texts and has to guess the next token at every position. The right answer is already in the text, one position further on, so it has to be hidden. This is the job of the [causal mask](/glossary/causal-mask/), which stops each token from taking information from the later ones.

Every position is an exercise of its own, so a text of a thousand tokens gives almost a thousand of them at once.

## A decoder that translates

A transformer is the kind of neural network behind today’s language models. In the first of them, in 2017, the decoder worked together with an [encoder](/glossary/encoder/). The encoder read the English sentence. The decoder wrote the translation, and at every step it also looked at the vectors of the encoder, the lists of numbers that describe the English words. This is called [cross-attention](/glossary/cross-attention/).

Let us see where a translation model looks when it translates *The black cat sleeps on the roof* into Russian.

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"  # translates from English into Russian
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name, attn_implementation="eager")

inputs = tokenizer("The black cat sleeps on the roof.", return_tensors="pt")
with torch.no_grad():
    answer = model.generate(**inputs, num_beams=1)
    out = model(**inputs, decoder_input_ids=answer[:, :-1], output_attentions=True)

english = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
russian = tokenizer.convert_ids_to_tokens(answer[0, 1:])
# attention in the last layer, the mean over its heads
looks = out.cross_attentions[-1][0].mean(dim=0)
for token, row in zip(russian, looks):
    if token.startswith("▁"):  # the first piece of a word
        best = row.argmax()
        print(f"{token[1:]:5} looks at {english[best].strip('▁'):6} {row[best]:.0%}")
```

<pre class="gl-out" markdown="0"><code>Черн  looks at black  66%
к     looks at cat    41%
с     looks at sleep  63%
на    looks at &lt;/s&gt;   55%
крыш  looks at roof   57%</code></pre>

The model wrote *Черный кот спит на крыше*. On the left are the beginnings of these words, because the model cuts words into pieces, for example *к* for *кот* and *с* for *спит*. Before it writes a piece, the decoder takes information from all the English tokens, from some more and from others less, and these shares add up to 100%. On the right is the English token with the largest share, and the share itself.

*Черный* is *black*, *кот* is *cat*, *спит* is *sleeps*, *крыше* is *roof*, and the model looks at the right word each time. Only for the short word *на*, “on”, does it look mostly at `</s>`, the mark at the end of the sentence. Nobody told the model which word corresponds to which. It learned this from translations.

## Why GPT has only a decoder

GPT needs no separate part for reading. A question and its answer are one text for it, and the model simply continues it.

| | Encoder | Decoder | Both together |
|---|---|---|---|
| What it sees | the whole text | the text written so far | the whole source text and what it has written itself |
| What it gives | a vector for each token | the next token | a new text made from the source |
| Examples | BERT, ModernBERT | GPT, Llama, Qwen | T5, Whisper, translation models |

In 2022 Thomas Wang and colleagues compared these designs on tasks the models had not been trained for. After learning from raw text alone, the decoders did best. After further training on many different tasks, the best were models with an encoder, in which every word of a question sees the whole question.
