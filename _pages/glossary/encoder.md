---
layout: term
permalink: /glossary/encoder/
term: encoder
title: "Encoder"
aka: "Transformer encoder"
seo_title: "Encoder in a transformer, how a model reads a text"
seo_description: "What an encoder does with a text, how it differs from a decoder, why it takes the words on both sides into account, and where it is used. With code."
answer: "An encoder is a neural network that reads a whole text at once and turns it into lists of numbers. Every word gets a list of its own, and it depends on all the other words, those before it and those after it. An encoder writes nothing itself. Another network uses its lists, for example to translate the text, to find similar texts or to give the text a label."
draw:
  label: "The words \"The bank was robbed\". For the word bank an encoder takes all four words into account, a decoder only The and bank."
  cells:
    - { name: "encoder", cells: ["+The", "+bank", "+was", "+robbed"] }
    - { name: "decoder", cells: ["+The", "+bank", "-was", "-robbed"] }
  note: "Which words of <em>The bank was robbed</em> change the numbers for the word <em>bank</em> (filled cells). For an encoder these are all four words. A decoder, the network that writes text, takes only the word itself and those before it."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "The encoder of BERT, written in Python with the PyTorch library"
  - url: /blog/2026/transformer-architectures-05-t5/
    why: "An encoder and a decoder that turn questions into database queries"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
near: [decoder, bert, cross-attention, self-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-encoder.png
og_image_alt: "Encoder in a transformer, how a model reads a text"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

A text is first cut into [tokens](/glossary/token/), that is, words and pieces of words. Each token becomes a vector, a list of numbers. At first the vector of *bank* is the same in every text, whether it is a bank that keeps money or the bank of a river.

Then the vectors go through layers, steps of processing that follow one another. In each layer [attention](/glossary/self-attention/) is at work, a mechanism that lets every word take information from all the others. This changes its vector. After the last layer it describes the word in this particular text.

Let us check this. We take two sentences, *The bank was robbed at night* and *The bank was covered with grass*, and compare the vectors of the word *bank* in them. We do this with the encoder of a translation model and with GPT-2, a language model that reads a text only from left to right.

```python
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

def vector(name, model, text, word):
    tokenizer = AutoTokenizer.from_pretrained(name)
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        last = model(ids, output_hidden_states=True).hidden_states[-1]
    tokens = [tokenizer.decode([i]).strip() for i in ids[0].tolist()]
    return last[0, tokens.index(word)]

translator = "Helsinki-NLP/opus-mt-en-ru"
encoder = AutoModelForSeq2SeqLM.from_pretrained(translator).get_encoder().eval()
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
first, second = "The bank was robbed at night", "The bank was covered with grass"
for title, name, model in (("encoder", translator, encoder), ("GPT-2", "gpt2", gpt2)):
    a, b = (vector(name, model, text, "bank") for text in (first, second))
    print(f"{title:8} similarity {torch.cosine_similarity(a, b, dim=0):.3f}")
```

<pre class="gl-out" markdown="0"><code>encoder  similarity 0.959
GPT-2    similarity 1.000</code></pre>

The similarity is 1 when two vectors are the same, and the more they differ, the smaller it is. For GPT-2 it is exactly 1. The sentences differ only after the word *bank*, and GPT-2 doesn’t see what comes next when it computes the vector. For the encoder the similarity is 0.959. The difference is small, but it is there, because the end of the sentence has changed the vector of *bank*.

## An encoder and a decoder together

A transformer is the kind of neural network behind today’s language models. The first one, in 2017, translated texts and had two parts. The encoder read the sentence. The [decoder](/glossary/decoder/) wrote the translation word by word and used the vectors of the encoder at every step. Many translation models are still built this way.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()

inputs = tokenizer("The cat sleeps on the warm roof.", return_tensors="pt")
notes = model.get_encoder()(**inputs)  # the encoder runs once
print(tokenizer.convert_ids_to_tokens(inputs.input_ids[0]))
print(notes.last_hidden_state.shape)

# from here on the decoder works only with the encoder's vectors
answer = model.generate(encoder_outputs=notes, attention_mask=inputs.attention_mask)
print(tokenizer.decode(answer[0], skip_special_tokens=True))
```

<pre class="gl-out gl-told" markdown="0"><code>['▁The', '▁cat', '▁sleep', 's', '▁on', '▁the', '▁warm', '▁roof', '.', '&lt;/s&gt;']
torch.Size([1, 10, 512])
Кошка спит на теплой крыше.</code></pre>

The first line shows the tokens. The sign `▁` marks the beginning of a word, and `</s>` marks the end of the text. The second line is the size of the result, one sentence, ten tokens and 512 numbers for each.

The encoder ran once. The decoder received only its numbers and wrote from them, in Russian, *The cat sleeps on the warm roof*.

## An encoder on its own

Often the vectors are all that is needed. BERT, published by Google in 2018, is only an encoder. A year later Google wrote that BERT helps its search engine understand one in ten English queries in the USA.

| Task | What happens to the vectors | Example |
|---|---|---|
| Search by meaning | the vectors of a text are combined into one and compared with the vector of the question | [embedding](/glossary/embedding/) models, which make vectors for comparing meaning |
| A label for a text | a small network turns the vectors into a label, such as *spam* | BERT |
| A label for each word | every vector gets a label, such as *name* or *city* | BERT |
| Speech into text | an encoder turns 30 seconds of sound into vectors, and a decoder writes the words | Whisper |

## What it can’t do

An encoder by itself doesn’t write text. It has learned to describe a text that already exists, and answers in words need a decoder.

Encoders are usually small and fast. The usual version of BERT has 110 million weights, that is, learned numbers, while large language models have many billions. BERT reads up to 512 tokens at once, and ModernBERT, an encoder released in 2024, reads 8,192.
