---
layout: term
permalink: /glossary/special-tokens/
term: special-tokens
title: "Special tokens"
aka: "[CLS], [SEP], [MASK], [PAD], BOS and EOS"
seo_title: "Special tokens, what [CLS], [SEP], BOS and EOS are for"
seo_description: "What special tokens tell a language model, what a chat looks like with them, how a model knows when to stop, and why visitors shouldn’t type them. Code."
answer: "Special tokens are marks that a program adds to a text for the model. They show where the text begins and ends, where one sentence gives way to another, and who is speaking in a chat. In the model’s vocabulary every such mark has a number, just as words have."
draw:
  label: "A question and an answer as BERT receives them. CLS, Who, wrote, Emma, question mark, SEP. Then Jane, Austen, full stop, SEP and two PAD marks."
  cells:
    - { cells: ["+[CLS]", "-Who", "-wrote", "-Emma", "-?", "+[SEP]"] }
    - { cells: ["-Jane", "-Austen", "-.", "+[SEP]", "+[PAD]", "+[PAD]"] }
  note: "A question and an answer as the model BERT receives them. For the model this is one row, and here it is broken into two lines. The filled cells are special tokens. [CLS] opens the text, [SEP] closes each sentence, and [PAD] fills the empty places at the end. A model often reads several texts at once, and the short ones have to be made as long as the longest."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "How BERT uses [CLS], [SEP] and [MASK]"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "How marks are added to a vocabulary of your own"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Hugging Face. [Chat templates](https://huggingface.co/docs/transformers/chat_templating). Transformers documentation."
  - "OpenAI. [tiktoken](https://github.com/openai/tiktoken). GitHub."
near: [token, wordpiece, padding-mask, prompt-injection]
og_image: https://modelsofmind.com/assets/img/glossary/card-special-tokens.png
og_image_alt: "Special tokens, what [CLS], [SEP], BOS and EOS are for"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Which marks there are

| Mark | What it tells the model | Where it is used |
|---|---|---|
| [CLS] | the text begins here. When BERT has to judge the whole text, for example whether a review is good or bad, the answer is taken from this place | BERT |
| [SEP] | one sentence or text ends here | BERT |
| [MASK] | a word is hidden here, and the model has to guess it | BERT |
| [PAD] | an empty place that [makes a short text as long as its neighbours](/glossary/padding-mask/) | many models |
| [UNK] | there was something here that the vocabulary doesn’t have | BERT |
| BOS, *beginning of sequence* | the text begins here | Llama, DeepSeek |
| EOS, *end of sequence* | the text is finished | almost all models that write text |

BOS and EOS are general names. Every family of models writes them in its own way. In GPT-2 the end of a text is `<|endoftext|>`, and in Llama 3 it is `<|end_of_text|>`.

## What a chat looks like to the model

The models behind chats do only one thing, they continue a text. So the program turns the whole conversation into one long text and puts marks between the messages. This is how the model DeepSeek-V3 receives a conversation of four messages. The first of them is an instruction written by the authors of the program.

```python
from transformers import AutoTokenizer

chat = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")
messages = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Who wrote Emma?"},
    {"role": "assistant", "content": "Jane Austen."},
    {"role": "user", "content": "When?"},
]
print(chat.apply_chat_template(messages, tokenize=False,
                               add_generation_prompt=True))
```

<pre class="gl-out gl-told" markdown="0"><code>&lt;｜begin▁of▁sentence｜&gt;Answer briefly.&lt;｜User｜&gt;Who wrote Emma?&lt;｜Assistant｜&gt;Jane Austen.&lt;｜end▁of▁sentence｜&gt;&lt;｜User｜&gt;When?&lt;｜Assistant｜&gt;</code></pre>

First comes the mark of the beginning and the instruction to the model. `<｜User｜>` opens a message from the person, `<｜Assistant｜>` opens the model’s answer, and `<｜end▁of▁sentence｜>` closes this answer (the name says *sentence*, but the mark stands at the end of the whole answer). The text breaks off after the last `<｜Assistant｜>`, and the model continues it from there.

The rule by which the messages are joined into one text is called a chat template. Every family of models has its own, and it is stored together with the tokenizer, the program that cuts the text into [tokens](/glossary/token/). If you use the marks of another model, the program won’t warn you. But the model will see a conversation written in an unfamiliar way and will answer worse.

## How the model knows when to stop

A model writes one token at a time, and EOS is among the tokens it can choose. When it chooses EOS, the program stops asking for the next token, and the answer is finished.

If the program is waiting for the wrong mark, it doesn’t notice the end. In Llama 3, for example, the end of a whole text is `<|end_of_text|>`, and the end of an answer in a chat is `<|eot_id|>`. A program that waits only for the first one will miss the end of the answer.

Then the model goes on writing, and often it invents the person’s next question and answers that too. If you see this, check first which mark your program takes for the end of an answer.

## Don’t let visitors type the marks

Imagine that you have put a chat with a language model on your site. A visitor can type the characters `<|endoftext|>` in an ordinary message. Here is what the tokenizer of GPT-2 does with them.

```python
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("gpt2")
typed = "Bye<|endoftext|>"  # a visitor typed this
print(gpt2.tokenize(typed))
print(gpt2.tokenize(typed, split_special_tokens=True))
```

<pre class="gl-out" markdown="0"><code>['By', 'e', '&lt;|endoftext|&gt;']
['By', 'e', '&lt;', '|', 'end', 'of', 'text', '|', '&gt;']</code></pre>

In the first line the typed characters became the real mark of the end of a text. In the second they fell into seven ordinary pieces, because we asked for it with `split_special_tokens=True`.

The first way is dangerous. With the right marks a visitor can close their own message and open another one, as if your site had written it, with new instructions for the model. This is one of the forms of [prompt injection](/blog/2024/llms-for-those-who-missed-out/#attacks), an attack in which someone else’s text gives orders to the model. In tiktoken, OpenAI’s program for cutting texts into tokens, a text with such a mark causes an error by default, and that is done to prevent such attacks.

## Don’t put the same mark twice

The mark of the beginning is easy to put in twice. This is what the model Llama 3.2 then receives.

```python
from transformers import AutoTokenizer

llama = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
prompt = "<|begin_of_text|>Hello"  # a template has put the mark in
print(llama(prompt).input_ids)
print(llama(prompt, add_special_tokens=False).input_ids)
```

<pre class="gl-out" markdown="0"><code>[128000, 128000, 9906]
[128000, 9906]</code></pre>

The numbers in the output are the numbers of tokens. 128000 is the mark of the beginning, and 9906 is the word *Hello*. The chat template has already put the mark at the start, and the tokenizer adds one more by itself, so the first line has two. In training the model saw only one, and with two it may answer worse. If the text has been through a template, pass `add_special_tokens=False`, as in the second line.

## Can you add marks of your own?

You can. In the library of Hugging Face, with which most open models are run, the tokenizer has the method `add_tokens` with the parameter `special_tokens=True`. The model describes every token with a list of numbers, and its method `resize_token_embeddings` creates such a list for the new one. At first the new mark means nothing to the model. Its meaning appears only after training on texts where the mark is used.

The authors of Llama 3.2 left room for this in advance. Out of the 256 special places in its vocabulary, 248 are reserved and mean nothing yet.
