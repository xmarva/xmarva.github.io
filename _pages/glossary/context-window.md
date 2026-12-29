---
layout: term
permalink: /glossary/context-window/
term: context-window
title: "Context window"
aka: "Context length, context size"
seo_title: "Context window of an LLM, what it holds and what drops out"
seo_description: "What a context window is, what counts towards it, how many words fit, what happens to a chat that is too long, and why a bigger window doesn’t solve everything."
answer: "The context window is the amount of text a language model can take into account at once. It is measured in tokens, which are words and pieces of words. Everything has to fit into it together, that is the instructions, the whole conversation, the attached files and the answer itself. What didn’t fit doesn’t exist for the model."
draw:
  label: "Three sentences of a chat. The first one, My name is Eva, is outside the window. What should I see and Do you remember my name are inside it."
  cells:
    - { cells: ["-My", "-name", "-is", "-Eva", "-."] }
    - { cells: ["+What", "+should", "+I", "+see", "+?"] }
    - { cells: ["+Do you", "+remember", "+my", "+name", "+?"] }
  note: "Three messages from one person to a model. The filled cells are inside the window, the empty ones are already outside. The model no longer sees the message with the name, so it can’t answer the last question."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "How a model is taught to read longer texts"
  - url: /blog/2026/transformer-architectures-08-kv/
    why: "What the memory for a long text is spent on"
sources:
  - "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). [Lost in the middle: how language models use long contexts](https://arxiv.org/abs/2307.03172). TACL, 12."
  - "Modarressi, A., Deilamsalehy, H., Dernoncourt, F., Bui, T., Rossi, R. A., Yoon, S., & Schütze, H. (2025). [NoLiMa: long-context evaluation beyond literal matching](https://arxiv.org/abs/2502.05167). ICML."
  - "Anthropic. [Context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows). Claude documentation."
  - "OpenAI. [GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1). API documentation."
near: [token, kv-cache, yarn, needle-in-a-haystack]
og_image: https://modelsofmind.com/assets/img/glossary/card-context-window.png
og_image_alt: "Context window of an LLM, what it holds and what drops out"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What takes up the window

A language model has no memory of its own between messages. Each time you write something, the program sends it the whole conversation again from the beginning. That is why a long chat takes up more and more room, even if your last message is only one word.

The instructions that the authors of the program wrote for the model are there too, and so are the files you attached, the pages the model found on the internet, and the answer it is writing. If a window of 8,000 tokens already holds 7,500, only 500 are left for the answer, and it may break off in the middle of a sentence.

## How many words fit

This depends on the language. We took one article of this blog, the one about [Centaur, a model that imitates people in psychology experiments](/blog/2026/centaur/), and counted its tokens the way GPT-4o does. The window of this model is 128,000 tokens.

| Language | Words | Tokens | Words in a window of 128,000 tokens |
|---|---|---|---|
| English | 3,843 | 5,752 | about 86,000 |
| Spanish | 4,496 | 6,935 | about 83,000 |
| Russian | 3,974 | 7,928 | about 64,000 |

Such a window holds a whole short novel in any of the three languages. In Russian fewer words fit, because its words are more often [cut into several pieces](/glossary/token/).

## What happens when a text is too long

What happens then depends on the model and on the program that runs it. GPT-2, whose window is 1,024 tokens, can’t read more at all.

```python
import torch
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
for length in (1024, 1025):
    text = torch.randint(50257, (1, length))
    try:
        print(length, "tokens fit", tuple(gpt2(text).logits.shape))
    except IndexError as error:
        print(length, "tokens fail,", error)
```

<pre class="gl-out" markdown="0"><code>1024 tokens fit (1, 1024, 50257)
1025 tokens fail, index out of range in self</code></pre>

The first line says that a text of 1,024 tokens went through. The numbers in brackets describe the answer of the model, one text, 1,024 places in it, and for each place a score for every one of the 50,257 tokens in the vocabulary. In the second line the text is one token longer, and the program stops with an error.

GPT-2 has learned a separate list of numbers for each of its 1,024 places, and by this list it recognises the place. For the next place there is no list. Most newer models have no such lists, and there will be no error. But in a text much longer than those they were trained on, they guess the next word far worse.

Services behave in different ways. If a program works with the Claude models directly, through their API, it gets an error, and nothing is cut. Chat programs usually don’t want to stop the conversation, so they drop the oldest messages or replace them with a short summary. This is how a program drops old messages in the simplest case.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Xenova/gpt-4o")
length = lambda message: len(tokenizer(message).input_ids)

def fit(rules, messages, window, answer):
    # what the rules and the answer leave for the conversation
    room = window - answer - length(rules)
    kept = []
    for message in reversed(messages):  # from the newest to the oldest
        room -= length(message)
        if room < 0:
            break
        kept.insert(0, message)
    return [rules] + kept

talk = ["My name is Eva, I live in Prague.", "Nice to meet you!",
        "What should I see on a rainy day?",
        "Try the Kafka Museum and a long lunch.",
        "Do you remember my name?"]
for window in (100, 60):
    print(f"A window of {window} tokens")
    print(*fit("You are a kind travel guide.", talk, window, answer=20), "", sep="\n")
```

<pre class="gl-out" markdown="0"><code>A window of 100 tokens
You are a kind travel guide.
My name is Eva, I live in Prague.
Nice to meet you!
What should I see on a rainy day?
Try the Kafka Museum and a long lunch.
Do you remember my name?

A window of 60 tokens
You are a kind travel guide.
Nice to meet you!
What should I see on a rainy day?
Try the Kafka Museum and a long lunch.
Do you remember my name?</code></pre>

The first line in each list is the instruction for the model, and the program always keeps it. It also leaves 20 tokens for the answer. The rest is filled with messages, from the newest to the oldest.

In the window of 100 tokens the whole conversation fits. In the window of 60 there is no room for the oldest message, so the program leaves it out. The model gets the question *Do you remember my name?* and doesn’t see the name anywhere. It looks like forgetfulness, although the model simply wasn’t shown that line.

If something has to be remembered to the very end, write it in the settings of the chat, where you can leave the model standing instructions, because they are sent with every message. Or repeat it in your latest message.

## Why the window isn’t made endless

The first reason is the memory of the computer. For every token it has read, the model [keeps the numbers it has already calculated](/glossary/kv-cache/), so as not to calculate them again for every new word. Llama 3.1 with eight billion parameters, the numbers a model learns, needs 128 kilobytes for each token. A full window of 131,072 tokens takes 16 gigabytes, about as much as the model itself.

The second reason is training. In texts much longer than those it was trained on, a model guesses the next word far worse. There are methods that help it read longer texts, for example [YaRN](/glossary/yarn/), but they have a limit too.

The third reason is time and money. Before the first word of the answer the model has to read everything in the window. And those who connect a model to their own program usually pay for every token it has read.

## Does the model read everything equally well?

It doesn’t. In 2023 Nelson Liu and his colleagues gave models a question and a stack of documents, one of which held the answer. The models did best when that document was the first or the last. When it was in the middle of twenty documents, GPT-3.5-Turbo answered worse than it did with no documents at all.

In 2025 the authors of the test NoLiMa checked thirteen models. The fact had to be found by its meaning, because the question and the text used different words. With texts of 32,000 tokens, eleven models out of thirteen scored less than half of what they had scored on short ones.

So a large window doesn’t mean that everything should go into it. Give the model only what it needs for the question, and put the most important part at the beginning or at the end. Choosing the right passages out of many documents is the job of [RAG](/glossary/rag/), a method in which a program first searches for suitable passages and shows the model only those. And when you move on to a new subject, start a new chat.

## How large the windows are

| Model | Window, tokens | Worth knowing |
|---|---|---|
| GPT-2 | 1,024 | about a page and a half of text |
| Llama 2 | 4,096 | about six pages |
| Llama 3.1 | 131,072 | first trained on texts of 8,192 tokens, then the window was made larger |
| Claude Haiku 5.5 | 1,000,000 | a longer request gets an error |
| GPT-4.1 | 1,047,576 | the answer is no longer than 32,768 |

The number in the description of a model says how much text it will accept. How well it works with a text of that length has to be tested on your own task.
