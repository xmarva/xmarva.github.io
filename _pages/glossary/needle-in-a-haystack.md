---
layout: term
permalink: /glossary/needle-in-a-haystack/
term: needle-in-a-haystack
title: "Needle in a haystack"
aka: "NIAH, needle test"
seo_title: "Needle in a haystack, a test for long texts in AI"
seo_description: "In the needle in a haystack test one sentence is hidden in a long text and the model is asked about it. What the test shows, why it is too easy, and code."
answer: "Needle in a haystack is a test that shows whether a language model can find one sentence in a very long text. An unrelated sentence, for example “Anna will go to Rome”, is put into a book, and the model is asked where Anna will go. The test is repeated with books of different length and with the sentence in different places. In this way one can see how much text the model really takes in. Passing the test doesn’t yet mean that it understands long documents well."
draw:
  label: "Share of right answers of GPT-2 in a text of 800 tokens. The question in the same words 100%, three similar notes 69%, the question in other words 44%."
  rows:
    - { name: "same words", width: 100, text: "100%" }
    - { name: "three notes", width: 69, text: "69%", rest: true }
    - { name: "other words", width: 44, text: "44%", rest: true }
  note: "The small model GPT-2 looks for a hidden sentence among 800 tokens, that is, words and pieces of words. It always finds it when the question repeats its words. When the question is put in other words, or the text holds three similar notes about different people, there are far fewer right answers."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "Qwen3 looks for a hidden sentence in a whole book"
sources:
  - "Kamradt, G. (2023). [Needle in a haystack, code and results](https://github.com/gkamradt/LLMTest_NeedleInAHaystack). GitHub."
  - "Hsieh, C.-P., Sun, S., Kriman, S., et al. (2024). [RULER: what’s the real context size of your long-context language models?](https://arxiv.org/abs/2404.06654). COLM."
near: [context-window, context-engineering, yarn, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-needle-in-a-haystack.png
og_image_alt: "Needle in a haystack, a test for long texts in AI"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why the test was needed

Makers of models say that their [context window](/glossary/context-window/) holds a hundred thousand or a million tokens, that is, words and pieces of words. This is how much text can be put into a request. It doesn’t follow that the model takes all of it into account.

In 2023 the developer Greg Kamradt hid a sentence about a sandwich in San Francisco in a long collection of essays and asked well-known models about it. The results were drawn as a table, where one side is the length of the text and the other the place of the sentence. The models found it in short texts, but in long ones they missed it when it stood in certain places. Since then makers of models often show such a table.

## A small test

We take GPT-2, a small model from 2019, and hide a note about a trip in a manual for the Python language. The note says that Anna will go to one of eight cities. We test the model in three ways.

1. The question repeats the words of the note, *Anna will go to…*
2. The question is put in other words, *which city is Anna planning to visit?*
3. There are three notes, about Anna, Peter and Maria, each with a city of its own, and the question is again about Anna.

```python
import torch
from pydoc_data.topics import topics                      # the manual that comes with Python, our hay
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
encode = lambda text: tokenizer(text).input_ids
hay = encode("\n".join(topics.values())[:60000])
cities = [" Paris", " London", " Berlin", " Rome", " Moscow", " Tokyo", " Boston", " Chicago"]
ids = torch.tensor([encode(c)[0] for c in cities])

def found(length, people, question):
    right = 0
    for t in range(32):
        text = hay[t * 200:][:length]
        notes = [encode(f"\n{name} will go to{cities[(t + 3 * i) % 8]}.\n") for i, name in enumerate(people)]
        places = [(t * 97 + i * length // len(people)) % length for i in range(len(people))]
        for place, note in sorted(zip(places, notes), reverse=True):        # hide the notes from the end to the start
            text = text[:place] + note + text[place:]
        with torch.no_grad():
            answer = model(torch.tensor([text + encode(question)])).logits[0, -1, ids].argmax().item()
        right += answer == t % 8                                            # we ask about the first person
    return right / 32

same, other = "\nAnna will go to", "\nQuestion: which city is Anna planning to visit? Answer:"
print("length of the text     same words   other words   three notes")
for length in (100, 800):
    print(f"{length:9} tokens {found(length, ['Anna'], same):13.0%}{found(length, ['Anna'], other):14.0%}"
          f"{found(length, ['Anna', 'Peter', 'Maria'], same):14.0%}")
```

<pre class="gl-out" markdown="0"><code>length of the text     same words   other words   three notes
      100 tokens          100%           94%           50%
      800 tokens          100%           44%           69%</code></pre>

Each number comes from 32 tries with the note in different places. We take as the answer whichever of the eight cities the model finds most likely, so guessing would be right in 12–13% of cases. With the same words (*same words*) the model finds the needle in all the tries, in a text of 100 tokens and of 800. It only has to find the same beginning and copy what follows.

With other words (*other words*) it copes with a short text in 94% of cases and with a long one only in 44%. Among three notes (*three notes*) it often mixes up the people, with 50 and 69% right answers. The short text does worse, perhaps because the notes there stand almost side by side. If it chose one of the three cities at random, there would be 33%.

## What the test doesn’t show

An ordinary needle is easy for two reasons. It has nothing to do with the text around it, and the question repeats its words. In life it is different. A contract has ten similar clauses, and you ask about one of them in your own words.

So harder tests appeared. RULER from NVIDIA adds several needles, false needles and tasks in which many places of the text have to be put together. Its authors tested 17 models and found that almost all of them did well with the simple needle but got worse on the harder tasks as the text grew.

In our lesson Qwen3-4B, a model trained on texts of up to 32 thousand tokens, found the needle in all places up to 48 thousand. At 64 thousand it found it only near the end.

## How to check your own case

Take a real document of yours and put into it five or six facts that look like the others. Ask about them in your own words, and put each at the beginning, in the middle and at the end. If the model misses them, give it less text, only the parts that are about the question. [RAG](/glossary/rag/), a search before the answer, does this.
