---
layout: term
permalink: /glossary/zero-shot/
term: zero-shot
title: "Zero-shot"
aka: "Zero-shot learning, zero-shot classification"
seo_title: "Zero-shot, solving a task without a single example"
seo_description: "Zero-shot means a model does a task it was never shown with answers. How it works in CLIP and language models, how it differs from few-shot, with Python code."
answer: "A model is called zero-shot when it does a task without having been given a single example of it with the right answer. The task is simply explained in words. For instance, a model has never been taught to tell reviews apart, but it understands the request “say whether this review is good or bad”. This is possible because in training it learned a great deal about language or pictures, and the words of the request are connected with what it knows."
draw:
  label: "How many of 30 words a program put into the right class without any training. 29 with the vectors of GPT-2, 6 at random."
  rows:
    - { name: "without examples", width: 97, text: "29 of 30" }
    - { name: "at random", width: 20, text: "6 of 30", rest: true }
  note: "How many words out of 30 a program sorted correctly into animals, fruit, instruments, vehicles and weather. It wasn’t given a single example. It compared each word with the names of the classes."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "How CLIP tells the country in a photo without having learned countries"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [clip, in-context-learning, fine-tuning, cosine-similarity]
og_image: https://modelsofmind.com/assets/img/glossary/card-zero-shot.png
og_image_alt: "Zero-shot, solving a task without a single example"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it can work without examples

An ordinary classifier is a program that sorts things into classes. It is usually shown dozens or hundreds of examples with the right answer for each class, and it knows the classes only by number.

A zero-shot model knows what the name of a class means. So it is enough to compare a thing with the name.

Let us try this on words. In the language model GPT-2 each word has a vector, a list of numbers, and words close in meaning have similar lists. We take the vectors of the names *animal*, *fruit* and *instrument* and give each word to the class whose name is nearest.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
table = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach()
table = torch.nn.functional.normalize(table - table.mean(0), dim=-1)

def vector(word):                                    # a word may consist of several tokens
    return torch.nn.functional.normalize(table[tokenizer.encode(" " + word)].mean(0), dim=-1)

words = {"animal": "tiger horse rabbit dolphin eagle sheep", "fruit": "banana orange peach lemon cherry grape",
         "instrument": "violin piano guitar flute trumpet drums", "vehicle": "truck bus motorcycle tractor taxi van",
         "weather": "rain snow storm fog thunder wind"}

def test(classes):
    names = torch.stack([vector(c) for c in classes])
    right = [classes[int((names @ vector(w)).argmax())] == c for c in classes for w in words[c].split()]
    print(f"{len(classes)} classes   right {sum(right)} of {len(right)}   at random {len(right) // len(classes)}")

test(["animal", "fruit", "instrument"])
test(["animal", "fruit", "instrument", "vehicle", "weather"])      # two new classes, nothing is trained again
```

<pre class="gl-out" markdown="0"><code>3 classes   right 17 of 18   at random 6
5 classes   right 29 of 30   at random 6</code></pre>

With three classes 17 of 18 words were sorted correctly, and at random it would be 6. Then we added two more classes, vehicles and weather, only by writing their names. Nothing was trained again, and 29 of 30 came out right.

## Two kinds of zero-shot

**In models for pictures.** [CLIP](/glossary/clip/) compares a photo with sentences such as *a photo of a dog*. In our lesson it chose the country of a photo out of 211 and was right in 17% of cases, where a random choice gives half a per cent.

**In language models.** The task is written in the request, such as “translate into French” or “find the names in this text”. If the request is followed by a few solved examples, it is called few-shot, and learning from them is called [in-context learning](/glossary/in-context-learning/).

| | How many examples with answers |
|---|---|
| Zero-shot | none, only the task in words |
| Few-shot | a few in the request |
| [Fine-tuning](/glossary/fine-tuning/) | hundreds or thousands, and the model itself changes |

## What to remember

**Zero-shot doesn’t mean that the model has never seen anything like it.** The internet it learned from has reviews, translations and photos of dogs. It means only that nobody prepared examples for exactly this task.

**The words matter.** For CLIP the sentence *a photo i took in Italy* works better than the word *Italy*. For a language model it helps to list the possible answers and say what to do in a doubtful case.

**Check it on real data.** Mark a hundred of your own cases by hand and count how often the model is right. If this isn’t enough, add a few examples to the request, and only if that doesn’t help, train.

Zero-shot is good for a start, when there is no data yet. Often a model solves the task this way for the first thousand cases, people correct its mistakes, and on them a small and cheap model is trained.
