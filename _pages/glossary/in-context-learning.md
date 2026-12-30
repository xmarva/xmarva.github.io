---
layout: term
permalink: /glossary/in-context-learning/
term: in-context-learning
title: "In-context learning"
aka: "Few-shot prompting, few-shot learning"
seo_title: "In-context learning, a task from examples in the prompt"
seo_description: "In-context learning means a language model picks up a task from examples in the prompt, without training. A test on GPT-2 with code and advice on examples."
answer: "In-context learning is the ability of a language model to understand a new task from examples given right in the prompt, the text of the request. Nobody trains the model again, and its weights, the numbers it learned earlier, don’t change. It sees a few pairs of a question and an answer and continues in the same way. When the conversation ends, what it has learned from the examples is gone."
draw:
  label: "Right answers of GPT-2 about the capitals of 20 countries. Without examples 0, with one example 18, with eight 13."
  rows:
    - { name: "no examples", width: 0, text: "0 of 20", rest: true }
    - { name: "1 example", width: 90, text: "18 of 20" }
    - { name: "2 examples", width: 85, text: "17 of 20" }
    - { name: "8 examples", width: 65, text: "13 of 20" }
  note: "For how many countries out of 20 the small language model GPT-2 named the capital. In the first row the prompt contained only the name of the country. In the others there were first one, two or eight examples such as <em>France: Paris</em>."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "How three GPT models in a row learned to work from examples"
sources:
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "Min, S., Lyu, X., Holtzman, A., et al. (2022). [Rethinking the role of demonstrations: what makes in-context learning work?](https://arxiv.org/abs/2202.12837). EMNLP."
near: [gpt, pretraining, fine-tuning, chain-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-in-context-learning.png
og_image_alt: "In-context learning, a task from examples in the prompt"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A task without an explanation

Look at this text.

*France: Paris*<br>*Japan: Tokyo*<br>*Germany:*

You have understood that the capital of Germany is needed, though nobody said so. Two examples were enough. A language model does the same. It has been taught to continue texts, and the likeliest continuation of this one is *Berlin*.

If no examples are given, this is called zero-shot, with one it is one-shot, and with several few-shot. A shot here means an example.

## How many examples are needed

Let us ask GPT-2, a small language model from 2019, about the capitals of twenty countries. First the prompt will be just *Germany:*, then we will put one, two, four and eight examples before it.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

shown = [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Cuba", "Havana"),
         ("Greece", "Athens"), ("Peru", "Lima"), ("Kenya", "Nairobi"), ("Austria", "Vienna")]
asked = [("Germany", "Berlin"), ("Spain", "Madrid"), ("Italy", "Rome"), ("Russia", "Moscow"),
         ("Poland", "Warsaw"), ("Iran", "Tehran"), ("Norway", "Oslo"), ("Portugal", "Lisbon"),
         ("Syria", "Damascus"), ("Turkey", "Ankara"), ("Iraq", "Baghdad"), ("Ireland", "Dublin"),
         ("Belgium", "Brussels"), ("Hungary", "Budapest"), ("Lebanon", "Beirut"),
         ("Afghanistan", "Kabul"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
         ("Finland", "Helsinki"), ("Venezuela", "Caracas")]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def next_token(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).logits[0, -1].argmax().item()

for count in (0, 1, 2, 4, 8):
    examples = "".join(f"{country}: {capital}\n" for country, capital in shown[:count])
    answers = [next_token(f"{examples}{country}:") for country, _ in asked]
    right = [a == tokenizer.encode(" " + capital)[0] for a, (_, capital) in zip(answers, asked)]
    print(f"examples in the prompt {count}   right {sum(right):2} of {len(asked)}")
wrong = [f"{country}:{tokenizer.decode(a)}" for a, r, (country, _) in zip(answers, right, asked) if not r]
print("mistakes with 8 examples", wrong)
```

<pre class="gl-out gl-told" markdown="0"><code>examples in the prompt 0   right  0 of 20
examples in the prompt 1   right 18 of 20
examples in the prompt 2   right 17 of 20
examples in the prompt 4   right 16 of 20
examples in the prompt 8   right 13 of 20
mistakes with 8 examples ['Germany: Frankfurt', 'Turkey: Istanbul', 'Belgium: Vienna', 'Hungary: Vienna', 'Lebanon: Vienna', 'Finland: Oslo', 'Venezuela: Santiago']</code></pre>

Without examples the model didn’t name a single capital. It knew most of them, but it didn’t know what was wanted, because after *Germany:* anything may come. A single example, *France: Paris*, explained the task, and there were 18 right answers of 20.

With more examples it got worse, and the last line shows one reason. The eighth example was *Austria: Vienna*, and for Belgium, Hungary and Lebanon the model repeated *Vienna*. A model tends to repeat words that have just been in the text.

Large models are led astray by this less often, and for them more examples usually help. In the paper about GPT-3 a model with 175 billion weights added two-digit numbers correctly in 76.9% of cases without examples, in 99.6% with one and in all cases with several.

## What the model takes from the examples

One would think that it learns a rule from them. In 2022 Sewon Min and colleagues tested this. They gave models texts with labels, such as *positive* and *negative*, and mixed the labels up, so that many of them were wrong. The accuracy hardly fell.

So the examples show first of all what the answer should look like, which answers are possible and what kind of text will come. The knowledge itself comes from [pretraining](/glossary/pretraining/), the first long training on a great many texts. An entirely new rule is much harder for it to pick up from examples.

## How to choose examples

- **Take one format.** If the examples have *Country: Capital*, the question should look the same.
- **Show different cases**, the difficult ones as well, for example a text for which there is no answer.
- **Change the order.** The model leans towards what was at the end. If the last three examples have the answer *yes*, it will say *yes* more often.
- **Begin with two or three** and add more only if a check on your own data shows that it helps.

Examples take up space in the prompt, and one pays for them with every request. If there are hundreds of them, it is better to train the model on them once, and this is called [fine-tuning](/glossary/fine-tuning/).
