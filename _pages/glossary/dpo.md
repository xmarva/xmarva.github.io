---
layout: term
permalink: /glossary/dpo/
term: dpo
title: "DPO"
aka: "Direct preference optimization"
seo_title: "DPO, teaching a model from pairs of answers"
seo_description: "DPO teaches a language model from pairs of answers in which the better one is marked. How it differs from RLHF, the formula and a run on GPT-2 with code."
answer: "DPO is a way of teaching a language model to answer as people prefer. It is given pairs of ready answers to one question, and in each pair a person has marked the better one. Training makes the better answer likelier and the worse one less likely. No separate network that grades answers is needed, and the model doesn’t have to write anything during training. So DPO is simpler and cheaper than RLHF, the method that came before it."
draw:
  label: "Answers of GPT-2 before DPO and after it. Before, They drink milk. After, Milk."
  cells:
    - { name: "before", cells: ["-They drink milk."] }
    - { name: "after", cells: ["+Milk."] }
    - { name: "before", cells: ["-Grass is a colour that is used to…"] }
    - { name: "after", cells: ["+White."] }
  note: "What the small language model GPT-2 answered to <em>What do cows drink?</em> and <em>What colour is grass?</em> before the training and after it. In six pairs of answers the short one was marked as better. The model learned to be brief, but it didn’t learn any new facts. Its cows still drink milk, though real ones drink water, and grass is white."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "All the stages of training a chat model, the one with DPO among them"
sources:
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [rlhf, reward-model, ppo, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-dpo.png
og_image_alt: "DPO, teaching a model from pairs of answers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What the data looks like

Every example consists of a question, a better answer and a worse one. In our program there are six of them, and here is one.

| Question | Better | Worse |
|---|---|---|
| What colour is snow? | White. | Well, that is a question that many people have asked. |

The same pairs are collected for [RLHF](/glossary/rlhf/). There a [reward model](/glossary/reward-model/) is first trained on them, a network that grades answers. Then the language model writes answers, gets grades and changes. DPO skips all that and changes the language model on the pairs themselves.

## Six pairs and GPT-2

Let us take GPT-2, a small language model from 2019, and six questions. The better answer in each pair is short, and the worse one is long and empty. We go through all the pairs twelve times.

```python
import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = [  # the same question with a short answer, which was preferred, and a long one
    ("What colour is snow?", " White.", " Well, that is a question that many people have asked."),
    ("How many days are in a week?", " Seven.", " Well, there are many ways to think about a week."),
    ("What do bees make?", " Honey.", " Well, bees are insects and they do a lot of things."),
    ("What is the opposite of hot?", " Cold.", " Well, it depends on what you mean by the word."),
    ("What is frozen water called?", " Ice.", " Well, water is a very interesting thing."),
    ("How many legs does a dog have?", " Four.", " Well, dogs are animals that people love."),
]
new = ["What colour is grass?", "What do cows drink?", "What is the capital of France?"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
frozen = copy.deepcopy(model).requires_grad_(False)

def log_probability(net, question, answer):  # of the whole answer
    prompt = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    ids = torch.cat([prompt, tokenizer(answer, return_tensors="pt").input_ids], dim=1)
    logs = net(ids).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[0, 1:, None])[prompt.shape[1] - 1:].sum()

def write(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:]).split("\n")[0]

old = [(log_probability(frozen, q, a).item(), log_probability(frozen, q, b).item()) for q, a, b in pairs]
print("before")
for question in new:
    print("  ", question, repr(write(question)))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
for step in range(12):
    total = 0
    for (question, short, long), (old_short, old_long) in zip(pairs, old):
        short_grew = log_probability(model, question, short) - old_short
        long_grew = log_probability(model, question, long) - old_long
        loss = -torch.nn.functional.logsigmoid(0.1 * (short_grew - long_grew)) / len(pairs)
        loss.backward()
        total += loss.item()
    optimizer.step()
    optimizer.zero_grad()
    if step in (0, 11):
        print(f"step {step + 1:2}, loss {total:.3f}")
print("after")
for question in new:
    print("  ", question, repr(write(question)))
```

<pre class="gl-out gl-told" markdown="0"><code>before
   What colour is grass? ' Grass is a colour that is used to indicate the colour of'
   What do cows drink? ' They drink milk.'
   What is the capital of France? ' The capital of France is the capital of France.'
step  1, loss 0.693
step 12, loss 0.053
after
   What colour is grass? ' White.'
   What do cows drink? ' Milk.'
   What is the capital of France? ' The capital of France.'</code></pre>

Before the training the model answered in whole phrases, and some of them were empty, for example *The capital of France is the capital of France*. After it the answers became short, though these questions weren’t among the examples.

It is also clear what DPO doesn’t give. The model answered that grass is white and that cows drink milk, though they drink water. To the question about France it said only *The capital of France*. The pairs told it which style is better, but they contained nothing about grass or Paris.

## The formula

$$L = -\ln \sigma\big(\beta\,(g_a - g_b)\big)$$

Here $$L$$ is the error that training makes smaller. Before training a copy of the model is put aside, and it doesn’t change. $$g_a$$ shows how much likelier the better answer has become compared with the copy, and $$g_b$$ shows the same for the worse one. Each is the natural logarithm of the new probability divided by the old one. Zero means that nothing has changed, and 1 that the answer has become about 2.7 times likelier. The function $$\sigma$$ (sigma) turns any number into a number from 0 to 1.

At the start the model and the copy are the same, so $$g_a - g_b = 0$$, $$\sigma(0) = 0.5$$ and the error is 0.693. It is the first number in our output. At the twelfth step it is 0.053, so the model now prefers the short answers much more strongly than the copy does.

The number $$\beta$$ (beta) sets how closely the model has to stay to the copy, usually from 0.1 to 0.5. The smaller it is, the further the model may go.

## When to use it

DPO was proposed in 2023 by Rafael Rafailov and colleagues at Stanford. In their experiments it worked as well as RLHF with [PPO](/glossary/ppo/) or better, while being much simpler to set up. It is popular for open models, because it runs like ordinary training.

It has a weak point too. The model learns from ready answers, and it doesn’t see its own new mistakes. Where an answer can be checked, for example in mathematics, methods in which the model makes attempts itself are used more often, such as [GRPO](/glossary/grpo/).
