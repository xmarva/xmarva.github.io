---
layout: term
permalink: /glossary/logit-lens/
term: logit-lens
title: "Logit lens"
aka: "Unembedding intermediate layers"
seo_title: "Logit lens, what a model would answer after each layer"
seo_description: "How the logit lens shows an answer taking shape inside a language model, what GPT-2 would say after each of its 12 layers, and when the lens misleads."
answer: "The logit lens is a way to look inside a language model. The model processes a text in steps, called layers, and turns the numbers it got into a word only after the last one. The logit lens does this after an earlier layer, as if the model had stopped there. So one can see at which layer the answer appears and what the model was going to say before that. A blogger with the pen name nostalgebraist described the method in 2020."
draw:
  label: "What GPT-2 would answer after layers 4, 8, 10 and 12. For \"The opposite of hot is\" now, also, cooler, cold. For \"The capital of Japan is the city of\" the, Ar, Tokyo, Tokyo. For \"The first president of the United States was George\" George, Bush, Bush, Washington."
  cells:
    - { name: "layer 4", cells: ["-now", "-the", "-George"] }
    - { name: "layer 8", cells: ["-also", "-Ar", "-Bush"] }
    - { name: "layer 10", cells: ["-cooler", "+Tokyo", "-Bush"] }
    - { name: "layer 12", cells: ["+cold", "+Tokyo", "+Washington"] }
  note: "What GPT-2 would answer after four of its twelve layers. The columns are three beginnings, <em>The opposite of hot is</em>, <em>The capital of Japan is the city of</em> and <em>The first president of the United States was George</em>. Right answers are filled. The rest are guesses on the way, and <em>Ar</em> is a piece of a word."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "The logit lens on GPT-2, with the probabilities"
sources:
  - "nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
  - "Wendler, C., Veselovsky, V., Monea, G., & West, R. (2024). [Do Llamas work in English? On the latent language of multilingual transformers](https://arxiv.org/abs/2402.10588). ACL."
  - "Belrose, N., Furman, Z., Smith, L., et al. (2023). [Eliciting latent predictions from transformers with the tuned lens](https://arxiv.org/abs/2303.08112). arXiv."
near: [linear-probe, residual-connection, layernorm, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-logit-lens.png
og_image_alt: "Logit lens, what a model would answer after each layer"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

Inside the model every [token](/glossary/token/), that is, a word or a piece of a word, is described by a vector, a list of numbers. The vector goes through all the layers, and each of them only adds something to it. This is called a [residual connection](/glossary/residual-connection/).

After the last layer the vector is multiplied by a table that has a row for every token of the vocabulary, the list of all the tokens the model knows. The result is a score for every token, and these scores are called logits. The token with the highest score is the answer.

The vector has the same length after every layer, so this last step can also be done earlier.

$$\text{logits}_l = W_U \, \text{LayerNorm}(h_l)$$

Here $$h_l$$ is the vector after layer number $$l$$, and $$W_U$$ is the table that turns it into scores. [LayerNorm](/glossary/layernorm/) brings the numbers to their usual size, as the model itself does before the last step.

## GPT-2, layer by layer

GPT-2 has 12 layers. Let us give it three beginnings of a sentence and look at the answer after each layer.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def lens(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    words = []
    for layer, state in enumerate(states):
        last = state[0, -1]
        if layer < 12:  # the last state has already been normalized
            last = gpt2.transformer.ln_f(last)
        words.append(tokenizer.decode(gpt2.lm_head(last).argmax()).strip())
    return words

prompts = ["The opposite of hot is", "The capital of Japan is the city of",
           "The first president of the United States was George"]
for layer, words in enumerate(zip(*map(lens, prompts))):
    print(f"{layer:2}", *(f"{word:8}" for word in words))
```

<pre class="gl-out" markdown="0"><code> 0 destro   destro   George  
 1 not      the      George  
 2 not      the      George  
 3 now      the      George  
 4 now      the      George  
 5 now      the      Bush    
 6 now      the      Bush    
 7 not      the      Bush    
 8 also     Ar       Bush    
 9 cold     Tokyo    Bush    
10 cooler   Tokyo    Bush    
11 cold     Tokyo    Washington
12 cold     Tokyo    Washington</code></pre>

Each column is one beginning. Line 0 shows the vectors before the first layer. Nothing has been computed yet, so what stands there is either a meaningless piece of a word, *destro*, or the last word of the text itself. Line 12 is the final answer of the model.

The opposite of *hot* appears at layer 9. At layer 10 *cooler* takes its place for a moment, and then *cold* comes back. Before layer 9 there are only common words that often follow *is*, such as *not* and *now*. The capital of Japan also appears at layer 9.

The third column is the most interesting. After *George* the model is going to say *Bush* from layer 5 to layer 10. Only layer 11 replaces him with *Washington*. George Bush was a president of the United States too, so the guess is understandable. The last layers corrected it.

## What it is used for

The lens shows where a mistake comes from. If the right answer was there in the middle and then disappeared, one has to look at the layers where it disappeared. If it never appeared, the model probably doesn’t know it.

In 2024 Chris Wendler and colleagues used it to study Llama 2, a model that has read mostly English texts. They gave it tasks in other languages, for example a translation from French into Chinese. In the middle layers the lens showed the right word in English, and only the last layers replaced it with the Chinese one.

## When it misleads

The last step was trained to read the vectors of the last layer. In the middle layers the same information may be written differently. Then the lens shows nonsense, although the model already has the answer. On some models, such as BLOOM, it shows almost nothing sensible.

In 2023 Nora Belrose and colleagues proposed a tuned lens. For each layer they train a small additional table that translates its vectors into the form the last step expects.

The lens answers one question, which word the model would say now. If you need to know something else, for example whether the model has noticed that a noun is plural, a [linear probe](/glossary/linear-probe/) will help, a simple program that is trained to find such properties in the vectors.
