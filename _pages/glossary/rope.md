---
layout: term
permalink: /glossary/rope/
term: rope
title: "RoPE"
aka: "Rotary position embedding, rotary positions"
seo_title: "RoPE, how rotary position embeddings work"
seo_description: "How RoPE tells a language model the order of words by turning vectors. Clock hands you can move, the formula in plain words, PyTorch code and a trap."
answer: "RoPE tells a language model where each word stands in a text. Before two words are compared, the model makes a list of numbers for each of them. RoPE takes these numbers in pairs, treats each pair as the hand of a clock and turns it. The further the word is from the beginning of the text, the more its hands are turned. So the result of the comparison depends on the words themselves and on the distance between them. The name is short for rotary position embedding."
play:
  fast: "Fast pair"
  middle: "Middle pair"
  slow: "Slow pair"
  between: "between the hands"
  place: "Place of the first word"
  apart: "Distance to the second"
  label: "Three dials with two hands each. One hand belongs to the first word, the other to the second."
  note: "Three pairs of numbers of two words, drawn as the hands of a clock. The bright hand belongs to the first word and the grey one to the second. Move the first word along the text. Both hands turn, and the angle between them stays the same. Then change the distance, and the angle changes too."
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "RoPE in code, checked against the formula of Llama"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "What happens to the angles in a text that is too long"
sources:
  - "Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv."
  - "Touvron, H., Lavril, T., Izacard, G., et al. (2023). [LLaMA: open and efficient foundation language models](https://arxiv.org/abs/2302.13971). arXiv."
  - "Wang, P., Bai, S., Tan, S., et al. (2024). [Qwen2-VL: enhancing vision-language model’s perception of the world at any resolution](https://arxiv.org/abs/2409.12191). arXiv."
near: [positional-encoding, yarn, query-key-value, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-rope.png
og_image_alt: "RoPE, how rotary position embeddings work"
last_modified_at: 2026-12-29
---

{% include glossary/rope.liquid %}

## Why a model has to be told the order

In a language model words learn about each other through [attention](/glossary/self-attention/). This is a step in which every word is compared with the others and takes information from those that suit it best. Attention by itself doesn’t notice the order of words. For it, *the dog bit the man* and *the man bit the dog* are the same set of words.

In the first [transformers](/glossary/transformer/), the kind of network that language models are built on, the place of a word was [added to its vector](/glossary/positional-encoding/), the list of numbers that describes the word. RoPE leaves this vector alone. It is needed later, at the moment when two words are compared.

For the comparison the model calculates two more lists of numbers from the vector of every word, [a query and a key](/glossary/query-key-value/). The query says what the word is looking for, and the key says by what others can find it. RoPE turns both.

## How numbers can be turned

Say a query consists of 64 numbers. Let us split them into 32 pairs. Two numbers are the coordinates of a point on a plane, so each pair can be drawn as a hand on a dial. For the word at the place $$m$$, the hand number $$i$$ is turned by the angle

$$m \cdot \theta_i, \qquad \theta_i = b^{-2i/d}.$$

Here $$\theta_i$$ is the speed of the hand, the angle by which it moves with every next word. It depends on the number of the pair $$i$$, which is counted from zero, on the length of the list $$d$$ and on the number $$b$$, called the base. The base is chosen once for the whole model, and often it is 10,000.

The formula gives the angle in radians, and one radian is about 57 degrees. For the first hand $$i$$ is zero and the speed is one, so it moves by 57 degrees with every word. The last hand, number 31, moves by less than a hundredth of a degree.

## Why only the distance matters

To compare a query with a key, the model multiplies the first number of one by the first number of the other, the second by the second and so on, and adds the products up. For one pair the result depends on the length of the two hands and on the angle between them. If both words move a hundred places further, both hands turn by the same extra angle, and the angle between them stays as it was.

```python
import torch

def rope(vector, place, base=10_000):
    d = len(vector)
    # one angle for each pair of numbers
    angle = place * base ** (-torch.arange(0, d, 2) / d)
    x, y = vector[0::2], vector[1::2]
    turned = (x * angle.cos() - y * angle.sin(),
              x * angle.sin() + y * angle.cos())
    return torch.stack(turned, -1).flatten()

torch.manual_seed(0)
query, key = torch.randn(64), torch.randn(64)
for i, j in [(5, 2), (105, 102), (1005, 1002), (5, 4)]:
    print(f"places {i} and {j}, score {rope(query, i) @ rope(key, j):.3f}")
```

<pre class="gl-out" markdown="0"><code>places 5 and 2, score -8.281
places 105 and 102, score -8.281
places 1005 and 1002, score -8.281
places 5 and 4, score -11.456</code></pre>

The query and the key here are random, and the score is the result of comparing them. In the first three lines the words are three places apart, and the score is the same at the beginning of the text and a thousand words later. In the last line they are neighbours, and the score is different.

So it is enough for a model to learn once what “the previous word” or “three words back” means, and it will work anywhere in the text.

## Why the hands move at different speeds

The first hand goes round in about six words. It tells neighbouring words apart very well, but after six words it comes back to almost the same point, and two words at this distance look nearly the same to it. The last hand in our example needs 47,117 words for one turn. It hardly notices neighbours, but it can tell the beginning of a chapter from its end. On a clock, the hand for seconds and the hand for hours divide the work in the same way.

The base decides how slow the slowest hand will be. The longer the texts, the larger the base that is usually chosen. The table counts the length of texts in tokens, that is, in words and pieces of words. In all three models a query has 128 numbers, twice as many as in our example, so with the same base of 10,000 the slowest hand is a little slower than ours.

| Model | Length of the texts in training | Base | One turn of the slowest hand |
|---|---|---|---|
| Llama 2 7B | 4,096 tokens | 10,000 | 54 thousand tokens |
| Llama 3 8B | 8,192 tokens | 500,000 | 2.6 million tokens |
| Qwen3 8B | 32,768 tokens | 1,000,000 | 5.1 million tokens |

## What is left unturned

Every word also has a third list of numbers, the value. It holds what the word tells the others once the comparison has shown that they need it. RoPE doesn’t touch this list, because the place of a word is needed only for the comparison.

RoPE also isn’t used when the words of one text are compared with the words of another, as in a translator that matches a Russian phrase with an English one. The distance between the fifth word of one and the third word of the other means nothing.

## A trap when you move a model to another program

There are two ways to make the pairs. In our code the neighbours form a pair, the first number with the second, the third with the fourth. The library of Hugging Face, with which most open models are run, pairs the first half of the list with the second half, so in a list of 64 numbers the first goes with the thirty-third.

Both ways work equally well if the model is trained and run with the same one. But the weights of a model, the numbers it learned in training, may come from one program and the code from another. Then there will be no error message, and the answers will get much worse.

We tried this on the small language model Pythia-160m. Its error in guessing the next token rose from 2.54 to 5.38. The first number means that the model hesitates as if between thirteen equally likely tokens, and the second, as if between two hundred. That is why the script that converts the weights of Llama for Hugging Face also puts the numbers in a different order.

## Where it is used

RoPE was proposed in 2021 by Jianlin Su and his colleagues. Today it is used in Llama, Mistral, Qwen, DeepSeek and gpt-oss.

It also suits pictures. For a model a picture is cut into small squares, and each of them has a row and a column. So in the model Qwen2-VL one part of the hands turns with the row, another with the column, and a third with the moment in time, if it is a video. We build this in the [lesson on models that see](/blog/2026/transformer-architectures-13-vlm/).

RoPE doesn’t let a model read texts of any length, though. In a text much longer than those in training the slow hands reach angles that the model has never seen, and it guesses the next word far worse. A way to fix this is described on the page about [YaRN](/glossary/yarn/).
