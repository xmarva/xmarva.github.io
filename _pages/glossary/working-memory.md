---
layout: term
permalink: /glossary/working-memory/
term: working-memory
title: "Working memory"
aka: "Short-term memory, memory span"
seo_title: "Working memory, how much a mind can hold at once"
seo_description: "Working memory holds what a person needs right now, usually about four things. How it is measured with coloured squares, why it fails, and how AI differs."
answer: "Working memory is what a person keeps in mind right now to do something with it, for example the digits of a phone number while dialling it or an intermediate result in mental arithmetic. There is little room in it, for most people three or four things, and without repeating them they fade in a few seconds. Long-term memory, where the names of friends and the way home are kept, has no such narrow limit."
draw:
  label: "Share of answers in which people correctly remembered the colour, by the number of squares. One 99 percent, two 92, four 71, six 56."
  rows:
    - { name: "1 square", width: 99, text: "99%" }
    - { name: "2 squares", width: 92, text: "92%" }
    - { name: "4 squares", width: 71, text: "71%" }
    - { name: "6 squares", width: 56, text: "56%", rest: true }
  note: "In an experiment by Paul Bays and colleagues people saw coloured squares and then had to find the colour of one of them on a colour wheel. The bars show in what share of the trials the colour had been remembered, worked out from how exact the answers were. This is harder than noticing a change of colour, as in the experiment below."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "How memory mixes up colours and places in people and in a model"
sources:
  - "Luck, S. J., & Vogel, E. K. (1997). [The capacity of visual working memory for features and conjunctions](https://doi.org/10.1038/36846). Nature, 390, 279–281."
  - "Cowan, N. (2001). [The magical number 4 in short-term memory](https://doi.org/10.1017/S0140525X01003922). Behavioral and Brain Sciences, 24(1), 87–114."
  - "Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). [The precision of visual working memory is set by allocation of a shared resource](https://doi.org/10.1167/9.10.7). Journal of Vision, 9(10), 7."
near: [binding-problem, context-window, visual-search, needle-in-a-haystack]
og_image: https://modelsofmind.com/assets/img/glossary/card-working-memory.png
og_image_alt: "Working memory, how much a mind can hold at once"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How much fits in it

In 1956 the psychologist George Miller wrote about “the magical number seven, plus or minus two”. A person can repeat about seven digits heard once. But digits are easy to join into groups. If one takes away this help, about four things are left. This number was proposed by Nelson Cowan in 2001.

A group can be large. The letters F B I C I A are six things, but for one who knows the words FBI and CIA they are two. This is why a chess master remembers a position from a game at a glance, and pieces placed at random not much better than a beginner.

## An experiment with squares

In 1997 Steven Luck and Edward Vogel showed people several coloured squares for a tenth of a second. Then after a pause a picture appeared again, and one had to say whether a colour had changed. Up to three or four squares there were almost no errors, and then there were more and more.

Let us make a model of this experiment. In the memory there are four places. If the square asked about got into memory, the answer is right, and if not, it is a guess.

```python
import numpy as np

rng = np.random.default_rng(0)
def share_right(squares, slots=4, tries=20000):
    right = 0
    for _ in range(tries):
        kept = rng.permutation(squares)[:slots]      # the squares that got into memory, four at most
        asked = rng.integers(squares)                # the question is whether this square has changed its colour
        if asked in kept:
            right += 1                               # it is remembered, so the answer is right
        else:
            right += rng.random() < 0.5              # it isn't, so the answer is a guess
    return right / tries

for squares in (2, 4, 6, 8, 12):
    print(f"{squares:2} squares   right answers {share_right(squares):4.0%}")
```

<pre class="gl-out" markdown="0"><code> 2 squares   right answers 100%
 4 squares   right answers 100%
 6 squares   right answers  83%
 8 squares   right answers  74%
12 squares   right answers  67%</code></pre>

Up to four squares there are no mistakes, with eight squares 74% of the answers are right, and with twelve 67%. A similar curve was obtained with people.

## Mistakes in memory

A colour may also be remembered well but given to the wrong square. In an experiment by Paul Bays and colleagues six squares were shown, and in about a quarter of the answers people exactly named the colour of another square. This is the [binding problem](/glossary/binding-problem/) again, now in memory.

There is a dispute about how it all works. Some think that there are several separate places in memory, as in our program. Others think that there is a common supply of attention, and the more things there are, the less exactly each is remembered. Real data show both, a limit in number and a loss of accuracy.

## Is it the same in AI

A language model has a [context window](/glossary/context-window/), the text that it can see now. It is sometimes compared to working memory, but it is much larger, hundreds of pages, and everything in it is stored word for word. A person keeps only a few things, but knows how to choose the important ones.

Still, a model may also mix things up. When a text has many similar details, it finds what is needed less often. A simple test of this is on the page [needle in a haystack](/glossary/needle-in-a-haystack/).

## What is useful in everyday life

- Write down intermediate results, and there will be room for thinking.
- Give instructions in pieces of three or four steps.
- Don’t make a person remember something from one screen to another. This is an old rule for those who design programs.
