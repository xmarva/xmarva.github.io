---
layout: term
permalink: /glossary/marrs-levels/
term: marrs-levels
title: "Marr’s three levels"
aka: "Levels of analysis, computational, algorithmic and implementational levels"
seo_title: "Marr’s three levels, what, how and out of what"
seo_description: "Marr’s three levels are three questions about any mind or machine. What does it compute, by what method, and what is it made of. Examples and Python code."
answer: "Marr’s three levels are three questions that can be asked about any device or mind. What task does it solve and why, by what method does it solve it, and what is it made of. They were set out by David Marr, who studied vision, in a book published in 1982. The answers hardly depend on each other. The same task can be solved in different ways, and the same method can be carried out by a brain, a processor or a person with a pencil. So it helps in an argument to agree first which of the questions is being discussed."
draw:
  label: "The three levels on the example of a cash register. What, adds prices. How, in columns with a carry. Out of what, wheels or a chip."
  cells:
    - { name: "what", cells: ["+adds up prices"] }
    - { name: "how", cells: ["+in columns, with a carry"] }
    - { name: "out of what", cells: ["+wheels or a chip"] }
  note: "The three questions asked about a cash register in a shop. Its task has stayed the same for more than a hundred years, while the method and the parts have changed."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "What exactly people mean when they say that the mind is a computer"
sources:
  - "Marr, D. (1982). [Vision](https://archive.org/details/vision00davi). W. H. Freeman."
near: [physical-symbol-system, language-of-thought, texture-bias, moravecs-paradox]
og_image: https://modelsofmind.com/assets/img/glossary/card-marrs-levels.png
og_image_alt: "Marr’s three levels, what, how and out of what"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A cash register in a shop

**What it computes and why.** It adds prices. Addition suits this because the sum doesn’t depend on the order in which the goods are put on the counter, and if you put something back, you get your money back. This is the *computational* level.

**How.** It can add in columns, as at school, or in ones and zeros. This is the level of *representation and algorithm*, that is, how the numbers are written down and what steps are done with them.

**Out of what.** An old register had toothed wheels, a new one has a chip. This is the level of *implementation*.

## One task, three methods

Let us add 478 and 356 in three ways and count the steps.

```python
def by_counting(a, b):                                  # add one, again and again
    steps = 0
    while b > 0:
        a, b, steps = a + 1, b - 1, steps + 1
    return a, steps

def by_columns(a, b):                                   # digit by digit with a carry, as at school
    result, carry, place, steps = 0, 0, 1, 0
    while a or b or carry:
        digit = a % 10 + b % 10 + carry
        result, carry, steps = result + digit % 10 * place, digit // 10, steps + 1
        a, b, place = a // 10, b // 10, place * 10
    return result, steps

def by_bits(a, b):                                      # with ones and zeros, as in a processor
    steps = 0
    while b:
        a, b, steps = a ^ b, (a & b) << 1, steps + 1
    return a, steps

for name, method in (("counting on", by_counting), ("in columns", by_columns), ("in binary", by_bits)):
    total, steps = method(478, 356)
    print(f"{name:11} 478 + 356 = {total}  steps {steps}")
```

<pre class="gl-out" markdown="0"><code>counting on 478 + 356 = 834  steps 356
in columns  478 + 356 = 834  steps 3
in binary   478 + 356 = 834  steps 5</code></pre>

The answer is the same, so at the first level these programs can’t be told apart. At the second they are quite different. Counting on by ones takes 356 steps, adding in columns takes three, and adding in ones and zeros takes five.

An experimenter who sees only answers won’t find out which method is used. One has to look at something else, for example at time. If adding eight takes someone much longer than adding two, they may be counting on by ones, as small children do.

## Why brain scientists need the levels

Marr thought that people were starting from the wrong end. They recorded single nerve cells and hoped to understand vision. But “trying to understand perception by studying only neurons”, he wrote, is like trying to understand the flight of a bird by studying only feathers. First one needs to know why wings are needed and how the air behaves.

An example is how we judge distance with two eyes. The task is to find how far away a thing is from the shift between the pictures in the left and the right eye. The method is to look for points that match in the two pictures. The implementation is particular cells in the part of the brain that deals with vision.

## Where it helps to avoid confusion

- “The brain isn’t a computer, it has no processor” is about the third level. Those who compare the mind to a computation usually speak of the first two.
- “The network solves the task as well as a person does” is about the first. It may still do this in quite a different way, for example by looking at the [texture](/glossary/texture-bias/) when people look at the shape.
- “Researchers found out how a network adds numbers” is about the second.

## Limits

Marr himself admitted that the levels are linked, though loosely. The material affects the method. Nerve cells are slow, they fire at most a few hundred times a second, but there are billions of them, so the brain suits methods in which a lot is done at once. Many scientists today also use the lower level as a source of hints about the upper ones.
