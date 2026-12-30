---
layout: term
permalink: /glossary/symbol-grounding/
term: symbol-grounding
title: "Symbol grounding"
aka: "Symbol grounding problem, Harnad’s problem"
seo_title: "Symbol grounding, where words get their meaning"
seo_description: "The symbol grounding problem asks how a word can mean something if it is explained only by other words. The dictionary example, language models and Python code."
answer: "Symbol grounding is the question of how words get their meaning. A dictionary explains each word by other words, and those by others again. A person who knew none of them could turn its pages forever and never learn what a horse is. So at least some words must be tied to something besides words, to what we see, touch and do. The question is asked about language models too, since many of them learn only from text."
draw:
  label: "How many of the 11 words of a small dictionary become clear. 0 with nothing shown, 2 after one word is shown in life, all 11 after three words."
  rows:
    - { name: "nothing shown", width: 1, text: "0 of 11", rest: true }
    - { name: "1 word shown", width: 18, text: "2 of 11", rest: true }
    - { name: "3 words shown", width: 100, text: "11 of 11" }
  note: "In a small dictionary of 11 words each word is explained by the others. The bars show how many of them can be understood if the meaning of none, one or three words has been shown in life."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Whether a model that has never seen colours knows that teal lies between green and blue"
sources:
  - "Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). Physica D, 42(1–3), 335–346."
  - "Bender, E. M., & Koller, A. (2020). [Climbing towards NLU: on meaning, form, and understanding in the age of data](https://aclanthology.org/2020.acl-main.463/). ACL."
  - "Saysani, A., Corballis, M. C., & Corballis, P. M. (2018). [Colour envisioned: concepts of colour in the blind and sighted](https://doi.org/10.1080/13506285.2018.1465148). Visual Cognition, 26(5), 382–392."
near: [chinese-room, marys-room, language-of-thought, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-symbol-grounding.png
og_image_alt: "Symbol grounding, where words get their meaning"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A dictionary that leads in a circle

In 1990 Stevan Harnad suggested imagining that you are learning Chinese with a dictionary in which Chinese words are explained in Chinese. You look up one sign, find several others, look those up and find more. You never get out of the circle.

Let us do the same with a tiny English dictionary. In it a zebra is a horse with stripes, a horse is a big animal with legs, and so on. First the program goes from word to word. Then we show it the meaning of a few words in life and count how many of the others can be worked out from them.

```python
dictionary = {"zebra": ["horse", "stripes"], "horse": ["animal", "big", "legs"], "stripes": ["line", "many"],
              "animal": ["alive", "legs"], "big": ["many"], "legs": ["part", "animal"], "line": ["part", "long"],
              "alive": ["animal"], "many": ["big"], "part": ["many"], "long": ["line", "big"]}

def look_up(word, steps=5):                                  # each word sends us to the first word of its explanation
    path = [word]
    for _ in range(steps):
        path.append(dictionary[path[-1]][0])
    return " > ".join(path)

def understood(shown):                                       # a word is clear when all the words explaining it are clear
    clear = set(shown)
    while True:
        new = {w for w, words in dictionary.items() if w not in clear and all(x in clear for x in words)}
        if not new:
            return clear
        clear |= new

print(look_up("zebra"))
for shown in ([], ["animal"], ["animal", "many", "line"]):
    print(f"shown: {', '.join(shown) or 'nothing':18} clear: {len(understood(shown)):2} of {len(dictionary)}")
print("is zebra clear now?", "zebra" in understood(["animal", "many", "line"]))
```

<pre class="gl-out" markdown="0"><code>zebra &gt; horse &gt; animal &gt; alive &gt; animal &gt; alive
shown: nothing            clear:  0 of 11
shown: animal             clear:  2 of 11
shown: animal, many, line clear: 11 of 11
is zebra clear now? True</code></pre>

Without help the search soon goes round between *animal* and *alive*, and none of the 11 words is clear. After three words, *animal*, *many* and *line*, have been shown, all the rest can be understood, the zebra too, although nobody has shown it.

This is roughly what Harnad proposed. By symbols he meant words and other signs, and by grounding their link with what we perceive. The simplest words get their meaning from the senses, and the rest are built from them.

## What this has to do with AI

A language model reads billions of sentences. Many models have never seen a picture or touched anything. Do they know what red is, or do they only know which words stand next to the word “red”?

In 2020 Emily Bender and Alexander Koller made up a story about an octopus. It listens in on a telegraph cable between two islands and learns to answer like one of the people. But when the other person is attacked by a bear and asks how to fight it off with sticks, the octopus can’t help, because it has never seen either a bear or a stick.

## Text knows more than it seems

There is also evidence that something about the world can be learned from text alone. In [an essay on minds and computers](/blog/2025/minds-as-computers/) we took 50 names of colours and looked at which of them are close to each other in a language model that has never seen a picture. It turns each name into a set of numbers, and these sets can be compared. Teal turned out to lie between green and blue, and reds next to pinks. The likeness to real colours is moderate, but it can’t be put down to chance.

People blind from birth also know that orange is closer to red than to blue, from conversations. Those who can see have put this knowledge into the words.

## What remains open

- Models that take pictures and sound tie words to what is seen and heard. Whether this is enough to count as understanding is still argued about.
- Knowing the place of red among other colours and having the feeling of red are different things. More about this on the page about [Mary’s room](/glossary/marys-room/).
- Harnad was developing John Searle’s idea of the [Chinese room](/glossary/chinese-room/), where a person handles signs without understanding them.
