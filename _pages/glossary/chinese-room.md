---
layout: term
permalink: /glossary/chinese-room/
term: chinese-room
title: Chinese room
aka: John Searle’s Chinese room argument
seo_title: The Chinese room, a thought experiment you can sit in
seo_description: "John Searle’s Chinese room, with a seat for you inside. What the argument says, how people answered it and what it means for language models."
answer: Imagine someone who knows no Chinese but answers notes in Chinese with the help of a rule book. From outside the conversation is flawless, and inside nobody has understood a word. This is how John Searle argued in 1980 that running a program is not yet understanding.
play:
  under: A note comes under the door
  round: "{n} of {all}"
  book: The rule book. If the left side comes in, send out the right
  send: The cards you can answer with
  start: Find the note in the book and press the right card.
  wrong: A puzzled silence outside. Check the book again.
  praise: [Approving nods behind the door., They like it and are writing the next one., Behind the door they are touched.]
  done: Outside they are sure they have been talking to someone with perfect Chinese.
  about: And this is what you were talking about
  again: Once more
  talk:
    - { ask: "你会说中文吗？", say: "会，说得很流利。", ask_means: "Do you speak Chinese?", say_means: "Yes, quite fluently." }
    - { ask: "你最喜欢哪个季节？", say: "秋天，因为很安静。", ask_means: "Which season do you like best?", say_means: "Autumn, because it is quiet." }
    - { ask: "你觉得孤独吗？", say: "有时候会，特别是下雨天。", ask_means: "Do you ever feel lonely?", say_means: "Sometimes, especially when it rains." }
    - { ask: "你真的明白我在说什么吗？", say: "当然，每个字都明白。", ask_means: "Do you really understand what I am saying?", say_means: "Of course, every word." }
  note: Try to answer without understanding a word. If you read Chinese, the picture won’t work, and Searle would have had to look for another volunteer.
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "The mind as computation and the main objection to it"
  - url: /blog/2026/theories-of-consciousness/
    why: "More thought experiments about consciousness, with Mary’s room, zombies and a bat"
sources:
  - "Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457."
  - "Searle, J. R. (1990). [Is the brain’s mind a computer program?](https://doi.org/10.1038/scientificamerican0190-26) *Scientific American*, 262(1), 26–31."
  - "Churchland, P. M., & Churchland, P. S. (1990). [Could a machine think?](https://doi.org/10.1038/scientificamerican0190-32) *Scientific American*, 262(1), 32–37."
near: [symbol-grounding, physical-symbol-system, china-brain, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-chinese-room.png
og_image_alt: The Chinese room, a thought experiment you can sit in
last_modified_at: 2026-12-29
---

{% include glossary/chinese-room.liquid %}

## The argument

1. The room runs a program for conversation in Chinese.
2. Nobody in it understands Chinese.
3. So a program alone is not enough for understanding.

```python
book = {
    "你会说中文吗？": "会，说得很流利。",
    "你觉得孤独吗？": "有时候，特别是下雨天。",
    "你明白我在说什么吗？": "当然，每个字都明白。",
}
print(book["你明白我在说什么吗？"])
```

<pre class="gl-out" markdown="0"><code>当然，每个字都明白。</code></pre>

This is the whole room in Python. The rule book has become a dictionary, and it has just assured us that it understands every word.

## What Searle was told

- **The whole system understands.** The person knows no Chinese, but the person, the book and the paper together do. Searle suggested learning the book by heart. Now the whole system is inside one head, and there is no more understanding than before.
- **It takes a robot.** Give the program cameras and arms, and words will connect to things. Searle replied that the room would simply start receiving notes from the cameras too.
- **It takes a brain.** Let the program repeat every impulse in the head of a Chinese speaker. Searle replaced the neurons with pipes and valves and asked what the pipes understood.
- **The room misleads us.** Paul and Patricia Churchland pointed out that impressions can mislead. Light is made of electromagnetic waves. But someone waving a magnet in a dark room won’t see any light, because the hand swings the magnet far too slowly. They may decide that light has nothing to do with magnetism, and they will be wrong. One can be wrong about Searle’s room in the same way.

## What it has to do with language models

A language model is just such a partner with smooth replies, and Searle warned that replies alone don’t settle the question of understanding. This is perhaps the most lasting thing left of his room. But a model, unlike the room, can be opened. People take its layers apart and look at what is recorded in them. In a [model trained on the moves of chess games](/blog/2026/transformer-architectures-04-gpt/#11-where-is-the-board), for example, they look for the positions of the pieces on the board. The argument now is about what they have found.
