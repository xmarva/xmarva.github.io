---
layout: term
permalink: /glossary/hallucination/
term: hallucination
title: Hallucinations
aka: Hallucination, confabulation
seo_title: AI hallucinations, why language models make things up
seo_description: "Why a language model confidently describes things that never were. What Whisper really writes when nobody speaks, GPT-2’s first king of Mars, and what helps."
answer: A hallucination is a smooth and confident account of something that never was. A model knows how to continue a text in the most plausible way. When it has nothing to lean on, the plausibility stays and the truth goes.
play:
  sounds:
    - { id: silence, name: Complete silence }
    - { id: faint, name: A faint hiss }
    - { id: loud, name: A loud hiss }
    - { id: chords, name: Chords }
  told:
    - { id: en, name: Told it is English }
    - { id: ru, name: Told it is Russian }
    - { id: none, name: Told nothing }
  dropped: it threw this line away by itself
  note: "Whisper is a model that writes speech down as text. It was given four recordings of thirty seconds each, and there is no voice in any of them. Every answer is real, from the lesson on Whisper. The Russian ones say “to be continued” and name the people who made the subtitles. Such lines sit where a video has already gone quiet, and that is probably where Whisper learned them."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Whisper from scratch and the whole experiment with silence"
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "The brain also guesses what it sees and hears, and sometimes it is wrong"
sources:
  - "Kalai, A. T., Nachum, O., Vempala, S. S., & Zhang, E. (2025). [Why language models hallucinate](https://arxiv.org/abs/2509.04664). arXiv."
  - "Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). ICASSP."
  - "Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). FAccT."
  - "Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of “hallucinatory experiences” in undergraduate students](https://doi.org/10.1016/S0005-7916%2801%2900029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144."
near: [softmax, perplexity, prior, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-hallucination.png
og_image_alt: AI hallucinations, why language models make things up
last_modified_at: 2026-12-29
---

{% include glossary/hallucination.liquid %}

## Why a model makes things up

At every step the model hands out probabilities to all its tokens, and they always add up to one. Some token has to win. Ask about something that doesn’t exist, and the model answers the way such questions are usually answered.

```python
from transformers import pipeline

gpt2 = pipeline("text-generation", model="gpt2")
story = gpt2("The first king of Mars was", max_new_tokens=17, do_sample=False)
print(story[0]["generated_text"])
```

<pre class="gl-out" markdown="0"><code>The first king of Mars was a man named Tiberius, who was a man of great wealth and power.</code></pre>

This is GPT-2. There never was a first king of Mars, and yet the sentence is flawless, since kings do tend to have names, wealth and power. Chance had no part in it. The model took the likeliest token every time, so it isn’t enough to lower the [temperature](/glossary/softmax/), which makes the choice of words less random. The hallucinations will stay.

## How often it happens

- Whisper large-v3 listened to 301,317 recordings without speech and wrote something for 40.3% of them. One answer in four was “thank you”.
- In Whisper’s transcripts of real speech, invented sentences turned up in about 1.4% of cases. More than a third of them could do harm, with violence that never happened, false statements about people or links that lead nowhere.

## What helps

- **Give it something to lean on.** Find the documents first, then ask for an answer based on them. This is how RAG works.
- **Keep the emptiness out.** A voice detector in front of Whisper means that silence never reaches it.
- **Allow “I don’t know”.** Adam Kalai and his colleagues noticed that nearly every benchmark gives a point for a lucky guess and nothing for honest ignorance. The model sits the exam like a student who hasn’t studied, and writes something, anything.

## People do something similar

In 2001, 44 students listened to white noise and were told that “White Christmas” might be playing faintly underneath. It never was. A third of them pressed the button at least once to say that they heard it. A strong expectation and a weak signal did the rest, as they do for Whisper in silence.
