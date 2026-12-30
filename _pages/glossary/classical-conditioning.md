---
layout: term
permalink: /glossary/classical-conditioning/
term: classical-conditioning
title: "Classical conditioning"
aka: "Pavlovian conditioning, conditioned reflex"
seo_title: "Classical conditioning, Pavlov’s dogs and surprise"
seo_description: "In classical conditioning a signal begins to stand for what follows it. Pavlov’s dogs, why a second signal is ignored, and the Rescorla–Wagner rule in Python."
answer: "Classical conditioning is a kind of learning in which a neutral signal becomes linked with an important event that comes after it. Ivan Pavlov’s dogs began to drool at a sound that announced food. People learn in the same way, for example the sound of a dentist’s drill makes us tense up in advance. The learning goes on only while the event is a surprise."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "How learning from surprise works in the brain and in programs"
sources:
  - "Pavlov, P. I. (2010). [Conditioned reflexes: An investigation of the physiological activity of the cerebral cortex](https://doi.org/10.5214/ans.0972-7531.1017309). Annals of Neurosciences, 17(3), 136–141."
  - "Rescorla, R. A. (1988). [Pavlovian conditioning. It's not what you think it is](https://doi.org/10.1037//0003-066x.43.3.151). American Psychologist, 43(3), 151–160."
  - "Steinberg, E. E., Keiflin, R., Boivin, J. R., et al. (2013). [A causal link between prediction errors, dopamine neurons and learning](https://doi.org/10.1038/nn.3413). Nature Neuroscience, 16(7), 966–973."
  - "Garcia, J., & Koelling, R. A. (1966). [Relation of cue to consequence in avoidance learning](https://doi.org/10.3758/bf03342209). Psychonomic Science, 4, 123–124."
near: [reward-prediction-error, dopamine, amygdala, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-classical-conditioning.png
og_image_alt: "Classical conditioning, Pavlov’s dogs and surprise"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/classical-conditioning.liquid %}

## Pavlov’s dogs

Ivan Pavlov studied digestion and in 1904 received the Nobel Prize for it. Something got in the way of his experiments. The dogs began to drool even before the food, when they saw the bowl or heard the steps of the person who fed them.

He decided to examine it. A sound was given and then food, again and again. After some time the sound alone was enough. As a rule it was a metronome or a buzzer, while the famous bell was used only in some of the experiments.

If the sound is later given many times without food, the drooling fades. But the link isn’t erased. Next morning the dog may again drool at the sound.

## Surprise is what matters

It was long thought that a signal and food only have to come together often. In 1968 Leon Kamin showed that this isn’t enough. Rats first learned that a noise means an electric shock. Then a light was added to the noise. The shock came after both of them, but the rats weren’t afraid of the light alone. They already knew everything from the noise, and the light added nothing.

In 1972 Robert Rescorla and Allan Wagner wrote this down in one line. The strength of a link changes by a share of the difference between what came and what was expected.

```python
def train(expect, signals, food, times, rate=0.2):
    """Every signal that was there changes by a share of the surprise."""
    for _ in range(times):
        surprise = food - sum(expect[s] for s in signals)
        for s in signals:
            expect[s] += rate * surprise
    return expect

def show(expect):
    return ", ".join(f"{s} {v:.2f}" for s, v in expect.items())

print("bell, 5 times:               ", show(train({"bell": 0}, ["bell"], 1, 5)))
print("bell, 20 times:              ", show(train({"bell": 0}, ["bell"], 1, 20)))
print("then 20 times without food:  ", show(train({"bell": 1}, ["bell"], 0, 20)))
print("bell and light from the start:", show(train({"bell": 0, "light": 0}, ["bell", "light"], 1, 20)))
print("the bell is known, add light: ", show(train({"bell": 0.99, "light": 0}, ["bell", "light"], 1, 20)))
```

<pre class="gl-out" markdown="0"><code>bell, 5 times:                bell 0.67
bell, 20 times:               bell 0.99
then 20 times without food:   bell 0.01
bell and light from the start: bell 0.50, light 0.50
the bell is known, add light:  bell 0.99, light 0.00</code></pre>

The number shows how strongly the dog expects food, from 0 for not at all to 1 for quite sure. After five dinners it is 0.67, after twenty 0.99. Without food the expectation goes down to almost zero. If a bell and a light were together from the beginning, each gets half. And if the bell is already known, the light gets nothing at all.

The same line is found in machine learning. This is how a simple network with one layer is trained. The cells that release [dopamine](/glossary/dopamine/) send just such a difference. There is more about it on the page about the [reward prediction error](/glossary/reward-prediction-error/).

## One dinner is enough

There are exceptions to every rule. In 1966 John Garcia gave rats sweet water and later made them feel sick. After a single time they avoided the taste. A light or a sound couldn’t be linked with sickness in this way.

So the brain is ready in advance for some links. For an animal that eats all sorts of things it is useful to suspect the food.

## In medicine

**Phobias** are treated by meeting the frightening thing gently and many times, without anything bad happening. This is the experiment with a sound without food.

**Placebos.** If a person has taken a real medicine many times, a similar pill without it can sometimes cause a part of the effect.

**Addiction.** The sight of a familiar place or a syringe is enough to cause craving. So a move or a change of company may help.
