---
layout: term
permalink: /glossary/basal-ganglia/
term: basal-ganglia
title: "Basal ganglia"
aka: "Basal nuclei"
seo_title: "Basal ganglia, how the brain chooses what to do"
seo_description: "The basal ganglia hold every action back and let one through. A small model in Python, Parkinson’s disease, a man who couldn’t walk but could cycle, and habits."
answer: "The basal ganglia are several clusters of nerve cells deep in the brain. They help to choose one action out of many and to hold back the rest. Dopamine makes this choice easier. When there is little of it, as in Parkinson’s disease, it becomes hard to begin a movement. Habits also depend on the basal ganglia."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What dopamine has in common with the training of programs"
sources:
  - "Redgrave, P., Prescott, T. J., & Gurney, K. (1999). [The basal ganglia: a vertebrate solution to the selection problem?](https://doi.org/10.1016/S0306-4522(98)00319-4). Neuroscience, 89(4), 1009–1023."
  - "DeLong, M. R. (1990). [Primate models of movement disorders of basal ganglia origin](https://doi.org/10.1016/0166-2236(90)90110-V). Trends in Neurosciences, 13(7), 281–285."
  - "Snijders, A. H., & Bloem, B. R. (2010). [Images in clinical medicine. Cycling for freezing of gait](https://doi.org/10.1056/NEJMicm0810287). New England Journal of Medicine, 362(13), e46."
  - "Yin, H. H., & Knowlton, B. J. (2006). [The role of the basal ganglia in habit formation](https://doi.org/10.1038/nrn1919). Nature Reviews Neuroscience, 7(6), 464–476."
  - "Graybiel, A. M. (2008). [Habits, rituals, and the evaluative brain](https://doi.org/10.1146/annurev.neuro.29.051605.112851). Annual Review of Neuroscience, 31, 359–387."
near: [dopamine, reward-prediction-error, procedural-memory, motor-cortex]
og_image: https://modelsofmind.com/assets/img/glossary/card-basal-ganglia.png
og_image_alt: "Basal ganglia, how the brain chooses what to do"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/basal-ganglia.liquid %}

## Many wishes and one body

You are sitting in an armchair. You want a drink, you ought to stand up, and your ear itches. All three can’t be done at once with the same hands, so something has to win.

In 1999 Peter Redgrave and his colleagues suggested that the basal ganglia deal with this. The different parts of the brain propose actions, and the basal ganglia choose. This arrangement is found in fish, birds and people, so it is more than 500 million years old.

## The brake that is always on

The choice works in an unexpected way. The output cells of the basal ganglia are active all the time and hold back every movement. To let an action through, they have to fall silent for a moment, and only for this action.

Here is a very small model of it. A strong wish releases its own brake, and dopamine makes the brake weaker.

```python
wishes = {"drink": 0.9, "stand up": 0.6, "scratch": 0.5}

def choose(wishes, dopamine):
    """Every action is held by a brake; a wish releases its own brake, and dopamine helps it."""
    brake = 1.4 - dopamine
    return [action for action, wish in wishes.items() if wish > brake] or ["nothing starts"]

for name, dopamine in (("too little", 0.3), ("normal", 0.7), ("too much", 1.0)):
    print(f"dopamine {name:10s}: {', '.join(choose(wishes, dopamine))}")
```

<pre class="gl-out" markdown="0"><code>dopamine too little: nothing starts
dopamine normal    : drink
dopamine too much  : drink, stand up, scratch</code></pre>

With a normal amount of dopamine one action goes through. With too little nothing starts. With too much all three begin at once.

## Parkinson’s disease

In Parkinson’s disease the cells that supply the basal ganglia with dopamine die. A person wants to take a step and can’t begin. Medicines that give the brain dopamine help, and so does a thin electrode through which a weak current corrects the faulty rhythm of the cells.

In 2010 doctors in the Netherlands described a man of 58 who could barely take a few steps without falling. Yet he rode a bicycle easily, turned and stopped. Perhaps the pedals themselves suggest the next movement, so there is less to begin. Some patients are helped in the same way by stripes on the floor, which show where to step.

The opposite happens too. In Huntington’s disease the brake is too weak, and the arms and legs move by themselves.

## How a habit appears

At first you think about each turn on the way to a new job. A month later you arrive and don’t remember the way at all. While an action is new, it depends on its goal. After many repetitions it is started by the place or the time of day.

This has been studied in rats. A rat that has pressed a lever for food for only a short time stops doing it when it is full. After long training it goes on pressing even when it doesn’t want the food. If one part of the basal ganglia is damaged, such a habit doesn’t form.

Breaking a habit is hard for the same reason. It is easier to change the circumstances that start it, for example to take the sweets off the desk.
