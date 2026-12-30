---
layout: term
permalink: /glossary/theory-of-mind/
term: theory-of-mind
title: "Theory of mind"
aka: "Mentalizing"
seo_title: "Theory of mind, how we know what others are thinking"
seo_description: "Theory of mind is the ability to understand that another person may believe something wrong. The Sally and Anne test, children, the brain and language models."
answer: "Theory of mind is the ability to understand that other people have their own thoughts, wishes and knowledge, and that these may differ from ours and from the truth. Thanks to it we understand hints, lies and jokes. Most children pass the simplest test of it at four or five."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "How the idea of the mind as a computer appeared and what it can’t explain"
sources:
  - "Premack, D., & Woodruff, G. (1978). [Does the chimpanzee have a theory of mind?](https://doi.org/10.1017/S0140525X00076512) Behavioral and Brain Sciences, 1(4), 515–526."
  - "Wimmer, H., & Perner, J. (1983). [Beliefs about beliefs: representation and constraining function of wrong beliefs in young children's understanding of deception](https://doi.org/10.1016/0010-0277(83)90004-5). Cognition, 13(1), 103–128."
  - "Baron-Cohen, S., Leslie, A. M., & Frith, U. (1985). [Does the autistic child have a \"theory of mind\"?](https://doi.org/10.1016/0010-0277(85)90022-8). Cognition, 21(1), 37–46."
  - "Saxe, R., & Kanwisher, N. (2003). [People thinking about thinking people. The role of the temporo-parietal junction in \"theory of mind\"](https://doi.org/10.1016/S1053-8119(03)00230-1). NeuroImage, 19(4), 1835–1842."
  - "Kosinski, M. (2024). [Evaluating large language models in theory of mind tasks](https://doi.org/10.1073/pnas.2405460121). PNAS, 121(45), e2405460121."
  - "Strachan, J. W. A., Albergo, D., Borghini, G., et al. (2024). [Testing theory of mind in large language models and humans](https://doi.org/10.1038/s41562-024-01882-z). Nature Human Behaviour, 8(7), 1285–1295."
  - "Milton, D. E. M. (2012). [On the ontological status of autism: the ‘double empathy problem’](https://doi.org/10.1080/09687599.2012.710008). Disability & Society, 27(6), 883–887."
near: [mirror-neurons, episodic-memory, executive-function, prisoners-dilemma]
og_image: https://modelsofmind.com/assets/img/glossary/card-theory-of-mind.png
og_image_alt: "Theory of mind, how we know what others are thinking"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/theory-of-mind.liquid %}

## Sally and Anne

Sally puts a marble in a basket and goes for a walk. While she is away, Anne moves it into a box. Sally comes back and wants to play. Where will she look for the marble?

For an adult it isn’t even a question. She will look in the basket, because she doesn’t know that the marble has been moved. A child of three usually points at the box. The child knows where the marble is, and it seems to the child that everybody knows it.

The first test of this kind was devised in 1983 by Heinz Wimmer and Josef Perner, and in it a boy called Maxi looked for his chocolate. Children begin to pass it at about four or five, and this is so in very different countries.

## What has to be kept in mind

To answer correctly, one has to keep two pictures at once. One is the world as it is. The other is the world as Sally sees it, and it is updated only by what she has seen herself.

```python
class Person:
    def __init__(self, name):
        self.name, self.believes = name, {}

    def see(self, thing, place):
        self.believes[thing] = place

sally, anne = Person("Sally"), Person("Anne")
world = {}

def move(thing, place, witnesses):
    world[thing] = place
    for person in witnesses:                                    # only those who are in the room learn about it
        person.see(thing, place)

move("marble", "basket", [sally, anne])
move("marble", "box", [anne])                                   # Sally has gone for a walk

print("the marble is in the", world["marble"])
print("Anne will look in the", anne.believes["marble"])
print("Sally will look in the", sally.believes["marble"])
```

<pre class="gl-out" markdown="0"><code>the marble is in the box
Anne will look in the box
Sally will look in the basket</code></pre>

In this program every person has a separate list of beliefs. When the marble is moved, only those who are in the room learn about it. This is why Sally’s list is out of date.

We do this all the time. We don’t retell a film to a friend who was sitting next to us. We hide a present. We understand that “nice weather” said in the rain is a joke, because the other person sees the same rain and knows that we see it.

## Where it is in the brain

Rebecca Saxe and Nancy Kanwisher had people in a scanner read short stories. In some of them it was important what the character thinks, and in others what the character looks like. A region above and behind the ear, where the temporal and the parietal lobes meet, responded to thoughts much more strongly.

In 1985 Simon Baron-Cohen’s group found that many autistic children answer Sally’s question wrongly. It was long said that autistic people have no theory of mind. Today this is considered too crude. Many of them pass such tests, and other people are also bad at understanding autistic people, so the difficulty goes both ways.

## Do language models have it?

In 2024 Michal Kosinski gave language models 40 new problems of this kind. The early models solved none. The version of GPT-4 from the summer of 2023 solved 75%, about as many as six-year-old children.

What this means is disputed. The model has read a huge number of stories in which somebody is mistaken, and it may have caught their pattern. In another large study of the same year the models coped with false beliefs and hints but were worse at noticing that somebody had said something tactless. So a correct answer about Sally is a good sign, but it doesn’t tell us how the answer was reached.

The term itself comes from a question about animals. In 1978 David Premack and Guy Woodruff asked whether a chimpanzee has a theory of mind. This is still being argued about.
