---
layout: term
permalink: /glossary/encoding-model/
term: encoding-model
title: "Encoding model"
aka: "Voxelwise encoding model"
seo_title: "Encoding model, predicting how a brain will respond"
seo_description: "An encoding model predicts how each point of the brain will respond to a sound, a picture or a story. How it is trained and checked, with a Python example."
answer: "An encoding model is a program that predicts how a brain will respond to something a person sees or hears. It is given a description of a story or a picture in numbers and gives out the expected activity of each point of the brain. It is trained on hours of recordings of one person. If the model predicts the response to a new story well, the numbers it was given describe something that this part of the brain really reacts to."
draw:
  label: "How closely the prediction matched the recording for three points of an invented brain. 0.65 for a point that listens to sound, 0.60 for one that answers to people and places, −0.12 for one that has nothing to do with the story."
  rows:
    - { name: "sound", width: 65, text: "0.65" }
    - { name: "people", width: 60, text: "0.60" }
    - { name: "unrelated", width: 0, text: "−0.12", rest: true }
  note: "How closely the prediction matched a new recording for three points of a made-up brain. 1 is a full match, and values around 0 mean that nothing could be predicted."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "An encoding model built on GPT-2 for a real recording of a brain"
sources:
  - "Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). Nature, 452, 352–355."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532, 453–458."
  - "Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). Nature Neuroscience, 26, 858–866."
near: [fmri, noise-ceiling, language-network, linear-probe]
og_image: https://modelsofmind.com/assets/img/glossary/card-encoding-model.png
og_image_alt: "Encoding model, predicting how a brain will respond"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it is made

Suppose a person has listened to stories in an [fMRI](/glossary/fmri/) scanner for several hours. We know what they heard at each moment and how each point of the brain responded. A point here is a small cube 2–3 millimetres across, a voxel.

1. **Describe the story in numbers.** For each moment one writes down, for example, how loud the speech is, how many words a second there are and what they are about.
2. **Find the weights.** For each point of the brain a computer finds how strongly it answers to each number.
3. **Check on a new story.** The model predicts the response to a story that wasn’t in training, and the prediction is compared with the recording.

The third step is the main one. A model with many numbers can fit any old recording, and only a new one shows whether it has learned something.

## An invented brain

Let us make up three points. The first answers to sound, the second to people and places in the story, the third to nothing. We add a lot of noise, as in a real recording, and see whether the model can work this out.

```python
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)
names = ["loudness", "words a second", "people", "food", "places"]
story = rng.normal(size=(600, 5))                      # what was in the story at 600 moments
truth = np.array([[2, 1, 0, 0, 0],                     # a point of the brain that listens to sound
                  [0, 0, 2, 0, 1],                     # one that answers to people and places
                  [0, 0, 0, 0, 0]])                    # one that has nothing to do with the story
brain = story @ truth.T + rng.normal(0, 3, (600, 3))   # its activity, with a lot of noise

model = Ridge(alpha=10).fit(story[:500], brain[:500])  # learn on 500 moments
guess = model.predict(story[500:])                     # and predict the other 100
for point in range(3):
    found = ", ".join(f"{n} {w:.1f}" for n, w in zip(names, model.coef_[point]) if abs(w) > 0.5) or "nothing"
    match = np.corrcoef(guess[:, point], brain[500:, point])[0, 1]
    print(f"point {point + 1}   match with the recording {match:5.2f}   answers to: {found}")
```

<pre class="gl-out gl-told" markdown="0"><code>point 1   match with the recording  0.65   answers to: loudness 2.0, words a second 1.1
point 2   match with the recording  0.60   answers to: people 1.7, places 1.0
point 3   match with the recording -0.12   answers to: nothing</code></pre>

For the first point the model found that loudness and the speed of speech matter, 2.0 and 1.1. We had put in 2 and 1. For the second it found people and places. For the third nothing, and its prediction doesn’t match the recording at all.

The match is measured by correlation, where 1 is complete agreement. It stays at 0.65 even though the weights were found almost exactly, because no one can predict the noise. The highest value possible is called the [noise ceiling](/glossary/noise-ceiling/).

## What it is used for

**To find out what a part of the brain does.** One compares several descriptions of the same story. If the meaning of words predicts a point better than loudness does, this point has more to do with meaning. In 2016 Alexander Huth and colleagues made a map this way, which shows what places in the cortex, the outer layer of the brain, respond to words about people, about numbers or about places.

**To compare a brain with a neural network.** The numbers for the description can be taken from inside a language model, a program that predicts the next word of a text. In our lesson we took them from the model GPT-2, and they predicted the responses to a story better than the speed of speech did.

**To guess what a person sees or hears.** In 2008 Kendrick Kay and colleagues predicted the response to each of 120 new photos and looked at which prediction was the closest to the recording. For one of the two people the right photo was found in 92% of cases and for the other in 72%, while by chance it would be 0.8%.

## What doesn’t follow from it

If the numbers of a language model predict the brain well, this doesn’t prove that the brain works like that model. Both may simply depend on the same thing, for example on the meaning of words or on how long the sentence is. So a good study also checks simple descriptions and shows what the complicated one adds to them.

The model fits one person. For another the recordings have to be made again. In the experiments of Jerry Tang and colleagues in 2023 a person could also prevent the decoding, for example by silently naming animals.
