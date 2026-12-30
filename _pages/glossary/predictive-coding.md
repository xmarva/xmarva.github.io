---
layout: term
permalink: /glossary/predictive-coding/
term: predictive-coding
title: "Predictive coding"
aka: "Predictive processing, prediction error"
seo_title: "Predictive coding, the brain passes on surprises"
seo_description: "Predictive coding is the idea that the brain keeps guessing what comes next and passes on only the errors of the guess. A Python example and what tests show."
answer: "Predictive coding is the idea that the brain keeps guessing its signals in advance. Some areas send a forecast to others that are closer to the senses, and those send back only what didn’t agree with it, the error. If everything goes as expected, there is almost nothing to pass on. This is why we stop noticing the hum of a fridge and notice at once when it stops. The idea is popular and explains a lot, but it hasn’t been proved that the whole brain works like this."
draw:
  label: "The size of the error passed on for four notes. The first la 110 hertz, the third 28, the seventh 2, and a different note 219."
  rows:
    - { name: "1st note", width: 50, text: "110" }
    - { name: "3rd, the same", width: 13, text: "28", rest: true }
    - { name: "7th, the same", width: 1, text: "2", rest: true }
    - { name: "another note", width: 100, text: "219" }
  note: "How far the guess was from the note that came, in hertz, that is, vibrations a second. While the same note is repeated, the error dies away. An unexpected note makes it large again."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "How this idea is linked with the free energy principle, and an example with calculation"
sources:
  - "Rao, R. P. N., & Ballard, D. H. (1999). [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects](https://doi.org/10.1038/4580). Nature Neuroscience, 2(1), 79–87."
  - "Walsh, K. S., McGovern, D. P., Clark, A., & O’Connell, R. G. (2020). [Evaluating the neurophysiological evidence for predictive processing as a model of perception](https://doi.org/10.1111/nyas.14321). Annals of the New York Academy of Sciences, 1464(1), 242–268."
near: [bayesian-brain, free-energy-principle, surprisal, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-predictive-coding.png
og_image_alt: "Predictive coding, the brain passes on surprises"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A note that repeats

Suppose the brain hears notes one after another. Before each it makes a guess about the pitch, then compares it with the sound and passes on only the difference. After that the guess is corrected by half of the error.

```python
notes = ["la"] * 7 + ["mi"] + ["la"] * 4                    # the same note over and over, and once another one
level = {"la": 440.0, "mi": 660.0}                          # their pitch in hertz
expected = 550.0                                            # at first the brain expects something in the middle

print("note  expected  error passed on")
for note in notes:
    error = level[note] - expected                          # only the difference goes further
    print(f"{note:4} {expected:9.0f}  {error:+5.0f}  {'#' * round(abs(error) / 10)}")
    expected += 0.5 * error                                 # and the expectation is corrected by half of it
```

<pre class="gl-out" markdown="0"><code>note  expected  error passed on
la         550   -110  ###########
la         495    -55  ######
la         468    -28  ###
la         454    -14  #
la         447     -7  #
la         443     -3  
la         442     -2  
mi         441   +219  ######################
la         550   -110  ###########
la         495    -55  ######
la         468    -28  ###
la         454    -14  #</code></pre>

The hash signs show the size of the error, one for about 10 hertz. At first the guess is far off, and the error is −110. With every *la*, the note A, it halves, and by the seventh only −2 is passed on. Then *mi*, the note E, sounds, and the error is +219 at once. After it even the usual *la* is a surprise, because the guess has been spoiled.

A similar thing is recorded in people. If one plays the same sound many times and then a different one, about 0.15 seconds later an extra wave appears in the electrical activity of the brain. It is called mismatch negativity. It appears even when the person is reading and isn’t listening.

## Why it is useful

Passing on only the unexpected saves effort. Video is compressed in a similar way. A film file stores only some frames in full, and for the rest it stores what has changed.

Besides, a forecast helps where the signal is poor. In a noisy café we understand a friend because we guess some of the words.

## How it would be built in the brain

In 1999 Rajesh Rao and Dana Ballard described a computer model of the visual cortex, the part of the brain that deals with vision. The model has several levels, and the picture arrives at the lowest. Each level predicts what is happening on the level below, and the lower one sends up the error. The model learned from photographs, and in it appeared cells similar to those that had long been known in animals and had seemed strange. They responded to a short line and fell silent when the line was made longer. The explanation is simple. A long line is easy to predict from its neighbouring parts, so there is no error.

## Trust in the signal

The errors aren’t all equal. In a fog the eyes are less reliable, and their error should be given less weight. This weight is called *precision*. In this theory attention is an increase of precision, when we listen closely to one voice and its errors count for more.

Some scientists explain hallucinations by a fault in these weights, when the forecast is trusted more than the senses. The data on this are contradictory.

## What the tests show

That the brain expects things and is surprised is well established. That it does this with special cells for a forecast and special cells for an error is less certain. In mice, cells that behave like error cells have been found in the visual cortex. In some experiments on monkeys the responses to expected and unexpected pictures were almost the same. A review of 2020 called the evidence mixed.

This idea is a possible way of carrying out what the [Bayesian brain](/glossary/bayesian-brain/) talks about, and one of the parts of the [free energy principle](/glossary/free-energy-principle/).
