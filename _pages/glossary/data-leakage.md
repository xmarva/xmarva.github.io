---
layout: term
permalink: /glossary/data-leakage/
term: data-leakage
title: "Data leakage"
aka: "Leakage, train–test contamination"
seo_title: "Data leakage, when a model has already seen the answers"
seo_description: "Data leakage is when something from the test gets into training and the score comes out too high. Common ways it happens, how to notice it, and code."
answer: "Data leakage is a mistake in which a model learns from something it won’t have in real work, most often from the questions or answers of its own test. The result on the test comes out excellent, and in use the model fails. It is like an exam whose questions were handed out the day before. Leakage is easy to overlook, because nothing breaks and the numbers only look better. The main protection is to set the test apart before any work with the data."
draw:
  label: "Share of right answers on data where there is nothing to learn. With leakage 88%, without it 52%."
  rows:
    - { name: "with leakage", width: 88, text: "88%", rest: true }
    - { name: "without it", width: 52, text: "52%" }
  note: "A program tells “sick” from “healthy” by random numbers, though the diagnosis was decided by a coin. A mistake in the order of the steps gives 88% of right answers. When it is corrected, 52% are left, about as many as by guessing."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "How to divide sentence pairs so that the test doesn’t repeat the training data"
sources:
  - "Kapoor, S., & Narayanan, A. (2022). [Leakage and the reproducibility crisis in ML-based science](https://arxiv.org/abs/2207.07048). Patterns, 2023."
near: [paired-bootstrap, f1, fine-tuning, noise-ceiling]
og_image: https://modelsofmind.com/assets/img/glossary/card-data-leakage.png
og_image_alt: "Data leakage, when a model has already seen the answers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How answers get into training

To learn how well a model works, a part of the data is hidden from it and used as a test. Leakage begins when this part isn’t hidden completely.

**Repeats.** The same photo or sentence is in the training data and in the test. In our course we had pairs of sentences in English and Russian. When they were divided at random, in 57% of the pairs for checking at least one sentence was also in the training part.

**The same person on both sides.** If ten X-rays of one patient are shared out between training and test, the model may learn to recognise the patient, and we will think it recognises the illness.

**A hint from the future.** The model predicts whether a customer will leave, and one column holds the date the contract was closed. In real work this date won’t be known in advance.

**Preparation of all the data at once.** The test was set apart too late. By then all the data had been used to choose the useful columns or to calculate the mean that fills in missing values.

## How random numbers give 88% right answers

The last case is the hardest to notice, so let us look at it in a program. There are 100 patients, and each has 5,000 measurements, all of them random numbers. Who is sick was decided by a coin. There is nothing to learn here, and an honest check must give about 50%.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
wrong, right = [], []
for _ in range(20):
    x = rng.normal(size=(100, 5000))                # 100 patients, 5,000 random measurements
    y = rng.integers(0, 2, 100)                     # sick or healthy, decided by a coin
    best = SelectKBest(f_classif, k=20).fit(x, y)   # the choice has already seen every answer
    wrong.append(cross_val_score(LogisticRegression(), best.transform(x), y, cv=5).mean())
    honest = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())      # chooses anew without the test part
    right.append(cross_val_score(honest, x, y, cv=5).mean())
print(f"measurements chosen on all the patients    right answers {np.mean(wrong):.0%}")
print(f"chosen without looking at the test part    right answers {np.mean(right):.0%}")
```

<pre class="gl-out" markdown="0"><code>measurements chosen on all the patients    right answers 88%
chosen without looking at the test part    right answers 52%</code></pre>

In the first way we choose from 5,000 measurements the 20 that are best connected with the diagnosis for all the patients, and then check the model as usual, on the patients it wasn’t trained on. Over 20 repeats of the experiment it gets 88% right answers on average. Among thousands of random measurements there will always be some that by chance are higher or lower in the sick than in the healthy. We chose exactly those, and the test patients took part in the choice.

In the second way the 20 measurements are chosen anew each time, without looking at the test patients. 52% are left, that is, guessing.

## How often this happens

In 2022 Sayash Kapoor and Arvind Narayanan of Princeton collected reviews from 17 fields of science, from medicine to political science. In their 2023 article they counted 294 papers with leakage (329 in the 2022 draft), and in some cases the conclusions were very optimistic because of it.

Language models have their own form of it. They are trained on the internet, and the questions of known tests with the answers lie there too. This is called test contamination. So a high mark in a public test says less than one on fresh questions.

## How to protect yourself

1. Set the test apart first, before cleaning, choosing columns and calculating means.
2. Look for repeats between the parts, exact ones and near ones.
3. If there are several records of one person, put them all in one part, training or test. The same goes for pieces of one document.
4. If the data was collected over time, train on the earlier part and check on the later one.
5. If the result is suspiciously good, check which column the model relies on.
