---
layout: term
permalink: /glossary/knowledge-distillation/
term: knowledge-distillation
title: Knowledge distillation
aka: Model distillation, teacher and student
seo_title: Knowledge distillation, a large model teaches a small one
seo_description: "Why a teacher’s doubts are worth more than right answers. Digits a neural network hesitates over, the formula with a temperature and a test on 100 examples."
answer: A small model is trained to repeat after a large one, with all its doubts. Take a network that recognises handwritten digits. In the training data a picture comes only with the right answer, the label “this is a three”. The teacher, which is the large model, says “this is a three, but very much like an eight”, and there is far more to learn from that.
play:
  digit: Digit
  temperature: Temperature
  label: In fact it is
  note: The digits are from the scikit-learn set, eight by eight dots. The probabilities come from the teacher, five small networks together. Raise the temperature to see what else the digit looks like to it.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "MiniLM, which Microsoft distilled from a large model, searches papers"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Distil-Whisper and other fast heirs of Whisper"
sources:
  - "Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531). arXiv."
  - "Buciluǎ, C., Caruana, R., & Niculescu-Mizil, A. (2006). [Model compression](https://doi.org/10.1145/1150402.1150464). KDD."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [softmax, label-smoothing, cross-entropy, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-knowledge-distillation.png
og_image_alt: Knowledge distillation, a large model teaches a small one
last_modified_at: 2026-12-29
---

{% include glossary/knowledge-distillation.liquid %}

## The formula

$$L = \alpha\, T^2\, \text{KL}\big(p^{T} \,\|\, q^{T}\big) + (1 - \alpha)\, \text{CE}(y, q)$$

Here $$L$$ is the loss that training brings down, $$p$$ holds the teacher’s probabilities, $$q$$ the student’s, and $$y$$ is the label. KL shows how far the student is from the teacher, CE how wrong it is about the label, and $$\alpha$$ decides which of the two matters more. The temperature $$T$$ brings the probabilities closer together, and small doubts become visible. The $$T$$ written above means that the probabilities were computed at this temperature. A high temperature makes the [gradient](/glossary/gradient-descent/) smaller, and the factor $$T^2$$ gives it its former size back.

```python
import torch
import torch.nn.functional as F

teacher = torch.tensor([-9.18, -9.17, 1.15, 9.61, -12.68, -8.18, -9.38, -2.17, 9.47, 1.59])   # what it thinks of a 3

for T in (1, 4):
    print(T, [round(p, 3) for p in (teacher / T).softmax(0).tolist()])

def loss(student, teacher, label, T=4.0, alpha=0.5):
    soft = F.kl_div((student / T).log_softmax(-1), (teacher / T).softmax(-1), reduction="batchmean") * T * T
    hard = F.cross_entropy(student, label)
    return alpha * soft + (1 - alpha) * hard

print(loss(torch.zeros(1, 10), teacher[None], torch.tensor([3])))    # a student that knows nothing yet
```

<pre class="gl-out" markdown="0"><code>1 [0.0, 0.0, 0.0, 0.535, 0.0, 0.0, 0.0, 0.0, 0.465, 0.0]
4 [0.004, 0.004, 0.052, 0.432, 0.002, 0.005, 0.004, 0.023, 0.417, 0.058]
tensor(9.6961)</code></pre>

The brackets hold the probabilities of the ten digits, from zero to nine. At temperature 1 only the three and the eight can be seen. At temperature 4 you can see that the digit also looks a little like a two and a nine. The last number is the error of a student that knows nothing yet.

## How much it helps

We took a hundred digits and a tiny student with 610 parameters. The teacher is 157 times larger. These are averages over twenty runs.

| Who | Right on new digits |
|---|---|
| The teacher | 96.5% |
| A student given only the labels | 82.0% |
| A student given the teacher’s doubts | 86.8% |

The examples were the same, and so were the starting weights. The second student won in all twenty runs.

## How it is done with language models

Often the teacher’s probabilities are out of reach, and the student learns from its texts. The teacher writes solutions, and the small model repeats them. This is how the company DeepSeek passed the reasoning of its large model R1 on to smaller Qwen and Llama models. The name “distillation” was given by Geoffrey Hinton and his colleagues in 2015, and the idea itself was tried back in 2006.
