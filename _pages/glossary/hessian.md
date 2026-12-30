---
layout: term
permalink: /glossary/hessian/
term: hessian
title: "Hessian"
aka: "Hessian matrix, curvature, second derivatives"
seo_title: "Hessian matrix, or how curvature limits a training step"
seo_description: "The Hessian is a table of second derivatives that shows how curved the error is. Why one step size suits one direction and ruins another, with Python."
answer: "The Hessian is a table of second derivatives. The gradient says how steep the ground is, and the Hessian says how quickly this steepness changes, that is, how curved the ground is. It shows how large a step of training may be. In a wide valley a long step is safe, and in a narrow one the same step throws you up the opposite slope. For large networks the table is too big to store, so people work with its parts and estimates."
lessons:
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "How the size of a step is chosen when a model is trained"
sources:
  - "Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., & Talwalkar, A. (2021). [Gradient descent on neural networks typically occurs at the edge of stability](https://arxiv.org/abs/2103.00065). ICLR."
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
near: [learning-rate, taylor-series, eigenvectors, gptq]
og_image: https://modelsofmind.com/assets/img/glossary/card-hessian.png
og_image_alt: "Hessian matrix, or how curvature limits a training step"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/hessian.liquid %}

## Two valleys

You are walking down into a valley, and the length of each step depends on the slope under your feet. If the valley is wide, the slope changes slowly, and you come down smoothly. If it is as narrow as a crack, the same step takes you across to the opposite wall, and you may land higher than you were.

The difference between them is the curvature. For a single weight it is the second [derivative](/glossary/derivative/), the rate at which the slope itself changes. For many weights we need a table, because the slope along each weight can also depend on all the others. The cell in row $$i$$ and column $$j$$ says how the slope along weight $$i$$ changes when weight $$j$$ is moved.

$$H_{ij} = \frac{\partial^2 f}{\partial w_i \, \partial w_j}$$

Here $$f$$ is the error, and $$w_i$$ and $$w_j$$ are two weights. The table is named after the German mathematician Otto Hesse.

## How large a step can be

Let the error depend on two weights, with a curvature of 1 along the first and of 24 along the second, and let the bottom of the valley be where both weights are zero. We start from the weights 4 and 1 and take 50 steps of [gradient descent](/glossary/gradient-descent/) with three different sizes.

```python
import numpy as np

# the error grows slowly along the first weight and quickly along the second
hessian = np.array([[1.0, 0.0], [0.0, 24.0]])
print("curvature", np.linalg.eigvalsh(hessian), "  limit for a step", round(2 / 24, 4))

for step in (0.02, 0.08, 0.09):
    weights = np.array([4.0, 1.0])
    for _ in range(50):
        gradient = hessian @ weights
        weights = weights - step * gradient
    print(f"step {step}   weights after 50 steps {weights.round(2)}")
```

<pre class="gl-out" markdown="0"><code>curvature [ 1. 24.]   limit for a step 0.0833
step 0.02   weights after 50 steps [1.46 0.  ]
step 0.08   weights after 50 steps [0.06 0.02]
step 0.09   weights after 50 steps [4.0000e-02 1.6707e+03]</code></pre>

There is a simple limit. The step has to be smaller than 2 divided by the largest curvature, here 0.0833. A step half as long would lead down the steep slope straight to the bottom, and a step of exactly this size would jump over the bottom to the same height on the other side. With 0.08 both weights are almost at zero. With 0.09 the second one has flown off to 1,671 (`1.6707e+03` means 1,670.7). These two steps differ by only one hundredth.

The line with the step 0.02 shows the opposite trouble. This step is safe, but the first weight is still at 1.46 after 50 steps, because the slope along it is gentle. The steepest direction sets the limit, and all the others have to wait. That is why optimizers like [Adam](/glossary/adam/) choose a step of their own for every weight.

In 2021 Jeremy Cohen and his colleagues noticed something strange in real networks. When a network is trained on all of its data at once, the largest curvature grows until it comes to this limit, and then stays near it.

## Why it is seldom written down

The small version of the language model GPT-2 has 124 million weights. Its Hessian would have 124 million rows and as many columns. At 4 bytes for each number this is about 61 million gigabytes. So people use only the main diagonal, that is, the curvature along each weight separately, or small blocks, or the product of the table and one vector, which can be found without the table itself.

Such estimates are useful after training as well. They show which weights can be removed or rounded with the least harm. The method [GPTQ](/glossary/gptq/), which compresses a model to about four bits for each weight, works in this way.
