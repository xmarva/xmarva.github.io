---
layout: term
permalink: /glossary/activation-functions/
term: activation-functions
title: Activation functions
aka: ReLU, GELU, SiLU, sigmoid
seo_title: Activation functions, ReLU vs GELU vs sigmoid
seo_description: "Why a neural network needs a bend and how ReLU differs from GELU, SiLU and sigmoid. A curve you can walk along, formulas and code in PyTorch."
answer: An activation function stands between the layers and passes every number through a bent curve, for example it turns all the negative ones into zero. Without it a hundred layers in a row would fold into one, because multiplying by a matrix after multiplying by a matrix is multiplying by a matrix again.
play:
  sigmoid: Sigmoid
  value: Value
  slope: Slope
  note: Move the slider and watch the slope. In training the error travels back through the layers, and every layer multiplies it by this slope. Where the slope is zero, nothing reaches the weights and the neuron doesn’t learn.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "What changed in a translation model when SwiGLU took the place of ReLU"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "How today’s models differ from the transformer of 2017"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-activation-functions.png
og_image_alt: Activation functions, ReLU vs GELU vs sigmoid
last_modified_at: 2026-12-29
---

{% include glossary/activation-functions.liquid %}

## Formulas

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Here $$\Phi(x)$$ is the probability that a random number from the normal distribution is smaller than $$x$$. The sigmoid is $$1/(1+e^{-x})$$, and SiLU is $$x$$ multiplied by it.

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-3., -1., -0.1, 0., 0.1, 1., 3.], requires_grad=True)
for name, f in [("sigmoid", torch.sigmoid), ("ReLU", F.relu), ("GELU", F.gelu), ("SiLU", F.silu)]:
    y = f(x)
    slope, = torch.autograd.grad(y.sum(), x)
    print(f"{name:8}", [round(v, 2) for v in y.tolist()], [round(v, 2) for v in slope.tolist()])
```

<pre class="gl-out" markdown="0"><code>sigmoid [0.05, 0.27, 0.48, 0.5, 0.52, 0.73, 0.95] [0.05, 0.2, 0.25, 0.25, 0.25, 0.2, 0.05]
ReLU [0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 3.0] [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
GELU [-0.0, -0.16, -0.05, 0.0, 0.05, 0.84, 3.0] [-0.01, -0.08, 0.42, 0.5, 0.58, 1.08, 1.01]
SiLU [-0.14, -0.27, -0.05, 0.0, 0.05, 0.73, 2.86] [-0.09, 0.07, 0.45, 0.5, 0.55, 0.93, 1.09]</code></pre>

The first list in every line holds the values of the function, the second its slope at the same points.

## Why the sigmoid had to move over

The sigmoid squeezes any number into the range from zero to one. Its slope is never larger than 0.25. In training the error travels back from the output to the input, and every layer multiplies it by the slope. After ten such layers less than a millionth of it is left, and the first layers hardly learn. This is the vanishing gradient. The sigmoid stayed where a number between zero and one is needed. That may be a probability at the output, or a gate, which is a factor that decides how much of a signal to let through.

## ReLU {#relu}

To the right of zero the slope of ReLU is exactly one, so the error passes through without loss. It is cheap to compute, one comparison with zero. To the left of zero the slope is zero. If a neuron gets a negative number on every example, its weights no longer change, and it always gives zero. Such neurons are called dead.

## GELU and SiLU {#gelu}

Both smooth the corner that ReLU has at zero, and both dip a little below zero. So they have a slope to the left of zero too, and a neuron goes on learning there. By eye they can hardly be told apart.

| Function | Where it is found |
|---|---|
| ReLU | the transformer of 2017, convolutional networks |
| GELU | BERT, GPT-2, ViT |
| SiLU | Llama and Qwen, inside the [SwiGLU](/blog/2026/transformers-from-scratch-05-llama/#7-swiglu) block |
| Sigmoid | the gates of LSTM recurrent networks, a probability at the output |
