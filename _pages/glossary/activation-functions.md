---
layout: term
permalink: /glossary/activation-functions/
term: activation-functions
title: Activation functions
aka: ReLU, GELU, SiLU, sigmoid
seo_title: Activation functions, ReLU vs GELU vs sigmoid
seo_description: "Why a neural network needs a bend and how ReLU differs from GELU, SiLU and sigmoid. A curve you can walk along, formulas and code in PyTorch."
answer: An activation function stands between the layers and bends a straight line. Without it a hundred layers in a row would fold into one, because multiplying by a matrix after multiplying by a matrix is multiplying by a matrix again.
play:
  sigmoid: Sigmoid
  value: Value
  slope: Slope
  note: Move the slider and watch the slope. The error travels back along it during training. Where it is zero, the neuron learns nothing.
lessons:
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "SwiGLU instead of ReLU, and what it changed in a translator"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "How today’s models differ from the transformer of 2017"
sources:
  - "Fukushima, K. (1969). [Visual feature extraction by a multilayered network of analog threshold elements](https://doi.org/10.1109/TSSC.1969.300225). *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333."
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "Ramachandran, P., Zoph, B., & Le, Q. V. (2017). [Searching for activation functions](https://arxiv.org/abs/1710.05941). arXiv."
near: [swiglu, feed-forward, backpropagation, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-activation-functions.png
og_image_alt: Activation functions, ReLU vs GELU vs sigmoid
last_modified_at: 2026-12-28
---

{% include glossary/activation-functions.liquid %}

## Formulas

$$\begin{aligned} \text{ReLU}(x) &= \max(0, x) \\ \text{GELU}(x) &= x\,\Phi(x) \\ \text{SiLU}(x) &= \frac{x}{1 + e^{-x}} \end{aligned}$$

Here $$\Phi$$ is the share of the normal distribution to the left of $$x$$.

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

## Why the sigmoid had to move over

Its slope is never larger than 0.25. An error that travels back through ten such layers shrinks at least a million times, and the first layers hardly learn. This is the vanishing gradient. Where a probability or a gate is needed, the sigmoid stayed.

## ReLU {#relu}

On the right the slope of ReLU is exactly one, so the error passes straight through. It is cheap, one comparison with zero. On the left the slope is zero, and a neuron that got stuck there on every example will not come back. Such neurons are called dead.

## GELU and SiLU {#gelu}

Both smooth the corner and dip a little below zero, so there is something to hold on to on the left as well. By eye they can hardly be told apart.

| Function | Where it is found |
|---|---|
| ReLU | the transformer of 2017, convolutional networks |
| GELU | BERT, GPT-2, ViT |
| SiLU | inside SwiGLU, Llama and Qwen |
| Sigmoid | the gates of an LSTM, a probability at the output |
