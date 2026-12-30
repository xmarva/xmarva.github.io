---
layout: term
permalink: /glossary/classifier-free-guidance/
term: classifier-free-guidance
title: "Classifier-free guidance"
aka: "CFG, guidance scale"
seo_title: "Classifier-free guidance, making a picture obey words"
seo_description: "Classifier-free guidance (CFG) sets how closely a picture follows the request. What the guidance scale does, why a high one spoils pictures, with Python code."
answer: "Classifier-free guidance, or CFG, is a way to make an image generator follow the words of the request more closely. The generator makes a picture out of random noise, removing it step by step, and at each step the network answers twice, with the request and without it. The difference between the two answers shows what exactly the request adds, and this difference is made several times larger. In programs for drawing the strength is set by a number called guidance scale or CFG scale. If it is too small, the picture ignores the words, and if it is too large, the pictures come out alike and unnatural."
draw:
  label: "Share of points that obeyed the request with different strengths of guidance. w = 0 52%, w = 1 88%, w = 3 100%, w = 8 100%."
  rows:
    - { name: "w = 0", width: 52, text: "52%", rest: true }
    - { name: "w = 1", width: 88, text: "88%", rest: true }
    - { name: "w = 3", width: 100, text: "100%" }
    - { name: "w = 8", width: 100, text: "100%" }
  note: "What share of numbers ended up on the right when a small network was asked for “right”. The letter w is the strength of the guidance. With w equal to 0 the network ignores the request. With w equal to 3 it always obeys, but the numbers become less varied."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "How the text of a request becomes numbers that a network for drawing understands"
sources:
  - "Ho, J., & Salimans, T. (2022). [Classifier-free diffusion guidance](https://arxiv.org/abs/2207.12598). arXiv."
near: [diffusion-model, flow-matching, latent-diffusion, clip]
og_image: https://modelsofmind.com/assets/img/glossary/card-classifier-free-guidance.png
og_image_alt: "Classifier-free guidance, making a picture obey words"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two answers in place of one

An image generator removes noise from a picture step by step. If it is given a request, for example “a cat in a hat”, it takes the words into account, but often weakly. The picture comes out plausible, but the cat may be without a hat.

$$\hat v = v_{\text{free}} + w \, (v_{\text{asked}} - v_{\text{free}})$$

Here $$v_{\text{asked}}$$ is how the network suggests changing the picture when it sees the request, and $$v_{\text{free}}$$ is what it suggests without one. In brackets is the difference between them, what the request itself adds. The number $$w$$ says how many times to enlarge it, and $$\hat v$$ is the step that is finally made.

- With $$w = 0$$ the request isn’t heard.
- With $$w = 1$$ this is the ordinary answer of the network to the request.
- With $$w = 3$$ the influence of the request is three times stronger.

To be able to answer without a request, the network is trained in both ways. In about 10% of examples the caption is replaced by an empty one.

## What happens as the strength grows

Let us check this on numbers. We have two groups, “left” around −1 and “right” around 1, and they overlap a lot. A small network learns to make a number of the named group out of noise. Then we ask for “right” with different strengths.

```python
import torch

torch.manual_seed(0)
label = torch.randint(0, 2, (20_000, 1)).float() * 2 - 1              # -1 is "left", 1 is "right"
data = label + torch.randn(20_000, 1)                                 # the two groups overlap a lot
net = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1))
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3)

for step in range(2000):
    pick = torch.randint(len(data), (1024,))
    x, word, noise, t = data[pick], label[pick], torch.randn(1024, 1), torch.rand(1024, 1)
    word = word * (torch.rand(1024, 1) > 0.1)                         # in 10% of cases the request is hidden
    loss = ((net(torch.cat([(1 - t) * noise + t * x, t, word], 1)) - (x - noise)) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("request: right")
for w in (0, 1, 3, 8):
    x = torch.randn(10_000, 1)
    for k in range(50):
        t = torch.full_like(x, k / 50)
        with torch.no_grad():
            free = net(torch.cat([x, t, torch.zeros_like(x)], 1))     # a step without the request
            asked = net(torch.cat([x, t, torch.ones_like(x)], 1))     # a step with the request
        x = x + (free + w * (asked - free)) / 50
    print(f"w = {w}   on the right {(x > 0).float().mean():4.0%}   average place {x.mean():.1f}   variety {x.std():.2f}")
```

<pre class="gl-out" markdown="0"><code>request: right
w = 0   on the right  52%   average place 0.1   variety 1.37
w = 1   on the right  88%   average place 1.2   variety 0.98
w = 3   on the right 100%   average place 2.3   variety 0.62
w = 8   on the right 100%   average place 3.9   variety 0.48</code></pre>

Real numbers of the right group lie around 1, their spread, the measure of variety, is 1, and 84% of them are above zero. The output gives the same three things for the network, the share on the right, the mean (*average place*) and the variety.

With $$w = 1$$ the network makes almost the same, the mean is 1.2 and the variety 0.98. With $$w = 3$$ all the numbers are on the right, but the mean has moved to 2.3, and the variety has fallen to 0.62. With $$w = 8$$ the mean is 3.9. There are almost no such numbers among the real ones. The network exaggerates.

The same is seen in pictures. A high strength gives too bright colours, sharp contrast and faces that all look alike.

## Which value to choose

| Strength | What comes out |
|---|---|
| 1–3 | varied and calm, part of the request may be missed |
| 4–8 | the usual range for the first versions of Stable Diffusion |
| above 8 | the higher, the brighter, coarser and more alike |

Each model has its own range, so begin with the value its authors advise. Models that draw in a few steps were often trained to do without this trick, and for them the strength is set to 1.

The price is time, because at each step the network is run twice.

## The name

At first a separate network, a classifier, was used. It looked at an unfinished picture and suggested how to make it more like a cat. In 2022 Jonathan Ho and Tim Salimans showed that the generator can manage by itself, hence the words *classifier-free*, without a classifier.

The empty request can also be replaced by a description of what isn’t wanted, for example “blurry, extra fingers”. Then the picture is led away from it, and this is called a negative prompt.
