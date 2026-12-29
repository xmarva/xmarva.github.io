---
layout: term
permalink: /glossary/test-time-compute/
term: test-time-compute
title: Test-time compute
aka: Inference-time compute, test-time scaling, best-of-n
seo_title: Test-time compute, why a model does better given more time
seo_description: "How a vote and a check raise the accuracy of the same model, when a vote does harm and what reasoning models do. A live picture and code."
answer: A model can be made better without teaching it anything more, simply by spending more computation on the question. It is allowed to think longer or to solve the problem many times, and then the best answer is chosen.
play:
  chance: Probability that one attempt is right
  tries: Attempts
  vote: Probability that the majority is right
  check: Probability that at least one is right
  won: "{right} of {n} are right, and the majority wasn’t mistaken."
  lost: "{right} of {n} are right, and the majority was mistaken."
  again: Solve it again
  note: The filled circles are right solutions. We count the worst case, in which all the wrong attempts gave the same answer. Usually they go wrong in different ways, and a vote works even better.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How a model was taught to think aloud and to try different paths"
sources:
  - "Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2022). [Self-consistency improves chain of thought reasoning in language models](https://arxiv.org/abs/2203.11171). ICLR 2023."
  - "Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). [Scaling LLM test-time compute optimally can be more effective than scaling model parameters](https://arxiv.org/abs/2408.03314). ICLR 2025."
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
near: [chain-of-thought, grpo, softmax, beam-search]
og_image: https://modelsofmind.com/assets/img/glossary/card-test-time-compute.png
og_image_alt: Test-time compute, why a model does better given more time
last_modified_at: 2026-12-29
---

{% include glossary/test-time-compute.liquid %}

## A vote {#votes}

The problem is solved many times, and the answer that comes up most often wins. This is called self-consistency. The probability that the majority is right is computed like this.

$$P = \sum_{k > n/2} \binom{n}{k}\, p^k (1-p)^{n-k}$$

Here $$p$$ is the probability that one attempt is right, $$n$$ is the number of attempts and $$k$$ is how many of them are right. The bracket $$\binom{n}{k}$$ is the number of ways to choose $$k$$ right attempts out of $$n$$, and the sum runs over all the cases where more than half are right.

The language model DeepSeekMath 7B solved 51.7% of the problems of the MATH set at the first attempt and 60.9% with a vote over 64 attempts, and not a single weight had changed.

```python
from math import comb

def vote(p, n):        # the right answer gets more than half of n attempts
    return sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n // 2 + 1, n + 1))

def verify(p, n):      # one right attempt is enough if something can recognise it
    return 1 - (1 - p) ** n

for p in (0.4, 0.6):
    for n in (1, 5, 25):
        print(p, n, f"vote {vote(p, n):.3f}   check {verify(p, n):.3f}")
```

<pre class="gl-out" markdown="0"><code>0.4 1 vote 0.400 check 0.400
0.4 5 vote 0.317 check 0.922
0.4 25 vote 0.154 check 1.000
0.6 1 vote 0.600 check 0.600
0.6 5 vote 0.683 check 0.990
0.6 25 vote 0.846 check 1.000</code></pre>

On the left are the probability that one attempt is right and the number of attempts. Then come the probability that the majority is right (vote) and that at least one attempt is right (check).

If one attempt is right in 60 cases of 100, then the more attempts, the more often the majority is right. If in 40, and all the mistakes agree on the same wrong answer, then the more attempts, the more often the majority is wrong.

## A check

Sometimes a right answer is easy to recognise. The program passes its tests, the proof holds, the number fits the equation. Then one lucky attempt is enough, and even a weak model with 40% gets to 92% in five tries. That is why all this works better in code and mathematics than in essays.

## Reasoning models {#reasoning-models}

Instead of many short attempts there can be a long one. A reasoning model is trained to write a draft, to doubt, to go back and to check itself. This is done with [reinforcement learning](/glossary/grpo/), in which the model learns to repeat its successful attempts. How long it should think is often a setting of its own, the reasoning effort. The tokens of the draft cost money and time too, so for simple questions it is better turned down.
