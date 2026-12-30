---
layout: term
permalink: /glossary/time-to-first-token/
term: time-to-first-token
title: "Time to first token"
aka: "TTFT, time to first word"
seo_title: "Time to first token, why an AI answer starts late"
seo_description: "Time to first token is the wait between a question and the first word of a model’s answer. What it consists of and why a busy server is slow, with a simulation."
answer: "Time to first token, or TTFT, is how long a person waits from sending a request to the first word of a language model’s answer. A token is a word or a piece of a word. During this time the request waits in the queue, and then the model reads it whole. After that the words come one by one, and one can read along. So the first word matters most for the feeling of speed, and how long the whole answer takes is measured separately."
draw:
  label: "How long half of the people wait for the first word at different loads of a server. 30% 0.2 seconds, 50% 0.3, 80% 0.7, 95% 2.5 seconds."
  rows:
    - { name: "busy 30%", width: 8, text: "0.2 s", rest: true }
    - { name: "busy 50%", width: 12, text: "0.3 s", rest: true }
    - { name: "busy 80%", width: 28, text: "0.7 s", rest: true }
    - { name: "busy 95%", width: 100, text: "2.5 s" }
  note: "How long people wait for the first word if reading a request takes 0.2 seconds on average and the server is busy 30, 50, 80 or 95% of the time. Half of the people wait less than shown, and half wait longer."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "What a model does before the first word and after it"
sources:
  - "Nielsen, J. (1993). [Response times: the 3 important limits](https://www.nngroup.com/articles/response-times-3-important-limits/). In Usability engineering. Academic Press."
near: [prefill, prompt-caching, continuous-batching, reasoning-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-time-to-first-token.png
og_image_alt: "Time to first token, why an AI answer starts late"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What it consists of

**The queue.** If the server is busy with other people’s requests, yours waits.

**Reading.** The model reads the whole request, and this stage is called [prefill](/glossary/prefill/). A short question is read in a few hundredths of a second, and a long document may take several seconds.

**The first word and the way to you.** Writing the first word and sending it over the internet usually takes some tenths of a second at most.

Models that write a draft before the answer have one more part. The time until the first word of the draft and until the first word of the answer may differ by minutes, so look at which of the two a service reports.

## Why a busy server is so slow

One would think that a server busy 95% of the time works only a little slower than one busy 80%. Let us check this with a simulation. Requests come at random moments, the server reads them one at a time, and each takes 0.2 seconds on average.

```python
import random

def first_words(load, requests=200_000):    # how long people wait for the first word, in seconds
    random.seed(0)
    clock = free = 0.0
    waits = []
    for _ in range(requests):
        reading = random.expovariate(1 / 0.2)       # reading a prompt takes 0.2 s on average
        clock += random.expovariate(load / 0.2)     # when the next request comes
        start = max(clock, free)                    # the server reads one prompt at a time
        free = start + reading
        waits.append(free - clock)
    waits.sort()
    return waits[len(waits) // 2], waits[len(waits) * 95 // 100]

print("server busy   half wait less than   5% wait more than")
for load in (0.3, 0.5, 0.8, 0.95):
    half, unlucky = first_words(load)
    print(f"{load:11.0%} {half:18.1f} s {unlucky:17.1f} s")
```

<pre class="gl-out" markdown="0"><code>server busy   half wait less than   5% wait more than
        30%                0.2 s               0.8 s
        50%                0.3 s               1.2 s
        80%                0.7 s               3.0 s
        95%                2.5 s              12.4 s</code></pre>

At 30% half of the people get the first word within 0.2 seconds. At 80% it is 0.7, and at 95% it is about 2.5 seconds, though each request takes as long to read as before. Five people in a hundred wait more than 12 seconds.

Requests come unevenly. When several come at once, a queue forms, and a busy server has almost no free moments in which to work it off. So some spare capacity is kept on purpose, and new computers are switched on before the old ones are fully busy.

## What is considered good

Jakob Nielsen, a specialist in interfaces, named three limits in 1993, and they are still used. An answer within 0.1 seconds seems instant. A delay of up to 1 second is noticed, but the train of thought isn’t broken. After 10 seconds people begin to do something else.

For a chat the usual aim is one second. For suggestions while one is typing even that is too long.

## How the rest of the answer is measured

After the first word the speed is measured by the time per token. It is called TPOT, time per output token. If a model writes 20 tokens a second, this is 0.05 seconds per token, faster than most people read.

The time for the whole answer is easy to calculate.

$$T = T_{\text{first}} + (n - 1)\, t$$

Here $$T_{\text{first}}$$ is the time to the first token, $$n$$ is the number of tokens in the answer and $$t$$ is the time per token. For example, 0.5 seconds before the first word and 300 tokens at 0.05 seconds make 0.5 + 299 · 0.05 ≈ 15.5 seconds.

## How to shorten the wait

- **Shorten the request.** Examples and documents that aren’t needed cost time in every question.
- **Put what is repeated at the beginning.** If a thousand requests begin with the same instruction, it is read once, and this is called [prompt caching](/glossary/prompt-caching/).
- **Show words as they appear**, without waiting for the end of the answer.
- **Check the result on the slowest requests as well as on a typical one.** At a load of 80% half of the people wait less than 0.7 seconds, but one in twenty waits more than three.
