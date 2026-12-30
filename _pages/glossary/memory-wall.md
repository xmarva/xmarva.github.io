---
layout: term
permalink: /glossary/memory-wall/
term: memory-wall
title: "Memory wall"
aka: "Memory bandwidth bottleneck, memory-bound computation"
seo_title: "Memory wall, why a processor stands idle and waits"
seo_description: "The memory wall means that a processor calculates faster than memory can bring it numbers. Why this limits language models, with a measurement in Python."
answer: "The memory wall is the name for a situation in which a processor calculates much faster than memory can bring it numbers. The processor does its work in a moment and then waits for the next portion. For language models this is the main limit on speed. To write each word, a model has to read all its weights, the numbers it learned, from memory, and there are gigabytes of them. So faster memory helps to write an answer sooner, and a faster processor changes almost nothing."
draw:
  label: "Operations per second on one computer. A table of 4 MB 69 billion, a table of 1,600 MB 25 billion, the same table and 32 lists at once 324 billion."
  rows:
    - { name: "small table", width: 21, text: "69" }
    - { name: "large table", width: 8, text: "25", rest: true }
    - { name: "large, 32 lists", width: 100, text: "324" }
  note: "How many billion operations a second one computer does when it multiplies a table by a list. The small table lies next to the processor. The large one has to be fetched from memory, and the processor waits. If the large table is multiplied by 32 lists at once, each number that has been fetched is used 32 times."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "How the speed of a model’s answer is calculated from the speed of memory"
sources:
  - "Wulf, W. A., & McKee, S. A. (1995). [Hitting the memory wall: implications of the obvious](https://doi.org/10.1145/216585.216588). ACM SIGARCH Computer Architecture News, 23(1), 20–24."
  - "Gholami, A., Yao, Z., Kim, S., Hooper, C., Mahoney, M. W., & Keutzer, K. (2024). [AI and memory wall](https://arxiv.org/abs/2403.14123). IEEE Micro."
near: [quantization, continuous-batching, speculative-decoding, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-memory-wall.png
og_image_alt: "Memory wall, why a processor stands idle and waits"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How to see it on your own computer

Let us give a computer one kind of work, multiplying a table of numbers by a list. First the table takes 4 megabytes and lies whole in a small fast memory next to the processor. Then it takes 1,600 megabytes, and every number has to be fetched from the large slow memory. At the end the same large table is multiplied by 32 lists at once.

```python
import time
import numpy as np

def speed(size, columns, tries=7):      # billions of operations a second, the best of several tries
    table = np.ones((size, size), np.float32)
    lists = np.ones((size, columns), np.float32)
    repeat = max(1, 400_000_000 // (size * size * columns))
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        for _ in range(repeat):
            table @ lists
        times.append((time.perf_counter() - start) / repeat)
    return 2 * size * size * columns / min(times) / 1e9

print(f"table of    4 MB, one list   {speed(1_000, 1):5.0f} billion operations a second")
print(f"table of 1600 MB, one list   {speed(20_000, 1):5.0f} billion operations a second")
print(f"table of 1600 MB, 32 lists   {speed(20_000, 32):5.0f} billion operations a second")
```

<pre class="gl-out" markdown="0"><code>table of    4 MB, one list      69 billion operations a second
table of 1600 MB, one list      25 billion operations a second
table of 1600 MB, 32 lists     324 billion operations a second</code></pre>

With the small table the computer does 69 billion multiplications and additions a second. With the large one it does 25 billion, almost three times fewer, though the processor and the work are the same. The rest of the time it waits for numbers.

One can even calculate how fast they come. Each number of the table takes 4 bytes and is used in two operations. For 25 billion operations 50 gigabytes have to be brought every second.

In the last line the speed grew to 324 billion. The table is brought once, and each number is used at once for all 32 lists, so the processor waits much less.

## Why it concerns language models

A language model writes [token](/glossary/token/) by token, that is, by words or pieces of words. For each it reads all its weights, and each weight takes part in only two operations, a multiplication and an addition. It is the same case as with the large table and one list.

From this one can calculate a limit on speed.

$$\text{tokens per second} \le \frac{\text{speed of memory}}{\text{size of the model}}$$

The Llama 3.1 model with 8 billion weights takes 16 gigabytes in 16-bit numbers. NVIDIA’s H100, a graphics card often used in servers for AI, reads 3,350 gigabytes a second. We divide one by the other and get 209 tokens a second. If all the weights are read for each token, one answer can’t be written faster on this card, however quickly it calculates.

On an ordinary laptop memory gives about 100 gigabytes a second, and the same calculation gives 6 tokens a second.

## Where the name comes from

William Wulf and Sally McKee wrote about the wall in 1995. They noticed that processors were getting faster by the year much more quickly than memory, and calculated that one day the speed of programs would depend on memory alone.

With AI it is the same. In 2024 Amir Gholami and colleagues compared the equipment of the previous twenty years. The number of operations a second grew three times every two years, and the speed of memory only 1.6 times.

## How to get round it

There are two ways, to read less or to use what has been read more fully.

- **Make the weights shorter.** With four bits in place of sixteen the model is almost four times lighter, and the limit on speed grows as much. This is [quantization](/glossary/quantization/).
- **Write several answers at once.** The weights are read once for all of them. This is what [continuous batching](/glossary/continuous-batching/) does.
- **Check several words in one run**, as in [speculative decoding](/glossary/speculative-decoding/).
- **Read only a part of the weights.** In a [mixture of experts](/glossary/mixture-of-experts/) a small part of the network works on each word.

When you choose a computer for language models, check first that the model fits into the memory, then look at the speed of this memory, in gigabytes a second, and only after that at the number of operations.
