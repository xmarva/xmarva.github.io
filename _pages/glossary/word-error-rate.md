---
layout: term
permalink: /glossary/word-error-rate/
term: word-error-rate
title: "Word error rate"
aka: "WER"
seo_title: "Word error rate (WER), how speech recognition is marked"
seo_description: "Word error rate (WER) is the share of words a speech recognition program got wrong. How it is counted, why it can exceed 100%, common traps and Python code."
answer: "Word error rate, or WER, shows how well a program turned speech into text. The program’s text is compared with what was really said, the changed, lost and extra words are counted, and their number is divided by the number of words said. With a WER of 5% there are on average five errors in a hundred words. The lower it is, the better. All errors weigh the same, and so a lost “not” costs as much as a lost “well”."
draw:
  label: "Word error rate of three transcripts of one instruction. All right 0%, “ten” in place of “two” 20%, two extra words 40%."
  rows:
    - { name: "all right", width: 0, text: "0%", rest: true }
    - { name: "ten for two", width: 20, text: "20%" }
    - { name: "extra words", width: 40, text: "40%" }
  note: "Three transcripts of the instruction “take two tablets after dinner”. The second, with “ten” in place of “two”, is dangerous, and the third is only wordy, but its error rate is twice as high."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Whisper’s errors counted on real recordings in two languages"
sources:
  - "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356). ICML 2023."
near: [mel-spectrogram, bleu, recall, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-word-error-rate.png
og_image_alt: "Word error rate (WER), how speech recognition is marked"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How word error rate is counted

There are three kinds of errors. A word may be replaced by another, lost or added.

$$\text{WER} = \frac{S + D + I}{N}$$

$$S$$ is how many words were replaced (*substitutions*), $$D$$ is how many were lost (*deletions*), $$I$$ is how many were added (*insertions*), and $$N$$ is how many words were really said.

The two texts are first lined up so that there are as few errors as possible. Suppose one word was lost at the very beginning. If the words were simply compared by position, everything after it would be shifted and counted as wrong. With the best alignment it is one error.

If there are more errors than words said, the WER is above 100%. This happens when a program invents text during silence.

## Five transcripts

```python
def compare(said, heard):
    a, b = said.split(), heard.split()
    cost = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i][j] = min(cost[i - 1][j] + 1,                             # a word was lost
                             cost[i][j - 1] + 1,                             # a word was added
                             cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]))    # the same word or another one
    return cost[-1][-1], len(a)

pairs = [("take two tablets after dinner", "take two tablets after dinner"),
         ("take two tablets after dinner", "take ten tablets after dinner"),
         ("take two tablets after dinner", "take two tablets after the dinner please"),
         ("do not take it with milk", "do take it with milk"),
         ("I will come at 8 o'clock", "i'll come at eight o'clock")]
for said, heard in pairs:
    errors, words = compare(said, heard)
    print(f"{errors} errors in {words} words   WER {errors / words:4.0%}   {heard}")
```

<pre class="gl-out" markdown="0"><code>0 errors in 5 words   WER   0%   take two tablets after dinner
1 errors in 5 words   WER  20%   take ten tablets after dinner
2 errors in 5 words   WER  40%   take two tablets after the dinner please
1 errors in 6 words   WER  17%   do take it with milk
3 errors in 6 words   WER  50%   i'll come at eight o'clock</code></pre>

The function fills a table with the cheapest way to turn the beginning of one text into the beginning of the other. The answer is in its last cell.

In the second line the program heard *ten tablets* in place of *two*. This is one error, 20%. In the fourth it lost *not*, and a ban on drinking the medicine with milk became advice, but the rate is only 17%. In the third the meaning was kept, and the rate is 40%. WER doesn’t know which words are important.

In the last line everything was heard correctly, only the spelling is different, *I’ll* and *I will*, *eight* and *8*. By the count this is three errors in six words.

## Bring both texts to one form

Before counting, both texts are written in the same way, in small letters, without punctuation, with numbers as digits and contractions such as *I’ll* written in full. This is called normalisation. In our course we tested Whisper, a speech recognition program by OpenAI. Its smallest model got a WER of 100% on one sentence, because the correct text was typed in capitals, and after normalisation it was 7%.

So when you compare numbers from two papers, look at how the texts were prepared.

## What is a good word error rate

It depends on the recording. When someone reads English aloud in a quiet room, the best programs now get 1–2% of the words wrong. With several people talking, a noisy street or a rare language it may be 20% or more.

In our course Whisper of four sizes was tested on 200 English and 200 Russian recordings. The smallest made 6.7% of errors in English and 35.3% in Russian, and the large one, large-v3-turbo, 2.0% and 3.8%.

For Chinese and Japanese, where there are no spaces between words, errors are counted by characters. This measure is called the character error rate, or CER. If particular words matter, such as names, doses or sums, count the errors in them separately.
