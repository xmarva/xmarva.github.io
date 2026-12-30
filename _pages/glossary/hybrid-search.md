---
layout: term
permalink: /glossary/hybrid-search/
term: hybrid-search
title: "Hybrid search"
aka: "Reciprocal rank fusion, RRF"
seo_title: "Hybrid search, matching both words and meaning"
seo_description: "Hybrid search joins a search by words with a search by meaning. Why each misses what the other finds, and how rank fusion (RRF) joins them, in Python."
answer: "Hybrid search looks for documents in two ways at once and joins the results. One way looks for the same words as in the question. The other compares meaning, and it can find a text in which the same thing is said differently. The first is strong in exact names and numbers, the second in paraphrases. Together they usually find the right document more often than either does alone, so this is how search for language models is usually built."
draw:
  label: "How often the right paper was among the first five. Words 45%, meaning 51%, both together 56%."
  rows:
    - { name: "words", width: 80, text: "45%", rest: true }
    - { name: "meaning", width: 91, text: "51%", rest: true }
    - { name: "both", width: 100, text: "56%" }
  note: "How often the right paper was among the first five results in our lesson. 593 questions were asked, and the search went over 57,986 papers. Words were searched for with the BM25 formula, and meaning was compared by a small network that had been trained on such papers."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How a hybrid search over 57,986 papers was built and measured"
sources:
  - "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR, 758–759."
near: [bm25, vector-database, reranking, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-hybrid-search.png
og_image_alt: "Hybrid search, matching both words and meaning"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What each way misses

**Search by words** counts how many words the question and the document share, and gives more weight to rare ones. The usual formula is [BM25](/glossary/bm25/). It will find “error E-4012” at once, but on “the screen is black” it won’t find a text about a dark display.

**Search by meaning** turns the question and the documents into [vectors](/glossary/embedding/), lists of numbers, so that similar texts get similar numbers. It understands paraphrases, but it can mix up two codes that differ by one digit, because they are used in the same way.

## How two lists are joined

The two ways give scores on different scales, and they can’t simply be added. So one usually takes the places. This method is called reciprocal rank fusion, or RRF.

$$S(d) = \frac{1}{60 + r_1(d)} + \frac{1}{60 + r_2(d)}$$

Here $$r_1$$ is the place of document $$d$$ in the first list, $$r_2$$ is its place in the second and $$S$$ is the final score. If a document isn’t in a list, that part is skipped. The number 60 was chosen by experiment. It makes the difference between the first place and the third small, so a document that is high in both lists beats one that is first in only one of them.

Gordon Cormack and colleagues proposed the formula in 2009, and in their tests it was better than more complicated ways of joining lists.

## A test on a washing machine

We have ten notes from the manual of a washing machine and four questions. For each we check at which place the right note is. The search by words is simple here, it counts the words in common. Meaning is compared with a part of a small translation network that turns a sentence into numbers. The mean vector of all the notes is subtracted from each, so that the differences show better.

```python
import re
import torch
from transformers import AutoTokenizer, MarianMTModel

tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
encoder = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ru").get_encoder().eval()

notes = ["Error E-4012 means that the pump is blocked.",
         "Error E-4017 means that the filter is full of dust.",
         "Error E-4018 means that the door is open.",
         "Error E-4027 means that the water is too hot.",
         "Error E-4071 means that the motor has stopped.",
         "The display stays dark when the cable is loose.",
         "Clean the drum with a soft cloth once a month.",
         "The machine shakes if the floor is not level.",
         "Water stays inside when the hose is bent.",
         "A burning smell means that the belt is worn."]

def vector(text):
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        return encoder(**ids).last_hidden_state[0, :-1].mean(0)

table = torch.stack([vector(n) for n in notes])
center = table.mean(0)
words = lambda text: set(re.findall(r"[\w-]+", text.lower())) - {"the", "a", "is", "it", "what", "of", "my", "and", "does"}

def by_words(question):
    return [len(words(question) & words(n)) for n in notes]

def by_meaning(question):
    return torch.cosine_similarity(table - center, vector(question) - center).tolist()

def places(scores):                    # 1 for the best note, 2 for the next one; no place without any score
    order = sorted((i for i in range(len(notes)) if scores[i] > 0), key=lambda i: -scores[i])
    return {i: order.index(i) + 1 for i in order}

for question, right in (("E-4012, is it dangerous?", 0), ("The drum smells", 6),
                        ("The screen is black", 5), ("It is jumping and trembling", 7)):
    a, b = places(by_words(question)), places(by_meaning(question))
    both = places([sum(1 / (60 + p[i]) for p in (a, b) if i in p) for i in range(len(notes))])
    print(f"{question:28} words {a.get(right, '-')}   meaning {b.get(right, '-')}   both {both.get(right, '-')}")
```

<pre class="gl-out" markdown="0"><code>E-4012, is it dangerous?     words 1   meaning 4   both 1
The drum smells              words 1   meaning 2   both 1
The screen is black          words -   meaning 1   both 1
It is jumping and trembling  words -   meaning 1   both 1</code></pre>

The place for a search by words is in the column *words*, for a search by meaning in *meaning* and for the hybrid in *both*. A dash means that the right note wasn’t found at all.

For the drum the right note is the one about cleaning it once a month, and for the last question the one about a floor that isn’t level. The search by words found the error code and the drum at once, while the search by meaning put the right notes in places 4 and 2. The program skips service words such as *the* and *is*, and *The screen is black* has no other words in common with the note *The display stays dark when the cable is loose*. Here only meaning helped. The hybrid put the right note first in all four cases.

It isn’t always so. If one of the two ways fails badly, the good result may go down a little after joining. On average over many questions there is still a gain, as the picture above shows.

## When it is worth it

Almost always when documents contain names, article numbers, codes or terms. Many [vector databases](/glossary/vector-database/) can do both searches and join the results themselves.

If time allows, the first few dozen results are then put in order by a more exact network. This is called [reranking](/glossary/reranking/).
