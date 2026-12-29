---
layout: term
permalink: /glossary/adapter/
term: adapter
title: Adapters and PEFT
aka: Parameter-efficient fine-tuning
seo_title: PEFT adapters, where they go and what they cost
seo_description: "What a PEFT adapter is. Where LoRA, bottleneck adapters, (IA)³, BitFit and prompt tuning put their weights, how many they train and how accurate they are."
answer: An adapter is a small network that is inserted into a finished model and trained instead of it. To fine-tune a model is to go on training it for a new task, and thrifty ways of doing it like this one go by the name of PEFT. They train a couple of percent of the weights or far less, and the model itself stays as it was.
play:
  text: text
  attention: Attention
  feedforward: Feed-forward network
  head: Classifier
  trained: Trained weights
  share: Share of the model
  accuracy: Accuracy on SST-2
  methods:
    - { id: full, name: Whole model, trained: 109483778, share: "100", score: "91.4", what: "Full fine-tuning. Every matrix is trained, and every task ends up with its own copy of the model." }
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "Two narrow matrices stand beside each of the matrices that make the queries and the values of attention. Their product is added to the large matrix as a correction." }
    - { id: adapters, name: Adapters, trained: 2379264, share: "2.13", score: "90.9", what: "A bottleneck is inserted after attention and another after the feed-forward network. It squeezes 768 numbers to 64 and expands them again." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "There are no new weights. Only the biases are trained, the numbers a layer adds after it has multiplied by its matrix. Every layer had them already." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Three vectors a layer. The keys, the values and the numbers in the middle of the feed-forward network are multiplied by them, and some signals get stronger while others get weaker." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "Twenty learned vectors are put before the keys and the values of every layer." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Twenty learned vectors stand before the text. Inside the model everything is as it was." }
    - { id: head, name: Output only, trained: 0, share: "0", score: "85.9", what: "The model is frozen. Only the classifier after it is trained." }
  note: This is one of the twelve layers of the language model bert-base. The accuracy was measured on the dataset SST-2, where the model decides whether a review praises a film or not. Choose a method, and the places where it puts its weights light up. The classifier at the output is always trained, so it isn’t counted.
lessons:
  - url: /blog/2025/adapters/
    why: "All these methods in code and in one comparison"
  - url: /blog/2024/lora-algorithm-for-llms/
    why: "The most popular of them, in detail"
sources:
  - "Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). ICML."
  - "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). ICLR 2022."
  - "Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., & Raffel, C. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). NeurIPS."
  - "Ben-Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). ACL."
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv."
near: [lora, ia3, qlora, prompt-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-adapter.png
og_image_alt: PEFT adapters, where they go and what they cost
last_modified_at: 2026-12-29
---

{% include glossary/adapter.liquid %}

## How a bottleneck adapter works

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

Here $$h$$ is the vector of a token. The matrix $$W_{\text{down}}$$ squeezes it from 768 numbers to 64, $$\sigma$$ is an [activation function](/glossary/activation-functions/), and $$W_{\text{up}}$$ expands the result again. The original $$h$$ is added to it. When training begins, $$W_{\text{up}}$$ holds only zeros, so the adapter adds nothing and the model works as before.

```python
import torch
import torch.nn.functional as F
from torch import nn


class Adapter(nn.Module):
    def __init__(self, d=768, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)  # adds nothing until training moves it
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))


adapter = Adapter()
h = torch.randn(1, 9, 768)
print(torch.equal(adapter(h), h))
one = sum(p.numel() for p in adapter.parameters())
print(one, "in one adapter,", 24 * one, "in the 12 layers of BERT")
```

<pre class="gl-out" markdown="0"><code>True
99136 in one adapter, 2379264 in the 12 layers of BERT</code></pre>

In the paper by Neil Houlsby and colleagues there are two adapters in a layer. One comes after [attention](/glossary/self-attention/), through which words exchange information, and the other after the feed-forward network, which processes every word on its own. Both stand before the place where the input of that part of the layer is added to the result ([the residual connection](/blog/2026/transformers-from-scratch-02-transformer/#9-the-rest-of-a-layer)) and the numbers in the vector are evened out (the normalization).

## PEFT methods compared

The queries, keys and values in the table are [three vectors](/glossary/query-key-value/) that attention computes for every token.

| Method | Where its weights go | Trained | Accuracy |
|---|---|---|---|
| Whole model | everywhere | 109M | 91.4% |
| [LoRA](/glossary/lora/), rank 8 | beside the queries and values | 294,912 | 90.9% |
| Adapters, two a layer | after attention and after the feed-forward network | 2,379,264 | 90.9% |
| BitFit | into the biases that are already there | 102,144 | 90.2% |
| (IA)³ | multipliers on the keys, the values and in the feed-forward network | 55,296 | 89.6% |
| Prefix tuning | before the keys and values | 368,640 | 88.3% |
| Prompt tuning | before the text | 15,360 | 85.5% |

This is bert-base after three epochs, that is three passes over 10,000 sentences of SST-2, the mean of three runs. Full fine-tuning took 97 seconds and 2.28 GiB of GPU memory, LoRA 48 seconds and 1.26 GiB.

## Which library to use

Hugging Face’s [`peft`](https://huggingface.co/docs/peft) has LoRA, (IA)³, prefix tuning and prompt tuning. For bottleneck adapters go to [`adapters`](https://docs.adapterhub.ml) from AdapterHub.

```python
import adapters
from transformers import BertConfig, BertModel

model = BertModel(BertConfig())  # bert-base, untrained
adapters.init(model)
model.add_adapter("sst2", config="double_seq_bn")  # two in every layer, as in the paper
model.train_adapter("sst2")  # freezes everything else
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

<pre class="gl-out" markdown="0"><code>1789056</code></pre>

This is fewer weights than in the table, because by default the library squeezes the vector to 48 numbers, and we squeezed it to 64.

Older examples say `from transformers.adapters import AdapterConfig`. That import now fails with a ModuleNotFoundError, because the adapters now have a library of their own, `adapters`. Write `from adapters import AdapterConfig`.
