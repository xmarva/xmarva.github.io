---
layout: term
permalink: /glossary/adapter/
term: adapter
title: Adapters and PEFT
aka: Parameter-efficient fine-tuning
seo_title: PEFT adapters, where they go and what they cost
seo_description: "What a PEFT adapter is. Where LoRA, bottleneck adapters, (IA)³, BitFit, prefix and prompt tuning put their weights, how many they train and how accurate they are."
answer: An adapter is a small network that is inserted into a finished model and trained in its place. Ways of fine-tuning like this go by the name of PEFT. They train a couple of percent of the weights or far less, and the model itself stays as it was.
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
    - { id: lora, name: LoRA, trained: 294912, share: "0.27", score: "90.9", what: "Two narrow matrices stand beside those of the queries and the values. Their product serves as a correction." }
    - { id: adapters, name: Adapters, trained: 2379264, share: "2.13", score: "90.9", what: "A bottleneck is inserted after attention and another after the feed-forward network. It squeezes 768 numbers to 64 and expands them again." }
    - { id: bitfit, name: BitFit, trained: 102144, share: "0.09", score: "90.2", what: "There are no new weights. Only the biases are trained, and every layer had them already." }
    - { id: ia3, name: (IA)³, trained: 55296, share: "0.05", score: "89.6", what: "Three vectors a layer. They amplify and inhibit the keys, the values and the middle of the feed-forward network." }
    - { id: prefix, name: Prefix tuning, trained: 368640, share: "0.34", score: "88.3", what: "Twenty learned vectors are put before the keys and the values of every layer." }
    - { id: prompt, name: Prompt tuning, trained: 15360, share: "0.01", score: "85.5", what: "Twenty learned vectors stand before the text. Inside the model everything is as it was." }
    - { id: head, name: Output only, trained: 0, share: "0", score: "85.9", what: "The model is frozen. Only the classifier after it is trained." }
  note: One of the twelve layers of bert-base. Choose a method, and the places where it puts its weights light up. The classifier at the output is always trained, so it isn’t counted.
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
last_modified_at: 2026-12-28
---

{% include glossary/adapter.liquid %}

## How a bottleneck adapter works

$$\operatorname{Adapter}(h) = h + W_{\text{up}}\, \sigma(W_{\text{down}}\, h)$$

A vector of 768 numbers is squeezed to 64, passed through a nonlinearity and expanded again. The vector itself goes around and is added to what comes out. The matrix $$W_{\text{up}}$$ starts at zero, so the first step of training finds the model just as it was.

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

In the paper by Neil Houlsby and colleagues there are two adapters in a layer, one after attention and one after the feed-forward network. Both stand before the residual connection and the layer norm.

## PEFT methods compared

| Method | Where its weights go | Trained | Accuracy |
|---|---|---|---|
| Whole model | everywhere | 109M | 91.4% |
| LoRA, rank 8 | beside the queries and values | 294,912 | 90.9% |
| Adapters, two a layer | after attention and after the network | 2,379,264 | 90.9% |
| BitFit | into the biases that are already there | 102,144 | 90.2% |
| (IA)³ | multipliers on keys, values and the network | 55,296 | 89.6% |
| Prefix tuning | before the keys and values | 368,640 | 88.3% |
| Prompt tuning | before the text | 15,360 | 85.5% |

This is bert-base after three epochs on 10,000 sentences of SST-2, the mean of three runs. Full fine-tuning took 97 seconds and 2.28 GiB of GPU memory, LoRA 48 seconds and 1.26 GiB.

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

Older examples say `from transformers.adapters import AdapterConfig`. That import now fails with a ModuleNotFoundError, because the library has moved out on its own. Write `from adapters import AdapterConfig`.
