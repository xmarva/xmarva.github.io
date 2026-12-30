---
layout: term
permalink: /glossary/vision-language-model/
term: vision-language-model
title: "Vision-language model"
aka: "VLM, multimodal model"
seo_title: "Vision-language model, how a chatbot sees a picture"
seo_description: "A vision-language model (VLM) reads pictures as well as text. How a picture becomes tokens, what the connecting layer does, and an experiment with GPT-2."
answer: "A vision-language model is a language model that can also be shown a picture. You can send it a photo of a receipt and ask how much the coffee cost. Inside there is a separate neural network that reads the picture and gives out several hundred lists of numbers. A small connecting layer turns them into the same kind of lists that words have. After this the language model reads the picture and the question as one text and writes the answer."
draw:
  label: "Share of right answers of the language model GPT-2 to what digit is in the picture. 0% before the connecting layer was trained, 89% after."
  rows:
    - { name: "before", width: 0, text: "0%", rest: true }
    - { name: "after", width: 89, text: "89%" }
  note: "How often the language model GPT-2 named the handwritten digit in a picture. GPT-2 itself wasn’t changed. Only a small layer that turns a picture into “words” for it was trained."
lessons:
  - url: /blog/2026/transformer-architectures-13-vlm/
    why: "The full path of a receipt photo through a pretrained model"
sources:
  - "Tsimpoukelli, M., Menick, J., Cabi, S., et al. (2021). [Multimodal few-shot learning with frozen language models](https://arxiv.org/abs/2106.13884). NeurIPS."
  - "Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual instruction tuning](https://arxiv.org/abs/2304.08485). NeurIPS."
near: [vision-transformer, clip, siglip, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-vision-language-model.png
og_image_alt: "Vision-language model, how a chatbot sees a picture"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Three parts

1. **The eye.** A network cuts the picture into small squares and turns each into a vector, a list of numbers. Usually this is the [Vision Transformer](/glossary/vision-transformer/) from [CLIP](/glossary/clip/) or [SigLIP](/glossary/siglip/), trained beforehand on pictures with captions.
2. **The connecting layer.** It is also called a projector. It turns the vectors of the squares into vectors of the size and kind the language model is used to.
3. **The language model.** To it the squares of the picture look like words of an unknown language that stand before the question. It learns to understand them from examples.

For instance, the model LLaVA-1.5 turned a picture into 576 such “words”, or tokens. They take up room in the [context window](/glossary/context-window/), the amount of text the model can see at once, just like ordinary ones, so pictures cost more than short questions.

## Teaching GPT-2 to see

Let us check whether a language model that was never shown a picture can be taught to see. We take GPT-2 and don’t change a single number in it. There is no separate “eye” here, because the pictures are tiny. In front of GPT-2 we put a small layer that turns the 64 dots of a handwritten digit straight into four “words”. Then come the words *This is the number*, and the model has to continue.

```python
import torch
from sklearn.datasets import load_digits
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval().requires_grad_(False)      # GPT-2 doesn't change
embed = gpt.transformer.wte

digits = load_digits()                                                # pictures of 8 × 8 dots
x, y = torch.tensor(digits.data, dtype=torch.float32) / 16, torch.tensor(digits.target)
names = torch.tensor([tokenizer.encode(" " + n)[0] for n in "zero one two three four five six seven eight nine".split()])
text = tokenizer(" This is the number", return_tensors="pt").input_ids[0]

bridge = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 4 * 768))
optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)

def next_word(pictures):
    seen = bridge(pictures).view(-1, 4, 768) * 0.1                    # a picture becomes four "words"
    words = embed(text).expand(len(pictures), -1, -1)
    return gpt(inputs_embeds=torch.cat([seen, words], 1)).logits[:, -1]

def right():
    with torch.no_grad():
        return (next_word(x[1400:]).argmax(1) == names[y[1400:]]).float().mean()

print(f"before training {right():.0%}")
for step in range(250):
    pick = torch.randint(1400, (24,))
    loss = torch.nn.functional.cross_entropy(next_word(x[pick]), names[y[pick]])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"after training  {right():.0%}")
print("learned numbers", sum(p.numel() for p in bridge.parameters()), " GPT-2", sum(p.numel() for p in gpt.parameters()))
```

<pre class="gl-out" markdown="0"><code>before training 0%
after training  89%
learned numbers 806144  GPT-2 124439808</code></pre>

Before training GPT-2 named the digit in 0% of cases, because the four “words” were meaningless to it, and it was choosing among all the 50,000 words and pieces of words it knows. After 250 steps, that is, corrections of the layer, it named 89% of new digits rightly. The layer has 806 thousand numbers, and GPT-2 has 124 million. The language model already knew which words to use after *This is the number*. It only had to be told what is in the picture in a form it understands.

Researchers at DeepMind tried this in 2021 with a large model and called it Frozen, because the language model stayed unchanged. In 2023 Haotian Liu and colleagues went further with LLaVA. They took a pretrained CLIP and a pretrained language model and first trained only the connecting layer. Then they trained the layer and the language model together on conversations about pictures, and CLIP stayed unchanged. Many open models are built this way now.

## What such models do well and badly

They describe photos, read text from documents, explain charts and find the needed button on a screen.

Mistakes happen more often in these cases.

- **Small details.** A picture is usually made smaller before it is read, and small print disappears. It helps to send a cut-out piece.
- **Counting and places.** How many people are in the photo, what is to the left of what.
- **Making things up.** The model may name an object that is usually found in such a place, although it isn’t in the picture.

If an exact number is important, for example the sum in a bill, ask the model to copy the line from the document first and then answer. An error is easier to notice this way.
