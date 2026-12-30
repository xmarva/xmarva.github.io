---
layout: term
permalink: /glossary/clip/
term: clip
title: "CLIP"
aka: "Contrastive language–image pretraining"
seo_title: "CLIP, a model that matches pictures with words"
seo_description: "CLIP turns pictures and texts into vectors of one space, so a photo can be compared with a caption. How it was trained, what it can do and where it is mistaken."
answer: "CLIP is a pair of neural networks from OpenAI that can compare a picture with a text. One network turns a picture into a list of numbers, the other does the same with a text, and if the picture suits the text, the lists come out alike. So photos can be searched by a description and sorted into classes that are simply named in words. CLIP learned this in 2021 on 400 million pictures with captions from the internet."
draw:
  label: "Share of photos for which CLIP named the right country out of 211. At random 0.5%, from the bare name of a country 14%, from the sentence a photo i took in 15.5%, from five sentences 17.2%."
  rows:
    - { name: "at random", width: 3, text: "0.5%", rest: true }
    - { name: "country name", width: 81, text: "14%" }
    - { name: "a sentence", width: 90, text: "15.5%" }
    - { name: "five sentences", width: 100, text: "17.2%" }
  note: "For what share of photos CLIP named the right country out of 211. The country was written as a bare name, as the sentence “a photo i took in Italy” or as five similar sentences together. The model wasn’t trained for this task. We measured it in our lesson."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "CLIP from the inside, and an experiment with photos from 211 countries"
sources:
  - "Radford, A., Kim, J. W., Hallacy, C., et al. (2021). [Learning transferable visual models from natural language supervision](https://arxiv.org/abs/2103.00020). ICML."
near: [siglip, contrastive-learning, zero-shot, typographic-attack]
og_image: https://modelsofmind.com/assets/img/glossary/card-clip.png
og_image_alt: "CLIP, a model that matches pictures with words"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it is built

CLIP has two networks that work side by side. The first reads a picture, usually it is a [Vision Transformer](/glossary/vision-transformer/). The second reads a text. Each gives out a list of numbers, 512 of them in the version used below. The lists are of the same kind, so they can be compared. This is done with the [cosine](/glossary/cosine-similarity/), a number that is larger the more alike the lists are.

In training the networks were given 32,768 pairs at a time, a picture and its caption. For each picture they had to find its own caption among all of these, and for each caption its picture. If they were mistaken, both networks were corrected. This is called [contrastive learning](/glossary/contrastive-learning/), and it is worked out in detail on its own page.

Nobody labelled the pictures for this. The captions had been written by people on the internet, for each other.

## How it is used

With the Transformers library a photo can be sorted in a few lines. It isn’t necessary to train anything, the classes are written in words.

```python
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

name = "openai/clip-vit-base-patch32"
model, processor = CLIPModel.from_pretrained(name), CLIPProcessor.from_pretrained(name)

photo = Image.open("photo.jpg")                          # any photo of yours
texts = ["a photo of a dog", "a photo of a cat", "a photo of a bicycle"]
batch = processor(text=texts, images=photo, return_tensors="pt", padding=True)
with torch.no_grad():
    scores = model(**batch).logits_per_image[0].softmax(0)
for text, score in zip(texts, scores):
    print(f"{score:.2f}  {text}")
```

The program will print how well each caption fits compared with the others, and together these numbers make 1. If the photo shows a horse, the model will still pick one of the three. To look for other things in photos, change the texts.

## What it can do

**Search photos by words.** The vectors of all the photos are calculated in advance, and the query “a dog on the beach” is compared with them.

**Sort pictures without training.** This is called [zero-shot](/glossary/zero-shot/). In our lesson CLIP had to name the country where a photo was taken, out of 211. It was right in 17% of cases, and a random choice would give half a per cent. Among those it recognised best were Bhutan and the Vatican, places that look like nowhere else.

**Help other models.** The text network of CLIP told Stable Diffusion what to draw, and its picture network became the eye of many [vision-language models](/glossary/vision-language-model/).

## Where it is mistaken

- **It reads what is written.** If the word JAPAN is written on a photo from another country, CLIP often says that this is Japan. This is a [typographic attack](/glossary/typographic-attack/).
- **It counts badly** and confuses who is to the left and who is to the right. Captions on the internet seldom speak about this.
- **It knows only what is common on the internet.** What is rarely photographed or described it recognises poorly, and it picked up prejudices from captions too.

The wording matters as well. The sentence *a photo i took in Italy* gives a better result than the bare word *Italy*, because this is how people write under photos.

There are newer models of the same kind. The best known is [SigLIP](/glossary/siglip/) from Google. In training it decides about each pair of a picture and a caption separately whether they fit.
