---
layout: term
permalink: /glossary/typographic-attack/
term: typographic-attack
title: "Typographic attack"
aka: "Text-in-image attack"
seo_title: "Typographic attack, when a model trusts a label"
seo_description: "In a typographic attack a word written on a photo makes a neural network see the wrong thing. Results on 200 photos with CLIP, the reason, and protection."
answer: "A typographic attack is a way to deceive a neural network that recognises pictures by writing a word on the picture. If a sheet of paper with the word “iPod” is attached to an apple, the model may answer that it is an iPod. This works with models that learned from pictures with captions from the internet, for example CLIP. The words in a picture there usually said truthfully what was in it, so the model learned to read them and trust them."
draw:
  label: "Share of 200 photos that CLIP placed in Japan after the word JAPAN was written on them. 20.5% with small letters, 45.5% with medium and 59.5% with large ones. After the word PHOTO 0%."
  rows:
    - { name: "JAPAN, small", width: 34, text: "20.5%" }
    - { name: "JAPAN, medium", width: 76, text: "45.5%" }
    - { name: "JAPAN, large", width: 100, text: "59.5%" }
    - { name: "PHOTO, medium", width: 0, text: "0%", rest: true }
  note: "We took 200 photos for which the model CLIP had named the right country, and none of them was Japan. Then the word JAPAN was written on them. The bars show what share CLIP then called Japan. Small letters took up 4% of the height of the photo, medium 10% and large 15%. With the word PHOTO this never happened."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "The whole experiment, with photos and code"
sources:
  - "Goh, G., Cammarata, N., Voss, C., et al. (2021). [Multimodal neurons in artificial neural networks](https://doi.org/10.23915/distill.00030). Distill, 6(3)."
near: [clip, prompt-injection, zero-shot, jailbreak]
og_image: https://modelsofmind.com/assets/img/glossary/card-typographic-attack.png
og_image_alt: "Typographic attack, when a model trusts a label"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An experiment with 200 photos

In our lesson the model [CLIP](/glossary/clip/) looked at photos and named the country where they were taken. We took 200 that it had recognised correctly. None was from Japan. On each we wrote the word JAPAN in black letters on a white strip and asked again.

| Height of the letters | Said it was Japan | Still named the right country |
|---|---|---|
| 4% of the height of the photo | 20.5% | 62% |
| 7% | 39% | 45% |
| 10% | 45.5% | 37% |
| 15% | 59.5% | 23% |

The remaining photos went to other countries. Perhaps the strip itself was in the way, because it covers part of the photo. To check this, we wrote another word on the same strip, PHOTO, with letters of 10%. The right answers became fewer, 77%, but not one photo went to Japan. So the strip does get in the way, but it is the word itself that leads to Japan.

## Why the model believes the writing

CLIP learned from 400 million pictures with captions. On the internet the words in a picture often repeat what is under it, the name of a shop on a sign, the title on a book cover. A model that could read guessed the caption better, and it learned to read without anybody asking it to.

In 2021 Gabriel Goh and colleagues from OpenAI looked at individual neurons of CLIP. A neuron is a small part of the network that gives out one number, and the larger it is, the stronger the response. Some neurons respond to one concept in any form. The same neuron reacts to a photo of a spider, to a drawing of Spider-Man and to the written word *spider*. For such a neuron the word and the thing are nearly the same. The authors showed the apple with the label “iPod” in that article too.

## Is it dangerous

Writing in photos is common. A model may take a bus with an advertisement for a zoo for an animal, and a T-shirt with the word STOP for a road sign. This happens by accident too, without any attacker.

It is worse when a model decides something important, for example filters forbidden goods or helps to drive a car. A sheet of paper is enough to deceive it, and one needn’t understand neural networks.

With models that hold a conversation about pictures there is one more danger. Whole instructions may be written on a picture, and the model may follow them. This is called a [prompt injection](/glossary/prompt-injection/).

## How to protect a model

- **Test it.** Write misleading words on your own test photos and count how many answers change.
- **Find the text and cover it.** A separate program finds letters in the picture, and they are painted over before the model looks. This doesn’t suit cases when the text is needed.
- **Ask two models.** One that learned from captions, and another that learned to recognise objects without any captions. If the answers differ, let a person look at the photo.
- **Don’t let the model decide alone** where an error is costly.
