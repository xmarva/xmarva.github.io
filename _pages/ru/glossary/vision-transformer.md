---
layout: term
permalink: /ru/glossary/vision-transformer/
term: vision-transformer
title: "Vision Transformer"
aka: "ViT, визуальный трансформер"
seo_title: "Vision Transformer (ViT), нейросеть читает картинку"
seo_description: "Vision Transformer (ViT) режет картинку на квадраты и читает их, как слова в предложении. Как он устроен, зачем ему сообщают места квадратов и код на PyTorch."
answer: "Vision Transformer, или ViT, — это нейросеть, которая читает картинку так, будто это предложение. Картинку режут на маленькие квадраты, и каждый становится «словом», то есть списком чисел. Потом эти слова поступают в трансформер, сеть того же вида, из каких сделаны языковые модели. Любой квадрат можно сразу сравнить с любым другим, даже если они в противоположных углах. ViT служит «глазом» большинству моделей, которые понимают и картинки, и текст."
draw:
  label: "Доля верных ответов на новых рукописных цифрах. 87 %, когда сети сообщают место каждого квадрата, 64 %, когда не сообщают."
  rows:
    - { name: "места известны", width: 87, text: "87 %" }
    - { name: "неизвестны", width: 64, text: "64 %", rest: true }
  note: "Как часто маленький Vision Transformer узнавал рукописную цифру. Во втором случае он видел те же квадраты, но не знал, где каждый был на картинке."
lessons:
  - url: /blog/2026/transformer-architectures-11-vit/
    why: "Как устроен ViT, шаг за шагом, на фотографии медведя"
sources:
  - "Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2020). [An image is worth 16x16 words: transformers for image recognition at scale](https://arxiv.org/abs/2010.11929). ICLR 2021."
near: [clip, vision-language-model, self-attention, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-vision-transformer.png
og_image_alt: "Vision Transformer (ViT), нейросеть читает картинку"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Из картинки в предложение

Возьмём обычные размеры. Картинка 224 × 224 точки (пикселя), а квадраты, их называют патчами, 16 × 16. В ширину их помещается 14 и в высоту 14, всего 196. Картинка стала «предложением» из 196 слов.

В каждом квадрате 16 × 16 × 3 = 768 чисел, потому что цвет точки описывают тремя числами, сколько в ней красного, зелёного и синего. Небольшой слой сети превращает их в вектор, так же как языковая модель превращает в вектор слово.

К нему прибавляют ещё один вектор, который говорит, где был квадрат. Без него трансформер получил бы квадраты как кучку обрезков, ведь сам он порядка не видит.

Дальше всё как в языковой модели. В каждом слое каждый квадрат собирает у остальных то, что ему нужно, с помощью [самовнимания](/glossary/self-attention/). В конце всё собирают в один вектор, например усредняют, и по нему вычисляют ответ.

## Крошечный ViT

Научим совсем маленький ViT узнавать рукописные цифры. Картинки 8 × 8 точек, квадраты 2 × 2, так что в каждой картинке их 16. Обучим его дважды, с местами квадратов и без них.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
digits = load_digits()                                              # 1,797 pictures of 8 × 8 dots
x, y = torch.tensor(digits.images, dtype=torch.float32) / 16, torch.tensor(digits.target)

def patches(pictures):                                              # 8 × 8 dots -> 16 patches of 2 × 2
    return pictures.unfold(1, 2, 2).unfold(2, 2, 2).reshape(len(pictures), 16, 4)

class ViT(nn.Module):
    def __init__(self, places=True, d=64):
        super().__init__()
        self.enter, self.places = nn.Linear(4, d), places           # a patch becomes a vector, like a word
        self.place = nn.Parameter(torch.randn(16, d) * 0.02)        # and is told where it was
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
        self.read, self.answer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, 10)
    def forward(self, pictures):
        v = self.enter(patches(pictures))
        return self.answer(self.read(v + self.place if self.places else v).mean(1))

print("one picture", tuple(x[0].shape), "-> patches", tuple(patches(x[:1])[0].shape))
for places in (True, False):
    model = ViT(places); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(700):
        pick = torch.randint(1400, (128,))
        loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    right = (model(x[1400:]).argmax(1) == y[1400:]).float().mean()
    print(f"{'with' if places else 'without'} the places of patches   right answers {right:.0%}")
```

<pre class="gl-out" markdown="0"><code>one picture (8, 8) -&gt; patches (16, 4)
with the places of patches   right answers 87%
without the places of patches   right answers 64%</code></pre>

Первая строка вывода говорит, что картинка 8 × 8 стала 16 квадратами по 4 числа. Сеть, которой сообщили места (*with the places*), узнала 87 % цифр, которых не видела при обучении. Наугад было бы около 10 %. Другая (*without the places*) узнала 64 %. Она знала, какие штрихи есть на картинке, но не знала, где они.

## Чем он отличается

До ViT картинки читали свёрточные сети. Они смотрят через маленькое окно и двигают его по картинке, поэтому с самого начала «знают», что соседние точки связаны. ViT ничего такого не знает и должен выучить это на примерах.

Поэтому примеров ему нужно много. В 2020 году Алексей Досовицкий с коллегами из Google показали, что ViT слабее свёрточных сетей, если учить его примерно на миллионе картинок. Когда его сначала учили на 300 миллионах, он их обогнал.

Самим собирать столько обычно не нужно. Берут готовый ViT и [немного доучивают](/glossary/fine-tuning/) на своих картинках, часто хватает нескольких сотен.

## Где он используется

- В [CLIP](/glossary/clip/) и [SigLIP](/glossary/siglip/), которые сравнивают картинки с текстами.
- В [моделях зрения и языка](/glossary/vision-language-model/), где он читает картинку, которую вы отправили чат-боту.
- В медицине и астрономии, где на снимках ищут что-то редкое.

Чем мельче квадраты, тем больше подробностей видно и тем больше работы. Если сторону квадрата уменьшить вдвое, квадратов станет вчетверо больше, а сравнений каждого с каждым — в шестнадцать раз.
