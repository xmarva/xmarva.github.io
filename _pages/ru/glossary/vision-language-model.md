---
layout: term
permalink: /ru/glossary/vision-language-model/
term: vision-language-model
title: "Модель зрения и языка"
aka: "Vision-language model, VLM, мультимодальная модель"
seo_title: "VLM, модель зрения и языка, как чат-бот видит картинку"
seo_description: "Модель зрения и языка (VLM) читает и текст, и картинки. Как картинка превращается в токены, что делает соединяющий слой, и опыт с GPT-2, с кодом на Python."
answer: "Модель зрения и языка — это языковая модель, которой можно показать картинку. Ей можно отправить фото чека и спросить, сколько стоил кофе. Внутри есть отдельная нейросеть, которая читает картинку и выдаёт несколько сотен списков чисел. Небольшой соединяющий слой превращает их в такие же списки, какие есть у слов. После этого языковая модель читает картинку и вопрос как один текст и пишет ответ."
draw:
  label: "Доля верных ответов языковой модели GPT-2 на вопрос, какая цифра на картинке. 0 % до обучения соединяющего слоя, 89 % после."
  rows:
    - { name: "до", width: 0, text: "0 %", rest: true }
    - { name: "после", width: 89, text: "89 %" }
  note: "Как часто языковая модель GPT-2 верно называла рукописную цифру на картинке. Саму GPT-2 не меняли. Обучали только небольшой слой, который превращает картинку в «слова» для неё."
lessons:
  - url: /blog/2026/transformer-architectures-13-vlm/
    why: "Весь путь фотографии чека через готовую модель"
sources:
  - "Tsimpoukelli, M., Menick, J., Cabi, S., et al. (2021). [Multimodal few-shot learning with frozen language models](https://arxiv.org/abs/2106.13884). NeurIPS."
  - "Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual instruction tuning](https://arxiv.org/abs/2304.08485). NeurIPS."
near: [vision-transformer, clip, siglip, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-vision-language-model.png
og_image_alt: "VLM, модель зрения и языка, как чат-бот видит картинку"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Три части

1. **Глаз.** Сеть режет картинку на маленькие квадраты и превращает каждый в вектор, то есть список чисел. Обычно это [Vision Transformer](/glossary/vision-transformer/) из [CLIP](/glossary/clip/) или [SigLIP](/glossary/siglip/), заранее обученный на картинках с подписями.
2. **Соединяющий слой.** Его ещё называют проектором. Он превращает векторы квадратов в векторы того размера и вида, к каким привыкла языковая модель.
3. **Языковая модель.** Для неё квадраты картинки выглядят как слова незнакомого языка, которые стоят перед вопросом. Понимать их она учится на примерах.

Например, модель LLaVA-1.5 превращала картинку в 576 таких «слов», то есть токенов. Место в [контекстном окне](/glossary/context-window/), то есть в том объёме текста, который модель видит сразу, они занимают наравне с обычными, поэтому картинки обходятся дороже коротких вопросов.

## Учим GPT-2 видеть

Проверим, можно ли научить видеть языковую модель, которой никогда не показывали картинок. Возьмём GPT-2 и не будем менять в ней ни одного числа. Отдельного «глаза» здесь не будет, картинки совсем маленькие. Перед GPT-2 поставим небольшой слой, который сразу превращает 64 точки рукописной цифры в четыре «слова». Дальше идут слова *This is the number* («Это число»), и модель должна продолжить.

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

До обучения (*before training*) GPT-2 назвала верно 0 % цифр, потому что четыре «слова» для неё ничего не значили, а выбирала она из всех 50 тысяч слов и кусочков слов, которые знает. После 250 шагов, то есть поправок слоя, она верно назвала 89 % новых цифр. В слое 806 тысяч выученных чисел (*learned numbers*), а в GPT-2 124 миллиона. Языковая модель и так знала, какие слова идут после «Это число». Ей нужно было только сообщить, что на картинке, в понятном для неё виде.

Исследователи из DeepMind попробовали это в 2021 году на большой модели и назвали её Frozen, «замороженная», потому что языковая модель не менялась. В 2023 году Хаотянь Лю с коллегами пошли дальше в модели LLaVA. Они взяли готовый CLIP и готовую языковую модель и сначала обучили только соединяющий слой. Потом на разговорах о картинках учили уже и его, и языковую модель, а CLIP не меняли. Так теперь устроены многие открытые модели.

## Что такие модели делают хорошо, а что плохо

Они описывают фотографии, читают текст с документов, объясняют графики и находят на экране нужную кнопку.

Чаще ошибаются вот в чём.

- **Мелкие детали.** Картинку перед чтением обычно уменьшают, и мелкий шрифт пропадает. Помогает отправить вырезанный кусок.
- **Счёт и расположение.** Сколько людей на снимке, что слева от чего.
- **Выдумки.** Модель может назвать предмет, который обычно бывает в таком месте, хотя на картинке его нет.

Если важно точное число, например сумма в счёте, попросите модель сначала переписать строку из документа, а потом отвечать. Так ошибку легче заметить.
