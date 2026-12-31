---
layout: term
permalink: /ru/glossary/language-network/
term: language-network
title: "Языковая сеть мозга"
aka: "Language network, речевые зоны, зоны Брока и Вернике"
seo_title: "Языковая сеть мозга, какие области понимают речь"
seo_description: "Языковая сеть мозга — это области, которые работают, когда мы читаем, слушаем и говорим. Где они, почему язык и мышление не одно и то же, проверка на GPT-2."
answer: "Языковая сеть мозга — это набор областей, которые вместе включаются, когда человек слушает, читает, говорит или пишет. У большинства людей она лежит в основном в левом полушарии, сбоку головы, над ухом и впереди от него. В счёте, в музыке и в головоломках эти области почти не участвуют. Поэтому умение говорить и умение думать связаны в мозге слабее, чем кажется."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Чем похожи и чем отличаются языковые области мозга и языковые модели"
sources:
  - "Fedorenko, E., Ivanova, A. A., & Regev, T. I. (2024). [The language network as a natural kind within the broader landscape of the human brain](https://doi.org/10.1038/s41583-024-00802-4). Nature Reviews Neuroscience, 25, 289–312."
  - "Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). PNAS, 118(45)."
  - "AlKhamissi, B., Tuckute, G., Bosselut, A., & Schrimpf, M. (2024). [The LLM language network: a neuroscientific approach for identifying causally task-relevant units](https://arxiv.org/abs/2411.02280)."
near: [fmri, encoding-model, ablation, language-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-language-network.png
og_image_alt: "Языковая сеть мозга, какие области понимают речь"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/language-network.liquid %}

## Где в мозге находится речь

Пациент врача Поля Брока понимал речь, но сам мог произнести только слог «тан». После его смерти, в 1860-х годах, повреждение нашли в передней части левого полушария. Немного позже Карл Вернике описал обратный случай. Человек говорил гладко, но слова не складывались в смысл, и повреждение было дальше к затылку. Поэтому долго считали, что одна область отвечает за речь, а другая за понимание.

Сегодня картина другая. Эвелина Федоренко с коллегами дают людям в сканере [фМРТ](/glossary/fmri/) обычные предложения и цепочки придуманных слов вроде «дап блор фендл». Области, которые сильнее отвечают на предложения, и есть языковая сеть. К 2022 году у них была карта по 804 людям. Поделить эти области на «говорящие» и «понимающие» не выходит. Почти все они участвуют и в слушании, и в речи, и для них важны и слова, и грамматика.

## Язык и мышление

Изнутри кажется, что думаем мы словами. Но если бы язык и мышление были одним и тем же, эти области работали бы при любой умственной задаче. А они молчат, когда человек считает, решает логические задачи, слушает музыку или пытается понять, о чём думает другой. Тогда заняты другие области.

Это видно и по пациентам. Некоторые люди после тяжёлого инсульта [почти не понимают речь и не говорят](/glossary/aphasia/). И всё же часть из них по-прежнему считает, играет в шахматы и находит дорогу в городе.

## Такой же поиск в языковой модели

Способ Федоренко подошёл и нейросетям. В 2024 году Бадр АльХамисси с коллегами искали в них элементы, которые отвечают на предложения сильнее, чем на придуманные слова, а потом выключали их. Мы сделаем это с GPT-2, небольшой языковой моделью, взяв шесть предложений и шесть цепочек бессмыслицы.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
sentences = ["The old man opened the door and looked at the snow.", "My sister bought a red coat for the winter.",
             "They waited for the train until late in the evening.", "The children were playing near the river.",
             "She wrote a long letter to her best friend.", "The doctor asked him to come back on Monday."]
nonsense = ["Dap blor fendle osh plick marn trobe wux glent.", "Smork treb vand quil nosper gaft lum drine.",
            "Plon grist wabe torm skell fipe dunt yarg.", "Vosh klem prat zindle horp quess blane.",
            "Trull gop fesk marl wint jorb sney clack.", "Brup dorn skay molt grenk fwip tasp hule."]

def activity(texts):                                           # the mean response of every unit of the 12 layers
    out = []
    for text in texts:
        states = model(**tokenizer(text, return_tensors="pt"), output_hidden_states=True).hidden_states[1:]
        out.append(torch.stack([s[0, 1:].abs().mean(0) for s in states]))
    return torch.stack(out)

def surprise(silent, text):                                    # how badly the model predicts the text
    hooks = [block.register_forward_hook(lambda m, i, o, k=k: (o[0] if isinstance(o, tuple) else o).__setitem__((..., silent[k]), 0))
             for k, block in enumerate(model.transformer.h)]
    ids = tokenizer(text, return_tensors="pt").input_ids
    loss = model(ids, labels=ids).loss.item()
    [h.remove() for h in hooks]
    return loss

with torch.no_grad():
    a, b = activity(sentences), activity(nonsense)
    score = (a.mean(0) - b.mean(0)) / (a.var(0) + b.var(0)).sqrt()        # answers to sentences more than to nonsense
    chosen = score >= score.flatten().topk(92).values.min()               # 1% of 9,216 units
    text = ("When the rain stopped, we went out for a walk in the park and met an old friend of my father. "
            "He told us about his new house near the sea. In the evening we had dinner together and talked about the past.")
    print("whole model                     ", round(surprise(torch.zeros_like(chosen), text), 2))
    print("without 92 language units       ", round(surprise(chosen, text), 2))
    others = []
    for seed in range(10):
        some = torch.zeros(chosen.numel(), dtype=torch.bool)
        some[torch.randperm(chosen.numel(), generator=torch.Generator().manual_seed(seed))[:92]] = True
        others.append(surprise(some.view_as(chosen), text))
    print("without 92 random units         ", round(sum(others) / 10, 2), "  from", round(min(others), 2), "to", round(max(others), 2))
```

<pre class="gl-out" markdown="0"><code>whole model                      2.67
without 92 language units        3.9
without 92 random units          2.74   from 2.68 to 2.96</code></pre>

Число показывает, насколько плохо модель предсказывает следующее слово, и чем оно меньше, тем лучше. У целой модели (*whole model*) это 2,67. Без 92 языковых элементов (*without 92 language units*), а это 1 % всех, число вырастает до 3,90. Без стольких же случайных (*without 92 random units*) оно меняется мало, в среднем 2,74, а в десяти пробах от 2,68 до 2,96. Значит, этот 1 % важен для модели намного больше, чем можно ждать по его размеру.

Один текст и одна модель доказывают немного, но АльХамисси с коллегами проверили так много моделей, и результат был похожим.

## Похож ли мозг на GPT

Числа изнутри языковых моделей неплохо предсказывают, как языковая сеть мозга ответит на предложение. В 2021 году Мартин Шримпф с коллегами сравнили 43 модели, и те, что лучше угадывали следующее слово, лучше предсказывали и мозг.

Из этого не следует, что мозг устроен как GPT. Предсказание держится в основном на том, о чём текст. В более поздних опытах слова в предложении перемешивали, и предсказание ухудшалось всего на 8–24 %. Да и учатся они по-разному. Крупнейшие нынешние модели читают в тысячи раз больше текста, чем человек слышит за всю жизнь.

Но речь и мышление у модели, как и у человека, стоит проверять по отдельности. Та, что гладко говорит, необязательно хорошо думает.
