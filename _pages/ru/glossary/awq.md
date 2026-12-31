---
layout: term
permalink: /ru/glossary/awq/
term: awq
title: "AWQ"
aka: "Activation-aware weight quantization, квантование с учётом активаций"
seo_title: "AWQ, как сжать модель и сберечь её главные веса"
seo_description: "AWQ сжимает языковую модель до 4 бит и бережёт те немногие веса, от которых ответ зависит сильнее всего. Как их находят, с проверкой на GPT-2 и кодом."
answer: "AWQ — это способ сжать готовую языковую модель примерно до четырёх бит на вес, то есть на каждое выученное число. Около одного процента весов влияет на ответы намного сильнее остальных, и AWQ бережёт их от грубого округления. Поэтому качество почти не падает. Узнают такие веса по входам, числам, на которые их умножают: у важных весов входы намного больше."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Что дают четыре бита на вес, когда модель работает"
sources:
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [gptq, quantization, gguf, nvfp4]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-awq.png
og_image_alt: "AWQ, как сжать модель и сберечь её главные веса"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/awq.liquid %}

## Какие веса важны

Два веса округлили, и каждый ошибся на 0,1. У первого вход равен 0,2, и сумма, которую считает сеть, собьётся на 0,02. У второго вход 50, и сумма собьётся уже на 5. Сеть умножает входы на веса и складывает произведения, поэтому вред зависит от величины входа так же, как от ошибки веса.

В языковых моделях несколько входов постоянно бывают во много раз больше остальных, каким бы ни был текст. Их веса и нужно беречь. Входы называют ещё активациями, отсюда полное название способа, *activation-aware weight quantization*, «квантование весов с учётом активаций».

## Сколько вреда убирает один процент

Проверим это на GPT-2, небольшой языковой модели 2019 года. Обычно AWQ оставляет четыре бита, но мы округлим все веса до трёх, чтобы вред был хорошо виден. Измерим его [перплексией](/glossary/perplexity/). Она показывает, между сколькими одинаково вероятными словами модель колеблется, и чем она меньше, тем лучше.

Потом позволим одному проценту входов каждого слоя сохранить точные веса. Этот процент выберем тремя способами, наугад, по величине весов и по величине входов.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

def rounded(w, bits=3, group=128):      # every 128 weights share one scale
    parts = w.reshape(-1, group)
    scale = parts.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return ((parts / scale).round() * scale).reshape(w.shape)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ids = tokenizer("\n".join(topics.values())[:24000], return_tensors="pt").input_ids[0, :5000].view(10, 500)
look, check = ids[:4], ids[4:]

layers = [m for name, m in gpt2.named_modules() if name.endswith(("c_attn", "c_proj", "c_fc"))]
size = {}                               # the average size of each input of a layer
hooks = [m.register_forward_hook(lambda m, i, o: size.__setitem__(m, i[0].abs().mean((0, 1)))) for m in layers]
with torch.no_grad():
    gpt2(look)
for hook in hooks:
    hook.remove()
first = {m: m.weight.detach().clone() for m in layers}    # inputs in rows, outputs in columns

def perplexity(choose):
    with torch.no_grad():
        for m in layers:
            w = first[m]
            packed = rounded(w.T).T.contiguous()
            keep = choose(m, w)         # these inputs keep their exact weights
            packed[keep] = w[keep]
            m.weight.copy_(packed)
        return gpt2(check, labels=check).loss.exp().item()

torch.manual_seed(0)
one = lambda w: max(1, len(w) // 100)   # one percent of the inputs
print("nothing kept          ", round(perplexity(lambda m, w: []), 1))
print("1% kept at random     ", round(perplexity(lambda m, w: torch.randperm(len(w))[:one(w)]), 1))
print("1% with largest weight", round(perplexity(lambda m, w: w.abs().mean(1).topk(one(w)).indices), 1))
print("1% with largest input ", round(perplexity(lambda m, w: size[m].topk(one(w)).indices), 1))
with torch.no_grad():
    for m in layers:
        m.weight.copy_(first[m])
    print("no rounding at all    ", round(gpt2(check, labels=check).loss.exp().item(), 1))
```

<pre class="gl-out" markdown="0"><code>nothing kept           127.3
1% kept at random      124.1
1% with largest weight 113.7
1% with largest input  82.5
no rounding at all     30.9</code></pre>

Без округления (*no rounding at all*) перплексия 30,9, а после него (*nothing kept*, «ничего не сохранили») 127,3. Один процент точных весов, выбранный наугад (*at random*), мало что меняет. Если выбрать входы с самыми большими весами (*with largest weight*), становится немного лучше, 113,7.

А если взять самые большие входы (*with largest input*), выходит 82,5. Почти половина вреда исчезла, хотя 99 % весов такие же грубые, как раньше.

## Как округлить важные веса точнее

Хранить один процент весов в другом формате неудобно, потому что видеокарта быстро работает только с однородными таблицами. Поэтому AWQ идёт на уловку.

Вес можно увеличить вдвое, а его вход вдвое уменьшить, и произведение не изменится, $$w \cdot x = (2w) \cdot (x/2)$$. Зато изменится ошибка. Веса округляют группами, и шаг, то есть расстояние между соседними допустимыми значениями, зависит от самого большого веса в группе. Наш вес обычно не самый большой, поэтому шаг почти не меняется, а по сравнению с выросшим вдвое весом он теперь вдвое мельче.

Для каждого важного входа AWQ подбирает подходящий множитель, увеличивает его веса, а потом округляет всё обычным способом. Чтобы узнать, какие входы большие, достаточно пропустить через модель около сотни обычных текстов.

## Чем AWQ отличается от GPTQ

Оба способа [квантования](/glossary/quantization/) сжимают готовую модель, не требуют обучения и при четырёх битах дают похожее качество. С ошибкой они справляются по-разному.

| | [GPTQ](/glossary/gptq/) | AWQ |
|---|---|---|
| Идея | оставшиеся веса возмещают ошибку | важные веса округляют точнее |
| Что нужно знать | как все входы связаны между собой | насколько велик каждый вход |
| Зависимость от текстов, на которых настраивали | сильнее | слабее |

AWQ опубликовали в 2023 году Цзи Линь с коллегами из лаборатории Сун Ханя в MIT. Сжатые так модели узнают по слову AWQ в названии. Запускают их там же, где модели GPTQ, на видеокарте в программе [vLLM](/glossary/vllm/) или библиотеке Transformers, а для ноутбука больше подходит [GGUF](/glossary/gguf/).
