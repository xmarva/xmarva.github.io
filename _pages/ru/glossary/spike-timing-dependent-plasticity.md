---
layout: term
permalink: /ru/glossary/spike-timing-dependent-plasticity/
term: spike-timing-dependent-plasticity
title: "Пластичность, зависящая от времени импульсов"
aka: "Spike-timing-dependent plasticity, STDP"
seo_title: "STDP, когда миллисекунды решают, чему учится синапс"
seo_description: "При STDP контакт усиливается, если его сигнал пришёл прямо перед ответом клетки, и слабеет, если после. На Python видно, как клетка учится предсказывать."
answer: "Пластичность, зависящая от времени импульсов (коротко STDP), — это правило, по которому меняется сила контакта между двумя нервными клетками. Если сигнал пришёл за несколько миллисекунд до ответа принимающей клетки, контакт усиливается, а если сразу после, слабеет. В итоге сильнее всего на клетку действуют сигналы, которые приходят первыми и предупреждают о событии."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Как один нейрон учится на порядке сигналов"
sources:
  - "Bi, G. Q., & Poo, M. M. (1998). [Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type](https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998). Journal of Neuroscience, 18(24), 10464–10472."
  - "Markram, H., Lübke, J., Frotscher, M., & Sakmann, B. (1997). [Regulation of synaptic efficacy by coincidence of postsynaptic APs and EPSPs](https://doi.org/10.1126/science.275.5297.213). Science, 275(5297), 213–215."
  - "Song, S., Miller, K. D., & Abbott, L. F. (2000). [Competitive Hebbian learning through spike-timing-dependent synaptic plasticity](https://doi.org/10.1038/78829). Nature Neuroscience, 3(9), 919–926."
near: [hebbian-learning, long-term-potentiation, integrate-and-fire, classical-conditioning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-spike-timing-dependent-plasticity.png
og_image_alt: "STDP, когда миллисекунды решают, чему учится синапс"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/spike-timing-dependent-plasticity.liquid %}

## Причина не приходит после следствия

Раздался щелчок, и сразу зажёгся свет. Скорее всего, это выключатель. А щелчок, который слышен уже при свете, причиной быть не может.

[Синапс](/glossary/synapse/), то есть контакт между двумя нервными клетками, рассуждает похоже, только его «сразу» гораздо короче. В 1998 году Го-цян Би и Му-мин Пу вырастили в чашке нервные клетки крысы и заставляли две связанные клетки срабатывать одну за другой с точной задержкой, шестьдесят раз подряд.

Если первая клетка опережала вторую не больше чем на 20 миллисекунд, контакт между ними усиливался. Если на столько же запаздывала, контакт слабел, а при большем промежутке ничего не менялось.

## Как клетка учится отвечать раньше

Пусть у клетки двадцать таких контактов, и сигналы приходят по одному каждые две миллисекунды, всегда в одном порядке. Клетка складывает их и отвечает, когда набралось достаточно. Эту череду сигналов повторяют шестьдесят раз, и после каждого раза все контакты меняются по правилу.

```python
import math

arrive = [2 * i for i in range(20)]                 # 20 inputs, one every 2 ms
strength = [1.0] * 20
threshold = 10

def fires(strength):
    total = 0
    for t, s in zip(arrive, strength):
        total += s
        if total >= threshold:
            return t

for repeat in range(61):
    spike = fires(strength)
    if repeat in (0, 10, 20, 40, 60):
        print(f"repeat {repeat:2d}: the cell answers after {spike:2d} ms")
    for i, t in enumerate(arrive):
        gap = spike - t
        if gap >= 0:                                # came before the answer: stronger
            strength[i] += 0.05 * math.exp(-gap / 20)
        else:                                       # came too late: weaker
            strength[i] -= 0.05 * math.exp(gap / 20)
        strength[i] = min(max(strength[i], 0), 2)
```

<pre class="gl-out" markdown="0"><code>repeat  0: the cell answers after 18 ms
repeat 10: the cell answers after 14 ms
repeat 20: the cell answers after 12 ms
repeat 40: the cell answers after  8 ms
repeat 60: the cell answers after  8 ms</code></pre>

В строках номер повтора (*repeat*) и время, через которое клетка отвечает (*the cell answers after … ms*). Сначала ей нужны 18 миллисекунд, за них приходит половина сигналов. После сорока повторов хватает 8. Ранние сигналы каждый раз оказываются перед ответом, их контакты крепнут, и нужная сумма набирается быстрее. Дальше ответ не сдвигается, потому что сила контактов в программе ограничена.

Так клетка научилась узнавать событие по первым признакам.

## Где важен порядок сигналов

**Знакомый путь.** Крыса каждый день бежит одной дорогой, и [клетки](/glossary/place-cells/), отвечающие за следующее место, начинают включаться чуть раньше, чем она туда попадёт.

**Слух.** Сипуха находит мышь в темноте по тому, в какое ухо звук пришёл раньше. Разница там в миллионные доли секунды, и связи должны быть настроены очень точно. В 1996 году Вульфрам Герстнер с коллегами показали на модели, что такую точность может дать похожее правило.

**Чипы.** Обычную нейросеть учат по общему сигналу об ошибке, а здесь контакту достаточно следить за двумя клетками, которые он соединяет. Это удобно для чипов, которые работают с импульсами, например для Loihi от Intel.

## Что пока неясно

В чашке всё выглядит аккуратно, а в живом мозге клетки срабатывают плотными и неровными сериями, и простое правило часто не работает без добавок. Исход зависит ещё от частоты импульсов, от места на [дендрите](/glossary/dendrite/), то есть на принимающей ветке клетки, и от веществ вроде [дофамина](/glossary/dopamine/). Поэтому сегодня STDP считают одной из составных частей обучения.
