---
layout: term
permalink: /ru/glossary/neural-oscillations/
term: neural-oscillations
title: "Нейронные ритмы"
aka: "Neural oscillations, волны мозга, ритмы мозга"
seo_title: "Нейронные ритмы, что такое волны мозга и зачем они"
seo_description: "Нейронные ритмы, или волны мозга, возникают, когда множество клеток работает в такт. Альфа, тета, дельта и гамма, а на Python видно, чем помогает общий ритм."
answer: "Нейронные ритмы, или волны мозга, — это колебания электрической активности, которые возникают, когда множество нервных клеток вместе включаются и вместе замолкают. Записать их можно электродами на голове, а различают их по числу волн в секунду: дельта, тета, альфа, бета и гамма. Когда клетки работают в такт, их сигналы приходят вместе и слышны лучше. Полезны ли мозгу сами волны, ещё спорят."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "Как ритм мог бы связывать отдельные признаки в один предмет"
sources:
  - "Buzsáki, G., & Draguhn, A. (2004). [Neuronal oscillations in cortical networks](https://doi.org/10.1126/science.1099745). Science, 304(5679), 1926–1929."
  - "Fries, P. (2015). [Rhythms for Cognition: Communication through Coherence](https://doi.org/10.1016/j.neuron.2015.09.034). Neuron, 88(1), 220–235."
  - "Ngo, H. V., Martinetz, T., Born, J., & Mölle, M. (2013). [Auditory closed-loop stimulation of the sleep slow oscillation enhances memory](https://doi.org/10.1016/j.neuron.2013.03.006). Neuron, 78(3), 545–553."
  - "Ingendoh, R. M., Posny, E. S., & Heine, A. (2023). [Binaural beats to entrain the brain? A systematic review of the effects of binaural beat stimulation on brain oscillatory activity, and the implications for psychological research and intervention](https://doi.org/10.1371/journal.pone.0286023). PloS One, 18(5), e0286023."
near: [eeg, binding-problem, memory-consolidation, selective-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-neural-oscillations.png
og_image_alt: "Нейронные ритмы, что такое волны мозга и зачем они"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/neural-oscillations.liquid %}

## Откуда взялись альфа и бета

В 1924 году немецкий психиатр Ганс Бергер первым записал электричество человеческого мозга электродами на голове. Когда он об этом рассказал, ему сначала почти никто не поверил.

А проверить его может каждый, у кого есть такой прибор. Когда человек закрывает глаза и расслабляется, на затылке поднимаются чёткие волны, около десяти в секунду, а когда открывает, они исчезают. Бергер назвал их альфа-волнами, потому что они были первыми. Остальным ритмам тоже достались греческие буквы.

| Ритм | Волн в секунду | Когда он силён |
|---|---|---|
| дельта | 1–4 | глубокий сон |
| тета | 4–8 | дремота, запоминание, у крыс ещё и осмотр места |
| альфа | 8–13 | глаза закрыты, покой |
| бета | 13–30 | движение сдерживают, обычное бодрствование |
| гамма | больше 30 | работа небольших групп клеток |

О границах в таблице люди договорились, в самом мозге резких линий нет.

## Зачем кричать хором

Один сигнал едва ли возбудит клетку, нужно, чтобы почти одновременно пришло несколько десятков. Проверим, насколько здесь помогает ритм. Сто клеток посылают по одному импульсу, сначала вразнобой, в любой момент в пределах 25 миллисекунд, а потом все примерно в одно время.

```python
import numpy as np

rng = np.random.default_rng(0)
senders, window, needed = 100, 4, 25                # the receiver adds up what comes within 4 ms, and needs 25 pulses

def strongest(times):
    return max(((times >= t) & (times < t + window)).sum() for t in np.arange(-20, 45, 0.5))

scattered = [strongest(rng.uniform(0, 25, senders)) for _ in range(1000)]
together = [strongest(rng.normal(12, 3, senders)) for _ in range(1000)]
for name, peaks in (("each at its own time", scattered), ("in one rhythm", together)):
    print(f"{name:21s} at most {np.mean(peaks):4.1f} pulses at once, the receiver answers in {np.mean(np.array(peaks) >= needed):.0%} of cases")
```

<pre class="gl-out gl-told" markdown="0"><code>each at its own time  at most 23.2 pulses at once, the receiver answers in 24% of cases
in one rhythm         at most 51.9 pulses at once, the receiver answers in 100% of cases</code></pre>

В строках наибольшее число импульсов, пришедших сразу (*pulses at once*), и доля случаев, когда принимающая клетка ответила (*the receiver answers*). Всего импульсов поровну. Но когда каждый идёт в своё время (*each at its own time*), нужные 25 импульсов сразу набираются в 24 % случаев, а в одном ритме (*in one rhythm*) всегда. Значит, группа клеток может войти в ритм и добиться, чтобы её услышали, не потратив больше энергии. По одной из гипотез, так работает [внимание](/glossary/selective-attention/). Клетки, которые отвечают за важное, начинают работать слаженнее.

## Нужны ли мозгу сами волны

Об этом давно спорят. Стадион тоже гудит, но люди пришли туда не ради гула. Может быть, и волны просто сопровождают работу клеток?

Есть доводы за то, что они полезны. Во сне медленные волны идут вместе с повтором воспоминаний, и если усилить их тихими щелчками в такт, утром люди лучше помнят пары слов. А вот мысль, что гамма-волны [связывают цвет и форму в один предмет](/glossary/binding-problem/), не доказана.

## Помогают ли наушники с «альфа-волнами»

Такие наушники и приложения с бинауральными звуками, в каждом ухе чуть разными, обещают сосредоточенность и покой. Некоторые исследования нашли пользу, но они небольшие и противоречат друг другу, а обзор 2023 года не смог подтвердить даже того, что эти звуки надёжно меняют волны мозга.

Да и причина здесь, похоже, перепутана со следствием. Альфа-волны появляются, когда мы спокойны, но отсюда не следует, что, создав волны, мы создадим покой.
