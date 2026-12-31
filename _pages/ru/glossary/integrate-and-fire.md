---
layout: term
permalink: /ru/glossary/integrate-and-fire/
term: integrate-and-fire
title: Нейрон с утечкой
aka: Leaky integrate-and-fire, модель «интегрировать и сработать»
seo_title: Нейрон с утечкой, модель leaky integrate-and-fire
seo_description: "Модель leaky integrate-and-fire простыми словами. Уравнение, симуляция на Python и сравнение с живым нейроном человека, записанным в Институте Аллена."
answer: "Нейрон с утечкой — это простая модель живой нервной клетки, похожая на дырявое ведро. Ток наполняет его, как вода, часть воды утекает, а если она всё же доходит до черты, клетка даёт импульс и начинает сначала. Уровень воды здесь — электрическое напряжение клетки, а импульс — короткий разряд, которым она передаёт сигнал."
play:
  plain: Простая модель
  tired: Модель с усталостью
  current: Ток
  threshold: порог
  model: Импульсов за секунду у модели
  cell: У живого нейрона
  note: Ток, сопротивление и порог взяты у настоящей клетки из коры человека, её записали в Институте Аллена. На графике первые 400 миллисекунд. При токе в 50 пикоампер (пА) ведро вытекает так же быстро, как наполняется, и до порога напряжение не доходит.
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "Живой нейрон, эта модель и глубокая сеть, которая его заменяет"
sources:
  - "Lapicque, L. (1907). Recherches quantitatives sur l’excitation électrique des nerfs traitée comme une polarisation. *Journal de Physiologie et de Pathologie Générale*, 9, 620–635."
  - "Brunel, N., & van Rossum, M. C. W. (2007). [Lapicque’s 1907 paper: from frogs to integrate-and-fire](https://doi.org/10.1007/s00422-007-0190-0). *Biological Cybernetics*, 97, 337–339."
  - "Teeter, C., Iyer, R., Menon, V., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://doi.org/10.1038/s41467-017-02717-4). *Nature Communications*, 9, 709."
  - "Allen Institute for Brain Science. [Allen Cell Types Database, specimen 562381210](https://celltypes.brain-map.org/experiment/electrophysiology/562381210)."
near: [hebbian-learning, receptive-field, grid-cells, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-integrate-and-fire.png
og_image_alt: Нейрон с утечкой, модель leaky integrate-and-fire
last_modified_at: 2026-12-30
---

{% include glossary/integrate-and-fire.liquid %}

## Уравнение дырявого ведра

Чем полнее дырявое ведро, тем сильнее из него течёт. С клеткой так же: чем выше ток поднял напряжение, тем сильнее утечка тянет его обратно.

$$\tau \frac{du}{dt} = -(u - u_{\text{rest}}) + R\,I(t)$$

Слева скорость, с которой меняется напряжение $$u$$. Вверх его толкает ток $$I$$, умноженный на сопротивление клетки $$R$$, а скобка возвращает к напряжению покоя $$u_{\text{rest}}$$, это и есть утечка. Чем больше $$\tau$$, тем она медленнее. Наша модель списана с настоящей клетки из коры человека, у неё $$\tau$$ около 24 миллисекунд.

Импульс добавляют отдельным правилом. Как только напряжение доходит до порога, модель записывает импульс и сбрасывает напряжение вниз.

```python
R, TAU = 0.25, 24.05                          # GΩ and ms, measured in a human neuron
REST, THRESHOLD, RESET = -60.4, -45.4, -51.5  # mV

def spikes(current, adaptation=0, ms=1000, dt=0.1):
    u, w, count, last = REST, 0.0, 0, -9.0
    for step in range(int(ms / dt)):
        if step * dt - last >= 2:             # silent for 2 ms after a spike
            u += dt / TAU * (REST - u + R * (current - w))
        w -= dt / 200 * w
        if u >= THRESHOLD:
            u, w, count, last = RESET, w + adaptation, count + 1, step * dt
    return count

for current in (50, 70, 130, 210):            # pA
    print(f"{current} pA: {spikes(current)} spikes, tired {spikes(current, 36)}")
```

<pre class="gl-out" markdown="0"><code>50 pA: 0 spikes, tired 0
70 pA: 31 spikes, tired 4
130 pA: 109 spikes, tired 13
210 pA: 178 spikes, tired 25</code></pre>

В каждой строке сила тока и число импульсов за секунду. Ток в 50 пикоампер (пА) утекает раньше, чем клетка доберётся до порога, и импульсов нет. Последнее число (*tired*, «усталая») относится к модели, которая умеет уставать.

## Почему живой нейрон отвечает реже

При токе 210 пА клетка, с которой списана модель, даёт 24 импульса за секунду, а сама модель 178. Ей не хватает усталости. В живую клетку после каждого импульса входит кальций, он открывает в мембране, оболочке клетки, калиевые каналы, и они ещё какое-то время тянут напряжение вниз. Модель же забывает об импульсе сразу.

Хватает одной поправки. Каждый импульс добавляет встречный ток в 36 пА, который за 200 миллисекунд слабеет почти втрое. С такой усталостью модель даёт 25 импульсов, всего на один больше живой клетки.

## Чем нейрон с утечкой отличается от нейрона в нейросети

Имя у них общее, а отношения со временем разные.

| | Нейрон с утечкой | Нейрон нейросети |
|---|---|---|
| Что на выходе | импульсы, один за другим | одно число |
| Учитывает ли время | да, важно, когда пришёл сигнал | нет |
| Помнит ли прошлое | да, пока заряд не утечёт | нет |

## Кто придумал нейрон с утечкой

Луи Лапик в 1907 году, задолго до первых записей отдельных клеток. Он раздражал током нерв лягушки и заметил, что мембрана ведёт себя как конденсатор, который подтекает. Импульс и сброс к его уравнению добавили другие, через десятки лет.
