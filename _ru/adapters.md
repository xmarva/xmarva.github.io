---
layout: post
lang: ru
permalink: /ru/blog/2025/adapters/
title: "Адаптеры, LoRA и другие способы сэкономить на дообучении"
date: 2025-04-17 10:00:00
last_updated: 2026-11-02
description: "Как научить готовый трансформер новому делу, обучая доли процента его весов. Адаптеры, LoRA, BitFit, (IA)³ и Compacter на PyTorch, все на одной задаче"
tags: [machine-learning, transformers, peft, lora, adapters, fine-tuning]
categories: machine-learning
featured: false
thumbnail: /assets/posts/adapters/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/adapters/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Чтобы научить предобученный трансформер новому делу, менять в нём нужно совсем немного. На этом и держится экономное дообучение (parameter-efficient fine-tuning, PEFT): старые веса заморожены, а задачу осваивает горстка параметров, добавленных к модели или отобранных из тех, что в ней уже были.

Я сравнила способы на SST-2, где bert-base учится отличать похвалу фильму от разноса. LoRA и адаптеры уступили полному дообучению примерно полпункта, а BitFit, Compacter и (IA)³, которые обучают меньше десятой доли процента весов, — один-два пункта.

Памяти в пике каждому способу понадобилось на треть, а то и почти вдвое меньше. Любопытнее всех повела себя LoRA. Поправка, которую вносит в веса полное дообучение, вовсе не низкого ранга, но LoRA довольствуется рангом 8, и задаче этого, как выяснилось, хватает.

<div class="stats">
<div class="stat"><span class="stat-value">0,27 %</span><span class="stat-label">параметров bert-base обучает LoRA, уступая полному дообучению полпункта</span></div>
<div class="stat"><span class="stat-value">16</span><span class="stat-label">байт памяти уходит на каждый параметр, если обучать все веса с Adam в смешанной точности</span></div>
<div class="stat"><span class="stat-value">193</span><span class="stat-label">направления вмещают 90 % поправки от полного дообучения (медиана), а случайному шуму нужно 392</span></div>
</div>
</aside>

Дообучить модель из 355 миллионов параметров, подобрав около 200 чисел, — экономия на грани нахальства. В 2020 году Армен Агаджанян, Люк Зеттлмойер и Сонал Гупта проделали это с RoBERTa-Large. В пространстве всех её параметров они наугад выбрали подпространство в 200 измерений, запретили оптимизатору из него выходить и на MRPC, где надо узнать одну и ту же мысль в двух пересказах, получили 90 % того, что даёт полное дообучение<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Aghajanyan, A., Zettlemoyer, L., &amp; Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. ACL-IJCNLP.">1</a>]</sup>.

Моделям покрупнее хватало подпространства ещё теснее. А через два с лишним года Тим Деттмерс с коллегами взяли модель на 65 миллиардов параметров, одну видеокарту с 48 ГБ памяти и 24 часа времени. Вышел чат-бот, которого GPT-4, назначенная судьёй, оценила в 99,3 % от ChatGPT. Сами авторы, впрочем, предупреждают, что погрешность у таких бенчмарков велика<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>.

Обе истории об одном: чтобы приспособить предобученную модель к задаче, менять её почти не приходится. То, что она знала, большей частью остаётся на месте, а перемену, от которой зависит дело, можно записать крошечным числом параметров. (Если забылось, как устроен сам трансформер, его собирает по частям курс [«Трансформеры с нуля до продакшена»](/teaching/transformers-from-scratch/).)

Из этого наблюдения выросло целое семейство способов, *экономное дообучение* (parameter-efficient fine-tuning, PEFT). Главные из них я разберу по очереди: что каждый пристраивает к трансформеру и как записать это в несколько строк на PyTorch. А потом устрою им очную ставку, с одной задачей и одинаковыми условиями для всех.

## Во что обходится полное дообучение
{: id="what-full-fine-tuning-costs"}

С полным дообучением, при котором меняются все веса подряд, сравнивают остальные способы. Платить за него приходится дважды, сначала памятью видеокарты, потом местом на диске.

Память нужна, пока модель учится. Если обучать в смешанной точности с оптимизатором Adam, каждый параметр занимает 16 байт: 2 уходят на сам вес в 16 битах, 2 на его градиент, а ещё 12 забирает оптимизатор, который держит при себе 32-битный оригинал веса и два скользящих средних<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Rajbhandari, S., Rasley, J., Ruwase, O., &amp; He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. SC20.">3</a>]</sup>. У модели на 8 миллиардов параметров набегает 128 ГБ, и это пока без единой активации, как называют промежуточные результаты слоёв:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/memory-light.png" width="760" alt="Полное дообучение Llama 3.1 8B требует около 128 ГБ памяти, а QLoRA укладывается примерно в 4,8 ГБ. Активации не учтены. При полном дообучении с Adam три четверти памяти занимает состояние оптимизатора; LoRA на базовой модели в 16 битах нужно около 17 ГБ, и почти всё это сами веса" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/memory-dark.png" width="760" alt="Полное дообучение Llama 3.1 8B требует около 128 ГБ памяти, а QLoRA укладывается примерно в 4,8 ГБ. Активации не учтены. При полном дообучении с Adam три четверти памяти занимает состояние оптимизатора; LoRA на базовой модели в 16 битах нужно около 17 ГБ, и почти всё это сами веса" loading="lazy">

Стоит заморозить базовую модель и обучать вместо неё несколько миллионов добавочных параметров, как градиенты и состояние оптимизатора съёживаются почти до нуля, и в памяти остаются, по сути, одни веса. А если и веса хранить в 4 битах, как делает QLoRA, для обучения модели на 8B хватит нескольких гигабайт.

С местом на диске история похожая. Каждая полностью дообученная версия повторяет модель целиком, и сотня задач означает сотню копий. С PEFT на ту же сотню хватит одной базовой модели и ста маленьких файлов, часто по нескольку мегабайт каждый. Их можно загружать, подменять один другим и сочетать как угодно.

## Один рецепт на всех
{: id="one-idea-many-places-to-put-it"}

Как бы ни отличались способы, о которых пойдёт речь, начинают они одинаково. Предобученные веса заморозить. Добавить к ним или выбрать среди них небольшой набор параметров.

Дальше обучают только этот набор, а заодно и голову, то есть последние слои, приделанные под саму задачу, если они есть. Цзюньсянь Хэ с коллегами показали, что родство ещё теснее: большинство способов PEFT записывается как одно и то же действие над скрытым состоянием модели<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., &amp; Neubig, G. (2022). Towards a unified view of parameter-efficient transfer learning. ICLR.">4</a>]</sup>:

$$
h \leftarrow h + \Delta h ,
$$

где $$h$$ — какое-нибудь внутреннее представление модели, а $$\Delta h$$ — небольшая поправка, которую вычисляют новые параметры. Так выглядит простейший случай. LoRA вдобавок умножает $$\Delta h$$ на постоянную, а настройка префикса, до которой мы ещё дойдём, в этой записи смешивает $$h$$ и $$\Delta h$$ через вентиль, $$(1-\lambda) h + \lambda \Delta h$$.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Вся разница между способами сводится к трём вопросам: *куда* прибавлять $$\Delta h$$, *из чего* её вычислять и *как* устроена функция, которая этим занята. Держите их в уме, дальше каждый способ ответит на них по-своему.
</div>

Владислав Лялин с коллегами в своём обзоре раскладывают способы по семействам. Одни добавляют новые параметры, другие отбирают часть имеющихся, третьи иначе записывают саму поправку к весам<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Lialin, V., Deshpande, V., Yao, X., &amp; Rumshisky, A. (2023). Scaling down to scale up: a guide to parameter-efficient fine-tuning. arXiv:2303.15647.">5</a>]</sup>:

<img class="tfs-output" src="/assets/posts/adapters/ru/taxonomy.png" width="760" alt="Семейства способов экономного дообучения, как их видят Лялин с коллегами. Одни способы добавляют параметры (адаптеры, мягкие промпты, (IA)³, Ladder-Side Tuning), другие отбирают имеющиеся (BitFit, Attention Tuning, Diff-Pruning и прочие разреженные), третьи иначе записывают поправку (LoRA с её вариантами, KronA, Intrinsic-SAID). На пересечениях стоят гибриды, например Compacter, MAM Adapter и UniPELT" loading="lazy">

<p class="tfs-caption">Рисунок 2 из работы <a href="https://arxiv.org/abs/2303.15647">Lialin, Deshpande, Yao, Rumshisky, «Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning»</a> (версия 2, 2024), названия семейств переведены.</p>

Чтобы никому не дать форы, я написала каждый способ на чистом PyTorch, небольшими модулями, которые пристёгиваются к предобученной `bert-base-uncased`, и учила всех одному и тому же. Задача называется SST-2: по фразе из кинорецензии надо решить, хвалят фильм или ругают<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.">6</a>]</sup>.

Каждому достались одни и те же 10 000 обучающих предложений, три эпохи и три запуска с разными зёрнами генератора случайных чисел. Скорость обучения я брала из диапазона, указанного в статье о самом способе. Кроме того, каждый обучает поверх BERT классификационную голову, а в ней около 592 тысяч параметров, вдвое больше, чем добавит LoRA.

Код в статье ровно тот, что работал в опыте, а считала всё видеокарта T4 на Kaggle ([experiment.py](https://github.com/mlsamurai/articles/tree/main/adapters/experiment.py)).

## Адаптеры
{: id="adapters"}

Самый старый способ PEFT для трансформеров, *адаптер* Нила Хоулсби с коллегами, до сих пор остаётся одним из самых надёжных<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Houlsby, N., et al. (2019). Parameter-efficient transfer learning for NLP. ICML.">7</a>]</sup>. В каждый слой вживляют маленькую сеть и обучают только её, а остальное не трогают.

Посередине эта сеть сужается, за что её и прозвали бутылочным горлышком (bottleneck). Скрытое состояние из $$d$$ чисел она сжимает до $$b \ll d$$, пропускает через нелинейность, разворачивает обратно и прибавляет ко входу:

$$
\text{Adapter}(h) = h + W_{\text{up}} \, \sigma\!\left(W_{\text{down}} h + b_{\text{down}}\right) + b_{\text{up}} ,
$$

где матрица $$W_{\text{down}}$$ размером $$b \times d$$ сжимает, а $$W_{\text{up}}$$ размером $$d \times b$$ разворачивает. У bert-base $$d = 768$$, и при $$b = 64$$ в одном адаптере 99 136 параметров.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/bottleneck-light.png" width="760" alt="Адаптер сжимает 768 чисел до 64 и разворачивает обратно. Между двумя матрицами стоит GELU, вторая матрица начинается с нуля, а само скрытое состояние h идёт в обход и складывается с поправкой на выходе" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/bottleneck-dark.png" width="760" alt="Адаптер сжимает 768 чисел до 64 и разворачивает обратно. Между двумя матрицами стоит GELU, вторая матрица начинается с нуля, а само скрытое состояние h идёт в обход и складывается с поправкой на выходе" loading="lazy">

Держится эта конструкция на двух тонкостях. Первая — обходная связь (skip connection): адаптер вычисляет только *поправку*, а само $$h$$ проходит мимо него нетронутым. Вторая — начальные значения весов.

Пусть $$W_{\text{up}}$$ начинается с нулей. Тогда адаптер возвращает ровно $$h$$, модель на первом шаге считает в точности то же, что считала до нашего вмешательства, и оптимизатор отправляется в путь из этой точки.

Поэтому Хоулсби с соавторами начинают почти с тождественной функции, то есть такой, которая возвращает свой вход без изменений, и предупреждают: «Если начальные значения слишком далеки от неё, модель может так и не обучиться». Возьмите вместо этого случайные веса, и выход каждого слоя исказится раньше, чем начнётся обучение.

```python
class Adapter(nn.Module):
    def __init__(self, d, bottleneck):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)  # the adapter adds nothing until training moves it
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(F.gelu(self.down(h)))
```

Остаётся выбрать место. Хоулсби с соавторами ставят в каждый слой по два адаптера: один после проекции, которой завершается многоголовое внимание, другой после полносвязного блока. Оба срабатывают раньше, чем результат сложится с остаточной связью и пройдёт нормализацию слоя.

В BERT из библиотеки Hugging Face эти проекции зовутся `attention.output.dense` и `output.dense`. Аккуратнее всего подменить каждую парой, в которой сначала идёт она сама, а за ней адаптер:

```python
def add_adapters(model, bottleneck=64):
    for layer in model.bert.encoder.layer:
        # after attention and after the feed-forward block, before the residual and the layer norm
        for sub in (layer.attention.output, layer.output):
            sub.dense = nn.Sequential(sub.dense, Adapter(sub.dense.out_features, bottleneck))
```

Больше в модели ничего не меняется. Сложение с остаточной связью и нормализация по-прежнему идут следом за `dense`, только получают теперь то, что вышло из адаптера.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-sequential-light.png" width="760" alt="Два последовательных адаптера в слое BERT. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель выходит 2 379 264 параметра" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-sequential-dark.png" width="760" alt="Два последовательных адаптера в слое BERT. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель выходит 2 379 264 параметра" loading="lazy">

Кроме адаптеров, Хоулсби с соавторами обучали ещё и нормализации слоёв. На наборе тестов GLUE они отстали от полного дообучения не больше чем на 0,4 %, добавив на каждую задачу «всего 3,6 % параметров».

Позже Йонас Пфайффер с коллегами выяснили, что половину новых адаптеров можно сэкономить: одного на слой, после полносвязного блока, хватает для того же качества<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., &amp; Gurevych, I. (2021). AdapterFusion: non-destructive task composition for transfer learning. EACL.">8</a>]</sup>. Библиотеки долго так и различали эти две схемы по фамилиям, «Houlsby» и «Pfeiffer».

### Параллельные адаптеры
{: id="parallel-adapters"}

Последовательный адаптер стоит посреди дороги, и скрытому состоянию каждого токена его не миновать. Цзюньсянь Хэ с соавторами передвинули его на обочину. *Параллельный адаптер* читает тот же вход, что и полносвязный блок, а свой результат, умноженный на постоянную $$s$$, прибавляет к выходу блока:

$$
y = \text{FFN}(x) + s \cdot W_{\text{up}} \, \sigma(W_{\text{down}} x) .
$$

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-parallel-light.png" width="760" alt="Параллельный адаптер в слое BERT. Он получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-parallel-dark.png" width="760" alt="Параллельный адаптер в слое BERT. Он получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">

В коде ради этого придётся переписать выходной модуль BERT, благо ему достаются и скрытое состояние полносвязного блока, и вход этого блока `x`:

```python
class ParallelFeedForward(nn.Module):
    def __init__(self, output, bottleneck, scale=4.0):
        super().__init__()
        self.output = output  # BERT's: dense, dropout, LayerNorm(h + x)
        d = output.dense.out_features
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.scale = scale

    def forward(self, intermediate, x):
        h = self.output.dropout(self.output.dense(intermediate))
        h = h + self.scale * self.up(F.gelu(self.down(x)))
        return self.output.LayerNorm(h + x)
```

Теперь ни один из двух путей не ждёт другого, и если железо умеет считать их одновременно, адаптер отнимает меньше лишнего времени. Точность от перестановки не страдает: у Хэ с соавторами параллельный вариант не уступал последовательному, и заметнее всего это было у полносвязного блока.

Множитель $$s$$ подбирают, как всякий гиперпараметр. Авторы, обучая модель пересказывать тексты, остановились на $$s = 4$$, в AdapterHub по умолчанию стоит тоже 4, и мы спорить не станем.

## LoRA
{: id="lora"}

Любой адаптер добавляет модели работы, и после обучения эта работа никуда не девается. *LoRA* (low-rank adaptation, низкоранговая адаптация) умеет замести следы: лишних вычислений от неё не остаётся<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. ICLR 2022.">9</a>]</sup>. Линейной алгебре, на которой она стоит, посвящена [отдельная статья](/blog/2024/lora-algorithm-for-llms/), а здесь речь о том, что LoRA делает внутри трансформера.

Начинается всё с предположения. Дообучение превращает матрицу весов $$W$$ в $$W + \Delta W$$, и LoRA полагает, что ранг у поправки $$\Delta W$$ низкий, а значит, её можно получить, умножив высокую узкую матрицу на низкую широкую:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A ,
$$

где $$W$$ размером $$d_{\text{out}} \times d_{\text{in}}$$ заморожена, у $$B$$ размер $$d_{\text{out}} \times r$$, у $$A$$ размер $$r \times d_{\text{in}}$$, а ранг $$r$$ невелик, скажем, 8. Постоянная $$\alpha / r$$ задаёт масштаб поправки, чтобы при смене $$r$$ не подбирать заново скорость обучения.

Матрица ранга $$r$$ сначала загоняет любой вход в подпространство из $$r$$ измерений ($$A x$$), а потом выпускает обратно (умножением на $$B$$). Проще говоря, с LoRA дообучение может менять отклик слоя только вдоль горстки направлений. Зато и обходится это дешевле: полная поправка к проекции $$768 \times 768$$ состоит из 589 824 чисел, а поправка ранга 8 из 12 288:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/lora-shapes-light.png" width="760" alt="Поправка LoRA размером с саму матрицу получена из двух узких полосок. Замороженная W, одна из проекций bert-base, состоит из 768×768, то есть из 589 824 чисел. ΔW = B A точно такая же, но это произведение матрицы B размером 768×8 и матрицы A размером 8×768, и обучать в них надо 12 288 чисел. Для наглядности полоски нарисованы вчетверо толще" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/lora-shapes-dark.png" width="760" alt="Поправка LoRA размером с саму матрицу получена из двух узких полосок. Замороженная W, одна из проекций bert-base, состоит из 768×768, то есть из 589 824 чисел. ΔW = B A точно такая же, но это произведение матрицы B размером 768×8 и матрицы A размером 8×768, и обучать в них надо 12 288 чисел. Для наглядности полоски нарисованы вчетверо толще" loading="lazy">

Начинает LoRA так же безобидно, как адаптеры: $$A$$ заполнена случайными числами, $$B$$ нулями, поэтому $$BA = 0$$, и модель стартует ровно оттуда, где остановилось предобучение. В статье числа для $$A$$ берут из нормального распределения, а эталонный код Microsoft и библиотека `peft` от Hugging Face — из равномерного, по Каймину Хэ (Kaiming uniform). Так же поступает и код ниже.

```python
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if not self.merged:
            y = y + (x @ self.A.T @ self.B.T) * self.scale
        return y

    @torch.no_grad()
    def merge(self):
        self.base.weight += self.scale * self.B @ self.A
        self.merged = True
```

В `forward` важен порядок действий: сначала `x @ A.T`, потом `@ B.T`. Вход сжимается до $$r$$ чисел и только затем разворачивается обратно, поэтому вся добавочная работа сводится к двум умножениям на узкие матрицы, а с полной, $$d \times d$$, возиться не приходится.

В исходной статье LoRA ставили на проекции запросов и значений во внимании. Последуем примеру авторов:

```python
def add_lora(model, r=8, alpha=16, targets=("query", "value")):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        for name in targets:
            setattr(attention, name, LoRALinear(getattr(attention, name), r, alpha))
```

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-lora-light.png" width="760" alt="LoRA на проекциях запросов и значений в слое BERT. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-lora-dark.png" width="760" alt="LoRA на проекциях запросов и значений в слое BERT. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">

Лучшее, что есть в LoRA, уместилось в методе `merge`. После обучения $$\frac{\alpha}{r} BA$$ — обыкновенная матрица того же размера, что и $$W$$. Прибавьте её к $$W$$ один раз, и модель снова станет обычной, без лишних слоёв и без лишней задержки.

В моём опыте после такого слияния выходы классификатора сдвинулись самое большее на $$2{,}1 \times 10^{-6}$$, а это погрешность округления в 32-битной арифметике.

Эдвард Ху с соавторами пишут, что у GPT-3 175B LoRA сократила число обучаемых параметров в 10 000 раз, а память видеокарт при обучении в 3 раза, с 1,2 ТБ до 350 ГБ. Чекпойнт одной задачи усох и вовсе с 350 ГБ до 35 МБ.

### Так ли низок ранг поправки?
{: id="is-the-update-really-low-rank"}

Предположение LoRA нетрудно проверить. Я дообучила BERT целиком, взяла изменение каждой матрицы запросов и значений, $$\Delta W = W_{\text{после}} - W_{\text{до}}$$, и нашла его сингулярные числа, то есть силу, с какой оно действует вдоль каждого из своих независимых направлений. Чем большую долю $$\|\Delta W\|^2$$ удерживают первые $$k$$ направлений, тем лучше поправку приближает матрица ранга $$k$$:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/spectrum-light.png" width="760" alt="Первые 8 сингулярных направлений удерживают 37 % поправки (медиана), а у случайной матрицы 4 %. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения; тонкими линиями показаны отдельные матрицы, жирной медиана, пунктиром случайная матрица того же размера" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/spectrum-dark.png" width="760" alt="Первые 8 сингулярных направлений удерживают 37 % поправки (медиана), а у случайной матрицы 4 %. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения; тонкими линиями показаны отдельные матрицы, жирной медиана, пунктиром случайная матрица того же размера" loading="lazy">

Случайной поправку не назовёшь: на первые 8 направлений приходится 37 % её величины (медиана), а у случайной матрицы того же размера всего 4 %. Но и до низкоранговой ей далеко. Чтобы удержать 90 %, нужны 193 направления (тоже медиана, у отдельных матриц бывает от 28 до 228); случайному шуму, правда, понадобилось бы 392.

То же самое, только в куда большем масштабе, увидели Дэн Бидерман с соавторами: когда Llama-2-7B дообучали целиком, ранг изменений оказывался в 10–100 раз выше тех рангов, с какими LoRA применяют на практике.

<p class="takeaway" markdown="1">Полное дообучение размазывает поправку по множеству направлений, а LoRA справляется и без этого: задаче хватает изменения ранга 8. Насколько близко такая поправка подходит к полной, покажет опыт ниже.</p>

### QLoRA
{: id="qlora"}

QLoRA держит обучаемые матрицы LoRA в 16 битах, а замороженную базовую модель ужимает до 4<sup class="cite">[<a href="#ref-2" id="cite-10" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>. Такое огрубление называют квантованием, и в прямой проход оно вносит ошибку. До оптимизатора ошибка не добирается, потому что базовые веса только читают и никогда не обновляют.

Чтобы это заработало, понадобились три находки. *NF4* хранит вес в 4 битах и расставляет уровни по квантилям нормального распределения, под стать обученным весам. *Двойное квантование* ужимает заодно и масштабные множители, что экономит ещё около 0,37 бита на параметр. *Страничные оптимизаторы* (paged optimizers) страхуют от внезапных всплесков: когда видеокарте вот-вот не хватит памяти, состояние оптимизатора переезжает через единую память NVIDIA в память процессора.

Заодно авторы обнаружили, что догнать полное дообучение LoRA может, только если поставить её на все линейные слои в блоках трансформера. Ранг $$r$$ при этом мало что решал.

## (IA)³ обходится умножением
{: id="ia-rescaling-instead-of-adding"}

Самое скромное вмешательство, которое ещё способно изменить поведение модели, — это умножение. Название (IA)³ сложено из первых букв «Infused Adapter by Inhibiting and Amplifying Inner Activations». IA там встречается трижды, отсюда и куб, а по-русски это адаптер, который приглушает и усиливает внутренние активации. Для каждого слоя он выучивает три вектора и поэлементно умножает на них ключи, значения и скрытые активации полносвязного блока<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Liu, H., et al. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. NeurIPS.">10</a>]</sup>:

$$
\text{softmax}\!\left(\frac{Q \, (l_k \odot K)^\top}{\sqrt{d_k}}\right) (l_v \odot V), \qquad (l_{ff} \odot \gamma(W_1 x)) \, W_2 .
$$

Поначалу все три вектора состоят из единиц и ничего не меняют. Потом обучение сдвигает числа с места: те, что поднялись выше единицы, усиливают свой признак, а те, что опустились ниже, приглушают.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-ia3-light.png" width="760" alt="Три вектора-множителя (IA)³ в слое BERT. На l_k, l_v и l_ff поэлементно умножаются выходы W_k и W_v и активации после GELU; вначале все векторы состоят из единиц. На всю модель 55 296 параметров" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-ia3-dark.png" width="760" alt="Три вектора-множителя (IA)³ в слое BERT. На l_k, l_v и l_ff поэлементно умножаются выходы W_k и W_v и активации после GELU; вначале все векторы состоят из единиц. На всю модель 55 296 параметров" loading="lazy">

```python
class Rescale(nn.Module):
    def __init__(self, module, size):
        super().__init__()
        self.module = module
        self.scale = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return self.module(x) * self.scale


def add_ia3(model):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        attention.key = Rescale(attention.key, attention.key.out_features)  # l_k
        attention.value = Rescale(attention.value, attention.value.out_features)  # l_v
        hidden = layer.intermediate.dense.out_features
        layer.intermediate = Rescale(layer.intermediate, hidden)  # l_ff, after GELU
```

В bert-base это $$768 + 768 + 3072 = 4608$$ чисел на слой и 55 296 на всю модель, около 0,05 % её параметров. После обучения векторы, как и поправку LoRA, можно влить в веса, потому что $$l \odot (W x) = (l \odot W) x$$.

## BitFit обучает одни смещения
{: id="bitfit-train-the-biases"}

BitFit не добавляет к модели вообще ничего. Он берётся за то, что в ней уже есть, за векторы смещений (bias) во всех линейных слоях и нормализациях<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Ben Zaken, E., Ravfogel, S., &amp; Goldberg, Y. (2022). BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models. ACL.">11</a>]</sup>. Смещение сдвигает выход слоя на один и тот же вектор, каким бы ни был токен. Поэтому подвинуть представления BitFit может, а изменить то, как слой перемешивает свои входы, ему не под силу.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-bitfit-light.png" width="760" alt="BitFit обучает в слое BERT только векторы смещений. Метки +b стоят у линейных слоёв и нормализаций; на весь энкодер bert-base таких параметров 101 376" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-bitfit-dark.png" width="760" alt="BitFit обучает в слое BERT только векторы смещений. Метки +b стоят у линейных слоёв и нормализаций; на весь энкодер bert-base таких параметров 101 376" loading="lazy">

```python
def bitfit(model):
    for name, p in model.bert.named_parameters():
        if name.endswith("bias"):
            p.requires_grad = True
```

В энкодере bert-base смещений 101 376, да ещё 768 в нормализации эмбеддингов. Все вместе они не дотягивают и до 0,1 % модели.

## Настройка промпта и префикса
{: id="prompt-tuning-and-prefix-tuning"}

До сих пор мы вмешивались в то, что слой вычисляет. Два следующих способа меняют то, что он видит.

*Настройка промпта* (prompt tuning) приписывает ко входу несколько выученных векторов<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Lester, B., Al-Rfou, R., &amp; Constant, N. (2021). The power of scale for parameter-efficient prompt tuning. EMNLP.">12</a>]</sup>. Обычный промпт для модели — цепочка эмбеддингов, взятых из таблицы по номерам токенов. В мягком промпте (soft prompt) эмбеддинги сами стали параметрами, и оптимизатор волен поставить их в любую точку пространства, даже туда, где никаких слов нет.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-prompt-light.png" width="760" alt="Двадцать обучаемых эмбеддингов вставлены после [CLS] на входе первого слоя BERT. Все слои обрабатывают их так же, как эмбеддинги настоящих токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-prompt-dark.png" width="760" alt="Двадцать обучаемых эмбеддингов вставлены после [CLS] на входе первого слоя BERT. Все слои обрабатывают их так же, как эмбеддинги настоящих токенов" loading="lazy">

```python
class SoftPrompt(nn.Module):
    def __init__(self, model, length=20):
        super().__init__()
        self.model = model
        vocabulary = model.get_input_embeddings().weight
        # begin from the embeddings of real words
        start = torch.randint(1000, vocabulary.shape[0], (length,))
        self.prompt = nn.Parameter(vocabulary[start].detach().clone())

    def forward(self, input_ids, attention_mask, labels=None):
        embeds = self.model.get_input_embeddings()(input_ids)
        prompt = self.prompt.expand(input_ids.shape[0], -1, -1)
        embeds = torch.cat([embeds[:, :1], prompt, embeds[:, 1:]], dim=1)
        mask = torch.cat([attention_mask[:, :1].expand(-1, prompt.shape[1]), attention_mask], dim=1)
        return self.model(inputs_embeds=embeds, attention_mask=mask, labels=labels)
```

Промпт вставлен после `[CLS]`, потому что решение BERT выносит по первой позиции. Двадцать векторов по 768 чисел дают 15 360 параметров, намного меньше, чем у любого другого способа в этой статье. Такая бережливость не прошла даром: в опыте ниже точность в среднем составила 85,5 %, ничуть не лучше, чем если обучать одну классификационную голову (85,9 %).

Брайан Лестер с соавторами видели то же самое у моделей T5, самая большая из которых насчитывала 11 миллиардов параметров. На малых моделях настройка промпта плелась позади полного дообучения и догнала его, только когда счёт параметров перевалил за несколько миллиардов.

*Настройка префикса* (prefix tuning) даёт выученным векторам больше власти<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Источник 13: Li, X. L., &amp; Liang, P. (2021). Prefix-tuning: optimizing continuous prompts for generation. ACL-IJCNLP.">13</a>]</sup>. Вместо эмбеддингов на входе она выучивает ключи и значения, причём для каждого слоя свои. Внимание каждого слоя видит $$p$$ добавочных пар «ключ и значение», как если бы на этой глубине перед входом стояло $$p$$ невидимых токенов:

$$
\text{head} = \text{softmax}\!\left(\frac{Q \, [P_k ; K]^\top}{\sqrt{d_k}}\right) [P_v ; V] ,
$$

где $$[\,\cdot\,;\,\cdot\,]$$ ставит выученные строки $$P_k, P_v$$ перед настоящими ключами и значениями. Запросы по-прежнему приходят только от настоящих токенов.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-prefix-light.png" width="760" alt="Настройка префикса добавляет вниманию в слое BERT 20 ключей и значений. У каждого слоя они свои и обучаются свободно, а внимание смотрит на них так, словно перед входом стоит 20 невидимых токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-prefix-dark.png" width="760" alt="Настройка префикса добавляет вниманию в слое BERT 20 ключей и значений. У каждого слоя они свои и обучаются свободно, а внимание смотрит на них так, словно перед входом стоит 20 невидимых токенов" loading="lazy">

Для этого придётся забраться в само внимание. К счастью, свежие версии `transformers` разрешают зарегистрировать под своим именем собственную функцию внимания, и вся настройка префикса умещается в одну такую функцию. Она ставит префикс слоя перед его ключами и значениями, а дальше вызывает стандартную реализацию:

```python
def prefix_attention(module, query, key, value, attention_mask, **kwargs):
    batch = key.shape[0]
    # (batch, heads, length, head_dim), in the precision of the keys
    prefix_k = module.prefix_key.expand(batch, -1, -1, -1).to(key.dtype)
    prefix_v = module.prefix_value.expand(batch, -1, -1, -1).to(value.dtype)
    key = torch.cat([prefix_k, key], dim=2)
    value = torch.cat([prefix_v, value], dim=2)
    # the mask is boolean, True where attention is allowed: the prefix is always visible
    if attention_mask is not None:
        visible = attention_mask.new_ones(*attention_mask.shape[:-1], prefix_k.shape[2])
        attention_mask = torch.cat([visible, attention_mask], dim=-1)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("prefix", prefix_attention)
AttentionMaskInterface.register("prefix", sdpa_mask)


def add_prefix(model, length=20):
    model.set_attn_implementation("prefix")
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        shape = (1, attention.num_attention_heads, length, attention.attention_head_size)
        attention.prefix_key = nn.Parameter(torch.randn(shape) * 0.02)
        attention.prefix_value = nn.Parameter(torch.randn(shape) * 0.02)
```

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Собственной функции внимания нужно ещё и правило, по которому строится маска для заполнителей (padding). Его регистрируют через `AttentionMaskInterface`, как сделано выше. Если о нём забыть, модель молча обойдётся вовсе без маски.
</div>

Авторы способа, Сян Лиза Ли и Перси Лян, обучали префикс через небольшой многослойный перцептрон, потому что напрямую эти векторы обучались неустойчиво. После обучения перцептрон выбрасывают и оставляют только префикс.

## Compacter и произведения Кронекера
{: id="compacter-adapters-built-from-kronecker-products"}

Compacter берёт знакомый адаптер и ужимает обе его матрицы ещё сильнее<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Karimi Mahabadi, R., Henderson, J., &amp; Ruder, S. (2021). Compacter: efficient low-rank hypercomplex adapter layers. NeurIPS.">14</a>]</sup>. Каждую он собирает как сумму *произведений Кронекера*. Чтобы получить произведение Кронекера $$A \otimes B$$ матрицы $$m \times n$$ и матрицы $$p \times q$$, на место каждого числа $$a_{ij}$$ первой матрицы ставят блок $$(i, j)$$, то есть вторую матрицу $$B$$, умноженную на это число. Выходит матрица $$mp \times nq$$.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/kronecker-light.png" width="760" alt="Произведение Кронекера складывает из двух маленьких матриц одну большую. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/kronecker-dark.png" width="760" alt="Произведение Кронекера складывает из двух маленьких матриц одну большую. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">

Каждую матрицу адаптера Compacter записывает так:

$$
W = \sum_{i=1}^{n} A_i \otimes B_i ,
$$

а чтобы чисел вышло поменьше, идёт на две уловки. Матрицы $$A_i$$ размером $$n \times n$$ у всех адаптеров модели общие, в них оседает то, что одинаково во всех слоях. А у каждой $$B_i$$ ранг равен единице, $$B_i = s_i t_i^\top$$, и хранить вместо неё можно всего два вектора.

Возьмём в bert-base адаптер, который сжимает вход до 48 чисел. При $$n = 4$$ его сжимающей проекции нужно 816 параметров вместо 36 864. По словам авторов, на T5-base Compacter держится на GLUE вровень с полным дообучением, хотя обучает 0,073 % параметров. Версии Compacter++, где оставлен только адаптер после полносвязного блока, хватает и 0,047 %.

```python
class PHMLinear(nn.Module):
    def __init__(self, shared, d_in, d_out, zero=False):
        super().__init__()
        n = shared.shape[0]
        self.shared = shared  # (n, n, n): A_1 ... A_n, the same tensor in every layer
        if zero:
            self.s = nn.Parameter(torch.zeros(n, d_out // n, 1))
        else:
            self.s = nn.Parameter(torch.randn(n, d_out // n, 1) * 0.1)
        self.t = nn.Parameter(torch.randn(n, 1, d_in // n) * 0.1)
        self.bias = nn.Parameter(torch.zeros(d_out))

    def weight(self):
        B = self.s @ self.t  # (n, d_out / n, d_in / n), each of rank one
        return sum(torch.kron(self.shared[i], B[i]) for i in range(len(B)))

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)
```

В остальном адаптер прежний, просто вместо двух слоёв `nn.Linear` в нём стоят два `PHMLinear`. В разворачивающей проекции $$s_i$$ начинаются с нулей, так что и этот адаптер поначалу возвращает свой вход нетронутым.

## Одна задача, десять способов
{: id="the-same-task-ten-ways"}

Обещанная очная ставка. На рисунке точность каждого способа на SST-2, а справа число параметров, которые он обучает помимо классификационной головы:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/results-light.png" width="760" alt="LoRA и адаптеры почти догнали полное дообучение, а настройка промпта не обошла и одной классификационной головы. Точность на валидационных данных SST-2 у полного дообучения 91,4 %, у LoRA с её 294 912 параметрами 90,9 %, у последовательных адаптеров 90,9 %, у параллельных 90,8 %, у BitFit 90,2 %, у Compacter 90,0 %, у (IA)³ 89,6 %, у настройки префикса 88,3 %, у одной головы 85,9 %, у настройки промпта 85,5 %" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/results-dark.png" width="760" alt="LoRA и адаптеры почти догнали полное дообучение, а настройка промпта не обошла и одной классификационной головы. Точность на валидационных данных SST-2 у полного дообучения 91,4 %, у LoRA с её 294 912 параметрами 90,9 %, у последовательных адаптеров 90,9 %, у параллельных 90,8 %, у BitFit 90,2 %, у Compacter 90,0 %, у (IA)³ 89,6 %, у настройки префикса 88,3 %, у одной головы 85,9 %, у настройки промпта 85,5 %" loading="lazy">

| способ | обучается помимо головы | точность, % (3 запуска) | время запуска | пик памяти GPU |
|---|---|---|---|---|
| полное дообучение | все 109 млн | 91,4 (91,2–91,9) | 97 с | 2,28 ГиБ |
| LoRA, q и v, r = 8 | 294 912 (0,27 %) | 90,9 (90,3–91,5) | 48 с | 1,26 ГиБ |
| последовательные адаптеры | 2 379 264 (2,13 %) | 90,9 (90,5–91,3) | 50 с | 1,28 ГиБ |
| параллельные адаптеры | 1 189 632 (1,07 %) | 90,8 (90,6–90,9) | 45 с | 1,19 ГиБ |
| BitFit | 102 144 (0,09 %) | 90,2 (89,8–90,5) | 44 с | 1,20 ГиБ |
| Compacter | 58 816 (0,05 %) | 90,0 (89,2–90,5) | 110 с | 1,25 ГиБ |
| (IA)³ | 55 296 (0,05 %) | 89,6 (89,1–90,4) | 55 с | 1,44 ГиБ |
| настройка префикса | 368 640 (0,34 %) | 88,3 (87,7–88,8) | 44 с | 1,22 ГиБ |
| только голова | ничего | 85,9 (84,7–86,7) | 22 с | 0,53 ГиБ |
| настройка промпта | 15 360 (0,01 %) | 85,5 (84,7–86,0) | 60 с | 1,35 ГиБ |

<p class="takeaway" markdown="1">Ближе всех к полному дообучению, примерно в половине пункта от него, подошли LoRA, которая обучает 0,27 % параметров модели, и адаптеры в обеих расстановках, которым нужно от 1 до 2 %.</p>

BitFit, Compacter и (IA)³, обучая меньше десятой доли процента весов, потеряли примерно один-два пункта, настройка префикса потеряла три. Настройка промпта не научила модель ничему сверх того, что даёт одна голова. Судя по результатам Лестера с соавторами, от такой маленькой модели другого ждать и не стоило.

Последний столбец таблицы обещает экономию поскромнее, чем график в начале статьи. Причина в самой bert-base: при её 110 миллионах параметров активации одного батча занимают в памяти примерно столько же места, сколько состояние оптимизатора, а от активаций заморозка весов не избавляет.

И всё же памяти в пике каждому способу понадобилось на треть, а то и почти вдвое меньше, да и время у большинства сократилось примерно в два раза. Исключение составил Compacter, который провозился дольше самого полного дообучения: на каждом шаге он заново собирает матрицы из произведений Кронекера, а остальным этого делать не приходится.

Только не принимайте порядок строк близко к сердцу. Модель здесь одна, задача одна, запусков по три, скорости обучения взяты из статей без подбора под каждый способ, а диапазоны у лучших большей частью заходят друг на друга. Чему в таблице можно верить, так это общему курсу, по которому точность меняют на параметры. Победителя она не назовёт.

## Когда дойдёт до дела
{: id="in-practice"}

В настоящих проектах эти модули никто не пишет вручную. Библиотека [`peft`](https://huggingface.co/docs/peft) от Hugging Face собрала большинство из них под одним интерфейсом:

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
config = LoraConfig(
    r=8, lora_alpha=16, target_modules=["query", "value"], lora_dropout=0.1, task_type="SEQ_CLS"
)
model = get_peft_model(model, config)
model.print_trainable_parameters()
# ... train as usual, then:
model = model.merge_and_unload()  # LoRA folded into the weights; an ordinary model again
```

Адаптерам, настройке префикса, Compacter и их сочетаниям посвящена другая библиотека, [`adapters`](https://docs.adapterhub.ml) от AdapterHub, пришедшая на смену `adapter-transformers`:

```python
from adapters import AutoAdapterModel

model = AutoAdapterModel.from_pretrained("bert-base-uncased")
# "seq_bn": one adapter per layer; "double_seq_bn": Houlsby's two; also "par_bn", "compacter", ...
model.add_adapter("sst2", config="seq_bn")
model.add_classification_head("sst2", num_labels=2)
model.train_adapter("sst2")  # freezes everything but the adapter and the head
# ... train, then keep only the adapter:
model.save_adapter("./sst2_adapter", "sst2")
```

Перед началом полезно знать ещё три вещи:

- *Куда ставить LoRA.* В исходной статье она стояла на проекциях запросов и значений. Авторы QLoRA обнаружили, что полное дообучение она догоняет, когда стоит на каждом линейном слое блоков, и в `peft` для этого есть `target_modules="all-linear"`.
- *Чего LoRA не выучит.* Бидерман с соавторами сравнили LoRA и полное дообучение на Llama-2-7B, которую учили программированию и математике. При обычных низких рангах LoRA хуже усваивала новую область, зато меньше забывала старое, а изменения весов при полном дообучении имели «ранг в 10–100 раз больше, чем в обычных настройках LoRA»<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: Biderman, D., et al. (2024). LoRA learns less and forgets less. TMLR.">15</a>]</sup>. Когда модель учат выполнять указания в узкой области, такой размен чаще всего выгоден. Когда её вводят в новую область знаний, продолжая предобучение, он может и не окупиться.
- *Много адаптеров на одну модель.* Адаптеры малы, базовая модель у них общая, поэтому один сервер держит в памяти сразу множество адаптеров и к каждому запросу применяет свой. S-LoRA обслуживает тысячи адаптеров LoRA на одной видеокарте<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Sheng, Y., et al. (2023). S-LoRA: serving thousands of concurrent LoRA adapters. MLSys 2024.">16</a>]</sup>, и [vLLM](https://docs.vllm.ai/en/latest/features/lora.html) тоже подбирает адаптер для каждого запроса отдельно.

## Источники
{: id="references"}

1. {:#ref-1} Aghajanyan, A., Zettlemoyer, L., & Gupta, S. (2021). [Intrinsic dimensionality explains the effectiveness of language model fine-tuning](https://arxiv.org/abs/2012.13255). *ACL-IJCNLP*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). *NeurIPS*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020). [ZeRO: memory optimizations toward training trillion parameter models](https://arxiv.org/abs/1910.02054). *SC20*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., & Neubig, G. (2022). [Towards a unified view of parameter-efficient transfer learning](https://arxiv.org/abs/2110.04366). *ICLR*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv:2303.15647. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Socher, R., et al. (2013). [Recursive deep models for semantic compositionality over a sentiment treebank](https://aclanthology.org/D13-1170/). *EMNLP*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Houlsby, N., et al. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). *ICML*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., & Gurevych, I. (2021). [AdapterFusion: non-destructive task composition for transfer learning](https://arxiv.org/abs/2005.00247). *EACL*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Hu, E. J., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Liu, H., et al. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). *NeurIPS*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Ben Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). *ACL*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). *EMNLP*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). *ACL-IJCNLP*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Karimi Mahabadi, R., Henderson, J., & Ruder, S. (2021). [Compacter: efficient low-rank hypercomplex adapter layers](https://arxiv.org/abs/2106.04647). *NeurIPS*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Biderman, D., et al. (2024). [LoRA learns less and forgets less](https://arxiv.org/abs/2405.09673). *TMLR*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Sheng, Y., et al. (2023). [S-LoRA: serving thousands of concurrent LoRA adapters](https://arxiv.org/abs/2311.03285). *MLSys 2024*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Библиотеки: [Hugging Face peft](https://huggingface.co/docs/peft), [AdapterHub adapters](https://docs.adapterhub.ml), [vLLM LoRA adapters](https://docs.vllm.ai/en/latest/features/lora.html).
{: .tfs-refs}

Опыт со всеми способами и рисунки к статье лежат в папке [articles/adapters](https://github.com/mlsamurai/articles/tree/main/adapters).

{% endraw %}
