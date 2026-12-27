---
layout: post
lang: ru
permalink: /ru/blog/2025/adapters/
title: "Экономное дообучение в PyTorch, от адаптеров до LoRA"
date: 2025-04-17 10:00:00
last_updated: 2026-11-02
description: "Что добавляют к трансформеру адаптеры, LoRA, настройка префикса и промпта, BitFit, (IA)³ и Compacter: код на PyTorch и сравнение на одной задаче"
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

Чтобы приспособить предобученный трансформер к новой задаче, менять в нём приходится совсем немного. Экономное дообучение (parameter-efficient fine-tuning, PEFT) только этим немногим и занимается: предобученные веса заморожены, а задачу осваивает горстка добавленных или отобранных параметров.

На SST-2, где bert-base учится отличать хвалебную фразу о фильме от ругательной, LoRA и адаптеры отстали от полного дообучения примерно на полпункта. BitFit, Compacter и (IA)³, у которых обучается меньше десятой доли процента весов, потеряли один-два пункта.

Пиковый расход памяти каждый способ урезал на треть, а то и почти вдвое. LoRA при этом довольствуется поправкой низкого ранга, хотя полное дообучение меняет веса вовсе не так: задаче, оказывается, хватает изменения ранга 8.

<div class="stats">
<div class="stat"><span class="stat-value">0,27 %</span><span class="stat-label">параметров bert-base обучает LoRA, уступая полному дообучению полпункта</span></div>
<div class="stat"><span class="stat-value">16</span><span class="stat-label">байт на параметр нужно, чтобы обучать все веса с Adam в смешанной точности</span></div>
<div class="stat"><span class="stat-value">193</span><span class="stat-label">направления (медиана) вмещают 90 % поправки от полного дообучения, а случайному шуму нужно 392</span></div>
</div>
</aside>

В 2020 году Армен Агаджанян, Люк Зеттлмойер и Сонал Гупта дообучили RoBERTa-Large, модель с 355 миллионами параметров, подбирая всего около 200 чисел. Они взяли в пространстве всех параметров случайное подпространство в 200 измерений, разрешили оптимизатору двигаться только внутри него и получили 90 % того, что полное дообучение даёт на MRPC, где надо узнавать одну и ту же мысль, пересказанную другими словами<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Aghajanyan, A., Zettlemoyer, L., &amp; Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. ACL-IJCNLP.">1</a>]</sup>.

Моделям покрупнее хватало и меньшего подпространства. А спустя два с лишним года Тим Деттмерс с коллегами за 24 часа дообучили на одной видеокарте с 48 ГБ памяти модель в 65 миллиардов параметров и получили чат-бота, которому GPT-4 в роли судьи поставила 99,3 % от оценки ChatGPT. Сами авторы, впрочем, предупреждают, что погрешность у таких бенчмарков велика<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>.

Оба результата говорят об одном: чтобы приспособить предобученную модель к задаче, менять в ней приходится очень мало. (Если нужно освежить в памяти сам трансформер, его собирает по частям курс [«Трансформеры с нуля до продакшена»](/teaching/transformers-from-scratch/).) Почти всё, что модель знает, остаётся на месте, а перемену, от которой зависит дело, можно записать крошечным числом параметров.

На этом наблюдении выросло целое семейство способов, которое называют *экономным дообучением* (parameter-efficient fine-tuning, PEFT). Здесь разобраны главные из них: что каждый добавляет к трансформеру, как это записать в несколько строк на PyTorch и чего они стоят рядом друг с другом, если обучать их на одной задаче и в одинаковых условиях.

## Во что обходится полное дообучение
{: id="what-full-fine-tuning-costs"}

Полное дообучение, при котором меняются все веса, служит точкой отсчёта для остальных способов, и обходится оно дорого сразу по двум статьям.

Первая статья расхода связана с памятью во время обучения. С оптимизатором Adam в смешанной точности каждый параметр занимает 16 байт: 2 уходят на сам вес в 16 битах, 2 на его градиент и ещё 12 на состояние оптимизатора, который держит 32-битный оригинал веса и два скользящих средних<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Rajbhandari, S., Rasley, J., Ruwase, O., &amp; He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. SC20.">3</a>]</sup>. У модели с 8 миллиардами параметров набегает 128 ГБ, и это до того, как в память попадёт хоть одна активация, то есть промежуточный результат какого-нибудь слоя:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/memory-light.png" width="760" alt="Сколько памяти нужно, чтобы обучать Llama 3.1 8B, без учёта активаций. Полное дообучение с Adam занимает около 128 ГБ, LoRA на 16-битной базовой модели около 17 ГБ, QLoRA на 4-битной базовой модели около 4,8 ГБ" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/memory-dark.png" width="760" alt="Сколько памяти нужно, чтобы обучать Llama 3.1 8B, без учёта активаций. Полное дообучение с Adam занимает около 128 ГБ, LoRA на 16-битной базовой модели около 17 ГБ, QLoRA на 4-битной базовой модели около 4,8 ГБ" loading="lazy">

Если заморозить базовую модель и обучать вместо неё несколько миллионов параметров, градиенты и состояние оптимизатора съёживаются почти до нуля, и память занимают одни только веса. А если хранить эти веса в 4 битах, как делает QLoRA, модель на 8B обучается в нескольких гигабайтах.

Вторая статья расхода связана с хранением. Каждая полностью дообученная версия повторяет модель целиком, и сотня задач означает сотню копий. С PEFT на ту же сотню приходится одна базовая модель и сто маленьких файлов, часто по нескольку мегабайт, которые можно загружать, менять местами и сочетать как угодно.

## Одна мысль и много мест, куда её приложить
{: id="one-idea-many-places-to-put-it"}

Все способы, о которых пойдёт речь, готовятся по одному рецепту. Предобученные веса заморозить. Добавить к ним или выбрать среди них небольшой набор параметров.

Обучать только этот набор, а вместе с ним голову, если она есть, то есть последние слои, приделанные под саму задачу. Цзюньсянь Хэ с коллегами показали, что большинство способов PEFT можно записать как одно и то же действие над скрытым состоянием модели<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., &amp; Neubig, G. (2022). Towards a unified view of parameter-efficient transfer learning. ICLR.">4</a>]</sup>:

$$
h \leftarrow h + \Delta h ,
$$

где $$h$$ обозначает какое-нибудь внутреннее представление модели, а $$\Delta h$$ небольшую поправку, которую вычисляют новые параметры. Это запись в самом простом виде. LoRA умножает $$\Delta h$$ на постоянную, а настройка префикса (о ней ниже) в такой записи смешивает $$h$$ и $$\Delta h$$ через вентиль, $$(1-\lambda) h + \lambda \Delta h$$.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Способы расходятся в трёх вещах: *куда* прибавляется $$\Delta h$$, *из чего* она вычисляется и *как* устроена функция, которая её вычисляет. Держите эти три вопроса в уме: каждый раздел ниже отвечает на них для своего способа.
</div>

Обзор Владислава Лялина с коллегами раскладывает способы по семействам: одни добавляют новые параметры, другие выбирают часть имеющихся, третьи иначе записывают саму поправку к весам<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Lialin, V., Deshpande, V., Yao, X., &amp; Rumshisky, A. (2023). Scaling down to scale up: a guide to parameter-efficient fine-tuning. arXiv:2303.15647.">5</a>]</sup>:

<img class="tfs-output" src="/assets/posts/adapters/ru/taxonomy.png" width="760" alt="Семейства способов экономного дообучения на диаграмме из обзора Лялина с коллегами. Одни способы добавляют параметры (адаптеры, мягкие промпты, (IA)³, Ladder-Side Tuning), другие отбирают имеющиеся (BitFit, Attention Tuning, Diff-Pruning и прочие разреженные), третьи иначе записывают поправку (LoRA с её вариантами, KronA, Intrinsic-SAID). На пересечениях стоят гибриды, например Compacter, MAM Adapter и UniPELT" loading="lazy">

<p class="tfs-caption">Рисунок 2 из работы <a href="https://arxiv.org/abs/2303.15647">Lialin, Deshpande, Yao, Rumshisky, «Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning»</a> (версия 2, 2024), названия семейств переведены.</p>

Чтобы сравнение было честным, я написала каждый способ на чистом PyTorch, небольшими модулями, которые крепятся к предобученной `bert-base-uncased`, и обучила их все одной задаче. Это SST-2, где по фразе из кинорецензии надо решить, хвалят фильм или ругают<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.">6</a>]</sup>.

Условия у всех одни: те же 10 000 обучающих предложений, три эпохи, скорость обучения из диапазона, который назван в статье о самом способе, и по три запуска с разными зёрнами генератора случайных чисел. Кроме того, каждый способ обучает поверх BERT классификационную голову, а это около 592 тысяч параметров.

Код ровно тот, который вы увидите ниже, а выполнялся он на видеокарте T4 в Kaggle ([experiment.py](https://github.com/mlsamurai/articles/tree/main/adapters/experiment.py)).

## Адаптеры
{: id="adapters"}

Первым способом PEFT для трансформеров стал *адаптер* Нила Хоулсби с коллегами, и он до сих пор один из самых надёжных<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Houlsby, N., et al. (2019). Parameter-efficient transfer learning for NLP. ICML.">7</a>]</sup>. В каждый слой вставляют маленькую сеть, обучают только её, а остальное не трогают.

Посередине эта сеть сужена, как песочные часы, за что её прозвали бутылочным горлышком (bottleneck). Она сжимает скрытое состояние из $$d$$ чисел до $$b \ll d$$, применяет нелинейность, разворачивает обратно и прибавляет результат ко входу:

$$
\text{Adapter}(h) = h + W_{\text{up}} \, \sigma\!\left(W_{\text{down}} h + b_{\text{down}}\right) + b_{\text{up}} ,
$$

где матрица $$W_{\text{down}}$$ имеет размер $$b \times d$$, а $$W_{\text{up}}$$ размер $$d \times b$$. У bert-base $$d = 768$$, и при $$b = 64$$ в одном адаптере 99 136 параметров.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/bottleneck-light.png" width="760" alt="Адаптер изнутри. Скрытое состояние h из 768 чисел сжимается до 64, проходит через GELU, разворачивается обратно до 768 матрицей, которая начинается с нуля, и прибавляется к h" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/bottleneck-dark.png" width="760" alt="Адаптер изнутри. Скрытое состояние h из 768 чисел сжимается до 64, проходит через GELU, разворачивается обратно до 768 матрицей, которая начинается с нуля, и прибавляется к h" loading="lazy">

Работает всё это благодаря двум подробностям. Первая касается обходной связи (skip connection): адаптер вычисляет одну лишь *поправку*, а само $$h$$ проходит мимо него нетронутым. Вторая касается начальных значений.

Если $$W_{\text{up}}$$ начинается с нуля, на выходе адаптера стоит ровно $$h$$. Значит, на первом шаге обучения модель считает в точности то же, что считала предобученная, и оптимизатор отправляется в путь оттуда.

Хоулсби с соавторами по этой причине начинают почти с тождественной функции (выход равен входу) и предупреждают: «если начальные значения слишком далеки от тождественной функции, модель может так и не обучиться». Начните со случайных весов, и выход каждого слоя исказится ещё до первого шага обучения.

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

Куда ставить адаптеры? Хоулсби с соавторами помещают в каждый слой два: после проекции, которой заканчивается внимание со многими головами, и после полносвязного блока, оба раза перед сложением с остаточной связью и нормализацией слоя.

В BERT из библиотеки Hugging Face эти проекции называются `attention.output.dense` и `output.dense`. Проще всего вставить адаптер, заменив каждую из них парой «проекция, за ней адаптер»:

```python
def add_adapters(model, bottleneck=64):
    for layer in model.bert.encoder.layer:
        # after attention and after the feed-forward block, before the residual and the layer norm
        for sub in (layer.attention.output, layer.output):
            sub.dense = nn.Sequential(sub.dense, Adapter(sub.dense.out_features, bottleneck))
```

Больше в модели ничего не меняется. Сложение с остаточной связью и нормализация, которые идут за `dense`, остаются на своих местах, только достаётся им теперь выход адаптера.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-sequential-light.png" width="760" alt="Слой BERT с двумя последовательными адаптерами. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель 2 379 264 параметра" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-sequential-dark.png" width="760" alt="Слой BERT с двумя последовательными адаптерами. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель 2 379 264 параметра" loading="lazy">

Кроме адаптеров, Хоулсби с соавторами обучали и нормализации слоёв. На наборе тестов GLUE они остались «в пределах 0,4 % от полного дообучения, добавив на каждую задачу всего 3,6 % параметров».

Позже Йонас Пфайффер с коллегами обнаружили, что для того же качества хватает одного адаптера на слой, после полносвязного блока, и «новых адаптеров нужно вдвое меньше»<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., &amp; Gurevych, I. (2021). AdapterFusion: non-destructive task composition for transfer learning. EACL.">8</a>]</sup>. Библиотеки долго так и называли эти две схемы, «Houlsby» и «Pfeiffer».

### Параллельные адаптеры
{: id="parallel-adapters"}

Последовательный адаптер стоит на главной дороге, и скрытое состояние каждого токена обязано через него пройти. Хэ с соавторами отодвинули его на обочину. *Параллельный адаптер* читает тот же вход, что и полносвязный блок, а свой результат, умноженный на постоянную $$s$$, прибавляет к выходу блока:

$$
y = \text{FFN}(x) + s \cdot W_{\text{up}} \, \sigma(W_{\text{down}} x) .
$$

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-parallel-light.png" width="760" alt="Слой BERT с параллельным адаптером. Адаптер получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-parallel-dark.png" width="760" alt="Слой BERT с параллельным адаптером. Адаптер получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">

В коде для этого приходится переписать выходной модуль BERT, который получает и скрытое состояние полносвязного блока, и вход блока `x`:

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

Теперь ни один из двух путей не ждёт другого, и на железе, которое умеет считать их одновременно, адаптер отнимает меньше лишнего времени. По измерениям Хэ с соавторами, точность у параллельного варианта не ниже, чем у последовательного, и заметнее всего это у полносвязного блока.

Множитель $$s$$ подбирают как гиперпараметр. Для пересказа текстов авторы взяли $$s = 4$$, в AdapterHub по умолчанию тоже стоит 4, и мы поступим так же.

## LoRA
{: id="lora"}

Адаптеры добавляют модели вычислений. У *LoRA*, низкоранговой адаптации, после обучения лишних вычислений не остаётся<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. ICLR 2022.">9</a>]</sup>. О линейной алгебре, на которой она держится, есть [отдельная статья](/blog/2024/lora-algorithm-for-llms/), а здесь речь о том, что LoRA делает внутри трансформера.

Начинается она с предположения о самой поправке. Дообучение превращает матрицу весов $$W$$ в $$W + \Delta W$$. LoRA предполагает, что ранг у $$\Delta W$$ низкий, то есть что её можно записать как произведение высокой узкой матрицы на низкую широкую:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A ,
$$

где $$W$$ заморожена и имеет размер $$d_{\text{out}} \times d_{\text{in}}$$, у $$B$$ размер $$d_{\text{out}} \times r$$, у $$A$$ размер $$r \times d_{\text{in}}$$, а ранг $$r$$ невелик, скажем, 8. Постоянная $$\alpha / r$$ задаёт масштаб поправки, чтобы при смене $$r$$ не подбирать заново скорость обучения.

Матрица ранга $$r$$ сначала переводит любой вход в подпространство из $$r$$ измерений ($$A x$$), а потом выводит обратно (умножением на $$B$$). Иначе говоря, LoRA позволяет дообучению менять отклик слоя лишь вдоль горстки направлений. У проекции $$768 \times 768$$ полная поправка состоит из 589 824 чисел, а поправка ранга 8 из 12 288:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/lora-shapes-light.png" width="760" alt="Одна проекция 768×768 из bert-base и поправка LoRA к ней в одном масштабе. В замороженной матрице W 589 824 числа. Поправка ΔW = B A такого же размера, но получена она умножением матрицы B размером 768×8 на матрицу A размером 8×768, и обучать в них надо 12 288 чисел" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/lora-shapes-dark.png" width="760" alt="Одна проекция 768×768 из bert-base и поправка LoRA к ней в одном масштабе. В замороженной матрице W 589 824 числа. Поправка ΔW = B A такого же размера, но получена она умножением матрицы B размером 768×8 на матрицу A размером 8×768, и обучать в них надо 12 288 чисел" loading="lazy">

Начало, как и у адаптеров, безобидное: $$A$$ случайная, $$B$$ нулевая, поэтому $$BA = 0$$, и модель стартует ровно с того места, где остановилась предобученная. В статье $$A$$ заполняют из нормального распределения, а эталонный код Microsoft и библиотека `peft` от Hugging Face берут равномерное, по Каймину Хэ (Kaiming uniform), как и код ниже.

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

Обратите внимание на порядок действий в `forward`: сначала `x @ A.T`, потом `@ B.T`. Вход сжимается до $$r$$ чисел и только затем разворачивается обратно, поэтому вся лишняя работа сводится к двум умножениям на узкие матрицы и никогда не доходит до полной, $$d \times d$$.

В исходной статье LoRA ставили на проекции запросов и значений во внимании, и мы поступим так же:

```python
def add_lora(model, r=8, alpha=16, targets=("query", "value")):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        for name in targets:
            setattr(attention, name, LoRALinear(getattr(attention, name), r, alpha))
```

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-lora-light.png" width="760" alt="Слой BERT с LoRA на проекциях запросов и значений. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-lora-dark.png" width="760" alt="Слой BERT с LoRA на проекциях запросов и значений. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">

Лучшее, что есть в LoRA, умещается в методе `merge`. После обучения $$\frac{\alpha}{r} BA$$ остаётся обыкновенной матрицей того же размера, что и $$W$$. Достаточно один раз влить её в $$W$$, то есть прибавить, и модель снова станет обычной, без лишних слоёв и без лишней задержки.

В нашем опыте слияние сдвинуло выходы классификатора самое большее на $$2{,}1 \times 10^{-6}$$, а это погрешность округления в 32-битной арифметике.

Ху с соавторами сообщают, что у GPT-3 175B LoRA сократила число обучаемых параметров в 10 000 раз, а память видеокарт при обучении в 3 раза, с 1,2 ТБ до 350 ГБ. Чекпойнт одной задачи усох при этом с 350 ГБ до 35 МБ.

### Правда ли, что поправка низкоранговая?
{: id="is-the-update-really-low-rank"}

Предположение LoRA можно проверить. Полностью дообучив BERT, я взяла изменение каждой матрицы запросов и значений, $$\Delta W = W_{\text{после}} - W_{\text{до}}$$, и вычислила его сингулярные числа. Насколько хорошо поправку приближает матрица ранга $$k$$, видно по тому, какую долю $$\|\Delta W\|^2$$ удерживают первые $$k$$ сингулярных направлений:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/spectrum-light.png" width="760" alt="Какую долю поправки удерживают первые сингулярные направления. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения. На первые 8 направлений приходится 37 % поправки (медиана), а у случайной матрицы 4 %" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/spectrum-dark.png" width="760" alt="Какую долю поправки удерживают первые сингулярные направления. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения. На первые 8 направлений приходится 37 % поправки (медиана), а у случайной матрицы 4 %" loading="lazy">

На случайную поправка совсем не похожа. На первые 8 направлений приходится 37 % её величины (медиана), а у случайной матрицы того же размера всего 4 %. Но и низкоранговой её не назовёшь: чтобы удержать 90 %, нужны 193 направления (тоже медиана, у отдельных матриц бывает от 28 до 228), тогда как случайному шуму требуется 392.

Дэн Бидерман с соавторами увидели то же самое в куда большем масштабе: у Llama-2-7B полное дообучение меняет веса так, что ранг изменений в 10–100 раз выше, чем ранги LoRA, которыми пользуются на практике.

<p class="takeaway" markdown="1">Полное дообучение размазывает свою поправку по множеству направлений, а LoRA всё равно справляется: задаче хватает изменения ранга 8, и насколько близко оно подходит к полному, покажет опыт ниже.</p>

### QLoRA
{: id="qlora"}

QLoRA оставляет обучаемые матрицы LoRA в 16 битах, а замороженную базовую модель хранит в 4<sup class="cite">[<a href="#ref-2" id="cite-10" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>. Базовые веса только читают и никогда не обновляют, поэтому ошибка квантования попадает в прямой проход, но до оптимизатора не добирается.

Держится это на трёх находках. Первая, *NF4*, хранит вес в 4 битах и расставляет уровни по квантилям нормального распределения, под стать обученным весам. Вторая, *двойное квантование*, сжимает заодно и масштабные множители и экономит около 0,37 бита на параметр. Третья, *страничные оптимизаторы* (paged optimizers), через единую память NVIDIA уводит состояние оптимизатора в память процессора, когда из-за внезапного всплеска видеокарте не хватило бы своей памяти.

Там же выяснилось, что «чтобы сравняться с полным дообучением, LoRA нужна на всех линейных слоях блоков трансформера», а вот ранг $$r$$ значил мало.

## (IA)³ и умножение вместо сложения
{: id="ia-rescaling-instead-of-adding"}

Самая скромная добавка, которая ещё способна изменить поведение модели, это умножение. (IA)³ расшифровывается как «Infused Adapter by Inhibiting and Amplifying Inner Activations», то есть адаптер, который приглушает и усиливает внутренние активации. Он выучивает по три вектора на слой и поэлементно умножает на них ключи, значения и скрытые активации полносвязного блока<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Liu, H., et al. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. NeurIPS.">10</a>]</sup>:

$$
\text{softmax}\!\left(\frac{Q \, (l_k \odot K)^\top}{\sqrt{d_k}}\right) (l_v \odot V), \qquad (l_{ff} \odot \gamma(W_1 x)) \, W_2 .
$$

Каждый вектор начинается с единиц, а умножение на единицу ничего не меняет. По ходу обучения одни числа поднимаются выше единицы и усиливают свой признак, другие опускаются ниже и приглушают его.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-ia3-light.png" width="760" alt="Слой BERT с (IA)³. Выходы W_k и W_v и активации после GELU поэлементно умножаются на обучаемые векторы l_k, l_v и l_ff, которые начинаются с единиц. На всю модель 55 296 параметров" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-ia3-dark.png" width="760" alt="Слой BERT с (IA)³. Выходы W_k и W_v и активации после GELU поэлементно умножаются на обучаемые векторы l_k, l_v и l_ff, которые начинаются с единиц. На всю модель 55 296 параметров" loading="lazy">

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

В bert-base выходит $$768 + 768 + 3072 = 4608$$ чисел на слой, всего 55 296, около 0,05 % модели. Как и в LoRA, после обучения эти векторы можно влить в веса, ведь $$l \odot (W x) = (l \odot W) x$$.

## BitFit обучает одни смещения
{: id="bitfit-train-the-biases"}

BitFit ничего не добавляет. Он обучает часть того, что в модели уже есть, а именно векторы смещений (bias) в каждом линейном слое и каждой нормализации<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Ben Zaken, E., Ravfogel, S., &amp; Goldberg, Y. (2022). BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models. ACL.">11</a>]</sup>. Смещение сдвигает выход слоя на один и тот же вектор для любого токена, поэтому BitFit способен передвигать представления, но бессилен изменить то, как слой перемешивает свои входы.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-bitfit-light.png" width="760" alt="Слой BERT с BitFit. Обучаются только векторы смещений в линейных слоях и нормализациях, на весь энкодер bert-base это 101 376 параметров" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-bitfit-dark.png" width="760" alt="Слой BERT с BitFit. Обучаются только векторы смещений в линейных слоях и нормализациях, на весь энкодер bert-base это 101 376 параметров" loading="lazy">

```python
def bitfit(model):
    for name, p in model.bert.named_parameters():
        if name.endswith("bias"):
            p.requires_grad = True
```

Таких чисел в энкодере bert-base 101 376, ещё 768 стоят в нормализации эмбеддингов, и всё вместе не набирает даже 0,1 % модели.

## Настройка промпта и настройка префикса
{: id="prompt-tuning-and-prefix-tuning"}

До сих пор способы меняли то, что слой вычисляет. Следующие два меняют то, что он видит.

*Настройка промпта* (prompt tuning) приписывает ко входу выученные векторы<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Lester, B., Al-Rfou, R., &amp; Constant, N. (2021). The power of scale for parameter-efficient prompt tuning. EMNLP.">12</a>]</sup>. Обычный промпт состоит из эмбеддингов токенов, взятых из таблицы. Мягкий промпт (soft prompt) состоит из эмбеддингов, которые сами стали параметрами, и оптимизатор волен поставить их в любую точку пространства эмбеддингов, даже туда, где никаких слов нет.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-prompt-light.png" width="760" alt="Вход первого слоя BERT с 20 обучаемыми эмбеддингами после [CLS]. Все слои обрабатывают их так же, как эмбеддинги настоящих токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-prompt-dark.png" width="760" alt="Вход первого слоя BERT с 20 обучаемыми эмбеддингами после [CLS]. Все слои обрабатывают их так же, как эмбеддинги настоящих токенов" loading="lazy">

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

Промпт вставлен после `[CLS]`, потому что BERT выносит решение по первой позиции. Двадцать векторов по 768 чисел дают 15 360 параметров, намного меньше, чем у любого другого способа здесь, и это сказалось: в опыте ниже точность в среднем составила 85,5 %, ничуть не лучше, чем если обучать одну классификационную голову (85,9 %).

Лестер с соавторами нашли ту же закономерность у моделей T5, самая большая из которых насчитывала 11 миллиардов параметров. На малых моделях настройка промпта отставала от полного дообучения, а догнала его, только когда счёт параметров перевалил за несколько миллиардов.

*Настройка префикса* (prefix tuning) даёт выученным векторам больше влияния<sup class="cite">[<a href="#ref-13" id="cite-14" data-ref="13" aria-label="Источник 13: Li, X. L., &amp; Liang, P. (2021). Prefix-tuning: optimizing continuous prompts for generation. ACL-IJCNLP.">13</a>]</sup>. Эмбеддинги на входе она не трогает, зато выучивает ключи и значения для каждого слоя. Внимание в каждом слое видит $$p$$ лишних пар «ключ и значение», как если бы на этой глубине перед входом стояло $$p$$ невидимых токенов:

$$
\text{head} = \text{softmax}\!\left(\frac{Q \, [P_k ; K]^\top}{\sqrt{d_k}}\right) [P_v ; V] ,
$$

где $$[\,\cdot\,;\,\cdot\,]$$ ставит выученные строки $$P_k, P_v$$ перед настоящими ключами и значениями. Запросы по-прежнему приходят только от настоящих токенов.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-prefix-light.png" width="760" alt="Слой BERT с настройкой префикса. Внимание видит ещё 20 ключей и значений, свободных параметров этого слоя, как если бы перед входом стояло 20 невидимых токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-prefix-dark.png" width="760" alt="Слой BERT с настройкой префикса. Внимание видит ещё 20 ключей и значений, свободных параметров этого слоя, как если бы перед входом стояло 20 невидимых токенов" loading="lazy">

Тут меняется само внимание, и свежие версии `transformers` позволяют зарегистрировать под своим именем собственную функцию внимания. Вся настройка префикса умещается в одной такой функции, которая ставит префикс слоя перед его ключами и значениями, а потом вызывает стандартную реализацию:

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

Своей функции внимания нужно ещё и правило, по которому строится маска для заполнителей (padding). Его регистрируют через `AttentionMaskInterface`, как сделано выше. Если о нём забыть, модель молча обойдётся вовсе без маски.
</div>

Ли и Лян обучали префикс через небольшой многослойный перцептрон, потому что напрямую эти векторы обучались неустойчиво. После обучения перцептрон выбрасывают и оставляют только префикс.

## Compacter и адаптеры из произведений Кронекера
{: id="compacter-adapters-built-from-kronecker-products"}

Compacter ужимает две матрицы адаптера ещё сильнее<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Karimi Mahabadi, R., Henderson, J., &amp; Ruder, S. (2021). Compacter: efficient low-rank hypercomplex adapter layers. NeurIPS.">14</a>]</sup>. Каждую он собирает как сумму *произведений Кронекера*. Произведение Кронекера $$A \otimes B$$ матрицы $$m \times n$$ на матрицу $$p \times q$$ даёт матрицу $$mp \times nq$$ из блоков, и в блоке $$(i, j)$$ стоит $$B$$, умноженная на число $$a_{ij}$$.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/kronecker-light.png" width="760" alt="Произведение Кронекера двух маленьких матриц. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/kronecker-dark.png" width="760" alt="Произведение Кронекера двух маленьких матриц. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">

Каждую матрицу адаптера Compacter записывает так:

$$
W = \sum_{i=1}^{n} A_i \otimes B_i ,
$$

и пользуется двумя уловками, чтобы чисел вышло мало. Матрицы $$A_i$$ размером $$n \times n$$ общие у всех адаптеров модели и ловят то, что одинаково во всех слоях. А у каждой $$B_i$$ ранг равен единице, $$B_i = s_i t_i^\top$$, поэтому стоит она ровно столько чисел, сколько уходит на два вектора.

При $$n = 4$$ сжимающей проекции адаптера на 48 чисел в bert-base нужно 816 параметров вместо 36 864. На T5-base, по словам авторов, Compacter держится на GLUE вровень с полным дообучением, обучая 0,073 % параметров, а Compacter++, который оставляет только адаптер после полносвязного блока, обучает 0,047 %.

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

Сам адаптер не изменился, только два его слоя `nn.Linear` превратились в `PHMLinear`. В расширяющей проекции $$s_i$$ начинаются с нуля, так что и этот адаптер поначалу возвращает свой вход как есть.

## Одна задача, десять способов
{: id="the-same-task-ten-ways"}

Вот что способы показали на SST-2 и сколько параметров каждый обучает помимо классификационной головы:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/results-light.png" width="760" alt="Точность на валидационных данных SST-2 и число обучаемых параметров у десяти способов. Полное дообучение даёт 91,4 %, LoRA с её 294 912 параметрами 90,9 %, последовательные адаптеры 90,9 %, параллельные 90,8 %, BitFit 90,2 %, Compacter 90,0 %, (IA)³ 89,6 %, настройка префикса 88,3 %, одна голова 85,9 %, настройка промпта 85,5 %" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/results-dark.png" width="760" alt="Точность на валидационных данных SST-2 и число обучаемых параметров у десяти способов. Полное дообучение даёт 91,4 %, LoRA с её 294 912 параметрами 90,9 %, последовательные адаптеры 90,9 %, параллельные 90,8 %, BitFit 90,2 %, Compacter 90,0 %, (IA)³ 89,6 %, настройка префикса 88,3 %, одна голова 85,9 %, настройка промпта 85,5 %" loading="lazy">

| способ | обучается помимо головы | точность, % (3 запуска) | время запуска | пик памяти GPU |
|---|---|---|---|---|
| полное дообучение | все 109 млн | 91,4 (91,2–91,9) | 97 с | 2,28 ГиБ |
| LoRA, q и v, r = 8 | 294 912 (0,27 %) | 90,9 (90,3–91,5) | 48 с | 1,26 ГиБ |
| адаптеры, последовательные | 2 379 264 (2,13 %) | 90,9 (90,5–91,3) | 50 с | 1,28 ГиБ |
| адаптеры, параллельные | 1 189 632 (1,07 %) | 90,8 (90,6–90,9) | 45 с | 1,19 ГиБ |
| BitFit | 102 144 (0,09 %) | 90,2 (89,8–90,5) | 44 с | 1,20 ГиБ |
| Compacter | 58 816 (0,05 %) | 90,0 (89,2–90,5) | 110 с | 1,25 ГиБ |
| (IA)³ | 55 296 (0,05 %) | 89,6 (89,1–90,4) | 55 с | 1,44 ГиБ |
| настройка префикса | 368 640 (0,34 %) | 88,3 (87,7–88,8) | 44 с | 1,22 ГиБ |
| только голова | ничего | 85,9 (84,7–86,7) | 22 с | 0,53 ГиБ |
| настройка промпта | 15 360 (0,01 %) | 85,5 (84,7–86,0) | 60 с | 1,35 ГиБ |

<p class="takeaway" markdown="1">Примерно на полпункта от полного дообучения отстали три способа: LoRA, которая обучает 0,27 % параметров модели, и адаптеры в обеих расстановках, которым нужно от 1 до 2 %.</p>

BitFit, Compacter и (IA)³, где обучается меньше десятой доли процента, теряют примерно один-два пункта, настройка префикса теряет три. Настройка промпта не научила модель ничему сверх того, что даёт одна голова, и по результатам Лестера с соавторами от такой маленькой модели этого следовало ждать.

В последнем столбце таблицы экономия памяти скромнее, чем на графике в начале статьи, и причиной тому скромный размер bert-base. При 110 миллионах параметров активации одного батча занимают примерно столько же места, сколько состояние оптимизатора, и деваться им некуда.

И всё же каждый способ снизил пик памяти на треть, а то и почти вдвое, а время у большинства сократилось примерно в два раза. По времени выбивается один Compacter: на каждом шаге он заново собирает матрицы из произведений Кронекера, чего другим делать не приходится.

Только не принимайте порядок строк слишком близко к сердцу. Модель здесь одна, задача одна, запусков по три, скорости обучения взяты из статей без подбора под каждый способ, а диапазоны у лучших способов большей частью заходят друг на друга. Надёжно по таблице видно, как точность разменивается на параметры, а победителя она не назовёт.

## На практике
{: id="in-practice"}

Для работы никто не пишет эти модули вручную. Библиотека [`peft`](https://huggingface.co/docs/peft) от Hugging Face собрала большинство из них под одним интерфейсом:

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

Библиотека [`adapters`](https://docs.adapterhub.ml) от AdapterHub, пришедшая на смену `adapter-transformers`, умеет то же для адаптеров, настройки префикса, Compacter и их сочетаний:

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

Прежде чем начинать, полезно знать ещё три вещи:

- *Куда ставить LoRA.* В исходной статье её ставили на проекции запросов и значений. Авторы QLoRA обнаружили, что догнать полное дообучение удаётся, когда она стоит на каждом линейном слое блоков, и в `peft` для этого есть `target_modules="all-linear"`.
- *Чего LoRA не выучит.* Бидерман с соавторами сравнили LoRA и полное дообучение Llama-2-7B на программировании и математике. При обычных низких рангах LoRA хуже усваивала новую область, зато меньше забывала старое, а изменения весов при полном дообучении имели «ранг в 10–100 раз больше, чем в обычных настройках LoRA»<sup class="cite">[<a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: Biderman, D., et al. (2024). LoRA learns less and forgets less. TMLR.">15</a>]</sup>. Когда модель учат выполнять указания в узкой области, такая сделка чаще всего выгодна. Когда её вводят в новую область знаний, продолжая предобучение, сделка может и не окупиться.
- *Много адаптеров на одну модель.* Адаптеры маленькие, базовая модель у них общая, поэтому один сервер держит в памяти сразу множество адаптеров и к каждому запросу применяет свой. S-LoRA обслуживает тысячи адаптеров LoRA на одной видеокарте<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Sheng, Y., et al. (2023). S-LoRA: serving thousands of concurrent LoRA adapters. MLSys 2024.">16</a>]</sup>, и [vLLM](https://docs.vllm.ai/en/latest/features/lora.html) тоже подбирает адаптер для каждого запроса отдельно.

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

Код опыта со всеми способами из статьи и рисунки к ней лежат в [articles/adapters](https://github.com/mlsamurai/articles/tree/main/adapters).

{% endraw %}
