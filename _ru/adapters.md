---
layout: post
lang: ru
permalink: /ru/blog/2025/adapters/
title: "Адаптеры, LoRA и другие способы сэкономить на дообучении"
date: 2025-04-17 10:00:00
last_updated: 2026-11-02
description: "Чтобы научить готовую модель новому делу, хватает пары процентов её параметров, а то и меньше. Сравниваю на одной задаче, какой способ точнее, а какой дешевле"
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

Чтобы научить готовый трансформер новой задаче, менять все его веса не нужно. При экономном дообучении (parameter-efficient fine-tuning, PEFT) их замораживают, а обучают маленькую поправку: немного новых параметров или небольшую часть старых.

Я сравнила такие способы на SST-2, где bert-base учится отличать похвалу фильму от ругани. LoRA и адаптеры уступили полному дообучению примерно полпункта. BitFit, Compacter и (IA)³ обучают меньше десятой доли процента весов и уступили один-два пункта.

LoRA построена на предположении, что ранг у поправки низкий. При полном дообучении он оказался высоким. Но задаче хватило и ранга 8.

<div class="stats">
<div class="stat"><span class="stat-value">0,27 %</span><span class="stat-label">параметров bert-base обучает LoRA, не считая головы</span></div>
<div class="stat"><span class="stat-value">16</span><span class="stat-label">байт памяти уходит на каждый параметр, если обучать все веса с Adam в смешанной точности</span></div>
<div class="stat"><span class="stat-value">12 288</span><span class="stat-label">чисел обучает LoRA в матрице 768 × 768, а при полном дообучении их 589 824</span></div>
</div>
</aside>

Обычно при дообучении меняют все веса модели. А в 2020 году Армен Агаджанян с коллегами дообучили модель из 355 миллионов параметров, подобрав около 200 чисел. В пространстве всех параметров RoBERTa-Large они наугад выбрали подпространство в 200 измерений и разрешили оптимизатору двигаться только внутри него. На MRPC, где надо решить, говорят ли две фразы об одном и том же, модель набрала 90 % того, что даёт полное дообучение<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Aghajanyan, A., Zettlemoyer, L., &amp; Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. ACL-IJCNLP.">1</a>]</sup>.

Через два с лишним года Тим Деттмерс с коллегами взялись за модель на 65 миллиардов параметров. В обычных 16 битах одни её веса заняли бы 130 ГБ, а видеокарта была одна, и памяти в ней 48 ГБ. Веса сжали, обучали только небольшую добавку к ним и через 24 часа получили чат-бот. GPT-4 в роли судьи оценила его в 99,3 % от ChatGPT. Правда, сами авторы предупреждают, что погрешность у таких бенчмарков велика<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>.

Выходит, ради новой задачи готовую модель почти не нужно менять. Её веса, все или почти все, можно оставить как есть, а новое записать отдельно и коротко. Это и называют *экономным дообучением* (parameter-efficient fine-tuning, PEFT).

Главные его способы я написала на чистом PyTorch, небольшими модулями, которые добавляются к предобученной `bert-base-uncased`, и обучила на одной и той же задаче. (Если вы не помните, как устроен сам трансформер, загляните в курс [«Трансформеры с нуля до продакшена»](/teaching/transformers-from-scratch/), там мы собираем его по частям.)

## Во что обходится полное дообучение
{: id="what-full-fine-tuning-costs"}

При полном дообучении меняются все веса подряд. Для этого нужно много памяти видеокарты, а потом ещё и много места на диске.

В смешанной точности с оптимизатором Adam каждый параметр занимает 16 байт. Сам вес — это всего 2 байта, ещё 2 занимает его градиент. Остальные 12 забирает оптимизатор: он хранит вес ещё раз, в 32 битах, и два скользящих средних<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Rajbhandari, S., Rasley, J., Ruwase, O., &amp; He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. SC20.">3</a>]</sup>. У модели на 8 миллиардов параметров набегает 128 ГБ, и это без *активаций*, то есть промежуточных результатов слоёв:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/memory-light.png" width="760" alt="Полное дообучение Llama 3.1 8B требует около 128 ГБ памяти, а QLoRA укладывается примерно в 4,8 ГБ. Активации не учтены. При полном дообучении с Adam три четверти памяти занимает состояние оптимизатора; LoRA на базовой модели в 16 битах нужно около 17 ГБ, и почти всё это сами веса" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/memory-dark.png" width="760" alt="Полное дообучение Llama 3.1 8B требует около 128 ГБ памяти, а QLoRA укладывается примерно в 4,8 ГБ. Активации не учтены. При полном дообучении с Adam три четверти памяти занимает состояние оптимизатора; LoRA на базовой модели в 16 битах нужно около 17 ГБ, и почти всё это сами веса" loading="lazy">

Градиенты и состояние оптимизатора нужны только тем весам, которые обучаются. Если модель заморозить и обучать несколько миллионов новых параметров, в памяти останутся почти одни веса и активации. Да и веса можно сжать до 4 бит, так делает QLoRA.

С диском та же история. Дообучили модель на ста задачах — храните сто её копий. А с PEFT это одна модель и сто маленьких файлов, часто по нескольку мегабайт.

## Что общего у всех способов
{: id="one-idea-many-places-to-put-it"}

Предобученные веса замораживают. Обучают только небольшой набор параметров, либо новых, либо выбранных из старых. Если для задачи к модели добавили последние слои, *голову*, обучают и её.

Большинство способов и устроены похоже. Цзюньсянь Хэ с коллегами заметили, что все они прибавляют к скрытому состоянию модели поправку<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., &amp; Neubig, G. (2022). Towards a unified view of parameter-efficient transfer learning. ICLR.">4</a>]</sup>:

$$
h \leftarrow h + \Delta h ,
$$

где $$h$$ — какое-нибудь внутреннее представление модели, а $$\Delta h$$ поправка к нему.

Различаются способы тем, что именно обучают. Одни добавляют к модели новые параметры, другие выбирают часть старых. А третьи записывают поправку к весам покороче, например как произведение двух узких матриц<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Lialin, V., Deshpande, V., Yao, X., &amp; Rumshisky, A. (2023). Scaling down to scale up: a guide to parameter-efficient fine-tuning. arXiv:2303.15647.">5</a>]</sup>:

<img class="tfs-output" src="/assets/posts/adapters/ru/taxonomy.png" width="760" alt="Семейства способов экономного дообучения, как их видят Лялин с коллегами. Одни способы добавляют параметры (адаптеры, мягкие промпты, (IA)³, Ladder-Side Tuning), другие отбирают имеющиеся (BitFit, Attention Tuning, Diff-Pruning и прочие разреженные), третьи иначе записывают поправку (LoRA с её вариантами, KronA, Intrinsic-SAID). На пересечениях стоят гибриды, например Compacter, MAM Adapter и UniPELT" loading="lazy">

<p class="tfs-caption">Рисунок 2 из работы <a href="https://arxiv.org/abs/2303.15647">Lialin, Deshpande, Yao, Rumshisky, «Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning»</a> (версия 2, 2024), названия семейств переведены.</p>

## Адаптеры
{: id="adapters"}

Самый старый способ PEFT для трансформеров придумали Нил Хоулсби с коллегами<sup class="cite">[<a href="#ref-7" id="cite-6" data-ref="7" aria-label="Источник 7: Houlsby, N., et al. (2019). Parameter-efficient transfer learning for NLP. ICML.">7</a>]</sup>. В каждый слой они вставили маленькую сеть, *адаптер*, и обучали только её.

Посередине эта сеть узкая, поэтому такую форму называют бутылочным горлышком (bottleneck). Скрытое состояние из $$d$$ чисел она сжимает до $$b \ll d$$, пропускает через нелинейность, возвращает к прежнему размеру и прибавляет ко входу:

$$
\text{Adapter}(h) = h + W_{\text{up}} \, \sigma\!\left(W_{\text{down}} h + b_{\text{down}}\right) + b_{\text{up}} ,
$$

где матрица $$W_{\text{down}}$$ размером $$b \times d$$ сжимает, а $$W_{\text{up}}$$ размером $$d \times b$$ возвращает прежний размер. У bert-base $$d = 768$$, и при $$b = 64$$ в одном адаптере 99 136 параметров.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/bottleneck-light.png" width="760" alt="Адаптер сжимает 768 чисел до 64, а потом возвращает прежний размер. Между двумя матрицами стоит GELU, вторая матрица начинается с нуля, а само скрытое состояние h проходит мимо без изменений и складывается с поправкой на выходе" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/bottleneck-dark.png" width="760" alt="Адаптер сжимает 768 чисел до 64, а потом возвращает прежний размер. Между двумя матрицами стоит GELU, вторая матрица начинается с нуля, а само скрытое состояние h проходит мимо без изменений и складывается с поправкой на выходе" loading="lazy">

Само $$h$$ проходит мимо адаптера без изменений, это остаточная связь (residual, или skip connection). Если $$W_{\text{up}}$$ и $$b_{\text{up}}$$ начинаются с нулей, поправка сначала тоже нулевая, и на первом шаге модель считает в точности то же, что и без адаптера. А если начать с чего попало? Авторы предупреждают: «Если начальные значения слишком далеки от [тождественной функции], модель может так и не обучиться».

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

В каждый слой ставят по два адаптера, один после многоголового внимания, другой после полносвязного блока. Оба стоят до остаточной связи самого слоя и нормализации. В BERT из библиотеки Hugging Face последние проекции этих блоков называются `attention.output.dense` и `output.dense`. Заменим каждую парой, в которой сначала идёт она сама, а за ней адаптер:

```python
def add_adapters(model, bottleneck=64):
    for layer in model.bert.encoder.layer:
        # after attention and after the feed-forward block, before the residual and the layer norm
        for sub in (layer.attention.output, layer.output):
            sub.dense = nn.Sequential(sub.dense, Adapter(sub.dense.out_features, bottleneck))
```

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-sequential-light.png" width="760" alt="Два последовательных адаптера в слое BERT. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель выходит 2 379 264 параметра" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-sequential-dark.png" width="760" alt="Два последовательных адаптера в слое BERT. Один стоит после выходной проекции внимания W_o, другой после второй матрицы полносвязного блока W_2, оба перед остаточной связью и нормализацией. На всю модель выходит 2 379 264 параметра" loading="lazy">

Вместе с адаптерами авторы обучали и нормализации слоёв. На наборе тестов GLUE они отстали от полного дообучения не больше чем на 0,4 %, добавив на каждую задачу «всего 3,6 % параметров». Позже выяснилось, что хватает и половины адаптеров: качество то же, если оставить в слое один, после полносвязного блока<sup class="cite">[<a href="#ref-8" id="cite-7" data-ref="8" aria-label="Источник 8: Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., &amp; Gurevych, I. (2021). AdapterFusion: non-destructive task composition for transfer learning. EACL.">8</a>]</sup>.

### Параллельные адаптеры
{: id="parallel-adapters"}

Через адаптер Хоулсби проходят все данные слоя, поэтому его называют последовательным. Хэ с соавторами поставили адаптер рядом. *Параллельный адаптер* получает тот же вход, что и полносвязный блок, а свой результат, умноженный на константу $$s$$, прибавляет к выходу блока:

$$
y = \text{FFN}(x) + s \cdot W_{\text{up}} \, \sigma(W_{\text{down}} x) .
$$

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-parallel-light.png" width="760" alt="Параллельный адаптер в слое BERT. Он получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-parallel-dark.png" width="760" alt="Параллельный адаптер в слое BERT. Он получает тот же вход, что и полносвязный блок, а его выход, умноженный на s, прибавляется к выходу блока перед остаточной связью и нормализацией" loading="lazy">

Для этого придётся переписать выходной модуль BERT. Он получает и скрытое состояние полносвязного блока, и вход этого блока `x`:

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

Теперь адаптеру не надо ждать, пока посчитается полносвязный блок. Если железо умеет считать их одновременно, лишнего времени уходит меньше. По точности у Хэ параллельный вариант не уступал последовательному. Множитель $$s$$ подбирают, как любой гиперпараметр. Я взяла $$s = 4$$, как авторы в задаче на пересказ текстов и как библиотека AdapterHub по умолчанию.

## LoRA
{: id="lora"}

Любой адаптер добавляет модели вычислений, и после обучения они никуда не деваются. А от *LoRA* (low-rank adaptation, низкоранговая адаптация) лишних вычислений не остаётся<sup class="cite">[<a href="#ref-9" id="cite-8" data-ref="9" aria-label="Источник 9: Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. ICLR 2022.">9</a>]</sup>. (О линейной алгебре, на которой она построена, есть [отдельная статья](/blog/2024/lora-algorithm-for-llms/).)

При дообучении матрица весов $$W$$ превращается в $$W + \Delta W$$. Авторы LoRA предположили, что ранг у поправки $$\Delta W$$ низкий. Тогда её можно получить, умножив высокую узкую матрицу на низкую широкую:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A ,
$$

где $$W$$ размером $$d_{\text{out}} \times d_{\text{in}}$$ заморожена, у $$B$$ размер $$d_{\text{out}} \times r$$, у $$A$$ размер $$r \times d_{\text{in}}$$, а ранг $$r$$ маленький, например 8. Константа $$\alpha / r$$ задаёт масштаб поправки. Авторы хотели, чтобы при смене $$r$$ не приходилось заново подбирать скорость обучения. (Правда, высокие ранги с такой константой обучаются медленнее, об этом есть в статье о LoRA.)

Матрица $$A$$ сжимает любой вход до $$r$$ чисел, а матрица $$B$$ возвращает прежний размер. Поэтому изменить выход слоя LoRA может только в нескольких направлениях. Зато полная поправка к проекции $$768 \times 768$$ состоит из 589 824 чисел, а поправка ранга 8 из 12 288:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/lora-shapes-light.png" width="760" alt="Поправка LoRA такого же размера, как сама матрица, но получена из двух узких. Замороженная W, одна из проекций bert-base, состоит из 768×768, то есть из 589 824 чисел. ΔW = B A точно такая же, но это произведение матрицы B размером 768×8 и матрицы A размером 8×768, и обучать в них надо 12 288 чисел. Для наглядности узкие матрицы нарисованы вчетверо толще" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/lora-shapes-dark.png" width="760" alt="Поправка LoRA такого же размера, как сама матрица, но получена из двух узких. Замороженная W, одна из проекций bert-base, состоит из 768×768, то есть из 589 824 чисел. ΔW = B A точно такая же, но это произведение матрицы B размером 768×8 и матрицы A размером 8×768, и обучать в них надо 12 288 чисел. Для наглядности узкие матрицы нарисованы вчетверо толще" loading="lazy">

На большой модели разница огромная. Авторы LoRA пишут, что у GPT-3 175B обучаемых параметров стало в 10 000 раз меньше. Памяти видеокарт при обучении понадобилось 350 ГБ вместо 1,2 ТБ, а чекпойнт одной задачи занимает 35 МБ вместо 350 ГБ.

Начинается LoRA тоже с нулевой поправки: $$A$$ заполнена случайными числами, $$B$$ нулями, поэтому $$BA = 0$$.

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

В `forward` важен порядок действий: сначала `x @ A.T`, потом `@ B.T`. Тогда добавляется всего два умножения на узкие матрицы, а полную матрицу $$d \times d$$ можно вообще не вычислять.

В исходной статье LoRA добавляли к проекциям запросов и значений во внимании. Сделаем так же:

```python
def add_lora(model, r=8, alpha=16, targets=("query", "value")):
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        for name in targets:
            setattr(attention, name, LoRALinear(getattr(attention, name), r, alpha))
```

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-lora-light.png" width="760" alt="LoRA на проекциях запросов и значений в слое BERT. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-lora-dark.png" width="760" alt="LoRA на проекциях запросов и значений в слое BERT. Рядом с каждой из двух замороженных матриц идёт низкоранговый путь B A, в котором 12 288 параметров против 589 824 в самой матрице" loading="lazy">

Самое удобное в LoRA — это метод `merge`. После обучения $$\frac{\alpha}{r} BA$$ становится обычной матрицей того же размера, что и $$W$$. Прибавьте её к $$W$$ один раз, и модель снова считает столько же, сколько до дообучения. В моём опыте выходы классификатора после слияния изменились самое большее на $$2{,}1 \times 10^{-6}$$, а это погрешность округления в 32-битной арифметике.

### Правда ли, что ранг поправки низкий?
{: id="is-the-update-really-low-rank"}

Это нетрудно проверить. Я дообучила BERT целиком, взяла изменение каждой матрицы запросов и значений, $$\Delta W = W_{\text{после}} - W_{\text{до}}$$, и нашла его сингулярные числа. Они говорят, насколько сильно изменение действует вдоль каждого из своих независимых направлений. Чем большая доля $$\|\Delta W\|^2$$ приходится на первые $$k$$ направлений, тем лучше поправку приближает матрица ранга $$k$$:

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/spectrum-light.png" width="760" alt="На первые 8 сингулярных направлений приходится 37 % поправки (медиана), а у случайной матрицы 4 %. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения; тонкими линиями показаны отдельные матрицы, жирной медиана, пунктиром случайная матрица того же размера" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/spectrum-dark.png" width="760" alt="На первые 8 сингулярных направлений приходится 37 % поправки (медиана), а у случайной матрицы 4 %. Взяты матрицы запросов и значений всех 12 слоёв после полного дообучения; тонкими линиями показаны отдельные матрицы, жирной медиана, пунктиром случайная матрица того же размера" loading="lazy">

Не особенно. На шум поправка не похожа, но и низкоранговой её не назовёшь. Чтобы набрать 90 %, нужны 193 направления (это медиана, у отдельных матриц от 28 до 228). Случайному шуму понадобилось бы 392.

<p class="takeaway" markdown="1">При полном дообучении поправка приходится на множество направлений, но задаче столько не нужно. В опыте ниже LoRA с рангом 8 отстала от него совсем немного.</p>

### QLoRA
{: id="qlora"}

В QLoRA обучаемые матрицы хранят в 16 битах, а замороженную базовую модель сжимают до 4<sup class="cite">[<a href="#ref-2" id="cite-9" data-ref="2" aria-label="Источник 2: Dettmers, T., Pagnoni, A., Holtzman, A., &amp; Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. NeurIPS.">2</a>]</sup>. Такое округление весов называют квантованием. Ошибка от него попадает в прямой проход, но от шага к шагу не копится, потому что базовые веса только читают и никогда не обновляют.

Просто так до 4 бит не сожмёшь, понадобился новый формат чисел, *NF4*. Уровни в нём расставлены по квантилям нормального распределения: гуще там, где обученных весов больше. *Двойное квантование* (double quantization) сжимает ещё и множители, по которым эти числа переводят обратно в веса, это экономит около 0,37 бита на параметр. А *страничные оптимизаторы* (paged optimizers) переносят состояние оптимизатора в память процессора, когда у видеокарты вот-вот кончится своя.

Ещё авторы QLoRA обнаружили, что LoRA догоняет полное дообучение, только если добавить её ко всем линейным слоям в блоках трансформера. А ранг $$r$$ мало на что влиял.

## (IA)³ усиливает и ослабляет признаки
{: id="ia-rescaling-instead-of-adding"}

Можно ничего не прибавлять, а умножать. (IA)³ выучивает для каждого слоя три вектора и поэлементно умножает на них ключи, значения и скрытые активации полносвязного блока<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Liu, H., et al. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. NeurIPS.">10</a>]</sup>:

$$
\text{softmax}\!\left(\frac{Q \, (l_k \odot K)^\top}{\sqrt{d_k}}\right) (l_v \odot V), \qquad (l_{ff} \odot \gamma(W_1 x)) \, W_2 .
$$

Сначала все три вектора состоят из единиц и ничего не меняют. При обучении одни числа становятся больше единицы и усиливают свой признак, другие меньше и ослабляют его.

Отсюда и название, «Infused Adapter by Inhibiting and Amplifying Inner Activations». Буквы IA встречаются в нём трижды, потому и куб.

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

В bert-base это $$768 + 768 + 3072 = 4608$$ чисел на слой и 55 296 на всю модель, около 0,05 % её параметров. После обучения на эти векторы можно умножить сами веса, потому что $$l \odot (W x) = (l \odot W) x$$, и лишних вычислений не останется, как и с LoRA. Вектор $$l_{ff}$$ стоит после GELU, поэтому на него умножают следующую матрицу, $$W_2$$.

## BitFit обучает только смещения
{: id="bitfit-train-the-biases"}

BitFit ничего к модели не добавляет. Он обучает то, что в ней уже есть, векторы смещений (bias) во всех линейных слоях и нормализациях<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Ben Zaken, E., Ravfogel, S., &amp; Goldberg, Y. (2022). BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models. ACL.">11</a>]</sup>. Смещение прибавляет к выходу слоя один и тот же вектор, каким бы ни был токен. Поэтому сдвинуть представления BitFit может, а изменить то, как слой смешивает свои входы, уже нет.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-bitfit-light.png" width="760" alt="BitFit обучает в слое BERT только векторы смещений. Метки +b стоят у линейных слоёв и нормализаций; на весь энкодер bert-base таких параметров 101 376" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-bitfit-dark.png" width="760" alt="BitFit обучает в слое BERT только векторы смещений. Метки +b стоят у линейных слоёв и нормализаций; на весь энкодер bert-base таких параметров 101 376" loading="lazy">

```python
def bitfit(model):
    for name, p in model.bert.named_parameters():
        if name.endswith("bias"):
            p.requires_grad = True
```

В слоях энкодера 101 376 смещений, ещё 768 стоят в нормализации эмбеддингов. Всего 102 144 числа, меньше 0,1 % модели.

## Настройка промпта и префикса
{: id="prompt-tuning-and-prefix-tuning"}

До сих пор мы меняли то, что слой вычисляет. Два следующих способа меняют то, что он получает.

При *настройке промпта* (prompt tuning) ко входу приписывают несколько выученных векторов<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Lester, B., Al-Rfou, R., &amp; Constant, N. (2021). The power of scale for parameter-efficient prompt tuning. EMNLP.">12</a>]</sup>. Эмбеддинги обычного промпта берут из таблицы по номерам токенов. А в мягком промпте (soft prompt) эмбеддинги сами стали параметрами. Обучение может увести их в любую точку пространства, даже туда, где никаких слов нет.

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

Промпт вставлен после `[CLS]`, потому что ответ BERT берут из первой позиции. Двадцать векторов по 768 чисел дают 15 360 параметров, намного меньше, чем у любого другого способа в этой статье. Для маленькой модели это слишком мало. На моделях T5 разного размера настройка промпта догнала полное дообучение, только когда сама модель выросла до нескольких миллиардов параметров.

При *настройке префикса* (prefix tuning) выучивают ключи и значения, причём для каждого слоя свои<sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Li, X. L., &amp; Liang, P. (2021). Prefix-tuning: optimizing continuous prompts for generation. ACL-IJCNLP.">13</a>]</sup>. Внимание получает $$p$$ добавочных пар «ключ и значение», как если бы в этом слое перед входом стояло ещё $$p$$ токенов:

$$
\text{head} = \text{softmax}\!\left(\frac{Q \, [P_k ; K]^\top}{\sqrt{d_k}}\right) [P_v ; V] ,
$$

где $$[\,\cdot\,;\,\cdot\,]$$ ставит выученные строки $$P_k, P_v$$ перед настоящими ключами и значениями. Запросы по-прежнему берут только от настоящих токенов.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/map-prefix-light.png" width="760" alt="Настройка префикса добавляет вниманию в слое BERT 20 ключей и значений. У каждого слоя они свои и обучаются свободно, а внимание работает так, как если бы перед входом стояло ещё 20 токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/map-prefix-dark.png" width="760" alt="Настройка префикса добавляет вниманию в слое BERT 20 ключей и значений. У каждого слоя они свои и обучаются свободно, а внимание работает так, как если бы перед входом стояло ещё 20 токенов" loading="lazy">

Веса внимания теперь делятся между текстом и префиксом. Поэтому в записи Хэ получается смесь, $$(1-\lambda) h + \lambda \Delta h$$, где $$\lambda$$ — доля, которая досталась префиксу.

В свежих версиях `transformers` можно зарегистрировать под своим именем собственную функцию внимания. Наша ставит префикс слоя перед его ключами и значениями, а дальше вызывает стандартную реализацию:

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

И не забудьте вторую регистрацию, через `AttentionMaskInterface`. Без неё модель перестанет маскировать заполнители (padding), и никакой ошибки вы не увидите.

Я обучала векторы префикса напрямую. У авторов способа так выходило неустойчиво, поэтому они получали эти векторы из небольшого многослойного перцептрона. А после обучения перцептрон выбрасывали.

## Compacter и произведения Кронекера
{: id="compacter-adapters-built-from-kronecker-products"}

Compacter — это тот же адаптер, только обе его матрицы сжаты ещё сильнее<sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Karimi Mahabadi, R., Henderson, J., &amp; Ruder, S. (2021). Compacter: efficient low-rank hypercomplex adapter layers. NeurIPS.">14</a>]</sup>. Каждую собирают как сумму *произведений Кронекера*. В произведении $$A \otimes B$$ на месте каждого числа $$a_{ij}$$ матрицы $$A$$ стоит целый блок, матрица $$B$$, умноженная на это число. Из матриц $$m \times n$$ и $$p \times q$$ получается матрица $$mp \times nq$$.

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/kronecker-light.png" width="760" alt="Произведение Кронекера складывает из двух маленьких матриц одну большую. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/kronecker-dark.png" width="760" alt="Произведение Кронекера складывает из двух маленьких матриц одну большую. Матрица A размером 2×2 и матрица B размером 3×4 и ранга 1 дают матрицу 6×8 из четырёх блоков, и каждый блок повторяет B, умноженную на одно число из A" loading="lazy">

Каждая матрица адаптера в Compacter записана так:

$$
W = \sum_{i=1}^{n} A_i \otimes B_i ,
$$

и чисел в этой записи совсем мало. Матрицы $$A_i$$ размером $$n \times n$$ у всех адаптеров модели общие, в них хранится то, что одинаково во всех слоях. А у каждой $$B_i$$ ранг равен единице, $$B_i = s_i t_i^\top$$, и вместо неё можно хранить всего два вектора.

В моём опыте адаптер сжимает вход до 48 чисел. При $$n = 4$$ его сжимающей матрице нужно 816 параметров вместо 36 864, если не считать смещений и общих $$A_i$$. Авторы пишут, что на T5-base Compacter не уступает на GLUE полному дообучению, хотя обучает 0,073 % параметров. А в Compacter++, где на слой только один адаптер, и вовсе 0,047 %.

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

В остальном адаптер прежний, просто вместо двух слоёв `nn.Linear` в нём стоят два `PHMLinear`. Во втором из них $$s_i$$ начинаются с нулей, так что и этот адаптер сначала ничего не меняет.

## Одна задача, десять способов
{: id="the-same-task-ten-ways"}

Задача называется SST-2: по фразе из кинорецензии надо решить, хвалят фильм или ругают<sup class="cite">[<a href="#ref-6" id="cite-15" data-ref="6" aria-label="Источник 6: Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. EMNLP.">6</a>]</sup>. Условия у всех одинаковые: 10 000 обучающих предложений, три эпохи и три запуска с разными зёрнами генератора случайных чисел. Скорость обучения для каждого способа я брала из диапазона, указанного в статье о нём.

Классификационную голову поверх BERT обучают во всех запусках. В ней около 592 тысяч параметров, вдвое больше, чем добавляет LoRA, поэтому на рисунке и в таблице она не посчитана. Модули те же, что вы видели выше, а обучалось всё на видеокарте T4 в Kaggle ([experiment.py](https://github.com/mlsamurai/articles/tree/main/adapters/experiment.py)).

<img class="tfs-figure tfs-light" src="/assets/posts/adapters/ru/results-light.png" width="760" alt="LoRA и адаптеры почти догнали полное дообучение, а настройка промпта дала не больше, чем одна классификационная голова. Точность на валидационных данных SST-2 у полного дообучения 91,4 %, у LoRA с её 294 912 параметрами 90,9 %, у последовательных адаптеров 90,9 %, у параллельных 90,8 %, у BitFit 90,2 %, у Compacter 90,0 %, у (IA)³ 89,6 %, у настройки префикса 88,3 %, у одной головы 85,9 %, у настройки промпта 85,5 %" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/adapters/ru/results-dark.png" width="760" alt="LoRA и адаптеры почти догнали полное дообучение, а настройка промпта дала не больше, чем одна классификационная голова. Точность на валидационных данных SST-2 у полного дообучения 91,4 %, у LoRA с её 294 912 параметрами 90,9 %, у последовательных адаптеров 90,9 %, у параллельных 90,8 %, у BitFit 90,2 %, у Compacter 90,0 %, у (IA)³ 89,6 %, у настройки префикса 88,3 %, у одной головы 85,9 %, у настройки промпта 85,5 %" loading="lazy">

| способ | обучается помимо головы | точность, % (3 запуска) | время запуска | пик памяти GPU |
|---|---|---|---|---|
| полное дообучение | все 109 млн | 91,4 (91,2–91,9) | 97 с | 2,28 ГиБ |
| LoRA, q и v, r = 8 | 294 912 (0,27 %) | 90,9 (90,3–91,5) | 48 с | 1,26 ГиБ |
| последовательные адаптеры, 2 на слой | 2 379 264 (2,13 %) | 90,9 (90,5–91,3) | 50 с | 1,28 ГиБ |
| параллельные адаптеры, 1 на слой | 1 189 632 (1,07 %) | 90,8 (90,6–90,9) | 45 с | 1,19 ГиБ |
| BitFit | 102 144 (0,09 %) | 90,2 (89,8–90,5) | 44 с | 1,20 ГиБ |
| Compacter | 58 816 (0,05 %) | 90,0 (89,2–90,5) | 110 с | 1,25 ГиБ |
| (IA)³ | 55 296 (0,05 %) | 89,6 (89,1–90,4) | 55 с | 1,44 ГиБ |
| настройка префикса | 368 640 (0,34 %) | 88,3 (87,7–88,8) | 44 с | 1,22 ГиБ |
| только голова | ничего | 85,9 (84,7–86,7) | 22 с | 0,53 ГиБ |
| настройка промпта | 15 360 (0,01 %) | 85,5 (84,7–86,0) | 60 с | 1,35 ГиБ |

BitFit, Compacter и (IA)³ потеряли примерно один-два пункта, настройка префикса три. Одним числом параметров этого не объяснить, ведь у префикса их больше, чем у LoRA. А настройка промпта не дала ничего сверх того, что даёт одна голова. Этого и следовало ждать, до миллиардов параметров bert-base далеко.

Если не считать запусков с одной головой, памяти в пике понадобилось на треть, а то и почти вдвое меньше, чем при полном дообучении. График в начале статьи обещал больше, но в нём не учтены активации. А у bert-base всего 109 миллионов параметров, и активации одного батча занимают примерно столько же места, сколько состояние оптимизатора. Заморозить веса тут мало, активации всё равно нужны, пока градиент идёт через весь энкодер.

Времени у большинства ушло примерно вдвое меньше. А Compacter обучался дольше, чем вся модель целиком, потому что на каждом шаге заново собирает матрицы из произведений Кронекера. Вот вам и экономное дообучение.

Порядок соседних строк мало что значит. Модель здесь одна, задача одна, запусков по три, а скорости обучения взяты из статей без подбора под каждый способ. Да и диапазоны у лучших большей частью пересекаются.

## Какую библиотеку взять и чего ждать от LoRA
{: id="in-practice"}

В настоящих проектах эти модули никто не пишет вручную. В библиотеке [`peft`](https://huggingface.co/docs/peft) от Hugging Face есть большинство из них, и вызывают их одинаково:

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

Чтобы добавить LoRA ко всем линейным слоям, как в QLoRA, укажите `target_modules="all-linear"`.

Адаптеры, настройка префикса, Compacter и их сочетания есть в другой библиотеке, [`adapters`](https://docs.adapterhub.ml) от AdapterHub. Она пришла на смену `adapter-transformers`:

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

Если задач много, поправки можно и не прибавлять к весам. Базовая модель у них общая, поэтому в памяти держат сразу множество адаптеров и к каждому запросу применяют свой. S-LoRA обслуживает так тысячи адаптеров LoRA на одной видеокарте<sup class="cite">[<a href="#ref-16" id="cite-16" data-ref="16" aria-label="Источник 16: Sheng, Y., et al. (2023). S-LoRA: serving thousands of concurrent LoRA adapters. MLSys 2024.">16</a>]</sup>, умеет это и сервер [vLLM](https://docs.vllm.ai/en/latest/features/lora.html).

Но LoRA хороша не всегда. Дэн Бидерман с соавторами учили Llama-2-7B программированию и математике. При полном дообучении ранг изменений выходил в 10–100 раз выше, чем у LoRA с обычными настройками. Новую область LoRA усваивала хуже, хотя и старое забывала меньше<sup class="cite">[<a href="#ref-15" id="cite-17" data-ref="15" aria-label="Источник 15: Biderman, D., et al. (2024). LoRA learns less and forgets less. TMLR.">15</a>]</sup>.

Если модель учат выполнять указания в узкой области, LoRA чаще всего выгодна. На моей задаче она потеряла полпункта точности, зато сберегла половину времени и 45 % памяти, а после слияния модель работает с прежней скоростью. А если модель должна освоить новую область знаний и предобучение надо продолжить, берите полное дообучение.

## Источники
{: id="references"}

1. {:#ref-1} Aghajanyan, A., Zettlemoyer, L., & Gupta, S. (2021). [Intrinsic dimensionality explains the effectiveness of language model fine-tuning](https://arxiv.org/abs/2012.13255). *ACL-IJCNLP*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: efficient finetuning of quantized LLMs](https://arxiv.org/abs/2305.14314). *NeurIPS*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020). [ZeRO: memory optimizations toward training trillion parameter models](https://arxiv.org/abs/1910.02054). *SC20*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., & Neubig, G. (2022). [Towards a unified view of parameter-efficient transfer learning](https://arxiv.org/abs/2110.04366). *ICLR*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Lialin, V., Deshpande, V., Yao, X., & Rumshisky, A. (2023). [Scaling down to scale up: a guide to parameter-efficient fine-tuning](https://arxiv.org/abs/2303.15647). arXiv:2303.15647. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Socher, R., et al. (2013). [Recursive deep models for semantic compositionality over a sentiment treebank](https://aclanthology.org/D13-1170/). *EMNLP*. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Houlsby, N., et al. (2019). [Parameter-efficient transfer learning for NLP](https://arxiv.org/abs/1902.00751). *ICML*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., & Gurevych, I. (2021). [AdapterFusion: non-destructive task composition for transfer learning](https://arxiv.org/abs/2005.00247). *EACL*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Hu, E. J., et al. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Liu, H., et al. (2022). [Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning](https://arxiv.org/abs/2205.05638). *NeurIPS*. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Ben Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). [BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models](https://arxiv.org/abs/2106.10199). *ACL*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). *EMNLP*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). *ACL-IJCNLP*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Karimi Mahabadi, R., Henderson, J., & Ruder, S. (2021). [Compacter: efficient low-rank hypercomplex adapter layers](https://arxiv.org/abs/2106.04647). *NeurIPS*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Biderman, D., et al. (2024). [LoRA learns less and forgets less](https://arxiv.org/abs/2405.09673). *TMLR*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Sheng, Y., et al. (2023). [S-LoRA: serving thousands of concurrent LoRA adapters](https://arxiv.org/abs/2311.03285). *MLSys 2024*. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Библиотеки: [Hugging Face peft](https://huggingface.co/docs/peft), [AdapterHub adapters](https://docs.adapterhub.ml), [vLLM LoRA adapters](https://docs.vllm.ai/en/latest/features/lora.html).
{: .tfs-refs}

Опыт со всеми способами и рисунки к статье лежат в папке [articles/adapters](https://github.com/mlsamurai/articles/tree/main/adapters).

{% endraw %}
