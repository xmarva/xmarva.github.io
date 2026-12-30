---
layout: term
permalink: /ru/glossary/pretraining/
term: pretraining
title: "Предобучение"
aka: "Pretraining, предварительное обучение"
seo_title: "Предобучение, как языковая модель учится по текстам"
seo_description: "Что такое предобучение языковой модели, почему ему не нужна разметка, как любой текст становится упражнением и что идёт следом. С моделью на Python."
answer: "Предобучение — это первый и самый долгий этап в жизни языковой модели. Модель читает огромное количество текста и в каждом месте предсказывает, что будет дальше. Верный ответ всегда есть в самом тексте, поэтому готовить его не нужно. Так модель усваивает орфографию, грамматику, факты и способы рассуждать. После этого она может продолжить любой текст, но ещё не умеет отвечать на вопросы, как помощник."
draw:
  label: "Ошибка небольшой модели, которая читает справочник языка Python. 4,95 в начале, 1,96 после 100 шагов, 1,26 после 300 и 1,09 после 1000."
  rows:
    - { name: "в начале", width: 100, text: "4,95", rest: true }
    - { name: "100 шагов", width: 40, text: "1,96" }
    - { name: "300 шагов", width: 25, text: "1,26" }
    - { name: "1000 шагов", width: 22, text: "1,09" }
  note: "Как уменьшается ошибка, пока небольшая модель читает справочник языка Python и предсказывает следующий символ. Чем меньше ошибка, тем большую вероятность модель дала символу, который стоял там на самом деле."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как устроено предобучение больших моделей и сколько оно стоит"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Модель, которую предобучили на одних шахматных партиях"
sources:
  - "Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). [Training compute-optimal large language models](https://arxiv.org/abs/2203.15556). NeurIPS."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
near: [supervised-fine-tuning, fine-tuning, masked-language-modelling, cross-entropy]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-pretraining.png
og_image_alt: "Предобучение, как языковая модель учится по текстам"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Упражнение из любого текста

Возьмём предложение «Кошка сидит на коврике» и скроем конец. Что идёт после «Кошка сидит на»? Модель даёт вероятности всем возможным продолжениям, потом видит настоящее, и её веса, то есть числа, с которыми она считает, немного поправляют, чтобы в следующий раз верное слово получило больше.

Такое упражнение даёт каждое место в тексте. Книга из ста тысяч слов — это сто тысяч упражнений, и учитель, который бы их проверял, не нужен. Это называется самообучением, по-английски *self-supervised learning*.

## Модель, которая учится писать с нуля

Возьмём небольшую модель и справочник языка Python на английском, 550 тысяч символов. Это рекуррентная нейросеть, программа, которая учится на примерах. Она читает текст символ за символом и хранит краткую сводку прочитанного. В каждом месте она предсказывает следующий символ. Один шаг — это одна поправка её весов. На шагах 0, 100, 300 и 1000 попросим её саму написать шестьдесят символов.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from torch import nn

text = " ".join(" ".join(topics.values()).split())
letters = sorted(set(text))
data = torch.tensor([letters.index(c) for c in text])
print(f"{len(text):,} characters")

class Model(nn.Module):  # reads character by character, guesses the next one
    def __init__(self):
        super().__init__()
        self.vectors = nn.Embedding(len(letters), 64)
        self.memory = nn.GRU(64, 256, batch_first=True)
        self.scores = nn.Linear(256, len(letters))

    def forward(self, ids, state=None):
        out, state = self.memory(self.vectors(ids), state)
        return self.scores(out), state

def write(model, count=60):
    ids, state, result = data[:1].view(1, 1), None, ""
    for _ in range(count):
        scores, state = model(ids, state)
        ids = torch.multinomial((scores[0, -1] / 0.7).softmax(dim=-1), 1).view(1, 1)
        result += letters[ids]
    return result

torch.manual_seed(0)
model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
for step in range(1001):
    starts = torch.randint(0, len(data) - 101, (32,))
    part = torch.stack([data[s:s + 101] for s in starts])
    scores, _ = model(part[:, :-1])
    loss = nn.functional.cross_entropy(scores.flatten(0, 1), part[:, 1:].flatten())
    if step in (0, 100, 300, 1000):
        with torch.no_grad():
            print(f"step {step:4}  error {loss:.2f}  {write(model)}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<pre class="gl-out gl-told" markdown="0"><code>550,396 characters
step    0  error 4.95   &amp;WFﬁसሴU!⁻٩XCtᶻ5t—٣*%⁻Oﬁ*t5µᵗ–ß١jlBiNⁿ,Nᵒ٦n=j41ₙ[O.ˡ٠n”B3'3u
step  100  error 1.96  ‘”– resel0, be the varion the use ay the the tule and to tre
step  300  error 1.26  he the the buals the dictionary betron’s context found to th
step 1000  error 1.09  he subject can be used with the corresponding operands of co</code></pre>

В каждой строке номер шага (*step*), ошибка (*error*) и то, что написала модель. Ошибка — это [кросс-энтропия](/glossary/cross-entropy/), она тем меньше, чем большую вероятность модель даёт верному символу.

Сначала она печатает случайные знаки. После 100 шагов пробелы уже стоят как в настоящем тексте, и появляются короткие английские слова, *the* и *to*. После 300 шагов встречается *dictionary*, «словарь». После 1000 шагов получается фраза в духе справочника, *can be used with the corresponding operands of*, «может использоваться с соответствующими операндами». В самом справочнике её нет, модель составила её сама. Никто не говорил модели, что такое слово.

Программа работает около минуты. Большие модели делают то же самое, только в огромных масштабах.

## Масштаб

GPT-2 в 2019 году училась на 40 гигабайтах текста. Самая большая Llama 3.1 в 2024 году прочла 15,6 триллиона токенов, то есть слов и кусочков слов. Человеку, который читает по четыре слова в секунду и не спит, понадобилось бы около ста тысяч лет.

Большая часть текстов — это страницы из интернета, и их нужно чистить. Убирают повторы, рекламу и спам, потому что модель учится и на них.

Чем больше модель, тем больше ей нужно текста, а какое-то время модели росли быстрее, чем количество текста для них. В 2022 году исследователи из DeepMind обучили Chinchilla, которая была в четыре раза меньше их прежней модели, Gopher, но прочла в несколько раз больше текста. Она оказалась лучше. Значит, большой Gopher текста не хватило.

## Что получается и что идёт дальше

Результат предобучения называют базовой моделью. Она продолжает текст и не ведёт беседу. На вопрос «Какая столица у Германии?» она может ответить ещё одним вопросом, как будто продолжает их список.

Чтобы получился помощник, модели показывают примеры хороших ответов, это называется [обучением на примерах ответов](/glossary/supervised-fine-tuning/). Затем её учат по предпочтениям людей. Человек сравнивает два ответа и выбирает лучший, а модель учится давать такие. Один из таких способов — [RLHF](/glossary/rlhf/). Текста на этих этапах нужно гораздо меньше, но опираются они на всё, что выучено на первом.

По той же причине готовую базовую модель стоит брать, даже если ваша задача маленькая. В [нашем уроке](/blog/2026/transformer-architectures-01-bert/#8-fine-tuning-and-what-pre-training-is-worth) видно, сколько теряет модель, если начинает без предобучения.
