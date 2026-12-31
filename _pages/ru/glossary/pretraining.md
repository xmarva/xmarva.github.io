---
layout: term
permalink: /ru/glossary/pretraining/
term: pretraining
title: "Предобучение"
aka: "Pretraining, предварительное обучение"
seo_title: "Предобучение, как языковая модель учится по текстам"
seo_description: "Что такое предобучение языковой модели, почему ему не нужна разметка, как любой текст становится упражнением и что идёт следом. С моделью на Python."
answer: "Предобучение — это первый и самый долгий этап обучения языковой модели. Она читает горы текста и в каждом месте угадывает, что будет дальше, а верный ответ уже стоит в самом тексте. Так модель усваивает орфографию, грамматику, факты и способы рассуждать. После этого она продолжит любой текст, но отвечать на вопросы, как помощник, ещё не умеет."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/pretraining.liquid %}

## Почему здесь не нужен учитель

Закройте ладонью последнее слово в предложении «Кошка сидит на коврике» и спросите модель, что там. Она раздаст вероятности всем возможным продолжениям. Потом ладонь убирают, и веса модели, то есть числа, с которыми она считает, немного поправляют, чтобы в следующий раз верному слову досталось больше.

Так можно закрывать и открывать каждое слово подряд. Книга из ста тысяч слов превращается в сто тысяч упражнений, и проверять их незачем, ответ напечатан тут же. Такой способ называют самообучением, по-английски *self-supervised learning*.

## Как модель учится писать с нуля

Обучим небольшую рекуррентную нейросеть. Она читает текст символ за символом, держит в памяти краткую сводку прочитанного и в каждом месте предсказывает следующий символ. Книга у неё одна, справочник языка Python на английском, 550 тысяч символов. Шагом называют одну поправку весов, и на шагах 0, 100, 300 и 1000 мы попросим модель саму написать шестьдесят символов.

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

Слева номер шага (*step*) и ошибка (*error*), справа то, что модель написала. Ошибка здесь — это [кросс-энтропия](/glossary/cross-entropy/), она тем меньше, чем большую вероятность получил верный символ.

На нулевом шаге по клавиатуре как будто прошлась та самая кошка. После 100 шагов пробелы уже стоят как в настоящем тексте, и попадаются короткие английские слова, *the* и *to*. После 300 встречается *dictionary*, «словарь». А после 1000 выходит фраза в духе справочника, *can be used with the corresponding operands of*, «может использоваться с соответствующими операндами». В самом справочнике её нет. Модель составила её сама, хотя никто не объяснял ей даже, что такое слово.

Вся программа работает около минуты. Большие модели заняты тем же самым, только масштаб у них другой.

## Сколько текста читает большая модель

GPT-2 в 2019 году училась на 40 гигабайтах текста. Самая большая Llama 3.1 в 2024 году прочла 15,6 триллиона [токенов](/glossary/token/), то есть слов и кусочков слов. Человеку, который читает по четыре слова в секунду и не спит, понадобилось бы около ста тысяч лет.

Берут эти тексты в основном из интернета, и сначала их чистят от повторов, рекламы и спама. Модель учится на всём, что ей дали, и спам усвоит так же прилежно, как всё остальное.

Чем больше модель, тем больше текста ей нужно, но какое-то время модели росли быстрее, чем их кормили. В 2022 году исследователи из DeepMind обучили Chinchilla. Она была в четыре раза меньше их прежней модели, Gopher, но прочла в несколько раз больше текста и оказалась лучше. Значит, прежней модели текста не хватило.

## Почему базовая модель ещё не помощник

Результат предобучения называют базовой моделью. Она умеет продолжать текст, а вести беседу её никто не учил. На вопрос «Какая столица у Германии?» она может ответить ещё одним вопросом, как будто перед ней список для викторины.

Беседе её учат потом. Сначала показывают примеры хороших ответов, это называется [обучением на примерах ответов](/glossary/supervised-fine-tuning/). Затем учат по предпочтениям людей: человек сравнивает два ответа и выбирает лучший, а модель привыкает давать такие. Один из таких способов — [RLHF](/glossary/rlhf/). Текста здесь нужно гораздо меньше, ведь модель опирается на всё, что выучила раньше.

По той же причине готовую базовую модель стоит брать, даже если ваша задача маленькая. В [нашем уроке](/blog/2026/transformer-architectures-01-bert/#8-fine-tuning-and-what-pre-training-is-worth) видно, сколько теряет модель, если начинает без предобучения.
