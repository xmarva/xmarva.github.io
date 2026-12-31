---
layout: term
permalink: /ru/glossary/speculative-decoding/
term: speculative-decoding
title: "Спекулятивное декодирование"
aka: "Speculative decoding, декодирование с черновиком"
seo_title: "Спекулятивное декодирование, быстрее без потери качества"
seo_description: "При спекулятивном декодировании черновик пишут дёшево, а большая модель проверяет его за один запуск. Почему текст не портится, рабочий пример на Python."
answer: "Спекулятивное декодирование — это способ ускорить языковую модель, не ухудшая её текст. Обычно большую модель запускают ради каждого нового слова. Здесь несколько слов вперёд предлагает кто-то дешёвый, например маленькая модель, а большая проверяет их все за один запуск. Слова, которые она написала бы сама, остаются, а всё, начиная с первой ошибки, выбрасывают. Ответ часто получается в два-три раза быстрее."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Откуда берётся ускорение и кто пишет черновики"
sources:
  - "Leviathan, Y., Kalman, M., & Matias, Y. (2022). [Fast inference from transformers via speculative decoding](https://arxiv.org/abs/2211.17192). ICML 2023."
  - "Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J. (2023). [Accelerating large language model decoding with speculative sampling](https://arxiv.org/abs/2302.01318). arXiv."
near: [greedy-decoding, kv-cache, prefill, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-speculative-decoding.png
og_image_alt: "Спекулятивное декодирование, быстрее без потери качества"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/speculative-decoding.liquid %}

## Почему проверять быстрее, чем писать

Языковая модель пишет [токен](/glossary/token/) за токеном, по слову или кусочку слова. Ради каждого она заново читает из памяти все свои веса, числа, которые выучила. В большой модели их десятки гигабайт, и чтение занимает больше времени, чем сами вычисления.

Если же дать ей сразу несколько токенов, веса хватит прочитать один раз. Поэтому проверить пять предложенных токенов почти так же быстро, как написать один. Нужен только кто-то, кто их предложит.

## Как большая модель проверяет черновик

Пусть уже написано «Столица Франции — это», а черновик предлагает «Париж , и этот город». Большая модель читает его целиком и после каждого токена сообщает, что написала бы сама.

| Черновик | Большая модель | Итог |
|---|---|---|
| Париж | Париж | остаётся |
| , | , | остаётся |
| и | и | остаётся |
| этот | он | выброшен, вместо него «он» |
| город | | выброшен без проверки |

За один запуск текст вырос на четыре токена вместо одного. Последний из них, «он», большая модель написала сама. Поэтому даже с негодным черновиком запуск не пропадает, один верный токен он даст всегда.

## Черновик без второй модели

Черновик можно сделать и вовсе без модели, ведь в тексте часто повторяются одни и те же фразы. Наша программа смотрит на два последних токена, находит такие же два раньше в тексте и предлагает пять токенов, которые шли там следом.

Проверять черновики будет GPT-2, небольшая языковая модель 2019 года, которая здесь всегда берёт самый вероятный токен. Она продолжает два текста, кусок справочника языка Python (*the manual*) и начало рассказа о гавани (*a story*).

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def draft(text, count=5):  # a cheap guess: what came after the same two tokens earlier
    for i in range(len(text) - 3, -1, -1):
        if text[i:i + 2] == text[-2:]:
            return text[i + 2:i + 2 + count]
    return []

@torch.no_grad()
def write(prompt, new, guess):
    text, passes = list(prompt), 0
    while len(text) < len(prompt) + new:
        ahead = draft(text) if guess else []
        best = gpt2(torch.tensor([text + ahead])).logits[0].argmax(-1).tolist()
        passes += 1
        place = len(text) - 1          # here is the model's own next token
        for token in ahead:
            if best[place] != token:   # the first mistake, the rest is thrown away
                break
            text.append(token)
            place += 1
        text.append(best[place])       # one token of the model itself is always right
    return text[len(prompt):len(prompt) + new], passes

manual = tokenizer.encode(topics["while"] + topics["for"])[:400]
story = tokenizer.encode("The harbour was quiet that morning. Three boats had gone out before dawn, "
                         "and nobody expected them back until evening. An old man sat on the wall")
for name, prompt in (("the manual", manual), ("a story", story)):
    plain, passes = write(prompt, 60, guess=False)
    fast, fewer = write(prompt, 60, guess=True)
    print(f"{name:11} passes of the model {passes} and {fewer}, the same text {plain == fast}")
```

<pre class="gl-out" markdown="0"><code>the manual  passes of the model 60 and 27, the same text True
a story     passes of the model 60 and 38, the same text True</code></pre>

Сначала напечатано число запусков (*passes of the model*) без черновика и с ним, потом совпал ли текст (*the same text*), *True* значит «да». Справочнику хватило 27 запусков вместо 60, потому что в нём много повторов и черновики часто оказывались верными.

У рассказа в первых предложениях повторов нет, а запусков всё равно понадобилось только 38. Помогла сама GPT-2. Она начала твердить, что «старик был человеком того же возраста, что и молодой человек» (этот текст программа не печатает), и черновики стали подходить.

## Кто пишет черновики

- **Маленькая модель той же семьи.** Например, модель с 1 миллиардом весов предлагает, а с 70 миллиардами проверяет. Это годится для любых текстов.
- **Поиск повторов**, как в нашей программе. Он ничего не стоит и хорош для правки кода и пересказов, где ответ во многом повторяет запрос.
- **Сама большая модель**, если добавить ей слои, обученные предсказывать сразу несколько токенов вперёд.

## Если слова выбирают случайно

Наша GPT-2 всегда брала самый вероятный токен, и сравнить с ним черновик было легко. В разговоре модель обычно выбирает токены случайно, по их вероятностям, и верного токена, с которым можно сверяться, больше нет.

Для этого случая есть правило. Если большая модель даёт токену вероятность не меньше, чем модель, которая писала черновик, токен остаётся. Если меньше, он остаётся только иногда, и тем реже, чем больше разница. Вместо отброшенного большая модель выбирает другой токен, и вероятности для этого особым образом пересчитывают. Доказано, что тексты тогда получаются с теми же вероятностями, что и без черновика.

Способ независимо опубликовали две группы: Янив Левиафан с коллегами из Google в 2022 году и Чарли Чэнь с коллегами из DeepMind в 2023-м. Первые ускорили модель T5-XXL в два-три раза, вторые — модель с 70 миллиардами весов в 2–2,5 раза.

## Когда черновики не помогают

Если черновики редко верны, проверки делаются впустую. Так бывает с необычными текстами и при высокой [температуре](/glossary/softmax/), когда выбор слишком случаен, чтобы его угадать. А если сервер и так занят множеством запросов сразу, свободных сил на проверку у него нет, и выигрыш пропадает.
