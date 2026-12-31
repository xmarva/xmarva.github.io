---
layout: term
permalink: /ru/glossary/hallucination/
term: hallucination
title: Галлюцинации
aka: Hallucination, выдумки языковых моделей
seo_title: Галлюцинации нейросетей, откуда они берутся
seo_description: "Почему нейросеть уверенно рассказывает то, чего не было. Настоящие ответы Whisper на тишину, первый король Марса по версии GPT-2 и что с этим делают."
answer: "Галлюцинация — это гладкий и уверенный ответ нейросети, факты в котором выдуманы. Модель учили продолжать текст самым правдоподобным образом, и если опереться ей не на что, она всё равно напишет что-нибудь похожее на правду. По тону такой ответ не отличить от верного. Выдумок меньше, когда модели дают документы и разрешают сказать «не знаю»."
play:
  sounds:
    - { id: silence, name: Полная тишина }
    - { id: faint, name: Еле слышное шипение }
    - { id: loud, name: Громкое шипение }
    - { id: chords, name: Аккорды }
  told:
    - { id: en, name: Модели сказали, что язык английский }
    - { id: ru, name: "Что язык русский" }
    - { id: none, name: Ничего не сказали }
  dropped: эту строку она выбросила сама
  note: Whisper — это модель, которая записывает речь текстом. Ей дали четыре записи по тридцать секунд, и ни в одной нет голоса. Все ответы настоящие, из урока о Whisper. Прощальные фразы и титры, похоже, запомнились ей с тех минут видео, где уже никто не говорит.
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Whisper с нуля и опыт с тишиной целиком"
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Мозг тоже угадывает, что видит и слышит, и иногда ошибается"
sources:
  - "Kalai, A. T., Nachum, O., Vempala, S. S., & Zhang, E. (2025). [Why language models hallucinate](https://arxiv.org/abs/2509.04664). arXiv."
  - "Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). ICASSP."
  - "Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). FAccT."
  - "Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of “hallucinatory experiences” in undergraduate students](https://doi.org/10.1016/S0005-7916%2801%2900029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144."
near: [softmax, perplexity, prior, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-hallucination.png
og_image_alt: Галлюцинации нейросетей, откуда они берутся
last_modified_at: 2026-12-30
---

{% include glossary/hallucination.liquid %}

## Почему модель выдумывает

GPT-2, небольшая языковая модель, должна закончить фразу «Первым королём Марса был…».

```python
from transformers import pipeline

gpt2 = pipeline("text-generation", model="gpt2")
story = gpt2("The first king of Mars was", max_new_tokens=17, do_sample=False)
print(story[0]["generated_text"])
```

<pre class="gl-out" markdown="0"><code>The first king of Mars was a man named Tiberius, who was a man of great wealth and power.</code></pre>

Короля, по её словам, звали Тиберий, и был он богат и могуществен. Такого короля не существовало, но фраза безупречна, ведь у королей и правда бывают имя, богатство и власть. О том, чего на свете нет, модель рассказывает так, как обычно рассказывают о похожем.

На каждом шаге она раздаёт вероятности всем словам, какие знает, и в сумме всегда выходит единица. Какое-нибудь слово да победит, даже если верного нет. Случайность тут ни при чём, GPT-2 каждый раз брала самое вероятное. Поэтому галлюцинации не пройдут, даже если понизить [температуру](/glossary/softmax/), то есть сделать выбор слов менее случайным.

## Как часто это бывает

Выдумки подсчитали у Whisper, модели, которая записывает речь текстом. Её ответы на картинке вверху.

- Версия large-v3 прослушала 301 317 записей без речи и в 40,3 % случаев всё-таки что-то написала. Каждый четвёртый ответ был «thank you», «спасибо».
- В расшифровках живой речи выдуманные предложения нашлись примерно в 1,4 % случаев. Больше трети таких выдумок могли навредить. В них было насилие, которого никто не совершал, ложные сведения о людях или ссылки, которые никуда не ведут.

## Как уменьшить число галлюцинаций

- **Дать опору.** Сначала найти документы, потом просить ответ по ним. Так устроен [RAG](/glossary/rag/).
- **Не давать модели тишину.** Перед Whisper ставят программу, которая находит в записи голос, и куски без речи до модели не доходят.
- **Разрешить «не знаю».** Напишите в запросе, что такой ответ годится, сама модель к нему не склонна. Адам Калай с коллегами заметили, что почти все тесты дают за удачную догадку балл, а за честное незнание ноль. Вот модель и пишет хоть что-нибудь, как студент, который не учил.

## Как люди слышат то, чего нет

В 2001 году 44 студентам включили белый шум и сказали, что в нём, возможно, едва слышно играет «White Christmas». Песни там не было, но треть студентов хотя бы раз нажала кнопку «слышу». Они ждали песню и расслышали её в шуме, как Whisper ждёт речи и находит её в тишине.
