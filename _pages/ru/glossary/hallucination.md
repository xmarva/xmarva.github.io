---
layout: term
permalink: /ru/glossary/hallucination/
term: hallucination
title: Галлюцинации
aka: Hallucination, выдумки языковых моделей
seo_title: Галлюцинации нейросетей, откуда они берутся
seo_description: "Почему нейросеть уверенно рассказывает то, чего не было. Настоящие ответы Whisper на тишину, первый король Марса по версии GPT-2 и что с этим делают."
answer: Галлюцинация — это гладкий и уверенный рассказ о том, чего не было. Модель умеет продолжать текст самым правдоподобным образом. Если опереться ей не на что, правдоподобие остаётся, а правда уходит.
play:
  sounds:
    - { id: silence, name: Полная тишина }
    - { id: faint, name: Еле слышное шипение }
    - { id: loud, name: Громкое шипение }
    - { id: chords, name: Аккорды }
  told:
    - { id: en, name: "Ей сказали, что говорят по-английски" }
    - { id: ru, name: по-русски }
    - { id: none, name: Ничего не сказали }
  dropped: эту строку она выбросила сама
  note: Четыре записи по тридцать секунд, и ни в одной нет голоса. Все ответы настоящие, из урока о Whisper. Прощальные фразы и титры, похоже, запомнились ей с тех минут видео, где уже никто не говорит.
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Whisper с нуля и опыт с тишиной целиком"
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Как галлюцинации объясняет байесовский мозг"
sources:
  - "Kalai, A. T., Nachum, O., Vempala, S. S., & Zhang, E. (2025). [Why language models hallucinate](https://arxiv.org/abs/2509.04664). arXiv."
  - "Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). ICASSP."
  - "Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). FAccT."
  - "Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of “hallucinatory experiences” in undergraduate students](https://doi.org/10.1016/S0005-7916%2801%2900029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144."
near: [softmax, perplexity, prior, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-hallucination.png
og_image_alt: Галлюцинации нейросетей, откуда они берутся
last_modified_at: 2026-12-28
---

{% include glossary/hallucination.liquid %}

## Почему модель выдумывает

На каждом шаге модель раздаёт вероятности всем токенам, и в сумме всегда выходит единица. Какой-нибудь токен да победит. Спросите её о том, чего на свете нет, и она ответит так, как обычно отвечают на похожие вопросы.

```python
from transformers import pipeline

gpt2 = pipeline("text-generation", model="gpt2")
story = gpt2("The first king of Mars was", max_new_tokens=17, do_sample=False)
print(story[0]["generated_text"])
```

<pre class="gl-out" markdown="0"><code>The first king of Mars was a man named Tiberius, who was a man of great wealth and power.</code></pre>

Это GPT-2. Первого короля Марса не существовало, зато фраза безупречна, ведь у королей и правда бывают имя, богатство и власть. Случайность тут ни при чём, модель на каждом шаге брала самый вероятный токен, поэтому одной низкой температурой галлюцинации не вылечить.

## Как часто это бывает

- Whisper large-v3 прослушал 301 317 записей без речи и в 40,3 % случаев что-нибудь да написал. Каждый четвёртый ответ был «thank you».
- В расшифровках живой речи выдуманные предложения нашлись примерно в 1,4 % случаев. Больше трети таких выдумок могли навредить: они приписывали людям насилие, ложные связи, несуществующие ссылки.

## Что помогает

- **Дать опору.** Сначала найти документы, потом просить ответ по ним. Так устроен RAG.
- **Не пускать пустоту.** Перед Whisper ставят детектор голоса, и до тишины дело просто не доходит.
- **Разрешить «не знаю».** Адам Калай с коллегами заметили, что почти все тесты дают за удачную догадку балл, а за честное незнание ноль. Модель сдаёт такой экзамен как студент, который не учил, и пишет хоть что-нибудь.

## У людей бывает похоже

В 2001 году 44 студентам включили белый шум и сказали, что в нём, возможно, едва слышно играет «White Christmas». Песни там не было. Треть студентов хотя бы раз нажала кнопку «слышу». Сильное ожидание и слабый сигнал сделали своё дело, как у Whisper на тишине.
