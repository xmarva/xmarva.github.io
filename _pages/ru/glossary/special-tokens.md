---
layout: term
permalink: /ru/glossary/special-tokens/
term: special-tokens
title: "Служебные токены"
aka: "Special tokens, [CLS], [SEP], [MASK], [PAD], BOS и EOS"
seo_title: "Служебные токены, зачем нужны [CLS], [SEP], BOS и EOS"
seo_description: "Что служебные токены сообщают языковой модели, как с ними выглядит чат, как модель понимает, что пора остановиться, и как не дать посетителю их ввести."
answer: "Служебные токены — это метки, которые программа добавляет в текст для модели. Они показывают, где текст начинается и кончается, где одно предложение сменяется другим и кто говорит в чате. В словаре модели у каждой такой метки есть номер, как и у слов."
draw:
  label: "Вопрос и ответ в том виде, в каком их получает BERT. CLS, Who, wrote, Emma, вопросительный знак, SEP. Затем Jane, Austen, точка, SEP и две метки PAD."
  cells:
    - { cells: ["+[CLS]", "-Who", "-wrote", "-Emma", "-?", "+[SEP]"] }
    - { cells: ["-Jane", "-Austen", "-.", "+[SEP]", "+[PAD]", "+[PAD]"] }
  note: "Вопрос «Кто написал „Эмму“?» и ответ «Джейн Остин» в том виде, в каком их получает модель BERT. Для модели это один ряд, здесь он разбит на две строки. Закрашены служебные токены. [CLS] открывает текст, [SEP] закрывает каждое предложение, а [PAD] занимает пустые места в конце. Модель часто читает несколько текстов сразу, и короткие приходится дополнять до длины самого длинного."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Как BERT пользуется метками [CLS], [SEP] и [MASK]"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Как добавить метки в собственный словарь"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Hugging Face. [Chat templates](https://huggingface.co/docs/transformers/chat_templating). Transformers documentation."
  - "OpenAI. [tiktoken](https://github.com/openai/tiktoken). GitHub."
near: [token, wordpiece, padding-mask, prompt-injection]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-special-tokens.png
og_image_alt: "Служебные токены, зачем нужны [CLS], [SEP], BOS и EOS"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Какие бывают метки

| Метка | Что она сообщает модели | Где встречается |
|---|---|---|
| [CLS] | здесь начинается текст. Когда BERT должен оценить весь текст, например понять, хвалят в отзыве товар или ругают, ответ берут с этого места | BERT |
| [SEP] | здесь кончается одно предложение или один текст | BERT |
| [MASK] | здесь спрятано слово, и модель должна его угадать | BERT |
| [PAD] | пустое место, которым [короткий текст дополняют до длины соседних](/glossary/padding-mask/) | многие модели |
| [UNK] | здесь было то, чего нет в словаре | BERT |
| BOS, *beginning of sequence* | текст начинается | Llama, DeepSeek |
| EOS, *end of sequence* | текст закончен | почти все модели, которые пишут текст |

BOS и EOS — это общие названия. Каждое семейство моделей записывает их по-своему. У GPT-2 конец текста обозначен `<|endoftext|>`, а у Llama 3 `<|end_of_text|>`.

## Как чат выглядит для модели

Модели, на которых работают чаты, умеют только одно, продолжать текст. Поэтому программа превращает весь разговор в один длинный текст и ставит между сообщениями метки. Вот в каком виде модель DeepSeek-V3 получает разговор из четырёх сообщений. Первое из них — указание, которое написали авторы программы.

```python
from transformers import AutoTokenizer

chat = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")
messages = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Who wrote Emma?"},
    {"role": "assistant", "content": "Jane Austen."},
    {"role": "user", "content": "When?"},
]
print(chat.apply_chat_template(messages, tokenize=False,
                               add_generation_prompt=True))
```

<pre class="gl-out gl-told" markdown="0"><code>&lt;｜begin▁of▁sentence｜&gt;Answer briefly.&lt;｜User｜&gt;Who wrote Emma?&lt;｜Assistant｜&gt;Jane Austen.&lt;｜end▁of▁sentence｜&gt;&lt;｜User｜&gt;When?&lt;｜Assistant｜&gt;</code></pre>

Сначала идут метка начала и указание для модели. `<｜User｜>` открывает сообщение человека, `<｜Assistant｜>` открывает ответ модели, а `<｜end▁of▁sentence｜>` этот ответ закрывает (*sentence* значит «предложение», но метка стоит в конце всего ответа). После последней метки `<｜Assistant｜>` текст обрывается, и модель продолжает его с этого места.

Правило, по которому сообщения складывают в один текст, называется шаблоном чата. У каждого семейства моделей он свой и хранится вместе с токенизатором, программой, которая режет текст на [токены](/glossary/token/). Если поставить метки от другой модели, программа об этом не предупредит. Но модель увидит разговор, записанный непривычным для неё способом, и ответит хуже.

## Как модель понимает, что пора остановиться

Модель пишет по одному токену, и среди токенов, из которых она выбирает, есть EOS. Когда она выбирает его, программа перестаёт просить следующий токен, и ответ считается законченным.

Если программа ждёт не ту метку, конца она не заметит. Например, у Llama 3 конец всего текста обозначен `<|end_of_text|>`, а конец ответа в чате `<|eot_id|>`. Программа, которая ждёт только первую, конец ответа пропустит.

Тогда модель пишет дальше и часто сама придумывает следующий вопрос человека и сама на него отвечает. Если вы такое увидели, проверьте в первую очередь, какую метку ваша программа считает концом ответа.

## Не давайте посетителям вводить метки

Представьте, что вы сделали на своём сайте чат с языковой моделью. Посетитель может набрать в обычном сообщении символы `<|endoftext|>`. Вот что сделает с ними токенизатор GPT-2.

```python
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("gpt2")
typed = "Bye<|endoftext|>"  # a visitor typed this
print(gpt2.tokenize(typed))
print(gpt2.tokenize(typed, split_special_tokens=True))
```

<pre class="gl-out" markdown="0"><code>['By', 'e', '&lt;|endoftext|&gt;']
['By', 'e', '&lt;', '|', 'end', 'of', 'text', '|', '&gt;']</code></pre>

В первой строке набранные символы превратились в настоящую метку конца текста. Во второй они распались на семь обычных кусочков, потому что мы попросили об этом параметром `split_special_tokens=True`.

Первый вариант опасен. С подходящими метками посетитель может закрыть своё сообщение и открыть другое, как будто его написал ваш сайт, и дать в нём модели новые указания. Это один из видов [промпт-инъекции](/blog/2024/llms-for-those-who-missed-out/#attacks), атаки, при которой чужой текст отдаёт модели приказы. В tiktoken, программе OpenAI, которая режет тексты на токены, текст с такой меткой по умолчанию вызывает ошибку, и сделано это как раз для защиты.

## Не ставьте одну метку дважды

Метку начала легко поставить два раза. Вот что тогда получает модель Llama 3.2.

```python
from transformers import AutoTokenizer

llama = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
prompt = "<|begin_of_text|>Hello"  # a template has put the mark in
print(llama(prompt).input_ids)
print(llama(prompt, add_special_tokens=False).input_ids)
```

<pre class="gl-out" markdown="0"><code>[128000, 128000, 9906]
[128000, 9906]</code></pre>

Числа в выводе — это номера токенов. 128000 — метка начала, 9906 — слово *Hello*. Шаблон чата уже поставил метку в начало, а токенизатор добавил от себя ещё одну, и в первой строке их две. При обучении модель видела только одну, и с двумя может отвечать хуже. Если текст уже прошёл через шаблон, передайте `add_special_tokens=False`, как во второй строке.

## Можно ли добавить свои метки?

Можно. В библиотеке Hugging Face, через которую обычно запускают открытые модели, у токенизатора для этого есть метод `add_tokens` с параметром `special_tokens=True`. Каждый токен модель описывает списком чисел, и её метод `resize_token_embeddings` заводит такой список для нового. Поначалу новая метка ничего для модели не значит. Смысл появится только после обучения на текстах, где эта метка стоит.

Авторы Llama 3.2 оставили место заранее. Из 256 служебных мест в её словаре 248 отложены про запас и пока ничего не значат.
