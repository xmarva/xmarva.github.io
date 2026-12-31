---
layout: term
permalink: /ru/glossary/logit-lens/
term: logit-lens
title: "Логит-линза"
aka: "Logit lens"
seo_title: "Логит-линза, что ответила бы модель после каждого слоя"
seo_description: "Как логит-линза показывает, где внутри языковой модели появляется ответ, что сказала бы GPT-2 после каждого из 12 слоёв и когда линза обманывает."
answer: "Логит-линза — это способ подсмотреть, что языковая модель ответила бы на полпути. Модель обрабатывает текст слой за слоем и только после последнего превращает полученные числа в слово. Линза делает это раньше, после любого промежуточного слоя. Так видно, где внутри модели возникает ответ и что она собиралась сказать до него."
draw:
  label: "Что ответила бы GPT-2 после слоёв 4, 8, 10 и 12. Для «The opposite of hot is» now, also, cooler, cold. Для «The capital of Japan is the city of» the, Ar, Tokyo, Tokyo. Для «The first president of the United States was George» George, Bush, Bush, Washington."
  cells:
    - { name: "слой 4", cells: ["-now", "-the", "-George"] }
    - { name: "слой 8", cells: ["-also", "-Ar", "-Bush"] }
    - { name: "слой 10", cells: ["-cooler", "+Tokyo", "-Bush"] }
    - { name: "слой 12", cells: ["+cold", "+Tokyo", "+Washington"] }
  note: "Что ответила бы GPT-2 после четырёх из своих двенадцати слоёв. Столбцы — это три начала, «Противоположность горячего — …», «Столица Японии — город …» и «Первым президентом США был Джордж …». Закрашены верные ответы, <em>cold</em> («холодное»), <em>Tokyo</em> и <em>Washington</em>. Остальное — это промежуточные догадки, <em>now</em> («сейчас»), <em>also</em> («также»), <em>cooler</em> («прохладнее»), артикль <em>the</em> и кусочек слова <em>Ar</em>."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "Логит-линза на GPT-2, вместе с вероятностями"
sources:
  - "nostalgebraist (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
  - "Wendler, C., Veselovsky, V., Monea, G., & West, R. (2024). [Do Llamas work in English? On the latent language of multilingual transformers](https://arxiv.org/abs/2402.10588). ACL."
  - "Belrose, N., Furman, Z., Smith, L., et al. (2023). [Eliciting latent predictions from transformers with the tuned lens](https://arxiv.org/abs/2303.08112). arXiv."
near: [linear-probe, residual-connection, layernorm, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-logit-lens.png
og_image_alt: "Логит-линза, что ответила бы модель после каждого слоя"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Как работает логит-линза

Внутри модели каждый [токен](/glossary/token/), то есть слово или кусочек слова, описан вектором, списком чисел. Вектор проходит через все слои, и каждый только прибавляет к нему что-то своё, это называют [остаточной связью](/glossary/residual-connection/).

После последнего слоя вектор умножают на таблицу, в которой есть строка для каждого токена из словаря, списка всех известных модели токенов. Каждый получает оценку, её называют [логитом](/glossary/logit/), и токен с самой высокой оценкой становится ответом.

Длина вектора после каждого слоя одна и та же, значит, таблица подойдёт к любому из них. В 2020 году блогер под псевдонимом nostalgebraist описал, что получится, если приложить её раньше времени.

$$\text{logits}_l = W_U \, \text{LayerNorm}(h_l)$$

Вектор $$h_l$$ взят после слоя с номером $$l$$, а $$W_U$$ — та самая таблица. [LayerNorm](/glossary/layernorm/) сначала приводит числа к обычной величине, перед последним шагом модель делает это и сама.

## Ответы GPT-2 после каждого из 12 слоёв

Дадим GPT-2 три начала предложения, «Противоположность горячего — …», «Столица Японии — город …» и «Первым президентом США был Джордж …», и посмотрим на ответ после каждого слоя.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def lens(text):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    words = []
    for layer, state in enumerate(states):
        last = state[0, -1]
        if layer < 12:  # the last state has already been normalized
            last = gpt2.transformer.ln_f(last)
        words.append(tokenizer.decode(gpt2.lm_head(last).argmax()).strip())
    return words

prompts = ["The opposite of hot is", "The capital of Japan is the city of",
           "The first president of the United States was George"]
for layer, words in enumerate(zip(*map(lens, prompts))):
    print(f"{layer:2}", *(f"{word:8}" for word in words))
```

<pre class="gl-out" markdown="0"><code> 0 destro   destro   George  
 1 not      the      George  
 2 not      the      George  
 3 now      the      George  
 4 now      the      George  
 5 now      the      Bush    
 6 now      the      Bush    
 7 not      the      Bush    
 8 also     Ar       Bush    
 9 cold     Tokyo    Bush    
10 cooler   Tokyo    Bush    
11 cold     Tokyo    Washington
12 cold     Tokyo    Washington</code></pre>

Каждый столбец — это одно начало, каждая строка — один слой. В строке 0 векторы до первого слоя. Там ещё ничего не посчитано, поэтому стоит либо бессмысленный кусочек слова, *destro*, либо само последнее слово текста. В строке 12 окончательный ответ модели.

Слово *cold*, «холодное», возникает на слое 9, на слое 10 его ненадолго сменяет *cooler*, «прохладнее», а потом оно возвращается. До слоя 9 видны только частые слова, которые обычно идут после *is*, например *not*, «не», и *now*, «сейчас». Столицу Японии модель тоже находит на слое 9.

В третьем столбце модель дольше всего ошибается. С пятого по десятый слой она после *George* собирается сказать *Bush*, и только слой 11 ставит на его место *Washington*. Догадка понятная, Джордж Буш тоже был президентом США, просто не первым. Последние слои её исправили.

## Зачем смотреть на промежуточные слои

Так можно найти, откуда берётся ошибка. Если верный ответ был в середине, а потом исчез, ищите причину в тех слоях, где он потерялся. Если он так и не появился, модель, скорее всего, его не знает.

Видно и то, о чём модель вслух не говорит. В 2024 году Крис Вендлер с коллегами изучали через линзу Llama 2, модель, которая прочла в основном английские тексты. Ей давали задания на других языках, например перевести слово с французского на китайский. В средних слоях линза показывала верное слово по-английски, и только последние слои заменяли его китайским.

## Когда логит-линза обманывает

Последний шаг учили читать векторы последнего слоя, а в средних те же сведения могут быть записаны иначе. Тогда линза показывает бессмыслицу, хотя ответ у модели уже есть. На некоторых моделях, например BLOOM, она почти ничего разумного не показывает.

В 2023 году Нора Белроуз с коллегами предложили настроенную линзу, *tuned lens*. Для каждого слоя они обучают небольшую дополнительную таблицу, которая переводит его векторы в тот вид, к которому привык последний шаг.

Впрочем, любая линза отвечает на один вопрос, какое слово модель сказала бы сейчас. Если нужно узнать другое, скажем, заметила ли модель, что существительное стоит во множественном числе, поможет [линейный пробник](/glossary/linear-probe/), простая программа, которую учат находить такие свойства в векторах.
