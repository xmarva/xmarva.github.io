---
layout: term
permalink: /ru/glossary/moravecs-paradox/
term: moravecs-paradox
title: "Парадокс Моравека"
aka: "Moravec’s paradox"
seo_title: "Парадокс Моравека, почему простое трудно для ИИ"
seo_description: "Парадокс Моравека говорит, что шахматы и экзамены даются машинам легче, чем ходьба, зрение или сложенное полотенце. Почему так и проверка на Python."
answer: "Парадокс Моравека — это наблюдение, что трудное для человека часто легко для машины, и наоборот. Компьютер давно обыгрывает чемпионов в шахматы и мгновенно считает, а роботу до сих пор трудно убрать со стола, хотя пятилетний ребёнок делает это не задумываясь. Это описал робототехник Ганс Моравек в 1988 году и объяснил эволюцией. Зрение и движение совершенствовались сотни миллионов лет, и мы не замечаем, сколько работы за ними стоит."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Что умеют роботы и видеомодели и что младенец знает о падающих предметах"
sources:
  - "Moravec, H. (1988). Mind children: the future of robot and human intelligence. Harvard University Press."
  - "Assran, M., Bardes, A., Fan, D., et al. (2025). [V-JEPA 2: self-supervised video models enable understanding, prediction and planning](https://arxiv.org/abs/2506.09985)."
near: [visual-search, marrs-levels, ventral-stream, physical-symbol-system]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-moravecs-paradox.png
og_image_alt: "Парадокс Моравека, почему простое трудно для ИИ"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/moravecs-paradox.liquid %}

## Что заметил Моравек

К 1980-м годам программы доказывали теоремы, решали задачи из тестов на интеллект и неплохо играли в шашки и шахматы. А робот-тележка, с которой работал сам Моравек, в 1979 году пересекала комнату со стульями около пяти часов. Моравек писал, что сравнительно легко научить компьютер играть в шашки как взрослый и трудно или невозможно дать ему умения годовалого ребёнка в восприятии и движении.

## Проверка на двух задачах

Пусть одна программа делает что-то «умное», играет в крестики-нолики. Она может перебрать все положения в игре и никогда не проиграть. Другая задача — то, что любой школьник делает без усилий, узнать рукописную цифру, даже если она написана чуть в стороне.

```python
from functools import lru_cache
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
@lru_cache(None)
def best(board, player):                                  # noughts and crosses, looked through to the end
    if any(board[a] == board[b] == board[c] != "." for a, b, c in lines):
        return -1                                         # the previous player has just won
    moves = [i for i in range(9) if board[i] == "."]
    if not moves:
        return 0
    other = "O" if player == "X" else "X"
    return max(-best(board[:i] + player + board[i + 1:], other) for i in moves)

print("noughts and crosses, perfect play:", {1: "win", 0: "draw", -1: "loss"}[best("." * 9, "X")])
print("positions looked through:", best.cache_info().currsize)

x, y = load_digits(return_X_y=True); x = x.reshape(-1, 8, 8) / 16
net = MLPClassifier((100,), max_iter=300, random_state=0).fit(x[:1200].reshape(1200, 64), y[:1200])
for shift in (0, 1, 2):                                   # move the picture of the digit to the right by some dots
    moved = np.roll(x[1200:], shift, axis=2)
    moved[:, :, :shift] = 0
    print(f"digit moved by {shift} dots  recognised {net.score(moved.reshape(-1, 64), y[1200:]):.0%}")
```

<pre class="gl-out" markdown="0"><code>noughts and crosses, perfect play: draw
positions looked through: 5478
digit moved by 0 dots  recognised 93%
digit moved by 1 dots  recognised 55%
digit moved by 2 dots  recognised 16%</code></pre>

Крестики-нолики (*noughts and crosses*) решены полностью, в игре всего 5478 положений (*positions looked through*), и при безошибочной игре всегда выходит ничья (*draw*). С цифрами иначе. Небольшая сеть выучилась на 1200 примерах и узнаёт (*recognised*) новые в 93 % случаев. Если сдвинуть картинку на одну точку (*digit moved by 1 dots*), остаётся 55 %, а на две — 16 %, при том что наугад вышло бы 10 %.

Большие сети научились справляться со сдвигом, но для этого понадобились особое устройство и очень много примеров.

## Почему так

**Эволюция.** Зрение и движение проверялись выживанием сотни миллионов лет. Отвлечённому мышлению, по догадке Моравека, меньше ста тысяч лет. Оно кажется нам трудным, потому что мы к нему ещё не привыкли.

**Свою работу мы не видим.** У обезьян зрением занята около половины коры мозга, его внешнего слоя. Человек говорит «я просто смотрю и вижу» и не может объяснить, как.

**Мир не записан правилами.** В шахматах 64 клетки и точные ходы. А полотенце может лежать бесконечным числом способов.

## Верно ли это сейчас?

Отчасти. Сети научились узнавать картинки и речь, а в 1988 году это получалось плохо. Но руки по-прежнему отстают. В 2025 году модель V-JEPA 2 планировала движения механической руки и сумела взять чашку в 65 % попыток, а коробку в 25 %, причём думала перед каждым движением 16 секунд. А языковые модели тем временем решают задачи математических олимпиад.

Одна из причин — данные. В интернете триллионы слов и почти нет записей того, что чувствуют пальцы, когда завязывают шнурки.

## Что из этого следует

- Если задача трудна для человека, это мало говорит о том, насколько трудной она будет для машины. Проверять нужно на самой задаче.
- Успех на экзамене не обещает, что модель справится с простыми практическими делами.
- Работу руками в меняющейся обстановке, например труд медсестры, сантехника или повара, автоматизировать оказалось труднее, чем многие виды работы с бумагами.
