---
layout: term
permalink: /ru/glossary/gguf/
term: gguf
title: GGUF
aka: Q4_K_M, Q8_0, llama.cpp, файлы моделей
seo_title: GGUF и Q4_K_M, какой файл модели скачать
seo_description: "Что такое GGUF, что значат Q4_K_M и Q8_0 и влезет ли модель в вашу память. Калькулятор размера для Llama 3.1, сравнение с GPTQ и AWQ."
answer: "GGUF — это формат файла, в котором лежит вся языковая модель сразу: веса, то есть выученные числа, словарь и настройки. Такие файлы скачивают, чтобы запустить модель на своём компьютере, например в программе Ollama или LM Studio. Буквы и цифры в имени, скажем Q4_K_M, говорят, насколько сильно её сжали: чем меньше цифра после Q, тем меньше файл и грубее веса."
play:
  level: Сжатие
  file: Размер файла
  bits: Бит на вес
  less: Меньше оригинала
  size: "{size} ГБ"
  times: "в {times} раза"
  over: не влезет
  machines:
    - { name: "Ноутбук, 16 ГБ", memory: 16 }
    - { name: "Видеокарта RTX 4090, 24 ГБ", memory: 24 }
    - { name: "Mac, 64 ГБ", memory: 64 }
    - { name: "Ускоритель H100, 80 ГБ", memory: 80 }
    - { name: "Восемь H100, 640 ГБ", memory: 640 }
  note: Биты на вес измерили на Llama 3.1 8B авторы llama.cpp, программы, которая запускает такие файлы. Кроме файла в память должны войти операционная система и KV-кэш, где модель держит уже прочитанный текст, поэтому оставляйте запас.
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Почему меньше байт на вес значит больше токенов в секунду"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Что лежит в файлах языковой модели"
sources:
  - "ggml-org. [llama.cpp, quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)."
  - "Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). [GPTQ: accurate post-training quantization for generative pre-trained transformers](https://arxiv.org/abs/2210.17323). ICLR 2023."
  - "Lin, J., Tang, J., Tang, H., et al. (2023). [AWQ: activation-aware weight quantization for LLM compression and acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024."
near: [quantization, number-formats, vllm, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-gguf.png
og_image_alt: GGUF и Q4_K_M, какой файл модели скачать
last_modified_at: 2026-12-30
---

{% include glossary/gguf.liquid %}

## Что значит Q4_K_M

На странице, откуда скачивают модель, целый столбик файлов с похожими именами, а нужен один. Q4 в имени значит, что на вес приходится около четырёх бит.

Буква K обозначает способ сжатия. Веса режут на блоки и в каждом хранят маленькие целые числа и общий множитель, масштаб, который потом возвращает им прежнюю величину. В форматах с K сжимают и сами масштабы.

Последняя буква задаёт размер, S поменьше, M посередине, L побольше. В варианте M самым чувствительным слоям оставляют бит побольше, поэтому у Q4_K_M выходит в среднем 4,9 бита на вес.

Умножьте это число на количество параметров, то есть весов, и получите размер файла в битах. В байте восемь бит, отсюда деление на 8.

$$\text{размер} = \frac{\text{параметры} \times \text{бит на вес}}{8}$$

## Сколько точности теряется

Сожмём и восстановим веса одного слоя GPT-2, небольшой языковой модели. Форматы возьмём простые, с нулём на месте K, как в Q8_0. Масштабы в них не сжимают.

```python
import numpy as np
from gguf import GGMLQuantizationType as Q, quants
from transformers import AutoModelForCausalLM

W = AutoModelForCausalLM.from_pretrained("gpt2").transformer.h[5].mlp.c_fc.weight.detach().numpy()
for q in (Q.F16, Q.Q8_0, Q.Q5_0, Q.Q4_0):
    packed = quants.quantize(W, q)
    back = quants.dequantize(packed, q)
    print(f"{q.name:5} {8 * packed.nbytes / W.size:4.1f} bits per weight, error {np.linalg.norm(back - W) / np.linalg.norm(W):.2%}")
```

<pre class="gl-out" markdown="0"><code>F16 16.0 bits per weight, error 0.02%
Q8_0 8.5 bits per weight, error 0.56%
Q5_0 5.5 bits per weight, error 4.46%
Q4_0 4.5 bits per weight, error 8.96%</code></pre>

Ошибка (*error*) показывает, насколько восстановленные веса отличаются от исходных. F16 — обычная запись, 16 бит на вес (*bits per weight*), а после Q8_0 каждый снятый бит примерно удваивает ошибку.

Ответы портятся не так равномерно. До четырёх бит качество обычно держится хорошо, а ниже трёх сыплется быстро. Поэтому Q4_K_M чаще всего и пробуют первым.

## Чем GGUF отличается от GPTQ и AWQ {#gptq-and-awq}

GPTQ и AWQ сжимают веса по-другому и живут в основном на видеокартах. [GPTQ](/glossary/gptq/) округляет веса по очереди и после каждого подправляет оставшиеся, чтобы загладить ошибку. [AWQ](/glossary/awq/) сначала находит веса, которые сильнее всего влияют на ответ, их около одного процента, и сжимает их осторожнее остальных.

| | Где запускают | Чем |
|---|---|---|
| GGUF | ноутбук, Mac, процессор, видеокарта | llama.cpp, Ollama, LM Studio |
| GPTQ и AWQ | видеокарта | [vLLM](/glossary/vllm/), Transformers |
| MLX, формат для компьютеров Apple | Mac с процессором Apple | mlx-lm |
