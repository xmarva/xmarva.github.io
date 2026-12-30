---
layout: term
permalink: /es/glossary/warmup/
term: warmup
title: "Calentamiento"
aka: "Warm-up, learning rate warmup"
seo_title: "Calentamiento, por qué el entrenamiento empieza despacio"
seo_description: "Por qué el entrenamiento de una red neuronal empieza con pasos diminutos, cuánto dura el calentamiento y qué hacen los pasos grandes a un transformer sin él."
answer: "El calentamiento es el comienzo del entrenamiento, cuando una red neuronal, un programa que aprende con ejemplos, se corrige con pasos diminutos que crecen poco a poco hasta su tamaño completo. Una red nueva está llena de números al azar, y unos pocos pasos grandes al principio pueden estropearla tanto que ya no se recupera. Los transformers, las redes de los modelos de lenguaje actuales, son muy sensibles a esto, y casi siempre se entrenan con calentamiento."
draw:
  label: "Respuestas correctas de un transformer pequeño entrenado con pasos grandes desde seis comienzos al azar. Sin calentamiento 10, 10, 10, 83, 80 y 35%. Con calentamiento 93, 93, 90, 90, 92 y 91%."
  cells:
    - { name: "sin él", cells: ["-10%", "-10%", "-10%", "+83%", "+80%", "-35%"] }
    - { name: "con él", cells: ["+93%", "+93%", "+90%", "+90%", "+92%", "+91%"] }
  note: "El mismo transformer pequeño aprendió seis veces, con pasos grandes, a leer dígitos escritos a mano, cada vez a partir de otros números al azar. Se muestra la proporción de respuestas correctas. Sin calentamiento, tres de los seis intentos dieron un 10%, lo mismo que se obtiene respondiendo al azar."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Un traductor entrenado sin calentamiento, con un gráfico"
  - url: /blog/2026/transformers-from-scratch-06-sweeps/
    why: "Cuánto debe durar el calentamiento, comprobado en una serie de pruebas"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Goyal, P., Dollár, P., Girshick, R., et al. (2017). [Accurate, large minibatch SGD: training ImageNet in 1 hour](https://arxiv.org/abs/1706.02677). arXiv."
  - "Liu, L., Jiang, H., He, P., et al. (2019). [On the variance of the adaptive learning rate and beyond](https://arxiv.org/abs/1908.03265). ICLR 2020."
  - "Xiong, R., Yang, Y., He, D., et al. (2020). [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745). ICML."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
near: [learning-rate, adam, gradient-clipping, layernorm]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-warmup.png
og_image_alt: "Calentamiento, por qué el entrenamiento empieza despacio"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$\eta_t = \eta_{\max} \cdot \min\!\left(1, \frac{t}{T}\right)$$

Un paso es una corrección de la red después de un grupo de ejemplos. La [tasa de aprendizaje](/glossary/learning-rate/) dice de qué tamaño son las correcciones.

Aquí $$t$$ es el número del paso, $$T$$ es la duración del calentamiento, $$\eta_{\max}$$ es la tasa completa y $$\eta_t$$ es la tasa en el paso $$t$$. El signo $$\min$$ toma el menor de dos números.

Si la tasa completa es 0,001 y el calentamiento dura 1000 pasos, en el paso 100 la tasa es 0,0001, en el paso 500 es 0,0005, y desde el paso 1000 se queda en 0,001 o empieza a bajar.

## Una prueba con un transformer pequeño

Tomamos un [transformer](/glossary/transformer/) pequeño de seis capas, es decir, etapas de procesamiento. Recibe la imagen de un dígito cortada en ocho filas y dice qué dígito es. Lo entrenamos de tres maneras, cada vez desde los mismos seis comienzos al azar.

Primero la tasa completa es 0,001, la habitual para [Adam](/glossary/adam/), el método de entrenamiento que usa el programa. Después es cuatro veces mayor, 0,004. La tercera vez también es 0,004, pero con un calentamiento de 200 pasos. Los pasos grandes interesan porque con ellos el entrenamiento puede acabar antes.

```python
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32).view(-1, 8, 8)
y = torch.tensor(digits.target)  # a picture is eight rows of eight dots

class Reader(nn.Module):  # a transformer of six layers
    def __init__(self):
        super().__init__()
        self.rows = nn.Linear(8, 64)
        self.places = nn.Parameter(torch.randn(8, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(64, 4, 256, dropout=0, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, 6)
        self.answer = nn.Linear(64, 10)

    def forward(self, x):
        return self.answer(self.layers(self.rows(x) + self.places).mean(dim=1))

for top, warmup in ((0.001, 1), (0.004, 1), (0.004, 200)):
    results = []
    for seed in range(6):
        torch.manual_seed(seed)
        net = Reader()
        optimizer = torch.optim.Adam(net.parameters())
        for step in range(1, 401):
            optimizer.param_groups[0]["lr"] = top * min(1, step / warmup)
            part = torch.randint(0, 1000, (64,))
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x[part]), y[part]).backward()
            optimizer.step()
        right = (net(x[1000:]).argmax(dim=-1) == y[1000:]).float().mean()
        results.append(f"{right:.0%}")
    print(f"rate {top}, warm-up {warmup:3} steps:", *results)
```

<pre class="gl-out" markdown="0"><code>rate 0.001, warm-up   1 steps: 94% 92% 94% 89% 93% 94%
rate 0.004, warm-up   1 steps: 10% 10% 10% 83% 80% 35%
rate 0.004, warm-up 200 steps: 93% 93% 90% 90% 92% 91%</code></pre>

En cada línea están la tasa completa (*rate*), la duración del calentamiento en pasos (*warm-up … steps*) y la proporción de respuestas correctas de cada una de las seis redes con imágenes nuevas. Un calentamiento de un paso equivale a no tener ninguno, porque la tasa es completa desde el principio.

Con pasos pequeños la red también aprende sin calentamiento, 89–94%. Con pasos grandes, tres de las seis redes no aprendieron nada, una obtuvo un 35%, y las otras dos, cerca del 80%. Con calentamiento, las seis llegaron al 90% o más con los mismos pasos grandes. En otra computadora los números pueden variar un poco.

## Por qué es peligroso el comienzo

Suelen darse dos explicaciones.

Al comienzo todos los números de la red son aleatorios, así que las correcciones son grandes y apuntan en direcciones muy distintas. Un paso grande en una dirección así puede volver enormes algunos números. A su lado las correcciones habituales son diminutas, y hacen falta muchísimas para arreglar un número así.

La segunda explicación está en la forma en que se entrenan hoy las redes. [Adam](/glossary/adam/) y sus variantes, los métodos más comunes, eligen el paso de cada peso, es decir, de cada número que la red aprende, según cómo se corrigió antes. En los primeros pasos casi no hay nada en que fijarse, y el método puede dar un paso completo en una dirección casi al azar.

## Cuánto dura

No hay una regla exacta, pero los trabajos conocidos dan una idea de la escala.

| Qué se entrenó | Calentamiento |
|---|---|
| El primer transformer, 2017 | 4000 pasos |
| ResNet-50, una red que reconoce fotos, entrenada en una hora, 2017 | 5 recorridos por todas las fotos |
| GPT-3, un gran modelo de lenguaje, 2020 | los primeros 375 millones de tokens, es decir, trozos de texto |

La segunda fila viene de Priya Goyal y sus colegas. Repartieron el trabajo entre 256 procesadores gráficos, de modo que el grupo de ejemplos se hizo 32 veces mayor, y aumentaron la tasa en la misma proporción. Sin calentamiento la red terminó con un 24,8% de errores, frente al 23,6% del entrenamiento habitual. Con un calentamiento gradual fue el 23,7%.

Si su propia red responde al azar después del entrenamiento, o su error se vuelve enorme de repente en los primeros cientos de pasos, pruebe un calentamiento más largo o una tasa menor. También importa el lugar de la [normalización](/glossary/layernorm/), la operación que lleva los números de la red a una escala común. Cuando va antes de cada etapa de procesamiento, la red necesita un calentamiento más corto y a veces ninguno.
