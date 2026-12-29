---
layout: term
permalink: /es/glossary/knowledge-distillation/
term: knowledge-distillation
title: Destilación de conocimiento
aka: Knowledge distillation, model distillation, maestro y alumno
seo_title: Destilación, cómo una red grande enseña a una pequeña
seo_description: "Por qué las dudas del maestro valen más que las respuestas correctas. Cifras que hacen dudar a una red, la fórmula con temperatura y una prueba con 100 cifras."
answer: A un modelo pequeño se le enseña a repetir lo que dice uno grande, con todas sus dudas. Tomemos una red que reconoce cifras escritas a mano. En los datos de entrenamiento la imagen lleva solo la respuesta correcta, la etiqueta «esto es un tres». El maestro, es decir, el modelo grande, dice «esto es un tres, pero se parece mucho a un ocho», y de ahí se aprende mucho más.
play:
  digit: Cifra
  temperature: Temperatura
  label: En realidad es un
  note: Las cifras son del conjunto de scikit-learn, de ocho por ocho puntos. Las probabilidades son del maestro, cinco redes pequeñas juntas. Suba la temperatura y verá a qué más se le parece la cifra.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "MiniLM, que Microsoft destiló de un modelo grande, busca artículos"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Distil-Whisper y otros herederos rápidos de Whisper"
sources:
  - "Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531). arXiv."
  - "Buciluǎ, C., Caruana, R., & Niculescu-Mizil, A. (2006). [Model compression](https://doi.org/10.1145/1150402.1150464). KDD."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [softmax, label-smoothing, cross-entropy, quantization]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-knowledge-distillation.png
og_image_alt: Destilación, cómo una red grande enseña a una pequeña
last_modified_at: 2026-12-29
---

{% include glossary/knowledge-distillation.liquid %}

## La fórmula

$$L = \alpha\, T^2\, \text{KL}\big(p^{T} \,\|\, q^{T}\big) + (1 - \alpha)\, \text{CE}(y, q)$$

Aquí $$L$$ es la pérdida, que el entrenamiento reduce, $$p$$ son las probabilidades del maestro, $$q$$ las del alumno y $$y$$ la etiqueta. KL mide cuánto se aleja el alumno del maestro; CE, cuánto se equivoca en la etiqueta, y $$\alpha$$ decide qué importa más. La temperatura $$T$$ acerca las probabilidades entre sí, y las dudas pequeñas se vuelven visibles. La $$T$$ escrita arriba indica que las probabilidades se calcularon con esa temperatura. Una temperatura alta reduce el [gradiente](/glossary/gradient-descent/), y el factor $$T^2$$ le devuelve su tamaño.

```python
import torch
import torch.nn.functional as F

teacher = torch.tensor([-9.18, -9.17, 1.15, 9.61, -12.68, -8.18, -9.38, -2.17, 9.47, 1.59])   # what it thinks of a 3

for T in (1, 4):
    print(T, [round(p, 3) for p in (teacher / T).softmax(0).tolist()])

def loss(student, teacher, label, T=4.0, alpha=0.5):
    soft = F.kl_div((student / T).log_softmax(-1), (teacher / T).softmax(-1), reduction="batchmean") * T * T
    hard = F.cross_entropy(student, label)
    return alpha * soft + (1 - alpha) * hard

print(loss(torch.zeros(1, 10), teacher[None], torch.tensor([3])))    # a student that knows nothing yet
```

<pre class="gl-out" markdown="0"><code>1 [0.0, 0.0, 0.0, 0.535, 0.0, 0.0, 0.0, 0.0, 0.465, 0.0]
4 [0.004, 0.004, 0.052, 0.432, 0.002, 0.005, 0.004, 0.023, 0.417, 0.058]
tensor(9.6961)</code></pre>

Entre corchetes están las probabilidades de las diez cifras, de cero a nueve. Con temperatura 1 solo se ven el tres y el ocho. Con temperatura 4 se nota que la cifra también se parece un poco a un dos y a un nueve. El último número es el error de un alumno que todavía no sabe nada.

## Cuánto aporta

Tomamos cien cifras y un alumno diminuto de 610 parámetros. El maestro es 157 veces más grande. Son promedios de veinte pruebas.

| Quién | Acertó en cifras nuevas |
|---|---|
| El maestro | 96,5% |
| Un alumno que recibió solo las etiquetas | 82,0% |
| Un alumno que recibió las dudas del maestro | 86,8% |

Los ejemplos eran los mismos, y los pesos iniciales también. El segundo alumno ganó en las veinte pruebas.

## Cómo se hace con los modelos de lenguaje

Muchas veces las probabilidades del maestro no están al alcance, y se aprende directamente de sus textos. Él escribe soluciones y el modelo pequeño las repite. Así la empresa DeepSeek les pasó el razonamiento de su modelo grande R1 a modelos Qwen y Llama más pequeños. El nombre «destilación» lo pusieron Geoffrey Hinton y sus colegas en 2015, y la idea ya se había probado en 2006.
