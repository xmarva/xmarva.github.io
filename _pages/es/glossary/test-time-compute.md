---
layout: term
permalink: /es/glossary/test-time-compute/
term: test-time-compute
title: Cómputo en inferencia
aka: Test-time compute, inference-time compute, best-of-n
seo_title: Test-time compute, por qué un modelo mejora con tiempo
seo_description: "Cómo el voto y la comprobación suben la precisión del mismo modelo, cuándo el voto hace daño y qué hacen los modelos de razonamiento. Imagen viva y código."
answer: Un modelo puede mejorar sin aprender nada más, solo gastando más cómputo en la pregunta. Le dejan pensar más tiempo o resolver el problema muchas veces, y después se elige la mejor respuesta.
play:
  chance: Un intento acierta
  tries: Intentos
  vote: Acierta la mayoría
  check: Acierta al menos uno
  won: "Aciertan {right} de {n}, y la mayoría no se equivocó."
  lost: "Aciertan {right} de {n}, y la mayoría se equivocó."
  again: Resolver otra vez
  note: Los círculos llenos son soluciones correctas. Contamos el peor caso, en el que todos los que fallaron dieron el mismo número. Por lo general cada uno falla a su manera, y el voto funciona todavía mejor.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Cómo le enseñaron a un modelo a pensar en voz alta y a probar caminos"
sources:
  - "Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2022). [Self-consistency improves chain of thought reasoning in language models](https://arxiv.org/abs/2203.11171). ICLR 2023."
  - "Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). [Scaling LLM test-time compute optimally can be more effective than scaling model parameters](https://arxiv.org/abs/2408.03314). ICLR 2025."
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
near: [chain-of-thought, grpo, softmax, beam-search]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-test-time-compute.png
og_image_alt: Test-time compute, por qué un modelo mejora con tiempo
last_modified_at: 2026-12-28
---

{% include glossary/test-time-compute.liquid %}

## El voto {#votes}

$$P = \sum_{k > n/2} \binom{n}{k}\, p^k (1-p)^{n-k}$$

El problema se resuelve muchas veces y gana la respuesta que más se repite. Eso es la autoconsistencia. DeepSeekMath 7B resolvía al primer intento el 51,7% de los problemas del conjunto MATH y con un voto entre 64 intentos el 60,9%, sin que cambiara un solo peso.

```python
from math import comb

def vote(p, n):        # the right answer gets more than half of n attempts
    return sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n // 2 + 1, n + 1))

def verify(p, n):      # one right attempt is enough if something can recognise it
    return 1 - (1 - p) ** n

for p in (0.4, 0.6):
    for n in (1, 5, 25):
        print(p, n, f"vote {vote(p, n):.3f}   check {verify(p, n):.3f}")
```

<pre class="gl-out" markdown="0"><code>0.4 1 vote 0.400 check 0.400
0.4 5 vote 0.317 check 0.922
0.4 25 vote 0.154 check 1.000
0.6 1 vote 0.600 check 0.600
0.6 5 vote 0.683 check 0.990
0.6 25 vote 0.846 check 1.000</code></pre>

El voto refuerza lo que hay. Si el modelo acierta en 60 casos de 100, la multitud casi siempre acierta. Si acierta en 40, la multitud se equivoca con seguridad, y cuanto más grande, más segura.

## La comprobación

A veces una respuesta correcta es fácil de reconocer. El programa pasa las pruebas, la demostración cierra, el número cumple la ecuación. Entonces basta un intento afortunado, y hasta un modelo débil con el 40% llega al 92% en cinco pruebas. Por eso todo esto funciona mejor en código y matemáticas que en los ensayos.

## Modelos de razonamiento {#reasoning-models}

En lugar de muchos intentos cortos se puede dar uno largo. Con aprendizaje por refuerzo, un modelo de razonamiento se acostumbra a escribir un borrador, dudar, volver atrás y revisarse. Cuánto debe pensar suele ser un ajuste aparte, el reasoning effort. Los tokens del borrador también cuestan dinero y tiempo, así que en preguntas sencillas conviene bajarlo.
