---
layout: page
title: sobre el blog
permalink: /es/about/
seo_title: Sobre el blog
full_title: Sobre el blog Models of Mind
seo_description: "Cómo ven, deciden y entienden las personas y las máquinas. El blog de Eva Koroleva, con modelos desde cero, código abierto y cuatro cursos gratuitos."
film: "Una nube de partículas se convierte en una neurona, una red neuronal, un paisaje de energía libre y un cerebro, y al final en el logo del blog"
# the questions of _pages/about.md in the same order; their posts are taken from there
questions:
  - ¿Es la mente una computadora?
  - ¿Por qué sentimos algo?
  - ¿Puede una máquina tener una idea nueva?
  - ¿Se puede decidir sin sentir?
  - ¿Es racional ser bueno?
  - Cuando una multitud apuesta sobre el futuro, ¿cuántas veces acierta?
---

{% assign english = site.pages | where: 'url', '/about/' | first %}

<div class="about" markdown="1">

# Sobre Models of Mind

«Modelo de la mente» es una expresión con doble fondo. En psicología se llama así a una teoría de cómo las personas ven, recuerdan y deciden; en machine learning, a una red que lee, mira y escucha y que nadie entiende del todo, ni siquiera quienes la construyeron. Este blog trata de las dos cosas, porque cada una ha empezado a explicar la otra.

{% include about_film.liquid %}

Los modelos de lenguaje [predicen lo que harán las áreas del lenguaje del cerebro](/blog/2026/brain-and-ai-models/) mejor que cualquier modelo que los neurocientíficos hayan armado a mano. Para imitar una sola [neurona de la corteza](/blog/2026/cognitive-science-02-biological-neuron/), y eso que era simulada, hizo falta una red de siete capas. Y un modelo de visión al que se le pregunta por [letras muy juntas](/blog/2026/cognitive-science-05-attention-binding/) le pone a una el color de su vecina, el mismo error que cometemos las personas cuando las letras pasan en un destello.

¿Quién que trabaje en IA no sueña en secreto con resolver el problema de la conciencia? Yo también. Mientras tanto escribo modelos desde cero, hago experimentos y [publico el código](https://github.com/mlsamurai/articles). Cotejo los Transformers con los pesos publicados, las teorías con las pruebas de los dos bandos y las promesas de los [bots de trading](/blog/2026/ai-crypto-trading/) con seis años de precios. A veces los datos [me engañan primero a mí](/blog/2026/polymarket-accuracy/#the-volume-trap-why-big-markets-seem-to-underprice-longshots), y entonces el artículo cuenta cómo lo lograron.

## Preguntas a las que siempre vuelvo

<ul class="about-questions">
{% for q in english.questions %}{% assign es_url = q.url | prepend: '/es' %}{% assign text = site.es | where: 'url', es_url | first %}<li><a href="{{ q.url | relative_url }}"><span class="about-picture">{% include cover_img.liquid src=text.thumbnail plate=true lazy=true %}</span>{{ page.questions[forloop.index0] }}</a></li>
{% endfor %}</ul>

Si prefiere ir en orden, empiece por los [cursos gratuitos](/teaching/). Dos tratan de los Transformers, el tercero, de ciencia cognitiva y el cuarto, de las matemáticas que sostienen todo lo demás, y cada lección es un notebook que puede ejecutar por su cuenta.

Soy [Eva Koroleva](https://evakoroleva.com/es/), ingeniera de machine learning y científica cognitiva. En [Koroleva Lab](https://korolevalab.com/es/) hago herramientas prácticas con IA para el trading y la ciberseguridad.

Si quiere trabajar conmigo en este blog, vea los [puestos abiertos](/jobs/).

</div>
