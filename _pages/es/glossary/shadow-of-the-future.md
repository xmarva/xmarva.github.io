---
layout: term
permalink: /es/glossary/shadow-of-the-future/
term: shadow-of-the-future
title: "La sombra del futuro"
aka: "Shadow of the future, juegos repetidos"
seo_title: "La sombra del futuro, por qué cumplimos la palabra"
seo_description: "La sombra del futuro es cuánto influyen los encuentros por venir en lo que hacemos hoy. Cuándo conviene ser honesto, un cálculo y una tregua en las trincheras."
answer: "La sombra del futuro es la influencia de los encuentros por venir en lo que hacemos hoy. Es más fácil engañar a una persona a la que no se volverá a ver que a un vecino, porque el vecino se acordará. Cuanto más probable es el próximo encuentro, más cara sale una traición, y llega un momento en que conviene ser honesto incluso a quien solo piensa en sí mismo. La expresión la popularizó Robert Axelrod en los años ochenta, cuando estudiaba cómo las personas empiezan a cooperar sin un jefe ni un juez."
draw:
  label: "Puntos que se ganan en toda la relación si el próximo encuentro ocurre con una probabilidad del 90 por ciento. Quien siempre es honesto 30, quien traiciona una vez sí y otra no 26,3, quien siempre traiciona 14."
  rows:
    - { name: "honesto", width: 100, text: "30" }
    - { name: "por turnos", width: 88, text: "26,3", rest: true }
    - { name: "traidor", width: 47, text: "14", rest: true }
  note: "Cuántos puntos gana en promedio un jugador en toda la relación si después de cada encuentro hay otro con una probabilidad del 90%. «Por turnos» es quien traiciona una vez sí y otra no. El compañero responde a la traición con traición."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Los campesinos de Hume, las trincheras de la Primera Guerra Mundial y por qué repetir solo hace posible la cooperación"
sources:
  - "Axelrod, R., & Hamilton, W. D. (1981). [The evolution of cooperation](https://doi.org/10.1126/science.7466396). Science, 211(4489), 1390–1396."
  - "Hume, D. (1740). [A treatise of human nature, book 3, part 2, section 5](https://davidhume.org/texts/t/3/2/5). Hume Texts Online."
  - "Ashworth, T. (1980). [Trench warfare 1914–1918: the live and let live system](https://doi.org/10.1007/978-1-349-04356-9). Macmillan."
near: [tit-for-tat, prisoners-dilemma, social-contract, nash-equilibrium]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-shadow-of-the-future.png
og_image_alt: "La sombra del futuro, por qué cumplimos la palabra"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Dos campesinos

El ejemplo es del filósofo David Hume, del siglo XVIII. Imagine que usted y yo somos campesinos y vecinos. Su trigo está maduro hoy, y el mío lo estará mañana. A los dos nos vendría bien que yo le ayudara hoy y usted me ayudara mañana. Pero no confío en usted y no voy. Mañana tampoco vendrá usted, y los dos perderemos parte de la cosecha.

Sin embargo, el año que viene también habrá cosecha. Si ayudo ahora, usted tiene un motivo para devolverme el favor, porque dentro de un año volverá a necesitar ayuda. El futuro funciona como garantía, aunque nadie haya firmado nada.

## Cuándo empieza a convenir la honestidad

Contémoslo en puntos. Las reglas son las del [dilema del prisionero](/glossary/prisoners-dilemma/). Si los dos son honestos, cada uno gana 3 puntos por ronda. Si uno engaña a quien fue honesto, se lleva 5 y el otro 0. Si engañan los dos, 1 cada uno.

Su compañero juega a [toma y daca](/glossary/tit-for-tat/), es decir, repite lo que usted hizo la última vez. Usted puede ser siempre honesto, traicionar siempre o alternar, es decir, traicionar en una ronda y ser honesto en la siguiente. Quien alterna gana 5 puntos, después 0, después otra vez 5, porque el compañero repite cada jugada suya una ronda más tarde.

```python
print("next round  honest  traitor  by turns")
for w in (0.2, 0.5, 0.6, 0.7, 0.8, 0.9):                     # the chance that you will meet once more
    honest = 3 / (1 - w)                                     # 3 points in every round
    traitor = 5 + 1 * w / (1 - w)                            # 5 points once, then 1 in every round
    turns = 5 / (1 - w ** 2)                                 # betrays, makes up, betrays again: 5, 0, 5, 0 …
    print(f"{w:10.0%}  {honest:6.1f}  {traitor:7.1f}  {turns:8.1f}")
```

<pre class="gl-out" markdown="0"><code>next round  honest  traitor  by turns
       20%     3.8      5.2       5.2
       50%     6.0      6.0       6.7
       60%     7.5      6.5       7.8
       70%    10.0      7.3       9.8
       80%    15.0      9.0      13.9
       90%    30.0     14.0      26.3</code></pre>

A la izquierda está la probabilidad de otro encuentro (*next round*). Después, cuántos puntos gana en promedio en toda la relación quien siempre es honesto (*honest*), quien siempre traiciona (*traitor*) y quien lo hace por turnos (*by turns*).

Si es poco probable volver a verse, un 20%, conviene traicionar. Con un 60% quien alterna con astucia todavía va un poco por delante. A partir de un 67% aproximadamente, es decir, dos tercios, la honestidad es lo que más conviene de las tres, y con un 90% supera con mucho a la traición constante. En ese caso hay diez encuentros en promedio, y quien es honesto gana 3 puntos en cada uno.

## Una tregua en las trincheras

Durante la Primera Guerra Mundial, en las zonas tranquilas del frente, las mismas unidades británicas y alemanas pasaban semanas unas frente a otras. Sin negociar nada empezaron a respetarse. Disparaban a ciertas horas y a sitios donde no había nadie. Si un lado rompía ese orden, el otro respondía con disparos de verdad, y los dos sabían que al día siguiente seguirían allí.

Los mandos acabaron con esa tregua al ordenar asaltos a las trincheras enemigas. El mando podía comprobar el resultado de un asalto, así que los soldados ya no podían fingir que combatían, y la tregua se deshizo. No todos están de acuerdo en que aquello fuera un dilema del prisionero. El estadístico Andrew Gelman señaló que disparar menos también era más seguro para cada soldado por separado, así que casi no había motivos para romper la tregua.

## Cuándo la sombra del futuro es corta

- **Tratos de una sola vez.** Es más fácil engañar a un turista que se va mañana que a un cliente habitual.
- **La última ronda.** Si todos saben que es el último encuentro, ya no hay nada que temer. Por eso es mejor que el final no se conozca de antemano.
- **El anonimato.** Si nadie sabrá quién es usted, la traición no tiene consecuencias.

Por eso las tiendas y los sitios web tienen reseñas y puntuaciones. Un comprador quizá no vuelva, pero otros leerán lo que escribió. Así, engañar tiene consecuencias incluso en un trato de una sola vez.

## Qué no garantiza un futuro largo

Un futuro largo hace posible la cooperación, pero no la asegura. Si todos alrededor traicionan y esperan lo mismo de usted, no conviene ser el único honesto, por muchos encuentros que queden. Alguien tiene que empezar por confiar.
