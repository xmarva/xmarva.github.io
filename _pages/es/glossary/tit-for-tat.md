---
layout: term
permalink: /es/glossary/tit-for-tat/
term: tit-for-tat
title: "Toma y daca"
aka: "Tit for tat, TFT, ojo por ojo"
seo_title: "Toma y daca, la estrategia sencilla que ganó"
seo_description: "La estrategia toma y daca coopera primero y después repite la última jugada del otro. Cómo ganó los torneos de Axelrod y qué ocurre tras un solo malentendido."
answer: "Toma y daca es una estrategia para juegos que se repiten muchas veces con el mismo compañero. Empiece por confiar y después haga lo que hizo el otro la última vez. Si cooperó, usted coopera, y si traicionó, usted traiciona una vez como respuesta. Esta regla tan corta ganó los dos torneos de Robert Axelrod, hacia 1980, contra programas mucho más astutos. También tiene un punto débil. Si uno de los dos se equivoca sin querer, pueden seguir castigándose sin fin."
draw:
  label: "Catorce rondas de dos jugadores que siguen la regla toma y daca. En la quinta Ana traiciona por error, y después se traicionan por turnos hasta el final."
  strips:
    - { name: "Ana", cells: ["-", "-", "-", "-", "+", "-", "+", "-", "+", "-", "+", "-", "+", "-"] }
    - { name: "Beto", cells: ["-", "-", "-", "-", "-", "+", "-", "+", "-", "+", "-", "+", "-", "+"] }
  note: "Catorce rondas, de izquierda a derecha. Los dos juegan a toma y daca. Una celda de color intenso es una traición. En la quinta ronda Ana se equivocó, y desde entonces se traicionan por turnos."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Un torneo de doce estrategias y qué ve en él un filósofo de la moral"
sources:
  - "Axelrod, R. (1980). [Effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400101). Journal of Conflict Resolution, 24(1), 3–25."
  - "Axelrod, R. (1980). [More effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400301). Journal of Conflict Resolution, 24(3), 379–403."
  - "Nowak, M., & Sigmund, K. (1992). [Tit for tat in heterogeneous populations](https://doi.org/10.1038/355250a0). Nature, 355, 250–253."
  - "Knight, V., Campbell, O., Harper, M., Gaffney, T. J., & Glynatsi, N. E. (2025). [Reviving, reproducing, and revisiting Axelrod’s second tournament](https://arxiv.org/abs/2510.15438). arXiv."
near: [prisoners-dilemma, shadow-of-the-future, nash-equilibrium, stag-hunt]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-tit-for-tat.png
og_image_alt: "Toma y daca, la estrategia sencilla que ganó"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué gana una regla tan sencilla

El juego es el [dilema del prisionero](/glossary/prisoners-dilemma/). En cada ronda dos personas deciden si cooperar o traicionar. Si las dos cooperan, ganan 3 puntos cada una. Si solo una traiciona, ella gana 5 y la otra 0. Si traicionan las dos, ganan 1 cada una. Juntas ganan más si cooperan, pero a cada una por separado le conviene traicionar, haga lo que haga la otra. Si el juego se repite muchas veces, importa cómo se responde a las jugadas del otro.

Axelrod invitó a investigadores a enviar programas e hizo jugar a cada uno contra todos los demás. Después miró qué tenían en común los que tuvieron éxito. Encontró cuatro cualidades, y toma y daca las tiene todas.

- **Es amable.** Nunca traiciona primero.
- **Es firme.** Responde a una traición enseguida, así que no conviene intentar aprovecharse de quien la sigue.
- **Perdona.** En cuanto el otro vuelve a cooperar, olvida el pasado.
- **Es clara.** El otro entiende pronto cómo se comporta y qué puede esperar.

En una partida, es decir, en todas las rondas con un mismo compañero, nunca saca más puntos que él, porque nunca traiciona primero. Ganó el torneo por la suma de puntos de todas las partidas, porque con la mayoría de sus compañeros logró cooperar.

## Un solo error

En la vida las personas se distraen o interpretan mal lo que hace el otro. Veamos qué ocurre si Ana (*Ann*) quiere cooperar y una vez traiciona por error. En el programa cada signo es una ronda, `+` es cooperar y `-` es traicionar.

```python
import random

def tit_for_tat(partner):
    return partner[-1] if partner else "+"

def generous(partner):                                       # forgives one betrayal out of three
    if partner and partner[-1] == "-" and random.random() < 1 / 3:
        return "+"
    return tit_for_tat(partner)

def play(rule, rounds=14, slip=4):
    ann, bob = "", ""
    for r in range(rounds):
        a, b = rule(bob), rule(ann)
        if r == slip:
            a = "-"                                          # Ann meant to cooperate, but something went wrong
        ann, bob = ann + a, bob + b
    return ann, bob

random.seed(0)
for rule in (tit_for_tat, generous):
    ann, bob = play(rule)
    print(rule.__name__)
    print("  Ann", ann)
    print("  Bob", bob)
```

<pre class="gl-out" markdown="0"><code>tit_for_tat
  Ann ++++-+-+-+-+-+
  Bob +++++-+-+-+-+-
generous
  Ann ++++-+-+++++++
  Bob +++++-+-++++++</code></pre>

La primera pareja juega a toma y daca (*tit_for_tat*). En la quinta ronda Ana traiciona sin querer. Beto (*Bob*) responde con una traición, Ana responde a su respuesta, y así hasta el final, aunque ninguno de los dos quería pelear.

La segunda pareja es algo más generosa (*generous*). Responde a una traición en dos casos de cada tres, y en el tercero la deja pasar. Tras el error vienen dos traiciones de Beto y una de Ana. Después Ana deja pasar la segunda de Beto, y los dos vuelven a cooperar.

## Cuánto perdonar

Si se perdona muy pocas veces, la pelea dura mucho. Si se perdona demasiado, al otro le conviene traicionar y esperar el perdón. Con los puntos del torneo de Axelrod, que son los de arriba, los matemáticos calcularon el límite. Se puede perdonar una traición de cada tres sin que a nadie le convenga abusar de ello.

Cuanto más gana quien traiciona, menos conviene perdonar.

## ¿Es toma y daca siempre la mejor estrategia?

No. El éxito de una estrategia depende de quién más juega. En 2025 unos investigadores lograron que los programas conservados del segundo torneo volvieran a funcionar y lo repitieron 25 000 veces. Toma y daca quedó primera en cerca del 63% de las ejecuciones. Si todos los demás traicionan en cada ronda, toma y daca queda un poco por detrás de ellos, porque pierde la primera ronda con cada uno.

Además, necesita encuentros futuros. Si usted ve a una persona por primera y última vez, no tendrá ocasión de responder a lo que ella haga. De eso trata la página sobre [la sombra del futuro](/glossary/shadow-of-the-future/).
