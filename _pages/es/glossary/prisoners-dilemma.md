---
layout: term
permalink: /es/glossary/prisoners-dilemma/
term: prisoners-dilemma
title: Dilema del prisionero
aka: Prisoner’s dilemma
seo_title: Dilema del prisionero, juegue contra «toma y daca»
seo_description: "El dilema del prisionero para jugarlo. Por qué a los dos les conviene traicionar, qué cambia la repetición y cómo «toma y daca» ganó el torneo de Axelrod."
answer: Dos personas deciden por separado si cooperar o traicionar. Haga lo que haga la otra, traicionar rinde más, así que las dos traicionan, y las dos salen perdiendo. La salida aparece cuando van a volver a encontrarse.
play:
  partners:
    - { id: tit, name: Toma y daca }
    - { id: grudger, name: Rencoroso }
    - { id: defector, name: Traidor }
    - { id: stranger, name: Desconocido }
  you: usted
  they: su par
  start: "Le toca a usted. No le diré cuántas rondas hay, o traicionaría en la última."
  cooperate: Cooperar
  defect: Traicionar
  again: Jugar otra vez
  CC: Los dos cooperaron, 3 puntos cada uno.
  CD: "Lo traicionaron. Usted 0, su par 5."
  DC: "Traicionó a quien confiaba. Usted 5, su par 0."
  DD: "Los dos traicionaron, 1 punto cada uno."
  was: "El desconocido jugaba como «{name}»."
  peaceful: "Diez rondas sin traiciones, 30 puntos cada uno. Entre los dos no se puede ganar más."
  less: Se acabaron las rondas. De tanto traicionarse, ninguno llegó a 30.
  more: "Se acabaron las rondas. Pasó de 30, a costa del otro. A la larga eso deja de rendir."
  used: "Se acabaron las rondas. Su par pasó de 30, y todo a costa suya."
  hopeless: "Se acabaron las rondas. Con quien siempre traiciona no hay paz posible."
  yours: Sus puntos
  theirs: Los de su par
  peace: Si ambos hubieran cooperado
  note: Los puntos son los del torneo de Robert Axelrod. La celda clara es cooperación, la roja es traición.
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "De Hobbes y Hume al torneo de Axelrod, y qué queda de la moral"
sources:
  - "Flood, M. M. (1952). [Some experimental games](https://www.rand.org/pubs/research_memoranda/RM789-1.html). RAND Research Memorandum RM-789-1."
  - "Axelrod, R. (1980). [Effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400101). *Journal of Conflict Resolution*, 24(1), 3–25."
  - "Axelrod, R., & Hamilton, W. D. (1981). [The evolution of cooperation](https://doi.org/10.1126/science.7466396). *Science*, 211(4489), 1390–1396."
  - "Knight, V., Campbell, O., Harper, M., Gaffney, T. J., & Glynatsi, N. E. (2025). [Reviving, reproducing, and revisiting Axelrod’s second tournament](https://arxiv.org/abs/2510.15438). arXiv."
near: [nash-equilibrium, tit-for-tat, shadow-of-the-future, stag-hunt]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prisoners-dilemma.png
og_image_alt: Dilema del prisionero, juegue contra «toma y daca»
last_modified_at: 2026-12-29
---

{% include glossary/prisoners-dilemma.liquid %}

## Por qué conviene traicionar

En las celdas están sus puntos, los de usted.

| | El otro coopera | El otro traiciona |
|---|---|---|
| Usted coopera | 3 | 0 |
| Usted traiciona | 5 | 1 |

Compare las filas. Si el otro coopera, traicionar da 5 en lugar de 3. Si traiciona, da 1 en lugar de 0. El razonamiento es impecable, los dos lo hacen, y se van con un punto cuando podían llevarse tres. A esto se le llama equilibrio de Nash. Ninguno puede mejorar su resultado si cambia solo su propia decisión.

Hay dilema con cualquier número, siempre que se mantenga el orden. Lo que más da es traicionar a quien coopera. Es la tentación, $$T$$, aquí 5. Después vienen la recompensa por cooperar los dos, $$R$$, aquí 3, y el castigo por traicionarse los dos, $$P$$, aquí 1. El que menos recibe es el traicionado, $$S$$, aquí 0.

$$T > R > P > S$$

## Qué cambia el futuro

Supongamos que después de cada ronda hay otra con probabilidad $$w$$. Entonces la traición rinde hoy, y la cuenta llega mañana. Con alguien que paga con la misma moneda conviene cooperar si

$$w \ge \max\left(\frac{T - R}{T - P},\ \frac{T - R}{R - S}\right) = \frac{2}{3}$$

Es decir, conviene cooperar si la probabilidad de otra ronda es de al menos dos tercios. A la influencia de los encuentros futuros en la decisión de hoy Robert Axelrod la llamó la sombra del futuro. A un vecino le cumplimos la palabra con más gusto que a un compañero de viaje al que no veremos más.

```python
PAYS = {"CC": 3, "CD": 0, "DC": 5, "DD": 1}  # me first, then you

tit_for_tat = lambda mine, yours: yours[-1] if yours else "C"
always_defect = lambda mine, yours: "D"
grudger = lambda mine, yours: "D" if "D" in yours else "C"

def match(a, b, rounds=200):
    A, B = "", ""
    for _ in range(rounds):
        A, B = A + a(A, B), B + b(B, A)
    return sum(PAYS[x + y] for x, y in zip(A, B))

players = {"tit for tat": tit_for_tat, "always defect": always_defect, "grudger": grudger}
for name, one in players.items():
    print(f"{name}: {sum(match(one, other) for other in players.values())}")
```

<pre class="gl-out" markdown="0"><code>tit for tat: 1399
always defect: 608
grudger: 1399</code></pre>

Cada una de las tres estrategias jugó 200 rondas con cada una, incluida ella misma. A la derecha está la suma de sus puntos. Tit for tat, «toma y daca», repite la última jugada del otro. Always defect traiciona siempre. Grudger coopera hasta la primera traición y después traiciona hasta el final.

## Quién ganó el torneo

Axelrod les pidió programas a investigadores y los enfrentó entre sí. Ganó el más corto, «toma y daca», del psicólogo Anatol Rapoport. Empieza con confianza y después repite la última jugada del otro. Al segundo torneo llegaron 62 programas, todos sabían a quién había que ganarle, y volvió a ganar. Cuando hace poco repitieron ese torneo 25 000 veces, quedó primero en cerca del 63%.

En una partida suelta no puede ganarle a su par. Gana el torneo porque sabe llevarse bien con la mayoría.

## De dónde salieron los prisioneros

El juego lo inventaron en 1950 Merrill Flood y Melvin Dresher, de la corporación RAND. A los prisioneros, interrogados en celdas separadas, los agregó Albert Tucker cuando se lo explicaba a unos psicólogos, y ahí siguen desde entonces.
