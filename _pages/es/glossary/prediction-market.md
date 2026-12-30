---
layout: term
permalink: /es/glossary/prediction-market/
term: prediction-market
title: "Mercado de predicción"
aka: "Prediction market, mercado de pronósticos"
seo_title: "Mercado de predicción, el precio como pronóstico"
seo_description: "En un mercado de predicción se negocian participaciones en sucesos futuros, y el precio se lee como probabilidad. Cómo funciona, qué acierta y cuándo falla."
answer: "Un mercado de predicción es una bolsa en la que se apuesta dinero a sucesos futuros. Por ejemplo, una participación «el partido ganará las elecciones» paga 100 centavos si gana y nada si pierde. Si se compra a 70 centavos, el mercado da a la victoria una probabilidad de cerca del 70%. El precio reúne lo que saben muchas personas, porque quien vea un error en el precio puede ganar dinero si tiene razón. Los más conocidos son Polymarket y Kalshi. Pronostican bastante bien, pero se equivocan, y en algunos países se consideran juego de azar y están prohibidos."
draw:
  label: "Cuántos puntos falla en promedio un pronóstico. Una opinión 14,7, el precio tras 50 participantes 3,6, tras 200 participantes 2,7."
  rows:
    - { name: "una opinión", width: 100, text: "14,7", rest: true }
    - { name: "50 personas", width: 24, text: "3,6" }
    - { name: "200 personas", width: 18, text: "2,7" }
  note: "Cuántos puntos porcentuales falla en promedio el pronóstico de un suceso inventado. Cuantas más personas han movido el precio hacia su opinión, más cerca está de la verdad. Los números son del programa de abajo."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "Una comprobación de Polymarket con miles de mercados, con gráficos y errores"
sources:
  - "Wolfers, J., & Zitzewitz, E. (2004). [Prediction markets](https://doi.org/10.1257/0895330041371321). Journal of Economic Perspectives, 18(2), 107–126."
  - "Arrow, K. J., Forsythe, R., Gorham, M., et al. (2008). [The promise of prediction markets](https://doi.org/10.1126/science.1157679). Science, 320(5878), 877–878."
near: [calibration, longshot-bias, brier-score, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-prediction-market.png
og_image_alt: "Mercado de predicción, el precio como pronóstico"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Por qué el precio se parece a una probabilidad

Supongamos que usted cree que un suceso ocurrirá en 80 casos de cada 100, y la participación cuesta 70 centavos. En promedio le dará 80 centavos, así que conviene comprar. Quien cree que la probabilidad es del 60% se la venderá con gusto. Cuando muchos quieren comprar, el precio sube, y cuando muchos quieren vender, baja, hasta que hay tantas compras como ventas.

Al final el precio se detiene en algún lugar entre las opiniones de los participantes. No coincide con el pronóstico de nadie en particular. Es un compromiso en el que pesa más quien ha apostado más.

## Por qué muchos ven mejor que uno

El programa de abajo toma 3000 sucesos inventados cuya probabilidad conocemos. Supongamos que uno de ellos tiene una probabilidad del 40%. Cada participante tiene su opinión, y no es exacta. Uno se queda corto y otro se pasa. Llegan uno tras otro, y cada uno mueve un poco el precio hacia su opinión.

```python
import random

random.seed(0)
def market(truth, traders):                                  # traders come one by one and move the price towards their opinion
    price, opinions = 0.5, []
    for _ in range(traders):
        opinion = min(0.99, max(0.01, random.gauss(truth, 0.2)))
        price += 0.05 * (opinion - price)
        opinions.append(opinion)
    return price, opinions

for traders in (10, 50, 200):
    misses = []
    for _ in range(3000):
        truth = random.uniform(0.1, 0.9)
        price, opinions = market(truth, traders)
        misses.append(abs(price - truth))
    print(f"{traders:3} traders: the price is off by {100 * sum(misses) / 3000:4.1f} points")
alone = [abs(market(t, 1)[1][0] - t) for t in [random.uniform(0.1, 0.9) for _ in range(3000)]]
print(f"one opinion alone is off by {100 * sum(alone) / 3000:4.1f} points")
```

<pre class="gl-out" markdown="0"><code> 10 traders: the price is off by 12.6 points
 50 traders: the price is off by  3.6 points
200 traders: the price is off by  2.7 points
one opinion alone is off by 14.7 points</code></pre>

Cada línea dice en cuántos puntos porcentuales falla el precio en promedio (*is off by*). Si la probabilidad real es del 40% y el precio dice un 45%, falla en 5 puntos. Al principio el precio está en el 50%, y diez participantes (*10 traders*) no alcanzan a moverlo mucho, así que falla en 12,6. Después de cincuenta (*50 traders*) falla en promedio 3,6 puntos porcentuales, mientras que una sola opinión (*one opinion alone*) falla 14,7. Los errores en sentidos opuestos se compensan.

Hay una condición importante. En el programa cada uno se equivoca a su manera. Si todos han leído la misma noticia falsa, sus errores van en el mismo sentido, y no servirá de nada que sean muchos.

## Qué tan exactos son los mercados reales

Para [un artículo de este blog](/blog/2026/polymarket-accuracy/) se compararon los precios de Polymarket con lo que ocurrió después. Se tomaron 18 157 mercados en los que de verdad se compraba y se vendía, con su precio de una semana antes del final, y se agruparon por precio. Si en un grupo el precio ronda los 25 centavos, debería cumplirse cerca del 25% de los sucesos. La diferencia entre el precio y la proporción de sucesos que se cumplieron fue de 1,8 puntos porcentuales en promedio. Así se comprueba la [calibración](/glossary/calibration/). También es útil mirar la [puntuación de Brier](/glossary/brier-score/), una nota que además premia los pronósticos acertados y cercanos al 0% o al 100%.

Un solo caso no demuestra nada. Si el mercado daba un 80% y el suceso no ocurrió, no tiene por qué haberse equivocado, porque un suceso con una probabilidad del 80% no ocurre una de cada cinco veces.

## Cuándo no hay que fiarse del precio

- **Casi nadie compra ni vende.** El número de la pantalla puede venir de una apuesta casual de unos pocos dólares.
- **El suceso es muy improbable.** Por las participaciones en sucesos casi imposibles se paga más de lo que valen. Es el [sesgo favorito-longshot](/glossary/longshot-bias/).
- **Falta mucho para el final.** El dinero queda inmovilizado mucho tiempo, y pocos quieren corregir un pequeño error del precio.
- **Alguien sabe más o influye en el resultado.** Quien sabe más acerca el precio a la verdad, y quien controla el resultado puede hacer que el suceso se ajuste a su apuesta. Los dos ganan a costa de los demás.

## De dónde viene la idea

Se apostaba a las elecciones mucho antes de internet. En 1988 la Universidad de Iowa abrió un pequeño mercado para investigar, en el que estudiantes y profesores compraban y vendían participaciones que pagaban según el resultado de cada candidato. En 2008 más de veinte académicos, en su mayoría economistas y entre ellos varios premios Nobel, pidieron en la revista *Science* a las autoridades de Estados Unidos que facilitaran estos mercados, porque sus pronósticos son útiles para todos.

Esta página explica cómo funciona el mercado y no aconseja apostar. Las comisiones y la diferencia entre el precio de compra y el de venta se comen pronto una pequeña ventaja.
