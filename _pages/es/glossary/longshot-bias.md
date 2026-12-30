---
layout: term
permalink: /es/glossary/longshot-bias/
term: longshot-bias
title: "Sesgo favorito-longshot"
aka: "Favourite–longshot bias, sesgo del caballo perdedor"
seo_title: "Sesgo favorito-longshot en las apuestas, con números"
seo_description: "Se paga de más por los ganadores improbables y de menos por los favoritos. Cuánto cuesta en las carreras y en Polymarket, por qué ocurre y un modelo en Python."
answer: "El sesgo favorito-longshot es la costumbre de pagar demasiado por ganancias poco probables. En las carreras se apuesta con gusto a un caballo que casi nunca llega primero, porque promete cien veces el dinero. A esos caballos, en inglés *longshots*, se apuesta tanto que el premio se reparte entre muchos y resulta menor de lo debido. Por eso se pierde mucho más que con el favorito, el caballo con más posibilidades. El efecto se notó en 1949, y después se encontró en muchas apuestas y en los mercados de predicción. Casi no se nota cuando la probabilidad de ganar es mediana, y es fuerte cuando es muy baja."
draw:
  label: "Cuánto vuelve en promedio de 100 monedas apostadas. Un caballo que gana el 40 por ciento de las carreras 107, el 15 por ciento 102, el 5 por ciento 87, el 1 por ciento 47."
  rows:
    - { name: "gana el 40%", width: 100, text: "107" }
    - { name: "gana el 15%", width: 95, text: "102" }
    - { name: "gana el 5%", width: 81, text: "87", rest: true }
    - { name: "gana el 1%", width: 44, text: "47", rest: true }
  note: "Cuánto vuelve en promedio de 100 monedas apostadas a un caballo si una moneda de cada diez se apuesta al azar. Cuanto menos gana el caballo, peor es la apuesta. Los números son del modelo de abajo."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "Cómo se ve este sesgo en Polymarket y por qué es difícil ganar dinero con él"
sources:
  - "Griffith, R. M. (1949). [Odds adjustments by American horse-race bettors](https://doi.org/10.2307/1418469). American Journal of Psychology, 62(2), 290–294."
  - "Snowberg, E., & Wolfers, J. (2010). [Explaining the favorite–long shot bias: is it risk-love or misperceptions?](https://doi.org/10.1086/655844) Journal of Political Economy, 118(4), 723–746."
near: [prediction-market, calibration, brier-score, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-longshot-bias.png
og_image_alt: "Sesgo favorito-longshot en las apuestas, con números"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cuánto cuesta el sesgo en las carreras y en Polymarket

En Estados Unidos unos investigadores reunieron los resultados de carreras en las que los caballos salieron a la pista más de seis millones de veces en total. Las apuestas al favorito, el caballo con más dinero apostado, perdían en promedio el 5,5% del dinero. Las apuestas a un caballo cualquiera, elegido al azar, perdían cerca del 23%, en parte porque los organizadores se quedan con una comisión. Las apuestas a caballos que prometían pagar cien veces lo apostado o más perdían cerca del 61%.

Lo mismo se encontró en Polymarket, una bolsa donde se apuesta a sucesos. Allí se compran participaciones que pagan 100 centavos si el suceso ocurre y nada si no ocurre, así que un precio justo de 3 centavos corresponde a una probabilidad del 3%. Para [un artículo de este blog](/blog/2026/polymarket-accuracy/) se compararon los precios de una semana antes del final con los resultados. Las participaciones de 2 a 5 centavos ganaron en el 2,1% de los casos, aunque costaban 3,2 centavos en promedio. Costaban cerca de un 50% más de lo debido. Las de 95 a 98 centavos ganaron algo más a menudo de lo que prometía su precio.

## De dónde puede salir el sesgo

La explicación más sencilla es que algunas personas apuestan sin calcular las probabilidades. Les gusta el nombre del caballo o quieren tener algo que contar. El modelo de abajo muestra que bastan unas pocas personas así.

Corren ocho caballos. Nueve monedas de cada diez las apuestan quienes conocen las probabilidades reales, y reparten el dinero según ellas. Una moneda de cada diez va a cualquier caballo al azar. En este modelo los organizadores no se quedan con nada, y todo el dinero apostado se reparte entre quienes acertaron el ganador.

```python
chances = [0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01]   # how often each of eight horses really wins

print("wins   share of bets  back from 100")
for chance in (0.40, 0.15, 0.05, 0.01):
    share = 0.9 * chance + 0.1 / len(chances)                # one coin in ten is put on a horse at random
    back = 100 * chance / share                              # all the money staked is divided among the winners
    print(f"{chance:4.0%}  {share:14.1%}  {back:13.0f}")
```

<pre class="gl-out" markdown="0"><code>wins   share of bets  back from 100
 40%           37.3%            107
 15%           14.8%            102
  5%            5.8%             87
  1%            2.2%             47</code></pre>

A la izquierda está con qué frecuencia gana de verdad el caballo (*wins*). Después, su parte de todo el dinero apostado (*share of bets*), y luego, cuánto vuelve en promedio de 100 monedas (*back from 100*).

En un favorito las monedas al azar casi no se notan. Gana el 40% de las carreras y recibe el 37,3% del dinero, así que vuelven 107 monedas. En cambio, en un caballo que gana una carrera de cada cien, esas monedas al azar son más de la mitad de lo que se le apuesta. Recibe el 2,2% del dinero en lugar del 1%, y de 100 monedas solo vuelven 47.

## Otras explicaciones

- **Las probabilidades pequeñas parecen mayores de lo que son.** La diferencia entre el 1% y el 2% cuesta notarla, y una gran ganancia es fácil de imaginar. En 2010 dos economistas probaron varias explicaciones con carreras de Estados Unidos de 1992 a 2001, y esta fue la que mejor coincidió con los datos.
- **Se paga por la emoción.** Se apuesta por la esperanza, como en una lotería.
- **No conviene corregir el precio.** Si una participación de 3 centavos es demasiado cara, para ganar con ello hay que comprar la contraria, «no ocurrirá», por 97 centavos. Se arriesgan 97 centavos para ganar 3, y además hay que esperar.

## ¿Se puede ganar dinero con el sesgo favorito-longshot?

Parece que basta con apostar a los favoritos. En la práctica casi no funciona. En las carreras también se pierde dinero al apostar a los favoritos, solo que menos. En Polymarket la ventaja era de cerca del uno por ciento, y la diferencia entre el precio de compra y el de venta se llevaba más, y eso sin contar las comisiones. Además, un solo fallo poco frecuente de un favorito se come la ganancia de decenas de apuestas acertadas. Esto no es un consejo para apostar.

Es más útil recordar el sesgo al leer pronósticos. Si un [mercado de predicción](/glossary/prediction-market/) da a un suceso un 3%, la probabilidad real es seguramente aún menor. Dicho de otro modo, los precios más bajos tienen un error de [calibración](/glossary/calibration/), y es grande si se compara con el propio precio.
