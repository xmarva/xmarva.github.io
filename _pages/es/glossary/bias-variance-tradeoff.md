---
layout: term
permalink: /es/glossary/bias-variance-tradeoff/
term: bias-variance-tradeoff
title: "Compromiso entre sesgo y varianza"
aka: "Bias–variance tradeoff, dilema sesgo-varianza"
seo_title: "Sesgo y varianza de un modelo en trescientas curvas"
seo_description: "Un modelo simple siempre se equivoca igual, uno complejo cada vez de otra manera. Sesgo y varianza en Python, y por qué las redes enormes rompen la regla."
answer: "El compromiso entre sesgo y varianza describe dos razones por las que un modelo se equivoca. Uno demasiado simple no puede expresar la verdad y se equivoca igual con cualquier dato. Eso es el sesgo. Uno demasiado flexible aprende también las casualidades de sus datos, así que con otros datos sale muy distinto. Eso es la varianza. Al hacer un modelo más complejo, el primer error suele bajar y el segundo, crecer."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Cómo un bot de inversión se aprendió el pasado de memoria y qué salió de eso"
sources:
  - "Geman, S., Bienenstock, E., & Doursat, R. (1992). [Neural networks and the bias/variance dilemma](https://doi.org/10.1162/neco.1992.4.1.1). Neural Computation, 4(1), 1–58."
  - "Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). [Reconciling modern machine-learning practice and the classical bias–variance trade-off](https://doi.org/10.1073/pnas.1903070116). PNAS, 116(32), 15849–15854."
near: [overfitting, regularization, variance, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-bias-variance-tradeoff.png
og_image_alt: "Sesgo y varianza de un modelo en trescientas curvas"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/bias-variance-tradeoff.liquid %}

## Trescientos modelos

Para ver los dos errores hay que entrenar muchas veces el mismo tipo de modelo con datos distintos. En la vida real solo hay un conjunto de datos. En un programa podemos crear todos los que queramos.

Supongamos que la verdad es una onda suave. Tomamos 20 puntos al azar de ella, añadimos ruido y ajustamos un polinomio, es decir, una curva dada por varias potencias de $$x$$. El grado 1 es una recta, el grado 12 es una curva muy flexible. Luego tomamos otros 20 puntos y repetimos, 300 veces con cada grado.

```python
import numpy as np

rng = np.random.default_rng(0)
truth = lambda x: np.sin(2 * np.pi * x)
grid = np.linspace(0.05, 0.95, 50)

for degree in (1, 4, 12):
    curves = []
    for _ in range(300):                              # 300 different samples of 20 points
        x = rng.uniform(0, 1, 20)
        y = truth(x) + rng.normal(0, 0.3, 20)
        curves.append(np.polynomial.Polynomial.fit(x, y, degree)(grid))
    curves = np.array(curves)
    bias = ((np.median(curves, 0) - truth(grid)) ** 2).mean()
    spread = np.median((curves - np.median(curves, 0)) ** 2, 0).mean()
    print(f"degree {degree:2}   far from the truth {bias:.3f}   differ from each other {spread:.3f}")
```

<pre class="gl-out" markdown="0"><code>degree  1   far from the truth 0.149   differ from each other 0.014
degree  4   far from the truth 0.001   differ from each other 0.010
degree 12   far from the truth 0.001   differ from each other 0.129</code></pre>

*Degree* es el grado, *far from the truth*, lejos de la verdad, y *differ from each other*, cuánto difieren entre sí. La primera columna dice cuán lejos de la verdad está la curva típica, y eso es el sesgo. La segunda dice cuánto difieren las curvas entre sí, y eso es la varianza.

Las rectas se parecen todas (0,014) y todas están equivocadas (0,149). Una onda no se dibuja con regla. Las curvas de grado 12 aciertan en promedio (0,001), pero cualquiera de ellas puede quedar lejos (0,129). El grado 4 es bueno en los dos aspectos.

## La fórmula

$$\text{error} = \text{sesgo}^2 + \text{varianza} + \text{ruido}$$

El error cuadrático medio con datos nuevos se divide exactamente en estas tres partes. El ruido está en los propios datos, y ningún modelo puede quitarlo.

Se parece a tirar al blanco. El sesgo es una mira torcida, y todos los tiros se van a la izquierda. La varianza es una mano que tiembla, y los tiros caen dispersos alrededor.

## Qué ayuda

**Contra el sesgo** hace falta un modelo más rico o mejores características. Más datos no ayudan, una recta seguirá siendo una recta.

**Contra la varianza** ayudan más datos, la [regularización](/glossary/regularization/), que frena los pesos, y promediar. Un bosque aleatorio entrena cientos de árboles de decisión, modelos muy flexibles, con partes distintas de los datos y toma la media de sus respuestas. Sus errores casuales se anulan.

Una varianza alta es lo mismo que el [sobreajuste](/glossary/overfitting/) visto desde otro lado. La señal es conocida: un error pequeño con los datos de entrenamiento y grande con los nuevos.

## Por qué las redes enormes no siguen la regla

Según la vieja regla, una red con mil millones de pesos entrenada con un millón de ejemplos debería ser un desastre. En la práctica funciona mejor que una pequeña. En 2019 Mikhail Belkin y sus coautores mostraron qué ocurre. Mientras el modelo crece, el error con datos nuevos primero baja, luego sube y llega a su pico donde el modelo apenas puede memorizar todos los ejemplos. Después vuelve a bajar, a menudo más que antes.

Se llama doble descenso. Una red muy grande tiene muchísimas maneras de pasar por todos los puntos, y el entrenamiento suele elegir entre ellas una suave. Así que el compromiso es cierto para modelos pequeños, y para los enormes es solo la mitad de la historia.
