---
layout: term
permalink: /es/glossary/expected-value/
term: expected-value
title: "Valor esperado"
aka: "Expected value, esperanza matemática"
seo_title: "Valor esperado, o cuánto vale algo incierto"
seo_description: "El valor esperado es el resultado medio si algo aleatorio se repite muchas veces. El seguro de un teléfono en Python, por qué es negocio y su papel en la IA."
answer: "El valor esperado es el resultado medio que saldría si algo aleatorio se repitiera muchísimas veces. Para hallarlo se multiplica cada resultado posible por su probabilidad y se suman los productos. Permite ponerle precio a lo incierto, como un seguro, un billete de lotería o una jugada. En un caso concreto el resultado puede ser muy distinto, y a veces el propio valor esperado no puede salir nunca."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "Cuánto pierde en promedio un contrato barato en un mercado de predicción"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [law-of-large-numbers, variance, prediction-market, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-expected-value.png
og_image_alt: "Valor esperado, o cuánto vale algo incierto"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/expected-value.liquid %}

## Cuánto vale un seguro

Una tienda le ofrece asegurar su teléfono nuevo por 60 al año. De cada cien teléfonos se rompen unos tres al año, y una reparación cuesta 800. ¿Conviene?

Un cliente o no gasta nada en reparaciones o paga 800. Pero si tomamos muchísimos clientes y repartimos todas sus facturas por igual, a cada uno le toca el valor esperado.

$$0{,}03 \cdot 800 + 0{,}97 \cdot 0 = 24$$

```python
import random

# a phone insurance: 60 a year, 3 phones out of 100 break, a repair costs 800
print("expected repair", 0.03 * 800 + 0.97 * 0)

random.seed(1)
def year(customers):
    return sum(800 for _ in range(customers) if random.random() < 0.03) / customers

for customers in (10, 1000, 1_000_000):
    print(f"customers {customers:>9,}   paid per customer {year(customers):6.2f}")
```

<pre class="gl-out" markdown="0"><code>expected repair 24.0
customers        10   paid per customer  80.00
customers     1,000   paid per customer  26.40
customers 1,000,000   paid per customer  23.99</code></pre>

*Customers* es la cantidad de clientes, y *paid per customer*, lo que le tocó en promedio a cada uno. En el programa los teléfonos se rompen al azar. Entre diez clientes uno tuvo mala suerte, y la media salió 80. Entre mil es 26,40, y entre un millón, 23,99. Cuanto mayor es el grupo, más cerca de 24. Es la [ley de los grandes números](/glossary/law-of-large-numbers/).

Así que, de 60, el seguro devuelve en promedio 24, y el resto se lo queda la empresa. Ella tiene muchos clientes, y para ella el valor esperado es casi una certeza.

## Por qué la gente compra seguros de todos modos

Usted tiene un teléfono, y la empresa asegura un millón. Si una factura de 800 le arruinara el mes, pagar 60 por la tranquilidad puede ser razonable. El valor esperado no dice nada de lo grandes que son las oscilaciones. Para eso está la [varianza](/glossary/variance/).

El valor esperado también puede ser algo que nunca ocurre. Para un dado es 3,5, y no existe esa cara.

## Dónde aparece en el aprendizaje automático

**El error de un modelo.** Lo que queremos reducir es el error esperado con todos los textos o imágenes del mundo. No se puede calcular, así que en su lugar se toma la media de los ejemplos que tenemos.

**El entrenamiento con pequeñas porciones.** El [gradiente](/glossary/gradient/) medido en un lote, unos pocos ejemplos al azar, siempre es inexacto, pero su valor esperado es igual al gradiente exacto. Por eso los errores de los distintos pasos se compensan entre sí. Así se explica que funcione el [descenso de gradiente estocástico](/glossary/stochastic-gradient-descent/).

**Las recompensas.** Un modelo que aprende probando recibe recompensas distintas por el mismo comportamiento. Se lo entrena para aumentar la recompensa esperada, la media de muchos intentos.

**El dropout.** El [dropout](/glossary/dropout/) apaga neuronas al azar y refuerza un poco las demás, para que el valor esperado de la señal siga siendo el mismo.
