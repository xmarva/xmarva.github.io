---
layout: term
permalink: /es/glossary/social-contract/
term: social-contract
title: "Contrato social"
aka: "Social contract, contractualismo"
seo_title: "Contrato social, por qué aceptamos las reglas"
seo_description: "El contrato social es la idea de que aceptamos reglas comunes porque sin ellas se vive peor. Hobbes, Locke y Rousseau, y un ejemplo con números."
answer: "El contrato social es la idea de que el poder y las leyes se apoyan en el acuerdo de las personas. Cada una renuncia a una parte de su libertad, por ejemplo la de tomar lo ajeno, y a cambio recibe seguridad y la ayuda de las demás. Nadie firmó un contrato así. La idea sirve para comprobar si unas reglas son justas. Para eso se pregunta si unas personas libres las habrían aceptado al ponerse de acuerdo desde cero. Las versiones más conocidas son las de Thomas Hobbes, John Locke y Jean-Jacques Rousseau."
draw:
  label: "Cuántas monedas tiene uno de diez vecinos. Si todos dan para el pozo común 20, si solo él no da 28, si nadie da 10."
  rows:
    - { name: "todos dan", width: 71, text: "20" }
    - { name: "solo yo no doy", width: 100, text: "28", rest: true }
    - { name: "nadie da", width: 36, text: "10", rest: true }
  note: "Cuántas monedas le quedan a uno de los diez vecinos mientras no hay reglas. A cada uno le conviene no dar. Si todos piensan así, a cada uno le quedan 10 en lugar de 20."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Hobbes visto por la teoría de juegos y qué no puede explicar un contrato"
sources:
  - "Hobbes, T. (1651). [Leviathan](https://www.gutenberg.org/ebooks/3207). Project Gutenberg."
  - "Locke, J. (1689). [Second treatise of government](https://www.gutenberg.org/ebooks/7370). Project Gutenberg."
  - "Rousseau, J.-J. (1762). [The social contract](https://www.gutenberg.org/ebooks/46333). Project Gutenberg."
  - "Hume, D. (1748). [Of the original contract](https://davidhume.org/texts/empl2/oc). Hume Texts Online."
  - "Rawls, J. (1971). A theory of justice. Harvard University Press."
near: [prisoners-dilemma, stag-hunt, shadow-of-the-future, nash-equilibrium]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-social-contract.png
og_image_alt: "Contrato social, por qué aceptamos las reglas"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Diez vecinos y un pozo

Diez vecinos quieren cavar un pozo común. Cada uno tiene 10 monedas y puede poner todas en un fondo común o no poner ninguna. El beneficio del pozo es el doble de lo que se puso, y se reparte por igual entre todos, también entre quienes no dieron nada.

Ahora añadamos reglas. Los vecinos acuerdan que cada uno paga una moneda a un guardián, y quien no da para el pozo paga una multa de 12 monedas.

```python
def coins(gives, others_giving, fine=0, guard=0):            # ten neighbours, each has 10 coins
    pot = 10 * (others_giving + gives) * 2                   # what is given to the common well doubles in value
    left = 0 if gives else 10
    return left + pot / 10 - guard - (0 if gives else fine)

print("                     no rules  contract")
for name, gives, others in (("everybody gives", True, 9), ("only I don't give", False, 9), ("nobody gives", False, 0)):
    print(f"{name:20} {coins(gives, others):8.0f}  {coins(gives, others, fine=12, guard=1):8.0f}")
```

<pre class="gl-out" markdown="0"><code>                     no rules  contract
everybody gives            20        19
only I don't give          28        15
nobody gives               10        -3</code></pre>

En la primera columna (*no rules*) está lo que le queda a usted sin acuerdo, y en la segunda (*contract*), con él.

Sin reglas conviene no dar. Si los demás dieron (*only I don’t give*), usted conserva sus 10 monedas y además recibe 18 del beneficio, porque los otros nueve pusieron 90, el pozo vale el doble, 180, y se reparte entre diez. Son 28 en total, y si hubiera dado serían 20. Todos razonan igual, nadie da (*nobody gives*), y a cada uno le quedan 10.

Con reglas todo cambia. A quien no da mientras los demás dan le quedan 15, porque paga la multa. A quien da como los demás (*everybody gives*) le quedan 19. Si no da nadie, cada uno paga 13 monedas entre la multa y el guardián, y como solo tiene 10, acaba debiendo 3 (-3). Conviene dar. Cada uno ha perdido una moneda para el guardián y la libertad de no participar, pero tiene 19 en lugar de 10.

Los números son inventados, pero la situación es real. Es un [dilema del prisionero](/glossary/prisoners-dilemma/) con muchas personas, es decir, un juego en el que a cada uno le conviene no cooperar, aunque a todos les iría mejor si cooperaran.

## Tres filósofos, tres contratos

| | Cómo es la vida sin gobierno | Qué aceptan las personas |
|---|---|---|
| Hobbes, 1651 | una guerra de todos contra todos | obedecer a un gobernante fuerte casi sin condiciones |
| Locke, 1689 | soportable, pero los derechos están mal protegidos | un gobierno que protege los derechos y que se puede cambiar |
| Rousseau, 1762 | las personas eran libres y la desigualdad las echó a perder | obedecer leyes que hacen juntas |

Hobbes escribió su libro en París mientras en Inglaterra había una guerra civil, y cualquier orden le parecía mejor que una guerra así. Locke sostenía que un gobernante que rompe el acuerdo pierde el derecho al poder. De esa idea se sirvieron más tarde los autores de la Declaración de Independencia de Estados Unidos.

## «Pero yo no firmé nada»

Esta objeción la planteó David Hume en el siglo XVIII. Casi todos los Estados, escribió, nacieron de conquistas o de una toma del poder, y a los habitantes nadie les preguntó. Decir que alguien aceptó porque vive aquí es como decir que un hombre al que subieron dormido a un barco aceptó obedecer al capitán porque no salta al mar, donde se ahogaría.

Por eso hoy el contrato se entiende más a menudo como un experimento mental. En 1971 John Rawls propuso imaginar que las personas eligen las reglas sin saber quiénes serán en esa sociedad, ricas o pobres, sanas o enfermas. ¿Qué reglas elegiría usted en su lugar? Esta condición de no saber quién será uno se llama *velo de la ignorancia*.

## Qué deja fuera el contrato social

- **Quienes no pueden participar en el acuerdo.** Los niños, los animales y las generaciones futuras no participan en el contrato, aunque las reglas también les afectan.
- **De dónde sale la confianza.** Al guardián también hay que pagarle y obedecerlo. Antes de que haya guardián, las personas ya tienen que confiar un poco unas en otras. Esto lo describe mejor otro juego, la [caza del ciervo](/glossary/stag-hunt/).
- **Si el acuerdo es moralmente correcto.** El contrato muestra qué reglas les conviene aceptar a todos. Que algo convenga a todos no demuestra que esté bien.
