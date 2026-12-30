---
layout: term
permalink: /es/glossary/stag-hunt/
term: stag-hunt
title: "Caza del ciervo"
aka: "Stag hunt, dilema de la confianza"
seo_title: "Caza del ciervo, el juego de confiar en los demás"
seo_description: "En la caza del ciervo lo mejor es actuar juntos, pero solo si se confía en los demás. El relato de Rousseau, una tabla y una aldea simulada en Python."
answer: "La caza del ciervo es un juego sobre la confianza. Dos cazadores solo pueden atrapar un ciervo juntos, y una liebre la puede atrapar cada uno por su cuenta. El ciervo es mejor para los dos. Pero si usted va por el ciervo y su compañero se distrae con una liebre, volverá a casa sin nada. Por eso la elección depende de lo que espere del otro. En otro juego conocido, el dilema del prisionero, conviene traicionar aunque el otro coopere. Aquí, si el otro coopera, lo mejor es cooperar también. Lo único que impide cooperar es que las personas no están seguras unas de otras. El relato es de Rousseau, de 1755."
draw:
  label: "Cuántos de 100 habitantes van por el ciervo año tras año. Si empiezan 80, después 90, 100, 100, 100. Si empiezan 70, después 60, 50, 40, 30."
  cells:
    - { name: "empiezan 80", cells: ["+90", "+100", "+100", "+100"] }
    - { name: "empiezan 70", cells: ["-60", "-50", "-40", "-30"] }
  note: "Cuántos de los cien habitantes de una aldea van por el ciervo en cada uno de los cuatro años siguientes. Cada año diez personas se pasan a lo que más conviene. Una pequeña diferencia al principio lleva a resultados opuestos."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Por qué Brian Skyrms ve en la caza del ciervo un modelo del contrato social"
sources:
  - "Rousseau, J.-J. (1755). [A discourse upon the origin and the foundation of the inequality among mankind](https://www.gutenberg.org/ebooks/11136). Project Gutenberg."
  - "Skyrms, B. (2003). [The stag hunt and the evolution of social structure](https://doi.org/10.1017/CBO9781139165228). Cambridge University Press."
near: [nash-equilibrium, prisoners-dilemma, social-contract, shadow-of-the-future]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-stag-hunt.png
og_image_alt: "Caza del ciervo, el juego de confiar en los demás"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La tabla

Supongamos que un ciervo da 4 puntos a cada uno de los dos, y una liebre, 3. Esto es lo que recibe usted.

| | El otro va por el ciervo | El otro va por una liebre |
|---|---|---|
| Usted va por el ciervo | 4 | 0 |
| Usted va por una liebre | 3 | 3 |

Si está seguro del otro, vaya por el ciervo, porque 4 es más que 3. Si no, tome una liebre, porque 3 es más que 0. Las dos decisiones son sensatas. Todo depende de lo que se espere.

Aquí hay dos [equilibrios de Nash](/glossary/nash-equilibrium/), es decir, situaciones que nadie quiere abandonar por su cuenta. En una todos cazan ciervos juntos, y en la otra todos atrapan liebres. La primera es mejor y la segunda es más segura.

## Una aldea y sus costumbres

¿Qué grado de seguridad hace falta? Supongamos que el otro irá por el ciervo con una probabilidad $$p$$. Entonces ir por el ciervo da en promedio $$4p$$ puntos, y una liebre siempre da 3. El ciervo conviene si $$4p > 3$$, es decir, si $$p$$ supera el 75%.

Ahora imagine una aldea de cien personas. Se encuentran en parejas al azar, y cada año diez personas se pasan a lo que resultó mejor.

```python
def village(hunters, years=12, people=100):                  # how many of 100 villagers go for the stag
    story = [hunters]
    for _ in range(years):
        trust = hunters / people                             # the chance that your partner will come for the stag too
        stag, hare = 4 * trust, 3                            # a stag needs two, a hare can be caught alone
        hunters += 10 if stag > hare else -10                # each year ten people take up what pays better
        hunters = max(0, min(people, hunters))
        story.append(hunters)
    return story

for start in (80, 70):
    print("start", start, "->", *village(start)[1:9])
```

<pre class="gl-out" markdown="0"><code>start 80 -&gt; 90 100 100 100 100 100 100 100
start 70 -&gt; 60 50 40 30 20 10 0 0</code></pre>

Cada línea muestra cuántos habitantes iban por el ciervo al principio (*start*) y después en cada uno de los ocho años siguientes.

Cuando empezaron 80, se superaba el 75% necesario, y pronto todos cazaban ciervos. Cuando empezaron 70, no se llegaba al 75%, y a los siete años ya nadie iba por el ciervo. Las personas de las dos aldeas son iguales, y los puntos también. Solo cambia el comienzo.

## Lo mismo en la vida

- **Una huelga.** Tiene éxito si participan casi todos. Si solo participan unos pocos, pierden el sueldo y no consiguen nada.
- **Una nueva aplicación de mensajes.** Puede ser mejor que la antigua, pero no tiene sentido usarla si los amigos siguen en la otra.
- **El pánico bancario.** Un banco no guarda en caja el dinero de todos, porque presta una gran parte. Mientras todos confían en él, el dinero está a salvo. Si usted espera que los demás corran a sacar el suyo, es sensato correr también.

## Qué ayuda a ponerse de acuerdo

Aquí ayudan las palabras. En el dilema del prisionero una promesa vale poco, porque romperla sigue conviniendo. En la caza del ciervo no conviene romperla si los demás la creyeron. Por eso funcionan bien los acuerdos, las señales y el ejemplo de quienes dan el primer paso.

También ayuda reducir el riesgo. Supongamos que la aldea da 1 punto de las reservas comunes a quien fue por el ciervo en vano. Entonces ir por el ciervo conviene si el compañero viene con una probabilidad de más del 67%, mientras que antes hacía falta más del 75%.

El filósofo Brian Skyrms propuso estudiar el nacimiento de la sociedad sobre todo con este juego. Según él, la dificultad principal de un [contrato social](/glossary/social-contract/), es decir, de un acuerdo para vivir con reglas comunes, es pasar de vivir cada uno por su lado, con seguridad pero en la pobreza, a vivir juntos y mejor.
