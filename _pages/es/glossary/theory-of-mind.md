---
layout: term
permalink: /es/glossary/theory-of-mind/
term: theory-of-mind
title: "Teoría de la mente"
aka: "Theory of mind, mentalización"
seo_title: "Teoría de la mente, cómo sabemos qué piensan otros"
seo_description: "La teoría de la mente es la capacidad de entender que otra persona puede creer algo falso. La prueba de Sally y Anne, los niños, el cerebro y los modelos."
answer: "La teoría de la mente es la capacidad de entender que los demás tienen sus propios pensamientos, deseos y conocimientos, y que pueden ser distintos de los nuestros y de la verdad. Gracias a ella entendemos las indirectas, las mentiras y las bromas. La mayoría de los niños pasa la prueba más sencilla a los cuatro o cinco años."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Cómo surgió la idea de la mente como computadora y qué no puede explicar"
sources:
  - "Premack, D., & Woodruff, G. (1978). [Does the chimpanzee have a theory of mind?](https://doi.org/10.1017/S0140525X00076512) Behavioral and Brain Sciences, 1(4), 515–526."
  - "Wimmer, H., & Perner, J. (1983). [Beliefs about beliefs: representation and constraining function of wrong beliefs in young children's understanding of deception](https://doi.org/10.1016/0010-0277(83)90004-5). Cognition, 13(1), 103–128."
  - "Baron-Cohen, S., Leslie, A. M., & Frith, U. (1985). [Does the autistic child have a \"theory of mind\"?](https://doi.org/10.1016/0010-0277(85)90022-8). Cognition, 21(1), 37–46."
  - "Saxe, R., & Kanwisher, N. (2003). [People thinking about thinking people. The role of the temporo-parietal junction in \"theory of mind\"](https://doi.org/10.1016/S1053-8119(03)00230-1). NeuroImage, 19(4), 1835–1842."
  - "Kosinski, M. (2024). [Evaluating large language models in theory of mind tasks](https://doi.org/10.1073/pnas.2405460121). PNAS, 121(45), e2405460121."
  - "Strachan, J. W. A., Albergo, D., Borghini, G., et al. (2024). [Testing theory of mind in large language models and humans](https://doi.org/10.1038/s41562-024-01882-z). Nature Human Behaviour, 8(7), 1285–1295."
  - "Milton, D. E. M. (2012). [On the ontological status of autism: the ‘double empathy problem’](https://doi.org/10.1080/09687599.2012.710008). Disability & Society, 27(6), 883–887."
near: [mirror-neurons, episodic-memory, executive-function, prisoners-dilemma]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-theory-of-mind.png
og_image_alt: "Teoría de la mente, cómo sabemos qué piensan otros"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/theory-of-mind.liquid %}

## Sally y Anne

Sally pone una canica en una cesta y se va a pasear. Mientras no está, Anne la pasa a una caja. Sally vuelve y quiere jugar. ¿Dónde buscará la canica?

Para un adulto ni siquiera es una pregunta. Mirará en la cesta, porque no sabe que la canica cambió de sitio. Un niño de tres años suele señalar la caja. Él sabe dónde está la canica, y le parece que lo sabe todo el mundo.

La primera prueba de este tipo la idearon en 1983 Heinz Wimmer y Josef Perner, y en ella un niño llamado Maxi buscaba su chocolate. Se empieza a superar hacia los cuatro o cinco años, y así es en países muy distintos.

## Qué hay que tener en la mente

Para responder bien hay que guardar dos imágenes a la vez. Una es el mundo tal como es. La otra es el mundo como lo ve Sally, y solo la cambia lo que ella misma ha visto.

```python
class Person:
    def __init__(self, name):
        self.name, self.believes = name, {}

    def see(self, thing, place):
        self.believes[thing] = place

sally, anne = Person("Sally"), Person("Anne")
world = {}

def move(thing, place, witnesses):
    world[thing] = place
    for person in witnesses:                                    # only those who are in the room learn about it
        person.see(thing, place)

move("marble", "basket", [sally, anne])
move("marble", "box", [anne])                                   # Sally has gone for a walk

print("the marble is in the", world["marble"])
print("Anne will look in the", anne.believes["marble"])
print("Sally will look in the", sally.believes["marble"])
```

<pre class="gl-out" markdown="0"><code>the marble is in the box
Anne will look in the box
Sally will look in the basket</code></pre>

*The marble is in the box* significa que la canica está en la caja; *Anne will look in the box*, que Anne buscará en la caja; *Sally will look in the basket*, que Sally buscará en la cesta. En este programa cada persona tiene su propia lista de lo que cree. Cuando la canica cambia de sitio, solo se enteran quienes están en la habitación. Por eso la lista de Sally ha quedado anticuada.

Lo hacemos todo el tiempo. No le contamos una película al amigo que estaba sentado al lado. Escondemos un regalo. Entendemos que «qué buen tiempo» bajo la lluvia es una broma, porque la otra persona ve la misma lluvia y sabe que la vemos.

## Dónde está en el cerebro

Rebecca Saxe y Nancy Kanwisher hicieron leer historias cortas a personas dentro de un escáner. En unas importaba qué piensa el personaje, y en otras qué aspecto tiene. Una zona situada encima de la oreja y un poco detrás, donde se unen los lóbulos temporal y parietal, respondía mucho más a los pensamientos.

En 1985 el grupo de Simon Baron-Cohen encontró que muchos niños autistas responden mal a la pregunta sobre Sally. Durante mucho tiempo se dijo que las personas autistas no tienen teoría de la mente. Hoy eso se considera demasiado simplista. Muchas superan esas pruebas, y los demás también entienden mal a las personas autistas, así que la dificultad es mutua.

## ¿La tienen los modelos de lenguaje?

En 2024 Michal Kosinski dio a modelos de lenguaje 40 problemas nuevos de este tipo. Los primeros modelos no resolvieron ninguno. La versión de GPT-4 del verano de 2023 resolvió el 75%, más o menos como los niños de seis años.

Qué significa esto se discute. El modelo ha leído muchísimas historias en las que alguien se equivoca, y puede haber captado el patrón que comparten. En otro estudio grande del mismo año los modelos se las arreglaban con las creencias falsas y las indirectas, pero notaban peor que alguien había dicho algo inoportuno. Así que una respuesta correcta sobre Sally es buena señal, pero no dice cómo se llegó a ella.

El término nació de una pregunta sobre animales. En 1978 David Premack y Guy Woodruff preguntaron si un chimpancé tiene teoría de la mente. Todavía se discute.
