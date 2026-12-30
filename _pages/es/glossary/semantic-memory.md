---
layout: term
permalink: /es/glossary/semantic-memory/
term: semantic-memory
title: "Memoria semántica"
aka: "Semantic memory, conocimiento del mundo"
seo_title: "Memoria semántica, cómo guarda el cerebro lo que sabe"
seo_description: "La memoria semántica guarda qué significan las palabras y qué son las cosas. Un árbol de datos en Python, un hombre que olvidó qué son las ovejas y un mapa."
answer: "La memoria semántica es la memoria de qué significan las palabras, qué son las cosas y cómo funciona el mundo. Usted sabe que el canario canta, pero no recuerda cuándo lo aprendió. En eso se distingue de la memoria de los sucesos. El conocimiento está repartido por la corteza, y las nociones de significado cercano están cerca unas de otras."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Qué tiene en común la memoria del cerebro con la de una red"
sources:
  - "Collins, A. M., & Quillian, M. R. (1969). [Retrieval time from semantic memory](https://doi.org/10.1016/S0022-5371(69)80069-1). Journal of Verbal Learning and Verbal Behavior, 8(2), 240–247."
  - "Vargha-Khadem, F., Gadian, D. G., Watkins, K. E., et al. (1997). [Differential effects of early hippocampal pathology on episodic and semantic memory](https://doi.org/10.1126/science.277.5324.376). Science, 277(5324), 376–380."
  - "Patterson, K., Nestor, P. J., & Rogers, T. T. (2007). [Where do you know what you know? The representation of semantic knowledge in the human brain](https://doi.org/10.1038/nrn2277). Nature Reviews Neuroscience, 8(12), 976–987."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., et al. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532(7600), 453–458."
near: [episodic-memory, embedding, encoding-model, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-semantic-memory.png
og_image_alt: "Memoria semántica, cómo guarda el cerebro lo que sabe"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/semantic-memory.liquid %}

## Lo sabe, pero no recuerda desde cuándo

La capital de Japón es Tokio. Usted lo sabe, pero es difícil que recuerde el día en que lo oyó por primera vez. El suceso se fue y el conocimiento quedó.

Hay personas en las que se dañó justo la otra memoria. En 1997 Faraneh Vargha-Khadem describió a tres jóvenes cuyo [hipocampo](/glossary/hippocampus/) se había lesionado en la infancia. No podían decir qué había pasado por la mañana y les costaba orientarse. Pero iban a escuelas comunes, aprendieron a leer y escribir, y asimilaban los datos casi igual que otros niños.

## Un árbol de conocimientos

En 1969 Allan Collins y Ross Quillian propusieron guardar el conocimiento en forma de árbol. No hace falta anotar para cada ave que las aves vuelan. Basta con anotarlo una vez.

```python
is_a = {"canary": "bird", "bird": "animal"}
facts = {"canary": {"sings", "is yellow"}, "bird": {"has wings", "can fly"}, "animal": {"breathes", "eats"}}

def steps(thing, fact):
    """How many links one has to climb to find the fact."""
    n = 0
    while fact not in facts[thing]:
        thing, n = is_a[thing], n + 1
    return n

for fact in ("sings", "can fly", "breathes"):
    print(f"A canary {fact:9s} steps up the tree: {steps('canary', fact)}")
```

<pre class="gl-out" markdown="0"><code>A canary sings     steps up the tree: 0
A canary can fly   steps up the tree: 1
A canary breathes  steps up the tree: 2</code></pre>

*A canary* es un canario; *sings*, canta; *can fly*, vuela; *breathes*, respira; *steps up the tree*, los pasos hacia arriba por el árbol. Se pidió a varias personas que respondieran lo más rápido posible si frases así eran ciertas. Con cada paso hacia arriba la respuesta tardaba un poco más, menos de una décima de segundo.

Después se vio que un árbol no basta. La gente acepta más rápido que un petirrojo es un ave que lo mismo de un pingüino, aunque ambos están a un paso. Recordamos mejor los ejemplos típicos. Por eso ahora los científicos hablan de una red en la que los vínculos tienen distinta fuerza.

## Qué son las ovejas

En la demencia semántica esta memoria se va poco a poco. Un hombre con esta enfermedad iba con su esposa por un camino rural que rara vez tomaban y le recordaba dónde girar. Luego señaló las ovejas de un campo y preguntó: «¿Qué son esas cosas?».

Primero desaparecen las nociones raras, luego las diferencias entre las comunes. Un paciente puede llamar caballo tanto a una cebra como a una cabra, y más tarde decir solo «un animal».

## Las palabras en la corteza

En 2016 Alexander Huth y el laboratorio de Jack Gallant hicieron que unas personas escucharan relatos durante horas en un escáner. Para cada trocito de la corteza averiguaron a qué palabras responde. El resultado fue un mapa. En un lugar viven los números, en otro las palabras sobre personas, en un tercero las palabras sobre lugares. Los mapas de distintas personas se parecían.

Para construirlo, cada palabra se describió con una lista de números, y las palabras de significado cercano tienen listas parecidas. Esas listas se llaman [embeddings](/glossary/embedding/). Los modelos de lenguaje guardan su conocimiento de una forma parecida, aunque nadie lo haya colocado allí a propósito.
