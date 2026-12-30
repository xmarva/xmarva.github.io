---
layout: term
permalink: /es/glossary/recall/
term: recall
title: "Exhaustividad"
aka: "Recall, recall@k, sensibilidad, cobertura"
seo_title: "Exhaustividad (recall) y recall@k, cuánto se encontró"
seo_description: "La exhaustividad, recall, es la proporción de todo lo necesario que una búsqueda o un modelo encontró. Qué es recall@k, su diferencia con la precisión y código."
answer: "La exhaustividad, en inglés recall, muestra qué proporción de todo lo que había que encontrar se encontró. Si hay cuatro documentos útiles sobre un viaje y la búsqueda mostró tres, la exhaustividad es del 75%. En una búsqueda suele calcularse solo con los primeros resultados, por ejemplo los cinco o los diez primeros, y se escribe recall@5 o recall@10. No dice cuánto material inútil vino junto con lo útil. Para eso está la precisión, la proporción de lo útil dentro de lo encontrado."
draw:
  label: "Exhaustividad entre los primeros resultados de una búsqueda de documentos para un viaje. El primero 25%, los tres primeros 50%, los cinco 75%, los diez 100%."
  rows:
    - { name: "primero", width: 25, text: "25%", rest: true }
    - { name: "primeros 3", width: 50, text: "50%", rest: true }
    - { name: "primeros 5", width: 75, text: "75%" }
    - { name: "primeros 10", width: 100, text: "100%" }
  note: "Qué proporción de los cuatro documentos útiles está en el primer resultado y en los tres, cinco y diez primeros. Cuanto más larga es la lista, más se encuentra, pero más hay que revisar."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "El recall@5 de dieciséis formas de buscar entre 58 mil artículos"
sources:
  - "Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to information retrieval, chapter 8](https://nlp.stanford.edu/IR-book/). Cambridge University Press."
near: [f1, reranking, hybrid-search, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-recall.png
og_image_alt: "Exhaustividad (recall) y recall@k, cuánto se encontró"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Exhaustividad y precisión

Estos dos números contestan a preguntas distintas sobre una misma búsqueda.

$$\text{exhaustividad} = \frac{\text{útiles encontrados}}{\text{todos los útiles}} \qquad \text{precisión} = \frac{\text{útiles encontrados}}{\text{todos los encontrados}}$$

Es fácil llevar uno de ellos al 100%. Muestre todos los documentos que hay, y la exhaustividad será perfecta, pero nadie los leerá. Muestre solo el que le parece más seguro, y si es de los útiles, la precisión será del 100%, pero se perderá casi todo. Por eso se miran los dos.

## Una búsqueda antes de un viaje

Supongamos que hay que encontrar cuatro documentos, las normas del visado (*visa rules*), el horario de la frontera, los límites de la aduana y el seguro del auto. La búsqueda dio diez resultados, y entre ellos hay cosas que sobran, por ejemplo las mejores playas (*best beaches*).

```python
useful = {"visa rules", "border opening hours", "customs limits", "car insurance"}      # what had to be found
found = ["visa rules", "best beaches", "customs limits", "hotel prices", "border opening hours",
         "weather in May", "local dishes", "night trains", "car insurance", "phone cards"]

for k in (1, 3, 5, 10):
    hits = len(useful & set(found[:k]))
    print(f"first {k:2}   recall {hits / len(useful):4.0%}   precision {hits / k:4.0%}")
```

<pre class="gl-out" markdown="0"><code>first  1   recall  25%   precision 100%
first  3   recall  50%   precision  67%
first  5   recall  75%   precision  60%
first 10   recall 100%   precision  40%</code></pre>

Entre los tres primeros resultados (*first 3*) hay dos útiles de cuatro, así que la exhaustividad (*recall*) es del 50%. La precisión (*precision*) es del 67%, porque de los tres mostrados dos son útiles. Entre los diez primeros están los cuatro útiles. La exhaustividad es del 100%, pero la precisión baja al 40%.

El número que va después del signo @ dice cuántos primeros resultados se miraron. La primera línea de la salida es recall@1, y la segunda, recall@3.

## Cuándo importa más la exhaustividad y cuándo la precisión

**La exhaustividad importa más** donde sale caro pasar algo por alto. La primera revisión médica tiene que detectar a todos los que pueden estar enfermos, y a los sanos los descartará la siguiente. En medicina la exhaustividad se llama sensibilidad. En [RAG](/glossary/rag/), donde un modelo de lenguaje contesta a partir de documentos encontrados, la exhaustividad también va en primer lugar. Si la página necesaria no aparece, el modelo contestará de memoria o inventará algo.

**La precisión importa más** donde sale cara una falsa alarma. Si un filtro de spam esconde una oferta de trabajo, es peor que si deja pasar un anuncio a la bandeja de entrada.

Si hace falta un solo número en lugar de dos, se usa [F1](/glossary/f1/).

## Cómo medir su propia búsqueda

1. Anote entre 50 y 100 preguntas reales.
2. Para cada una, encuentre a mano los documentos que tienen la respuesta.
3. Haga la búsqueda y mire qué proporción de esos documentos aparece entre los cinco o diez primeros resultados. Calcule la media de todas las preguntas.

En nuestro curso comparamos formas de buscar entre 58 mil artículos científicos. La búsqueda por palabras, BM25, tuvo un recall@5 de 0,45, es decir, en promedio el 45% de los artículos necesarios estaba entre los cinco primeros resultados. La búsqueda por significado llegó a 0,51. Las dos juntas llegaron a 0,56. Sin una prueba así no se puede saber cuál funciona mejor con sus documentos.
