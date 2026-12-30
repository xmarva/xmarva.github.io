---
layout: term
permalink: /es/glossary/symbol-grounding/
term: symbol-grounding
title: "Anclaje de los símbolos"
aka: "Symbol grounding, problema del anclaje de los símbolos"
seo_title: "Anclaje de los símbolos, de dónde sale el significado"
seo_description: "El problema del anclaje de los símbolos pregunta cómo puede significar algo una palabra si solo se explica con otras. El ejemplo del diccionario y código."
answer: "El anclaje de los símbolos trata de una pregunta, de dónde sacan su significado las palabras y otros signos. Un diccionario explica cada palabra con otras, y esas, con otras más. Quien no conociera ninguna podría pasar sus páginas para siempre sin llegar a saber qué es un caballo. Por eso al menos algunas palabras tienen que estar unidas a algo que no sean palabras, a lo que vemos, tocamos y hacemos. La pregunta se hace también sobre los modelos de lenguaje, porque muchos aprenden solo de textos."
draw:
  label: "Cuántas de las 11 palabras de un diccionario pequeño se entienden. 0 si no se muestra nada, 2 tras mostrar una palabra en la vida real, las 11 tras mostrar tres."
  rows:
    - { name: "ninguna", width: 1, text: "0 de 11", rest: true }
    - { name: "una palabra", width: 18, text: "2 de 11", rest: true }
    - { name: "tres palabras", width: 100, text: "11 de 11" }
  note: "En un diccionario pequeño de 11 palabras, cada una se explica con las demás. Las barras muestran cuántas se pueden entender cuando en la vida real no se ha mostrado el significado de ninguna, cuando se ha mostrado el de una y cuando se ha mostrado el de tres."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "Si un modelo que nunca ha visto colores sabe que el verde azulado está entre el verde y el azul"
sources:
  - "Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). Physica D, 42(1–3), 335–346."
  - "Bender, E. M., & Koller, A. (2020). [Climbing towards NLU: on meaning, form, and understanding in the age of data](https://aclanthology.org/2020.acl-main.463/). ACL."
  - "Saysani, A., Corballis, M. C., & Corballis, P. M. (2018). [Colour envisioned: concepts of colour in the blind and sighted](https://doi.org/10.1080/13506285.2018.1465148). Visual Cognition, 26(5), 382–392."
near: [chinese-room, marys-room, language-of-thought, embedding]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-symbol-grounding.png
og_image_alt: "Anclaje de los símbolos, de dónde sale el significado"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Un diccionario que da vueltas

En 1990 Stevan Harnad propuso imaginar que usted aprende chino con un diccionario en el que las palabras chinas se explican en chino. Busca un signo, encuentra varios más, los busca y encuentra otros. De ese círculo no se sale.

Hagamos lo mismo con un diccionario inglés diminuto. En él una cebra es un caballo (*horse*) con rayas (*stripes*), un caballo es un animal grande con patas, y así sucesivamente. Primero el programa va de palabra en palabra. Después suponemos que el significado de algunas ya se ha mostrado en la vida real y contamos cuántas se entienden en total, incluidas las mostradas.

```python
dictionary = {"zebra": ["horse", "stripes"], "horse": ["animal", "big", "legs"], "stripes": ["line", "many"],
              "animal": ["alive", "legs"], "big": ["many"], "legs": ["part", "animal"], "line": ["part", "long"],
              "alive": ["animal"], "many": ["big"], "part": ["many"], "long": ["line", "big"]}

def look_up(word, steps=5):                                  # each word sends us to the first word of its explanation
    path = [word]
    for _ in range(steps):
        path.append(dictionary[path[-1]][0])
    return " > ".join(path)

def understood(shown):                                       # a word is clear when all the words explaining it are clear
    clear = set(shown)
    while True:
        new = {w for w, words in dictionary.items() if w not in clear and all(x in clear for x in words)}
        if not new:
            return clear
        clear |= new

print(look_up("zebra"))
for shown in ([], ["animal"], ["animal", "many", "line"]):
    print(f"shown: {', '.join(shown) or 'nothing':18} clear: {len(understood(shown)):2} of {len(dictionary)}")
print("is zebra clear now?", "zebra" in understood(["animal", "many", "line"]))
```

<pre class="gl-out" markdown="0"><code>zebra &gt; horse &gt; animal &gt; alive &gt; animal &gt; alive
shown: nothing            clear:  0 of 11
shown: animal             clear:  2 of 11
shown: animal, many, line clear: 11 of 11
is zebra clear now? True</code></pre>

Sin ayuda, la búsqueda empieza pronto a dar vueltas entre *animal* y *alive*, «vivo». Mientras no se muestra nada (*shown: nothing*), no está clara ninguna de las 11 palabras (*clear*). Después de mostrar tres, *animal*, *many* («muchos») y *line* («línea»), se entienden todas las demás, también la cebra, aunque nadie la haya mostrado. Lo confirma la última línea, *is zebra clear now? True*, «¿se entiende ya cebra? Sí».

Es más o menos lo que propuso Harnad. Las palabras más sencillas reciben su significado de los sentidos, y las demás se construyen con ellas.

## Qué tiene que ver con la IA

Un modelo de lenguaje lee miles de millones de oraciones. Muchos modelos nunca han visto una imagen ni han tocado nada. ¿Saben qué es el rojo, o solo saben qué palabras aparecen junto a la palabra «rojo»?

En 2020 Emily Bender y Alexander Koller inventaron una historia sobre un pulpo. Escucha un cable de telégrafo entre dos islas y aprende a contestar como una de las dos personas. Pero un día un oso ataca a la otra persona, que solo tiene unos palos y pregunta con urgencia cómo defenderse. El pulpo no puede ayudar, porque nunca ha visto un oso ni un palo.

## El texto sabe más de lo que parece

También hay datos que indican que solo con textos se aprende bastante. Para un [artículo de este blog](/blog/2025/minds-as-computers/) tomamos 50 nombres de colores y miramos cuáles están cerca unos de otros en un modelo de lenguaje que nunca ha visto una imagen. El modelo convierte cada nombre en un conjunto de números, y esos conjuntos se pueden comparar. El verde azulado quedó entre el verde y el azul, y los rojos, junto a los rosas. El parecido entre ese orden y el de los colores reales es moderado, pero no se puede atribuir al azar.

Las personas ciegas de nacimiento también saben, por las conversaciones, que el naranja está más cerca del rojo que del azul. Ese saber lo pusieron en las palabras quienes ven.

## Qué queda abierto

- Los modelos que reciben imágenes y sonido unen las palabras con lo que se ve y se oye. Todavía se discute si eso basta para hablar de comprensión.
- Conocer el lugar del rojo entre los demás colores y sentir el rojo son cosas distintas. Hay más sobre esto en la página [«La habitación de Mary»](/glossary/marys-room/).
- Harnad desarrollaba la idea de John Searle sobre la [habitación china](/glossary/chinese-room/), donde una persona maneja signos sin entenderlos.
