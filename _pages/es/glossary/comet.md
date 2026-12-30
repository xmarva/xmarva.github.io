---
layout: term
permalink: /es/glossary/comet/
term: comet
title: "COMET"
aka: "COMET metric, métrica neuronal de traducción"
seo_title: "COMET, una red neuronal que puntúa traducciones"
seo_description: "COMET es una red entrenada para puntuar traducciones como lo hacen las personas. Cómo funciona, qué detecta que BLEU no ve, dónde falla y cómo usarla."
answer: "COMET es una red neuronal que puntúa la traducción automática. Recibe la oración original, la traducción y una traducción humana, y contesta con un número, por lo general de 0 a 1. Aprendió a hacerlo con muchos miles de notas que las personas pusieron a traducciones. COMET compara el significado, así que una buena traducción con otras palabras recibe una nota alta. Coincide con los traductores profesionales más a menudo que los conteos de palabras iguales."
draw:
  label: "Cuántos pares de sistemas de traducción de 105 puso cada métrica en el mismo orden que los traductores profesionales. BLEU 82, chrF 89, COMET 93."
  rows:
    - { name: "BLEU", width: 78, text: "82", rest: true }
    - { name: "chrF", width: 85, text: "89", rest: true }
    - { name: "COMET", width: 89, text: "93" }
  note: "Tomamos 15 sistemas de traducción, que forman 105 pares. Las barras muestran en cuántos pares cada métrica eligió como mejor el mismo sistema que los traductores profesionales. BLEU y chrF cuentan palabras y letras iguales."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "COMET por dentro y su ejecución con un conjunto real de traducciones"
sources:
  - "Rei, R., Stewart, C., Farinha, A. C., & Lavie, A. (2020). [COMET: a neural framework for MT evaluation](https://arxiv.org/abs/2009.09025). EMNLP."
  - "Amrhein, C., & Sennrich, R. (2022). [Identifying weaknesses in machine translation metrics through minimum Bayes risk decoding: a case study for COMET](https://aclanthology.org/2022.aacl-main.83/). AACL."
near: [bleu, chrf, paired-bootstrap, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-comet.png
og_image_alt: "COMET, una red neuronal que puntúa traducciones"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo está hecha la red COMET

Las métricas más antiguas, [BLEU](/glossary/bleu/) y [chrF](/glossary/chrf/), cuentan palabras y letras que coinciden. Para ellas «quizá» y «tal vez» son simplemente palabras distintas.

COMET funciona de otra manera.

1. Una red grande, entrenada con textos en cien idiomas, lee una por una tres oraciones, la original, la traducción y la referencia, es decir, una traducción humana. Convierte cada una en un vector, una lista de números que describe el significado.
2. Una red pequeña compara esos vectores y pone la nota.

Las dos redes aprendieron de las notas de personas, y para la grande fue un entrenamiento adicional. En WMT, el concurso anual de sistemas de traducción, los jueces ponían notas de 0 a 100, y COMET se entrenó para predecirlas. COMET la crearon en 2020 Ricardo Rei y sus colegas de la empresa Unbabel.

Hay también una versión que no necesita traducción humana, solo el original y la traducción automática. Se llama CometKiwi y es útil cuando no hay con qué comparar.

## Una prueba con traducciones estropeadas

En nuestro curso tomamos oraciones inglesas, cada una con dos traducciones correctas al ruso hechas por personas. Estropeamos a propósito la primera traducción y la comparamos con la misma traducción sin estropear. Abajo están las notas medias, BLEU de 0 a 100 y COMET de 0 a 1.

| Qué se comparó con la primera traducción | BLEU | COMET |
|---|---|---|
| la segunda traducción correcta | 42 | 0,95 |
| la primera sin la palabra «no» | 60 | 0,92 |
| la primera sin la última palabra | 64 | 0,80 |
| la primera con Tom cambiado por John | 66 | 0,97 |

En promedio BLEU puso las oraciones estropeadas de las tres clases por encima de las correctas dichas con otras palabras. COMET puso en promedio las correctas por encima de las oraciones sin «no» y de las que perdieron la última palabra. Pero no notó el cambio de nombre. A esa oración le dio 0,97, más que a la traducción correcta, que recibió 0,95. Es una debilidad conocida. Chantal Amrhein y Rico Sennrich mostraron en 2022 que a COMET le cuesta detectar los errores en nombres y números.

## Cómo usar COMET

- **Compare sistemas entre sí con los mismos textos.** Una nota de 0,85 por sí sola no significa «85% correcto». Las notas están muy juntas, y los sistemas buenos a menudo se diferencian en una centésima.
- **Indique la versión del modelo.** Las notas de versiones distintas no se pueden comparar. Una de las más usadas es `wmt22-comet-da`.
- **Revise aparte los nombres y los números.** Para los números basta un programa sencillo que compare las cifras de los dos textos.
- **Compruebe que la traducción esté en el idioma pedido.** COMET da una nota aceptable incluso a una oración que quedó sin traducir. En nuestra prueba esas oraciones recibieron 0,62 de media.

Una diferencia de una centésima también puede ser casualidad. Se puede comprobar con el [bootstrap pareado](/glossary/paired-bootstrap/), que repite la comparación miles de veces con oraciones sacadas al azar de la misma prueba.
