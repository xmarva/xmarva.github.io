---
layout: term
permalink: /es/glossary/hallucination/
term: hallucination
title: Alucinaciones
aka: Hallucination, confabulación
seo_title: Alucinaciones de la IA, por qué los modelos inventan
seo_description: "Por qué un modelo de lenguaje cuenta con seguridad lo que nunca ocurrió. Lo que Whisper escribe cuando nadie habla, el primer rey de Marte de GPT-2 y qué ayuda."
answer: Una alucinación es un relato fluido y seguro de algo que nunca ocurrió. El modelo sabe continuar un texto de la manera más verosímil. Cuando no tiene en qué apoyarse, lo verosímil se queda y la verdad se va.
play:
  sounds:
    - { id: silence, name: Silencio total }
    - { id: faint, name: Un siseo apenas audible }
    - { id: loud, name: Un siseo fuerte }
    - { id: chords, name: Acordes }
  told:
    - { id: en, name: Le dijeron que es inglés }
    - { id: ru, name: Que es ruso }
    - { id: none, name: No le dijeron nada }
  dropped: esta línea la descartó él mismo
  note: "Whisper es un modelo que pasa el habla a texto. Recibió cuatro grabaciones de treinta segundos, y en ninguna hay voz. Todas las respuestas son reales, de la lección sobre Whisper. Las rusas dicen «continuará» y nombran a quienes hicieron los subtítulos. Esas líneas aparecen donde un video ya quedó en silencio, y seguramente allí las aprendió."
lessons:
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "Whisper desde cero y el experimento completo con el silencio"
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "El cerebro también adivina lo que ve y oye, y a veces se equivoca"
sources:
  - "Kalai, A. T., Nachum, O., Vempala, S. S., & Zhang, E. (2025). [Why language models hallucinate](https://arxiv.org/abs/2509.04664). arXiv."
  - "Barański, M., Jasiński, J., Bartolewska, J., Kacprzak, S., Witkowski, M., & Kowalczyk, K. (2025). [Investigation of Whisper ASR hallucinations induced by non-speech audio](https://arxiv.org/abs/2501.11378). ICASSP."
  - "Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., & Sloane, M. (2024). [Careless Whisper: speech-to-text hallucination harms](https://arxiv.org/abs/2402.08021). FAccT."
  - "Merckelbach, H., & van de Ven, V. (2001). [Another White Christmas: fantasy proneness and reports of “hallucinatory experiences” in undergraduate students](https://doi.org/10.1016/S0005-7916%2801%2900029-5). *Journal of Behavior Therapy and Experimental Psychiatry*, 32(3), 137–144."
near: [softmax, perplexity, prior, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-hallucination.png
og_image_alt: Alucinaciones de la IA, por qué los modelos inventan
last_modified_at: 2026-12-29
---

{% include glossary/hallucination.liquid %}

## Por qué inventa el modelo

En cada paso el modelo reparte probabilidades entre todos los tokens, y la suma siempre da uno. Algún token tiene que ganar. Pregúntele por algo que no existe, y contestará como se suele contestar a preguntas parecidas.

```python
from transformers import pipeline

gpt2 = pipeline("text-generation", model="gpt2")
story = gpt2("The first king of Mars was", max_new_tokens=17, do_sample=False)
print(story[0]["generated_text"])
```

<pre class="gl-out" markdown="0"><code>The first king of Mars was a man named Tiberius, who was a man of great wealth and power.</code></pre>

Es GPT-2. Nunca hubo un primer rey de Marte, pero la frase es impecable, porque los reyes suelen tener nombre, riqueza y poder. El azar no tuvo nada que ver. El modelo tomó cada vez el token más probable, así que no basta con bajar la [temperatura](/glossary/softmax/) para que la elección de palabras sea menos aleatoria. Las alucinaciones seguirán.

## Con qué frecuencia ocurre

- Whisper large-v3 escuchó 301 317 grabaciones sin habla y escribió algo en el 40,3% de los casos. Una de cada cuatro respuestas fue «thank you».
- En las transcripciones de habla real hechas por Whisper, las frases inventadas aparecieron en cerca del 1,4% de los casos. Más de un tercio podía hacer daño, con violencia que nunca ocurrió, datos falsos sobre personas o enlaces que no llevan a ninguna parte.

## Qué ayuda

- **Darle un apoyo.** Primero se buscan los documentos y después se pide una respuesta basada en ellos. Así funciona RAG.
- **No dejar pasar el vacío.** Con un detector de voz delante de Whisper, el silencio ni siquiera le llega.
- **Permitir un «no sé».** Adam Kalai y sus colegas notaron que casi todas las pruebas dan un punto por una adivinanza con suerte y cero por la ignorancia honesta. El modelo rinde el examen como un estudiante que no estudió, y escribe cualquier cosa.

## A las personas les pasa algo parecido

En 2001, 44 estudiantes escucharon ruido blanco y les dijeron que debajo quizá sonaba, muy bajito, «White Christmas». La canción no estaba. Un tercio presionó al menos una vez el botón para decir que la oía. Una expectativa fuerte y una señal débil hicieron lo suyo, igual que con Whisper en el silencio.
