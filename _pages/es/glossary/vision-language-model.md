---
layout: term
permalink: /es/glossary/vision-language-model/
term: vision-language-model
title: "Modelo de visión y lenguaje"
aka: "Vision-language model, VLM, modelo multimodal"
seo_title: "Modelo de visión y lenguaje, cómo ve un chatbot una imagen"
seo_description: "Un modelo de visión y lenguaje (VLM) lee imágenes además de texto. Cómo una imagen se vuelve tokens, qué hace la capa de enlace y un experimento con GPT-2."
answer: "Un modelo de visión y lenguaje es un modelo de lenguaje al que también se le puede mostrar una imagen. Usted puede enviarle la foto de un recibo y preguntar cuánto costó el café. Dentro hay una red neuronal aparte que lee la imagen y da varios cientos de listas de números. Una pequeña capa de enlace las convierte en listas como las que tienen las palabras. Después el modelo de lenguaje lee la imagen y la pregunta como un solo texto y escribe la respuesta."
draw:
  label: "Proporción de aciertos del modelo de lenguaje GPT-2 sobre qué cifra hay en la imagen. 0% antes de entrenar la capa de enlace, 89% después."
  rows:
    - { name: "antes", width: 0, text: "0%", rest: true }
    - { name: "después", width: 89, text: "89%" }
  note: "Con qué frecuencia el modelo de lenguaje GPT-2 nombró bien la cifra manuscrita de una imagen. GPT-2 no se cambió. Solo se entrenó una capa pequeña que convierte la imagen en «palabras» para él."
lessons:
  - url: /blog/2026/transformer-architectures-13-vlm/
    why: "Todo el camino de la foto de un recibo por un modelo ya hecho"
sources:
  - "Tsimpoukelli, M., Menick, J., Cabi, S., et al. (2021). [Multimodal few-shot learning with frozen language models](https://arxiv.org/abs/2106.13884). NeurIPS."
  - "Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). [Visual instruction tuning](https://arxiv.org/abs/2304.08485). NeurIPS."
near: [vision-transformer, clip, siglip, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-vision-language-model.png
og_image_alt: "Modelo de visión y lenguaje, cómo ve un chatbot una imagen"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Tres partes

1. **El ojo.** Una red corta la imagen en cuadrados pequeños y convierte cada uno en un vector, una lista de números. Suele ser el [Vision Transformer](/glossary/vision-transformer/) de [CLIP](/glossary/clip/) o [SigLIP](/glossary/siglip/), entrenado antes con imágenes y sus textos.
2. **La capa de enlace.** También se la llama proyector. Convierte los vectores de los cuadrados en vectores del tamaño y el tipo a los que está acostumbrado el modelo de lenguaje.
3. **El modelo de lenguaje.** Para él los cuadrados de la imagen parecen palabras de un idioma desconocido puestas antes de la pregunta. Aprende a entenderlas con ejemplos.

Por ejemplo, el modelo LLaVA-1.5 convertía una imagen en 576 de esas «palabras», o tokens. Igual que las normales, ocupan lugar en la [ventana de contexto](/glossary/context-window/), la cantidad de texto que el modelo puede ver a la vez, así que las imágenes salen más caras que las preguntas cortas.

## Enseñar a ver a GPT-2

Comprobemos si se puede enseñar a ver a un modelo de lenguaje al que nunca se le mostró una imagen. Tomamos GPT-2 y no cambiamos en él ni un número. Aquí no hay un «ojo» aparte, porque las imágenes son muy pequeñas. Delante de GPT-2 ponemos una capa pequeña que convierte directamente los 64 puntos de una cifra manuscrita en cuatro «palabras». Después van las palabras *This is the number* («Este es el número»), y el modelo tiene que continuar.

```python
import torch
from sklearn.datasets import load_digits
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval().requires_grad_(False)      # GPT-2 doesn't change
embed = gpt.transformer.wte

digits = load_digits()                                                # pictures of 8 × 8 dots
x, y = torch.tensor(digits.data, dtype=torch.float32) / 16, torch.tensor(digits.target)
names = torch.tensor([tokenizer.encode(" " + n)[0] for n in "zero one two three four five six seven eight nine".split()])
text = tokenizer(" This is the number", return_tensors="pt").input_ids[0]

bridge = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 4 * 768))
optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)

def next_word(pictures):
    seen = bridge(pictures).view(-1, 4, 768) * 0.1                    # a picture becomes four "words"
    words = embed(text).expand(len(pictures), -1, -1)
    return gpt(inputs_embeds=torch.cat([seen, words], 1)).logits[:, -1]

def right():
    with torch.no_grad():
        return (next_word(x[1400:]).argmax(1) == names[y[1400:]]).float().mean()

print(f"before training {right():.0%}")
for step in range(250):
    pick = torch.randint(1400, (24,))
    loss = torch.nn.functional.cross_entropy(next_word(x[pick]), names[y[pick]])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"after training  {right():.0%}")
print("learned numbers", sum(p.numel() for p in bridge.parameters()), " GPT-2", sum(p.numel() for p in gpt.parameters()))
```

<pre class="gl-out" markdown="0"><code>before training 0%
after training  89%
learned numbers 806144  GPT-2 124439808</code></pre>

Antes del entrenamiento (*before training*) GPT-2 nombró bien el 0% de las cifras, porque las cuatro «palabras» no significaban nada para él, y el modelo elegía entre las 50 000 palabras y trozos de palabras que conoce. Tras 250 pasos, es decir, correcciones de la capa, nombró bien el 89% de las cifras nuevas. La capa tiene 806 000 números aprendidos (*learned numbers*), y GPT-2, 124 millones. El modelo de lenguaje ya sabía qué palabras van después de «Este es el número». Solo había que decirle qué hay en la imagen, en una forma que entendiera.

Investigadores de DeepMind lo probaron en 2021 con un modelo grande y lo llamaron Frozen, «congelado», porque el modelo de lenguaje no cambiaba. En 2023 Haotian Liu y sus colegas fueron más lejos con el modelo LLaVA. Tomaron un CLIP y un modelo de lenguaje ya hechos y primero entrenaron solo la capa de enlace. Después entrenaron juntos la capa y el modelo de lenguaje con conversaciones sobre imágenes, y CLIP no cambió. Así están hechos hoy muchos modelos abiertos.

## Qué hacen bien y qué hacen mal

Describen fotos, leen texto de documentos, explican gráficos y hallan en una pantalla el botón que hace falta.

Se equivocan más a menudo en estos casos.

- **Detalles pequeños.** Antes de leerla, la imagen suele reducirse, y la letra pequeña desaparece. Ayuda enviar un trozo recortado.
- **Contar y situar objetos.** Cuántas personas hay en la foto, qué está a la izquierda de qué.
- **Invenciones.** El modelo puede nombrar un objeto que suele haber en un lugar así, aunque no esté en la imagen.

Si importa un número exacto, por ejemplo el total de una factura, pida al modelo que primero copie la línea del documento y luego conteste. Así es más fácil notar un error.
