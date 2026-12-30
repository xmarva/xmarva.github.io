---
layout: term
permalink: /es/glossary/onnx/
term: onnx
title: "ONNX"
aka: "Open Neural Network Exchange"
seo_title: "ONNX, un archivo para ejecutar redes en cualquier sitio"
seo_description: "ONNX es un formato de archivo abierto para redes neuronales. Una red entrenada en Python puede funcionar en un navegador, un teléfono o en C#. Con ejemplo."
answer: "ONNX es un formato de archivo abierto para redes neuronales. Una red suele entrenarse en Python con una biblioteca como PyTorch, pero tiene que trabajar en otro sitio, en un teléfono, en un navegador o en un programa escrito en otro lenguaje. En un archivo ONNX está la red entera, tanto los números que aprendió como el orden de los cálculos. Puede ejecutarla cualquier programa que sepa leer este formato, y para eso no hacen falta ni Python ni PyTorch."
draw:
  label: "De qué se compone un archivo ONNX con una red pequeña. 524 bytes de 961 son números aprendidos, y 437, la descripción de los cálculos."
  rows:
    - { name: "números", width: 55, text: "524 bytes" }
    - { name: "descripción", width: 45, text: "437 bytes", rest: true }
  note: "De qué se compone el archivo de nuestra red, muy pequeña, con 131 números aprendidos. En una red grande casi todo el espacio lo ocupan los números, y la descripción, una parte diminuta."
lessons:
  - url: /blog/2026/transformers-from-scratch-09-docker/
    why: "Cómo un modelo de traducción pasó a una página web y funciona en el navegador del visitante"
sources:
  - "[ONNX: about the project](https://onnx.ai/about.html)."
  - "[ONNX Runtime documentation](https://onnxruntime.ai/docs/)."
near: [gguf, quantization, vllm, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-onnx.png
og_image_alt: "ONNX, un archivo para ejecutar redes en cualquier sitio"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué hay dentro del archivo

Una red neuronal hace una cadena de operaciones sencillas. Multiplica sus entradas por tablas de números, suma, sustituye los números negativos por ceros, etcétera. Los números de las tablas los aprendió en el entrenamiento y se llaman pesos.

De PyTorch, la biblioteca en la que se entrenó la red, se suelen guardar solo los pesos. Qué hacer con ellos está escrito en el programa en Python, y sin él el archivo no sirve.

En un archivo ONNX están escritas también las operaciones. Por ejemplo, «multiplicar la entrada por la tabla 1, sumar la lista 1, sustituir los negativos por ceros». Cada operación tiene un nombre estándar, así que distintos programas las entienden igual.

## Guardar una red y ejecutarla sin PyTorch

Hagamos una red muy pequeña. Recibe cuatro números, por ejemplo las medidas de los pétalos de una flor, y da tres puntuaciones, una por especie. No la hemos entrenado, porque aquí solo importa el traslado. La guardamos en ONNX y la ejecutamos con ONNX Runtime, un programa aparte que no sabe nada de PyTorch. Aquí lo llamamos desde el mismo archivo en Python solo para comparar las respuestas.

```python
import os
import numpy as np
import torch
import onnxruntime

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
example = torch.randn(1, 4)
torch.onnx.export(model, (example,), "model.onnx", input_names=["flower"], output_names=["scores"], dynamo=False)
print("the file takes", os.path.getsize("model.onnx"), "bytes")

session = onnxruntime.InferenceSession("model.onnx")      # PyTorch isn't needed from here on
there = session.run(["scores"], {"flower": example.numpy()})[0]
here = model(example).detach().numpy()
print("PyTorch     ", here.round(4))
print("ONNX Runtime", there.round(4))
os.remove("model.onnx")
```

<pre class="gl-out" markdown="0"><code>the file takes 961 bytes
PyTorch      [[-0.4167 -0.5765 -0.3762]]
ONNX Runtime [[-0.4167 -0.5765 -0.3762]]</code></pre>

La primera línea de la salida dice que el archivo ocupa 961 bytes. Debajo están las respuestas de los dos programas, y son los mismos tres números. La red tiene 131 pesos de cuatro bytes, 524 en total, y el resto es la descripción de las operaciones.

## Dónde resulta útil

- **En un navegador.** La red se descarga junto con la página y trabaja en la computadora del visitante. Los datos no se envían a ninguna parte.
- **En un teléfono o en un aparato** donde no hay sitio para Python.
- **En un programa en otro lenguaje**, como C#, Java o C++.
- **En un servidor, por velocidad.** ONNX Runtime une operaciones vecinas y elige la variante más rápida para cada procesador.

Facebook y Microsoft presentaron el formato en 2017 para poder pasar una red de una biblioteca a otra. Hoy lo desarrolla una comunidad dentro de la Linux Foundation.

## Qué puede salir mal

**Las condiciones en el código.** Al guardar una red, se sigue su trabajo con un solo ejemplo. Si el programa dice «si el texto es largo, hacerlo de otra manera», al archivo puede llegar solo la rama que se usó con el ejemplo.

**Los tamaños de las entradas.** Si no se indica que la longitud de un texto puede variar, el archivo aceptará solo la longitud que tenía el ejemplo. Se indica con un ajuste aparte al guardar.

**Las operaciones raras.** Si una red usa algo propio, puede que el estándar no tenga un nombre para ello, y al guardar saldrá un error.

Por eso, después de guardar, compare siempre las respuestas de los dos programas, como hicimos nosotros, pero con varias entradas. En una red pequeña la diferencia suele rondar una millonésima, y en una grande puede ser decenas de veces mayor.

Para los modelos de lenguaje grandes se suelen usar otros formatos. En una computadora doméstica es [GGUF](/glossary/gguf/), y en un servidor el modelo se inicia con [vLLM](/glossary/vllm/), un programa que lee él mismo los pesos originales.
