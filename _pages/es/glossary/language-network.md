---
layout: term
permalink: /es/glossary/language-network/
term: language-network
title: "Red del lenguaje"
aka: "Language network, áreas de Broca y de Wernicke"
seo_title: "Red del lenguaje, las áreas del cerebro que entienden"
seo_description: "La red del lenguaje es un conjunto de áreas del cerebro que trabajan cuando leemos, escuchamos y hablamos. Dónde está y en qué se distingue del pensamiento."
answer: "La red del lenguaje es un conjunto de áreas del cerebro que se activan cuando una persona escucha, lee, habla o escribe. En la mayoría de las personas está sobre todo en la mitad izquierda, a un lado de la cabeza, encima de la oreja y por delante de ella. Estas áreas trabajan juntas y casi no participan en el cálculo, la música o los acertijos. Así que la capacidad de hablar y la de pensar están menos unidas en el cerebro de lo que solemos creer."
draw:
  label: "Lo mal que GPT-2 predice un texto. El modelo entero da 2,67; sin 92 unidades al azar, 2,74; sin 92 unidades del lenguaje, 3,90."
  rows:
    - { name: "modelo entero", width: 68, text: "2,67", rest: true }
    - { name: "sin 92 al azar", width: 70, text: "2,74", rest: true }
    - { name: "sin 92 del lenguaje", width: 100, text: "3,90" }
  note: "Lo mal que el modelo de lenguaje GPT-2 predice la palabra siguiente. Cuanto menor es el número, mejor predice. Si se apagan 92 de sus 9216 unidades de cálculo, las que responden a las oraciones más que a textos sin sentido, empeora mucho. Si se apagan 92 al azar, casi nada cambia."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "En qué se parecen y en qué se diferencian las áreas del lenguaje y los modelos de lenguaje"
sources:
  - "Fedorenko, E., Ivanova, A. A., & Regev, T. I. (2024). [The language network as a natural kind within the broader landscape of the human brain](https://doi.org/10.1038/s41583-024-00802-4). Nature Reviews Neuroscience, 25, 289–312."
  - "Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). PNAS, 118(45)."
  - "AlKhamissi, B., Tuckute, G., Bosselut, A., & Schrimpf, M. (2024). [The LLM language network: a neuroscientific approach for identifying causally task-relevant units](https://arxiv.org/abs/2411.02280)."
near: [fmri, encoding-model, ablation, language-of-thought]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-language-network.png
og_image_alt: "Red del lenguaje, las áreas del cerebro que entienden"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se halló

En la década de 1860 el médico Paul Broca describió a un paciente que entendía el habla, pero solo podía decir la sílaba «tan». Tras la muerte del paciente se halló una lesión en la parte delantera de la mitad izquierda del cerebro. Poco después Carl Wernicke describió el caso contrario, el de personas que hablan con soltura pero dicen cosas sin sentido, y en ellas la lesión estaba más atrás. Durante mucho tiempo se creyó que había un área para hablar y otra para entender.

Hoy la imagen es otra. Evelina Fedorenko y sus colegas dan a personas en un escáner de [fMRI](/glossary/fmri/) oraciones normales y cadenas de palabras inventadas como «dap blor fendle». Las áreas que responden con más fuerza a las oraciones son la red del lenguaje. En 2022 tenían ya un mapa hecho con datos de 804 personas. Casi todas estas áreas participan tanto en escuchar como en hablar, y para ellas importan tanto las palabras como la gramática.

## Lenguaje y pensamiento

Si el lenguaje fuera lo mismo que pensar, estas áreas trabajarían en cualquier tarea mental. Pero están en silencio cuando una persona hace cuentas, resuelve problemas de lógica, escucha música o intenta entender qué piensa otra persona. Entonces están ocupadas otras áreas.

Se ve también en los pacientes. Algunas personas, tras un accidente cerebrovascular grave, casi no entienden ni hablan. Y aun así parte de ellas sigue haciendo sumas, jugando al ajedrez y orientándose en la ciudad.

## La misma búsqueda en un modelo de lenguaje

En 2024 Badr AlKhamissi y sus colegas aplicaron este método a las redes neuronales. Una red neuronal está formada por muchas unidades de cálculo sencillas. Buscaron las que respondían a las oraciones más que a palabras inventadas, y después las apagaron. Lo haremos con GPT-2, con seis oraciones y seis cadenas sin sentido.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
sentences = ["The old man opened the door and looked at the snow.", "My sister bought a red coat for the winter.",
             "They waited for the train until late in the evening.", "The children were playing near the river.",
             "She wrote a long letter to her best friend.", "The doctor asked him to come back on Monday."]
nonsense = ["Dap blor fendle osh plick marn trobe wux glent.", "Smork treb vand quil nosper gaft lum drine.",
            "Plon grist wabe torm skell fipe dunt yarg.", "Vosh klem prat zindle horp quess blane.",
            "Trull gop fesk marl wint jorb sney clack.", "Brup dorn skay molt grenk fwip tasp hule."]

def activity(texts):                                           # the mean response of every unit of the 12 layers
    out = []
    for text in texts:
        states = model(**tokenizer(text, return_tensors="pt"), output_hidden_states=True).hidden_states[1:]
        out.append(torch.stack([s[0, 1:].abs().mean(0) for s in states]))
    return torch.stack(out)

def surprise(silent, text):                                    # how badly the model predicts the text
    hooks = [block.register_forward_hook(lambda m, i, o, k=k: (o[0] if isinstance(o, tuple) else o).__setitem__((..., silent[k]), 0))
             for k, block in enumerate(model.transformer.h)]
    ids = tokenizer(text, return_tensors="pt").input_ids
    loss = model(ids, labels=ids).loss.item()
    [h.remove() for h in hooks]
    return loss

with torch.no_grad():
    a, b = activity(sentences), activity(nonsense)
    score = (a.mean(0) - b.mean(0)) / (a.var(0) + b.var(0)).sqrt()        # answers to sentences more than to nonsense
    chosen = score >= score.flatten().topk(92).values.min()               # 1% of 9,216 units
    text = ("When the rain stopped, we went out for a walk in the park and met an old friend of my father. "
            "He told us about his new house near the sea. In the evening we had dinner together and talked about the past.")
    print("whole model                     ", round(surprise(torch.zeros_like(chosen), text), 2))
    print("without 92 language units       ", round(surprise(chosen, text), 2))
    others = []
    for seed in range(10):
        some = torch.zeros(chosen.numel(), dtype=torch.bool)
        some[torch.randperm(chosen.numel(), generator=torch.Generator().manual_seed(seed))[:92]] = True
        others.append(surprise(some.view_as(chosen), text))
    print("without 92 random units         ", round(sum(others) / 10, 2), "  from", round(min(others), 2), "to", round(max(others), 2))
```

<pre class="gl-out" markdown="0"><code>whole model                      2.67
without 92 language units        3.9
without 92 random units          2.74   from 2.68 to 2.96</code></pre>

El número muestra lo mal que el modelo predice la palabra siguiente, y cuanto menor es, mejor. En el modelo entero (*whole model*) es 2,67. Sin 92 unidades del lenguaje (*without 92 language units*), que son el 1% del total, sube a 3,90. Sin otras tantas al azar (*without 92 random units*) queda casi igual, 2,74 de promedio en diez pruebas, con valores de 2,68 a 2,96 (*from 2.68 to 2.96*). Así que ese 1% le importa al modelo mucho más de lo que indica su tamaño.

Es una comprobación pequeña con un solo texto. En el artículo de AlKhamissi y sus colegas se hizo con muchos modelos, y el resultado fue parecido.

## Qué tienen en común el cerebro y un modelo de lenguaje

Los números del interior de los modelos de lenguaje predicen bastante bien cómo responderá la red del lenguaje a una oración. En 2021 Martin Schrimpf y sus colegas compararon 43 modelos, y los que mejor acertaban la palabra siguiente también predecían mejor el cerebro.

De ahí no se deduce que el cerebro funcione como GPT. La predicción se apoya sobre todo en de qué trata el texto. En experimentos posteriores se mezclaron las palabras de la oración, y la predicción empeoró solo entre un 8 y un 24%. Además, los modelos actuales más grandes leen miles de veces más texto del que una persona oye en toda su vida.

Estos trabajos sugieren algo más. Un modelo que habla con soltura no necesariamente piensa bien. En una persona son capacidades distintas, y en un modelo también conviene comprobarlas por separado.
