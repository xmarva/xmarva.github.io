---
layout: term
permalink: /es/glossary/gelu/
term: gelu
title: "GELU"
aka: "Gaussian error linear unit"
seo_title: "GELU, la función de activación suave de BERT y GPT-2"
seo_description: "Cómo funciona GELU, en qué se distingue de ReLU, por qué tiene tres versiones y qué le pasa a GPT-2 si se cambia su curva por una parecida."
answer: "GELU es una función de activación, una curva por la que una red neuronal pasa cada número entre dos capas. Sin una curva así, dos capas seguidas no harían más que una sola. Los números positivos grandes pasan por GELU casi sin cambios, los negativos grandes quedan casi en cero, y cerca del cero la curva se dobla con suavidad. La usan los modelos de lenguaje BERT y GPT-2 y muchos modelos que trabajan con imágenes y sonido."
draw:
  label: "Cuatro números después de ReLU y después de GELU. Menos 3 pasa a 0 y a menos 0,004, menos 1 pasa a 0 y a menos 0,16, 1 pasa a 1 y a 0,84, y 3 casi no cambia."
  cells:
    - { name: "antes", cells: ["-−3", "-−1", "-1", "-3"] }
    - { name: "ReLU", cells: ["-0", "-0", "+1", "+3"] }
    - { name: "GELU", cells: ["-−0,004", "+−0,16", "+0,84", "+2,996"] }
  note: "Cuatro números antes de la curva, después de ReLU y después de GELU. ReLU, la función más sencilla, convierte en cero todos los negativos. GELU convirtió −1 en −0,16, así que una parte pasó. Las celdas en color muestran dónde pasó una parte apreciable del número."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "En qué lugar de BERT está GELU"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 escrito desde cero, con su GELU"
sources:
  - "Hendrycks, D., & Gimpel, K. (2016). [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415). arXiv."
  - "PyTorch. [GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html). Documentation."
  - "OpenCLIP. [Notes on QuickGELU](https://github.com/mlfoundations/open_clip). GitHub."
near: [relu, activation-functions, swiglu, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-gelu.png
og_image_alt: "GELU, la función de activación suave de BERT y GPT-2"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## La fórmula

$$\text{GELU}(x) = x \cdot \Phi(x)$$

El número $$x$$ se multiplica por una proporción de cero a uno, $$\Phi(x)$$. Para ver qué proporción es, imagine que sacamos números al azar de la distribución normal estándar. Es la campana de media 0 y desviación estándar 1. La mayoría de los números está cerca de cero, y cuanto más lejos de cero, más raros son. $$\Phi(x)$$ es la proporción de esos números que son menores que $$x$$.

Casi todos son menores que 3, así que 3 se multiplica por 0,999 y da 2,996. Casi ninguno es menor que −3, así que −3 se multiplica por 0,00135 y solo queda −0,004.

```python
import math
import torch
import torch.nn.functional as F

x = torch.tensor([-3., -2., -1., -0.5, 0., 0.5, 1., 2., 3.])
# the share of random numbers that are smaller than x
below = (1 + torch.erf(x / math.sqrt(2))) / 2
show = lambda v: [round(n, 3) for n in v.tolist()]
print("share", show(below))
print("GELU ", show(x * below))
print("tanh ", show(F.gelu(x, approximate="tanh")))
assert torch.allclose(x * below, F.gelu(x), atol=1e-6)
```

<pre class="gl-out" markdown="0"><code>share [0.001, 0.023, 0.159, 0.309, 0.5, 0.691, 0.841, 0.977, 0.999]
GELU  [-0.004, -0.046, -0.159, -0.154, 0.0, 0.346, 0.841, 1.954, 2.996]
tanh  [-0.004, -0.045, -0.159, -0.154, 0.0, 0.346, 0.841, 1.955, 2.996]</code></pre>

La primera línea (*share*) es la proporción para cada uno de los nueve números, redondeada a tres cifras, y la segunda es la propia GELU. La tercera sale de una fórmula aproximada, de la que se habla más abajo.

## De dónde salió la idea

GELU la propusieron en 2016 Dan Hendrycks y Kevin Gimpel. Partieron del [dropout](/blog/2026/transformers-from-scratch-02-transformer/#9-the-rest-of-a-layer), un método en el que, durante el entrenamiento, algunos números de la red se cambian al azar por ceros.

Propusieron decidir al azar si un número se conserva o se cambia por cero, y conservarlo con probabilidad $$\Phi(x)$$. El número 1 se conserva entonces en el 84% de los casos y en los demás pasa a cero, lo que da 0,84 en promedio. Ese promedio es GELU.

## En qué se distingue de ReLU

[ReLU](/glossary/relu/) convierte en cero todos los números negativos, y su gráfica cambia de dirección de golpe en el cero. La gráfica de GELU es suave, y los negativos pequeños pasan en parte. El punto más bajo de la curva es de unos −0,17, cerca de $$x = -0{,}75$$.

Esto ayuda en el entrenamiento. Una red aprende corrigiendo poco a poco sus pesos, los números por los que multiplica, y la corrección solo pasa donde la curva tiene pendiente. Por debajo de cero ReLU es plana y no pasa nada. GELU todavía tiene pendiente un poco por debajo de cero, y la corrección llega.

## Tres versiones de una misma función

GELU tiene una fórmula exacta, la de arriba, y con ella se entrenó BERT. Hay también dos aproximadas, que en su momento eran más rápidas de calcular.

En la primera está la tangente hiperbólica $$\tanh$$, una curva suave que convierte cualquier número en uno entre −1 y 1. Con esta versión se entrenó GPT-2.

$$\begin{aligned} y &= x + 0{,}044715\,x^3 \\ \text{GELU}(x) &\approx \frac{x}{2}\,\big(1 + \tanh(y\sqrt{2/\pi})\big) \end{aligned}$$

La segunda se llama QuickGELU. Su fórmula es $$x \cdot \sigma(1{,}702x)$$, donde $$\sigma$$ es la sigmoide, una curva suave que convierte cualquier número en uno entre 0 y 1.

En PyTorch la versión exacta es `nn.GELU()`, y la de la tangente, `nn.GELU(approximate="tanh")`.

Cuando ejecute un modelo ya entrenado, use la versión con la que se entrenó. Por ejemplo, CLIP, el modelo de OpenAI que relaciona imágenes con descripciones, se entrenó con QuickGELU. Los autores de OpenCLIP, su versión abierta, advierten que un modelo así es menos preciso con la GELU corriente.

## ¿Se puede cambiar en un modelo ya entrenado?

Cambiemos la curva de GPT-2 y dejemos todo lo demás como está. Probamos la GELU exacta, [ReLU](/glossary/relu/) y SiLU, otra curva suave, $$x \cdot \sigma(x)$$. El modelo lee un texto largo e intenta acertar cada token siguiente, y el error muestra cuánto se equivoca. Cuanto menor es el error, mejor.

```python
import torch
import torch.nn.functional as F
from pydoc_data.topics import topics  # Python's own help, a long text
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

class Curve(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
text = "\n".join(topics.values())[:20_000]
ids = tokenizer(text, return_tensors="pt").input_ids[:, :2048].view(2, 1024)

curves = {"GELU, tanh formula": lambda x: F.gelu(x, approximate="tanh"),
          "GELU, exact": F.gelu, "SiLU": F.silu, "ReLU": F.relu}
for name, function in curves.items():
    for layer in gpt2.transformer.h:
        layer.mlp.act = Curve(function)
    with torch.no_grad():
        print(f"{name:20} error {gpt2(ids, labels=ids).loss:.3f}")
```

<pre class="gl-out" markdown="0"><code>GELU, tanh formula   error 3.045
GELU, exact          error 3.045
SiLU                 error 5.772
ReLU                 error 7.262</code></pre>

Entre las dos versiones de GELU aquí no hay diferencia. Con SiLU el error casi se duplica, aunque esa curva se parece a GELU. Es igual de suave y solo baja más, hasta −0,28. Con ReLU el error es todavía mayor.

SiLU sigue siendo una buena función. El modelo de lenguaje Llama se entrenó con SiLU desde el principio, y Llama funciona bien. Los pesos de un modelo están ajustados a una curva concreta, y con otra habría que seguir entrenándolos.
