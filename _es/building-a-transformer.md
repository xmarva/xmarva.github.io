---
layout: post
lang: es
permalink: /es/blog/2025/building-a-transformer/
title: "Un Transformer en PyTorch, capa por capa"
date: 2025-03-07 15:00:00
last_updated: 2026-10-31
description: "Codificación posicional, autoatención multicabeza, atención cruzada y, al final, codificador y decodificador, escritos en PyTorch módulo a módulo."
tags: [machine-learning, transformers, multihead-attention, positional-encoding, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/02/es/cover.png
---
{% raw %}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/implementing-transformer-en) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1m34XYFZZTt-jbHo2OXlUfxR33zvFbXJZ?usp=sharing)

*Este artículo es de la primera versión de mi curso sobre Transformers. En el curso actual vuelvo a construir el Transformer, línea a línea, y lo comparo con modelos reales: [Un Transformer desde cero en PyTorch](/blog/2026/transformers-from-scratch-02-transformer/).*

## Un modelo que lo lee todo a la vez
{: id="building-a-transformer"}

Las redes anteriores, las RNN y las LSTM, leían una secuencia como se lee una novela, elemento a elemento y desde el principio. El Transformer rompió con esa costumbre. Gracias a la atención procesa la secuencia entera en paralelo, y eso acelera mucho el entrenamiento y mejora los resultados.

Su gran novedad es la **autoatención**, con la que el modelo tiene en cuenta el contexto de cada palabra o de cada token, esté donde esté. Sobre esta arquitectura se construyeron BERT, GPT y muchos otros modelos modernos, y el procesamiento del lenguaje natural mejoró muchísimo con ellos.

Habrá que instalar varias bibliotecas e importar unas cuantas más, y la lista seguirá creciendo por el camino. No hace falta que estudie estas celdas de preparación. Ejecútelas sin más y guarde la atención para el código del modelo.

```python
%%capture
!pip install -q torchdata==0.3.0 torchtext==0.12 spacy==3.2 altair==5.5.0 GPUtil==1.4.0
!python -m spacy download de_core_news_sm
!python -m spacy download en_core_web_sm
```

```python
import os
import time
import math
import copy
import spacy
import GPUtil
import pandas as pd
from typing import *
from itertools import chain

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

import altair as alt
from altair import Chart

alt.data_transformers.disable_max_rows()
```

## El orden de las palabras
{: id="positional-encoding"}

El Transformer trabaja con números, y en números hay que convertir el texto antes de dárselo. Primero se parte en tokens, de lo que trata el notebook sobre la tokenización. Después cada token se representa con un vector, y a esos vectores se los llama **embeddings**.

Un embedding es, por tanto, una lista de números que recoge el significado de una palabra o de un trozo de palabra.

Antes del Transformer nadie tenía que preocuparse por el orden. Las RNN y las LSTM recorrían los elementos uno tras otro y el orden se conservaba solo. El precio era la lentitud, porque un trabajo que avanza paso a paso apenas se deja paralelizar, y los investigadores empezaron a buscar otra cosa.

El Transformer lo procesa todo en paralelo y se libra de esa lentitud, pero también pierde el orden que antes venía de regalo. Si nadie le dice qué posición ocupa cada palabra, no distingue dos frases formadas por las mismas palabras en distinto orden. En ruso la relación entre las palabras suele verse en las terminaciones de los casos, pero en inglés y en muchas otras lenguas manda el orden. También en español, donde basta comparar «el perro muerde al hombre» con «el hombre muerde al perro».

De informar al modelo sobre el orden se encarga la **codificación posicional** (positional encoding).

Consiste en sumar al embedding de cada token una señal que depende de su lugar en la secuencia. La señal tiene la misma dimensión que el embedding, porque si no la suma sería imposible. Con ese añadido el modelo distingue el «gato» de la posición 1 del «gato» de la posición 5, aunque los dos signifiquen lo mismo y sus embeddings sean idénticos. La fórmula combina senos y cosenos de distintas frecuencias:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

donde $$pos$$ es la posición, $$d_{\text{model}}$$ es la dimensión del embedding e $$i$$ es el número del par, porque los componentes del vector van de dos en dos.

La gracia de las sinusoides es que con ellas el modelo puede fijarse en las posiciones relativas, o sea, en lo lejos que está una palabra de otra.

### Qué tiene de bueno una fórmula tan rara
{: id="why-does-this-strange-formula-encode-relative-positions"}

#### Vale para secuencias más largas que las del entrenamiento
{: id="first-the-model-can-generalize-to-sequences-longer-than-those-seen-during-training"}

Imagine las posiciones como puntos de una recta numérica. Si la señal de la posición $$pos$$ se construye con un seno y un coseno, la de la posición $$pos + k$$ se obtiene combinando esos mismos valores. Lo dice la fórmula del seno de una suma, la del colegio:

$$\sin(pos + k) = \sin(pos)\cos(k) + \cos(pos)\sin(k)$$

Avanzar $$k$$ posiciones equivale, pues, a una suma ponderada del seno y el coseno de partida. De ahí puede deducir el modelo que una palabra guarda relación con la que viene «tres posiciones después», aunque durante el entrenamiento no viera nunca una secuencia tan larga.

#### La misma separación mide igual en toda la secuencia
{: id="second-the-distance-between-any-two-time-steps-is-consistent-across-the-sequence"}

Por el término $$10000^{2i/d_{\text{model}}}$$ la frecuencia va bajando de un par de componentes al siguiente, y cada parte del vector describe la posición con un grado de detalle distinto. Cuando $$i$$ es pequeña, al principio del vector, el denominador es casi 1 y el argumento del seno y el coseno crece deprisa con $$pos$$. Salen oscilaciones rápidas, que distinguen incluso posiciones vecinas, como la 101 y la 102. Cuando $$i$$ es grande, el denominador es enorme y el argumento crece despacio. Esas ondas lentas sirven para no confundir lugares alejados, por ejemplo el principio del texto (posiciones 1–100) y su parte central (posiciones 101–200).

#### Cada posición recibe un código único
{: id="third-this-formula-yields-unique-encodings-for-each-position"}

Para eso se alternan el seno, en los índices pares, y el coseno, en los impares. Con un seno solo no basta, porque la onda pasa por los mismos valores al subir y al bajar. El coseno de la misma frecuencia es distinto en esos dos puntos, y entre los dos señalan sin duda el lugar de la onda. Al cabo de una vuelta entera la pareja se repite, y ahí ayudan las demás frecuencias: cuando las rápidas vuelven a empezar, las lentas ya han avanzado, y no hay dos posiciones con el mismo vector. Además, en un vector tan largo caben sin estorbarse el significado y la posición, y el modelo puede aprender a tratarlos por separado.

---

La suma $$\text{Embedding} + PE$$ es posible porque los embeddings de las palabras y los códigos de posición tienen la misma dimensión, $$d_{\text{model}}$$. No añade parámetros que entrenar, y el modelo recibe una sola señal, en la que el significado de la palabra llega teñido por el lugar que ocupa. Los gradientes atraviesan la suma sin deformarse, porque la derivada de una suma es la suma de las derivadas. Así, mientras se entrena, el modelo va ajustando por su cuenta los embeddings y el uso que la atención hace de las posiciones, y ninguna de las dos cosas entorpece a la otra.

También hay **embeddings posicionales aprendidos**, que se entrenan como los demás. Los autores del artículo original prefirieron las sinusoides porque confiaban en que el modelo pudiera extrapolar a secuencias más largas que las del entrenamiento. En los experimentos las dos versiones dieron resultados casi idénticos.

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].detach()
        return self.dropout(x)
```

## La atención, con una cabeza y con varias
{: id="attention-self-attention-multi-head-attention"}

### Cincuenta expertos alrededor de una mesa
{: id="attention"}

Con la **atención** el modelo decide cuánto pesa cada elemento de la secuencia de entrada.

Se puede describir como una función que recibe una **consulta** y un conjunto de pares **clave-valor** y devuelve una suma ponderada de los valores. El peso de cada valor depende de lo bien que se entiendan la consulta y la clave correspondiente.

Imagine una mesa con 50 expertos, y a usted entre ellos. Al empezar la reunión nadie sabe nada de sí mismo ni de los demás y, antes de que termine, cada uno tiene que averiguar:

* $$V$$: qué sabe (es su **valor**, value, lo que conoce o lo que opina),
* $$K$$: cómo describir mejor aquello que se le da bien (es su **clave**, key),
* $$Q$$: cómo pedir mejor la información que busca (es su **consulta**, query).

Solo con $$Q$$ y $$K$$ el modelo encontraría las relaciones, pero no podría convertirlas en rasgos nuevos. La matriz $$V$$ le da esa libertad, y cada valor pesa más o menos según el contexto.

Supongamos que usted es uno de los expertos y tiene una pregunta, su consulta:

> «Necesito una opinión sobre automóviles japoneses».

Mira a su alrededor. Delante de cada experto hay un cartelito con una breve descripción, que es su clave:

* «Soy mecánico y me dedico a los automóviles japoneses»
* «Soy chef y conozco la cocina italiana»
* «Soy conductor y tuve un Subaru»

Usted compara su consulta con las claves de los demás. Cuanto mejor encaja una clave, más atención presta al valor de esa persona, o sea, a su opinión. Lo más probable es que el mecánico se lleve el peso mayor y el conductor, uno más modesto.

Con el entrenamiento la consulta se va afinando. Quizá la próxima vez descubra que los automóviles japoneses ya no le interesan y que lo que busca son máquinas de coser italianas. Y entonces resulta que el chef, que al principio se tenía por especialista en cocina italiana, de lo que de verdad entiende es de máquinas de coser.

Usted corrige los pesos de atención y aprende a escuchar a quien conviene.

---

### La autoatención, paso a paso
{: id="self-attention"}

En la **autoatención** las consultas, las claves y los valores salen de la misma secuencia. El Transformer original usa la **atención por producto escalar con factor de escala** (scaled dot-product attention). El nombre impone, pero son seis pasos:

1. **Crear los vectores de consulta, clave y valor.** De cada vector de entrada $$x$$ (por ejemplo, el embedding de una palabra) salen tres:

$$Q = xW_q,\quad K = xW_k,\quad V = xW_v$$

Aquí $$W_q$$, $$W_k$$ y $$W_v$$ son matrices de pesos que se entrenan. $$Q$$ y $$K$$ deben tener la misma dimensión, $$d_k$$.

2. **Calcular las puntuaciones.** Se hace el producto escalar de cada consulta $$Q_i$$, la de la posición $$i$$, con todas las claves $$K_j$$:

$$\text{score}(i, j) = Q_i \cdot K_j^T$$

3. **Escalar las puntuaciones.** Cuantas más dimensiones hay, más crecen los productos escalares. Para contenerlos se dividen entre $$\sqrt{d_k}$$:

$$\text{scaled\_score}(i, j) = \frac{Q_i \cdot K_j^T}{\sqrt{d_k}}$$

4. **Aplicar softmax.** Cada fila de puntuaciones pasa por softmax, que la convierte en proporciones que suman uno:

$$\alpha_{ij} = \text{softmax}\left( \frac{Q_i \cdot K_j^T}{\sqrt{d_k}} \right)$$

Esos $$\alpha_{ij}$$ son los pesos de atención.

5. **Sumar los valores según su peso.** Cada vector de valor $$V_j$$ se multiplica por su peso de atención $$\alpha_{ij}$$, y todo se suma:

$$\text{Attention}(Q_i, K, V) = \sum_j \alpha_{ij} V_j$$

6. **Obtener el vector de salida.** En él queda reunido lo que el contexto puede contarle a la posición $$i$$. Para la secuencia completa, los seis pasos caben en una línea:

$$\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right)V$$

En la práctica todo se calcula a la vez, con operaciones de matrices, y por eso el mecanismo es eficiente y escala bien.

---

### Para qué sirven varias cabezas
{: id="multi-head-attention"}

La **atención multicabeza** (multi-head attention) amplía la idea anterior. Una cabeza sola se concentra en un tipo de relación, por ejemplo la sintaxis o el significado. Con varias, el modelo puede seguir a la vez las relaciones gramaticales, a quién se refiere un pronombre, qué palabras se parecen en el significado y otras cosas.

La entrada es una matriz de embeddings $$X \in \mathbb{R}^{n \times d_{\text{model}}}$$, donde $$n$$ es la longitud de la secuencia y $$d_{\text{model}}$$, la dimensión del embedding.

La idea no cambia. Para cada cabeza de atención $$h \in \{1, \dots, H\}$$, la entrada $$X$$ se proyecta en consultas, claves y valores con matrices que se entrenan, y cada cabeza tiene las suyas:

$$Q_h = X W_h^Q,\quad K_h = X W_h^K,\quad V_h = X W_h^V$$

Lo habitual es tomar $$d_k = d_v = \frac{d_{\text{model}}}{H}$$, para que al juntar todas las cabezas se recupere la dimensión original, $$d_{\text{model}}$$.

Cada cabeza calcula la atención de siempre:

$$\text{Attention}_h(Q_h, K_h, V_h) = \text{softmax}\left( \frac{Q_h K_h^T}{\sqrt{d_k}} \right) V_h$$

Las salidas de las $$H$$ cabezas se concatenan a lo largo de la última dimensión:

$$\text{Concat}( \text{head}_1, \dots, \text{head}_H ) \in \mathbb{R}^{n \times (H \cdot d_v)}$$

Una última capa lineal devuelve el conjunto a la dimensión $$d_{\text{model}}$$:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O$$

donde $$W^O \in \mathbb{R}^{(H \cdot d_v) \times d_{\text{model}}}$$ es la matriz de pesos de esa capa de salida, que también se entrena.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Q: [batch_size, num_heads, seq_len, head_dim]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        attn_probs = F.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        return output
        
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.W_o(attn_output)
        return output
```

## La capa feed-forward
{: id="feedforward"}

Después de la atención, la representación de cada token es más rica, porque lleva mezclado lo que aportan los demás tokens de la frase. Ahora falta trabajar esa información por separado, token a token.

De eso se ocupa la **red feed-forward** (FFN), que va detrás de la atención en todos los bloques del codificador y del decodificador.

Consta de dos transformaciones lineales con una función de activación no lineal en medio, casi siempre **ReLU**. Es, en suma, una pequeña red neuronal de dos capas.

Una de sus particularidades es que se aplica posición por posición. La *misma* red procesa la representación de cada token de la secuencia sin mirar a los demás.

La capa interior suele ser más ancha que el modelo ($$d_{\text{model}}$$). En el artículo original, *Attention Is All You Need*, esa anchura ($$d_{\text{ff}}$$) era cuatro veces la de $$d_{\text{model}}$$, 2048 frente a 512 en el modelo base. Caben otras proporciones, por ejemplo el doble.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.dropout(F.relu(self.linear1(x)))
        x = self.linear2(x)
        return x
```

## El codificador
{: id="encoderlayer"}

La mayoría de los buenos modelos que convierten una secuencia en otra tienen dos partes, un **codificador** y un **decodificador**.

El codificador recibe la entrada y construye su representación, es decir, sus rasgos.

Es una pila de capas idénticas. En el artículo original hay 6, aunque el número puede variar. Cada capa se compone de dos subcapas:

1. La **autoatención multicabeza**
2. La **red feed-forward (FFN)**, que acabamos de ver

A cada subcapa la rodea una **conexión residual**, y después viene una **normalización de capa** (LayerNorm).

Las conexiones residuales ayudan a que el gradiente fluya bien cuando se entrenan modelos muy profundos, y además conservan la información de la secuencia original.

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, mask=None):
        # Self attention
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x
```

## El decodificador
{: id="decoderlayer"}

El decodificador recibe los embeddings del codificador, junto con otras entradas, y genera la secuencia de salida.

Es también una pila de capas idénticas, por lo general tan alta como la del codificador.

A las dos subcapas que ya conocemos, la autoatención multicabeza y la red feed-forward, cada capa del decodificador añade una tercera, la **atención cruzada** (encoder-decoder attention). Con ella el decodificador se fija en las partes de la entrada que le interesan, o mejor dicho, en lo que el codificador ha hecho con ellas.

La autoatención del decodificador está modificada para que ninguna posición pueda mirar a las que vienen después. Se consigue con una **máscara** que, antes de softmax, cambia por $$-\infty$$ las puntuaciones de las conexiones prohibidas (el código se conforma con menos mil millones). Así, lo que se predice para la posición $$i$$ depende solo de salidas ya conocidas, las de las posiciones menores que $$i$$.

Igual que en el codificador, cada subcapa lleva su conexión residual y su normalización de capa.

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x, enc_output, src_mask, tgt_mask):
        # Self attention (маскированное)
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Cross attention (с выходом энкодера)
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Feed forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x
```

## El Transformer completo
{: id="transformer"}

Ya están hechas todas las piezas: el codificador, el decodificador, la atención y la codificación posicional. Falta unirlas en un solo modelo que se pueda entrenar con pares de secuencias, por ejemplo un texto y su traducción.

El codificador y el decodificador son dos pilas de `num_layers` capas cada una. Cada `EncoderLayer` afina un poco más la representación de la entrada. La autoatención capta las dependencias a lo largo de toda la secuencia, la red feed-forward aporta la no linealidad, y las conexiones residuales y la normalización de capa mantienen estable el conjunto.

Cada `DecoderLayer` aplica la autoatención con máscara, la atención cruzada a la salida del codificador y la red feed-forward. De capa en capa la representación se va puliendo, como si el modelo «releyera» los datos cada vez en un nivel de abstracción distinto.

La **capa de salida**, `fc_out`, pasa de la dimensión del modelo, $$d_{\text{model}}$$, al tamaño del vocabulario de la lengua de destino. Los números que devuelve se llaman **logits** y son las puntuaciones, todavía sin normalizar, de cada token del vocabulario:

$$\text{output} = W_{\text{out}} \cdot \text{dec\_output} + b_{\text{out}}$$

Softmax convierte los logits en una distribución de probabilidad sobre todo el vocabulario, y de ella sale la palabra siguiente. En el código no aparece. Durante el entrenamiento la aplica por su cuenta la función de pérdida, por ejemplo `nn.CrossEntropyLoss`; al generar texto no hay pérdida que calcular, y tiene que aplicarla usted.

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, num_layers=6):
        super().__init__()
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout=0.1)
        
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads) for _ in range(num_layers)])
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_emb = self.positional_encoding(self.encoder_embedding(src))
        enc_output = src_emb
        for layer in self.encoder_layers:
            enc_output = layer(enc_output, src_mask)
        
        tgt_emb = self.positional_encoding(self.decoder_embedding(tgt))
        dec_output = tgt_emb
        for layer in self.decoder_layers:
            dec_output = layer(dec_output, enc_output, src_mask, tgt_mask)
        
        output = self.fc_out(dec_output)
        return output
```

## La prueba, lista para ejecutar
{: id="testing-transformer-just-run-it"}

```python
def test_transformer():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    src_vocab_size = 100
    tgt_vocab_size = 100
    num_layers = 2

    # Generate synthetic data
    src = torch.randint(0, src_vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_len))
    
    # Generate masks (example)
    src_mask = torch.ones(batch_size, 1, 1, seq_len)  # No masking
    tgt_mask = torch.tril(torch.ones(seq_len, seq_len)).expand(batch_size, 1, seq_len, seq_len)  # Causal mask

    # Initialize the model
    transformer = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )

    print("=" * 50)
    print("1. Positional Encoding Test")
    pe = PositionalEncoding(d_model, dropout=0.1)
    x = torch.randn(1, seq_len, d_model)
    print(f"Before PE: mean={x.mean().item():.4f}, std={x.std().item():.4f}")
    x_pe = pe(x)
    print(f"After PE: mean={x_pe.mean().item():.4f}, std={x_pe.std().item():.4f}")
    print(f"PE Shape: {x_pe.shape} (should be [1, {seq_len}, {d_model}])")

    print("\n2. Multi-Head Attention Test")
    mha = MultiHeadAttention(d_model, num_heads)
    q = k = v = torch.randn(batch_size, seq_len, d_model)
    attn_output = mha(q, k, v)
    print(f"Attention output shape: {attn_output.shape} (should match {q.shape})")
    print(f"Max value: {attn_output.max().item():.4f}")
    print(f"Min value: {attn_output.min().item():.4f}")

    print("\n3. Encoder Layer Test")
    encoder_layer = EncoderLayer(d_model, num_heads)
    enc_input = torch.randn(batch_size, seq_len, d_model)
    enc_output = encoder_layer(enc_input)
    print(f"Encoder output shape: {enc_output.shape} (should match {enc_input.shape})")
    print(f"Data changed: {torch.allclose(enc_input, enc_output, atol=1e-4)} (should be False)")

    print("\n4. Decoder Layer Test")
    decoder_layer = DecoderLayer(d_model, num_heads)
    dec_input = torch.randn(batch_size, seq_len, d_model)
    dec_output = decoder_layer(dec_input, enc_output, src_mask, tgt_mask)
    print(f"Decoder output shape: {dec_output.shape} (should match {dec_input.shape})")
    print(f"Output norm: {dec_output.norm().item():.4f}")

    print("\n5. Full Transformer Test")
    print("Input data:")
    print(f"src: {src.shape} (max={src.max().item()}, min={src.min().item()})")
    print(f"tgt: {tgt.shape} (max={tgt.max().item()}, min={tgt.min().item()})")

    output = transformer(src, tgt, src_mask, tgt_mask)
    print("\nOutput shape check:")
    print(f"Expected shape: ({batch_size}, {seq_len}, {tgt_vocab_size})")
    print(f"Actual shape:   {output.shape}")

    print("\nGradient check:")
    dummy_loss = output.sum()
    dummy_loss.backward()
    has_gradients = any(p.grad is not None for p in transformer.parameters())
    print(f"Gradients computed: {has_gradients} (should be True)")

    print("\n6. Model Parameters Check:")
    total_params = sum(p.numel() for p in transformer.parameters())
    print(f"Total parameters: {total_params}")
    print(f"Encoder embedding params: {sum(p.numel() for p in transformer.encoder_embedding.parameters())}")
    print(f"Decoder embedding params: {sum(p.numel() for p in transformer.decoder_embedding.parameters())}")

    print("\nTest completed!")
```

{% endraw %}
