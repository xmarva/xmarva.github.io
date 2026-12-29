---
layout: term
permalink: /es/glossary/special-tokens/
term: special-tokens
title: "Tokens especiales"
aka: "Special tokens, [CLS], [SEP], [MASK], [PAD], BOS y EOS"
seo_title: "Tokens especiales, para qué sirven [CLS], [SEP], BOS y EOS"
seo_description: "Qué le dicen los tokens especiales a un modelo de lenguaje, cómo se ve un chat con ellos, cómo sabe el modelo cuándo parar y qué riesgos tienen."
answer: "Los tokens especiales son marcas que un programa añade al texto para el modelo. Indican dónde empieza y termina el texto, dónde una frase da paso a otra y quién habla en un chat. En el vocabulario del modelo cada una de estas marcas tiene un número, igual que las palabras."
draw:
  label: "Una pregunta y una respuesta tal como las recibe BERT. CLS, Who, wrote, Emma, signo de interrogación, SEP. Después Jane, Austen, punto, SEP y dos marcas PAD."
  cells:
    - { cells: ["+[CLS]", "-Who", "-wrote", "-Emma", "-?", "+[SEP]"] }
    - { cells: ["-Jane", "-Austen", "-.", "+[SEP]", "+[PAD]", "+[PAD]"] }
  note: "La pregunta «¿Quién escribió Emma?» y la respuesta «Jane Austen» tal como las recibe el modelo BERT. Para el modelo es una sola fila, aquí partida en dos líneas. Las celdas coloreadas son tokens especiales. [CLS] abre el texto, [SEP] cierra cada frase y [PAD] ocupa los lugares vacíos del final. Un modelo suele leer varios textos a la vez, y los cortos se completan hasta la longitud del más largo."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Cómo usa BERT las marcas [CLS], [SEP] y [MASK]"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Cómo se añaden marcas a un vocabulario propio"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Hugging Face. [Chat templates](https://huggingface.co/docs/transformers/chat_templating). Transformers documentation."
  - "OpenAI. [tiktoken](https://github.com/openai/tiktoken). GitHub."
near: [token, wordpiece, padding-mask, prompt-injection]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-special-tokens.png
og_image_alt: "Tokens especiales, para qué sirven [CLS], [SEP], BOS y EOS"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Qué marcas hay

| Marca | Qué le dice al modelo | Dónde se usa |
|---|---|---|
| [CLS] | aquí empieza el texto. Cuando BERT debe juzgar el texto entero, por ejemplo, si una reseña es buena o mala, la respuesta se toma de este lugar | BERT |
| [SEP] | aquí termina una frase o un texto | BERT |
| [MASK] | aquí hay una palabra oculta, y el modelo debe adivinarla | BERT |
| [PAD] | un lugar vacío con el que [un texto corto se completa hasta la longitud de los demás](/glossary/padding-mask/) | muchos modelos |
| [UNK] | aquí había algo que no está en el vocabulario | BERT |
| BOS, *beginning of sequence* | el texto empieza | Llama, DeepSeek |
| EOS, *end of sequence* | el texto ha terminado | casi todos los modelos que escriben texto |

BOS y EOS son nombres generales. Cada familia de modelos los escribe a su manera. En GPT-2 el final de un texto es `<|endoftext|>`, y en Llama 3, `<|end_of_text|>`.

## Cómo ve un chat el modelo

Los modelos que están detrás de los chats hacen una sola cosa, continuar un texto. Por eso el programa convierte toda la conversación en un único texto largo y pone marcas entre los mensajes. Así recibe el modelo DeepSeek-V3 una conversación de cuatro mensajes. El primero es una instrucción que escribieron los autores del programa.

```python
from transformers import AutoTokenizer

chat = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")
messages = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Who wrote Emma?"},
    {"role": "assistant", "content": "Jane Austen."},
    {"role": "user", "content": "When?"},
]
print(chat.apply_chat_template(messages, tokenize=False,
                               add_generation_prompt=True))
```

<pre class="gl-out gl-told" markdown="0"><code>&lt;｜begin▁of▁sentence｜&gt;Answer briefly.&lt;｜User｜&gt;Who wrote Emma?&lt;｜Assistant｜&gt;Jane Austen.&lt;｜end▁of▁sentence｜&gt;&lt;｜User｜&gt;When?&lt;｜Assistant｜&gt;</code></pre>

Primero van la marca de inicio y la instrucción para el modelo. `<｜User｜>` abre un mensaje de la persona, `<｜Assistant｜>` abre la respuesta del modelo y `<｜end▁of▁sentence｜>` la cierra (*sentence* significa «frase», pero la marca va al final de toda la respuesta). El texto se interrumpe después del último `<｜Assistant｜>`, y el modelo lo continúa desde ahí.

La regla con la que los mensajes se unen en un solo texto se llama plantilla de chat. Cada familia de modelos tiene la suya, y se guarda junto con el tokenizador, el programa que corta el texto en [tokens](/glossary/token/). Si se usan las marcas de otro modelo, el programa no avisará. Pero el modelo verá una conversación escrita de una forma que no conoce y responderá peor.

## Cómo sabe el modelo cuándo parar

El modelo escribe un token a la vez, y EOS es uno de los tokens que puede elegir. Cuando lo elige, el programa deja de pedir el siguiente, y la respuesta queda terminada.

Si el programa espera una marca equivocada, no se da cuenta del final. En Llama 3, por ejemplo, el final de todo el texto es `<|end_of_text|>`, y el final de una respuesta en un chat, `<|eot_id|>`. Un programa que espera solo la primera no verá el final de la respuesta.

Entonces el modelo sigue escribiendo, y a menudo inventa la siguiente pregunta de la persona y también la contesta. Si ve algo así, revise primero qué marca toma su programa como final de la respuesta.

## No deje que los visitantes escriban las marcas

Imagine que ha puesto en su sitio web un chat con un modelo de lenguaje. Un visitante puede escribir en un mensaje común los caracteres `<|endoftext|>`. Esto es lo que hace con ellos el tokenizador de GPT-2.

```python
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("gpt2")
typed = "Bye<|endoftext|>"  # a visitor typed this
print(gpt2.tokenize(typed))
print(gpt2.tokenize(typed, split_special_tokens=True))
```

<pre class="gl-out" markdown="0"><code>['By', 'e', '&lt;|endoftext|&gt;']
['By', 'e', '&lt;', '|', 'end', 'of', 'text', '|', '&gt;']</code></pre>

En la primera línea, los caracteres escritos se convirtieron en la marca real de fin de texto. En la segunda se dividieron en siete trozos comunes, porque lo pedimos con `split_special_tokens=True`.

La primera opción es peligrosa. Con las marcas adecuadas, un visitante puede cerrar su mensaje y abrir otro, como si lo hubiera escrito el sitio, con nuevas instrucciones para el modelo. Es una de las formas de la [inyección de prompts](/blog/2024/llms-for-those-who-missed-out/#attacks), un ataque en el que un texto ajeno le da órdenes al modelo. En tiktoken, el programa de OpenAI que corta textos en tokens, un texto con una marca así produce un error por defecto, precisamente para evitar estos ataques.

## No ponga la misma marca dos veces

La marca de inicio es fácil de poner dos veces. Esto es lo que recibe entonces el modelo Llama 3.2.

```python
from transformers import AutoTokenizer

llama = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
prompt = "<|begin_of_text|>Hello"  # a template has put the mark in
print(llama(prompt).input_ids)
print(llama(prompt, add_special_tokens=False).input_ids)
```

<pre class="gl-out" markdown="0"><code>[128000, 128000, 9906]
[128000, 9906]</code></pre>

Los números de la salida son los números de los tokens. 128000 es la marca de inicio, y 9906, la palabra *Hello*. La plantilla de chat ya puso la marca al comienzo, y el tokenizador añade otra por su cuenta, así que en la primera línea hay dos. En el entrenamiento el modelo vio solo una, y con dos puede responder peor. Si el texto ya pasó por una plantilla, use `add_special_tokens=False`, como en la segunda línea.

## ¿Se pueden añadir marcas propias?

Sí. En la biblioteca de Hugging Face, con la que se suelen ejecutar los modelos abiertos, el tokenizador tiene el método `add_tokens` con el parámetro `special_tokens=True`. El modelo describe cada token con una lista de números, y su método `resize_token_embeddings` crea esa lista para el nuevo. Al principio la marca nueva no significa nada para el modelo. Su significado aparece solo después de entrenarlo con textos en los que se usa.

Los autores de Llama 3.2 dejaron lugar de antemano. De los 256 lugares especiales de su vocabulario, 248 están reservados y todavía no significan nada.
