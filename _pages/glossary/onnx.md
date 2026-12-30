---
layout: term
permalink: /glossary/onnx/
term: onnx
title: "ONNX"
aka: "Open Neural Network Exchange"
seo_title: "ONNX, a file with which a neural network runs anywhere"
seo_description: "ONNX is an open file format for neural networks. A network trained in Python can be started in a browser, a phone or a C# program. An example with ONNX Runtime."
answer: "ONNX is an open file format for neural networks. A network is usually trained in Python with a library such as PyTorch, but it has to work elsewhere, on a phone, in a browser or in a program written in another language. An ONNX file holds the whole network, both the numbers it learned and the order of calculations. Any program that can read this format can run it, and neither Python nor PyTorch is needed for this."
draw:
  label: "What an ONNX file of a small network consists of. 524 bytes of 961 are learned numbers, and 437 are the description of the calculations."
  rows:
    - { name: "learned numbers", width: 55, text: "524 bytes" }
    - { name: "description", width: 45, text: "437 bytes", rest: true }
  note: "What the file of our very small network with 131 numbers consists of. In a large network almost everything is taken up by the numbers, and the description takes a tiny part."
lessons:
  - url: /blog/2026/transformers-from-scratch-09-docker/
    why: "How a translation model was moved to a web page and runs in the visitor’s browser"
sources:
  - "[ONNX: about the project](https://onnx.ai/about.html)."
  - "[ONNX Runtime documentation](https://onnxruntime.ai/docs/)."
near: [gguf, quantization, vllm, number-formats]
og_image: https://modelsofmind.com/assets/img/glossary/card-onnx.png
og_image_alt: "ONNX, a file with which a neural network runs anywhere"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What is inside the file

A neural network does a chain of simple operations. It multiplies its inputs by tables of numbers, adds, replaces negative numbers with zeros and so on. The numbers in the tables were learned in training and are called weights.

From PyTorch, the library in which the network was trained, people usually save only the weights. How to use them is written in the Python program, and without it the file is useless.

In an ONNX file the operations are written down as well. For example, “multiply the input by table 1, add list 1, replace negatives with zeros”. Every operation has a standard name, so different programs understand them in the same way.

## Saving a network and running it without PyTorch

Let us make a very small network. It receives four numbers, for example the sizes of a flower’s petals, and gives three scores, one for each species. We haven’t trained it, because only the transfer matters here. We save it in ONNX and run it with ONNX Runtime, a separate program that knows nothing about PyTorch. Here it is called from the same Python file only to compare the answers.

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

Both gave the same three numbers. The file takes 961 bytes. The network has 131 weights of four bytes each, 524 in all, and the rest is the description of the operations.

## Where it is useful

- **In a browser.** The network is downloaded together with the page and works on the visitor’s computer. The data isn’t sent anywhere.
- **On a phone or in a device** where there is no room for Python.
- **In a program in another language**, for example C#, Java or C++.
- **On a server, for speed.** ONNX Runtime joins neighbouring operations together and picks the fastest variant for the given processor.

Facebook and Microsoft introduced the format in 2017, so that a network could be moved from one library to another. Now it is developed by a community under the Linux Foundation.

## What can go wrong

**Conditions in the code.** When a network is saved, it is followed along one example. If the program has “if the text is long, do it differently”, only the branch that was used for the example may get into the file.

**Sizes of the inputs.** Unless it is said that the length of a text may change, the file will accept only the length that the example had. This is stated by a separate setting when saving.

**Rare operations.** If a network uses something of its own, the standard may have no name for it, and saving will end with an error.

So after saving always compare the answers of both programs, as we did, but on several inputs. In a small network the difference is usually about a millionth, in a large one it may be dozens of times greater.

For large language models other formats are usually taken. On a home computer this is [GGUF](/glossary/gguf/), and on a server a model is started with [vLLM](/glossary/vllm/), a program that reads the original weights itself.
