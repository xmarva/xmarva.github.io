---
layout: term
permalink: /es/glossary/face-cells/
term: face-cells
title: "Células de caras"
aka: "Face cells, neuronas de rostros, área fusiforme de las caras"
seo_title: "Células de caras, neuronas que responden a las caras"
seo_description: "Las células de caras responden a las caras con mucha más fuerza que a otras cosas. Cómo se hallaron, qué pasa sin ellas y una comprobación en una red."
answer: "Las células de caras son células nerviosas que responden a las caras con mucha más fuerza que a casas, manos o tazas. En los monos y en las personas están reunidas en varias zonas pequeñas del cerebro, y una de ellas se llama en las personas área fusiforme de las caras. Si se daña, una persona puede dejar de reconocer por la cara incluso a sus familiares, aunque ve bien todo lo demás y reconoce a la gente por la voz. Algo parecido se encuentra en redes neuronales a las que nadie enseñó expresamente a reconocer rostros."
draw:
  label: "Proporción de cifras reconocidas por una red pequeña. La cifra 4 baja del 92 por ciento al 70 sin sus veinte unidades, la cifra 0 se queda en el 97."
  rows:
    - { name: "4 antes", width: 92, text: "92%", rest: true }
    - { name: "4 después", width: 70, text: "70%" }
    - { name: "0 antes", width: 97, text: "97%", rest: true }
    - { name: "0 después", width: 97, text: "97%" }
  note: "Una red pequeña reconoce cifras escritas a mano. Las barras muestran cómo reconoce las cifras 4 y 0 antes y después de apagar las veinte unidades que más respondían a la cifra 4."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Unidades para rostros en una red entrenada con fotos y qué pasa cuando se apagan"
sources:
  - "Kanwisher, N., McDermott, J., & Chun, M. M. (1997). [The fusiform face area: a module in human extrastriate cortex specialized for face perception](https://doi.org/10.1523/JNEUROSCI.17-11-04302.1997). The Journal of Neuroscience, 17(11), 4302–4311."
  - "Parvizi, J., Jacques, C., Foster, B. L., et al. (2012). [Electrical stimulation of human fusiform face-selective regions distorts face perception](https://doi.org/10.1523/JNEUROSCI.2609-12.2012). The Journal of Neuroscience, 32(43), 14915–14920."
  - "Chang, L., & Tsao, D. Y. (2017). [The code for facial identity in the primate brain](https://doi.org/10.1016/j.cell.2017.05.011). Cell, 169(6), 1013–1028."
near: [ventral-stream, receptive-field, fmri, ablation]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-face-cells.png
og_image_alt: "Células de caras, neuronas que responden a las caras"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Cómo se hallaron

Hacia 1970 Charles Gross y sus colegas medían en monos la actividad de células del extremo final del camino visual y encontraron algunas que respondían a una mano o a un rostro. Pocos les creyeron, porque se pensaba que una célula sola únicamente podía responder a líneas y manchas.

En 1997 Nancy Kanwisher y sus colegas hallaron con [fMRI](/glossary/fmri/) un lugar del cerebro humano que respondía a los rostros con más fuerza que a objetos, casas o manos. Doris Tsao y sus colegas hallaron lugares así también en monos, y en 2006 introdujeron en uno de ellos un electrodo fino. De las células que respondían a alguna imagen, el 97% prefería los rostros.

## ¿Hacen falta para reconocer rostros?

Que una célula responda a un rostro no significa que el reconocimiento dependa de ella. Para saberlo hay que mirar qué pasa cuando esas zonas trabajan mal.

- Cuando se dañan, algunas personas sufren prosopagnosia, la incapacidad de reconocer rostros. Ven que es una cara con ojos y nariz, pero no pueden decir de quién. Hay quien la tiene desde el nacimiento.
- En 2012 Josef Parvizi y sus colegas pasaron una corriente débil por esta zona en un paciente al que habían implantado electrodos en el cerebro antes de una operación. El paciente veía cambiar la cara del médico y le dijo «acaba de convertirse en otra persona», mientras que todo lo demás seguía igual.

## La misma comprobación en una red neuronal

Una red neuronal es un programa formado por muchas unidades de cálculo sencillas, que hacen el papel de las células. Se pueden apagar las que se quiera y ver qué deja de reconocer la red. Nuestra red pequeña reconoce cifras escritas a mano. Para la cifra 4 buscamos las 20 unidades de 200 que responden a ella más que a las otras y las hacemos callar. Después hacemos lo mismo con la cifra 6.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True); x = x / 16
net = MLPClassifier((200,), max_iter=300, random_state=0).fit(x[:1200], y[:1200])
new, answer = x[1200:], y[1200:]
hidden = lambda pictures: np.maximum(0, pictures @ net.coefs_[0] + net.intercepts_[0])
cells = hidden(x[:1200])

def right(silent=()):                                         # share of right answers for each digit
    h = hidden(new); h[:, list(silent)] = 0                   # the silent cells give out nothing
    guess = (h @ net.coefs_[1] + net.intercepts_[1]).argmax(1)
    return [np.mean(guess[answer == d] == d) for d in range(10)]

def lovers(digit, count=20):                                  # cells that answer to one digit more than to the rest
    own, rest = cells[y[:1200] == digit], cells[y[:1200] != digit]
    return np.argsort((own.mean(0) - rest.mean(0)) / (cells.std(0) + 1e-9))[-count:]

print("digit              " + "".join(f"{d:6}" for d in range(10)))
print("the whole network  " + "".join(f"{v:6.0%}" for v in right()))
print("without cells of 4 " + "".join(f"{v:6.0%}" for v in right(lovers(4))))
print("without cells of 6 " + "".join(f"{v:6.0%}" for v in right(lovers(6))))
chance = np.mean([right(np.random.default_rng(s).choice(200, 20, False)) for s in range(20)], 0)
print("without any 20     " + "".join(f"{v:6.0%}" for v in chance))
```

<pre class="gl-out gl-told" markdown="0"><code>digit                   0     1     2     3     4     5     6     7     8     9
the whole network     97%   87%  100%   81%   92%   98%   98%   95%   91%   93%
without cells of 4    97%   84%  100%   89%   70%   98%   98%   89%   87%   91%
without cells of 6    98%   84%  100%   82%   93%  100%   79%   95%   69%   95%
without any 20        96%   85%   99%   82%   91%   98%   98%   95%   90%   90%</code></pre>

En la primera línea están las cifras (*digit*), y en la segunda, la proporción que reconoce la red completa (*the whole network*). Sin las unidades del cuatro (*without cells of 4*) la red reconoce el 70% de los cuatros en lugar del 92%. La mayoría de las otras cifras casi no lo nota. Sin las unidades del seis (*without cells of 6*), los seises bajan del 98% al 79%, pero también sufren los ochos, del 91% al 69%, porque esas cifras se parecen y comparten unidades. Si se apagan 20 unidades al azar (*without any 20*, el promedio de veinte pruebas), casi nada cambia.

En nuestra lección hicimos lo mismo con una red grande que reconoce fotos. Entre las mil clases de cosas que le enseñaron no hay rostros, pero en ella había unidades que respondían a ellos. Pero ya antes de apagarlas casi no podía distinguir una cara de otra. De ocho caras acertaba el 16% de las veces, y al azar habría sido el 12,5%, así que con las caras la prueba mostró poco. Con los autos quedó más claro. Sin las unidades que responden a los autos, la red los reconoció en el 44% de los casos en lugar del 59%, y los demás objetos, casi como antes.

## ¿Hay una célula para cada persona conocida?

Los científicos llaman en broma «célula de la abuela» a una célula imaginaria que respondería a una sola persona, por ejemplo a la propia abuela. En 2005 Rodrigo Quian Quiroga y sus colegas hallaron en unos pacientes algo parecido, una célula que respondía a fotos de la actriz Jennifer Aniston y a casi nadie más.

Pero a una persona no la reconoce una sola célula. Si cada rostro dependiera de una sola célula, al morir ella dejaríamos de reconocer a esa persona. Lo más probable es que un rostro esté codificado en muchas células a la vez, y que cada una mida algún rasgo, por ejemplo la distancia entre los ojos. En 2017 Le Chang y Doris Tsao midieron en monos unas 200 células así y por su actividad pudieron dibujar el rostro que el mono estaba mirando.

## Qué se discute todavía

Algunos científicos creen que esta zona está destinada a los rostros desde el nacimiento. Otros piensan que sirve para todo lo que conocemos con detalle, y que los rostros son simplemente aquello en lo que todos tenemos más práctica. Hay experimentos a favor de las dos posturas.
