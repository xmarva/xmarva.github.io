---
layout: term
permalink: /es/glossary/classical-conditioning/
term: classical-conditioning
title: "Condicionamiento clásico"
aka: "Classical conditioning, reflejo condicionado"
seo_title: "Condicionamiento clásico, los perros de Pavlov y la sorpresa"
seo_description: "En el condicionamiento clásico una señal empieza a anunciar lo que la sigue. Los perros de Pavlov, por qué se ignora una segunda señal y la regla en Python."
answer: "El condicionamiento clásico es un tipo de aprendizaje en el que una señal neutra queda unida a un suceso importante que viene después. Los perros de Iván Pávlov empezaban a salivar con un sonido que anunciaba comida. Las personas aprendemos igual; por ejemplo, el ruido del torno del dentista nos pone tensos de antemano. El aprendizaje sigue solo mientras el suceso sorprende."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "Cómo funciona aprender de la sorpresa en el cerebro y en los programas"
sources:
  - "Pavlov, P. I. (2010). [Conditioned reflexes: An investigation of the physiological activity of the cerebral cortex](https://doi.org/10.5214/ans.0972-7531.1017309). Annals of Neurosciences, 17(3), 136–141."
  - "Rescorla, R. A. (1988). [Pavlovian conditioning. It's not what you think it is](https://doi.org/10.1037//0003-066x.43.3.151). American Psychologist, 43(3), 151–160."
  - "Steinberg, E. E., Keiflin, R., Boivin, J. R., et al. (2013). [A causal link between prediction errors, dopamine neurons and learning](https://doi.org/10.1038/nn.3413). Nature Neuroscience, 16(7), 966–973."
  - "Garcia, J., & Koelling, R. A. (1966). [Relation of cue to consequence in avoidance learning](https://doi.org/10.3758/bf03342209). Psychonomic Science, 4, 123–124."
near: [reward-prediction-error, dopamine, amygdala, gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-es-classical-conditioning.png
og_image_alt: "Condicionamiento clásico, los perros de Pavlov y la sorpresa"
last_modified_at: 2026-12-30
---

{% include glossary/art/es/classical-conditioning.liquid %}

## Los perros de Pávlov

Iván Pávlov estudiaba la digestión, y en 1904 recibió por ello el Premio Nobel. Algo estorbaba sus experimentos. Los perros empezaban a salivar antes de la comida, al ver el plato u oír los pasos de quien les daba de comer.

Decidió investigarlo. Se daba un sonido y luego comida, una y otra vez. Al cabo de un tiempo bastaba el sonido. Por lo general era un metrónomo o un zumbador, y la famosa campana se usó solo en parte de los experimentos.

Si después se da el sonido muchas veces sin comida, la saliva se va apagando. Pero el vínculo no se borra. A la mañana siguiente el perro puede volver a salivar con el sonido.

## Lo que importa es la sorpresa

Durante mucho tiempo se pensó que bastaba con que la señal y la comida aparecieran juntas a menudo. En 1968 Leon Kamin mostró que no es suficiente. Unas ratas aprendieron primero que un ruido significa una descarga eléctrica. Después se añadió una luz al ruido. La descarga llegaba tras los dos, pero las ratas no temían a la luz sola. Por el ruido ya lo sabían todo, y la luz no añadía nada.

En 1972 Robert Rescorla y Allan Wagner lo escribieron en una línea. La fuerza de un vínculo cambia en una parte de la diferencia entre lo que llegó y lo que se esperaba.

```python
def train(expect, signals, food, times, rate=0.2):
    """Every signal that was there changes by a share of the surprise."""
    for _ in range(times):
        surprise = food - sum(expect[s] for s in signals)
        for s in signals:
            expect[s] += rate * surprise
    return expect

def show(expect):
    return ", ".join(f"{s} {v:.2f}" for s, v in expect.items())

print("bell, 5 times:               ", show(train({"bell": 0}, ["bell"], 1, 5)))
print("bell, 20 times:              ", show(train({"bell": 0}, ["bell"], 1, 20)))
print("then 20 times without food:  ", show(train({"bell": 1}, ["bell"], 0, 20)))
print("bell and light from the start:", show(train({"bell": 0, "light": 0}, ["bell", "light"], 1, 20)))
print("the bell is known, add light: ", show(train({"bell": 0.99, "light": 0}, ["bell", "light"], 1, 20)))
```

<pre class="gl-out" markdown="0"><code>bell, 5 times:                bell 0.67
bell, 20 times:               bell 0.99
then 20 times without food:   bell 0.01
bell and light from the start: bell 0.50, light 0.50
the bell is known, add light:  bell 0.99, light 0.00</code></pre>

*Bell* es el timbre; *light*, la luz; *without food*, sin comida; *from the start*, desde el principio; *the bell is known*, el timbre ya se conoce. El número es la fuerza con que el perro espera la comida: 0 es nada y 1, seguridad completa. Tras cinco comidas llega a 0,67, y tras veinte, casi a 1. Sin comida la expectativa baja casi a cero. Si el timbre y la luz estuvieron juntos desde el principio, a cada uno le toca la mitad. Y si el timbre ya se conoce, la luz no recibe nada.

La misma línea está en el aprendizaje automático. Así se entrena una red simple de una sola capa. Justo esa diferencia envían las células que liberan [dopamina](/glossary/dopamine/); se cuenta en la página sobre el [error de predicción de recompensa](/glossary/reward-prediction-error/).

## Basta una comida

Toda regla tiene excepciones. En 1966 John Garcia daba a unas ratas agua dulce y más tarde les provocaba náuseas. Tras una sola vez evitaban ese sabor. Con una luz o un sonido no se lograba unir así las náuseas.

Es decir, el cerebro está preparado de antemano para algunos vínculos. A un animal que come de todo le conviene sospechar de la comida.

## En la medicina

**Las fobias** se tratan así: la persona se encuentra muchas veces y con suavidad con lo que la asusta, y no pasa nada malo. Es el experimento del sonido sin comida.

**El placebo.** Si una persona ha tomado muchas veces un medicamento real, una pastilla parecida sin él puede producir a veces parte del efecto.

**La adicción.** Basta ver un lugar conocido o una jeringa para que aparezca el deseo. Por eso puede ayudar una mudanza o un cambio de compañía.
