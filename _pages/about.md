---
layout: page
title: about
permalink: /about/
seo_title: About the blog
full_title: About Models of Mind
seo_description: "Models of Mind asks how people and machines see, decide and understand, with models written from scratch, open code and four free courses."
film: "A cloud of particles turns into a neuron, a neural network, a free energy landscape and a brain, and then into the blog's logo"
nav: true
nav_order: 10
hide_header: true
own_heading: true
# the questions and the posts that take them up; the pictures are the posts' covers without their titles
questions:
  - { ask: "Is the mind a computer?", url: /blog/2025/minds-as-computers/, cover: /assets/posts/minds-as-computers/cover.png }
  - { ask: "Why is there anything it feels like to be us?", url: /blog/2026/theories-of-consciousness/, cover: /assets/posts/theories-of-consciousness/cover.png }
  - { ask: "Can a machine have a new idea?", url: /blog/2025/creative-ai/, cover: /assets/posts/creative-ai/cover.png }
  - { ask: "Can anyone decide without feeling?", url: /blog/2025/antonio-damasio/, cover: /assets/posts/antonio-damasio/cover.png }
  - { ask: "Is it rational to be good?", url: /blog/2026/game-theory-ethics/, cover: /assets/posts/game-theory-ethics/cover.png }
  - { ask: "When a crowd bets on the future, how often is it right?", url: /blog/2026/polymarket-accuracy/, cover: /assets/posts/polymarket-accuracy/cover.png }
_styles: >
  .about { max-width: 760px; margin: 2.6rem auto 1rem; font-size: 1.08rem; line-height: 1.7; }
  .about h1 { margin: 0 0 1.5rem; font-size: 2.3rem; font-weight: 500; line-height: 1.2; }
  .about h2 { margin: 2.8rem 0 1.3rem; font-size: 1.4rem; font-weight: 500; }
  .about p { margin: 0 0 1.15rem; text-wrap: pretty; }
  .about .about-film { margin: 1.7rem 0 1.9rem; }
  .about-film video { display: block; width: 100%; height: auto; aspect-ratio: 16 / 9; -webkit-mask-image: linear-gradient(to right, transparent, #000 4%, #000 96%, transparent); mask-image: linear-gradient(to right, transparent, #000 4%, #000 96%, transparent); }
  .about-film .theme-light-only { mix-blend-mode: darken; }
  .about-film .theme-dark-only { mix-blend-mode: lighten; }
  .about-questions { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.6rem 1.25rem; margin: 0 0 2.8rem; padding: 0; list-style: none; }
  .about-questions a { display: block; color: var(--global-text-color); font-size: 1rem; line-height: 1.4; text-decoration: none; text-wrap: balance; }
  .about-questions a:hover { color: var(--global-theme-color); }
  .about-picture { position: relative; display: block; aspect-ratio: 5 / 4; margin-bottom: 0.7rem; border: 1px solid var(--global-divider-color); border-radius: 10px; overflow: hidden; }
  @media (max-width: 600px) { .about { margin-top: 1.6rem; } .about h1 { font-size: 1.9rem; } .about-questions { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.3rem 0.9rem; } }
---

<div class="about" markdown="1">

# About Models of Mind

A model of the mind can mean two things. In psychology it is a theory of how people see, remember and decide. In machine learning it is a network that reads, looks and listens, and that nobody fully understands, its makers included. This blog is about both, because each has begun to explain the other.

{% include about_film.liquid %}

Language models [predict what the brain's language areas will do](/blog/2026/brain-and-ai-models/) better than any model neuroscientists built by hand. A simulated [neuron of the cortex](/blog/2026/cognitive-science-02-biological-neuron/) takes a network of seven layers to imitate. And a vision model asked about [letters set close together](/blog/2026/cognitive-science-05-attention-binding/) gives one letter the colour of another, as people do when the letters only flash by.

Who in AI doesn't secretly hope to solve the problem of consciousness? I do too. Meanwhile I write models from scratch, run experiments and [publish the code](https://github.com/mlsamurai/articles). A Transformer is checked against its published weights, a theory against the evidence on both sides, a promise about [trading bots](/blog/2026/ai-crypto-trading/) against six years of prices. When the data [fooled me first](/blog/2026/polymarket-accuracy/#the-volume-trap-why-big-markets-seem-to-underprice-longshots), the post says how.

## Questions I keep coming back to

<ul class="about-questions">
{% for q in page.questions %}<li><a href="{{ q.url | relative_url }}"><span class="about-picture">{% include cover_img.liquid src=q.cover plate=true lazy=true %}</span>{{ q.ask }}</a></li>
{% endfor %}</ul>

To take it all in order, start with the [free courses](/teaching/): two on Transformers, one on cognitive science and one on the mathematics behind it all, every lesson a notebook you can run yourself.

I'm [Eva Koroleva](https://evakoroleva.com/), a machine learning engineer and cognitive scientist. At [Koroleva Lab](https://korolevalab.com/) I work on practical AI tools for trading and cybersecurity.

If you would like to work on this blog with me, see the [open jobs](/jobs/).

</div>
