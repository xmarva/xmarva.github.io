---
layout: default
permalink: /es/
title: blog
full_title: Models of Mind · Eva Koroleva sobre machine learning y la mente
seo_description: "El blog de Eva Koroleva sobre modelos de lenguaje, Transformers y ciencia cognitiva. Artículos largos con experimentos y código, y cuatro cursos gratuitos."
---

{% comment %}
  The Spanish home page: the texts of the collection _es/, the newest first, in the same list as on the English one.
{% endcomment %}
{% assign posts = site.es | sort: 'date' | reverse %}
{% include blog_index.liquid posts=posts pinned=true %}
