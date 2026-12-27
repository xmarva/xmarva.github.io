---
layout: default
permalink: /ru/
title: блог
full_title: Models of Mind · Ева Королева о машинном обучении и сознании
seo_description: "Блог Евы Королевой о языковых моделях, трансформерах и когнитивной науке. Длинные статьи с опытами и кодом, бесплатные курсы."
---

{% comment %}
  The Russian home page: the texts of the collection _ru/, the newest first, in the same list as on the English one.
{% endcomment %}
{% assign posts = site.ru | sort: 'date' | reverse %}
{% include blog_index.liquid posts=posts pinned=true %}
