---
layout: page
title: jobs
permalink: /jobs/
full_title: Jobs at Models of Mind
seo_description: "Full-time remote jobs at Models of Mind for a technical reviewer, a Spanish editor and an audience growth manager. United States, EU and Latin America."
nav: false
hide_header: true
own_heading: true
last_modified_at: 2026-12-30
---

{% include job_counts.liquid %}
{% assign jobs = site.pages | where: 'layout', 'job' | sort: 'order' %}
<div class="job">
  <h1>Jobs at Models of Mind</h1>
  <p class="job-lead">We make free courses, long reads and films about machines that seem to think and people who are fairly sure they do. Come and make them with us.</p>
  <p class="job-terms">{% for term in site.data.jobs.terms %}<span>{{ term }}</span>{% endfor %}</p>
  {% for job in jobs %}
  <a class="job-card" href="{{ job.url | relative_url }}">
    <h2>{{ job.title }}</h2>
    <p>{{ job.lead | replace: '%all%', lessons_all }}</p>
  </a>
  {% endfor %}
  {% if jobs.size == 0 %}<p>Nothing is open at the moment. The next job will appear here.</p>{% endif %}
  <p class="job-more">Investigators, engineers, quants, designers, marketers and sales people are wanted at <a href="https://korolevalab.com/jobs/">Koroleva Lab</a>.</p>
</div>
