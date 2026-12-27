---
layout: page
title: contact
permalink: /contact/
seo_title: Contact the author
full_title: Contact the author of Models of Mind
seo_description: "Write to Eva Koroleva, the author of Models of Mind, about a lesson, a mistake in an article or a question the blog should take up."
nav: true
nav_order: 11
hide_header: true
own_heading: true
# shown next to the form and when a letter does not go through
address: eva@evakoroleva.com
_styles: >
  .contact { max-width: 760px; margin: 2.6rem auto 1rem; }
  .contact h1 { margin: 0 0 0.9rem; font-size: 2.3rem; font-weight: 500; line-height: 1.2; }
  .contact-lead { max-width: 34rem; margin: 0 0 2rem; font-size: 1.08rem; line-height: 1.7; text-wrap: pretty; }
  .contact-sides { display: grid; grid-template-columns: minmax(0, 1fr) 13rem; gap: 0 2.6rem; align-items: start; }
  .contact form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.15rem 1.25rem; }
  .contact label { display: block; margin: 0; color: var(--global-text-color-light); font-size: 0.92rem; }
  .contact .contact-wide { grid-column: 1 / -1; }
  .contact-trap { position: absolute; left: -9999px; }
  .contact input, .contact textarea { display: block; width: 100%; margin-top: 0.35rem; padding: 0.6rem 0.8rem; border: 1px solid color-mix(in srgb, var(--global-text-color) 24%, transparent); border-radius: 10px; background: var(--global-bg-color); color: var(--global-text-color); font: inherit; font-size: 1rem; line-height: 1.5; transition: border-color 0.2s ease; }
  .contact textarea { min-height: 10.5rem; resize: vertical; }
  .contact input:hover, .contact textarea:hover { border-color: color-mix(in srgb, var(--global-text-color) 45%, transparent); }
  .contact input:focus, .contact textarea:focus { border-color: var(--global-theme-color); outline: 1px solid var(--global-theme-color); }
  .contact .course-button { justify-self: start; padding: 0.55rem 1.7rem; border: 0; font-family: inherit; line-height: 1.5; cursor: pointer; }
  .contact .course-button:disabled { opacity: 0.6; cursor: default; }
  .contact-note { display: none; margin: 0 0 1.4rem; padding: 0.9rem 1.1rem; border: 1px solid var(--global-divider-color); border-left: 3px solid var(--global-theme-color); border-radius: 10px; outline: none; scroll-margin-top: 16rem; }
  .contact-note:target { display: block; }
  #sent:target ~ form { display: none; }
  .contact aside { padding-left: 1.6rem; border-left: 1px solid var(--global-divider-color); }
  .contact aside h2 { margin: 0 0 0.4rem; font-size: 1rem; font-weight: 500; }
  .contact aside a { display: inline-block; padding: 0.2rem 0; }
  @media (max-width: 767px) { .contact { margin-top: 1.6rem; } .contact h1 { font-size: 1.9rem; } .contact-sides { grid-template-columns: minmax(0, 1fr); } .contact aside { margin-top: 2rem; padding: 1.3rem 0 0; border-left: 0; border-top: 1px solid var(--global-divider-color); } }
  @media (max-width: 520px) { .contact form { grid-template-columns: minmax(0, 1fr); } .contact .course-button { justify-self: stretch; justify-content: center; padding-block: 0.7rem; } }
---

{% comment %} The form goes to worker/index.js, which sends a letter to Eva and answers with #sent or #failed. It works without the script too. {% endcomment %}

<div class="contact">
  <h1>Contact</h1>
  <p class="contact-lead">Write to me if a lesson won’t run, if an article gets something wrong, or if there is a question about minds and machines you would like to read about here.</p>
  <div class="contact-sides">
    <div>
      <p id="sent" class="contact-note" role="status" tabindex="-1"><strong>Thank you, your letter is on its way.</strong><br>I will answer to the address you left.</p>
      <p id="failed" class="contact-note" role="alert" tabindex="-1">The letter did not go through. Please try again or write to <a href="mailto:{{ page.address }}">{{ page.address }}</a>.</p>
      <form action="/api/contact" method="post">
        <label class="contact-trap" aria-hidden="true">Leave this field empty<input name="fold" tabindex="-1" autocomplete="off"></label>
        <label>Name<input name="name" required maxlength="100" autocomplete="name"></label>
        <label>Email for the reply<input name="email" type="email" required maxlength="200" autocomplete="email"></label>
        <label class="contact-wide">Message<textarea name="message" required maxlength="5000" rows="7"></textarea></label>
        <button class="course-button">Send</button>
      </form>
    </div>
    <aside>
      <h2>Or write directly</h2>
      <a href="mailto:{{ page.address }}">{{ page.address }}</a>
    </aside>
  </div>
</div>

<script>
  (function () {
    var form = document.querySelector('.contact form'), button = form.querySelector('button');
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      button.disabled = true;
      button.textContent = 'Sending…';
      fetch(form.action, { method: 'POST', body: new FormData(form), headers: { Accept: 'application/json' } })
        .then(function (r) { return r.ok; }, function () { return false; })
        .then(function (ok) {
          button.disabled = false;
          button.textContent = 'Send';
          if (ok) form.reset();
          location.replace(ok ? '#sent' : '#failed');
          document.getElementById(ok ? 'sent' : 'failed').focus({ preventScroll: true });
        });
    });
  })();
</script>
