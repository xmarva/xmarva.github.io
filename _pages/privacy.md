---
layout: page
title: privacy
permalink: /privacy/
seo_title: Privacy
full_title: Privacy at Models of Mind
seo_description: "How the blog Models of Mind counts its visits, what a page loads from other servers and what becomes of your letters and your address."
hide_header: true
own_heading: true
_styles: >
  .privacy { max-width: 640px; margin: 2.6rem auto 1rem; line-height: 1.7; }
  .privacy h1 { margin: 0 0 0.9rem; font-size: 2.3rem; font-weight: 500; line-height: 1.2; }
  .privacy h1 + p { margin-bottom: 0; font-size: 1.15rem; text-wrap: balance; }
  .privacy h2 { margin: 2.2rem 0 0.6rem; font-size: 1.25rem; font-weight: 500; }
  .privacy p { margin: 0 0 1rem; text-wrap: pretty; }
  @media (max-width: 600px) { .privacy { margin-top: 1.6rem; } .privacy h1 { font-size: 1.9rem; } }
---

{% comment %} What the blog counts, loads and receives. The counting is in _includes/scripts/count.liquid, the letters in worker/index.js, the newsletter in worker/newsletter.js, the libraries in _config.yml: change them and this page in every language together. {% endcomment %}

<div class="privacy" markdown="1">

# Privacy

There is no advertising here. The blog counts its visits, passes your letters on to me and writes to those who subscribed to new articles.

## Visits

Cloudflare stores the blog and delivers it. To do so it processes your IP address and what your browser says about itself. It tells the blog which country you are in, so that the page opens in your language, and it counts visits [without cookies](https://www.cloudflare.com/web-analytics/).

For visitors from the European Economic Area, the United Kingdom and Switzerland the blog does not load Google Analytics and sets no cookies. Everywhere else Google Analytics counts visits too. It sets cookies that last up to two years and tell a returning visitor from a new one. Google receives the address of the page, the site you came from, your approximate location, your device and browser, which links to other sites and files you followed and how far you scrolled. Its advertising features are switched off, and the data tied to the cookies is deleted 14 months after your last visit. Google explains [how it uses such data](https://policies.google.com/technologies/partner-sites).

To refuse, block the cookies of this site in your browser or install [the add-on from Google](https://tools.google.com/dlpage/gaoptout).

## What comes from other servers

The fonts come from [Google Fonts](https://developers.google.com/fonts/faq/privacy), and the code behind menus and formulas from [jsDelivr](https://www.jsdelivr.com/terms/privacy-policy-jsdelivr-net). Your browser asks them itself, so they see your IP address whichever country you read from. They set no cookies.

When you look for a model in the [KV cache calculator](/tools/kv-cache-calculator/), your browser sends what you typed to [Hugging Face](https://huggingface.co/privacy).

Your choice between the light and the dark theme stays in your browser.

## Letters

The form sends me your name, your address and your message. They pass through Cloudflare, and the blog keeps no copy. Google Analytics learns that a letter was sent, but not what it says. I use the address only to answer you.

The form on the page of a [job](/jobs/) sends me your name, your address, your country, your answer and your CV, and also a link and the salary you expect if you gave them. I use them to decide about the job, and the blog keeps no copy. On that page [Turnstile](https://www.cloudflare.com/turnstile-privacy-policy/) of Cloudflare checks that a person is sending the form. For this it processes your IP address and data about your browser.

## New articles by email

When you subscribe, your address goes to [Resend](https://resend.com/legal/privacy-policy), the service that delivers the letters. It sends you one that asks you to confirm. After you confirm, it keeps your address and the language you chose. Google Analytics learns that someone subscribed, but not the address. The blog does not track whether you open a letter or follow its link. Every letter has a link to unsubscribe.

## Your data

To have a letter or your address deleted, or to ask what I hold about you, write to [eva@evakoroleva.com](mailto:eva@evakoroleva.com).

</div>
