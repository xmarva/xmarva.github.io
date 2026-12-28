/**
 * The only code that runs on the server. It takes the form of /contact/ in each language and sends it to Eva as a letter,
 * and leads a visitor to the language of their country (language.js). Nothing is stored. Every other address is a file of
 * the site. The mailbox is the secret MAILBOX of the Worker and is not in this repository.
 */
import { byCountry } from './language.js';

/** The status of the answer: 204 when the letter has gone */
async function letter(request, env, site, form) {
  if (request.headers.get('Origin') !== site) return 403;
  if (!(await env.LIMIT.limit({ key: request.headers.get('CF-Connecting-IP') ?? '' })).success) return 429;
  const text = (key) => String(form.get(key) ?? '').trim();
  const line = (key) => text(key).replace(/\s+/g, ' ');
  const [name, email, message] = [line('name'), line('email'), text('message')];
  // People do not see the field `fold`, only programs fill it
  if (text('fold') || !name || name.length > 100 || !message || message.length > 5500) return 400;
  if (email.length > 200 || !/^[^\s@<>",;]+@[^\s@<>",;]+\.[^\s@<>",;]+$/.test(email)) return 400;
  try {
    await env.LETTERS.send({
      to: env.MAILBOX,
      from: { email: 'form@modelsofmind.com', name: 'Models of Mind' },
      replyTo: { email, name },
      subject: `Письмо из блога: ${name}`,
      text: `${message}\n\n${name}\n${email}\n`,
    });
    return 204;
  } catch (e) {
    console.error('The letter was not sent:', e.code ?? e.message);
    return 502;
  }
}

export default {
  async fetch(request, env) {
    const { pathname, origin } = new URL(request.url);
    if (pathname !== '/api/contact') return (await byCountry(request, env.ASSETS)) ?? env.ASSETS.fetch(request);
    if (request.method !== 'POST') return Response.redirect(`${origin}/contact/`, 303);
    if (!(Number(request.headers.get('Content-Length')) <= 64000)) return new Response(null, { status: 413 });
    const form = await request.formData().catch(() => new FormData());
    const status = await letter(request, env, origin, form);
    if (request.headers.get('Accept') === 'application/json') return new Response(null, { status });
    const page = ['ru', 'es'].includes(form.get('lang')) ? `/${form.get('lang')}/contact/` : '/contact/';
    return Response.redirect(`${origin}${page}#${status === 204 ? 'sent' : 'failed'}`, 303);
  },
};
