/**
 * The only code that runs on the server. It takes the form of /contact/ in each language and sends it to Eva as a letter,
 * does the same with the applications for a job (jobs.js), keeps the subscription to new articles (newsletter.js) and leads a visitor to the language of their country
 * (language.js). Nothing is stored here. Every other address is a file of the site. The mailbox is the secret MAILBOX of
 * the Worker and is not in this repository.
 */
import { apply } from './jobs.js';
import { byCountry } from './language.js';
import { announce, confirm, subscribe } from './newsletter.js';

const FORM = { email: 'form@modelsofmind.com', name: 'Models of Mind' };

const text = (form, key) => String(form.get(key) ?? '').trim();
const line = (form, key) => text(form, key).replace(/\s+/g, ' ');
const isEmail = (email) => email.length <= 200 && /^[^\s@<>",;]+@[^\s@<>",;]+\.[^\s@<>",;]+$/.test(email);

/** The letter from /contact/ */
async function letter(env, site, form) {
  const [name, email, message] = [line(form, 'name'), line(form, 'email'), text(form, 'message')];
  if (!name || name.length > 100 || !message || message.length > 5500 || !isEmail(email)) return 400;
  await env.LETTERS.send({
    to: env.MAILBOX,
    from: FORM,
    replyTo: { email, name },
    subject: `Письмо из блога: ${name}`,
    text: `${message}\n\n${name}\n${email}\n`,
  });
  return 204;
}

// Each form: what takes it, and for a browser without scripts the page to return to and the start of the names of its notes
const FORMS = {
  '/api/contact': { take: letter, page: '/contact/', note: '' },
  '/api/subscribe': {
    take: (env, site, form) => (isEmail(line(form, 'email')) ? subscribe(env, site, { email: line(form, 'email'), lang: text(form, 'lang') }) : 400),
    page: '/newsletter/',
    note: 'newsletter-',
  },
  '/api/confirm': { take: (env, site, form) => confirm(env, text(form, 'token')), page: '/newsletter/', note: 'newsletter-' },
};

/** The status of the answer: 204 when all is done */
async function answer(take, request, env, site, form) {
  if (request.headers.get('Origin') !== site) return 403;
  if (!(await env.LIMIT.limit({ key: request.headers.get('CF-Connecting-IP') ?? '' })).success) return 429;
  // People do not see the field `fold`, only programs fill it
  if (text(form, 'fold')) return 400;
  try {
    return await take(env, site, form);
  } catch (e) {
    console.error('The form did not go through:', e.code ?? e.message);
    return 502;
  }
}

export default {
  async fetch(request, env) {
    const { pathname, origin } = new URL(request.url);
    if (pathname === '/api/apply') return apply(request, env);
    if (!Object.hasOwn(FORMS, pathname)) return (await byCountry(request, env.ASSETS)) ?? env.ASSETS.fetch(request);
    const { take, page, note } = FORMS[pathname];
    if (request.method !== 'POST') return Response.redirect(`${origin}${page}`, 303);
    if (!(Number(request.headers.get('Content-Length')) <= 64000)) return new Response(null, { status: 413 });
    const form = await request.formData().catch(() => new FormData());
    const status = await answer(take, request, env, origin, form);
    if (request.headers.get('Accept') === 'application/json') return new Response(null, { status });
    const lang = ['ru', 'es'].includes(form.get('lang')) ? `/${form.get('lang')}` : '';
    return Response.redirect(`${origin}${lang}${page}#${note}${status === 204 ? 'sent' : 'failed'}`, 303);
  },

  /** Once a day (triggers in wrangler.jsonc): the letters about new articles. Eva hears about a failure by mail. */
  async scheduled(event, env) {
    const failures = await announce(env).catch((e) => [e.message]);
    if (!failures.length) return;
    console.error('The newsletter did not go out:', failures.join('; '));
    await env.LETTERS.send({ to: env.MAILBOX, from: FORM, subject: 'Рассылка блога не ушла', text: `Resend не принял письмо о новой статье. Завтра Worker попробует снова.\n\n${failures.join('\n\n')}\n` });
  },
};
