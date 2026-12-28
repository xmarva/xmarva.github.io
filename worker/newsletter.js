/**
 * New articles by email, through Resend (https://resend.com/docs).
 *
 * A reader leaves an address (subscribe), gets a letter with a link, opens it and presses the button (confirm). Only then
 * the address goes to the contacts in Resend. Once a day the Worker looks for an article that has not been sent yet and
 * sends it to those who read in its language (announce).
 *
 * The site itself stores nothing. The link carries the address encrypted; the contacts, the languages they chose (topics
 * in Resend) and the letters already sent (broadcasts, each named by the address of its article) are kept by Resend.
 * The words and the newest articles come from /newsletter.json, which Jekyll writes. The key is the secret
 * RESEND_API_KEY of the Worker, with full access; without it nobody can subscribe and nothing is sent.
 */
const FROM = 'Models of Mind <letters@modelsofmind.com>';
const DAY = 86400000;
const WEEK = 7; // days: how long a link works, and how old an article may be to be sent

// Subscribers are found by these names: with another name Resend would start an empty list
const LIST = 'Models of Mind';
const topicOf = (lang) => `Models of Mind (${lang})`;

async function resend(env, method, path, body, once) {
  const headers = { Authorization: `Bearer ${env.RESEND_API_KEY}`, 'Content-Type': 'application/json', 'User-Agent': 'modelsofmind.com' };
  if (once) headers['Idempotency-Key'] = once;
  const answer = await fetch(`https://api.resend.com/${path}`, { method, headers, body: body && JSON.stringify(body) });
  const result = await answer.json().catch(() => ({}));
  // the path may hold a reader's address, which has no place in the logs
  if (!answer.ok) throw Object.assign(new Error(`${method} ${path.split(/[/?]/)[0]}: ${answer.status} ${result.message ?? ''}`), { status: answer.status });
  return result;
}

/** The id of a segment or a topic by its name; `made` describes the one to make if there is none */
async function idOf(env, kind, name, made) {
  const { data } = await resend(env, 'GET', `${kind}?limit=100`);
  return data.find((one) => one.name === name)?.id ?? (made && (await resend(env, 'POST', kind, { name, ...made })).id);
}

const edition = async (env) => (await env.ASSETS.fetch('https://modelsofmind.com/newsletter.json')).json();

// ------------------------------------------------------------------------------------------------ the link in the letter

const bytes = (text) => new TextEncoder().encode(text);
const sha = async (text) => new Uint8Array(await crypto.subtle.digest('SHA-256', bytes(text)));
const keyOf = async (env) => crypto.subtle.importKey('raw', await sha(`link ${env.RESEND_API_KEY}`), 'AES-GCM', false, ['encrypt', 'decrypt']);

/** The same data always gives the same token: subscribe() relies on it */
async function seal(env, data) {
  const plain = JSON.stringify(data);
  const iv = (await sha(`iv ${env.RESEND_API_KEY} ${plain}`)).slice(0, 12);
  const sealed = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await keyOf(env), bytes(plain)));
  return btoa(String.fromCharCode(...iv, ...sealed)).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
}

/** The data of a token, or null if it was not made here */
async function unseal(env, token) {
  try {
    const all = Uint8Array.from(atob(token.replaceAll('-', '+').replaceAll('_', '/')), (c) => c.charCodeAt(0));
    const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: all.slice(0, 12) }, await keyOf(env), all.slice(12));
    return JSON.parse(new TextDecoder().decode(plain));
  } catch {
    return null;
  }
}

// ----------------------------------------------------------------------------------------------------------- the letters

const sentence = (text) => (/[.?!…]$/.test(text) ? text : `${text}.`);
const escape = (text) => text.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

/** A letter as HTML and as plain text: a picture, a heading, paragraphs, a button and a small line at the end */
function compose({ lang, image, title, paragraphs, button, link, end, leave }) {
  const [href, name] = [escape(link), escape(title)];
  return {
    html: `<!doctype html><html lang="${lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>${name}</title></head>
<body style="margin:0;padding:24px 16px;background:#fbf9f4;color:#1d2430;font:16px/1.6 -apple-system,'Segoe UI',Roboto,Arial,sans-serif">
<div style="max-width:560px;margin:0 auto">
<p style="margin:0 0 24px;font-size:14px;color:#5b6472">Models of Mind</p>
${image ? `<a href="${href}"><img src="${escape(image)}" alt="" width="560" style="display:block;width:100%;height:auto;margin:0 0 24px;border-radius:10px"></a>` : ''}
<h1 style="margin:0 0 12px;font-size:24px;line-height:1.3;font-weight:600">${name}</h1>
${paragraphs.map((text) => `<p style="margin:0 0 16px">${escape(text)}</p>`).join('\n')}
<p style="margin:24px 0 32px"><a href="${href}" style="display:inline-block;padding:10px 24px;border-radius:999px;background:#b71c1c;color:#ffffff;text-decoration:none">${escape(button)}</a></p>
<p style="margin:0;padding-top:16px;border-top:1px solid #dedbd3;font-size:13px;color:#5b6472">${escape(end)}${leave ? ` <a href="${leave.link}" style="color:#5b6472">${escape(leave.name)}</a>` : ''}</p>
</div></body></html>`,
    text: [title, ...paragraphs, `${button}: ${link}`, end, ...(leave ? [`${leave.name}: ${leave.link}`] : [])].join('\n\n'),
  };
}

// --------------------------------------------------------------------------------------------------- the forms, the letter

/** Sends the letter with the link. The answer is the same for an address that is already subscribed. */
export async function subscribe(env, site, { email, lang }) {
  if (!env.RESEND_API_KEY) return 503;
  const { reply, languages } = await edition(env);
  if (!Object.hasOwn(languages, lang)) lang = 'en';
  email = email.toLowerCase();
  const { page, words } = languages[lang];
  const token = await seal(env, [email, lang, Math.floor(Date.now() / DAY)]);
  const { subject, ask, ignore } = words.letter;
  const letter = compose({ lang, title: words.title, paragraphs: [ask], button: words.confirm, link: `${site}${page}#confirm=${token}`, end: ignore });
  // One letter a day to one address, however often it is typed in: on a repeated key Resend sends nothing and answers
  // as the first time, or with 409 if the first letter is still on its way or its words have changed since
  await resend(env, 'POST', 'emails', { from: FROM, to: email, reply_to: reply, subject, ...letter }, `confirm/${token.slice(0, 64)}`)
    .catch((e) => { if (e.status !== 409) throw e; });
  return 204;
}

/** The button on the page that the link opens. Programs that check the links in letters open pages but press nothing. */
export async function confirm(env, token) {
  if (!env.RESEND_API_KEY) return 503;
  const [email, lang, day] = (await unseal(env, token)) ?? [];
  if (!email || Date.now() / DAY - day > WEEK + 1) return 410;
  const segment = await idOf(env, 'segments', LIST, {});
  const topic = await idOf(env, 'topics', topicOf(lang), { default_subscription: 'opt_out', visibility: 'private' });
  const chosen = [{ id: topic, subscription: 'opt_in' }];
  const contact = `contacts/${encodeURIComponent(email)}`;
  const known = await resend(env, 'GET', contact).catch((e) => { if (e.status !== 404) throw e; });
  if (!known) {
    await resend(env, 'POST', 'contacts', { email, unsubscribed: false, segments: [{ id: segment }], topics: chosen });
    return 204;
  }
  // Someone who comes back after unsubscribing, or adds a second language
  await resend(env, 'POST', `${contact}/segments/${segment}`).catch((e) => { if (e.status !== 409) throw e; });
  await resend(env, 'PATCH', `${contact}/topics`, chosen);
  await resend(env, 'PATCH', contact, { unsubscribed: false });
  return 204;
}

/**
 * Sends one article in each language, the oldest of the last week that has not been sent, so three articles of one day
 * come on three days. Returns what went wrong, a line for each language.
 */
export async function announce(env) {
  if (!env.RESEND_API_KEY) return [];
  const segment = await idOf(env, 'segments', LIST);
  if (!segment) return []; // nobody has subscribed yet
  const { reply, languages } = await edition(env);
  const sent = new Set((await resend(env, 'GET', 'broadcasts?limit=100')).data.map((one) => one.name));
  const failures = [];
  for (const [lang, { words, posts }] of Object.entries(languages)) {
    const post = posts.findLast((one) => Date.now() - Date.parse(one.date) < WEEK * DAY && !sent.has(one.url));
    if (!post) continue;
    try {
      const topic = await idOf(env, 'topics', topicOf(lang));
      if (!topic) continue;
      const { read, why, leave } = words.letter;
      const letter = compose({ lang, image: post.image, title: post.title, paragraphs: [sentence(post.description)], button: read, link: post.url, end: why, leave: { name: leave, link: '{{{RESEND_UNSUBSCRIBE_URL}}}' } });
      await resend(env, 'POST', 'broadcasts', { name: post.url, segment_id: segment, topic_id: topic, from: FROM, reply_to: reply, subject: post.title, ...letter, send: true });
    } catch (e) {
      failures.push(`${post.url}\n${e.message}`);
    }
  }
  return failures;
}
