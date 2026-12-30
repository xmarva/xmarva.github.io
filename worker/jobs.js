/**
 * Takes the form under a job at /api/apply and sends it to Eva as a letter with the CV. Nothing is stored.
 * Turnstile, the captcha of Cloudflare, is asked about every application. Its key is the secret TURNSTILE_SECRET of the Worker.
 */
const MAX = { name: 120, email: 200, country: 80, salary: 80, link: 300, answer: 4000 };
const MOST = 5 * 1024 * 1024;

/** The kind of a CV by its first bytes: the name of a file can say anything. */
const KINDS = [
  { start: [0x25, 0x50, 0x44, 0x46], end: 'pdf', type: 'application/pdf' },
  { start: [0x50, 0x4b, 0x03, 0x04], end: 'docx', type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' },
  { start: [0xd0, 0xcf, 0x11, 0xe0], end: 'doc', type: 'application/msword' },
];

/** What a person has written, checked. Null if something is missing or too long. */
function read(form) {
  const text = (key) => { const x = form.get(key); return typeof x === 'string' ? x.trim() : ''; };
  const x = { job: text('job'), answer: text('answer'), ...Object.fromEntries(['name', 'email', 'country', 'salary', 'link'].map((key) => [key, text(key).replace(/\s+/g, ' ')])) };
  if (!/^[a-z0-9-]{1,60}$/.test(x.job) || !x.name || !x.country || !x.answer || !/^[^\s@<>,;"]+@[^\s@<>,;"]+\.[^\s@<>,;".]+$/.test(x.email)) return null;
  return Object.entries(MAX).some(([key, most]) => x[key].length > most) ? null : x;
}

async function person(token, request, env) {
  if (!env.TURNSTILE_SECRET) throw new Error('TURNSTILE_SECRET is missing');
  const body = JSON.stringify({ secret: env.TURNSTILE_SECRET, response: token, remoteip: request.headers.get('CF-Connecting-IP') ?? undefined });
  const r = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
  return (await r.json()).success === true;
}

export async function apply(request, env) {
  const url = new URL(request.url), answer = (status) => new Response(null, { status, headers: { 'Cache-Control': 'no-store' } });
  if (request.method !== 'POST') return new Response('Method not allowed', { status: 405, headers: { Allow: 'POST' } });
  if (request.headers.get('Origin') !== url.origin) return answer(403);
  if (!(Number(request.headers.get('Content-Length')) <= MOST + 60000)) return answer(413);
  const { success } = await env.LIMIT.limit({ key: request.headers.get('CF-Connecting-IP') ?? 'unknown' });
  if (!success) return answer(429);

  let form;
  try { form = await request.formData(); } catch { return answer(400); }
  // People do not see the field `fold`, only programs fill it. They are told that all is well
  if (form.get('fold')) return answer(204);
  const x = read(form), file = form.get('cv'), token = form.get('cf-turnstile-response');
  if (!x || !file || typeof file === 'string' || !file.size || typeof token !== 'string' || !token) return answer(400);
  if (file.size > MOST) return answer(413);
  const content = await file.arrayBuffer(), first = new Uint8Array(content, 0, Math.min(4, content.byteLength));
  const kind = KINDS.find(({ start }) => start.every((byte, i) => first[i] === byte));
  if (!kind) return answer(415);

  try {
    if (!(await person(token, request, env))) return answer(403);
    if (!(await env.ASSETS.fetch(new Request(`${url.origin}/jobs/${x.job}/`))).ok) return answer(400);
    const job = x.job.replaceAll('-', ' ');
    await env.LETTERS.send({
      from: { email: 'form@modelsofmind.com', name: 'Models of Mind' }, to: env.MAILBOX, replyTo: { email: x.email, name: x.name },
      subject: `Отклик, ${job}: ${x.name}`,
      text: [`Вакансия: ${job}`, `Имя: ${x.name}`, `Почта: ${x.email}`, `Страна: ${x.country}`, x.salary && `Ожидания по зарплате: ${x.salary}`, x.link && `Ссылка: ${x.link}`, '\n' + x.answer].filter(Boolean).join('\n'),
      attachments: [{ content, filename: `CV ${x.name.replace(/[^\p{L}\p{N} .-]/gu, '')}.${kind.end}`, type: kind.type, disposition: 'attachment' }],
    });
    return answer(204);
  } catch (e) {
    console.error('The application was not sent:', e.code ?? e.message);
    return answer(502);
  }
}
