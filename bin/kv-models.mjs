// Reads the models of the table on /tools/kv-cache-calculator/ from Hugging Face and writes _data/kv_models.json.
// Run it by hand when a model is added to the list below: node bin/kv-models.mjs
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";

const KV = createRequire(import.meta.url)("../assets/js/kv-math.js");
const CONTEXT = 32768;

// repository, name, and for the bars of "one token": what the cache of the model consists of
const MODELS = [
  ["unsloth/Llama-3.2-3B-Instruct", "Llama 3.2 3B"],
  ["unsloth/Meta-Llama-3.1-8B-Instruct", "Llama 3.1 8B", "grouped-query attention, 32 layers", "запросы сгруппированы, 32 слоя", "consultas agrupadas, 32 capas"],
  ["Qwen/Qwen3-8B", "Qwen3 8B", "grouped-query attention, 36 layers", "запросы сгруппированы, 36 слоёв", "consultas agrupadas, 36 capas"],
  ["Qwen/Qwen3-14B", "Qwen3 14B"],
  ["openai/gpt-oss-20b", "gpt-oss 20B"],
  ["mistralai/Mistral-Small-3.2-24B-Instruct-2506", "Mistral Small 3.2 24B"],
  ["Qwen/Qwen3.8-27B", "Qwen3.8 27B", "linear attention, every fourth layer full", "линейное внимание, полное в каждом четвёртом слое", "atención lineal, completa en una de cada cuatro capas"],
  [
    "meta-models/Muse-Glimmer-1.5-30B",
    "Muse Glimmer 1.5 30B",
    "windows of 2,048 tokens and two key-value heads",
    "окна по 2 048 токенов и всего две головы ключей", "ventanas de 2048 tokens y solo dos cabezas de clave y valor",
  ],
  [
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "Nemotron 3 Nano 30B",
    "Mamba, full attention in 6 layers of 52",
    "Mamba, полное внимание в 6 слоях из 52", "Mamba, atención completa en 6 de 52 capas",
  ],
  ["google/gemma-4-31B-it", "Gemma 4 31B", "windows of 1,024 tokens, 10 full layers of 60", "окна по 1 024 токена, полных слоёв 10 из 60", "ventanas de 1024 tokens, memoria completa en 10 de 60 capas"],
  ["Qwen/Qwen3-32B", "Qwen3 32B"],
  ["Qwen/Qwen4-35B-A3B", "Qwen4 35B-A3B", "linear attention, two key-value heads", "линейное внимание, две головы ключей", "atención lineal, dos cabezas de clave y valor"],
  ["unsloth/Llama-3.3-70B-Instruct", "Llama 3.3 70B", "grouped-query attention, 80 layers", "запросы сгруппированы, 80 слоёв", "consultas agrupadas, 80 capas"],
  ["zai-org/GLM-4.5-Air", "GLM-4.5 Air"],
  ["openai/gpt-oss-120b", "gpt-oss 120B", "every other layer with a window of 128 tokens", "через слой окно в 128 токенов", "una capa sí y otra no con ventana de 128 tokens"],
  ["deepseek-ai/DeepSeek-V3.2", "DeepSeek V3.2", "latent attention and a search index", "латентное внимание и поисковый индекс", "atención latente y un índice de búsqueda"],
  [
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "DeepSeek V4.1 Flash",
    "compressed, and four layers write for all forty",
    "сжатая запись, четыре слоя ведут её за все сорок", "cuatro capas toman apuntes comprimidos para las cuarenta",
  ],
  ["zai-org/GLM-5.3", "GLM-5.3"],
  ["moonshotai/Kimi-K3.1-Pro", "Kimi K3.1 Pro"],
];

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  return JSON.parse((await response.text()).replace(/:\s*(-?Infinity|NaN)\b/g, ": null"));
}

function number(n, digits, lang) {
  const text = n.toLocaleString(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return lang === "es" ? text.replace(/\./g, "\u00a0") : text;
}

function gigabytes(bytes, lang) {
  const gb = bytes / 1e9;
  if (gb >= 1000) return `${number(gb / 1000, 2, lang)} ${lang === "ru" ? "ТБ" : "TB"}`;
  return `${number(gb, gb >= 100 ? 0 : 1, lang)} ${lang === "ru" ? "ГБ" : "GB"}`;
}

const rows = await Promise.all(
  MODELS.map(async ([id, name, en, ru, es]) => {
    const [config, info] = await Promise.all([
      json(`https://huggingface.co/${id}/resolve/main/config.json`),
      json(`https://huggingface.co/api/models/${id}`),
    ]);
    const spec = KV.read(config);
    if (!spec || !spec.checked) throw new Error(`${id}: the architecture isn't in the list of checked ones`);
    const params = info.safetensors.total;
    const file = info.safetensors.totalFileSize;
    const packed = (file * 8) / params < 7.9; // published in about four bits already
    const small = packed ? file : (params * KV.bits.q4) / 8;
    const cache = KV.cache(spec, Math.min(CONTEXT, spec.max || CONTEXT), 2);
    const token = (KV.cache(spec, 2e6, 2) - KV.cache(spec, 1e6, 2)) / 1e6;
    const card = KV.cards.find((c) => KV.cardsNeeded(small + cache, c.mib) === 1);
    const last = KV.cards[KV.cards.length - 1];
    const text = (lang) => ({
      params: number(params / 1e9, params < 1e11 ? 1 : 0, lang),
      file: gigabytes(file, lang),
      q4: packed ? "" : gigabytes(small, lang),
      cache: gigabytes(cache, lang),
      card: card ? card.name : `${KV.cardsNeeded(small + cache, last.mib)} × ${last.name}`,
      size: card ? `${card.gb} ${lang === "ru" ? "ГБ" : "GB"}` : "",
      token: `${number(token / 1000, token < 1e5 ? 1 : 0, lang)} ${lang === "ru" ? "КБ" : "KB"}`,
      why: { en, ru, es }[lang],
    });
    // The order of the layers as one string, a character for a layer
    return {
      id,
      name,
      params,
      file,
      token,
      spec: { ...spec, order: spec.order.map((k) => k.toString(36)).join("") },
      en: text("en"),
      ru: text("ru"),
      es: text("es"),
    };
  })
);
const heaviest = Math.max(...rows.filter((row) => row.en.why).map((row) => row.token));
rows.forEach((row) => {
  row.share = Number(((100 * row.token) / heaviest).toFixed(2));
});
writeFileSync(
  new URL("../_data/kv_models.json", import.meta.url),
  JSON.stringify({ read: new Date().toISOString().slice(0, 10), models: rows }, null, 1) + "\n"
);
rows.forEach((row) => console.log([row.name, row.ru.params, row.ru.file, row.ru.q4 || "-", row.ru.cache, row.ru.card, row.ru.token].join(" | ")));
