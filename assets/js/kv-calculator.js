/*
  The page of /tools/kv-cache-calculator/ (_includes/kv_calculator.liquid). Counting is in kv-math.js.
  Everything is counted at once, there is no button: a model from the list is ready in the page, any other is read from
  Hugging Face. The settings live in the address, so a calculation can be sent as a link.
*/
(function () {
  "use strict";

  const root = document.getElementById("kv");
  if (!root) return;
  const KV = window.KV;
  const data = JSON.parse(document.getElementById("kv-data").textContent);
  const words = data.words;
  const locale = data.lang;
  const $ = (selector) => root.querySelector(selector);
  const HUB = "https://huggingface.co/";
  const GB = 1e9;
  const CONTEXTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
  const CHATS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024];
  // Whole names of classes, so that PurgeCSS finds them here and leaves their styles alone
  const LOOK = { full: "kv-full", window: "kv-window", packed: "kv-packed", state: "kv-state", none: "kv-none" };
  const KEYS = { weights: "kv-key-weights", cache: "kv-key-cache", free: "kv-key-free", spare: "kv-key-spare" };
  const known = new Map();
  data.models.forEach((m) => {
    m.spec.order = Array.from(m.spec.order, (c) => parseInt(c, 36));
    known.set(m.id.toLowerCase(), m);
  });

  const start = { context: 8192, chats: 1, weights: "file", bits: 2, card: "4090", own: 0 };
  const state = Object.assign({ model: null }, start);
  let asked = 0; // only the last question to Hugging Face may answer

  // Words and numbers

  function number(n, digits) {
    const text = n.toLocaleString(locale, { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 });
    return locale === "es" ? text.replace(/\./g, "\u00a0") : text; // 32 768, as in the text of the page
  }

  function bytes(n) {
    if (n >= 999.5 * GB) return number(n / 1e12, 2) + "\u00a0" + words.units[3];
    if (n >= 0.95 * GB) return number(n / GB, n >= 99.95 * GB ? 0 : 1) + "\u00a0" + words.units[2];
    if (n >= 0.95e6) return number(n / 1e6, n >= 99.95e6 ? 0 : 1) + "\u00a0" + words.units[1];
    return number(n / 1e3, n >= 99.95e3 ? 0 : 1) + "\u00a0" + words.units[0];
  }

  // The form of a word after a number: [one, many] in English and Spanish, [one, few, many] in Russian
  function plural(n, forms) {
    if (forms.length === 2) return forms[n === 1 ? 0 : 1];
    const tens = n % 100;
    if (tens > 10 && tens < 15) return forms[2];
    return n % 10 === 1 ? forms[0] : n % 10 > 1 && n % 10 < 5 ? forms[1] : forms[2];
  }

  // "{n}" is replaced by the value, "{n tokens}" by the number with the right form of the word
  function fill(text, values) {
    return text.replace(/\{(\w+)(?: (\w+))?\}/g, (_, name, form) => {
      const value = values[name];
      if (form) return number(value) + "\u00a0" + plural(value, words.forms[form]);
      return typeof value === "number" ? number(value) : value;
    });
  }

  function element(name, className, text) {
    const node = document.createElement(name);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // The settings

  function limit() {
    return (state.model && state.model.spec.max) || 1048576;
  }

  function weightsOf(model, key) {
    if (key === "file" && model.file) return model.file;
    return model.params ? (model.params * KV.bits[key === "file" ? "b16" : key]) / 8 : 0;
  }

  // The published weights and the ways of packing them that make them smaller
  function packings(model) {
    if (!model.params) return [];
    const now = model.file ? (model.file * 8) / model.params : 17;
    return Object.keys(KV.bits).filter((key) => KV.bits[key] < now * 0.93);
  }

  function cards() {
    const own = state.own
      ? [
          {
            id: "own",
            name: number(state.own) + "\u00a0" + words.gb,
            one: fill(words.own_one, { n: state.own }),
            gb: state.own,
            mib: state.own * 1024,
          },
        ]
      : [];
    return KV.cards.concat(own);
  }

  function room(card, n) {
    return (n || 1) * card.mib * 1048576 * KV.usable;
  }

  function steps() {
    const top = limit();
    const list = CONTEXTS.filter((c) => c < top);
    return list.concat(top);
  }

  function nearest(list, value) {
    let best = 0;
    list.forEach((v, i) => {
      if (Math.abs(Math.log(v / value)) < Math.abs(Math.log(list[best] / value))) best = i;
    });
    return best;
  }

  function setControls() {
    const contexts = steps();
    $("#kv-context").value = number(state.context);
    $("#kv-context-unit").textContent = plural(state.context, words.forms.tokens);
    const range = $("#kv-context-range");
    range.max = contexts.length - 1;
    range.value = nearest(contexts, state.context);
    range.setAttribute("aria-valuetext", fill("{n tokens}", { n: state.context }));
    $("#kv-chats").value = number(state.chats);
    const chats = $("#kv-chats-range");
    chats.max = CHATS.length - 1;
    chats.value = nearest(CHATS, state.chats);
    chats.setAttribute("aria-valuetext", number(state.chats));
    [range, chats].forEach((r) => r.style.setProperty("--done", (100 * r.value) / r.max + "%"));
    $("#kv-bits").value = String(state.bits);

    const select = $("#kv-weights");
    const model = state.model;
    const keys = (model.file ? ["file"] : []).concat(packings(model));
    if (!keys.includes(state.weights)) state.weights = keys[0] || "file";
    select.disabled = !keys.length;
    select.replaceChildren(
      ...keys.map((key) => {
        const option = element("option", "", bytes(weightsOf(model, key)) + " · " + (key === "file" ? words.published : words.bits[key]));
        option.value = key;
        return option;
      })
    );
    select.value = state.weights;
  }

  function address() {
    const query = new URLSearchParams();
    query.set("model", state.model.id);
    if (state.context !== start.context) query.set("context", state.context);
    if (state.chats !== 1) query.set("chats", state.chats);
    if (state.weights !== "file") query.set("weights", state.weights);
    if (state.bits !== 2) query.set("cache", state.bits * 8);
    if (state.card !== start.card) query.set("card", state.card === "own" ? state.own + "gb" : state.card);
    return "?" + query.toString().replace(/%2F/g, "/");
  }

  // Counting

  function count() {
    const model = state.model;
    const one = KV.cache(model.spec, state.context, state.bits);
    const weights = weightsOf(model, state.weights);
    return { one: one, cache: one * state.chats, weights: weights, total: weights + one * state.chats };
  }

  function onCard(sum, card) {
    const needed = KV.cardsNeeded(sum.total, card.mib);
    const left = room(card, needed) - sum.weights;
    return {
      needed: needed,
      chats: Math.floor(left / sum.one),
      long: KV.longest(state.model.spec, left / state.chats, state.bits, limit()),
    };
  }

  // What would put the model on one card, the least painful first
  function remedies(card) {
    const model = state.model;
    const space = room(card);
    const cacheAt = (bits) => KV.cache(model.spec, state.context, bits) * state.chats;
    const now = weightsOf(model, state.weights);
    const list = [];
    const smaller = packings(model).filter((key) => weightsOf(model, key) < now);
    const packing = smaller.find((key) => weightsOf(model, key) + cacheAt(state.bits) <= space);
    if (packing) list.push([fill(words.help_weights, { q: words.bits[packing] }), { weights: packing }]);
    if (state.bits > 1 && now + cacheAt(1) <= space) list.push([fill(words.help_cache, { b: 8 }), { bits: 1 }]);
    if (now + cacheAt(state.bits) > space && space > now) {
      const chats = Math.floor((space - now) / KV.cache(model.spec, state.context, state.bits));
      if (chats >= 1) list.push([fill(words.help_chats, { n: chats }), { chats: chats }]);
      const long = KV.longest(model.spec, (space - now) / state.chats, state.bits, limit());
      const neat = long > 2048 ? long - (long % 1024) : 0;
      if (neat && neat < state.context) list.push([fill(words.help_context, { n: neat }), { context: neat }]);
    }
    if (!list.length && smaller.includes("q4") && weightsOf(model, "q4") + cacheAt(1) <= space)
      list.push([words.help_both, { weights: "q4", bits: 1 }]);
    return list.slice(0, 3);
  }

  // Drawing

  function drawAnswer(sum, card, on) {
    const model = state.model;
    const verdict = $(".kv-verdict");
    if (!sum.weights) verdict.textContent = fill(words.only_cache, { cache: bytes(sum.cache) });
    else
      verdict.textContent = fill(on.needed === 1 ? words.fits : words.lacks, {
        total: bytes(sum.total),
        n: on.needed,
        card: (on.needed === 1 && card.one) || card.name,
      });

    let text = sum.weights ? fill(words.parts, { weights: bytes(sum.weights), cache: bytes(sum.cache) }) : words.no_weights;
    if (on.needed === 1 && sum.weights) {
      const whole = state.context >= limit();
      const line = whole ? (on.chats > 1 ? words.room_full : words.room_only) : on.chats > 1 ? words.room : words.room_one;
      const longest = KV.longest(model.spec, room(card) - sum.weights, state.bits, limit());
      text += " " + fill(line, { n: on.chats, long: longest });
    }
    $(".kv-parts").textContent = text;

    const help = $(".kv-help");
    help.replaceChildren();
    if (on.needed > 1) {
      let list = remedies(card);
      let begin = words.help + " ";
      if (!list.length && packings(model).includes("q4") && state.weights !== "q4") {
        const packed = KV.cardsNeeded(weightsOf(model, "q4") + sum.cache, card.mib);
        if (packed < on.needed) {
          list = [[fill(words.help_fewer, { n: packed }), { weights: "q4" }]];
          begin = words.fewer;
        }
      }
      if (!list.length) help.textContent = words.hopeless;
      else {
        help.append(begin);
        list.forEach(([label, change], i) => {
          if (i) help.append(words.or);
          const button = element("button", "", label);
          button.type = "button";
          button.addEventListener("click", () => {
            Object.assign(state, change);
            changed();
            $(".kv-verdict").focus({ preventScroll: true });
          });
          help.append(button);
        });
        help.append(".");
      }
    }
  }

  // The cards stand in a row like vessels: the weights are poured first, then the conversations one after another
  function drawStrip(sum, card, on) {
    const strip = $(".kv-strip");
    const size = card.mib * 1048576;
    const usable = size * KV.usable;
    const shown = Math.min(on.needed, 8);
    const pieces = [];
    for (let i = 0; i < shown; i += 1) {
      const box = element("div", "kv-vessel");
      const from = i * usable;
      const put = (kind, a, b) => {
        const left = Math.max(a, from) - from;
        const right = Math.min(b, from + usable) - from;
        if (right <= left) return null;
        const part = element("i", kind);
        part.style.left = (100 * left) / size + "%";
        part.style.width = (100 * (right - left)) / size + "%";
        box.append(part);
        return part;
      };
      put("kv-weights", 0, sum.weights);
      const cache = put("kv-cache", sum.weights, sum.total);
      const free = put("kv-free", sum.total, sum.total + size * shown);
      // Separate conversations are seen while there is room for the lines between them
      const cell = (strip.clientWidth / shown) * (sum.one / size);
      if (cell > 5) {
        [cache, free].forEach((part, n) => {
          if (!part) return;
          const begin = n ? sum.total : sum.weights;
          const shift = Math.max(begin, from) - begin;
          part.style.setProperty("--cell", (100 * sum.one) / (parseFloat(part.style.width) * 0.01 * size) + "%");
          part.classList.add("kv-cells");
          part.style.setProperty("--shift", -((shift % sum.one) / size) * (strip.clientWidth / shown) + "px");
        });
      }
      const spare = element("i", "kv-spare");
      spare.style.left = 100 * KV.usable + "%";
      box.append(spare);
      pieces.push(box);
    }
    if (on.needed > shown) pieces.push(element("span", "kv-more", "+" + number(on.needed - shown)));
    strip.replaceChildren(...pieces);
    strip.classList.toggle("kv-can-add", on.needed === 1 && on.chats > state.chats);
    strip.title = on.needed === 1 && on.chats > state.chats ? words.strip_hint : "";

    const total = size * on.needed;
    const rows = [
      ["weights", sum.weights],
      ["cache", sum.cache],
      ["free", Math.max(0, total * KV.usable - sum.total)],
      ["spare", total * (1 - KV.usable)],
    ];
    $(".kv-legend").replaceChildren(
      ...rows
        .filter((row) => row[1])
        .map((row) => {
          const item = element("li", KEYS[row[0]]);
          item.append(element("span", "", words.strip[row[0]] + " "), element("b", "", bytes(row[1])));
          return item;
        })
    );
  }

  function drawLayers(sum) {
    const model = state.model.spec;
    const kept = model.kinds.map((kind) => KV.layer(kind, state.context, state.bits));
    const most = Math.max(...kept) || 1;
    const ticks = $(".kv-ticks");
    if (ticks.childElementCount !== model.order.length) ticks.replaceChildren(...model.order.map(() => element("i")));
    model.order.forEach((k, i) => {
      const tick = ticks.children[i];
      tick.className = LOOK[model.kinds[k].type];
      tick.style.height = Math.max(kept[k] ? 4 : 2, (100 * kept[k]) / most) + "%";
    });

    const amount = KV.count(model);
    const byType = [];
    model.kinds.forEach((kind, i) => {
      const same = byType.find((t) => t.type === kind.type);
      if (same) same.n += amount[i];
      else byType.push({ type: kind.type, n: amount[i], w: kind.span });
    });
    const order = ["full", "window", "packed", "state", "none"];
    byType.sort((a, b) => order.indexOf(a.type) - order.indexOf(b.type));
    let text;
    if (byType.length === 1 && byType[0].type === "full") text = fill(words.layers_all, { n: model.layers });
    else text = fill(words.layers, { n: model.layers }) + byType.map((t) => fill(words.kinds[t.type], t)).join(", ") + ".";
    const next = KV.cache(model, state.context + 1, state.bits) - KV.cache(model, state.context, state.bits);
    if (next > 0) text += " " + fill(words.per_token, { b: bytes(next) });
    if (sum.weights && KV.cache(model, limit(), state.bits) * state.chats > sum.weights) {
      const even = KV.longest(model, sum.weights / state.chats, state.bits, limit());
      text += " " + fill(words.overtakes, { n: even > 9999 ? Math.round(even / 1000) * 1000 : even });
    }
    $(".kv-layers figcaption").textContent = text;
    ticks.setAttribute("aria-label", words.layers_label + ". " + text);
  }

  function drawCards(sum) {
    const body = $(".kv-cards tbody");
    const list = cards();
    const own = body.querySelector(".kv-own");
    const rows = list.filter((card) => card.id !== "own").map((card) => cardRow(sum, card));
    if (own) {
      own.before(...rows);
      body.querySelectorAll("tr:not(.kv-own)").forEach((row) => {
        if (!rows.includes(row)) row.remove();
      });
    } else body.replaceChildren(...rows, ownRow());
    fillRow(
      body.querySelector(".kv-own"),
      sum,
      list.find((card) => card.id === "own")
    );
  }

  function cardRow(sum, card) {
    const row = element("tr");
    const name = element("th");
    name.scope = "row";
    const label = element("label");
    const radio = element("input");
    radio.type = "radio";
    radio.name = "kv-card";
    radio.value = card.id;
    label.append(radio, element("span", "", card.name), element("small", "", number(card.gb) + "\u00a0" + words.gb));
    name.append(label);
    row.append(name);
    for (let i = 0; i < 4; i += 1) row.append(element("td", i ? "" : "kv-col-bar"));
    fillRow(row, sum, card);
    return row;
  }

  function ownRow() {
    const row = element("tr", "kv-own");
    const name = element("th");
    name.scope = "row";
    const label = element("label");
    const radio = element("input");
    radio.type = "radio";
    radio.name = "kv-card";
    radio.value = "own";
    const field = element("input");
    field.type = "text";
    field.inputMode = "numeric";
    field.id = "kv-own";
    field.placeholder = "64";
    field.setAttribute("aria-label", words.own + ", " + words.gb);
    if (state.own) field.value = state.own;
    const use = () => {
      const gb = Math.min(100000, parseInt(field.value.replace(/\D/g, ""), 10) || 0);
      state.own = gb;
      state.card = gb ? "own" : start.card;
      draw();
      remember();
    };
    field.addEventListener("input", use);
    const size = element("small");
    size.append(field, "\u00a0" + words.gb);
    label.append(radio, element("span", "", words.own), size);
    name.append(label);
    row.append(name);
    for (let i = 0; i < 4; i += 1) row.append(element("td", i ? "" : "kv-col-bar"));
    return row;
  }

  function fillRow(row, sum, card) {
    const radio = row.querySelector("input[type=radio]");
    const cells = row.querySelectorAll("td");
    radio.checked = Boolean(card) && state.card === card.id;
    row.classList.toggle("is-chosen", radio.checked);
    cells.forEach((cell) => cell.replaceChildren());
    if (!card || !sum.weights) return;
    const on = onCard(sum, card);
    const size = card.mib * 1048576;
    const fits = on.needed === 1;
    row.classList.toggle("is-short", !fits);
    const bar = element("div", "kv-bar");
    const weights = element("i", "kv-weights");
    const cache = element("i", "kv-cache");
    const w = Math.min(100, (100 * sum.weights) / size);
    weights.style.width = w + "%";
    cache.style.left = w + "%";
    cache.style.width = Math.min(100 - w, (100 * sum.cache) / size) + "%";
    bar.append(weights, cache);
    cells[0].append(bar);
    cells[1].textContent = fits ? number((100 * sum.total) / size) + (locale === "es" ? "%" : "\u00a0%") : fill(words.cards_needed, { n: on.needed });
    // a phone has no room for the column of percents, and there the number of cards stands here
    if (fits) cells[2].textContent = number(on.chats);
    else cells[2].append(element("span", "kv-on-phone", cells[1].textContent));
    cells[3].textContent = fits ? number(on.long) : "";
  }

  function draw() {
    const sum = count();
    const card = cards().find((c) => c.id === state.card) || cards()[3];
    const on = onCard(sum, card);
    drawAnswer(sum, card, on);
    drawStrip(sum, card, on);
    drawLayers(sum);
    drawCards(sum);
  }

  function remember() {
    try {
      history.replaceState(history.state, "", address() + location.hash);
    } catch (error) {
      // Safari allows a hundred changes of the address in half a minute; the picture is right without it
    }
  }

  function changed() {
    state.context = Math.min(limit(), Math.max(1, Math.round(state.context)));
    state.chats = Math.min(100000, Math.max(1, Math.round(state.chats)));
    setControls();
    draw();
    remember();
  }

  // Reading a model from Hugging Face

  function repository(text) {
    const id = text
      .trim()
      .replace(/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\//i, "")
      .replace(/^models\//, "")
      .split(/[?#]/)[0]
      .split("/")
      .slice(0, 2)
      .join("/");
    return /^[\w.-]+(\/[\w.-]+)?$/.test(id) ? id : "";
  }

  async function json(url) {
    let response;
    try {
      response = await fetch(url);
    } catch (error) {
      throw new Error("offline");
    }
    if (response.status === 401 || response.status === 403) throw new Error("gated");
    if (response.status === 404) throw new Error("missing");
    if (!response.ok) throw new Error("offline");
    // Some configs carry Infinity or NaN, which Python writes and JSON forbids
    return JSON.parse((await response.text()).replace(/([:[,]\s*)(-?Infinity|NaN)\b/g, "$1null"));
  }

  const config = (id) => json(HUB + id + "/resolve/main/config.json");

  function baseOf(info) {
    const card = info && info.cardData && info.cardData.base_model;
    if (card) return Array.isArray(card) ? card[0] : card;
    const tag = ((info && info.tags) || []).find((t) => /^base_model:[^:]+\/[^:]+$/.test(t));
    return tag ? tag.slice("base_model:".length) : "";
  }

  // A closed repository usually has an open copy by Unsloth, and a quantized one names the model it was made of
  async function read(id) {
    const info = await json(HUB + "api/models/" + id).catch((error) => {
      if (error.message === "offline") throw error;
      return null;
    });
    const base = baseOf(info);
    const gguf = (info && info.gguf) || {};
    const packed = Boolean(gguf.total) || ((info && info.tags) || []).some((t) => /^base_model:quantized:/.test(t));
    const copy = (name) => (name && !/^unsloth\//.test(name) ? "unsloth/" + name.split("/").pop() : "");
    const tries = (
      packed
        ? [[id], [base, "from_base"], [copy(base), "from_base"]]
        : [[id], [copy(id), "from_copy"], [base, "from_parent"], [copy(base), "from_parent"]]
    ).filter((attempt) => attempt[0]);
    let failure = null;
    for (const [name, note] of tries) {
      try {
        const raw = await config(name);
        const spec = KV.read(raw);
        if (!spec) {
          failure = failure || new Error("strange");
          continue;
        }
        const tensors = (info && info.safetensors) || {};
        const old = tensors.total || gguf.total ? 0 : await oldWeights(id);
        const wide = /32/.test(textType(raw)) ? 4 : 2;
        return {
          id: id,
          params: tensors.total || gguf.total || old / wide,
          file: tensors.totalFileSize || (tensors.total ? tensors.total * 2 : old),
          packed: Boolean(gguf.total && !tensors.total),
          spec: spec,
          note: note ? fill(words[note], { id: name }) : "",
        };
      } catch (error) {
        if (error.message === "offline") throw error;
        if (!failure || error.message === "gated") failure = error;
      }
    }
    // Hugging Face answers "unauthorized" about a repository that doesn't exist, too
    throw failure && !(failure.message === "gated" && !info) ? failure : new Error("missing");
  }

  // Older repositories keep the weights in pytorch_model.bin, whose size is only in the list of files
  async function oldWeights(id) {
    const info = await json(HUB + "api/models/" + id + "?blobs=true").catch(() => null);
    const files = ((info && info.siblings) || []).filter((f) => /^pytorch_model[^/]*\.bin$/.test(f.rfilename));
    return files.reduce((sum, f) => sum + (f.size || 0), 0);
  }

  function textType(raw) {
    const text = raw.text_config || raw;
    return String(text.torch_dtype || text.dtype || raw.torch_dtype || raw.dtype || "");
  }

  function note(text, wrong) {
    const node = $(".kv-note");
    node.textContent = text;
    node.classList.toggle("is-wrong", Boolean(wrong));
  }

  function use(model) {
    const first = !state.model;
    state.model = model;
    if (model.packed && (state.weights === "file" || !first)) state.weights = "q4";
    else if (!first) state.weights = "file";
    $("#kv-model").value = model.id;
    $("#kv-model").removeAttribute("aria-invalid");
    root.classList.remove("is-reading", "is-empty");
    root.querySelectorAll(".kv-try button").forEach((b) => b.classList.toggle("is-chosen", b.dataset.model === model.id));
    changed();
    note([model.note, model.spec.checked ? "" : fill(words.unchecked, { type: model.spec.type })].filter(Boolean).join(" "));
  }

  function fail(id, reason) {
    root.classList.remove("is-reading");
    $("#kv-model").setAttribute("aria-invalid", "true");
    const known = { gated: 1, missing: 1, offline: 1, strange: 1 };
    const text = fill(words[known[reason] ? reason : "strange"], { id: id });
    root.classList.add("is-empty");
    $(".kv-verdict").textContent = text;
    $(".kv-parts").textContent = "";
    $(".kv-help").replaceChildren();
    note("");
  }

  async function choose(text) {
    const id = repository(text);
    close();
    asked += 1;
    const mine = asked;
    if (!id) return fail(text.trim(), "missing");
    const ready = known.get(id.toLowerCase());
    if (ready) return use(ready);
    root.classList.add("is-reading");
    note(fill(words.loading, { id: id }) + "…");
    try {
      const model = await read(id);
      known.set(id.toLowerCase(), model);
      if (mine === asked) use(model);
    } catch (error) {
      if (mine === asked) fail(id, error.message);
    }
    return undefined;
  }

  // Search as one types

  const field = $("#kv-model");
  const found = $("#kv-found");
  let typing = 0;
  let current = -1;

  function close() {
    clearTimeout(typing);
    found.hidden = true;
    current = -1;
    field.setAttribute("aria-expanded", "false");
    field.removeAttribute("aria-activedescendant");
  }

  function mark(at) {
    const items = found.children;
    if (!items.length) return;
    current = (at + items.length) % items.length;
    Array.from(items).forEach((item, i) => item.setAttribute("aria-selected", String(i === current)));
    field.setAttribute("aria-activedescendant", items[current].id);
    items[current].scrollIntoView({ block: "nearest" });
  }

  function offer(ids) {
    found.replaceChildren(
      ...ids.map((id, i) => {
        const item = element("li", "", id);
        item.id = "kv-found-" + i;
        item.setAttribute("role", "option");
        item.setAttribute("aria-selected", "false");
        return item;
      })
    );
    current = -1;
    found.hidden = !ids.length;
    field.setAttribute("aria-expanded", String(Boolean(ids.length)));
    field.removeAttribute("aria-activedescendant");
  }

  async function search(text) {
    const query = text.trim();
    const words = query
      .toLowerCase()
      .split(/[\s/_-]+/)
      .filter(Boolean);
    const near = data.models.filter((m) => words.every((w) => (m.id + " " + m.name).toLowerCase().includes(w))).map((m) => m.id);
    offer(near.slice(0, 8));
    if (query.length < 2) return;
    try {
      const list = await json(HUB + "api/models?limit=8&sort=downloads&filter=safetensors&search=" + encodeURIComponent(query));
      if (field.value !== text || document.activeElement !== field) return;
      const more = list.map((m) => m.id).filter((id) => !near.includes(id));
      offer(near.concat(more).slice(0, 8));
    } catch (error) {
      // without the search a full name still works
    }
  }

  field.addEventListener("input", () => {
    clearTimeout(typing);
    const text = field.value;
    typing = setTimeout(() => search(text), 220);
  });
  field.addEventListener("focus", () => field.select());
  field.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (found.hidden) return;
      event.preventDefault();
      mark(event.key === "ArrowDown" ? current + 1 : current < 0 ? -1 : current - 1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      choose(current >= 0 && !found.hidden ? found.children[current].textContent : field.value);
    } else if (event.key === "Escape") close();
  });
  field.addEventListener("blur", () => {
    close();
    if (!field.value.trim() && state.model) field.value = state.model.id;
  });
  field.addEventListener("change", () => {
    if (field.value.trim() && (!state.model || repository(field.value) !== state.model.id)) choose(field.value);
  });
  found.addEventListener("pointerdown", (event) => {
    event.preventDefault(); // the field keeps the focus until the choice is made
    const item = event.target.closest("li");
    if (item) {
      field.value = item.textContent;
      choose(item.textContent);
    }
  });

  // The other controls

  $(".kv-form").addEventListener("submit", (event) => event.preventDefault());
  $("#kv-context-range").addEventListener("input", (event) => {
    state.context = steps()[event.target.value];
    changed();
  });
  $("#kv-chats-range").addEventListener("input", (event) => {
    state.chats = CHATS[event.target.value];
    changed();
  });
  [
    ["#kv-context", "context"],
    ["#kv-chats", "chats"],
  ].forEach(([selector, name]) => {
    $(selector).addEventListener("change", (event) => {
      // "32k" and "1M" are how people write lengths of a context
      const typed = event.target.value.replace(/[\s\u00a0\u202f,.]/g, "").match(/^(\d+)([kк]|[mм])?/i);
      if (typed) state[name] = Number(typed[1]) * (!typed[2] ? 1 : /[kк]/i.test(typed[2]) ? 1024 : 1048576);
      changed();
    });
    $(selector).addEventListener("focus", (event) => event.target.select());
    $(selector).addEventListener("keydown", (event) => {
      if (event.key === "Enter") event.target.blur();
    });
  });
  $("#kv-weights").addEventListener("change", (event) => {
    state.weights = event.target.value;
    changed();
  });
  $("#kv-bits").addEventListener("change", (event) => {
    state.bits = Number(event.target.value);
    changed();
  });
  $(".kv-cards").addEventListener("change", (event) => {
    if (event.target.type !== "radio") return;
    if (event.target.value === "own" && !state.own) state.own = 64;
    state.card = event.target.value;
    if (state.card === "own") $("#kv-own").value = state.own;
    draw();
    remember();
    const chosen = root.querySelector('.kv-cards input[value="' + state.card + '"]');
    if (chosen && document.activeElement !== $("#kv-own")) chosen.focus({ preventScroll: true });
  });
  $(".kv-strip").addEventListener("click", (event) => {
    const box = $(".kv-vessel");
    if (!box || !$(".kv-strip").classList.contains("kv-can-add")) return;
    const sum = count();
    const card = cards().find((c) => c.id === state.card);
    const area = box.getBoundingClientRect();
    const at = ((event.clientX - area.left) / area.width) * card.mib * 1048576;
    if (at <= sum.weights) return;
    state.chats = Math.min(onCard(sum, card).chats, Math.max(1, Math.ceil((at - sum.weights) / sum.one)));
    changed();
  });
  $(".kv-copy").addEventListener("click", async (event) => {
    const link = location.origin + location.pathname + address();
    try {
      await navigator.clipboard.writeText(link);
      event.target.textContent = words.copied;
      setTimeout(() => {
        event.target.textContent = words.copy;
      }, 2000);
    } catch (error) {
      note(link);
    }
  });
  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-model]");
    if (!button) return;
    event.preventDefault();
    choose(button.dataset.model);
    if (!root.contains(button)) root.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });
  let width = root.clientWidth;
  window.addEventListener("resize", () => {
    if (state.model && root.clientWidth !== width) {
      width = root.clientWidth;
      draw();
    }
  });

  // The address of the page may carry a calculation

  $(".kv-verdict").tabIndex = -1;
  const query = new URLSearchParams(location.search);
  state.context = Number(query.get("context")) || start.context;
  state.chats = Number(query.get("chats")) || start.chats;
  if (query.get("weights") in KV.bits) state.weights = query.get("weights");
  if (["16", "8", "4"].includes(query.get("cache"))) state.bits = Number(query.get("cache")) / 8;
  const card = query.get("card") || "";
  if (/^\d+gb$/.test(card)) {
    state.own = parseInt(card, 10);
    state.card = "own";
  } else if (KV.cards.some((c) => c.id === card)) state.card = card;
  const wanted = repository(query.get("model") || "");
  if (wanted) field.value = wanted;
  const first = known.get((wanted || field.value).toLowerCase());
  if (first) {
    const clean = !location.search;
    use(first);
    if (clean) history.replaceState(history.state, "", location.pathname + location.hash);
  } else choose(wanted);
})();
