// The glossary: the search field and the order of the list on /glossary/, and the pictures to try on the pages of its
// terms (_includes/glossary/). Without JavaScript the list stands under its topics and the pictures stand still.
(function () {
  // ---- the list
  const tools = document.querySelector(".gl-tools");
  if (tools) {
    const input = tools.querySelector("input");
    const buttons = Array.from(tools.querySelectorAll("button"));
    const none = document.querySelector(".gl-none");
    const jump = document.querySelector(".gl-jump");
    const groups = Array.from(document.querySelectorAll(".gl-group"));
    const lists = groups.map((group) => group.querySelector("ul"));
    const home = lists.map((list) => Array.from(list.children));
    const terms = home.flat();
    const plain = (text) => text.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");

    // the same list by name, one group without a heading
    const single = document.createElement("section");
    single.className = "gl-group";
    single.append(document.createElement("ul"));

    const filter = function () {
      const wanted = plain(input.value.trim());
      terms.forEach((term) => (term.hidden = !plain(term.textContent + " " + term.dataset.also).includes(wanted)));
      groups.concat(single).forEach((group) => (group.hidden = !group.querySelector("li:not([hidden])")));
      none.hidden = terms.some((term) => !term.hidden);
      jump.hidden = Boolean(wanted) || single.isConnected;
    };

    const order = function (by) {
      buttons.forEach((button) => button.setAttribute("aria-pressed", button.dataset.by === by));
      if (by === "name") {
        const lang = document.documentElement.lang;
        groups[0].before(single);
        single.firstChild.append(...terms.slice().sort((a, b) => a.dataset.name.localeCompare(b.dataset.name, lang)));
      } else {
        home.forEach((items, k) => lists[k].append(...items));
        single.remove();
      }
      filter();
    };

    input.addEventListener("input", filter);
    buttons.forEach((button) => button.addEventListener("click", () => order(button.dataset.by)));
    tools.hidden = false;
  }

  // ---- cross-attention: a line from each written piece to the piece it looks at
  document.querySelectorAll(".gl-cross").forEach(function (figure) {
    const lines = figure.querySelector(".gl-lines");
    const from = Array.from(figure.querySelectorAll('[data-row="from"] button'));
    const to = Array.from(figure.querySelectorAll('[data-row="to"] i'));
    let chosen = from.findIndex((piece) => piece.classList.contains("is-on"));

    const choose = function (k) {
      chosen = k;
      from.concat(to).forEach((piece) => piece.classList.remove("is-on"));
      from[k].classList.add("is-on");
      to[from[k].dataset.to].classList.add("is-on");
      const paths = Array.from(lines.children);
      paths.forEach((path) => path.classList.toggle("is-on", Number(path.dataset.k) === k));
      const top = paths.find((path) => Number(path.dataset.k) === k);
      if (top) lines.append(top);
    };

    const draw = function () {
      const box = lines.getBoundingClientRect();
      const middle = (piece) => {
        const place = piece.getBoundingClientRect();
        return place.left + place.width / 2 - box.left;
      };
      lines.replaceChildren(
        ...from.map(function (piece, k) {
          const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
          const a = middle(piece);
          const b = middle(to[piece.dataset.to]);
          path.setAttribute("d", `M${a} 6C${a} ${box.height / 2} ${b} ${box.height / 2} ${b} ${box.height - 6}`);
          path.dataset.k = k;
          return path;
        })
      );
      choose(chosen);
    };

    from.forEach((piece, k) => ["mouseenter", "focus", "click"].forEach((event) => piece.addEventListener(event, () => choose(k))));
    draw();
    window.addEventListener("resize", draw);
    if (document.fonts) document.fonts.ready.then(draw);
  });

  // ---- byte-pair encoding: one merge at a press
  document.querySelectorAll(".gl-bpe").forEach(function (figure) {
    const rows = Array.from(figure.querySelectorAll("[data-word]"));
    const next = figure.querySelector(".gl-next");
    const made = figure.querySelector(".gl-made");
    const step = figure.querySelector('[data-do="step"]');
    const limit = Number(figure.dataset.merges);
    let words, pieces;

    // the later letters first, as Python compares a pair of strings; all of them are in the same plane of Unicode
    const later = (a, b) => (a[0] === b[0] ? a[1] > b[1] : a[0] > b[0]);

    const winner = function () {
      const counts = new Map();
      words.forEach(function (word) {
        for (let i = 0; i + 1 < word.pieces.length; i++) {
          const key = word.pieces[i] + " " + word.pieces[i + 1];
          counts.set(key, (counts.get(key) || 0) + word.count);
        }
      });
      let best = null;
      counts.forEach(function (count, key) {
        const pair = key.split(" ");
        if (!best || count > best.count || (count === best.count && later(pair, best.pair))) best = { pair, count };
      });
      return best;
    };

    const chip = function (text, on) {
      const piece = document.createElement("i");
      piece.textContent = text;
      if (on) piece.className = "is-on";
      return piece;
    };

    const show = function () {
      const best = pieces.length < limit ? winner() : null;
      rows.forEach(function (row, k) {
        const word = words[k].pieces;
        const chips = word.map((text) => chip(text));
        for (let i = 0; best && i + 1 < word.length; i++) {
          if (word[i] === best.pair[0] && word[i + 1] === best.pair[1]) {
            chips[i].className = chips[i + 1].className = "is-on";
            i++;
          }
        }
        row.querySelector("span").replaceChildren(...chips);
      });
      if (best) {
        const count = document.createElement("b");
        count.textContent = "× " + best.count;
        next.replaceChildren(next.dataset.next, " ", chip(best.pair[0], true), " ", chip(best.pair[1], true), " ", count);
      } else {
        next.textContent = next.dataset.done;
      }
      made.replaceChildren(made.dataset.label, ...pieces.flatMap((text) => [" ", chip(text)]));
      made.classList.toggle("is-empty", pieces.length === 0);
      step.disabled = !best;
    };

    const restart = function () {
      words = rows.map((row) => ({ pieces: Array.from(row.dataset.word), count: Number(row.dataset.count) }));
      pieces = [];
      show();
    };

    step.addEventListener("click", function () {
      const pair = winner().pair;
      words.forEach(function (word) {
        const merged = [];
        for (let i = 0; i < word.pieces.length; i++) {
          if (word.pieces[i] === pair[0] && word.pieces[i + 1] === pair[1]) {
            merged.push(pair[0] + pair[1]);
            i++;
          } else {
            merged.push(word.pieces[i]);
          }
        }
        word.pieces = merged;
      });
      pieces.push(pair[0] + pair[1]);
      show();
    });
    figure.querySelector('[data-do="restart"]').addEventListener("click", restart);
    figure.querySelector(".gl-buttons").hidden = false;
    restart();
  });

  // ---- the physical symbol system: the wolf, the goat and the cabbage
  document.querySelectorAll(".gl-river").forEach(function (figure) {
    const [MAN, WOLF, GOAT, CABBAGE] = [0, 1, 2, 3];
    const banks = Array.from(figure.querySelectorAll(".gl-bank"));
    const all = Array.from(figure.querySelectorAll("[data-who]"));
    const says = figure.querySelector(".gl-says");
    const step = figure.querySelector('[data-do="step"]');
    const signs = figure.querySelector('[data-do="signs"]');
    const names = all.map((one) => one.textContent);
    const start = says.textContent;
    const [eatsGoat, eatsCabbage] = figure.dataset.eats.split("|");
    let state, crossings;

    // a state is the bank of each, 0 or 1; the man always crosses, alone or with one who stands on his bank
    const cross = (from, who) => from.map((bank, k) => (k === MAN || k === who ? 1 - bank : bank));
    const trouble = function (s) {
      if (s[MAN] !== s[GOAT] && s[WOLF] === s[GOAT]) return [eatsGoat, [WOLF, GOAT]];
      if (s[MAN] !== s[GOAT] && s[GOAT] === s[CABBAGE]) return [eatsCabbage, [GOAT, CABBAGE]];
      return null;
    };
    const done = (s) => s.every((bank) => bank === 1);

    // the first step of a shortest way to the far bank, by breadth-first search
    const search = function () {
      const seen = new Set([state.join("")]);
      let front = [{ at: state, first: null }];
      while (front.length) {
        const further = [];
        for (const { at, first } of front) {
          for (const who of [MAN, WOLF, GOAT, CABBAGE]) {
            if (at[who] !== at[MAN]) continue;
            const to = cross(at, who);
            if (trouble(to) || seen.has(to.join(""))) continue;
            seen.add(to.join(""));
            const move = first === null ? who : first;
            if (done(to)) return move;
            further.push({ at: to, first: move });
          }
        }
        front = further;
      }
      return null;
    };

    const show = function (text) {
      const shapes = signs.getAttribute("aria-pressed") === "true";
      all.forEach(function (one, k) {
        one.textContent = shapes ? one.dataset.sign : names[k];
        one.setAttribute("aria-label", names[k]);
        banks[state[k]].append(one);
      });
      figure.classList.toggle("is-signs", shapes);
      signs.textContent = shapes ? signs.dataset.names : signs.dataset.shapes;
      step.disabled = done(state);
      if (text !== undefined) says.textContent = text;
    };

    const move = function (who) {
      if (state[who] !== state[MAN]) return;
      const to = cross(state, who);
      const wrong = trouble(to);
      if (wrong) {
        const pair = wrong[1].map((k) => all[k].dataset.sign);
        const shapes = signs.getAttribute("aria-pressed") === "true";
        show(shapes ? figure.dataset.signs.replace("{a}", pair[0]).replace("{b}", pair[1]).replace("{c}", all[MAN].dataset.sign) : wrong[0]);
        return;
      }
      state = to;
      crossings += 1;
      show((done(state) ? figure.dataset.done : figure.dataset.count).replace("{n}", crossings));
    };

    const restart = function () {
      state = [0, 0, 0, 0];
      crossings = 0;
      show(start);
    };

    all.forEach((one, k) => one.addEventListener("click", () => move(k)));
    step.addEventListener("click", () => move(search()));
    signs.addEventListener("click", function () {
      signs.setAttribute("aria-pressed", signs.getAttribute("aria-pressed") !== "true");
      show(crossings ? undefined : start);
    });
    figure.querySelector('[data-do="restart"]').addEventListener("click", restart);
    figure.querySelector(".gl-buttons").hidden = false;
    restart();
  });

  // ---- shared by the pictures below
  const lang = document.documentElement.lang;
  // 294,912 and 90.9 in English, 294 912 and 90,9 in Russian and Spanish
  const number = function (value, digits) {
    const english = lang === "en";
    const [whole, part] = value.toFixed(digits || 0).split(".");
    const spaced = whole.length > 4 || english ? whole.replace(/\B(?=(\d{3})+$)/g, english ? "," : "\u00a0") : whole;
    return part ? spaced + (english ? "." : ",") + part : spaced;
  };
  const percent = (value, digits) => number(value, digits) + (lang === "ru" ? "\u00a0%" : "%");
  const fill = (text, values) => text.replace(/\{(\w+)\}/g, (all, key) => values[key]);
  const tell = (figure, key, text) => figure.querySelectorAll(`[data-is="${key}"]`).forEach((place) => (place.textContent = text));
  const svg = function (name, attributes) {
    const one = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.keys(attributes).forEach((key) => one.setAttribute(key, attributes[key]));
    return one;
  };
  // a row of buttons of which one is pressed
  const choice = function (figure, act, one) {
    const row = one || figure.querySelector(".gl-choose");
    const buttons = Array.from(row.querySelectorAll("button"));
    const press = function (button) {
      buttons.forEach((one) => one.setAttribute("aria-pressed", one === button));
      act(button.dataset);
    };
    buttons.forEach((button) => button.addEventListener("click", () => press(button)));
    row.hidden = false;
    press(buttons.find((button) => button.getAttribute("aria-pressed") === "true"));
  };

  // ---- the causal mask: one table in three notations
  document.querySelectorAll(".gl-mask").forEach(function (figure) {
    const rows = Array.from(figure.querySelectorAll("tr")).slice(1);
    const words = figure.dataset.words.split("|");
    const says = figure.querySelector(".gl-says");
    const signs = { inf: ["0", "−∞"], hides: ["False", "True"], shows: ["True", "False"] };

    const choose = function (k) {
      rows.forEach((row, r) => row.classList.toggle("is-on", r === k));
      says.textContent = fill(figure.dataset.says, { seen: words.slice(0, k + 1).join(" "), next: words[k + 1] });
    };

    rows.forEach((row, k) => ["mouseenter", "click", "focusin"].forEach((event) => row.addEventListener(event, () => choose(k))));
    choice(figure, function (chosen) {
      figure.querySelectorAll("tr > td:not(:first-child)").forEach((cell) => (cell.textContent = signs[chosen.kind][cell.classList.contains("is-hidden") ? 1 : 0]));
    });
    choose(rows.findIndex((row) => row.classList.contains("is-on")));
  });

  // ---- multi-head attention: the twelve heads of an encoder on one sentence
  document.querySelectorAll(".gl-heads").forEach(function (figure) {
    const layers = JSON.parse(figure.dataset.weights);
    const kinds = figure.dataset.kinds.split(" ").map(Number);
    const notes = Array.from(figure.querySelectorAll("ul li")).map((note) => note.textContent);
    const from = Array.from(figure.querySelectorAll('[data-row="from"] button'));
    const to = Array.from(figure.querySelectorAll('[data-row="to"] i'));
    const lines = figure.querySelector(".gl-lines");
    const says = figure.querySelector(".gl-says");
    const heads = layers.flat();
    const four = layers[0].length;
    const name = (h) => fill(figure.dataset.name, { layer: Math.floor(h / four) + 1, head: (h % four) + 1 });
    let head = four + 3;
    let token = from.findIndex((piece) => piece.classList.contains("is-on"));

    const maps = heads.map(function (weights, h) {
      const button = document.createElement("button");
      const map = svg("svg", { viewBox: "0 0 9 9", "aria-hidden": "true" });
      weights.forEach((row, r) => row.forEach((weight, c) => weight > 4 && map.append(svg("rect", { x: c, y: r, width: 1, height: 1, opacity: weight / 100 }))));
      button.type = "button";
      button.title = name(h);
      button.setAttribute("aria-label", name(h));
      button.append(map);
      button.addEventListener("click", function () {
        head = h;
        draw();
      });
      return button;
    });
    figure.querySelector(".gl-maps").append(...maps);

    const draw = function () {
      const weights = heads[head];
      const row = weights[token];
      const best = row.indexOf(Math.max(...row));
      const box = lines.getBoundingClientRect();
      const middle = (piece) => piece.getBoundingClientRect().top + piece.offsetHeight / 2 - box.top;
      const paths = [];
      weights.forEach((line, r) =>
        line.forEach(function (weight, c) {
          if (weight < 8) return;
          const [a, b, w] = [middle(from[r]), middle(to[c]), box.width];
          const path = svg("path", { d: `M4 ${a}C${w / 2} ${a} ${w / 2} ${b} ${w - 4} ${b}` });
          path.style.strokeWidth = 0.6 + weight / 25;
          if (r === token) path.classList.add("is-on");
          if (r === token) path.style.opacity = 0.35 + (0.65 * weight) / 100;
          paths.push(path);
        })
      );
      lines.replaceChildren(...paths.sort((a, b) => a.classList.contains("is-on") - b.classList.contains("is-on")));
      from.forEach((piece, k) => piece.classList.toggle("is-on", k === token));
      to.forEach(function (piece, k) {
        piece.classList.toggle("is-on", k === best);
        piece.classList.toggle("is-near", k !== best && row[k] >= 8);
      });
      maps.forEach((button, h) => button.setAttribute("aria-pressed", h === head));
      const strong = document.createElement("b");
      strong.textContent = name(head) + ".";
      says.replaceChildren(strong, " " + notes[kinds[head]] + " ", fill(figure.dataset.says, { a: from[token].textContent, b: to[best].textContent, n: percent(row[best]) }));
    };

    from.forEach((piece, k) =>
      ["mouseenter", "focus", "click"].forEach((event) =>
        piece.addEventListener(event, function () {
          token = k;
          draw();
        })
      )
    );
    draw();
    window.addEventListener("resize", draw);
    if (document.fonts) document.fonts.ready.then(draw);
  });

  // ---- LoRA: the rank and what it costs
  document.querySelectorAll(".gl-lora").forEach(function (figure) {
    const ranks = figure.dataset.ranks.split(" ").map(Number);
    const scores = figure.dataset.scores.split(" ").map(Number);
    const slide = figure.querySelector("input");
    const show = function () {
      const r = ranks[slide.value];
      figure.querySelector(".gl-scale").style.setProperty("--r", r);
      tell(figure, "rank", r);
      tell(figure, "trained", number(2 * 768 * r));
      tell(figure, "share", percent((100 * 2 * r) / 768, 1));
      tell(figure, "score", percent(scores[slide.value], 1));
      slide.setAttribute("aria-valuetext", r);
    };
    slide.addEventListener("input", show);
    slide.parentNode.hidden = false;
    show();
  });

  // ---- adapters: where each method puts its weights
  document.querySelectorAll(".gl-peft").forEach(function (figure) {
    const parts = Array.from(figure.querySelectorAll("[data-in]"));
    choice(figure, function (chosen) {
      parts.forEach((part) => part.classList.toggle("is-on", part.dataset.in.split(" ").includes(chosen.method)));
      figure.querySelector(".gl-says").textContent = chosen.what;
      tell(figure, "trained", number(Number(chosen.trained)));
      tell(figure, "share", percent(Number(chosen.share), chosen.share.includes(".") ? 2 : 0));
      tell(figure, "score", percent(Number(chosen.score), 1));
    });
  });

  // ---- positional encoding: the table and how alike the places look
  document.querySelectorAll(".gl-position").forEach(function (figure) {
    const [WIDTH, PAIRS, SHOWN, PLACES] = [256, 128, 64, 64];
    const ink = figure.querySelector("canvas").getContext("2d");
    const slide = figure.querySelector("input");
    const says = figure.querySelector(".gl-says");
    let sines = false;
    // the angle of a place in one of the 128 pairs, from a radian a step to almost none
    const angle = (place, pair) => place * Math.pow(10000, (-2 * pair) / WIDTH);

    const table = function () {
      ink.clearRect(0, 0, PLACES, SHOWN * 2);
      [Math.sin, Math.cos].slice(0, sines ? 1 : 2).forEach(function (wave, half) {
        for (let pair = 0; pair < SHOWN; pair++) {
          for (let place = 0; place < PLACES; place++) {
            ink.fillStyle = `rgba(0, 0, 0, ${(0.04 + 0.33 * (1 + wave(angle(place, pair)))).toFixed(3)})`;
            ink.fillRect(place, half * SHOWN + pair, 1, 1);
          }
        }
      });
    };

    const alike = function (a, b) {
      let sum = 0;
      for (let pair = 0; pair < PAIRS; pair++) {
        sum += Math.sin(angle(a, pair)) * Math.sin(angle(b, pair));
        if (!sines) sum += Math.cos(angle(a, pair)) * Math.cos(angle(b, pair));
      }
      return sum;
    };

    const show = function () {
      const place = Number(slide.value);
      const values = Array.from({ length: PLACES }, (_, other) => alike(place, other));
      const top = sines ? 64 : 128;
      const x = (k) => ((k + 0.5) * 640) / PLACES;
      figure.querySelector(".gl-shape").setAttribute("d", "M" + values.map((value, k) => `${x(k)} ${(118 - (112 * value) / top).toFixed(1)}`).join("L"));
      figure.querySelector(".gl-here").style.left = (100 * (place + 0.5)) / PLACES + "%";
      tell(figure, "place", place);
      says.textContent = fill(sines ? (place ? says.dataset.sine : says.dataset.zero) : says.dataset.both, { p: place, own: number(values[place], 1), next: number(place < PLACES - 1 ? values[place + 1] : values[place - 1], 1) });
    };

    slide.addEventListener("input", show);
    slide.parentNode.hidden = false;
    choice(figure, function (chosen) {
      sines = chosen.kind === "sine";
      table();
      show();
    });
  });

  // ---- RoPE: the query of one word and the key of another as the two hands of a clock, in three pairs of numbers
  document.querySelectorAll(".gl-rope").forEach(function (figure) {
    const slides = Array.from(figure.querySelectorAll("input"));
    const show = function () {
      const [place, apart] = slides.map((slide) => Number(slide.value));
      tell(figure, "place", place);
      tell(figure, "apart", apart);
      figure.querySelectorAll("[data-speed]").forEach(function (dial) {
        const speed = Number(dial.dataset.speed);
        const turn = (name, angle) => dial.querySelector(name).setAttribute("transform", `rotate(${((angle * 180) / Math.PI).toFixed(2)})`);
        turn(".gl-first", place * speed);
        turn(".gl-second", (place + apart) * speed);
        turn(".gl-between", place * speed);
        // the smaller of the two angles between the hands, and on which side of the first hand it lies
        const whole = (apart * speed) % (2 * Math.PI);
        const small = Math.min(whole, 2 * Math.PI - whole);
        const side = whole > Math.PI ? 0 : 1;
        const x = (side ? 1 : -1) * 20 * Math.sin(small);
        dial.querySelector(".gl-between").setAttribute("d", `M0 0V-20A20 20 0 0 ${side} ${x.toFixed(2)} ${(-20 * Math.cos(small)).toFixed(2)}Z`);
        tell(dial, "angle", number((small * 180) / Math.PI, small < 0.17 ? 1 : 0) + "°");
      });
    };
    slides.forEach(function (slide) {
      slide.addEventListener("input", show);
      slide.parentNode.hidden = false;
    });
    show();
  });

  // ---- RLHF: a reward model that learns the reader's taste from six choices
  document.querySelectorAll(".gl-rlhf").forEach(function (figure) {
    const texts = figure.dataset;
    const pieces = texts.pieces.split("|");
    const answers = Array.from(figure.querySelectorAll(".gl-answers button"));
    const says = figure.querySelector(".gl-says");
    const taste = figure.querySelector(".gl-taste");
    const round = figure.querySelector(".gl-asked small");
    const ROUNDS = 6;
    // eight answers: with or without a kind opening, a comparison, a number
    const all = Array.from({ length: 8 }, (_, k) => [k & 1, (k >> 1) & 1, (k >> 2) & 1]);
    const text = (one) => [one[0] && pieces[0], pieces[1], one[1] && pieces[2], one[2] && pieces[3]].filter(Boolean).join(" ");
    const sigmoid = (x) => 1 / (1 + Math.exp(-x));
    const dot = (a, b) => a.reduce((sum, value, k) => sum + value * b[k], 0);
    const less = (a, b) => a.map((value, k) => value - b[k]);
    let weights, seen, shown, pair;

    // the loss of the page, −log σ(r(better) − r(worse)), with a light pull towards zero
    const learn = function () {
      weights = [0, 0, 0];
      for (let step = 0; step < 400; step++) {
        const slope = weights.map((weight) => 0.12 * weight);
        seen.forEach(function (difference) {
          const miss = 1 - sigmoid(dot(weights, difference));
          difference.forEach((value, k) => (slope[k] -= miss * value));
        });
        weights = weights.map((weight, k) => weight - 0.3 * slope[k]);
      }
    };

    // three pairs that differ in one piece each, then the trade-off the model is least sure of, then two pairs it is surest of
    const next = function () {
      const plain = [4, 2 * 8 + 3, 4 * 8 + 6][seen.length];
      let best = plain && { a: plain >> 3, b: plain & 7 };
      for (let a = 0; a < 8 && !plain; a++) {
        for (let b = a + 1; b < 8; b++) {
          if (shown.has(a * 8 + b)) continue;
          const difference = less(all[a], all[b]);
          const gap = Math.abs(dot(weights, difference));
          if (difference.filter(Boolean).length < 2) continue;
          const value = seen.length === 3 ? -gap : gap;
          if (!best || value > best.value) best = { value, a, b };
        }
      }
      shown.add(best.a * 8 + best.b);
      return (seen.length % 2 ? [best.b, best.a] : [best.a, best.b]).map((k) => all[k]);
    };

    const show = function () {
      const done = seen.length === ROUNDS;
      if (done) {
        const order = all.slice().sort((a, b) => dot(weights, b) - dot(weights, a));
        pair = [order[0], order[7]];
      } else {
        pair = next();
      }
      answers.forEach(function (answer, k) {
        answer.querySelector("span").textContent = text(pair[k]);
        answer.querySelector("small").textContent = done ? (k ? texts.worst : texts.best) : "";
        answer.disabled = done;
      });
      figure.classList.toggle("is-done", done);
      round.textContent = done ? "" : fill(texts.round, { n: seen.length + 1, all: ROUNDS });
      taste.hidden = seen.length === 0;
      taste.querySelectorAll("b").forEach(function (bar, k) {
        const half = Math.min(50, 17 * Math.abs(weights[k]));
        bar.style.width = half + "%";
        bar.style.left = (weights[k] < 0 ? 50 - half : 50) + "%";
      });
    };

    const start = says.textContent;
    const restart = function () {
      weights = [0, 0, 0];
      seen = [];
      shown = new Set();
      says.textContent = start;
      show();
    };

    answers.forEach((answer, k) =>
      answer.addEventListener("click", function () {
        const difference = less(pair[k], pair[1 - k]);
        const belief = sigmoid(dot(weights, difference));
        const first = seen.length === 0;
        seen.push(difference);
        learn();
        const guess = Math.abs(belief - 0.5) < 0.02 ? texts.even : belief > 0.5 ? texts.right : texts.wrong;
        says.textContent = (first ? texts.first : fill(guess, { n: percent(Math.min(99, Math.max(1, Math.round(100 * belief)))) })) + (seen.length === ROUNDS ? " " + texts.done : "");
        show();
      })
    );
    figure.querySelector('[data-do="restart"]').addEventListener("click", restart);
    figure.querySelector(".gl-buttons").hidden = false;
    restart();
  });

  // ---- shared by the pictures of the third batch
  const play = (figure) => JSON.parse(figure.dataset.play);
  const show = (figure, ...parts) => parts.forEach((part) => figure.querySelectorAll(part).forEach((one) => (one.hidden = false)));
  const make = function (name, text, className) {
    const one = document.createElement(name);
    if (text) one.textContent = text;
    if (className) one.className = className;
    return one;
  };
  // money and points with a real minus
  const signed = (value) => (value < 0 ? "\u2212" : "+") + "$" + number(Math.abs(value));
  const money = (value) => (value < 0 ? "\u2212" : "") + "$" + number(Math.abs(value));
  const chance = (value) => percent(100 * value, value < 0.095 ? (value < 0.00095 ? 3 : 1) : 0);
  const shuffled = function (items) {
    const all = items.slice();
    for (let k = all.length - 1; k > 0; k--) {
      const other = Math.floor(Math.random() * (k + 1));
      [all[k], all[other]] = [all[other], all[k]];
    }
    return all;
  };

  // ---- softmax: the next word of GPT-2 as the temperature moves
  document.querySelectorAll(".gl-soft").forEach(function (figure) {
    const data = JSON.parse(figure.dataset.table);
    const rows = Array.from(figure.querySelectorAll(".gl-bars p"));
    const slider = figure.querySelector("input");
    let turn = 0;

    const draw = () => figure.querySelector(".gl-drawn").replaceChildren(...data.draws[slider.value].slice(8 * turn, 8 * turn + 8).flatMap((word) => [make("span", word), " "]));
    const update = function () {
      const bars = data.bars[slider.value];
      bars.concat(Math.max(0, 1 - bars.reduce((sum, bar) => sum + bar, 0))).forEach(function (bar, k) {
        rows[k].querySelector("b").style.width = 100 * bar + "%";
        rows[k].querySelector("small").textContent = percent(100 * bar, bar < 0.095 && bar > 0.0004 ? 1 : 0);
      });
      tell(figure, "temperature", number((Number(slider.value) + 2) / 10, 1));
      tell(figure, "half", number(data.half[slider.value]));
      turn = 0;
      draw();
    };

    slider.addEventListener("input", update);
    figure.querySelector("[data-do]").addEventListener("click", function () {
      turn = (turn + 1) % 3;
      draw();
    });
    show(figure, ".gl-slide", ".gl-buttons");
    update();
  });

  // ---- hallucination: what Whisper heard in recordings without a voice
  document.querySelectorAll(".gl-heard").forEach(function (figure) {
    const data = JSON.parse(figure.dataset.table);
    const written = Array.from(figure.querySelectorAll(".gl-wrote > div"));
    const chosen = { sound: "silence", told: "en" };
    const waves = {
      silence: () => 0,
      faint: (x) => 2.2 * Math.sin(x * 91.7) * Math.cos(x * 37.1),
      loud: (x) => 22 * Math.sin(x * 91.7) * Math.cos(x * 37.1),
      chords: (x) => (x % 150 < 96 ? 24 * Math.exp((-3 * (x % 150)) / 96) * Math.sin(x * 0.9) : 0),
    };

    const update = function () {
      let path = "M0 32";
      for (let x = 1; x <= 600; x++) path += `L${x} ${(32 - waves[chosen.sound](x)).toFixed(1)}`;
      figure.querySelector("path").setAttribute("d", path);
      data[chosen.sound][chosen.told].forEach(function (one, k) {
        written[k].classList.toggle("is-dropped", one.drop);
        written[k].querySelector("span").textContent = one.text;
      });
    };

    figure.querySelectorAll(".gl-choose").forEach((row) =>
      choice(
        figure,
        function (one) {
          chosen[row.dataset.for] = one.kind;
          update();
        },
        row
      )
    );
  });

  // ---- the KV cache: what is computed at each step of writing
  document.querySelectorAll(".gl-cache").forEach(function (figure) {
    const cells = Array.from(figure.querySelectorAll(".gl-steps i"));
    const words = Array.from(figure.querySelectorAll(".gl-steps span"));
    const slider = figure.querySelector("input");
    let cache = false;

    const update = function () {
      const step = Number(slider.value);
      cells.forEach(function (cell, k) {
        const row = Math.floor(k / 8);
        const column = k % 8;
        cell.className = column > row ? "is-none" : row >= step ? "" : cache && column < row ? "is-kept" : "is-new";
      });
      words.forEach((word, k) => word.classList.toggle("is-ahead", k >= step));
      tell(figure, "step", step);
      tell(figure, "counted", number(cache ? step : (step * (step + 1)) / 2));
      tell(figure, "kept", number(cache ? step : 0));
      tell(figure, "long", number(cache ? 1000 : 500500));
    };

    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
    choice(figure, function (chosen) {
      cache = chosen.kind === "with";
      update();
    });
  });

  // ---- BM25: a search over the lines of the glossary
  document.querySelectorAll(".gl-bm25").forEach(function (figure) {
    const input = figure.querySelector("input");
    const found = figure.querySelector(".gl-found");
    const bars = figure.querySelector(".gl-bars");
    const tries = Array.from(figure.querySelectorAll(".gl-choose button"));
    const split = (text) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    const lines = JSON.parse(figure.dataset.lines).map(([name, line]) => ({ name, line, words: split(name + " " + line) }));
    const average = lines.reduce((sum, one) => sum + one.words.length, 0) / lines.length;

    const search = function () {
      const query = Array.from(new Set(split(input.value)));
      const weights = query.map(function (word) {
        const holds = lines.filter((one) => one.words.includes(word)).length;
        return { word, holds, idf: holds ? Math.log(1 + (lines.length - holds + 0.5) / (holds + 0.5)) : 0 };
      });
      const score = (one) =>
        weights.reduce(function (sum, weight) {
          const f = one.words.filter((word) => word === weight.word).length;
          return sum + (weight.idf * f * 2.2) / (f + 1.2 * (0.25 + (0.75 * one.words.length) / average));
        }, 0);
      const best = lines
        .map((one) => ({ one, value: score(one) }))
        .filter((item) => item.value > 0)
        .sort((a, b) => b.value - a.value)
        .slice(0, 4);

      bars.replaceChildren(
        ...weights.slice(0, 6).map(function (weight) {
          const row = make("p");
          const line = make("i");
          line.append(make("b"));
          line.firstChild.style.width = (100 * weight.idf) / Math.log(1 + (lines.length - 0.5) / 1.5) + "%";
          row.append(make("span", weight.word), line, make("small", fill(figure.dataset.holds, { n: weight.holds })));
          return row;
        })
      );
      found.replaceChildren(
        ...best.map(function (item) {
          const row = make("li");
          const text = make("span");
          text.append(make("b", item.one.name), " ");
          item.one.line.split(/([\p{L}\p{N}]+)/u).forEach((part) => text.append(query.includes(part.toLowerCase()) ? make("mark", part) : part));
          row.append(text, make("small", number(item.value, 1)));
          return row;
        })
      );
      if (!best.length && query.length) found.append(make("li", figure.dataset.none, "is-none"));
      tries.forEach((button) => button.setAttribute("aria-pressed", button.textContent === input.value));
    };

    input.addEventListener("input", search);
    tries.forEach((button) =>
      button.addEventListener("click", function () {
        input.value = button.textContent;
        search();
      })
    );
    show(figure, ".gl-choose");
    search();
  });

  // ---- perplexity: how much each token of a sentence surprised GPT-2
  document.querySelectorAll(".gl-ppl").forEach(function (figure) {
    const data = JSON.parse(figure.dataset.table);
    const text = figure.querySelector(".gl-text");

    choice(figure, function (chosen) {
      const { ppl, t } = data[chosen.kind];
      const buttons = t.map(function ([token, p, best, held]) {
        const button = make("button", token);
        button.type = "button";
        button.style.setProperty("--b", Math.min(1, -Math.log2(p) / 17).toFixed(2));
        button.addEventListener("click", function () {
          buttons.forEach((one) => one.classList.toggle("is-on", one === button));
          figure.querySelector(".gl-says").textContent = fill(figure.dataset[token === best ? "same" : "says"], { token, p: chance(p), best, held: chance(held) });
        });
        return button;
      });
      text.replaceChildren(...buttons.flatMap((button, k) => (/^[,.]$/.test(t[k][0]) || !k ? [button] : [" ", button])));
      tell(figure, "value", number(ppl, ppl < 1000 ? 1 : 0));
      tell(figure, "read", number(Math.round(ppl)));
      buttons[t.length - 2].click();
    });
  });

  // ---- the Brier score: six claims and how sure the reader is
  document.querySelectorAll(".gl-brier").forEach(function (figure) {
    const texts = play(figure);
    const slider = figure.querySelector("input");
    const step = figure.querySelector("[data-do]");
    const says = figure.querySelector(".gl-says");
    const square = figure.querySelector(".gl-miss");
    let place, sum, told;

    const size = function (miss) {
      Object.entries({ width: 100 * miss, height: 100 * miss, y: 100 - 100 * miss }).forEach(([key, value]) => square.setAttribute(key, value));
    };
    const sure = () => tell(figure, "sure", percent(Number(slider.value)));
    const ask = function () {
      figure.querySelector(".gl-asked b").textContent = texts.claims[place].text;
      figure.querySelector(".gl-asked small").textContent = fill(texts.round, { n: place + 1, all: texts.claims.length });
      step.textContent = texts.answer;
      slider.value = 50;
      slider.disabled = told = false;
      size(0);
      sure();
    };
    const restart = function () {
      place = sum = 0;
      says.textContent = texts.start;
      tell(figure, "score", "–");
      ask();
    };

    slider.addEventListener("input", sure);
    step.addEventListener("click", function () {
      const claim = texts.claims[place];
      if (told) {
        if (++place === texts.claims.length) return restart();
        says.textContent = "";
        return ask();
      }
      const miss = Math.abs(slider.value / 100 - (claim.right ? 1 : 0));
      const last = place === texts.claims.length - 1;
      sum += miss * miss;
      told = slider.disabled = true;
      size(miss);
      tell(figure, "score", number(sum / (place + 1), 3));
      says.textContent = [claim.right ? texts.right : texts.wrong, claim.why, last ? (sum / 6 < 0.25 ? texts.better : texts.worse) : ""].join(" ").trim();
      step.textContent = last ? texts.again : texts.next;
    });
    show(figure, ".gl-slide", ".gl-buttons");
    restart();
  });

  // ---- the leaky integrate-and-fire neuron
  document.querySelectorAll(".gl-lif").forEach(function (figure) {
    const currents = figure.dataset.pa.split(" ").map(Number);
    const cell = figure.dataset.cell.split(" ");
    const slider = figure.querySelector("input");
    const shape = figure.querySelector(".gl-shape");
    let tired = false;

    const update = function () {
      const current = currents[slider.value];
      const rest = -60.4;
      const threshold = rest + 0.25 * 60;
      const y = (u) => (62 + (threshold - u) * 4).toFixed(1);
      let u = rest;
      let w = 0;
      let last = -1000;
      let count = 0;
      let path = `M0 ${y(u)}`;
      for (let k = 0; k < 10000; k++) {
        const now = k * 0.1;
        if (now - last >= 2 - 1e-9) u += (0.1 / 24.05) * (rest - u + 0.25 * (current - w));
        w -= (0.1 * w) / 200;
        const fires = u >= threshold;
        if (now < 400 && (fires || k % 10 === 0)) path += `L${(now * 1.5).toFixed(1)} ${y(u)}` + (fires ? "V8" : "");
        if (fires) {
          count++;
          u = -51.5;
          w += tired ? 36 : 0;
          last = now;
          if (now < 400) path += `V${y(u)}`;
        }
      }
      shape.setAttribute("d", path);
      tell(figure, "current", number(current) + (lang === "ru" ? "\u00a0пА" : "\u00a0pA"));
      tell(figure, "model", number(count));
      tell(figure, "cell", cell[slider.value]);
    };

    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
    choice(figure, function (chosen) {
      tired = chosen.kind === "tired";
      update();
    });
  });

  // ---- visual search: twelve searches against the clock
  document.querySelectorAll(".gl-seek").forEach(function (figure) {
    const texts = play(figure);
    const field = figure.querySelector(".gl-field");
    const says = figure.querySelector(".gl-says");
    const round = figure.querySelector(".gl-asked small");
    const start = figure.querySelector("[data-do]");
    const result = figure.querySelector(".gl-times");
    const middle = (values) => values.slice().sort((a, b) => a - b)[1];
    let trials, times, target, since;

    const next = function () {
      const trial = trials[times.length];
      target = null;
      if (!trial) return finish();
      round.textContent = fill(texts.round, { n: times.length + 1, all: trials.length });
      field.replaceChildren(make("u"));
      setTimeout(function () {
        const places = shuffled(Array.from({ length: 24 }, (_, k) => k)).slice(0, trial.size);
        const bars = places.map(function (place, k) {
          const bar = make("i");
          bar.style.left = 9 + 16.4 * (place % 6) + 7 * (Math.random() - 0.5) + "%";
          bar.style.top = 14 + 24 * Math.floor(place / 6) + 6 * (Math.random() - 0.5) + "%";
          if (!k || (trial.both && k % 2)) bar.classList.add("is-red");
          if (k && trial.both && k % 2) bar.classList.add("is-lying");
          return bar;
        });
        field.replaceChildren(...bars);
        target = bars[0];
        requestAnimationFrame(() => (since = performance.now()));
      }, 700);
    };

    const finish = function () {
      const found = (both, size) => middle(times.filter((one) => one.both === both && one.size === size).map((one) => one.ms));
      const chart = figure.querySelector(".gl-times svg");
      const lines = [false, true].map((both) => [found(both, 4), found(both, 24)]);
      const top = Math.max(...lines.flat()) * 1.08;
      const low = Math.min(...lines.flat()) * 0.8;
      const y = (ms) => 104 - (92 * (ms - low)) / (top - low);
      chart.replaceChildren(
        svg("path", { d: "M34 4V106H262", class: "gl-axis" }),
        ...lines.flatMap(([few, many], k) => [
          svg("path", { d: `M50 ${y(few)}L240 ${y(many)}`, class: k ? "gl-shape" : "gl-plain" }),
          ...[
            [50, few],
            [240, many],
          ].map(([x, ms]) => svg("circle", { cx: x, cy: y(ms), r: 3.2, class: k ? "gl-dot" : "gl-grey" })),
        ]),
        ...[
          [50, 4],
          [240, 24],
        ].map(function ([x, size]) {
          const label = svg("text", { x, y: 118, "text-anchor": "middle" });
          label.textContent = size;
          return label;
        })
      );
      lines.forEach(([few, many], k) => {
        const cost = Math.round((many - few) / 20);
        tell(figure, k ? "both" : "one", fill(texts.cost, { n: (cost < 0 ? "\u2212" : "") + Math.abs(cost) }));
      });
      field.replaceChildren();
      field.hidden = true;
      result.hidden = start.hidden = false;
      round.textContent = "";
      says.textContent = lines[1][1] - lines[1][0] > lines[0][1] - lines[0][0] ? texts.done : texts.odd;
      start.textContent = texts.again;
    };

    field.addEventListener("pointerdown", function (event) {
      if (!target) return;
      const ms = performance.now() - since;
      const box = target.getBoundingClientRect();
      if (Math.hypot(event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2) > 26) {
        says.textContent = texts.miss;
        return;
      }
      says.textContent = "";
      times.push({ ...trials[times.length], ms });
      next();
    });
    start.addEventListener("click", function () {
      trials = shuffled([0, 1, 2].flatMap(() => [false, true].flatMap((both) => [4, 24].map((size) => ({ both, size })))));
      times = [];
      field.hidden = false;
      result.hidden = start.hidden = true;
      says.textContent = texts.ready;
      next();
    });
    show(figure, ".gl-buttons");
  });

  // ---- the Chinese room: four notes and a rule book
  document.querySelectorAll(".gl-room").forEach(function (figure) {
    const texts = play(figure);
    const cards = Array.from(figure.querySelectorAll(".gl-cards button"));
    const says = figure.querySelector(".gl-says");
    const parts = [".gl-note", ".gl-book", ".gl-cards", ".gl-side"].flatMap((part) => Array.from(figure.querySelectorAll(part)));
    let place;

    const ask = function () {
      const over = place === texts.talk.length;
      parts.forEach((part) => (part.hidden = over));
      figure.querySelector(".gl-talk").hidden = figure.querySelector(".gl-buttons").hidden = !over;
      figure.querySelector(".gl-asked b").textContent = over ? texts.about : texts.under;
      figure.querySelector(".gl-asked small").textContent = over ? "" : fill(texts.round, { n: place + 1, all: texts.talk.length });
      if (!over) figure.querySelector(".gl-note").textContent = texts.talk[place].ask;
    };

    cards.forEach((card) =>
      card.addEventListener("click", function () {
        const right = Number(card.dataset.n) === place;
        if (right) place++;
        says.textContent = !right ? texts.wrong : place < texts.talk.length ? texts.praise[place - 1] : texts.done;
        card.classList.toggle("is-sent", right);
        ask();
      })
    );
    figure.querySelector('[data-do="again"]').addEventListener("click", function () {
      place = 0;
      cards.forEach((card) => card.classList.remove("is-sent"));
      says.textContent = texts.start;
      ask();
    });
    place = 0;
    ask();
  });

  // ---- the Iowa Gambling Task: four decks, a hundred cards
  document.querySelectorAll(".gl-decks").forEach(function (figure) {
    const texts = play(figure);
    const decks = Array.from(figure.querySelectorAll("[data-deck]"));
    const marks = decks.map((deck) => deck.nextElementSibling);
    const secrets = decks.map((deck) => deck.parentNode.querySelector("em"));
    const says = figure.querySelector(".gl-says");
    const wins = [100, 100, 50, 50];
    const losses = [
      [0, 0, 150, 0, 300, 0, 200, 0, 250, 350],
      [0, 0, 0, 0, 0, 0, 0, 0, 1250, 0],
      [0, 0, 50, 0, 50, 0, 50, 0, 50, 50],
      [0, 0, 0, 0, 0, 0, 0, 0, 0, 250],
    ];
    let piles, taken, totals;

    const update = function () {
      const cards = totals.length - 1;
      const good = taken[2] + taken[3];
      const top = Math.max(2600, ...totals);
      const low = Math.min(1400, ...totals);
      const y = (total) => (100 - (96 * (total - low)) / (top - low)).toFixed(1);
      marks.forEach((mark, k) => (mark.textContent = taken[k] || "\u00a0"));
      tell(figure, "money", money(totals[cards]));
      tell(figure, "cards", cards);
      tell(figure, "good", cards ? percent(Math.round((100 * good) / cards)) : "–");
      figure.querySelector(".gl-axis").setAttribute("d", `M0 ${y(2000)}H600`);
      figure.querySelector(".gl-shape").setAttribute("d", "M" + totals.map((total, k) => `${k * 6} ${y(total)}`).join("L") + (cards ? "" : "h1"));
    };
    const restart = function () {
      piles = losses.map((pile) => pile.slice());
      taken = [0, 0, 0, 0];
      totals = [2000];
      decks.forEach((deck) => (deck.disabled = false));
      secrets.forEach((secret) => (secret.hidden = true));
      says.textContent = texts.start;
      update();
    };

    decks.forEach((deck, k) =>
      deck.addEventListener("click", function () {
        if (!piles[k].length) piles[k] = shuffled(losses[k]);
        const loss = piles[k].shift();
        taken[k]++;
        totals.push(totals[totals.length - 1] + wins[k] - loss);
        says.textContent = fill(loss ? texts.lost : texts.won, { win: signed(wins[k]), loss: money(-loss) });
        if (totals.length > 100) {
          decks.forEach((one) => (one.disabled = true));
          says.textContent = texts.over;
        }
        update();
      })
    );
    figure.querySelector('[data-do="show"]').addEventListener("click", function () {
      secrets.forEach(function (secret, k) {
        secret.textContent = fill(texts.ten, { n: signed(k < 2 ? -250 : 250) });
        secret.hidden = false;
      });
      says.textContent = texts.secret;
    });
    figure.querySelector('[data-do="again"]').addEventListener("click", restart);
    show(figure, ".gl-buttons");
    restart();
  });

  // ---- the hard problem: five answers and how many philosophers give them
  document.querySelectorAll(".gl-hard").forEach(function (figure) {
    const answers = Array.from(figure.querySelectorAll(".gl-votes button"));
    answers.forEach((answer) =>
      answer.addEventListener("click", function () {
        figure.classList.add("is-told");
        answers.forEach(function (one) {
          one.setAttribute("aria-pressed", one === answer);
          one.querySelector("em").style.width = (100 * one.dataset.share) / 33 + "%";
          one.querySelector("u").textContent = percent(Number(one.dataset.share));
        });
        figure.querySelector(".gl-says").textContent = answer.dataset.says;
      })
    );
  });

  // ---- the prisoner's dilemma: ten rounds
  document.querySelectorAll(".gl-dilemma").forEach(function (figure) {
    const texts = play(figure);
    const cells = Array.from(figure.querySelectorAll(".gl-rounds i"));
    const says = figure.querySelector(".gl-says");
    const [cooperate, defect, again] = ["C", "D", "again"].map((name) => figure.querySelector(`[data-do="${name}"]`));
    const pays = { CC: 3, CD: 0, DC: 5, DD: 1 };
    const partners = {
      tit: (mine, yours) => yours[yours.length - 1] || "C",
      grudger: (mine, yours) => (yours.includes("D") ? "D" : "C"),
      defector: () => "D",
    };
    let mode = "tit";
    let who, mine, theirs;

    const points = (a, b) => a.reduce((sum, move, k) => sum + pays[move + b[k]], 0);
    const update = function () {
      const over = mine.length === 10;
      cells.forEach(function (cell, k) {
        const move = k < 10 ? mine[k] : theirs[k - 10];
        cell.className = move === "D" ? "is-defect" : move ? "is-cooperate" : k % 10 === mine.length ? "is-next" : "";
      });
      cooperate.hidden = defect.hidden = over;
      again.hidden = !over;
      tell(figure, "yours", points(mine, theirs));
      tell(figure, "theirs", points(theirs, mine));
      tell(figure, "peace", 3 * mine.length);
    };
    const restart = function () {
      who = mode === "stranger" ? shuffled(Object.keys(partners))[0] : mode;
      mine = [];
      theirs = [];
      says.textContent = texts.start;
      update();
    };
    const move = function (one) {
      const other = partners[who](theirs, mine);
      mine.push(one);
      theirs.push(other);
      says.textContent = texts[one + other];
      if (mine.length === 10) {
        const total = points(mine, theirs);
        const verdict = total === 30 ? texts.peaceful : who === "defector" ? texts.hopeless : total > 30 ? texts.more : points(theirs, mine) > 30 ? texts.used : texts.less;
        const name = texts.partners.find((partner) => partner.id === who).name;
        says.textContent = [mode === "stranger" ? fill(texts.was, { name }) : "", verdict].join(" ").trim();
      }
      update();
    };

    cooperate.addEventListener("click", () => move("C"));
    defect.addEventListener("click", () => move("D"));
    again.addEventListener("click", restart);
    show(figure, ".gl-buttons");
    choice(figure, function (chosen) {
      mode = chosen.kind;
      restart();
    });
  });

  // ---- shared by the pictures of the fourth batch
  const load = (figure) => JSON.parse(figure.dataset.table);
  const on = (figure, part) => figure.querySelector(part);
  const all = (figure, part) => Array.from(figure.querySelectorAll(part));
  const chosenIn = (figure, act) => all(figure, ".gl-choose").forEach((row) => choice(figure, (one) => act(row.dataset.for, one.kind), row));
  const bars = (rows, items) =>
    rows.forEach(function (row, k) {
      const [name, share, className] = items[k];
      row.className = className || "";
      row.querySelector("span").textContent = name;
      row.querySelector("b").style.width = share + "%";
      row.querySelector("small").textContent = percent(share, share < 9.5 && share >= 0.05 ? 1 : 0);
    });
  // the same numbers in the same order at every visit
  const sameChance = function (seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  // ---- RAG: the next word of GPT-2 without a passage and with one
  document.querySelectorAll(".gl-rag").forEach(function (figure) {
    const data = load(figure);
    const rows = all(figure, ".gl-bars p");
    const passage = on(figure, ".gl-passage");
    const chosen = { ask: 0, kind: "alone" };

    chosenIn(figure, function (what, kind) {
      chosen[what] = kind;
      const one = data[chosen.ask];
      passage.textContent = one.passage;
      passage.classList.toggle("is-away", chosen.kind === "alone");
      on(figure, ".gl-asked b").textContent = one.ask + "…";
      bars(rows, one[chosen.kind]);
    });
  });

  // ---- HNSW: a small index over 220 points and a walk through it
  document.querySelectorAll(".gl-hnsw").forEach(function (figure) {
    const words = play(figure);
    const picture = on(figure, "svg");
    const slider = on(figure, "input");
    const next = sameChance(7);
    const far = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
    const points = [];
    while (points.length < 220) {
      const point = { x: 14 + 572 * next(), y: 14 + 312 * next() };
      if (points.every((other) => far(point, other) > 300)) points.push(point);
    }
    points.forEach((point, k) => (point.level = k < 8 ? 2 : k < 48 ? 1 : 0));
    // the neighbours of a point on a level: the near ones, each closer to the point than to a neighbour already taken
    const near = [0, 1, 2].map(function (level) {
      const here = points.filter((point) => point.level >= level);
      const links = new Map(here.map((point) => [point, new Set()]));
      here.forEach(function (point) {
        const taken = [];
        here
          .filter((other) => other !== point)
          .sort((a, b) => far(a, point) - far(b, point))
          .forEach((other) => taken.length < 5 && taken.every((one) => far(one, other) > far(point, other)) && taken.push(other));
        taken.forEach((other) => links.get(point).add(other) && links.get(other).add(point));
      });
      return links;
    });
    // a place where the quickest search stops one step short of the nearest point, and a wider one doesn't
    let asked = { x: 299, y: 281 };

    const edges = svg("path", { class: "gl-edges", d: Array.from(near[0], ([a, links]) => Array.from(links, (b) => `M${a.x.toFixed(1)} ${a.y.toFixed(1)}L${b.x.toFixed(1)} ${b.y.toFixed(1)}`).join("")).join("") });
    const walk = svg("g", {});
    const dots = points.map((point) => svg("circle", { cx: point.x.toFixed(1), cy: point.y.toFixed(1), r: [2.6, 4, 6][point.level] }));
    const target = svg("path", { class: "gl-target", d: "M-9 0H9M0 -9V9" });
    picture.append(edges, walk, ...dots, target);

    const search = function (ef) {
      const seen = new Map();
      const look = (point) => seen.get(point) || seen.set(point, far(point, asked)).get(point);
      let here = points[0];
      const steps = [];
      look(here);
      for (let level = 2; level > 0; level--) {
        for (let moved = true; moved; ) {
          moved = false;
          near[level].get(here).forEach((other) => look(other));
          const best = Array.from(near[level].get(here)).reduce((a, b) => (look(b) < look(a) ? b : a), here);
          if (best !== here) {
            steps.push([here, best, level]);
            here = best;
            moved = true;
          }
        }
      }
      // the lowest level keeps ef best points and stops when none of them has a closer neighbour
      const from = new Map([[here, null]]);
      let queue = [here];
      let best = [here];
      while (queue.length) {
        queue.sort((a, b) => look(a) - look(b));
        const point = queue.shift();
        if (best.length >= ef && look(point) > look(best[best.length - 1])) break;
        near[0].get(point).forEach(function (other) {
          if (from.has(other)) return;
          from.set(other, point);
          if (best.length < ef || look(other) < look(best[best.length - 1])) {
            queue.push(other);
            best = best.concat(other).sort((a, b) => look(a) - look(b)).slice(0, ef);
          }
        });
      }
      for (let point = best[0]; from.get(point); point = from.get(point)) steps.push([from.get(point), point, 0]);
      return { found: best[0], seen, steps };
    };

    const update = function () {
      const ef = 2 ** Number(slider.value);
      const { found, seen, steps } = search(ef);
      const nearest = points.reduce((a, b) => (far(b, asked) < far(a, asked) ? b : a));
      walk.replaceChildren(...steps.map(([a, b, level]) => svg("path", { class: "is-" + level, d: `M${a.x} ${a.y}L${b.x} ${b.y}` })));
      dots.forEach((dot, k) => dot.setAttribute("class", points[k] === found ? "is-found" : points[k] === nearest ? "is-missed" : seen.has(points[k]) ? "is-seen" : ""));
      target.setAttribute("transform", `translate(${asked.x} ${asked.y})`);
      tell(figure, "ef", number(ef));
      tell(figure, "compared", number(seen.size));
      tell(figure, "all", number(points.length));
      tell(figure, "hit", found === nearest ? words.found : words.missed);
    };

    picture.addEventListener("click", function (event) {
      const box = picture.getBoundingClientRect();
      asked = { x: ((event.clientX - box.left) / box.width) * 600, y: ((event.clientY - box.top) / box.height) * 340 };
      update();
    });
    on(figure, "[data-do]").addEventListener("click", function () {
      asked = { x: 30 + 540 * Math.random(), y: 30 + 280 * Math.random() };
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide", ".gl-buttons");
    update();
  });

  // ---- an agent: how many runs of a hundred get to the end
  document.querySelectorAll(".gl-agent").forEach(function (figure) {
    const words = play(figure);
    const dots = all(figure, ".gl-hundred i");
    const sliders = all(figure, "input");
    let checked = false;

    const update = function () {
      const [steps, chance] = sliders.map((slider) => Number(slider.value));
      const p = chance / 100;
      const reach = Math.round(100 * (checked ? 1 - (1 - p) ** 2 : p) ** steps);
      tell(figure, "steps", number(steps));
      tell(figure, "chance", percent(chance, chance % 1 ? 1 : 0));
      dots.forEach((dot, k) => dot.classList.toggle("is-on", k < reach));
      on(figure, ".gl-says").textContent = fill(words.says, { reach: number(reach) });
    };

    choice(figure, function (one) {
      checked = one.kind === "checked";
      update();
    });
    sliders.forEach((slider) => slider.addEventListener("input", update));
    show(figure, ".gl-slide");
    update();
  });

  // ---- MCP: one question, message by message
  document.querySelectorAll(".gl-mcp").forEach(function (figure) {
    const words = play(figure);
    const lines = all(figure, ".gl-wires li");
    const button = on(figure, "[data-do]");
    let step = 0;

    const go = function (k) {
      step = k;
      lines.forEach(function (line, n) {
        line.classList.toggle("is-on", n === k);
        line.classList.toggle("is-ahead", n > k);
      });
      on(figure, ".gl-says").textContent = words.steps[k].says;
      on(figure, ".gl-wire code").textContent = words.steps[k].wire;
      button.textContent = k === lines.length - 1 ? words.again : words.next;
    };

    lines.forEach((line, k) => line.firstElementChild.addEventListener("click", () => go(k)));
    button.addEventListener("click", () => go((step + 1) % lines.length));
    show(figure, ".gl-buttons");
    go(0);
  });

  // ---- structured output: five likeliest tokens and what the grammar allows
  document.querySelectorAll(".gl-json").forEach(function (figure) {
    const data = load(figure);
    const words = play(figure);
    const rows = all(figure, ".gl-bars p");
    const slider = on(figure, "input");
    const visible = (token) => token.replace(/ /g, "␣").replace(/\n/g, "↵");
    let kind = "without";

    const update = function () {
      const steps = data[kind];
      const k = Number(slider.value) - 1;
      const step = steps[k];
      const typed = on(figure, ".gl-typed");
      typed.replaceChildren(
        steps
          .slice(0, k)
          .map((one) => one.pick)
          .join("")
          .trimStart(),
        make("b", step.pick)
      );
      tell(figure, "step", number(k + 1));
      bars(
        rows,
        step.top.map(([token, share, allowed]) => [visible(token), share, allowed ? "is-allowed" : "is-forbidden"])
      );
      on(figure, ".gl-says").textContent = fill(words.says, { allowed: number(step.n), pick: visible(step.pick), chance: step.p < 0.01 ? words.under : percent(step.p, step.p < 9.5 ? 2 : 0) });
    };

    choice(figure, function (one) {
      kind = one.kind;
      slider.max = data[kind].length;
      slider.value = 1;
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });

  // ---- prompt caching: a changed part takes everything below it out of the cache
  document.querySelectorAll(".gl-prompt").forEach(function (figure) {
    const words = play(figure);
    const parts = all(figure, ".gl-parts button");
    const sizes = parts.map((part) => Number(part.dataset.tokens));
    const last = parts.length - 1;

    const change = function (k) {
      const sum = (from, to) => sizes.slice(from, to).reduce((a, b) => a + b, 0);
      const read = sum(0, k);
      const anew = sum(k, last);
      parts.forEach(function (part, n) {
        part.classList.toggle("is-kept", n < k);
        part.setAttribute("aria-pressed", n === k);
        part.querySelector("small").textContent = n < k ? words.kept : n === k ? words.changed : words.after;
      });
      tell(figure, "read", number(read));
      tell(figure, "anew", number(anew + sizes[last]));
      tell(figure, "price", percent((100 * (0.1 * read + 1.25 * anew + sizes[last])) / sum(0), 0));
    };

    parts.forEach((part, k) => part.addEventListener("click", () => change(k)));
    change(last);
  });

  // ---- test-time compute: a vote and a check over n attempts
  // a chance close to one is not rounded up to certainty
  const sure = (share) => (share > 99.99 ? "> " + percent(99.99, 2) : percent(share, share > 99.9 ? 2 : share > 99 || share < 1 ? 1 : 0));
  document.querySelectorAll(".gl-tries").forEach(function (figure) {
    const words = play(figure);
    const sliders = all(figure, "input");

    const update = function () {
      const p = Number(sliders[0].value) / 100;
      const n = 2 * Number(sliders[1].value) + 1;
      // the chance of k right attempts, one from another
      let part = (1 - p) ** n;
      let vote = 0;
      for (let k = 0; k <= n; k++) {
        if (k > n / 2) vote += part;
        part *= (((n - k) / (k + 1)) * p) / (1 - p);
      }
      const tries = Array.from({ length: n }, () => Math.random() < p);
      const right = tries.filter(Boolean).length;
      tell(figure, "chance", percent(100 * p, 0));
      tell(figure, "tries", number(n));
      tell(figure, "vote", sure(100 * vote));
      tell(figure, "check", sure(100 * (1 - (1 - p) ** n)));
      on(figure, ".gl-attempts").replaceChildren(...tries.map((one) => make("i", "", one ? "is-on" : "")));
      on(figure, ".gl-says").textContent = fill(right > n / 2 ? words.won : words.lost, { right: number(right), n: number(n) });
    };

    sliders.forEach((slider) => slider.addEventListener("input", update));
    on(figure, "[data-do]").addEventListener("click", update);
    show(figure, ".gl-slide", ".gl-buttons");
    update();
  });

  // ---- GRPO: the grades of a group and the push each answer gets
  document.querySelectorAll(".gl-grpo").forEach(function (figure) {
    const words = play(figure);
    const answers = all(figure, "button");

    const update = function () {
      const grades = answers.map((one) => Number(one.getAttribute("aria-pressed") === "true"));
      const right = grades.reduce((a, b) => a + b, 0);
      const mean = right / grades.length;
      const spread = Math.sqrt(mean * (1 - mean));
      answers.forEach(function (one, k) {
        const push = spread ? (grades[k] - mean) / spread : 0;
        const bar = one.querySelector("b");
        bar.style.width = (50 * Math.abs(push)) / 2.65 + "%";
        bar.style.left = push < 0 ? 50 - (50 * Math.abs(push)) / 2.65 + "%" : "50%";
        one.querySelector("small").textContent = (push < 0 ? "\u2212" : push > 0 ? "+" : "") + number(Math.abs(push), push ? 2 : 0);
      });
      on(figure, ".gl-says").textContent = fill(spread ? words.says : right ? words.easy : words.hard, { right: number(right) });
    };

    answers.forEach((one) =>
      one.addEventListener("click", function () {
        one.setAttribute("aria-pressed", one.getAttribute("aria-pressed") !== "true");
        update();
      })
    );
    update();
  });

  // ---- number formats: the bits of a number
  document.querySelectorAll(".gl-bits").forEach(function (figure) {
    const words = play(figure);
    const switches = on(figure, ".gl-switches");
    // bits of the exponent, bits of the mantissa, and the largest number where no infinity is kept
    const formats = { FP32: [8, 23], BF16: [8, 7], FP16: [5, 10], FP8: [4, 3, 448], FP4: [2, 1, 6] };
    const chosen = { value: "3.14159265", format: "BF16" };
    let bits = [];

    const largest = ([e, m, top]) => top || (2 - 2 ** -m) * 2 ** (2 ** (e - 1) - 1);
    const encode = function (value, format) {
      const [e, m, top] = format;
      const bias = 2 ** (e - 1) - 1;
      let power = Math.max(value ? Math.floor(Math.log2(value)) : 1 - bias, 1 - bias);
      const scaled = value / 2 ** (power - m);
      let whole = Math.floor(scaled);
      const rest = scaled - whole;
      if (rest > 0.5 || (rest === 0.5 && whole % 2)) whole += 1;
      if (whole === 2 ** (m + 1)) {
        whole /= 2;
        power += 1;
      }
      let exponent = whole < 2 ** m ? 0 : power + bias;
      let mantissa = whole % 2 ** m;
      if (whole * 2 ** (power - m) > largest(format)) {
        exponent = 2 ** e - 1;
        mantissa = top ? (e === 4 ? 6 : 1) : 0;
      }
      return [0].concat(...[[exponent, e], [mantissa, m]].map(([part, size]) => Array.from({ length: size }, (_, k) => Math.floor(part / 2 ** (size - 1 - k)) % 2)));
    };
    const decode = function (list, [e, m, top]) {
      const read = (part) => part.reduce((sum, bit) => 2 * sum + bit, 0);
      const exponent = read(list.slice(1, e + 1));
      const mantissa = read(list.slice(e + 1));
      const sign = list[0] ? -1 : 1;
      if (exponent === 2 ** e - 1 && (!top || (e === 4 && mantissa === 7))) return mantissa ? NaN : sign * Infinity;
      return sign * (exponent ? (1 + mantissa / 2 ** m) * 2 ** (exponent - 2 ** (e - 1) + 1) : (mantissa / 2 ** m) * 2 ** (2 - 2 ** (e - 1)));
    };
    const plain = (value) => (value < 0 ? "\u2212" : "") + number(Math.abs(value), Math.min(7, Math.max(0, 6 - Math.floor(Math.log10(Math.abs(value) || 1))))).replace(/([.,]\d*?)0+$/, "$1").replace(/[.,]$/, "");
    const written = function (value) {
      if (Number.isNaN(value)) return "NaN";
      if (!Number.isFinite(value)) return value < 0 ? "−∞" : "∞";
      if (!value || (Math.abs(value) >= 1e-3 && Math.abs(value) < 1e6)) return plain(value);
      const power = Number(value.toExponential(3).split("e")[1]);
      return plain(Number((value / 10 ** power).toFixed(3))) + "·10" + String(power).replace(/./g, (one) => (one === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[one]));
    };

    const update = function () {
      const format = formats[chosen.format];
      const wanted = Number(chosen.value);
      const kept = decode(bits, format);
      switches.replaceChildren(
        ...bits.map(function (bit, k) {
          const one = make("button", String(bit), k ? (k <= format[0] ? "is-exponent" : "is-mantissa") : "is-sign");
          one.type = "button";
          one.addEventListener("click", function () {
            bits[k] = 1 - bits[k];
            update();
            switches.children[k].focus();
          });
          return one;
        })
      );
      const off = (100 * Math.abs(kept - wanted)) / wanted;
      tell(figure, "kept", written(kept));
      tell(figure, "off", Number.isFinite(off) ? (off < 0.0001 ? words.none : off > 999 ? words.much : percent(off, off < 0.095 ? 3 : off < 9.5 ? 1 : 0)) : words.much);
      tell(figure, "most", written(largest(format)));
    };

    chosenIn(figure, function (what, kind) {
      chosen[what] = kind;
      bits = encode(Number(chosen.value), formats[chosen.format]);
      update();
    });
  });

  // ---- GGUF: the size of a file and the memory it takes
  document.querySelectorAll(".gl-gguf").forEach(function (figure) {
    const words = play(figure);
    const levels = figure.dataset.levels.split("|").map((one) => one.split(" "));
    const slider = on(figure, "input");
    let billions = 8.03;

    const update = function () {
      const [name, bits] = levels[slider.value];
      const size = (billions * bits) / 8;
      const short = (value) => fill(words.size, { size: number(value, value < 99.5 ? 1 : 0) });
      tell(figure, "level", name);
      tell(figure, "file", short(size));
      tell(figure, "bits", number(Number(bits), 1));
      tell(figure, "less", bits < 15 ? fill(words.times, { times: number(16 / bits, 1) }) : "–");
      all(figure, ".gl-memory p").forEach(function (row) {
        const fits = size < Number(row.dataset.memory);
        row.classList.toggle("is-over", !fits);
        row.querySelector("b").style.width = Math.min(100, (100 * size) / row.dataset.memory) + "%";
        row.querySelector("small").textContent = fits ? percent((100 * size) / row.dataset.memory, 0) : words.over;
      });
    };

    choice(figure, function (one) {
      billions = Number(one.kind);
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
    update();
  });

  // ---- activation functions: the value and the slope
  document.querySelectorAll(".gl-act").forEach(function (figure) {
    const slider = on(figure, "input");
    const sigmoid = (x) => 1 / (1 + Math.exp(-x));
    // the normal distribution, Abramowitz and Stegun 26.2.17
    const below = function (x) {
      const t = 1 / (1 + 0.2316419 * Math.abs(x));
      const tail = (Math.exp(-(x * x) / 2) / Math.sqrt(2 * Math.PI)) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
      return x < 0 ? tail : 1 - tail;
    };
    const functions = { relu: (x) => Math.max(0, x), gelu: (x) => x * below(x), silu: (x) => x * sigmoid(x), sigmoid };
    const place = (x, y) => `${(300 + 75 * x).toFixed(1)} ${(200 - 50 * y).toFixed(1)}`;
    const signedTo = (value) => (value < -0.005 ? "\u2212" : "") + number(Math.abs(value), 2);
    let kind = "relu";

    const update = function () {
      const f = functions[kind];
      const x = Number(slider.value) / 10;
      const slope = kind === "relu" ? Number(x > 0) : (f(x + 1e-3) - f(x - 1e-3)) / 2e-3;
      const curve = Array.from({ length: 161 }, (_, k) => k / 20 - 4);
      on(figure, ".gl-shape").setAttribute("d", "M" + curve.map((at) => place(at, f(at))).join("L"));
      const reach = 1.1 / Math.hypot(1, slope);
      on(figure, ".gl-tangent").setAttribute("d", `M${place(x - reach, f(x) - slope * reach)}L${place(x + reach, f(x) + slope * reach)}`);
      const [cx, cy] = place(x, f(x)).split(" ");
      const dot = on(figure, "circle");
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
      tell(figure, "x", (x < 0 ? "\u2212" : "") + number(Math.abs(x), 1));
      tell(figure, "value", signedTo(f(x)));
      tell(figure, "slope", signedTo(slope));
    };

    choice(figure, function (one) {
      kind = one.kind;
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });

  // ---- distillation: what the teacher thinks of a digit
  document.querySelectorAll(".gl-digits").forEach(function (figure) {
    const data = load(figure);
    const rows = all(figure, ".gl-bars p");
    const slider = on(figure, "input");
    let one = data[0];

    all(figure, "canvas").forEach(function (canvas, k) {
      const pen = canvas.getContext("2d");
      data[k].pixels.forEach(function (ink, at) {
        pen.fillStyle = `rgba(20, 20, 24, ${ink / 16})`;
        pen.fillRect(at % 8, Math.floor(at / 8), 1, 1);
      });
    });

    const update = function () {
      const heat = Number(slider.value) / 2;
      const top = Math.max(...one.z);
      const weights = one.z.map((z) => Math.exp((z - top) / heat));
      const sum = weights.reduce((a, b) => a + b, 0);
      bars(
        rows,
        weights.map((weight, k) => [String(k), (100 * weight) / sum, k === one.is ? "is-true" : ""])
      );
      tell(figure, "temperature", number(heat, 1));
      tell(figure, "label", String(one.is));
    };

    choice(figure, function (button) {
      one = data[button.kind];
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });

  // ---- Muon: the strength of the directions of one gradient
  document.querySelectorAll(".gl-muon").forEach(function (figure) {
    const data = load(figure);
    const columns = all(figure, ".gl-columns i");
    const slider = on(figure, "input");

    const update = function () {
      const step = Number(slider.value);
      columns.forEach((column, k) => (column.style.height = Math.max(0.6, (100 * data.values[step][k]) / 1.25) + "%"));
      tell(figure, "steps", number(step));
      tell(figure, "share", percent(100 * data.share[step], data.share[step] < 0.095 ? 1 : 0));
    };

    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
    update();
  });

  // ---- diffusion: points on their way from noise to a drawing
  document.querySelectorAll(".gl-noise").forEach(function (figure) {
    const picture = on(figure, "svg");
    const slider = on(figure, "input");
    const frames = {};
    ["diffusion", "flow"].forEach((kind) => (frames[kind] = Uint8Array.from(atob(figure.dataset[kind]), (one) => one.charCodeAt(0))));
    const count = frames.flow.length / 42;
    const dots = Array.from({ length: count }, () => svg("circle", { r: 3 }));
    let kind = "diffusion";
    let clock = 0;
    picture.append(...dots);

    const update = function () {
      const step = Number(slider.value);
      const at = (k) => (frames[kind][2 * count * step + k] / 255) * 5.6 - 2.8;
      dots.forEach(function (dot, k) {
        dot.setAttribute("cx", (300 + 74 * at(2 * k)).toFixed(1));
        dot.setAttribute("cy", (200 + 74 * at(2 * k + 1)).toFixed(1));
      });
      tell(figure, "noise", number(2 * step));
    };
    const stop = () => window.clearInterval(clock);

    choice(figure, function (one) {
      kind = one.kind;
      update();
    });
    slider.addEventListener("input", function () {
      stop();
      update();
    });
    on(figure, "[data-do]").addEventListener("click", function () {
      stop();
      slider.value = 0;
      update();
      clock = window.setInterval(function () {
        slider.value = Number(slider.value) + 1;
        update();
        if (Number(slider.value) === 20) stop();
      }, 90);
    });
    show(figure, ".gl-slide", ".gl-buttons");
  });

  // ---- shared by the pictures of the fifth batch
  const barsTo = (rows, items, digits) =>
    rows.forEach(function (row, k) {
      const [name, share, className] = items[k] || ["", 0];
      row.className = className || "";
      row.querySelector("span").textContent = name;
      row.querySelector("b").style.width = share + "%";
      row.querySelector("small").textContent = digits === undefined ? percent(share, share < 9.5 && share >= 0.05 ? 1 : 0) : number(share / 100, digits);
    });

  // ---- a transformer: what GPT-2 would say after each of its blocks
  document.querySelectorAll(".gl-lens").forEach(function (figure) {
    const data = load(figure);
    const words = play(figure);
    const rows = all(figure, ".gl-bars p");
    const slider = on(figure, "input");
    let kind = 0;

    const update = function () {
      const block = Number(slider.value);
      barsTo(rows, data[kind].blocks[block - 1]);
      on(figure, ".gl-asked b").textContent = data[kind].text + "…";
      on(figure, ".gl-says").textContent = words.says[kind].filter((one) => one.from <= block).pop().text;
      tell(figure, "block", number(block));
    };

    choice(figure, function (one) {
      kind = Number(one.kind);
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });

  // ---- self-attention: the chosen word and the words it looks at
  document.querySelectorAll(".gl-self").forEach(function (figure) {
    const data = load(figure);
    const words = play(figure);
    const rows = all(figure, ".gl-bars p");
    const line = on(figure, ".gl-chips");
    let kind = 0;

    const look = function (from) {
      const one = data[kind];
      const shares = one.a[from];
      Array.from(line.children).forEach(function (word, k) {
        word.style.setProperty("--share", Math.min(75, shares[k] * 1.4) + "%");
        word.setAttribute("aria-pressed", k === from);
      });
      const best = one.words.map((word, k) => [word.replace(".", ""), shares[k]]).sort((a, b) => b[1] - a[1]);
      barsTo(rows, best);
      on(figure, ".gl-says").textContent = one.words[from] === "it" ? words.says[kind] : fill(words.other, { word: one.words[from].replace(".", "") });
    };

    choice(figure, function (chosen) {
      kind = Number(chosen.kind);
      line.replaceChildren(
        ...data[kind].words.map(function (word, k) {
          const button = make("button", word);
          button.type = "button";
          button.addEventListener("click", () => look(k));
          return button;
        })
      );
      look(data[kind].words.indexOf("it"));
    });
  });

  // ---- tokens: one text as four models see it
  document.querySelectorAll(".gl-token").forEach(function (figure) {
    const data = load(figure);
    const chosen = {};

    chosenIn(figure, function (what, kind) {
      chosen[what] = Number(kind);
      if (chosen.text === undefined || chosen.by === undefined) return;
      const model = data.by[chosen.by];
      const [pieces, ids] = model.texts[chosen.text];
      on(figure, ".gl-chips").replaceChildren(
        ...pieces.map(function (piece, k) {
          const chip = make("span", "", Array.isArray(piece) ? "is-bytes" : "");
          chip.append(make("b", Array.isArray(piece) ? piece.join(" ") : piece.replace(/ /g, "␣")), make("small", String(ids[k])));
          return chip;
        })
      );
      tell(figure, "tokens", number(pieces.length));
      tell(figure, "signs", number(Array.from(data.texts[chosen.text]).length / pieces.length, 1));
      tell(figure, "size", number(1000 * Math.round(model.size / 1000)));
    });
  });

  // ---- embeddings: a map of words, and the nearest ones to the chosen
  document.querySelectorAll(".gl-stars").forEach(function (figure) {
    const near = load(figure);
    const words = all(figure, ".gl-sky button");
    const sky = on(figure, ".gl-sky svg");
    const rows = all(figure, ".gl-bars p");
    let chosen = words.findIndex((word) => word.classList.contains("is-on"));

    const choose = function (k) {
      chosen = k;
      const box = sky.getBoundingClientRect();
      const place = function (word) {
        const one = word.getBoundingClientRect();
        return [(100 * (one.left + one.width / 2 - box.left)) / box.width, (100 * (one.top + one.height / 2 - box.top)) / box.height];
      };
      const [x1, y1] = place(words[k]);
      const close = near[k].map((one) => one[0]);
      words.forEach(function (word, n) {
        word.classList.toggle("is-on", n === k);
        word.classList.toggle("is-near", close.includes(n));
        word.setAttribute("aria-pressed", n === k);
      });
      sky.replaceChildren(
        ...close.map(function (n) {
          const [x2, y2] = place(words[n]);
          return svg("path", { d: `M${x1.toFixed(1)} ${y1.toFixed(1)}L${x2.toFixed(1)} ${y2.toFixed(1)}` });
        })
      );
      barsTo(rows, near[k].map(([n, close]) => [words[n].textContent, 100 * close]), 2);
      tell(figure, "word", words[k].textContent);
    };

    words.forEach((word, k) => word.addEventListener("click", () => choose(k)));
    window.addEventListener("resize", () => choose(chosen));
    choose(chosen);
  });

  // ---- gradient descent: forty steps over two valleys
  document.querySelectorAll(".gl-descent").forEach(function (figure) {
    const words = play(figure);
    const sliders = all(figure, "input");
    const height = (x) => x ** 4 / 4 - x * x + 0.35 * x;
    const slope = (x) => x ** 3 - 2 * x + 0.35;
    const place = (x) => [300 + 125 * x, 212 - 50 * (height(x) + 1.6)];
    const curve = Array.from({ length: 121 }, (_, k) => place((k - 60) / 25).map((one) => one.toFixed(1)).join(" "));
    on(figure, ".gl-shape").setAttribute("d", "M" + curve.join("L"));
    on(figure, ".gl-axis").setAttribute("d", "M0 224H600");

    const ending = function (path, rate) {
      const last = path[path.length - 1];
      if (Math.abs(last) > 3) return ["away", path.length - 1];
      const there = path.findIndex((_, k) => path.slice(k).every((x) => Math.abs(slope(x)) < 0.03));
      if (there >= 0) return [last < 0 ? "deep" : last > 1 ? "shallow" : "top", there];
      return [rate > 30 || slope(last) * slope(path[path.length - 2]) < 0 ? "jumps" : "walks", 40];
    };

    const update = function () {
      const [rate, start] = sliders.map((slider) => Number(slider.value));
      const path = [start / 10];
      while (path.length < 41 && Math.abs(path[path.length - 1]) < 3) path.push(path[path.length - 1] - (rate / 100) * slope(path[path.length - 1]));
      const seen = path.filter((x) => Math.abs(x) <= 2.4).map(place);
      const [end, steps] = ending(path, rate);
      on(figure, "g").replaceChildren(
        svg("path", { d: "M" + seen.map((one) => one.map((part) => part.toFixed(1)).join(" ")).join("L") }),
        ...seen.map(([cx, cy], k) => svg("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: k ? 3 : 4.5 }))
      );
      const ball = on(figure, ".gl-ball");
      const [cx, cy] = seen[seen.length - 1];
      ball.setAttribute("cx", cx);
      ball.setAttribute("cy", cy);
      ball.classList.toggle("is-away", end === "away");
      tell(figure, "rate", number(rate / 100, 2));
      tell(figure, "start", (start < 0 ? "\u2212" : "") + number(Math.abs(start) / 10, 1));
      on(figure, ".gl-says").textContent = fill(words[end], { steps: number(steps) });
    };

    sliders.forEach((slider) => slider.addEventListener("input", update));
    show(figure, ".gl-slide");
    update();
  });

  // ---- overfitting: a curve that bends more and more
  document.querySelectorAll(".gl-fit").forEach(function (figure) {
    const data = load(figure);
    const words = play(figure);
    const slider = on(figure, "input");

    const update = function () {
      const degree = Number(slider.value);
      const one = data[degree - 1];
      on(figure, ".gl-shape").setAttribute("d", one.path);
      tell(figure, "degree", number(degree));
      tell(figure, "seen", number(one.seen, 2));
      tell(figure, "unseen", number(one.new, one.new > 100 ? 0 : 2));
      on(figure, ".gl-says").textContent = words.says[degree < 3 ? 0 : degree < 8 ? 1 : degree < 10 ? 2 : 3];
    };

    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
    update();
  });

  // ---- top-p: which tokens stay and how the chances are shared out again
  document.querySelectorAll(".gl-nucleus").forEach(function (figure) {
    const data = load(figure);
    const rows = all(figure, ".gl-bars p");
    const slider = on(figure, "input");
    let kind = 0;

    const update = function () {
      const one = data[kind];
      const k = Number(slider.value) - 1;
      const [count, mass] = [one.count[k], one.mass[k]];
      const items = one.top.map(([name, share], n) => [name, n < count ? (100 * share) / mass : 0, n < count ? "" : "is-out"]);
      const rest = count > 8 ? 100 - items.reduce((sum, item) => sum + item[1], 0) : 0;
      barsTo(rows, items.concat([[on(rows[8], "span").textContent, rest, count > 8 ? "is-rest" : "is-rest is-out"]]));
      on(figure, ".gl-asked b").textContent = one.text + "…";
      tell(figure, "p", number((k + 1) / 20, 2));
      tell(figure, "kept", number(count));
      tell(figure, "cut", number(50257 - count));
    };

    choice(figure, function (one) {
      kind = Number(one.kind);
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });

  // ---- beam search: the candidates of a step and the ones that stay
  document.querySelectorAll(".gl-beam").forEach(function (figure) {
    const data = load(figure);
    const slider = on(figure, "input");
    const chosen = {};

    const update = function () {
      if (chosen.text === undefined || chosen.width === undefined) return;
      const one = data[chosen.text];
      const step = Number(slider.value);
      const visible = (text) => text.replace(/\n/g, "↵");
      on(figure, ".gl-paths").style.setProperty("--rows", 3 * chosen.width);
      on(figure, ".gl-paths").replaceChildren(
        ...one.width[chosen.width][step - 1].map(function ([before, token, share, kept]) {
          const line = make("li", "", kept ? "is-on" : "");
          const text = make("span", one.text + visible(before));
          text.append(make("b", visible(token)));
          line.append(text, make("small", percent(share, share < 0.0995 ? 3 : share < 0.995 ? 2 : 1)));
          return line;
        })
      );
      tell(figure, "step", number(step));
    };

    chosenIn(figure, function (what, kind) {
      chosen[what] = Number(kind);
      update();
    });
    slider.addEventListener("input", update);
    show(figure, ".gl-slide");
  });
})();
