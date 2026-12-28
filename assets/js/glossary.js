// The glossary: the search field and the order of the list on /glossary/, and the pictures to try on the pages of its
// terms (_includes/glossary/). Without JavaScript the list stands under its topics and the pictures stand still.
(function () {
  // ---- the list
  const tools = document.querySelector(".gl-tools");
  if (tools) {
    const input = tools.querySelector("input");
    const buttons = Array.from(tools.querySelectorAll("button"));
    const none = document.querySelector(".gl-none");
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
  const choice = function (figure, act) {
    const row = figure.querySelector(".gl-choose");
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
})();
