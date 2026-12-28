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
})();
