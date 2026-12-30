// Every picture that stands on its own in a post becomes a numbered figure with a caption: the chart's title for a
// plot made by the notebook, the first sentence of the description for a drawn figure. The light and dark versions of
// one figure share a number. Covers, icons and pictures inside text are left alone. A film (<video class="tfs-figure">)
// is a figure too, with its description in aria-label.
(function () {
  const content = document.querySelector(".post-page .post-content");
  if (!content) return;
  const NUMBER = document.documentElement.lang === "ru" ? "Рис. " : "Fig. ";
  const numbers = {};
  let count = 0;

  function caption(img) {
    const alt = (img.getAttribute("alt") || img.getAttribute("aria-label") || "").trim();
    if (!alt) return "";
    if (img.classList.contains("tfs-output")) return alt;
    const match = alt.match(/^[\s\S]*?[.!?](?=\s|$)/);
    const first = match ? match[0] : alt;
    return first.length > 180 ? first.slice(0, 177).replace(/\s\S*$/, "") + "…" : first;
  }

  const seen = [];
  content.querySelectorAll("p > img, p > picture, p > video").forEach(function (node) {
    const holder = node.parentElement;
    if (seen.indexOf(holder) !== -1) return;
    seen.push(holder);
    const pictures = Array.prototype.every.call(holder.children, function (child) {
      return ["IMG", "PICTURE", "VIDEO"].indexOf(child.tagName) !== -1;
    });
    if (!pictures || holder.textContent.trim() !== "") return; // a picture inside a sentence
    const img = node.tagName === "PICTURE" ? node.querySelector("img") : node;
    if (!img || img.closest(".post-cover")) return;
    const key = (img.getAttribute("src") || "").replace(/-(light|dark)(\.\w+)(\?.*)?$/, "$2");
    if (!numbers[key]) {
      count += 1;
      numbers[key] = count;
    }
    const figure = document.createElement("figure");
    figure.className = "post-figure";
    if (holder.children.length === 1 && img.classList.contains("tfs-dark")) figure.classList.add("tfs-dark");
    if (holder.children.length === 1 && img.classList.contains("tfs-light")) figure.classList.add("tfs-light");
    holder.parentNode.insertBefore(figure, holder);
    figure.appendChild(holder);
    const text = caption(img);
    const label = document.createElement("figcaption");
    const number = document.createElement("b");
    number.textContent = NUMBER + numbers[key];
    label.appendChild(number);
    if (text) label.appendChild(document.createTextNode(text));
    figure.appendChild(label);
  });

  // Films are silent and play in a loop, like a GIF, while they are on the screen. The film of the other theme is hidden,
  // so it is neither played nor downloaded. A person who asked the system for less motion starts a film with its buttons.
  const films = content.querySelectorAll("video.tfs-figure");
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    films.forEach(function (film) {
      film.controls = true;
    });
  } else if (films.length) {
    const screen = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        const film = entry.target;
        if (!entry.isIntersecting) return film.pause();
        film.muted = true;
        film.play().catch(function (error) {
          if (error.name === "NotAllowedError") film.controls = true; // the browser forbids films to start by themselves
        });
      });
    });
    films.forEach(function (film) {
      screen.observe(film);
    });
  }
})();
