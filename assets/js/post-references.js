// Fold a post's "References" section, and "Further reading" where there is one, into <details> elements,
// closed by default. Without JavaScript the lists simply stay open. A link to #references (the table of
// contents has one) opens it. The ids of the headings are the same in every language of the blog.
(function () {
  function fold() {
    const root = document.getElementById("markdown-content");
    if (!root) return;
    root.querySelectorAll("h2").forEach(function (heading) {
      const reading = heading.id === "further-reading";
      if (heading.id !== "references" && !reading) return;

      const details = document.createElement("details");
      details.className = "post-references";
      details.id = heading.id + "-section";
      const summary = document.createElement("summary");
      const body = document.createElement("div");
      body.className = "post-references-body";

      // the section ends at the next heading, or at the post's cite block (_includes/post_cite.liquid) after it;
      // of the further reading only its list is folded, what follows stays in the text
      let node = heading.nextSibling;
      while (node && !(node.nodeType === Node.ELEMENT_NODE && (node.tagName === "H2" || node.matches("details.cite")))) {
        const next = node.nextSibling;
        body.appendChild(node);
        node = reading && node.nodeName === "UL" ? null : next;
      }

      heading.parentNode.insertBefore(details, heading);
      summary.appendChild(heading);
      const count = body.querySelectorAll("li").length;
      if (count > 0) {
        const note = document.createElement("span");
        note.className = "post-references-count";
        note.textContent = document.documentElement.lang === "en" && !reading ? count + (count === 1 ? " source" : " sources") : count;
        summary.appendChild(note);
      }
      details.appendChild(summary);
      details.appendChild(body);
    });
  }

  function openTarget() {
    if (!location.hash) return;
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    const details = target && target.closest("details.post-references");
    if (details && !details.open) {
      details.open = true;
      target.scrollIntoView();
    }
  }

  function start() {
    fold();
    openTarget();
    window.addEventListener("hashchange", openTarget);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
