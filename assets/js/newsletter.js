// The subscription to new articles (_includes/newsletter.liquid). Sends the forms without leaving the page and shows
// how it went. The link in the letter opens /newsletter/#confirm=...: the page then offers the button that confirms.
(function () {
  var box = document.querySelector(".newsletter");
  if (!box) return;

  // the form that a link in the letter leads to; only on /newsletter/
  var confirm = box.querySelector(".newsletter-confirm");

  // which: the form to leave on the page, if any; note: the end of the id of the note to show
  function show(which, note) {
    box.classList.toggle("newsletter-over", !which);
    box.querySelectorAll("form").forEach(function (form) {
      form.classList.toggle("newsletter-off", form !== which);
    });
    box.querySelectorAll(".newsletter-note").forEach(function (one) {
      one.classList.toggle("newsletter-on", one.id === "newsletter-" + note);
      if (one.id === "newsletter-" + note) one.focus({ preventScroll: true });
    });
  }

  box.querySelectorAll("form").forEach(function (form) {
    var button = form.querySelector("button");
    var words = button.textContent;
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      button.disabled = true;
      button.textContent = form.dataset.sending;
      fetch(form.action, { method: "POST", body: new FormData(form), headers: { Accept: "application/json" } })
        .then(
          function (r) {
            return r.status;
          },
          function () {
            return 0;
          }
        )
        .then(function (status) {
          button.disabled = false;
          button.textContent = words;
          if (status === 410) box.classList.remove("newsletter-confirming");
          if (status === 204) {
            // Google learns that someone asked for the letter or confirmed it, not who (scripts/count.liquid)
            if (window.gtag) gtag("event", form === confirm ? "sign_up" : "newsletter_request", { method: "newsletter" });
            show(null, form.dataset.done);
          } else if (status === 410) show(box.querySelector("form"), "stale");
          else show(form, "failed");
        });
    });
  });

  var link = /^#confirm=([\w-]+)$/.exec(location.hash);
  if (confirm && link) {
    confirm.elements.token.value = link[1];
    history.replaceState(null, "", location.pathname);
    box.classList.add("newsletter-confirming");
    show(confirm);
  }
})();
