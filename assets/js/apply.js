// The form under a job (_includes/apply.liquid): the captcha of Cloudflare, sending without leaving the page, and the answer.
(function () {
  const box = document.querySelector(".job-apply");
  if (!box) return;
  const form = box.querySelector("form");
  const button = form.querySelector("button");
  const cv = form.elements.cv;
  const words = button.textContent;
  const most = 5 * 1024 * 1024;
  // On this computer Cloudflare's key for tests, which lets everybody through
  const key = ["localhost", "127.0.0.1"].includes(location.hostname) ? "1x00000000000000000000AA" : form.dataset.captcha;
  let captcha;

  function show(id, why) {
    box.querySelector("#failed span").textContent = why || "Please try once more.";
    box.querySelectorAll(".job-note").forEach((note) => note.classList.toggle("on", note.id === id));
    const note = box.querySelector("#" + id);
    note.focus({ preventScroll: true });
    note.scrollIntoView({ block: "center" });
  }

  // The captcha is loaded when the reader comes near the form
  new IntersectionObserver(
    (seen, watch) => {
      if (!seen.some((one) => one.isIntersecting)) return;
      watch.disconnect();
      const script = document.createElement("script");
      script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
      script.async = true;
      script.onload = () => {
        const theme = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
        captcha = window.turnstile.render(box.querySelector(".job-captcha"), { sitekey: key, action: "apply", theme: theme, size: "flexible" });
      };
      document.head.append(script);
    },
    { rootMargin: "800px" }
  ).observe(form);

  cv.addEventListener("change", () => cv.setCustomValidity(cv.files[0] && cv.files[0].size > most ? "Please choose a file of up to 5 MB." : ""));

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const data = new FormData(form);
    if (!data.get("cf-turnstile-response")) {
      show("failed", "The check that you are a person has not finished.");
      return;
    }
    button.disabled = true;
    button.textContent = "Sending";
    fetch(form.action, { method: "POST", body: data })
      .then(
        (answer) => answer.status,
        () => 0
      )
      .then((status) => {
        button.disabled = false;
        button.textContent = words;
        if (status === 204) {
          form.hidden = true;
          // Google learns that an application has gone, not what it says (_includes/scripts/count.liquid)
          if (window.gtag) window.gtag("event", "job_application");
          show("sent");
          return;
        }
        if (captcha) window.turnstile.reset(captcha);
        show("failed", { 415: "The CV has to be a PDF or a Word file.", 429: "Please wait a minute and try once more." }[status]);
      });
  });
})();
