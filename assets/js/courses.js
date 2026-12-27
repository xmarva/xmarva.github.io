// A course's page (_layouts/course.liquid): "About" opens and closes a lesson's description. A closed one can still be
// found by the browser's own search on the page, which then opens it.
(function () {
  var buttons = document.querySelectorAll(".course-more");
  Array.prototype.forEach.call(buttons, function (button) {
    var about = document.getElementById(button.getAttribute("aria-controls"));
    if (!about) return;
    about.setAttribute("hidden", "until-found");
    about.addEventListener("beforematch", function () {
      button.setAttribute("aria-expanded", "true");
    });
    button.addEventListener("click", function () {
      var open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      if (open) about.removeAttribute("hidden");
      else about.setAttribute("hidden", "until-found");
    });
  });
})();
