// The shelf of the course at the end of a lesson (_includes/course_shelf.liquid): one book is open, and the mouse, the
// arrow keys, a tap or a swipe opens another one. Without this script every book is a link to its lesson.
(function () {
  const phone = window.matchMedia("(max-width: 767.98px)");

  document.querySelectorAll(".course-shelf").forEach(function (shelf) {
    const row = shelf.querySelector(".shelf-row");
    const books = Array.from(row.children);
    const notes = Array.from(shelf.querySelectorAll(".shelf-note"));
    let current = books.findIndex((book) => book.classList.contains("is-open"));
    let pause = null;

    function open(next) {
      if (next === current) return;
      [books, notes].forEach(function (list) {
        list[current].classList.remove("is-open");
        list[next].classList.add("is-open");
      });
      current = next;
    }

    // Only a mouse that really moves opens a book, for the shelf also slides under a mouse at rest. The short pause
    // lets the mouse cross the shelf without opening every book on the way.
    let last = "";
    row.addEventListener("pointermove", function (event) {
      const place = event.clientX + "," + event.clientY;
      if (event.pointerType !== "mouse" || phone.matches || place === last) return;
      last = place;
      const next = books.indexOf(event.target.closest(".shelf-book"));
      clearTimeout(pause);
      if (next >= 0 && next !== current) pause = setTimeout(() => open(next), 60);
    });
    row.addEventListener("pointerleave", () => clearTimeout(pause));

    books.forEach(function (book, number) {
      const link = book.firstElementChild;
      link.addEventListener("focus", function () {
        if (link.matches(":focus-visible")) open(number);
      });
      // by touch the first tap opens the book and the second one the lesson
      link.addEventListener("click", function (event) {
        if (number === current) return;
        event.preventDefault();
        open(number);
        if (phone.matches) book.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
      });
    });

    row.addEventListener("keydown", function (event) {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      const next = current + step;
      if (!step || !books[next]) return;
      event.preventDefault();
      books[next].firstElementChild.focus();
      open(next);
    });

    // on a phone the book in the middle of the screen is the open one
    if (phone.matches) {
      const book = books[current];
      row.scrollLeft = book.offsetLeft - row.offsetLeft - (row.clientWidth - book.offsetWidth) / 2;
    }
    let rest = null;
    row.addEventListener(
      "scroll",
      function () {
        if (!phone.matches) return;
        clearTimeout(rest);
        rest = setTimeout(function () {
          const middle = row.scrollLeft + row.clientWidth / 2 + row.offsetLeft;
          const away = books.map((book) => Math.abs(book.offsetLeft + book.offsetWidth / 2 - middle));
          open(away.indexOf(Math.min(...away)));
        }, 60);
      },
      { passive: true }
    );
  });
})();
