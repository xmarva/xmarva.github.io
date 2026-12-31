// The neuron on the subscription band of the home page (_includes/newsletter.liquid with neuron=true). Weak signals come to
// the cell all the time and add up; when it is full it fires, and the pulse runs along the axon to the button that sends
// new articles by email. Every letter typed into the field and the pointer near the dendrites bring stronger, red signals.
// Plain ES5, as assets/js/neuron.js.
(function () {
  var band = document.querySelector(".newsletter-living");
  if (!band || !window.Neuron) return;
  var field = band.querySelector("input[type=email]");
  var button = band.querySelector("form button");
  var words = band.querySelector(".newsletter-title");
  var still = window.matchMedia("(prefers-reduced-motion: reduce)");
  var narrow = window.matchMedia("(max-width: 767px)"); // the cell lies between the words and the field, _newsletter.scss
  var visible = false;
  var ready = false;
  var idle = 0;
  var touched = 0;

  function plan() {
    var box = band.getBoundingClientRect();
    var pill = button.getBoundingClientRect();
    var title = words.getBoundingClientRect();
    var width = band.clientWidth;
    var height = band.clientHeight;
    var left = pill.left - box.left - 1;
    var right = pill.right - box.left - 1;
    var up = pill.top - box.top - 1;
    var middle = up + pill.height / 2;
    var wide = !narrow.matches;
    var common = { left: 0, top: 0, width: width, height: height };
    if (wide) {
      var x = right + (width - right) * 0.56;
      var y = height * 0.47;
      common.seed = 29;
      common.x = x;
      common.y = y;
      common.radius = 27;
      common.dendrites = [
        [-8, 88, 3],
        [22, 78, 2],
        [-38, 70, 2],
        [-82, 40, 1],
        [-132, 52, 2],
        [58, 46, 2],
        [118, 46, 2],
      ];
      common.free = function (a, b) {
        return a > right + 96 && a < width + 8 && b > -8 && b < height + 8;
      };
      common.root = { x: -24, y: 5 };
      common.fork = { x: right + 70, y: middle + 3 };
      common.leave = { x: -64, y: 20 };
      common.arrive = { x: 58, y: -4 };
      common.ends = [{ x: right + 2, y: middle, leave: { x: -24, y: 2 }, arrive: { x: 24, y: 0 } }];
    } else {
      var under = title.bottom - box.top;
      common.seed = 29;
      common.x = width * 0.36;
      common.y = under + (up - under) * 0.47;
      common.radius = 21;
      common.dendrites = [
        [186, 58, 2],
        [152, 46, 2],
        [218, 40, 2],
        [276, 11, 1],
        [322, 22, 1],
        [104, 17, 1],
      ];
      common.free = function (a, b) {
        return a > -8 && a < left + 20 && b > under + 6 && b < up - 8;
      };
      common.root = { x: 18, y: 3 };
      common.fork = { x: (left + right) / 2 - 9, y: up - 26 };
      common.leave = { x: 70, y: 8 };
      common.arrive = { x: -34, y: -26 };
      common.ends = [{ x: (left + right) / 2, y: up - 2, leave: { x: 7, y: 9 }, arrive: { x: 0, y: -10 } }];
    }
    return common;
  }

  var cell = window.Neuron(band.querySelector("canvas"), plan, {
    // a signal has come to the cell
    receive: function (own) {
      cell.charge = Math.min(1, cell.charge + (own ? 0.11 : 0.06));
      if (cell.charge >= 1) cell.fire();
    },
    // the pulse has come to the button
    arrive: function () {
      button.classList.add("is-lit");
      setTimeout(function () {
        button.classList.remove("is-lit");
      }, 260);
    },
    step: function (seconds) {
      idle -= seconds;
      if (idle > 0) return;
      cell.send(cell.tips[Math.floor(Math.random() * cell.tips.length)], false);
      idle = 0.5 + Math.random() * 0.7;
    },
  });
  cell.charge = 0.4;

  // the tips nearest to the pointer wake; each of them then rests for a while
  function wake(event, amount) {
    var box = band.getBoundingClientRect();
    var now = performance.now();
    if (!ready || still.matches || now - touched < 140) return;
    cell.tips
      .map(function (tip) {
        return { tip: tip, far: Math.hypot(tip.x - event.clientX + box.left, tip.y - event.clientY + box.top) };
      })
      .filter(function (one) {
        return one.far < 90 && now - (one.tip.woken || -1000) > 900;
      })
      .sort(function (a, b) {
        return a.far - b.far;
      })
      .slice(0, amount)
      .forEach(function (one) {
        touched = now;
        one.tip.woken = now;
        cell.send(one.tip, true);
      });
  }
  band.addEventListener("pointermove", function (event) {
    wake(event, 1);
  });
  band.addEventListener("pointerdown", function (event) {
    wake(event, 4);
  });
  field.addEventListener("input", function () {
    if (ready && !still.matches) cell.send(cell.tips[Math.floor(Math.random() * cell.tips.length)], true);
  });

  function run() {
    if (ready) cell.run(visible && !still.matches && !document.hidden);
  }

  // the band changes its size with the window, the button its place when a note opens under it
  var waiting;
  var sizes = new ResizeObserver(function () {
    clearTimeout(waiting);
    waiting = setTimeout(
      function () {
        // after the letter is asked for, a note stands in place of the form: the cell stays as it was
        if (!button.offsetWidth) return;
        ready = true;
        cell.build();
        run();
      },
      ready ? 150 : 0
    );
  });
  sizes.observe(band);
  sizes.observe(button.form.parentNode);
  new MutationObserver(function () {
    if (ready) cell.paint();
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  new IntersectionObserver(function (entries) {
    visible = entries[0].isIntersecting;
    run();
  }).observe(band);
  document.addEventListener("visibilitychange", run);
})();
