// A neuron drawn out of dots on a canvas. Weak signals run along its dendrites to the cell body, which fills with red as
// they add up and fires when it is full; the pulse then runs down the axon to the ends the page has given it.
// The page says where everything is (plan) and what a signal means there (hooks); assets/js/newsletter-neuron.js uses it.
// Plain ES5: the production build minifies the site's scripts with Uglifier.
window.Neuron = function (canvas, plan, hooks) {
  var ctx = canvas.getContext("2d");
  var picture = document.createElement("canvas"); // the cell at rest, drawn once
  var root = document.documentElement;
  var STEP = 3; // pixels between the points of a line
  var seed, scale, at, nodes, axon, ends, dots, body, ink, red, dark;
  var signals = [];
  var born = []; // signals that begin while the others are being moved; they join them after the step
  var flash = 0;
  var last = 0;
  var running = false;
  var cell = { charge: 0, tips: [] }; // charge: how full the cell is, from 0 to 1; tips: where signals can begin

  // the same numbers every time, so that the cell keeps its shape
  function random() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  function between(a, b) {
    return a + (b - a) * random();
  }

  // dots on a round fibre seen from the side: they crowd at its edges, and the light falls from above on the left
  function fibre(x, y, angle, radius, amount) {
    var nx = -Math.sin(angle);
    var ny = Math.cos(angle);
    for (var i = 0; i < amount; i++) {
      var turn = between(-Math.PI / 2, Math.PI / 2);
      var away = Math.sin(turn) * radius;
      var shade = 0.5 + 0.5 * Math.sin(turn) * (nx * 0.5 + ny * 0.8);
      dots.push({ x: x + nx * away + between(-1, 1), y: y + ny * away + between(-1, 1), size: between(0.7, 1.35), alpha: 0.2 + 0.6 * shade });
    }
  }

  // a line through points: `width` gives the radius at each of them
  function thread(from, line, width) {
    line.forEach(function (point, i) {
      var before = line[i - 1] || from;
      var radius = width(i);
      fibre(point.x, point.y, Math.atan2(point.y - before.y, point.x - before.x), radius, 3 + radius * 2.2);
    });
  }

  // a dendrite grows from the cell body, thins out and divides; it stops where the page has something else
  function grow(up, angle, length, radius, divisions) {
    var bend = between(-0.02, 0.02);
    var taper = Math.min(0.1, 3.4 / length);
    for (var gone = 0; gone < length; gone += STEP) {
      bend = (bend + between(-0.012, 0.012)) * 0.95;
      angle += bend;
      var x = nodes[up].x + Math.cos(angle) * STEP;
      var y = nodes[up].y + Math.sin(angle) * STEP;
      if (!at.free(x, y)) break;
      radius += ((divisions ? 1.7 : 0.7) - radius) * taper;
      nodes.push({ x: x, y: y, up: up });
      fibre(x, y, angle, radius, 3 + radius * 1.7);
      up = nodes.length - 1;
    }
    if (gone < length || !divisions) {
      cell.tips.push({ x: nodes[up].x, y: nodes[up].y, node: up });
      return;
    }
    var spread = between(0.28, 0.48);
    grow(up, angle - spread, length * between(0.6, 0.85), radius * 0.85, divisions - 1);
    grow(up, angle + spread * between(0.8, 1.2), length * between(0.6, 0.85), radius * 0.85, divisions - 1);
  }

  // a smooth, slightly wavering line between two places, leaving and arriving in the given directions
  function curve(from, to, leave, arrive) {
    var line = [];
    var count = Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / STEP);
    for (var i = 1; i <= count; i++) {
      var t = i / count;
      var s = 1 - t;
      var sway = Math.sin(t * Math.PI * 3 + from.x) * Math.sin(t * Math.PI) * 4;
      line.push({
        x: s * s * s * from.x + 3 * s * s * t * (from.x + leave.x) + 3 * s * t * t * (to.x + arrive.x) + t * t * t * to.x + sway * 0.5,
        y: s * s * s * from.y + 3 * s * s * t * (from.y + leave.y) + 3 * s * t * t * (to.y + arrive.y) + t * t * t * to.y + sway,
      });
    }
    return line;
  }

  cell.build = function () {
    at = plan();
    seed = at.seed;
    nodes = [{ x: at.x, y: at.y, up: -1 }];
    cell.tips = [];
    dots = [];
    signals = [];
    born = [];
    scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = picture.width = at.width * scale;
    canvas.height = picture.height = at.height * scale;
    canvas.style.width = at.width + "px";
    canvas.style.height = at.height + "px";
    canvas.style.left = at.left + "px";
    canvas.style.top = at.top + "px";

    at.dendrites.forEach(function (way) {
      var angle = (way[0] * Math.PI) / 180;
      nodes.push({ x: at.x + Math.cos(angle) * at.radius * 0.8, y: at.y + Math.sin(angle) * at.radius * 0.8, up: 0 });
      grow(nodes.length - 1, angle, way[1], at.radius * 0.25, way[2]);
    });

    // the axon leaves the cell in sleeves of myelin with gaps between them and divides at the fork
    axon = curve({ x: at.x + at.root.x, y: at.y + at.root.y }, at.fork, at.leave, at.arrive);
    thread(at, axon, function (i) {
      if (i > 8 && i < axon.length - 4 && (i - 8) % 15 > 3) return at.radius * 0.17;
      return Math.max(1.3, at.radius * 0.26 - i);
    });
    ends = at.ends.map(function (end) {
      var line = curve(at.fork, end, end.leave, end.arrive);
      thread(at.fork, line, function () {
        return 0.9;
      });
      for (var i = 0; i < 12; i++) dots.push({ x: end.x + between(-2, 2), y: end.y + between(-2, 2), size: 1.1, alpha: 0.75 });
      return line;
    });

    // the cell body: dots on a ball with a denser nucleus; `full` is the charge at which a dot turns red, from below up
    body = [];
    for (var i = 0; i < 2400; i++) {
      var nucleus = i > 2000;
      var z = between(-1, 1);
      var turn = between(0, Math.PI * 2);
      var x = Math.cos(turn) * Math.sqrt(1 - z * z);
      var y = Math.sin(turn) * Math.sqrt(1 - z * z);
      var size = at.radius * (nucleus ? 0.36 : 1 + 0.1 * Math.sin(turn * 3 + 1));
      body.push({
        x: at.x + x * size * 1.08,
        y: at.y + y * size,
        size: between(0.8, 1.5),
        alpha: nucleus ? 0.75 : 0.7 - 0.22 * (x * 0.5 + y * 0.8),
        full: Math.min(1, 0.06 + 0.94 * (1 - (y + 1) / 2) * between(0.7, 1.15)),
      });
    }
    cell.paint();
  };

  // the colours of the theme and the picture of the cell at rest
  cell.paint = function () {
    var style = getComputedStyle(root);
    dark = root.getAttribute("data-theme") === "dark";
    ctx.fillStyle = style.getPropertyValue("--global-text-color").trim();
    ink = ctx.fillStyle; // as #rrggbb, whatever the style sheet says
    ctx.fillStyle = style.getPropertyValue("--global-theme-color").trim();
    red = ctx.fillStyle;
    var p = picture.getContext("2d");
    p.setTransform(scale, 0, 0, scale, 0, 0);
    p.clearRect(0, 0, at.width, at.height);
    p.fillStyle = ink;
    dots.forEach(function (dot) {
      p.globalAlpha = dot.alpha * (dark ? 0.72 : 0.82);
      p.fillRect(dot.x, dot.y, dot.size, dot.size);
    });
    frame();
  };

  function glow(x, y, radius, alpha) {
    var light = ctx.createRadialGradient(x, y, 0, x, y, radius);
    light.addColorStop(0, red);
    light.addColorStop(1, red + "00"); // the same red, fully transparent
    ctx.globalAlpha = alpha;
    ctx.fillStyle = light;
    ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }

  // a signal is a short comet of dots on its line
  function comet(trail, length, radius, colour, alpha) {
    ctx.fillStyle = colour;
    for (var k = 0; k < length && k < trail.length; k++) {
      var point = trail[trail.length - 1 - k];
      ctx.globalAlpha = alpha * (1 - k / length);
      for (var n = 0; n < 3; n++) {
        var size = 1 + Math.random() * 1.1;
        ctx.fillRect(point.x + (Math.random() - 0.5) * 2 * radius, point.y + (Math.random() - 0.5) * 2 * radius, size, size);
      }
    }
  }

  function frame() {
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.globalAlpha = 1;
    ctx.clearRect(0, 0, at.width, at.height);
    ctx.drawImage(picture, 0, 0, at.width, at.height);
    if (cell.charge > 0.05 || flash > 0) glow(at.x, at.y, at.radius * (1.7 + flash * 1.4), Math.min(0.45, cell.charge * 0.2 + flash * 0.36));
    body.forEach(function (dot) {
      var lit = flash > 0.25 || cell.charge >= dot.full;
      ctx.fillStyle = lit ? red : ink;
      ctx.globalAlpha = lit ? Math.min(1, dot.alpha + 0.25) : dot.alpha;
      ctx.fillRect(dot.x, dot.y, dot.size, dot.size);
    });
    signals.forEach(function (signal) {
      if (!signal.trail.length) return;
      var head = signal.trail[signal.trail.length - 1];
      if (signal.red) glow(head.x, head.y, 13, 0.4);
      comet(signal.trail, signal.red ? 13 : 8, signal.red ? 2.2 : 1.6, signal.red ? red : ink, signal.red ? 1 : 0.8);
    });
  }

  // a signal begins at a tip; the reader's own signals are red
  cell.send = function (tip, isRed) {
    born.push({ node: tip.node, trail: [], place: 0, red: isRed });
  };

  cell.fire = function () {
    cell.charge = 0;
    flash = 1;
    born.push({ line: axon, trail: [], place: 0, red: true });
  };

  function step(seconds) {
    flash = Math.max(0, flash - seconds * 1.6);
    signals = signals.filter(function (signal) {
      signal.place += seconds * (signal.line ? 120 : 46); // points a second, on the axon and on the dendrites
      while (signal.place >= 1) {
        signal.place -= 1;
        if (signal.line) {
          signal.done = (signal.done || 0) + 1;
          if (signal.done >= signal.line.length) {
            if (signal.line === axon) {
              ends.forEach(function (line) {
                born.push({ line: line, trail: [], place: 0, red: true });
              });
            } else if (signal.line === ends[0]) hooks.arrive();
            return false;
          }
          signal.trail.push(signal.line[signal.done]);
        } else {
          signal.trail.push(nodes[signal.node]);
          signal.node = nodes[signal.node].up;
          if (signal.node <= 0) {
            hooks.receive(signal.red);
            return false;
          }
        }
        if (signal.trail.length > 14) signal.trail.shift();
      }
      return true;
    });
    hooks.step(seconds);
    signals = signals.concat(born);
    born = [];
  }

  function tick(now) {
    if (!running) return;
    var seconds = Math.min(0.05, (now - last) / 1000);
    last = now;
    step(seconds);
    frame();
    requestAnimationFrame(tick);
  }

  cell.run = function (on) {
    if (on && !running) {
      last = performance.now();
      requestAnimationFrame(tick);
    }
    running = on;
  };

  return cell;
};
