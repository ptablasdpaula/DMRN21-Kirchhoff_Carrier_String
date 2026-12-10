/* What a gradient costs, and what each optimisation changes, shown on a short string that is computed as it is
   drawn. A <div class="forward" data-show="…"> becomes a drawing of the string at three time steps (previous,
   current, next) that follows the clicks of its slide. Arrows run from the point in hand to every value the scheme
   reads for it: solid to the step beside it, dashed to the step beyond.

     data-show="cost"         click 1  the forward pass of a gradient: every shape goes onto the tape (memory),
                                       the bar fills (time), and at the end the loss appears
                              click 2  the backward pass: a mark walks the tape from the loss to the start; each
                                       stored shape rises back into the rows, where the same arrows, upside down,
                                       pass the sensitivity of the loss back to it; the ten gradients grow
     data-show="checkpoints"  click 1  the forward pass, keeping one shape in EVERY
                              click 2  the backward pass: each stretch is computed again from its checkpoint,
                                       walked through, and thrown away
     data-show="patterns"     the first modes of the string and the last one, each swinging at its own rate
                              click 1  under each, its amplitude, one number
     data-show="modes"        the three steps in modes: each row is the amounts of the string's sine shapes, the
                              amount in hand reads only its own column, and step follows step without end
     data-show="kernel"       click 1  the whole iteration in modes, all modes at once, at the kernel's pace

   The shapes are not drawn by hand: they come from the paper's update rule (kc_string/scheme.py), run here on a
   short string, and from its sine transform. Pulling the string with the pointer plucks it afresh. Two things are
   a sketch and not computed: the heights of the ten gradient bars, and the equal parts of the bar of time.
   The settings are just below. */
var ForwardPass = (function () {
  "use strict";

  var POINTS = 19; // moving points between the two fixed ends (the real string has 175)
  var WIDTH = 1160; // slide pixels
  var LEFT = 196, RIGHT = 1144; // the fixed ends
  var TOP = 56, GAP = 108; // the row of the next step, and the distance from each step down to the one before it
  var LIFT = 44; // pixels for a displacement of 1, the height of the first pluck
  var REACH = { near: 4, far: 2 }; // points either side that are read: one step away from the point in hand, and two
  var RADIUS = 6.5;
  var PLUCK = { at: 0.3, halfWidth: 4 }; // the first pluck: where along the string, and its half-width in points
  var PICKUP = 0.5; // where along the string the sound is read, which is where the loss comes back in
  // The string, per unit of mass and with the grid spacing as the unit of length: wave speed squared, how much
  // stretching raises the tension, stiffness, and the two losses (all multiplied by the time step as the scheme does)
  var SCHEME = { tension: 0.5, stretch: 0.1, stiffness: 0.01, loss: 0.001, highLoss: 0.01 };
  var STEPS = 12; // places on the tape
  var EVERY = 4; // with checkpoints, one place in so many is kept (the paper keeps one step in 256)
  var SHOWN = 10; // in modes, the mode in hand where the steps start and in the picture that stands still
  // Step after step without end: ms on the first point, the ratio from one point to the next, ms on the later
  // ones, and ms for the strings to move down one row
  var STEADY = {
    modes: { first: 300, quicken: 0.85, fastest: 50, shift: 450 },
  };
  // The passes of a gradient: ms for the first step of a pass, the ratio from one step to the next, ms for the
  // later ones, and ms to compute one stretch again
  var PASS = {
    cost: { slow: 1300, speedup: 0.8, quick: 340 },
    checkpoints: { slow: 800, speedup: 0.75, quick: 280, again: 700 },
    kernel: { slow: 110, speedup: 1, quick: 110, again: 170 },
  };
  var SWEEP = 0.65; // the share of a step spent computing; the rest of it moves the strings
  var HEIGHTS = { cost: 438, checkpoints: 438, patterns: 214, modes: 384, kernel: 438 }; // of each drawing, in slide pixels
  // The sine shapes on their own: which are shown, how much of each the string starts with, time steps per second,
  // then where things stand: a shape's middle line, height and width, and its amplitude's zero line and height
  var PATTERNS = { shown: [1, 2, 3, POINTS], amounts: [1, 0.5, 0.33, 0.05], rate: 24, y: 48, lift: 32, width: 200, gap: 40,
    amountY: 172, amountLift: 28 };
  var FREE = { tension: 0.5, stretch: 0.1, stiffness: 0.01, loss: 0, highLoss: 0 }; // the same string without losses, so that they keep swinging
  var TAPE = { y: 350, right: 946, width: 50, height: 38, lift: 14 }; // its middle line, its right end, one place, and the string inside
  var LOSS = 984; // where the loss stands
  var BARS = { left: 1030, width: 8, gap: 4, heights: [30, -16, 24, 34, -27, 11, -34, 20, -9, 27] }; // a sketch, in pixels
  var TIME = { y: 400, height: 10 };
  var ICONS = { y: 350, width: 34, height: 9 }; // the row of sine shapes under the modes
  var DASHES = "6 5"; // the arrows that reach two steps away
  var INK2 = "#52514e", MUTED = "#898781", RULE = "#c3c2b7", NAVY = "#2c2e9d", TINT = "#dcdcf3";
  var NAMES = {
    next: "next step", current: "current step", previous: "previous step",
    time: "time", memory: "memory", forward: "forward", again: "forward again", backward: "backward", loss: "ℒ",
    gradients: ["gradients of the", "10 parameters"], shapes: "sine shapes", tension: "tension: one number",
    threads: "one thread per mode", blocks: "one block per string",
    pattern: "mode shape", amount: "mode's amplitude", mode: "mode", more: "…",
  };

  var ROWS = { next: TOP, current: TOP + GAP, previous: TOP + 2 * GAP };
  var LAST = POINTS + 1; // the fixed end on the right: a string is its values at 0 … LAST, zero at both ends
  var pitch = (TAPE.right - LEFT + 12) / STEPS; // from one place on the tape to the next

  // ---------------------------------------------------------------- the scheme
  function blank() { return new Float64Array(LAST + 1); }
  function sum(a, b) {
    var total = 0, k;
    for (k = 1; k < LAST; k++) total += a[k] * b[k];
    return total;
  }
  // the five-point second difference; past a fixed end the string is its own mirror image, upside down
  function second(u) {
    var out = blank(), k;
    function at(k) { return k < 0 ? -u[-k] : k > LAST ? -u[2 * LAST - k] : u[k]; }
    for (k = 1; k < LAST; k++) out[k] = (-at(k - 2) + 16 * u[k - 1] - 30 * u[k] + 16 * u[k + 1] - at(k + 2)) / 12;
    return out;
  }
  // a raised cosine, the paper's pluck
  function pluck(at, height) {
    var u = blank(), k, distance;
    for (k = 1; k < LAST; k++) {
      distance = (k - at * LAST) / PLUCK.halfWidth;
      if (Math.abs(distance) <= 1) u[k] = 0.5 * height * (1 + Math.cos(Math.PI * distance));
    }
    return u;
  }
  // The same in modes: the stencil only multiplies the amount of each sine shape by that shape's own number,
  // -4 s² (1 + s²/3) with s = sin(π m / 2N) (scheme.discrete_eigenvalues)
  function rescale(q) {
    return q.map(function (v, m) {
      var s2 = Math.pow(Math.sin((Math.PI * m) / (2 * LAST)), 2);
      return -4 * s2 * (1 + s2 / 3) * v;
    });
  }
  // The step after a pluck that is let go at rest (scheme.initialize). `bend` is `second` on the grid (the
  // default) and `rescale` in modes; S are the string's constants (SCHEME unless given).
  function startUp(previous, bend, S) {
    bend = bend || second; S = S || SCHEME;
    var d2 = bend(previous), d4 = bend(d2), pull = -S.stretch * sum(previous, d2), current = blank(), k;
    for (k = 1; k < LAST; k++) current[k] = previous[k] + 0.5 * (S.tension * d2[k] - S.stiffness * d4[k]) + pull * d2[k];
    return current;
  }
  // one time step (scheme.advance): the linear update, then the rank-one (Sherman–Morrison) solve for the stretch
  function advance(previous, current, bend, S) {
    bend = bend || second; S = S || SCHEME;
    var d2 = bend(current), d4 = bend(d2), p2 = bend(previous);
    var weight = 1 / (1 + S.loss), pull = S.stretch * sum(d2, previous), rhs = blank(), following = blank(), k, share;
    for (k = 1; k < LAST; k++) {
      rhs[k] = weight * (2 * current[k] + (S.tension + S.highLoss) * d2[k] - S.stiffness * d4[k] -
        (1 - S.loss) * previous[k] - S.highLoss * p2[k] - pull * d2[k]);
    }
    share = (S.stretch * weight * sum(d2, rhs)) / (1 + S.stretch * weight * sum(d2, d2));
    for (k = 1; k < LAST; k++) following[k] = rhs[k] - share * d2[k];
    return following;
  }
  // How much of each sine shape a string holds: the discrete sine transform, which is its own inverse.
  // Entry m is the amount of the shape with m half-waves.
  function amounts(u) {
    var q = blank(), m, k, total;
    for (m = 1; m < LAST; m++) {
      total = 0;
      for (k = 1; k < LAST; k++) total += u[k] * Math.sin((Math.PI * m * k) / LAST);
      q[m] = total * Math.sqrt(2 / LAST);
    }
    return q;
  }
  function three(shapes, i) { return { previous: shapes[i], current: shapes[i + 1], next: shapes[i + 2] }; }

  // ---------------------------------------------------------------- where a string is drawn
  // from x0 to x1, around the height `base`, with `lift` pixels for a displacement of 1 and points of radius r
  function row(key, lower) {
    return { x0: LEFT, x1: RIGHT, base: ROWS[key] + (lower || 0), lift: LIFT, r: RADIUS, line: 2 };
  }
  function place(i) {
    var x = LEFT + pitch * i;
    return { x0: x + 4, x1: x + TAPE.width - 4, base: TAPE.y, lift: TAPE.lift, r: 0, line: 1.5 };
  }
  function centre(i) { return LEFT + pitch * i + TAPE.width / 2; }
  function between(a, b, t) {
    var out = {}, key;
    for (key in a) out[key] = a[key] + (b[key] - a[key]) * t;
    return out;
  }

  // ---------------------------------------------------------------- the marks a drawing is made of
  // The arrowheads of the drawing in hand. Each drawing defines its own: a slide far from the current one is not
  // laid out, and arrowheads defined in it would not be drawn for the others.
  var heads = { navy: "", grey: "" };
  function take(show) {
    heads.navy = ' marker-end="url(#' + show.id + '-head)"';
    heads.grey = ' marker-end="url(#' + show.id + '-head-grey)"';
  }
  function fix(v) { return v.toFixed(1); }
  function part(v) { return Math.max(0, Math.min(1, v)).toFixed(2); }
  function smooth(t) { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); }
  function faded(opacity, markup) { return '<g opacity="' + part(opacity) + '">' + markup + "</g>"; }
  function px(g, k) { return g.x0 + ((g.x1 - g.x0) * k) / LAST; }
  // the height of the values d at position k, which may lie between two of them
  function py(g, d, k) {
    var i = Math.max(0, Math.min(LAST - 1, Math.floor(k)));
    return g.base - g.lift * (d[i] + (d[i + 1] - d[i]) * (k - i));
  }
  // a value: "plain" (computed, no more), "known" (the loss's sensitivity to it is known), "read" (being read)
  function mark(g, d, k, kind) {
    if (g.r < 0.5) return "";
    var fill = kind === "read" ? NAVY : kind === "known" ? TINT : INK2;
    return '<circle cx="' + fix(px(g, k)) + '" cy="' + fix(py(g, d, k)) + '" r="' + fix(g.r) + '" fill="' + fill +
      '" stroke="' + (kind === "plain" ? INK2 : NAVY) + '" stroke-width="2"/>';
  }
  function marks(g, d, from, to, kind) {
    var out = "", k;
    for (k = Math.max(1, Math.floor(from) + 1); k < to && k <= POINTS; k++) out += mark(g, d, k, kind);
    return out;
  }
  function ring(g, d, at) {
    return '<circle cx="' + fix(px(g, at)) + '" cy="' + fix(py(g, d, at)) + '" r="' + RADIUS + '" fill="' + TINT +
      '" stroke="' + NAVY + '" stroke-width="2"/>';
  }
  function straight(x1, y1, x2, y2, colour, width, more) {
    return '<line x1="' + fix(x1) + '" y1="' + fix(y1) + '" x2="' + fix(x2) + '" y2="' + fix(y2) + '" stroke="' + colour +
      '" stroke-width="' + width + '"' + (more || "") + "/>";
  }
  function name(key, y, kind, x) {
    return '<text class="' + (kind || "row-name") + '" x="' + (x || LEFT - 26) + '" y="' + (y + 7) + '" text-anchor="end">' + NAMES[key] + "</text>";
  }
  // a string on the grid, between two positions along it: the thread through its points
  function thread(g, d, from, to, colour) {
    var points = [fix(px(g, from)) + "," + fix(py(g, d, from))], k;
    for (k = Math.floor(from) + 1; k < to; k++) points.push(fix(px(g, k)) + "," + fix(py(g, d, k)));
    points.push(fix(px(g, to)) + "," + fix(py(g, d, to)));
    return '<polyline fill="none" stroke="' + colour + '" stroke-width="' + fix(g.line) + '" stroke-linejoin="round" points="' +
      points.join(" ") + '"/>';
  }
  // a string in modes, between two positions: a line of zero, and a stem for the amount of each sine shape
  function stems(g, d, from, to, colour) {
    var out = from > 0 ? "" : straight(px(g, 0.5), g.base, px(g, LAST - 0.5), g.base, INK2, fix(g.line * 0.6)), k;
    for (k = Math.max(1, Math.floor(from) + 1); k < to && k <= POINTS; k++) {
      out += straight(px(g, k), g.base, px(g, k), py(g, d, k), colour, fix(g.line));
    }
    return out;
  }

  // ---------------------------------------------------------------- the two ways of looking at a string
  // On the grid a value is the height of a point, and it reads its neighbours. In modes a value is the amount of
  // a sine shape, and it reads only itself.
  var GRID = {
    piece: function (g, d, from, to, kind) {
      return thread(g, d, from, to, kind === "known" ? NAVY : INK2) + marks(g, d, from, to, kind);
    },
    // The arrows and the marked points for the point in hand at position `at`: a point of the next step looking
    // down at the two steps before it or, on the way back, a point of the previous step looking up at the two
    // steps after it. Between two points the whole fan is on its way from one to the other; an arrow whose target
    // lies beyond a fixed end fades away. The far step is drawn first, so that its arrows pass behind the points
    // of the near one.
    fan: function (strings, at, back) {
      var home = back ? "previous" : "next", away = back ? "next" : "previous", side = back ? -1 : 1, out = [];
      var ox = px(row(home), at), oy = py(row(home), strings[home], at) + side * (RADIUS + 2);
      [[away, REACH.far, true], ["current", REACH.near, false]].forEach(function (to) {
        var g = row(to[0]), d = strings[to[0]], reach = to[1], k, j, target, seen, tx, ty, dx, dy, length;
        for (k = 1; k <= POINTS; k++) {
          if (Math.abs(k - at) <= reach + 0.5) out.push(mark(g, d, k, "read"));
        }
        for (j = -reach; j <= reach; j++) {
          target = at + j;
          seen = Math.max(0, Math.min(1, target, LAST - target));
          if (seen <= 0) continue;
          tx = px(g, target); ty = py(g, d, target);
          dx = tx - ox; dy = ty - oy; length = Math.hypot(dx, dy);
          out.push(straight(ox, oy, tx - (dx / length) * (RADIUS + 9), ty - (dy / length) * (RADIUS + 9), NAVY, 1.5,
            ' opacity="' + seen.toFixed(2) + '"' + (to[2] ? ' stroke-dasharray="' + DASHES + '"' : "") + heads.navy));
        }
      });
      return out.join("");
    },
  };
  var MODAL = {
    piece: function (g, d, from, to, kind) {
      return stems(g, d, from, to, kind === "known" ? NAVY : INK2) + marks(g, d, from, to, kind);
    },
    // the amount in hand reads its own column, and nothing else
    fan: function (strings, at, back) {
      var home = back ? "previous" : "next", away = back ? "next" : "previous", side = back ? -1 : 1, out = "";
      var x = px(row(home), at), y = py(row(home), strings[home], at) + side * (RADIUS + 2), k = Math.round(at);
      [[away, true], ["current", false]].forEach(function (to) {
        var g = row(to[0]), d = strings[to[0]];
        out += straight(x, y, x, py(g, d, at) - side * (RADIUS + 9), NAVY, 1.5,
          (to[1] ? ' stroke-dasharray="' + DASHES + '"' : "") + heads.navy) + mark(g, d, k, "read");
      });
      return out;
    },
  };
  function whole(view, g, d, kind, opacity) {
    return faded(opacity === undefined ? 1 : opacity, view.piece(g, d, 0, LAST, kind));
  }
  function trio(view, strings, kind) {
    return ["previous", "current", "next"].map(function (key) { return whole(view, row(key), strings[key], kind); }).join("");
  }
  function known(view, strings) {
    return whole(view, row("previous"), strings.previous, "plain") + whole(view, row("current"), strings.current, "plain");
  }
  // the next step while it is being computed, left to right: what is done so far, and the value in hand
  function computing(view, strings, at) {
    var g = row("next");
    return view.piece(g, strings.next, 0, at, "plain") + view.fan(strings, at, false) + ring(g, strings.next, at);
  }
  // The way back, right to left: the two later steps are known; the earlier one has just come back from the
  // tape and becomes known value by value. `fresh` runs from 0 to 1 over the sweep: at its start the loss comes
  // in where the sound was read (a point of the string, so on the grid only).
  function returning(view, strings, at, fresh) {
    var g = row("previous"), d = strings.previous, heard = Math.round(PICKUP * LAST);
    var out = whole(view, row("next"), strings.next, "known") + whole(view, row("current"), strings.current, "known") +
      view.piece(g, d, 0, at, "plain") + view.piece(g, d, at, LAST, "known");
    if (view === GRID && heard < at) {
      out += mark(g, d, heard, "known");
      if (fresh < 0.45) {
        out += '<circle cx="' + fix(px(g, heard)) + '" cy="' + fix(py(g, d, heard)) + '" r="' + fix(RADIUS + 3 + 30 * fresh) +
          '" fill="none" stroke="' + NAVY + '" stroke-width="2" opacity="' + part(1 - fresh / 0.45) + '"/>';
      }
    }
    return out + view.fan(strings, at, true) + ring(g, d, at);
  }
  // a whole step at once, every value in hand together (forward: the next step grows; back: the previous one becomes known)
  function together(view, strings, into, backward) {
    var home = backward ? "previous" : "next", grown = smooth(into / 0.55), shown = { previous: strings.previous, current: strings.current, next: strings.next };
    var kind = backward ? "known" : "plain", out, arrows = "", k;
    if (!backward) shown.next = strings.next.map(function (v) { return v * grown; });
    out = whole(view, row(backward ? "next" : "previous"), shown[backward ? "next" : "previous"], kind) + whole(view, row("current"), shown.current, kind) +
      whole(view, row(home), shown[home], backward && grown >= 1 ? "known" : "plain");
    for (k = 1; k <= POINTS; k++) arrows += view.fan(shown, k, backward);
    return out + faded(1 - smooth((into - 0.6) / 0.4), arrows);
  }

  // ---------------------------------------------------------------- what stands around the strings
  // the fixed ends of the three strings
  function walls(opacity) {
    var out = "";
    ["previous", "current", "next"].forEach(function (key) {
      [0, LAST].forEach(function (k) {
        out += '<rect x="' + fix(px(row(key), k) - 3) + '" y="' + (ROWS[key] - 17) + '" width="6" height="34" fill="' + INK2 + '"/>';
      });
    });
    return faded(opacity, out);
  }
  // the one number every mode adds to and every mode reads
  function tension() {
    var x = LEFT - 20, y = (ROWS.next + ROWS.current) / 2, from = px(row("next"), 0.5);
    return '<path d="M' + fix(from) + " " + ROWS.current + "L" + x + " " + y + "L" + fix(from) + " " + ROWS.next + '" fill="none" stroke="' + NAVY +
      '" stroke-width="1.5"/><circle cx="' + x + '" cy="' + y + '" r="7" fill="' + NAVY + '"/>' + name("tension", y - 2, "small-name", x - 14);
  }
  // the sine shape of mode m, drawn across `width` pixels
  function wave(m, cx, cy, width, height, colour, line) {
    var points = [], i, n = 6 * m + 6;
    for (i = 0; i <= n; i++) points.push(fix(cx - width / 2 + (width * i) / n) + "," + fix(cy - height * Math.sin((Math.PI * m * i) / n)));
    return '<polyline fill="none" stroke="' + colour + '" stroke-width="' + line + '" stroke-linejoin="round" points="' + points.join(" ") + '"/>';
  }
  // under the modes: which sine shape each column is the amount of
  function icons() {
    var out = name("shapes", ICONS.y), m;
    for (m = 1; m <= POINTS; m++) out += wave(m, px(row("next"), m), ICONS.y, ICONS.width, ICONS.height, INK2, 1.1);
    return out;
  }
  // on the GPU: a block of threads for each string, a thread for each mode
  function threads() {
    var g = row("next"), half = (RIGHT - LEFT) / LAST / 2, top = 2, bottom = ROWS.previous + 38, out = "", k, n;
    var x0 = px(g, 1) - half - 4, x1 = px(g, POINTS) + half + 4;
    for (n = 2; n >= 0; n--) {
      out += '<rect x="' + fix(x0 + 9 * n) + '" y="' + (top - 4 - 7 * n) + '" width="' + fix(x1 - x0) + '" height="' + (bottom - top + 8) +
        '" rx="10" fill="#ffffff" stroke="' + RULE + '" stroke-width="1.5"/>';
    }
    for (k = 1; k <= POINTS; k++) {
      out += '<rect x="' + fix(px(g, k) - half + 3) + '" y="' + top + '" width="' + fix(2 * half - 6) + '" height="' + (bottom - top) +
        '" rx="7" fill="' + TINT + '" opacity="0.5"/>';
    }
    n = (ROWS.current + ROWS.previous) / 2;
    out += name("threads", n - 2, "small-name", LEFT - 40) + '<rect x="' + (LEFT - 32) + '" y="' + (n - 10) + '" width="10" height="20" rx="3" fill="' + TINT + '"/>';
    n = ROWS.previous + 34;
    out += name("blocks", n - 2, "small-name", LEFT - 40) + '<rect x="' + (LEFT - 34) + '" y="' + (n - 8) + '" width="14" height="16" rx="3" fill="#ffffff" stroke="' +
      RULE + '" stroke-width="1.5"/>';
    return out;
  }
  /* What a gradient adds under the strings: the bar of time, the tape, the loss and the ten gradients.
       stage   of its drawing: the view, the value of every step, the parts of the bar, which places are marked
       slot    for each place on the tape, how much of a shape is there (0 … 1)
       done    how much of each part of the bar is over (0 … 1)
       loss    whether the loss and the gradients are there yet
       head    x of the mark that walks the tape back, if it is there
       runner  x of the mark that computes a stretch again, if it is there */
  function furniture(stage, o) {
    var out = [name("time", TIME.y + TIME.height / 2 - 1), name("memory", TAPE.y)], done = o.done || {}, i, x, full, h;
    var count = stage.parts.length, wide = (TAPE.right - LEFT - 6 * (count - 1)) / count, top = TAPE.y - TAPE.height / 2;
    stage.parts.forEach(function (key, n) {
      var from = LEFT + n * (wide + 6), share = done[key] || 0;
      out.push('<rect x="' + fix(from) + '" y="' + TIME.y + '" width="' + fix(wide) + '" height="' + TIME.height +
        '" rx="' + TIME.height / 2 + '" fill="' + RULE + '" opacity="0.4"/>');
      if (share > 0) {
        out.push('<rect x="' + fix(from) + '" y="' + TIME.y + '" width="' + fix(Math.max(TIME.height, wide * share)) +
          '" height="' + TIME.height + '" rx="' + TIME.height / 2 + '" fill="' + (key === "backward" ? NAVY : key === "again" ? MUTED : INK2) + '"/>');
      }
      out.push('<text class="small-name" x="' + fix(from + wide / 2) + '" y="' + (TIME.y + TIME.height + 20) +
        '" text-anchor="middle">' + NAMES[key] + "</text>");
    });
    for (i = 0; i < STEPS; i++) {
      x = LEFT + pitch * i;
      full = o.slot(i);
      out.push('<rect x="' + fix(x) + '" y="' + top + '" width="' + TAPE.width + '" height="' + TAPE.height +
        '" rx="6" fill="#ffffff" stroke="' + (stage.kept && stage.kept(i) ? NAVY : RULE) + '" stroke-width="2" stroke-dasharray="3 3"/>');
      if (full > 0) {
        out.push('<rect x="' + fix(x) + '" y="' + top + '" width="' + TAPE.width + '" height="' + TAPE.height +
          '" rx="6" fill="' + TINT + '" stroke="' + NAVY + '" stroke-width="2" opacity="' + part(full) + '"/>');
      }
      if (full >= 1) out.push(whole(stage.view, place(i), stage.data[i], "plain"));
    }
    if (o.loss) {
      out.push(straight(TAPE.right + 4, TAPE.y, LOSS - 26, TAPE.y, INK2, 2, heads.grey));
      out.push('<text class="symbol" x="' + LOSS + '" y="' + (TAPE.y + 11) + '" text-anchor="middle">' + NAMES.loss + "</text>");
      out.push(straight(BARS.left - 6, TAPE.y, BARS.left + 10 * (BARS.width + BARS.gap) + 2, TAPE.y, RULE, 1.5));
      BARS.heights.forEach(function (height, n) {
        h = height * (done.backward || 0);
        if (Math.abs(h) < 0.5) return;
        out.push('<rect x="' + (BARS.left + n * (BARS.width + BARS.gap)) + '" y="' + fix(TAPE.y - Math.max(0, h)) + '" width="' + BARS.width +
          '" height="' + fix(Math.abs(h)) + '" fill="' + NAVY + '"/>');
      });
      NAMES.gradients.forEach(function (words, n) {
        out.push('<text class="small-name" x="' + (BARS.left + 5 * (BARS.width + BARS.gap) - BARS.gap / 2) + '" y="' +
          (TIME.y + 10 + 20 * n) + '" text-anchor="middle">' + words + "</text>");
      });
    }
    [[o.head, NAVY], [o.runner, INK2]].forEach(function (pointer) {
      if (pointer[0] === undefined) return;
      out.push('<path d="M' + fix(pointer[0]) + " " + (TAPE.y + TAPE.height / 2 + 5) + 'l8 12h-16z" fill="' + pointer[1] + '"/>');
    });
    return out.join("");
  }

  // ---------------------------------------------------------------- what moves
  // Each of these makes, for a drawing, a function of the time in ms since it began: it gives the picture at that
  // time, or null once it is over.

  // Step after step without end, each shape thrown away once two newer ones exist. o: the view, the speeds, the
  // point it starts from, and what stands around the strings.
  function steady(show, o) {
    var grid = three(show.shapes, 0), s, sweeping = true, point = o.point, pace = o.speed.first, began = 0;
    function look() { // the three strings as this view draws them
      s = {};
      ["previous", "current", "next"].forEach(function (key) { s[key] = o.view === MODAL ? show.modal(grid[key]) : grid[key]; });
    }
    look();
    return function (t) {
      var since = t - began, down, move;
      if (sweeping && since >= pace) {
        began += pace; since -= pace;
        if (point < POINTS) {
          point += 1;
          pace = Math.max(o.speed.fastest, pace * o.speed.quicken);
        } else {
          sweeping = false;
        }
      }
      if (!sweeping && since >= o.speed.shift) {
        // the next step is now the current one, and the current one the previous
        began += o.speed.shift; since -= o.speed.shift;
        grid = { previous: grid.current, current: grid.next, next: advance(grid.current, grid.next) };
        look();
        sweeping = true; point = 1;
      }
      if (!sweeping) {
        // every string moves down one row; the oldest goes half as far and fades away
        down = smooth(since / o.speed.shift);
        return o.scenery + whole(o.view, row("previous", (down * GAP) / 2), s.previous, "plain", 1 - down) +
          whole(o.view, row("current", down * GAP), s.current, "plain") + whole(o.view, row("next", down * GAP), s.next, "plain");
      }
      // rest on a point for the first third of its time, then slide to the next one
      move = point < POINTS ? smooth((since / pace - 1 / 3) / (2 / 3)) : 0;
      return o.scenery + known(o.view, s) + computing(o.view, s, point + move);
    };
  }
  // One thing after another. Each phase lasts `ms`, belongs to a part of the bar of time, and draws itself from
  // how far into it the time is (0 … 1) and how much of each part of the bar is over.
  function sequence(phases, before) {
    var starts = [0], totals = {};
    phases.forEach(function (phase, n) {
      starts.push(starts[n] + phase.ms);
      totals[phase.bar] = (totals[phase.bar] || 0) + phase.ms;
    });
    return function (t) {
      if (t >= starts[phases.length]) return null;
      var i = 0, done = {}, key;
      while (starts[i + 1] <= t) i++;
      for (key in before) done[key] = before[key];
      for (key in totals) done[key] = 0;
      phases.forEach(function (phase, n) { done[phase.bar] += n < i ? phase.ms : n === i ? t - starts[i] : 0; });
      for (key in totals) done[key] /= totals[key];
      return phases[i].draw((t - starts[i]) / phases[i].ms, done);
    };
  }
  // The forward pass of a gradient: slow enough at first to be followed, then quick. The shapes that are kept go
  // onto the tape; the others are thrown away.
  function forward(show) {
    var stage = show.stage, pace = show.pace, phases = [], length = pace.slow, s;
    function step(s, length) {
      var strings = three(stage.data, s);
      function tape(arriving) {
        return function (i) { return !show.keeps(i) ? 0 : i < s ? 1 : i === s ? arriving : 0; };
      }
      phases.push({ ms: SWEEP * length, bar: "forward", draw: function (into, done) {
        return stage.scenery + furniture(stage, { slot: tape(0), done: done }) + (show.together ? together(stage.view, strings, into, false)
          : known(stage.view, strings) + computing(stage.view, strings, 1 + (POINTS - 1) * into));
      } });
      if (s === STEPS) return; // the last step only computes
      phases.push({ ms: (1 - SWEEP) * length, bar: "forward", draw: function (into, done) {
        var down = smooth(into);
        return stage.scenery + furniture(stage, { slot: tape(down), done: done }) +
          (show.keeps(s) ? whole(stage.view, between(row("previous"), place(s), down), strings.previous, "plain")
            : whole(stage.view, row("previous", (down * GAP) / 2), strings.previous, "plain", 1 - down)) +
          whole(stage.view, row("current", down * GAP), strings.current, "plain") + whole(stage.view, row("next", down * GAP), strings.next, "plain");
      } });
    }
    for (s = 0; s <= STEPS; s++) {
      step(s, length);
      length = Math.max(pace.quick, length * pace.speedup);
    }
    return phases;
  }
  // The backward pass, from the loss to the first step. With checkpoints, each stretch between two kept shapes
  // is first computed again, then walked through, and its places are given up as they are used.
  function backward(show) {
    var stage = show.stage, pace = show.pace, every = show.every, phases = [], length = pace.slow, j;
    // What each place holds while shape i is in hand: the kept ones always; of the stretch below i, those that
    // have been computed again (`again`: 0 … 1 through that) and not yet used (`leaving`: 0 … 1 as the next one rises).
    function tape(i, again, leaving) {
      return function (n) {
        if (show.keeps(n)) return 1;
        if (n >= i || Math.floor(n / every) !== Math.floor((i - 1) / every)) return 0;
        var full = i % every === 0 ? Math.max(0, Math.min(1, again * (every - 1) - (n - (i - every) - 1))) : 1;
        return n === i - 1 ? full * (1 - leaving) : full;
      };
    }
    function step(j, length) {
      var i = STEPS - j, strings = three(stage.data, i), here = j === 0 ? LOSS : centre(i);
      phases.push({ ms: SWEEP * length, bar: "backward", draw: function (into, done) {
        return stage.scenery + furniture(stage, { slot: tape(i, 0, 0), done: done, loss: true, head: here }) +
          (show.together ? together(stage.view, strings, into, true) : returning(stage.view, strings, POINTS - (POINTS - 1) * into, into));
      } });
      if (i === 0) return;
      if (every > 1 && i % every === 0) {
        // the stretch below has to be computed again from its checkpoint: the walk waits
        phases.push({ ms: pace.again, bar: "again", draw: function (into, done) {
          var from = centre(i - every);
          return stage.scenery + furniture(stage, { slot: tape(i, into, 0), done: done, loss: true, head: here,
            runner: from + (centre(i - 1) - from) * into }) + faded(0.35, trio(stage.view, strings, "known"));
        } });
      }
      phases.push({ ms: (1 - SWEEP) * length, bar: "backward", draw: function (into, done) {
        // every string moves up one row, the newest fades away, and the shape before comes back from the tape
        var up = smooth(into);
        return stage.scenery + furniture(stage, { slot: tape(i, 1, up), done: done, loss: true, head: here + (centre(i - 1) - here) * up }) +
          whole(stage.view, row("next", (-up * GAP) / 2), strings.next, "known", 1 - up) +
          whole(stage.view, row("current", -up * GAP), strings.current, "known") + whole(stage.view, row("previous", -up * GAP), strings.previous, "known") +
          whole(stage.view, between(place(i - 1), row("previous"), up), stage.data[i - 1], "plain");
      } });
    }
    for (j = 0; j <= STEPS; j++) {
      step(j, length);
      length = Math.max(pace.quick, length * pace.speedup);
    }
    return phases;
  }
  // The mode shapes on their own. `values`: for each shape shown, where it is in its swing (1: where it started).
  // `level`: 0 the shapes; 1 also the amplitude of each, one number.
  function humps(values, level) {
    var P = PATTERNS, out = name("pattern", P.y), last = P.shown.length - 1, middles = [];
    P.shown.forEach(function (m, n) {
      var x = n < last ? LEFT + n * (P.width + P.gap) : RIGHT - P.width - 20, cx = x + P.width / 2, d = blank(), k;
      var g = { x0: x, x1: x + P.width, base: P.y, lift: P.lift, r: 3.2, line: 1.5 };
      for (k = 1; k < LAST; k++) d[k] = values[n] * Math.sin((Math.PI * m * k) / LAST);
      middles.push(cx);
      [x, x + P.width].forEach(function (end) {
        out += '<rect x="' + (end - 2) + '" y="' + (P.y - 13) + '" width="4" height="26" fill="' + INK2 + '"/>';
      });
      out += thread(g, d, 0, LAST, INK2) + marks(g, d, 0, LAST, "plain") + '<text class="small-name" x="' + cx + '" y="' + (P.y + P.lift + 30) +
        '" text-anchor="middle">' + NAMES.mode + " " + m + "</text>";
      if (n === last) out += '<text class="row-name" x="' + (x - (x - (LEFT + (last - 1) * (P.width + P.gap) + P.width)) / 2) + '" y="' + (P.y + 4) + '" text-anchor="middle">' + NAMES.more + "</text>";
    });
    if (level < 1) return out;
    out += name("amount", P.amountY);
    middles.forEach(function (cx, n) {
      var y = P.amountY - P.amountLift * values[n];
      out += straight(cx - 22, P.amountY, cx + 22, P.amountY, INK2, 1.2) + straight(cx, P.amountY, cx, y, INK2, 2) +
        '<circle cx="' + cx + '" cy="' + fix(y) + '" r="' + RADIUS + '" fill="' + INK2 + '" stroke="' + INK2 + '" stroke-width="2"/>';
    });
    return out;
  }
  // The shapes swing: one string that holds a little of each of them, stepped in modes by the same rule as
  // everything else here (each amount from its own last two values, and the stretching they share).
  function swinging(show) {
    var P = PATTERNS, before = blank(), now, following, reached = 0;
    P.shown.forEach(function (m, n) { before[m] = P.amounts[n]; });
    var start = before;
    now = startUp(before, rescale, FREE);
    following = advance(before, now, rescale, FREE);
    return function (t) {
      var steps = (t * P.rate) / 1000, whole = Math.floor(steps);
      while (reached < whole) {
        before = now; now = following; following = advance(before, now, rescale, FREE);
        reached += 1;
      }
      return humps(P.shown.map(function (m) { return (now[m] + (following[m] - now[m]) * (steps - whole)) / start[m]; }), show.level);
    };
  }

  // ---------------------------------------------------------------- the five drawings
  /* For each: the pictures that stand still, one for each state of its slide (before any click, after the first,
     and so on; the last one stays for any later click), and what moves at each click. `always` moves whenever its
     click is the current one; the others move when their click is made and stand still at their end otherwise.
     `opening`, if there is one, moves before any click. `bare` drawings have no row names and cannot be plucked. */
  function resting(show, when) {
    var stage = show.stage, first = three(stage.data, 0);
    function none() { return 0; }
    function kept(i) { return show.keeps(i) ? 1 : 0; }
    if (when === "start") return stage.scenery + furniture(stage, { slot: none }) + trio(stage.view, first, "plain");
    if (when === "stored") {
      return stage.scenery + furniture(stage, { slot: kept, done: { forward: 1 }, loss: true }) + trio(stage.view, three(stage.data, STEPS), "plain");
    }
    return stage.scenery + furniture(stage, { slot: kept, done: { forward: 1, again: 1, backward: 1 }, loss: true, head: centre(0) }) +
      trio(stage.view, first, "known");
  }
  var KINDS = {
    cost: {
      view: GRID, parts: ["forward", "backward"], every: 1, pace: PASS.cost,
      scenery: function () { return walls(1); },
      stills: function (show) { return [resting(show, "start"), resting(show, "stored"), resting(show, "walked")]; },
      clicks: [
        { make: function (show) { return sequence(forward(show), {}); } },
        { make: function (show) { return sequence(backward(show), { forward: 1 }); } },
      ],
    },
    checkpoints: {
      view: GRID, parts: ["forward", "again", "backward"], every: EVERY, pace: PASS.checkpoints,
      scenery: function () { return walls(1); },
      stills: function (show) { return [resting(show, "start"), resting(show, "stored"), resting(show, "walked")]; },
      clicks: [
        { make: function (show) { return sequence(forward(show), {}); } },
        { make: function (show) { return sequence(backward(show), { forward: 1 }); } },
      ],
    },
    patterns: (function () {
      var still = PATTERNS.shown.map(function () { return 1; }), move = { always: true, make: swinging };
      return {
        view: MODAL, bare: true, scenery: function () { return ""; },
        stills: function () { return [humps(still, 0), humps(still, 1)]; },
        opening: move, clicks: [move], // one movement for both states of the slide: it does not start again at the click
      };
    })(),
    modes: (function () {
      var move = { always: true, make: function (show) {
        return steady(show, { view: MODAL, speed: STEADY.modes, point: SHOWN, scenery: show.stage.scenery });
      } };
      return {
        view: MODAL,
        scenery: function () { return tension() + icons(); },
        stills: function (show) {
          var modes = three(show.modes, 0);
          return [show.stage.scenery + known(MODAL, modes) + computing(MODAL, modes, SHOWN)];
        },
        opening: move, clicks: [move], // one movement for both states of the slide: it does not start again at the click
      };
    })(),
    kernel: {
      view: MODAL, parts: ["forward", "again", "backward"], every: EVERY, pace: PASS.kernel, together: true,
      scenery: function () { return threads() + tension(); },
      stills: function (show) { return [resting(show, "start"), resting(show, "walked")]; },
      clicks: [{ make: function (show) { return sequence(forward(show).concat(backward(show)), {}); } }],
    },
  };

  // ---------------------------------------------------------------- one drawing on a slide
  var shows = new Map(); // host -> its state

  // every shape of a pass after a pluck (the pluck, then STEPS + 2 steps), on the grid and in modes
  function strike(show, at, height) {
    var shapes = [pluck(at, height)], kind = show.kind, raw, tallest = 0, i;
    shapes.push(startUp(shapes[0]));
    for (i = 2; i <= STEPS + 2; i++) shapes.push(advance(shapes[i - 2], shapes[i - 1]));
    raw = shapes.map(amounts);
    raw.forEach(function (q) { q.forEach(function (v) { tallest = Math.max(tallest, Math.abs(v)); }); });
    // the amounts are drawn so that the largest of them is as tall as the pluck
    show.modal = function (u) { return amounts(u).map(function (v) { return v / tallest; }); };
    show.shapes = shapes;
    show.modes = raw.map(function (q) { return q.map(function (v) { return v / tallest; }); });
    show.stage = { view: kind.view, data: kind.view === MODAL ? show.modes : shapes, parts: kind.parts, scenery: kind.scenery(),
      kept: kind.every > 1 ? show.keeps : null };
  }
  function build(host) {
    var key = host.dataset.show || "cost", kind = KINDS[key], svg = [], count, n;
    var show = { host: host, id: "forward-" + shows.size, kind: kind, every: kind.every || 1, pace: kind.pace, together: !!kind.together,
      playing: null, frame: null, dragging: false, level: 0 };
    show.keeps = function (i) { return i % show.every === 0; };
    take(show);
    strike(show, PLUCK.at, 1);
    count = kind.stills(show).length;
    svg.push('<svg viewBox="0 0 ' + WIDTH + " " + HEIGHTS[key] + '" role="img" aria-label="' + (host.dataset.label || "") + '">');
    svg.push("<defs>" + [["-head", NAVY], ["-head-grey", INK2]].map(function (head) {
      return '<marker id="' + show.id + head[0] + '" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" ' +
        'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="' + head[1] + '"/></marker>';
    }).join("") + "</defs>");
    if (!kind.bare) ["previous", "current", "next"].forEach(function (step) { svg.push(name(step, ROWS[step])); });
    // What is on the slide while nothing moves (and in the PDF): one picture for each state of the slide. The
    // first goes at the first click, the last comes at the last one and stays, the others show for one click.
    // (A drawing with a single picture keeps it whatever the click.)
    svg.push('<g class="still">');
    for (n = 0; n < count; n++) {
      svg.push(count === 1 ? "<g></g>" : '<g class="fragment ' + (n === 0 ? "fade-out" : n < count - 1 ? "current-visible" : "") +
        '" data-fragment-index="' + (n === 0 ? 0 : n < count - 1 ? n - 1 : count - 2) + '"></g>');
    }
    // while something moves, everything is drawn here instead, frame by frame
    svg.push('</g><g class="live"></g></svg>');
    host.innerHTML = svg.join("");
    show.layer = host.querySelector(".live");
    shows.set(host, show);
    still(show);
  }
  function still(show) {
    take(show);
    var pictures = show.kind.stills(show);
    show.host.querySelectorAll(".still > g").forEach(function (group, n) { group.innerHTML = pictures[n]; });
  }

  // back to the picture that stands still
  function rest(show) {
    if (show.frame !== null) cancelAnimationFrame(show.frame);
    show.frame = null;
    show.playing = null;
    show.layer.innerHTML = "";
    show.host.classList.remove("computing");
  }
  function play(show, move) {
    rest(show);
    take(show);
    var picture = move.make(show), clock = 0, last = performance.now();
    function frame(now) {
      clock += Math.min(50, now - last);
      last = now;
      take(show);
      var markup = picture(clock);
      if (markup === null) return rest(show); // over: the still picture for this click is what it ended on
      show.layer.innerHTML = markup;
      show.frame = requestAnimationFrame(frame);
    }
    show.playing = move;
    show.layer.innerHTML = picture(0);
    show.host.classList.add("computing");
    show.frame = requestAnimationFrame(frame);
  }

  // What the slides ask for. `shown` says that a click has just been made: that is when a pass plays, and a later
  // click lets it finish. Reached any other way, a click shows its still picture.
  function sync(Reveal, shown) {
    var slide = Reveal.getCurrentSlide(), click = -1;
    // The last click made on this slide (-1: none yet). Not Reveal.getIndices().f, which counts the pieces that
    // are showing when the slide is reached from the one after it.
    if (slide) {
      slide.querySelectorAll(".fragment.visible").forEach(function (piece) {
        click = Math.max(click, Number(piece.dataset.fragmentIndex) || 0);
      });
    }
    var calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    shows.forEach(function (show, host) {
      if (show.dragging) return;
      if (calm || !slide || !slide.contains(host)) return rest(show);
      var early = click < 0, move = early ? show.kind.opening : show.kind.clicks[click];
      show.level = early ? 0 : click + 1; // how many clicks have been made
      if (move && (move.always || shown)) { if (!(move.always && show.playing === move)) play(show, move); }
      else if (early || move || !shown || show.frame === null) rest(show);
    });
  }

  // pull the string with the pointer: a new pluck where the pointer is, measured from the nearest row
  function listen(show, Reveal) {
    var svg = show.host.querySelector("svg");
    function pull(event) {
      var p = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
      var reach = PLUCK.halfWidth / LAST, base = ROWS.next, height;
      ["current", "previous"].forEach(function (key) {
        if (Math.abs(p.y - ROWS[key]) < Math.abs(p.y - base)) base = ROWS[key];
      });
      height = Math.max(-1.3, Math.min(1.3, (base - p.y) / LIFT));
      if (Math.abs(height) < 0.4) height = height < 0 ? -0.4 : 0.4;
      strike(show, Math.max(reach, Math.min(1 - reach, (p.x - LEFT) / (RIGHT - LEFT))), height);
      still(show);
    }
    svg.addEventListener("pointerdown", function (event) {
      svg.setPointerCapture(event.pointerId);
      show.dragging = true;
      rest(show);
      pull(event);
    });
    svg.addEventListener("pointermove", function (event) {
      if (show.dragging) pull(event);
    });
    ["pointerup", "pointercancel"].forEach(function (type) {
      svg.addEventListener(type, function () {
        if (!show.dragging) return;
        show.dragging = false;
        sync(Reveal, false);
      });
    });
  }

  return {
    build: function () {
      document.querySelectorAll(".forward").forEach(build);
    },
    attach: function (Reveal) {
      shows.forEach(function (show) { if (!show.kind.bare) listen(show, Reveal); });
      Reveal.on("fragmentshown", function () { sync(Reveal, true); });
      ["fragmenthidden", "slidechanged"].forEach(function (type) {
        Reveal.on(type, function () { sync(Reveal, false); });
      });
      sync(Reveal, false);
    },
  };
})();
