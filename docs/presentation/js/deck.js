/* Deck behaviour: slide chrome, KaTeX, layered figures, the forward pass, result charts, then Reveal and the
   live string. */
(function () {
  "use strict";

  // ---------------------------------------------------------------- slide chrome
  // The navy band with all four logos, on the first and last slide; content slides stay clean.
  document.querySelectorAll(".reveal .slides > section.title, .reveal .slides > section.end").forEach(function (section) {
    section.insertAdjacentHTML(
      "beforeend",
      '<footer class="band"><span class="group">' +
        '<img class="aim" src="logos/aim.png" alt="AIM: AI and Music">' +
        '<img class="dmrn" src="logos/dmrn.jpg" alt="DMRN: Digital Music Research Network"></span>' +
        '<span class="group"><img class="c4dm" src="logos/c4dm.png" alt="Centre for Digital Music">' +
        '<img class="qmul" src="logos/qmul.png" alt="Queen Mary University of London"></span></footer>'
    );
  });

  // ---------------------------------------------------------------- maths
  document.querySelectorAll(".tex").forEach(function (element) {
    katex.render(element.textContent, element, {
      displayMode: element.classList.contains("display"),
      throwOnError: false,
      trust: true,
      strict: "ignore",
      // one invisible strut as deep as the tallest term, so every label under the equation sits on one line
      macros: { "\\eqstrut": "\\vphantom{\\int_0^L\\Big(\\frac{\\partial u}{\\partial x}\\Big)^{2}}" },
    });
  });
  // The equation grows one term per click: \htmlClass{eq-part eq-part-k}{...} becomes fragment k.
  document.querySelectorAll(".eq-part").forEach(function (part) {
    part.classList.add("fragment");
    part.dataset.fragmentIndex = /eq-part-(\d+)/.exec(part.getAttribute("class"))[1];
  });

  // ---------------------------------------------------------------- layered figures
  // A figure built up over several clicks sits in a box with the drawing's own proportions, so the words laid
  // over it (placed in % of the drawing) stay on their marks: the proportions come from the first image.
  document.querySelectorAll("figure.layers").forEach(function (figure) {
    var first = figure.querySelector("img");
    function size() {
      if (!first.naturalWidth) return;
      figure.style.setProperty("--w", first.naturalWidth);
      figure.style.setProperty("--h", first.naturalHeight);
    }
    first.addEventListener("load", size);
    size();
  });

  // ---------------------------------------------------------------- the forward pass (js/forward.js)
  ForwardPass.build();

  // ---------------------------------------------------------------- result charts
  // Two charts side by side, of the same size and with a grid line at the very top and bottom of each, so that
  // they stand level. Each has its name (data-title) up its left side and the batch sizes, with their name
  // (data-x), under it; the word over each and the legend under them are in index.html. The colours are the same
  // as --auto, --checkpoints, --modes and --kernel in css/deck.css, and the names the same as in the legend.
  var COLOURS = { auto: "#0b0b0b", checkpoints: "#2c2e9d", modes: "#a855d9", kernel: "#d62839" };
  var NAMES = { auto: "Autodifferentiation", checkpoints: "With Checkpoints", modes: "With Modes", kernel: "Hand-Written CUDA Kernel" };
  var DASHED = { modes: "2 9" }; // a line drawn in dashes, so that one lying under it (checkpoints, in memory) shows through
  var CHARTS = {
    // the range leaves room above the GPU's limit for the batches that do not fit
    memory_gb: { unit: "GB", log: true, range: [0.4, 200], ticks: [0.5, 1, 2, 5, 10, 20, 50, 100, 200], digits: 1 },
    seconds: { unit: "s", log: false, range: [0, 5], ticks: [0, 1, 2, 3, 4, 5], digits: 2 },
  };

  // The chart fills its column: the viewBox is in slide pixels, so the font sizes in deck.css are real.
  function drawChart(host) {
    var data = window.BENCHMARK;
    var metric = host.dataset.metric;
    var spec = CHARTS[metric];
    var W = 560, ph = 350;
    var m = { left: 74, right: 14, top: 8, bottom: 60 };
    var H = m.top + ph + m.bottom;
    var pw = W - m.left - m.right;
    var n = data.batches.length;
    function x(i) { return m.left + (pw * i) / (n - 1); }
    function y(v) {
      var t = spec.log
        ? (Math.log10(v) - Math.log10(spec.range[0])) / (Math.log10(spec.range[1]) - Math.log10(spec.range[0]))
        : (v - spec.range[0]) / (spec.range[1] - spec.range[0]);
      return m.top + ph * (1 - t);
    }
    var svg = [];
    svg.push('<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + host.dataset.label + '">');
    // grid and axes: solid hairlines, recessive
    spec.ticks.forEach(function (tick) {
      svg.push('<line x1="' + m.left + '" x2="' + (W - m.right) + '" y1="' + y(tick) + '" y2="' + y(tick) +
        '" stroke="#e1e0d9" stroke-width="1"/>');
      svg.push('<text class="tick" x="' + (m.left - 10) + '" y="' + (y(tick) + 5.5) + '" text-anchor="end">' + tick + "</text>");
    });
    svg.push('<line x1="' + m.left + '" x2="' + (W - m.right) + '" y1="' + (m.top + ph) + '" y2="' + (m.top + ph) +
      '" stroke="#c3c2b7" stroke-width="1"/>');
    var middle = m.top + ph / 2;
    svg.push('<text class="axis-title" transform="translate(18 ' + middle + ') rotate(-90)" text-anchor="middle">' +
      host.dataset.title + "</text>");
    data.batches.forEach(function (batch, i) {
      svg.push('<text class="tick" x="' + x(i) + '" y="' + (m.top + ph + 23) + '" text-anchor="middle">' + batch + "</text>");
    });
    svg.push('<text class="axis-title" x="' + (m.left + pw / 2) + '" y="' + (H - 8) + '" text-anchor="middle">' +
      host.dataset.x + "</text>");
    if (metric === "memory_gb") {
      // the GPU's limit is a threshold, so it is the one dashed line
      var limit = y(data.gpu_memory_gb);
      svg.push('<line x1="' + m.left + '" x2="' + (W - m.right) + '" y1="' + limit + '" y2="' + limit +
        '" stroke="#52514e" stroke-width="1.5" stroke-dasharray="7 5"/>');
      svg.push('<text class="note" x="' + (m.left + 8) + '" y="' + (limit - 8) + '">GPU limit: 80 GB</text>');
    }

    data.methods.forEach(function (method, index) {
      var colour = COLOURS[method.key];
      var values = method[metric];
      var points = [];
      values.forEach(function (v, i) { if (v !== null) points.push([x(i), y(v), i, v]); });
      // the first method is there from the start; each click adds the next one, on both charts at once
      svg.push(index ? '<g class="fragment series" data-fragment-index="' + (index - 1) + '">' : '<g class="series">');
      svg.push('<polyline fill="none" stroke="' + colour + '" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"' +
        (DASHED[method.key] ? ' stroke-dasharray="' + DASHED[method.key] + '"' : "") + ' points="' +
        points.map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" ") + '"/>');
      points.forEach(function (p) {
        svg.push('<circle cx="' + p[0].toFixed(1) + '" cy="' + p[1].toFixed(1) + '" r="5.5" fill="' + colour +
          '" stroke="#ffffff" stroke-width="2"/>');
        svg.push('<circle cx="' + p[0].toFixed(1) + '" cy="' + p[1].toFixed(1) + '" r="14" fill="transparent"><title>' +
          NAMES[method.key] + " · batch " + data.batches[p[2]] + " · " + p[3].toFixed(spec.digits) + " " + spec.unit + "</title></circle>");
      });
      if (metric === "memory_gb" && points.length < n) {
        // a line that stops early: a cross above the limit at every batch size that did not fit, and why
        var cy = y(data.gpu_memory_gb) - 15;
        var first = null;
        values.forEach(function (v, i) {
          if (v !== null) return;
          if (first === null) first = i;
          svg.push('<path d="M' + (x(i) - 6) + " " + (cy - 6) + "l12 12m0 -12l-12 12" + '" stroke="' + colour +
            '" stroke-width="3" stroke-linecap="round" fill="none"/>');
        });
        svg.push('<text class="note" x="' + (x(first) - 16) + '" y="' + (cy + 5.5) + '" text-anchor="end">out of memory</text>');
      }
      svg.push("</g>");
    });
    svg.push("</svg>");

    // the same numbers as a table, for screen readers
    var table = ['<table class="sr-only"><caption>' + host.dataset.label + "</caption><tr><th>Method</th>"];
    data.batches.forEach(function (b) { table.push("<th>batch " + b + "</th>"); });
    table.push("</tr>");
    data.methods.forEach(function (method) {
      table.push("<tr><th>" + NAMES[method.key] + "</th>");
      method[metric].forEach(function (v) {
        table.push("<td>" + (v === null ? "out of memory" : v.toFixed(spec.digits) + " " + spec.unit) + "</td>");
      });
      table.push("</tr>");
    });
    table.push("</table>");
    host.innerHTML = svg.join("") + table.join("");
  }
  document.querySelectorAll(".chart[data-metric]").forEach(drawChart);

  // ---------------------------------------------------------------- reveal
  Reveal.initialize({
    width: 1280,
    height: 720,
    margin: 0,
    center: false,
    hash: true,
    controls: false,
    progress: false,
    transition: "none",
    // Down and up open and close the panel of symbols on the string slide; elsewhere they do what they always do
    // (on "Sine Transform", go to the slide under it and back).
    keyboard: {
      40: function () {
        if (!StringDemo.explain(true)) Reveal.down();
      },
      38: function () {
        if (!StringDemo.explain(false)) Reveal.up();
      },
      67: function () {
        document.querySelector(".reveal").classList.toggle("with-comments");
      },
      // Space, Page Down and N go to the next click or the next slide to the right, never down: the slide under
      // "Sine Transform" is reached with the down arrow only. Shift+Space, Page Up and P go back the same way.
      32: function (event) {
        if (event && event.shiftKey) Reveal.left();
        else Reveal.right();
      },
      34: function () { Reveal.right(); },
      78: function () { Reveal.right(); },
      33: function () { Reveal.left(); },
      80: function () { Reveal.left(); },
    },
    pdfSeparateFragments: true,
    pdfMaxPagesPerSlide: 1,
    plugins: [RevealNotes],
  }).then(function () {
    StringDemo.attach(Reveal); // the live string of the first content slide (js/string.js)
    ForwardPass.attach(Reveal); // the arrows that slide along the string (js/forward.js)
  });
  // The string does not keep sounding once the slides are out of sight: the project page says "quiet" when it
  // slides them away, and a hidden tab falls silent too.
  window.addEventListener("message", function (event) {
    if (event.data === "quiet") StringDemo.quiet();
  });
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) StringDemo.quiet();
  });
})();
