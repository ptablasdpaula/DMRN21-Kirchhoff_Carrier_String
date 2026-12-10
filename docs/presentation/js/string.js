/* The live string of the first content slide.

   KCString is the paper's scheme, stepped in its sine modes: a port of kc_string/jax_scheme.py (basis="sine"),
   operation for operation, with each term of the equation switchable so the slide can add them one by one.
   It runs in an AudioWorklet at four times the output rate.

   All ten of the paper's parameters can be moved: seven by knobs, the pluck's position and size by the pointer,
   the pickup by its arrow. One fixed grid cannot stay stable over ranges that wide without being very coarse,
   so the grid follows the knobs: it always has the largest stable number of segments for the current string
   (the rule of kc_string/grid.py, applied to the string as it is now), and when that number changes the
   vibration is carried over mode by mode. For any one setting it is exactly the paper's scheme. */

class KCString {
  constructor(rate, intervals) {
    var most = intervals - 1;
    this.dt = 1 / rate;
    this.now = new Float64Array(most);
    this.before = new Float64Array(most);
    this.next = new Float64Array(most);
    this.linear = new Float64Array(most);
    this.direction = new Float64Array(most);
    this.shape = new Float64Array(most);
    this.lambda = new Float64Array(most);
    this.a = new Float64Array(most);
    this.b = new Float64Array(most);
    this.d = new Float64Array(most);
    this.eigen = new Float64Array(most);
    this.readout = new Float64Array(most);
    this.inverseMass = 0;
    this.pickup = 0.5;
    this.startup = { h: 0, c2: 0, k2: 0, nonlinear: 0 };
    this.N = 0;
    this.M = 0;
    this.resize(intervals);
  }

  /* Change the number of segments (at most the number given to the constructor). The modal amplitudes are
     kept, rescaled so that the shape of the string is unchanged; modes the new grid lacks are dropped and the
     ones it gains start at rest. */
  resize(intervals) {
    var most = this.now.length, N = Math.min(intervals, most + 1), M = N - 1, kept, scale, m, s2;
    if (N === this.N) return;
    kept = Math.min(M, this.M);
    scale = this.N ? Math.sqrt(N / this.N) : 1;
    for (m = 0; m < kept; m += 1) {
      this.now[m] *= scale;
      this.before[m] *= scale;
    }
    for (m = kept; m < most; m += 1) {
      this.now[m] = 0;
      this.before[m] = 0;
    }
    this.N = N;
    this.M = M;
    // eigenvalues of h^2 D_xx for the five-point stencil on the discrete sine modes (scheme.discrete_eigenvalues)
    for (m = 1; m <= M; m += 1) {
      s2 = Math.pow(Math.sin((Math.PI * m) / (2 * N)), 2);
      this.lambda[m - 1] = -4 * s2 * (1 + s2 / 3);
    }
    this.setPickup(this.pickup);
  }

  /* p: density, tension, radius, modulus, length, sigma0, sigma1 (SI units).
     terms: which terms of the equation are present (stretch, stiffness, sigma0, sigma1). */
  configure(p, terms) {
    var dt = this.dt, h = p.length / this.N, inverseH2 = 1 / (h * h), i, e;
    var area = Math.PI * p.radius * p.radius;
    var mass = p.density * area;
    var inertia = (Math.PI * Math.pow(p.radius, 4)) / 4;
    var sigma0 = terms.sigma0 ? p.sigma0 : 0;
    var sigma1 = terms.sigma1 ? p.sigma1 : 0;
    var tensionLoss = p.tension * dt * dt + 2 * mass * sigma1 * dt;
    var bending = terms.stiffness ? p.modulus * inertia * dt * dt : 0;
    var previousMass = mass * sigma0 * dt - mass;
    var previousLoss = 2 * mass * sigma1 * dt;
    var qScale = terms.stretch ? 0.5 * dt * Math.sqrt((h * p.modulus * area) / p.length) : 0;
    this.inverseMass = 1 / (mass + mass * sigma0 * dt);
    for (i = 0; i < this.M; i += 1) {
      e = this.lambda[i] * inverseH2;
      this.eigen[i] = e;
      this.a[i] = 2 * mass + tensionLoss * e - bending * e * e; // multiplies the current state
      this.b[i] = previousMass - previousLoss * e; // multiplies the previous state
      this.d[i] = qScale * e; // the direction of the nonlinear (stretch) coupling
    }
    this.startup.h = h;
    this.startup.c2 = p.tension / mass;
    this.startup.k2 = terms.stiffness ? (p.modulus * inertia) / mass : 0;
    this.startup.nonlinear = terms.stretch ? (0.5 * p.modulus * h) / (p.length * p.density) : 0;
  }

  setPickup(position) {
    var scale = Math.sqrt(2 / this.N), m;
    this.pickup = position;
    for (m = 1; m <= this.M; m += 1) this.readout[m - 1] = scale * Math.sin(Math.PI * m * position);
  }

  /* A raised cosine of the given half-width (a fraction of the length), released from rest: the start-up of
     the reference scheme. */
  pluck(position, amplitude, halfWidth) {
    var N = this.N, M = this.M, scale = Math.sqrt(2 / N), width = halfWidth * N, n, m, distance, sum, dot = 0;
    var before = this.before, now = this.now, eigen = this.eigen, s = this.startup, d2, d4, nonlinear;
    for (n = 1; n <= M; n += 1) {
      distance = (n - position * N) / width;
      this.shape[n - 1] = Math.abs(distance) <= 1 ? 0.5 * (1 + Math.cos(Math.PI * distance)) * amplitude : 0;
    }
    for (m = 1; m <= M; m += 1) {
      sum = 0;
      for (n = 1; n <= M; n += 1) sum += Math.sin((Math.PI * m * n) / N) * this.shape[n - 1];
      before[m - 1] = scale * sum;
    }
    for (m = 0; m < M; m += 1) dot += before[m] * eigen[m] * before[m];
    for (m = 0; m < M; m += 1) {
      d2 = eigen[m] * before[m];
      d4 = eigen[m] * d2;
      nonlinear = -dot * d2;
      now[m] = before[m] + 0.5 * this.dt * this.dt * (s.h * s.c2 * d2 - s.h * s.k2 * d4 + s.h * s.nonlinear * nonlinear);
    }
  }

  /* One time step: the linear update, then the rank-one (Sherman-Morrison) solve. Returns the pickup's
     displacement. */
  step() {
    var M = this.M, now = this.now, before = this.before, next = this.next, a = this.a, b = this.b, d = this.d;
    var linear = this.linear, direction = this.direction, readout = this.readout, inverseMass = this.inverseMass;
    var s1 = 0, s2 = 0, s3 = 0, m, factor, out = 0;
    for (m = 0; m < M; m += 1) {
      linear[m] = a[m] * now[m] + b[m] * before[m];
      direction[m] = d[m] * now[m];
      s1 += direction[m] * before[m];
      s2 += direction[m] * direction[m];
      s3 += direction[m] * linear[m];
    }
    // rhs = linear - direction * s1; projection = sum(direction * rhs) / mass; denominator = 1 + s2 / mass
    factor = s1 + (inverseMass * (s3 - s1 * s2)) / (1 + inverseMass * s2);
    for (m = 0; m < M; m += 1) {
      next[m] = inverseMass * (linear[m] - direction[m] * factor);
      out += next[m] * readout[m];
    }
    this.before = now;
    this.now = next;
    this.next = before;
    return out;
  }

  scale(factor) {
    for (var m = 0; m < this.M; m += 1) {
      this.now[m] *= factor;
      this.before[m] *= factor;
    }
  }

  peak() {
    var peak = 0, m, value;
    for (m = 0; m < this.M; m += 1) {
      value = Math.abs(this.now[m]);
      if (value > peak) peak = value;
    }
    return peak;
  }
}

/* The worklet: steps the string at the internal rate, decimates as kc_string/render.py does (Hann-windowed
   sinc, cutoff 0.45 of the output rate, 32 * oversampling + 1 taps), outputs the pickup's velocity, and sends
   the modal state to the page once per block for drawing. */
var KC_STRING_PROCESSOR = `
class KCStringProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    var o = options.processorOptions, half = 16 * o.oversampling, taps = 2 * half + 1, cutoff = 0.45 / o.oversampling;
    var kernel = new Float64Array(taps), sum = 0, i, x, sinc;
    for (i = 0; i < taps; i += 1) {
      x = 2 * cutoff * (i - half);
      sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      kernel[i] = 2 * cutoff * sinc * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (taps - 1)));
      sum += kernel[i];
    }
    for (i = 0; i < taps; i += 1) kernel[i] /= sum;
    this.kernel = kernel;
    this.ring = new Float64Array(taps);
    this.head = 0;
    this.oversampling = o.oversampling;
    this.gain = o.gain;
    this.reference = o.reference; // the pluck that plays at the nominal level
    this.voice = 1;
    this.halfWidth = o.halfWidth;
    this.string = new KCString(sampleRate * o.oversampling, o.mostIntervals);
    this.string.resize(o.intervals);
    this.string.setPickup(o.pickup);
    this.string.configure(o.parameters, o.terms);
    this.last = 0;
    this.active = false;
    this.damping = false;
    this.spent = 0; // milliseconds inside process(), for the deck's checks
    this.blocks = 0;
    this.level = 0; // peak of the last block's output
    this.port.onmessage = (event) => {
      var data = event.data;
      if (data.type === "configure") {
        this.string.resize(data.intervals);
        this.string.configure(data.parameters, data.terms);
      }
      if (data.type === "pickup") this.string.setPickup(data.position);
      if (data.type === "pluck") {
        this.string.pluck(data.position, data.amplitude, this.halfWidth);
        this.voice = Math.pow(this.reference / Math.abs(data.amplitude), 0.6);
        this.active = true;
        this.damping = false;
      }
      if (data.type === "damp") this.damping = true;
      if (data.type === "load") {
        this.port.postMessage({ type: "load", milliseconds: this.spent, blocks: this.blocks, level: this.level });
      }
    };
  }

  process(inputs, outputs) {
    var output = outputs[0], left = output[0], frames = left.length, string = this.string, ring = this.ring;
    var kernel = this.kernel, taps = kernel.length, oversampling = this.oversampling, started = Date.now();
    var j, q, t, index, filtered, state, channel, value, level = 0;
    if (this.active) {
      for (j = 0; j < frames; j += 1) {
        for (q = 0; q < oversampling; q += 1) {
          ring[this.head] = string.step();
          this.head = this.head + 1 === taps ? 0 : this.head + 1;
        }
        filtered = 0;
        index = this.head;
        for (t = 0; t < taps; t += 1) {
          filtered += kernel[t] * ring[index];
          index = index + 1 === taps ? 0 : index + 1;
        }
        value = Math.tanh(this.gain * this.voice * (filtered - this.last) * sampleRate);
        this.last = filtered;
        left[j] = value === value ? value : 0;
        if (Math.abs(left[j]) > level) level = Math.abs(left[j]);
      }
      if (this.damping) string.scale(0.55);
      value = string.peak();
      if (!(value >= 1e-10) || value > 1) {
        // at rest, or (it should never happen) no longer finite or bounded: back to a string at rest
        this.active = false;
        this.damping = false;
        string.scale(0);
        string.now.fill(0);
        string.before.fill(0);
        ring.fill(0);
        this.last = 0;
      }
      state = new Float32Array(string.now.subarray(0, string.M));
      this.port.postMessage({ type: "state", state: state }, [state.buffer]);
    }
    for (channel = 1; channel < output.length; channel += 1) output[channel].set(left);
    this.level = level;
    this.spent += Date.now() - started;
    this.blocks += 1;
    return true;
  }
}
registerProcessor("kc-string", KCStringProcessor);
`;

var StringDemo = (function () {
  "use strict";

  var OVERSAMPLING = 4;
  var MOST_INTERVALS = 120; // the grid is never finer than this (it keeps the audio thread's load modest)
  var LEAST_INTERVALS = 8;
  var HALF_WIDTH = 0.08; // of the length, as in the repository's applications
  var GAIN = 0.075; // pickup velocity (m/s) to output level: a 3 mm pluck peaks near 0.6 before the soft limit
  var DEFAULT_PULL = 3e-3; // metres: a quick click on the string plucks it this far
  var MAX_PULL = 8e-3; // metres
  var STOP_ZONE = 1.5e-3; // metres: this close to its rest line the string counts as held at rest
  var HOLD = 300; // milliseconds: held at rest for longer than this, the string is stopped, not plucked
  var PIXELS_PER_METRE = 8500; // the drawing exaggerates the displacement: 1 mm is 8.5 px
  var NAVY = "#2c2e9d"; // the deck's one accent colour
  // The paper's nominal steel string at a guitar's scale length. Every value below can be moved on the slide.
  var parameters = {
    density: 8050,
    tension: 75,
    radius: 3.556e-4,
    modulus: 174e9,
    length: 0.65,
    sigma0: 0.9210340371976184,
    sigma1: 2.9e-4,
  };
  var pickup = 0.27; // where the sound is read, as a fraction of the length
  /* One knob per parameter: its symbol, the variables it lights up in the equation, its range and how the
     turn of the knob maps onto it. */
  var KNOBS = {
    density: { symbol: "\\rho", variables: ["rho"], min: 1000, max: 12000, curve: "log", format: function (v) { return v.toFixed(0) + " kg/m³"; } },
    tension: { symbol: "T_0", variables: ["T0"], min: 40, max: 150, curve: "linear", format: function (v) { return v.toFixed(0) + " N"; } },
    radius: { symbol: "r", name: "r", variables: ["A", "I"], min: 0.15e-3, max: 0.6e-3, curve: "log", format: function (v) { return (v * 1e3).toFixed(2) + " mm"; } },
    length: { symbol: "L", variables: ["L"], min: 0.4, max: 1.0, curve: "linear", format: function (v) { return v.toFixed(2) + " m"; } },
    modulus: { symbol: "E", variables: ["E"], min: 174e9 / 30, max: 174e9 * 100, curve: "log", format: function (v) { return (v / 1e9 >= 100 ? (v / 1e9).toFixed(0) : (v / 1e9).toFixed(1)) + " GPa"; } },
    // the damping cannot be turned off altogether, so a note always dies away by itself
    sigma0: { symbol: "\\sigma_0", variables: ["sigma0"], min: 0.6, max: 10, curve: "square", format: function (v) { return v.toFixed(2) + " s⁻¹"; } },
    sigma1: { symbol: "\\sigma_1", variables: ["sigma1"], min: 0, max: 0.012, curve: "cube", format: function (v) { return (v * 1e3).toFixed(2) + "×10⁻³ m²/s"; } },
  };

  var slide, deck, canvas, context2d, hint, audio, node, grid, transform, ready;
  var rate = 48000 * OVERSAMPLING; // until the audio engine says otherwise
  var step = 0;
  var snapshots = [];
  var grab = null; // the string held by the pointer: { position, amplitude }
  var grabbedAt = 0;
  var movingPickup = false;
  var lengthHot = false; // the L knob is moving: the "L" at the string's end lights up too
  var drawing = false;

  /* The largest even number of segments that is stable for the string as it is now, with every term present
     (kc_string.grid.Grid.score, with Russo et al.'s 1 % spacing margin). */
  function stableIntervals() {
    var p = parameters, mass = p.density * Math.PI * p.radius * p.radius;
    var wave2 = p.tension / mass;
    var stiffness2 = (p.modulus * Math.PI * Math.pow(p.radius, 4)) / 4 / mass;
    var k = 1 / rate, gamma = 4 / 3, n, inverseH2, score;
    for (n = MOST_INTERVALS; n > LEAST_INTERVALS; n -= 2) {
      inverseH2 = Math.pow((n * 1.01) / p.length, 2);
      score = gamma * (wave2 * k * k + 4 * p.sigma1 * k) * inverseH2 + 4 * stiffness2 * k * k * Math.pow(gamma * inverseH2, 2);
      if (score <= 1) return n;
    }
    return LEAST_INTERVALS;
  }

  // Both dampings are there from the start; click 1 adds stiffness, click 2 tension modulation (the stretch term).
  function terms() {
    return { sigma0: true, sigma1: true, stiffness: step >= 1, stretch: step >= 2 };
  }

  function setGrid() {
    var N = stableIntervals(), M = N - 1, scale = Math.sqrt(2 / N), m, n;
    if (grid && grid.N === N) return;
    grid = { N: N, M: M };
    transform = new Float32Array(M * M); // modal state to node displacements
    for (n = 1; n <= M; n += 1) {
      for (m = 1; m <= M; m += 1) transform[(n - 1) * M + (m - 1)] = scale * Math.sin((Math.PI * m * n) / N);
    }
    snapshots = [];
  }

  function send(message) {
    if (node) node.port.postMessage(message);
  }

  // Tell the string its parameters, the terms that are showing and the grid that goes with them.
  function configure() {
    setGrid();
    send({ type: "configure", parameters: parameters, terms: terms(), intervals: grid.N });
  }

  function say(message) {
    if (!hint) return;
    hint.textContent = message;
    hint.classList.remove("used");
  }

  /* Starts the audio engine once and returns a promise that resolves when it can take a pluck. A pluck made
     while the engine is still loading waits for it. */
  function startAudio() {
    if (ready) {
      return ready.then(function () {
        return audio ? audio.resume() : null;
      });
    }
    var Context = window.AudioContext || window.webkitAudioContext;
    if (!Context || !window.AudioWorkletNode) {
      say("This browser cannot run the live string (no AudioWorklet).");
      ready = Promise.resolve();
      return ready;
    }
    audio = new Context({ latencyHint: "interactive" });
    rate = audio.sampleRate * OVERSAMPLING;
    grid = null;
    setGrid();
    draw();
    var source = "const KCString = " + KCString.toString() + ";\n" + KC_STRING_PROCESSOR;
    // A page opened straight from a file may only load a worklet from a data: URL; elsewhere a blob: URL also works.
    var urls = [
      "data:text/javascript;charset=utf-8," + encodeURIComponent(source),
      URL.createObjectURL(new Blob([source], { type: "application/javascript" })),
    ];
    function load(index) {
      return audio.audioWorklet.addModule(urls[index]).catch(function (error) {
        if (index + 1 < urls.length) return load(index + 1);
        throw error;
      });
    }
    ready = load(0)
      .then(function () {
        setGrid();
        node = new AudioWorkletNode(audio, "kc-string", {
          numberOfInputs: 0,
          outputChannelCount: [2],
          processorOptions: {
            oversampling: OVERSAMPLING,
            mostIntervals: MOST_INTERVALS,
            intervals: grid.N,
            pickup: pickup,
            halfWidth: HALF_WIDTH,
            gain: GAIN,
            reference: DEFAULT_PULL,
            parameters: parameters,
            terms: terms(),
          },
        });
        node.port.onmessage = function (event) {
          // a state sent just before the grid changed no longer fits it
          if (event.data.type !== "state" || event.data.state.length !== grid.M) return;
          snapshots.push(event.data.state);
          if (snapshots.length > 6) snapshots.shift();
          draw();
        };
        node.connect(audio.destination);
      })
      .catch(function () {
        say("This browser cannot run the live string (no AudioWorklet).");
      });
    return ready.then(function () {
      return audio.resume();
    });
  }

  // ---------------------------------------------------------------- drawing
  /* The string is drawn to scale along its length (a longer string is drawn longer, centred) and thicker for
     a larger radius; its displacement is exaggerated. */
  function geometry() {
    var width = canvas.clientWidth, height = canvas.clientHeight, margin = 46;
    var span = (width - 2 * margin) * (parameters.length / KNOBS.length.max);
    var left = (width - span) / 2;
    // the rest line sits above the middle of its panel: the pickup arrow and the end labels need room under it
    return { width: width, height: height, left: left, right: left + span, span: span, rest: height * 0.4 };
  }

  function path(g, displacement, colour, lineWidth, dots) {
    var N = grid.N, reach = Math.min(g.rest, g.height - g.rest) - 6, n, x, y;
    // a very stiff string can swing well past where it was plucked: the drawing stops at the edge of its panel
    function height(n) {
      return g.rest - Math.max(-reach, Math.min(reach, displacement[n - 1] * PIXELS_PER_METRE));
    }
    context2d.beginPath();
    context2d.moveTo(g.left, g.rest);
    for (n = 1; n < N; n += 1) context2d.lineTo(g.left + (g.span * n) / N, height(n));
    context2d.lineTo(g.right, g.rest);
    context2d.strokeStyle = colour;
    context2d.lineWidth = lineWidth;
    context2d.lineJoin = "round";
    context2d.stroke();
    if (!dots) return;
    context2d.fillStyle = colour;
    for (n = 1; n < N; n += 1) {
      x = g.left + (g.span * n) / N;
      y = height(n);
      context2d.beginPath();
      context2d.arc(x, y, Math.max(1.6, lineWidth * 1.15), 0, 2 * Math.PI);
      context2d.fill();
    }
  }

  function nodes(state) {
    var M = grid.M, out = new Float32Array(M), n, m, sum;
    for (n = 0; n < M; n += 1) {
      sum = 0;
      for (m = 0; m < M; m += 1) sum += transform[n * M + m] * state[m];
      out[n] = sum;
    }
    return out;
  }

  function pulled() {
    var M = grid.M, N = grid.N, out = new Float32Array(M), n, distance;
    for (n = 1; n <= M; n += 1) {
      distance = (n - grab.position * N) / (HALF_WIDTH * N);
      out[n - 1] = Math.abs(distance) <= 1 ? 0.5 * (1 + Math.cos(Math.PI * distance)) * grab.amplitude : 0;
    }
    return out;
  }

  function draw() {
    if (drawing || !canvas) return;
    drawing = true;
    window.requestAnimationFrame(function () {
      drawing = false;
      // reveal.js scales the slide, so the canvas keeps one backing pixel per screen pixel at any size
      var g = geometry(), box = canvas.getBoundingClientRect(), i, x;
      var ratio = (window.devicePixelRatio || 1) * (g.width ? box.width / g.width : 1);
      var thickness = Math.min(4.2, Math.max(1.1, 2.2 * (parameters.radius / 3.556e-4)));
      if (canvas.width !== Math.round(g.width * ratio) || canvas.height !== Math.round(g.height * ratio)) {
        canvas.width = Math.round(g.width * ratio);
        canvas.height = Math.round(g.height * ratio);
      }
      context2d.setTransform(ratio, 0, 0, ratio, 0, 0);
      context2d.clearRect(0, 0, g.width, g.height);
      // rest line and the two fixed ends
      context2d.setLineDash([5, 5]);
      context2d.strokeStyle = "#c3c2b7";
      context2d.lineWidth = 1;
      context2d.beginPath();
      context2d.moveTo(g.left, g.rest);
      context2d.lineTo(g.right, g.rest);
      context2d.stroke();
      context2d.setLineDash([]);
      context2d.fillStyle = "#52514e";
      context2d.fillRect(g.left - 9, g.rest - 22, 9, 44);
      context2d.fillRect(g.right, g.rest - 22, 9, 44);
      // the string runs from x = 0 to x = L: that is how the length acts before L appears in the equation
      context2d.font = "italic 19px 'Times New Roman', Times, serif";
      context2d.textAlign = "center";
      context2d.fillStyle = "#898781";
      context2d.fillText("x = 0", g.left - 4, g.rest + 46);
      context2d.fillStyle = lengthHot ? NAVY : "#898781";
      context2d.fillText("x = L", g.right + 4, g.rest + 46);
      // the pickup: an arrow under the string that can be dragged along it
      x = g.left + g.span * pickup;
      context2d.fillStyle = movingPickup ? NAVY : "#898781";
      context2d.beginPath();
      context2d.moveTo(x, g.rest + 44);
      context2d.lineTo(x - 8, g.rest + 58);
      context2d.lineTo(x + 8, g.rest + 58);
      context2d.fill();
      context2d.font = "15px Arial, Helvetica, sans-serif";
      context2d.textAlign = "center";
      context2d.fillText("pickup", x, g.rest + 75);
      if (grab) {
        path(g, pulled(), NAVY, thickness + 0.3, true);
      } else if (snapshots.length) {
        // the last few states, the older ones fainter: at audio rates the string is a blur
        for (i = 0; i < snapshots.length - 1; i += 1) path(g, nodes(snapshots[i]), "rgba(11,11,11,0.13)", Math.max(1, thickness * 0.7), false);
        path(g, nodes(snapshots[snapshots.length - 1]), "#0b0b0b", thickness, true);
      } else {
        path(g, new Float32Array(grid.M), "#0b0b0b", thickness, true);
      }
    });
  }

  // ---------------------------------------------------------------- the pointer: pluck the string, move the pickup
  function locate(event) {
    var box = canvas.getBoundingClientRect(), g = geometry();
    // the slide is scaled by reveal.js, so convert through the canvas's own box
    return { x: ((event.clientX - box.left) / box.width) * g.width, y: ((event.clientY - box.top) / box.height) * g.height, g: g };
  }

  function onPickup(point) {
    var x = point.g.left + point.g.span * pickup;
    return Math.abs(point.x - x) <= 26 && point.y >= point.g.rest + 34 && point.y <= point.g.rest + 84;
  }

  function fraction(point) {
    return Math.min(0.95, Math.max(0.05, (point.x - point.g.left) / point.g.span));
  }

  // The string follows the pointer: where it is held, and how far from its rest line.
  function held(point) {
    var amplitude = (point.g.rest - point.y) / PIXELS_PER_METRE;
    return { position: fraction(point), amplitude: Math.min(MAX_PULL, Math.max(-MAX_PULL, amplitude)) };
  }

  function setPickup(point) {
    pickup = fraction(point);
    send({ type: "pickup", position: pickup });
    draw();
  }

  function wireString() {
    canvas.addEventListener("pointerdown", function (event) {
      var point = locate(event);
      event.preventDefault();
      canvas.setPointerCapture(event.pointerId);
      if (hint) hint.classList.add("used");
      if (onPickup(point)) {
        movingPickup = true;
        startAudio();
        setPickup(point);
        return;
      }
      // a held string is silent
      grab = held(point);
      grabbedAt = Date.now();
      startAudio();
      send({ type: "damp" });
      draw();
    });
    canvas.addEventListener("pointermove", function (event) {
      var point = locate(event);
      if (movingPickup) setPickup(point);
      else if (grab) {
        grab = held(point);
        draw();
      } else {
        canvas.style.cursor = onPickup(point) ? "ew-resize" : "";
      }
    });
    function release(event) {
      var released;
      if (movingPickup) {
        movingPickup = false;
        draw();
        return;
      }
      if (!grab) return;
      released = held(locate(event));
      grab = null;
      snapshots = [];
      if (Math.abs(released.amplitude) < STOP_ZONE) {
        // let go at its rest line: after a hold the string simply stays stopped; a quick click plucks it
        if (Date.now() - grabbedAt > HOLD) {
          send({ type: "damp" });
          draw();
          return;
        }
        released.amplitude = released.amplitude < 0 ? -DEFAULT_PULL : DEFAULT_PULL;
      }
      startAudio().then(function () {
        send({ type: "pluck", position: released.position, amplitude: released.amplitude });
        if (audio && audio.state !== "running") say("Sound is blocked by the browser: click the string once more.");
      });
      draw();
    }
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
  }

  // ---------------------------------------------------------------- knobs
  function toValue(knob, t) {
    if (knob.curve === "log") return knob.min * Math.pow(knob.max / knob.min, t);
    if (knob.curve === "square") return knob.min + (knob.max - knob.min) * t * t;
    if (knob.curve === "cube") return knob.min + (knob.max - knob.min) * t * t * t;
    return knob.min + (knob.max - knob.min) * t;
  }
  function toTurn(knob, value) {
    var t = (value - knob.min) / (knob.max - knob.min);
    if (knob.curve === "log") return Math.log(value / knob.min) / Math.log(knob.max / knob.min);
    if (knob.curve === "square") return Math.sqrt(t);
    if (knob.curve === "cube") return Math.cbrt(t);
    return t;
  }

  function wireKnob(element) {
    var name = element.dataset.param, knob = KNOBS[name], initial = toTurn(knob, parameters[name]), turn = initial;
    var selector = knob.variables.map(function (variable) { return ".var-" + variable; }).join(",");
    var cool = null, drag = null;
    element.innerHTML =
      '<span class="knob-symbol"></span><span class="knob-shell"><span class="knob-indicator"></span></span>' +
      '<span class="knob-readout"></span>';
    katex.render(knob.symbol, element.querySelector(".knob-symbol"), { throwOnError: false });
    // the knob's own symbol takes part in the hover outline
    element.querySelector(".knob-symbol").classList.add("var", "var-" + (knob.name || knob.variables[0]));
    var shell = element.querySelector(".knob-shell"), readout = element.querySelector(".knob-readout");

    function show() {
      shell.style.setProperty("--angle", -135 + 270 * turn + "deg");
      shell.style.setProperty("--base", 270 * turn + "deg");
      readout.textContent = knob.format(parameters[name]);
    }
    // While a knob moves, its variables light up wherever they stand in the equation.
    function highlight() {
      slide.querySelectorAll(selector).forEach(function (span) { span.classList.add("hot"); });
      element.classList.add("hot");
      if (name === "length") lengthHot = true;
      window.clearTimeout(cool);
      cool = window.setTimeout(function () {
        slide.querySelectorAll(selector).forEach(function (span) { span.classList.remove("hot"); });
        element.classList.remove("hot");
        if (name === "length") {
          lengthHot = false;
          draw();
        }
      }, 900);
    }
    function set(next) {
      turn = Math.min(1, Math.max(0, next));
      parameters[name] = toValue(knob, turn);
      show();
      highlight();
      configure();
      draw();
    }
    shell.addEventListener("pointerdown", function (event) {
      event.preventDefault();
      shell.setPointerCapture(event.pointerId);
      drag = { x: event.clientX, y: event.clientY, turn: turn };
      highlight();
    });
    shell.addEventListener("pointermove", function (event) {
      if (drag) set(drag.turn + (event.clientX - drag.x - (event.clientY - drag.y)) / 220);
    });
    function end() { drag = null; }
    shell.addEventListener("pointerup", end);
    shell.addEventListener("pointercancel", end);
    shell.addEventListener("dblclick", function () { set(initial); });
    shell.addEventListener("wheel", function (event) {
      event.preventDefault();
      set(turn - event.deltaY / 1200);
    }, { passive: false });
    show();
  }

  // ---------------------------------------------------------------- the equation's steps
  function syncStep() {
    var highest = -1;
    slide.querySelectorAll(".fragment.eq-part.visible").forEach(function (part) {
      highest = Math.max(highest, Number(part.dataset.fragmentIndex));
    });
    step = highest + 1;
    configure();
  }

  /* The panel that explains the symbols. Returns true when the key was for it: the down arrow opens it and the
     up arrow closes it, on the string's slide only. */
  function explain(open) {
    if (!slide || !deck || deck.getCurrentSlide() !== slide) return false;
    if (open === slide.classList.contains("explaining")) return open;
    slide.classList.toggle("explaining", open);
    return true;
  }

  function attach(Reveal) {
    slide = document.querySelector("[data-string-slide]");
    if (!slide) return;
    deck = Reveal;
    // Hovering over a variable, anywhere on the slide, outlines every place it appears.
    var outline = function (event, on) {
      var variable = event.target.closest ? event.target.closest(".var") : null;
      var found = variable && /\bvar-(\w+)/.exec(variable.getAttribute("class"));
      if (!found) return;
      slide.querySelectorAll(".var-" + found[1]).forEach(function (other) { other.classList.toggle("outlined", on); });
    };
    slide.addEventListener("mouseover", function (event) { outline(event, true); });
    slide.addEventListener("mouseout", function (event) { outline(event, false); });
    canvas = slide.querySelector(".string-canvas");
    hint = slide.querySelector(".string-hint");
    context2d = canvas.getContext("2d");
    setGrid();
    slide.querySelectorAll(".knob[data-param]").forEach(wireKnob);
    wireString();
    if (!/print-pdf/.test(window.location.search)) {
      // the audio engine starts on the first key or click anywhere in the deck, before the string is touched
      var warm = function () {
        document.removeEventListener("pointerdown", warm, true);
        document.removeEventListener("keydown", warm, true);
        startAudio();
      };
      document.addEventListener("pointerdown", warm, true);
      document.addEventListener("keydown", warm, true);
    }
    window.addEventListener("resize", draw);
    Reveal.on("fragmentshown", syncStep);
    Reveal.on("fragmenthidden", syncStep);
    Reveal.on("slidechanged", function () {
      slide.classList.remove("explaining");
      send({ type: "damp" });
      syncStep();
      draw();
    });
    Reveal.on("ready", function () {
      syncStep();
      draw();
    });
    Reveal.on("resize", draw);
    Reveal.on("pdf-ready", draw); // the PDF layout moves the slide, so the resting string is drawn again
    syncStep();
    draw();
  }

  return {
    attach: attach,
    explain: explain,
    // stop the string, e.g. when the page that shows the slides puts them away
    quiet: function () {
      send({ type: "damp" });
    },
    // for the deck's checks
    probe: function () {
      return { step: step, intervals: grid && grid.N, snapshots: snapshots.length, audio: audio ? audio.state : "none", rate: audio ? audio.sampleRate : null, pickup: pickup };
    },
    load: function () {
      return new Promise(function (resolve) {
        if (!node) return resolve(null);
        var previous = node.port.onmessage;
        node.port.onmessage = function (event) {
          if (event.data.type === "load") {
            node.port.onmessage = previous;
            resolve(event.data);
          } else {
            previous(event);
          }
        };
        send({ type: "load" });
      });
    },
  };
})();
