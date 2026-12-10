# DMRN+21 talk

Slides for "Efficient Backpropagation for Finite-Difference Nonlinear String Synthesis": a title slide, eight
content slides that advance in click-through screens, and an end slide with the QR code of the project page. Everything is local, so
the deck works without a network.

## Present

Open `index.html` in Chrome, or open the project page (`docs/index.html`, one folder up) and press its
Presentation button: the same slides slide in over the page, and "Go back" returns to it.

| Key | Action |
| --- | --- |
| → or Space | next click or slide |
| ← | back |
| ↓ and ↑ | on the string slide: show and hide the panel that explains every symbol |
| S | speaker notes in a second window |
| F | full screen |
| Esc | overview of all slides |

On the first content slide, click the string to pluck it, or pull it further and let go for a harder pluck;
drag the arrow under it to move the pickup. Each → adds a term to the equation and to the simulation, and
the seven knobs change the string as it rings. `slides.pdf` is a static backup with one page per click
and no sound.

## Change things

| What | How |
| --- | --- |
| Slide text, speaker notes | edit `index.html`; each `<section>` is a slide |
| Colours, sizes | `css/deck.css` |
| A figure | edit `figures/<name>.drawio` in draw.io, run `sh tools/export_figures.sh`, refresh |
| The clicks of "Why make it differentiable?" | the drawing (`figures/why_loop.drawio`) holds only shapes, arrows and symbols. Every word is in `index.html`: the names (`<p class="tag">`), the application names (`<p class="use">`) and the spectrograms and prompt (`<div class="over">`); `left` and `top` place each one in % of the drawing. The dashed gradient is the drawing's second layer, "gradient" (View → Layers in draw.io), exported to `why_loop_gradient.svg` and laid over the figure |
| The five slides drawn live ("Backpropagation: Autodiff", "Checkpointing: Solving Memory", the two "Sine Transform: Allowing Parallelisation" slides and the two slides under the first of them, "Hand-Written CUDA Kernel: Solving Speed") | everything but the two lines of words of each slide's last click is computed and drawn by `js/forward.js`, which runs the paper's update rule, and its sine transform, on a short string. Each slide has a `<div class="forward" data-show="…">` (`cost`, `checkpoints`, `patterns`, `modes` or `kernel`); what each click does is listed at the top of the script and in a comment above each slide in `index.html`. Pulling the string with the pointer plucks it again. The first lines of the script hold the settings: how many points there are and how far the scheme reads either side, the pluck and the string's constants, the row heights, how many places the tape has and how many of them a checkpoint keeps, the speed of every animation, every word in the drawings (`NAMES`), and the heights of the ten gradient bars. Two things are a sketch and not computed: those ten heights, and the equal parts of the bar of time. The two lines of words are `<div class="stores">` in `index.html`. `figures/fdtd_cost.drawio`, `opt_checkpoints.drawio`, `opt_modes.drawio` and `opt_kernel.drawio` are earlier drawings and are no longer shown |
| The spectrograms on that slide | `tools/make_spectrograms.py` draws them from the supplement's recordings; the recordings and the command are in its first lines |
| The live string | knob ranges, defaults and drawing scale are at the top of `StringDemo` in `js/string.js`; the equation and its labels are in `index.html` |
| The charts' words and colours | in `index.html`: `data-title` on each `<div class="chart">` (the name up its side), `data-x` ("Batch Size" under it), `<p class="top">` (the word over it) and the legend at the foot, whose names are repeated in `NAMES` in `js/deck.js`. Ranges and ticks are in `CHARTS` in `js/deck.js`. The four colours are `--auto`, `--checkpoints`, `--modes`, `--kernel` in `css/deck.css` and `COLOURS` in `js/deck.js`: change both |
| Send the slides to someone | `python3 tools/make_standalone.py` writes the whole deck as one HTML file (`output/DMRN21-slides.html` at the top of the repository, or the path you give it): styles, scripts, pictures and fonts are all inside it, so it opens on any computer without a folder beside it or a network. Run it again after the slides change |
| Chart numbers | `python3 tools/make_benchmark_data.py` re-reads `paper_dmrn2026/figures/*.json` |
| QR codes | set the links and icons in `tools/make_qr.py` and run the command in its first lines |

`vendor/` holds reveal.js 6.0.2 and KaTeX 0.19.1, both MIT-licensed.
