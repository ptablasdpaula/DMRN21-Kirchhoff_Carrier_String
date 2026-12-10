"""Build the project page (docs/index.html): the online supplement, with the paper and the talk one slide away.

The page itself is the supplement. Its Paper and Presentation buttons do not leave it or download anything:
each slides a full-window viewer in from the right (the paper's page with zoom; the live slides from
``docs/presentation``, audio included) and "Back to the page" slides it out again.

Inputs: a sound-matching ``results.json`` (from ``sound_matching/evaluate.py``,
assets copied under ``docs/supplement/sound_matching/``) and one or more CLAP
``summary.json`` runs (assets copied under ``docs/supplement/semantic/<pair>/``); the paper's PDF
(``paper_dmrn2026/main.pdf``, copied to ``docs/paper``) and the deck in ``docs/presentation``.
Static HTML and CSS with one inline script, so GitHub Pages can serve the ``docs`` folder as is.
"""

import argparse
import html
import json
import re
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLE = "Efficient Backpropagation for Finite-Difference Nonlinear String Synthesis"
REPO = "https://github.com/ptablasdpaula/DMRN21-Kirchhoff_Carrier_String"
PAPER_PDF = ROOT / "paper_dmrn2026" / "main.pdf"
EVENT = "Digital Music Research Network One-day Workshop · King's College London · 11 December 2026"
DMRN = "https://www.qmul.ac.uk/dmrn/dmrn21/"
AUTHORS = (
    ("Pablo Tablas de Paula", "https://github.com/ptablasdpaula/", "1"),
    ("Rodrigo Diaz", "https://scholar.google.com/citations?user=pFcyfQYAAAAJ&hl=en", "1,2"),
    ("Emmanouil Benetos", "https://www.seresearch.qmul.ac.uk/cmai/people/ebenetos/", "1"),
    ("Joshua D. Reiss", "https://joshreiss.github.io/", "1"),
)
C4DM = "https://c4dm.eecs.qmul.ac.uk"
HHI = "https://www.hhi.fraunhofer.de/en/index.html"
# The abstract of paper_dmrn2026/main.tex, word for word.
ABSTRACT = (
    "Although realistic, finite-difference time-domain schemes are a rare choice in differentiable sound synthesis "
    "due to their slow and memory-hungry backpropagation. We compare ways to reduce this cost for a string whose "
    "tension rises as it vibrates, the Kirchhoff–Carrier model. We propose a method that steps through the string's "
    "modes in parallel and show it is faster than stepping on the spatial grid. We also show that a backward pass "
    "derived by hand as a GPU kernel is faster and lighter than automatic differentiation, even when compiled and "
    "checkpointed. An online supplement applies it to sound matching of recorded guitar and text-guided sound design."
)
BIBTEX = """@inproceedings{Tablas:2026:Efficient,
  title     = {Efficient Backpropagation for Finite-Difference Nonlinear String Synthesis},
  author    = {Tablas de Paula, Pablo and Diaz, Rodrigo and Benetos, Emmanouil and Reiss, Joshua D.},
  booktitle = {Digital Music Research Network One-day Workshop (DMRN+21)},
  year      = {2026},
  month     = dec
}"""
ORDINALS = ("one", "two", "three", "four", "five", "six")
SEMANTIC_TITLE = "Text-guided sound design with CLAP"

# Bootstrap Icons 1.11.3 (MIT licence): the inner markup of each 16 x 16 icon.
ICONS = {
    "arrow-left": (
        '<path fill-rule="evenodd" d="M15 8a.5.5 0 0 0-.5-.5H2.707l3.147-3.146a.5.5 0 1 0-.708-.708l-4 4a.5.5'
        ' 0 0 0 0 .708l4 4a.5.5 0 0 0 .708-.708L2.707 8.5H14.5A.5.5 0 0 0 15 8"/>'
    ),
    "arrows-fullscreen": (
        '<path fill-rule="evenodd" d="M5.828 10.172a.5.5 0 0 0-.707 0l-4.096 4.096V11.5a.5.5 0 0 0-1 0v3.975a'
        ".5.5 0 0 0 .5.5H4.5a.5.5 0 0 0 0-1H1.732l4.096-4.096a.5.5 0 0 0 0-.707m4.344 0a.5.5 0 0 1 .707 0l4.0"
        "96 4.096V11.5a.5.5 0 1 1 1 0v3.975a.5.5 0 0 1-.5.5H11.5a.5.5 0 0 1 0-1h2.768l-4.096-4.096a.5.5 0 0 1"
        " 0-.707m0-4.344a.5.5 0 0 0 .707 0l4.096-4.096V4.5a.5.5 0 1 0 1 0V.525a.5.5 0 0 0-.5-.5H11.5a.5.5 0 0"
        " 0 0 1h2.768l-4.096 4.096a.5.5 0 0 0 0 .707m-4.344 0a.5.5 0 0 1-.707 0L1.025 1.732V4.5a.5.5 0 0 1-1 "
        '0V.525a.5.5 0 0 1 .5-.5H4.5a.5.5 0 0 1 0 1H1.732l4.096 4.096a.5.5 0 0 1 0 .707"/>'
    ),
    "aspect-ratio": (
        '<path d="M0 3.5A1.5 1.5 0 0 1 1.5 2h13A1.5 1.5 0 0 1 16 3.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 '
        '1 0 12.5zM1.5 3a.5.5 0 0 0-.5.5v9a.5.5 0 0 0 .5.5h13a.5.5 0 0 0 .5-.5v-9a.5.5 0 0 0-.5-.5z"/><path d'
        '="M2 4.5a.5.5 0 0 1 .5-.5h3a.5.5 0 0 1 0 1H3v2.5a.5.5 0 0 1-1 0zm12 7a.5.5 0 0 1-.5.5h-3a.5.5 0 0 1 '
        '0-1H13V8.5a.5.5 0 0 1 1 0z"/>'
    ),
    "box-arrow-up-right": (
        '<path fill-rule="evenodd" d="M8.636 3.5a.5.5 0 0 0-.5-.5H1.5A1.5 1.5 0 0 0 0 4.5v10A1.5 1.5 0 0 0 1.'
        "5 16h10a1.5 1.5 0 0 0 1.5-1.5V7.864a.5.5 0 0 0-1 0V14.5a.5.5 0 0 1-.5.5h-10a.5.5 0 0 1-.5-.5v-10a.5."
        '5 0 0 1 .5-.5h6.636a.5.5 0 0 0 .5-.5"/><path fill-rule="evenodd" d="M16 .5a.5.5 0 0 0-.5-.5h-5a.5.5 '
        '0 0 0 0 1h3.793L6.146 9.146a.5.5 0 1 0 .708.708L15 1.707V5.5a.5.5 0 0 0 1 0z"/>'
    ),
    "chevron-left": (
        '<path fill-rule="evenodd" d="M11.354 1.646a.5.5 0 0 1 0 .708L5.707 8l5.647 5.646a.5.5 0 0 1-.708.708'
        'l-6-6a.5.5 0 0 1 0-.708l6-6a.5.5 0 0 1 .708 0"/>'
    ),
    "chevron-right": (
        '<path fill-rule="evenodd" d="M4.646 1.646a.5.5 0 0 1 .708 0l6 6a.5.5 0 0 1 0 .708l-6 6a.5.5 0 0 1-.7'
        '08-.708L10.293 8 4.646 2.354a.5.5 0 0 1 0-.708"/>'
    ),
    "code-slash": (
        '<path d="M10.478 1.647a.5.5 0 1 0-.956-.294l-4 13a.5.5 0 0 0 .956.294zM4.854 4.146a.5.5 0 0 1 0 .708'
        "L1.707 8l3.147 3.146a.5.5 0 0 1-.708.708l-3.5-3.5a.5.5 0 0 1 0-.708l3.5-3.5a.5.5 0 0 1 .708 0m6.292 "
        "0a.5.5 0 0 0 0 .708L14.293 8l-3.147 3.146a.5.5 0 0 0 .708.708l3.5-3.5a.5.5 0 0 0 0-.708l-3.5-3.5a.5."
        '5 0 0 0-.708 0"/>'
    ),
    "easel": (
        '<path d="M8 0a.5.5 0 0 1 .473.337L9.046 2H14a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1h-1.85l1.323 3.837a.5.5 0 '
        "1 1-.946.326L11.092 11H8.5v3a.5.5 0 0 1-1 0v-3H4.908l-1.435 4.163a.5.5 0 1 1-.946-.326L3.85 11H2a1 1"
        ' 0 0 1-1-1V3a1 1 0 0 1 1-1h4.954L7.527.337A.5.5 0 0 1 8 0M2 3v7h12V3z"/>'
    ),
    "file-earmark-pdf": (
        '<path d="M14 14V4.5L9.5 0H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2M9.5 3A1.5 1.5 0 0 0 11 4.'
        '5h2V14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V2a1 1 0 0 1 1-1h5.5z"/><path d="M4.603 14.087a.8.8 0 0 1-.438-.'
        "42c-.195-.388-.13-.776.08-1.102.198-.307.526-.568.897-.787a7.7 7.7 0 0 1 1.482-.645 20 20 0 0 0 1.06"
        "2-2.227 7.3 7.3 0 0 1-.43-1.295c-.086-.4-.119-.796-.046-1.136.075-.354.274-.672.65-.823.192-.077.4-."
        "12.602-.077a.7.7 0 0 1 .477.365c.088.164.12.356.127.538.007.188-.012.396-.047.614-.084.51-.27 1.134-"
        ".52 1.794a11 11 0 0 0 .98 1.686 5.8 5.8 0 0 1 1.334.05c.364.066.734.195.96.465.12.144.193.32.2.518.0"
        "07.192-.047.382-.138.563a1.04 1.04 0 0 1-.354.416.86.86 0 0 1-.51.138c-.331-.014-.654-.196-.933-.417"
        "a5.7 5.7 0 0 1-.911-.95 11.7 11.7 0 0 0-1.997.406 11.3 11.3 0 0 1-1.02 1.51c-.292.35-.609.656-.927.7"
        "87a.8.8 0 0 1-.58.029m1.379-1.901q-.25.115-.459.238c-.328.194-.541.383-.647.547-.094.145-.096.25-.04"
        ".361q.016.032.026.044l.035-.012c.137-.056.355-.235.635-.572a8 8 0 0 0 .45-.606m1.64-1.33a13 13 0 0 1"
        " 1.01-.193 12 12 0 0 1-.51-.858 21 21 0 0 1-.5 1.05zm2.446.45q.226.245.435.41c.24.19.407.253.498.256"
        "a.1.1 0 0 0 .07-.015.3.3 0 0 0 .094-.125.44.44 0 0 0 .059-.2.1.1 0 0 0-.026-.063c-.052-.062-.2-.152-"
        ".518-.209a4 4 0 0 0-.612-.053zM8.078 7.8a7 7 0 0 0 .2-.828q.046-.282.038-.465a.6.6 0 0 0-.032-.198.5"
        '.5 0 0 0-.145.04c-.087.035-.158.106-.196.283-.04.192-.03.469.046.822q.036.167.09.346z"/>'
    ),
    "newspaper": (
        '<path d="M0 2.5A1.5 1.5 0 0 1 1.5 1h11A1.5 1.5 0 0 1 14 2.5v10.528c0 .3-.05.654-.238.972h.738a.5.5 0'
        " 0 0 .5-.5v-9a.5.5 0 0 1 1 0v9a1.5 1.5 0 0 1-1.5 1.5H1.497A1.497 1.497 0 0 1 0 13.5zM12 14c.37 0 .65"
        "4-.211.853-.441.092-.106.147-.279.147-.531V2.5a.5.5 0 0 0-.5-.5h-11a.5.5 0 0 0-.5.5v11c0 .278.223.5."
        '497.5z"/><path d="M2 3h10v2H2zm0 3h4v3H2zm0 4h4v1H2zm0 2h4v1H2zm5-6h2v1H7zm3 0h2v1h-2zM7 8h2v1H7zm3 '
        '0h2v1h-2zm-3 2h2v1H7zm3 0h2v1h-2zm-3 2h2v1H7zm3 0h2v1h-2z"/>'
    ),
    "zoom-in": (
        '<path fill-rule="evenodd" d="M6.5 12a5.5 5.5 0 1 0 0-11 5.5 5.5 0 0 0 0 11M13 6.5a6.5 6.5 0 1 1-13 0'
        ' 6.5 6.5 0 0 1 13 0"/><path d="M10.344 11.742q.044.06.098.115l3.85 3.85a1 1 0 0 0 1.415-1.414l-3.85-'
        '3.85a1 1 0 0 0-.115-.1 6.5 6.5 0 0 1-1.398 1.4z"/><path fill-rule="evenodd" d="M6.5 3a.5.5 0 0 1 .5.'
        '5V6h2.5a.5.5 0 0 1 0 1H7v2.5a.5.5 0 0 1-1 0V7H3.5a.5.5 0 0 1 0-1H6V3.5a.5.5 0 0 1 .5-.5"/>'
    ),
    "zoom-out": (
        '<path fill-rule="evenodd" d="M6.5 12a5.5 5.5 0 1 0 0-11 5.5 5.5 0 0 0 0 11M13 6.5a6.5 6.5 0 1 1-13 0'
        ' 6.5 6.5 0 0 1 13 0"/><path d="M10.344 11.742q.044.06.098.115l3.85 3.85a1 1 0 0 0 1.415-1.414l-3.85-'
        '3.85a1 1 0 0 0-.115-.1 6.5 6.5 0 0 1-1.398 1.4z"/><path fill-rule="evenodd" d="M3 6.5a.5.5 0 0 1 .5-'
        '.5h6a.5.5 0 0 1 0 1h-6a.5.5 0 0 1-.5-.5"/>'
    ),
}

CSS = """
:root{--fg:#212529;--muted:#5f6368;--rule:#dadce0;--panel:#f6f7f9;--accent:#007bff;--accent-dark:#0056b3;
--tab:#e9f2ff;--eyebrow:#0878d8;--ink:#343a40;--mono:ui-monospace,Menlo,Consolas,monospace;
--slide:.6s cubic-bezier(.4,0,.2,1);color-scheme:light}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:#fff;color:var(--fg);overflow-x:hidden;
font:16px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{color:var(--accent-dark);text-decoration:underline}

/* header: title, authors and the pill buttons */
.site-header{text-align:center;padding:1.75rem 1rem 1rem}
.site-header h1{font-size:2.25rem;font-weight:700;line-height:1.2;margin:0 auto 1rem;max-width:1340px;
text-wrap:balance}
.lead{font-size:1.25rem;font-weight:300;margin:0 0 .5rem}.lead sup{font-size:.6em}
.affil{color:var(--muted)}.event{color:var(--muted);margin:0 0 .9rem}
.hero-buttons{display:flex;flex-wrap:wrap;justify-content:center;gap:8px}
.pill{display:inline-flex;align-items:center;gap:.45rem;font:inherit;line-height:1.5;padding:.375rem .85rem;
border:1px solid var(--ink);border-radius:20px;background:#fff;color:var(--ink);cursor:pointer;white-space:nowrap}
.pill:hover{background:var(--ink);color:#fff;text-decoration:none}
.pill svg{width:1em;height:1em;fill:currentColor;flex:none}
.pill.small{font-size:.875rem;padding:.2rem .7rem}

/* the page: contents on the left, the supplement on the right */
.app-shell{display:grid;grid-template-columns:220px minmax(0,1fr);gap:28px;max-width:1500px;margin:0 auto;
padding:1rem 28px 0}
.side-tabs{position:sticky;top:18px;align-self:start;max-height:calc(100vh - 36px);overflow:auto;
border-right:1px solid var(--rule);padding:.5rem 14px .5rem 0}
.tab-label{display:block;background:var(--tab);color:var(--accent-dark);font-weight:600;padding:10px 12px;
margin:2px 0;border-radius:6px}
.section-nav{list-style:none;margin:.35rem 0 .75rem;padding:0 0 0 2px;font-size:.78rem}
.section-nav ol{list-style:none;margin:.15rem 0 .5rem;padding:0 0 0 10px}
.section-nav a{display:block;padding:3px 8px;border-left:2px solid transparent;color:#5f6871;
border-radius:0 4px 4px 0}
.section-nav a:hover{background:#f1f4f6;color:#274f69;text-decoration:none}
.section-nav>li>a{font-weight:600;color:#3c4349;margin-top:.3rem}
.section-nav a.current{border-left-color:#274f69;color:#274f69;background:#eef2f5;font-weight:600}
.content{min-width:0;padding-bottom:3rem}

/* text of the page */
.content>h2:first-child,.eyebrow+h2{margin-top:0}
.eyebrow{text-transform:uppercase;letter-spacing:.12em;color:var(--eyebrow);font-size:.78rem;font-weight:700;
margin:3.5rem 0 .4rem}
h2{font-size:2rem;font-weight:600;line-height:1.2;margin:3.5rem 0 .5rem;text-wrap:balance;scroll-margin-top:16px}
hr{border:0;border-top:1px solid var(--rule);margin:.25rem 0 1.25rem}
h3{font-size:1.25rem;font-weight:600;line-height:1.3;margin:2rem 0 .5rem;scroll-margin-top:16px}
h4{font-size:1rem;font-weight:600;color:var(--muted);margin:1.2rem 0 .3rem}
.content p,.content li{max-width:78ch}.muted{color:var(--muted)}.small{font-size:.9rem}
.abstract{background:var(--panel);border-radius:8px;padding:1.2rem 1.5rem;max-width:92ch}
.content .abstract p{max-width:none;margin:0}
.note{background:var(--panel);border-left:3px solid var(--eyebrow);padding:.8rem 1rem;border-radius:0 6px 6px 0;
margin:1rem 0;max-width:86ch}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem 1.6rem;align-items:start}
.grid>*{min-width:0}
img{max-width:100%;height:auto;display:block;border:1px solid var(--rule);background:#fff}
audio{width:100%;max-width:420px;display:block;margin:.3rem 0}
table{border-collapse:collapse;font-size:.92rem;margin:.5rem 0;width:100%}
th,td{text-align:left;vertical-align:top;padding:.3rem .6rem;border-bottom:1px solid var(--rule)}
th{font-size:.78rem;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);font-weight:500}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.tablewrap{overflow-x:auto}
code,pre{font-family:var(--mono);font-size:.85em}
pre{background:var(--panel);padding:.8rem;border-radius:6px;overflow-x:auto}
.tag{font-size:.78rem;font-weight:400;background:var(--panel);border-radius:4px;padding:.1rem .5rem;
color:var(--accent-dark)}
footer{text-align:center;font-size:.85rem;color:var(--muted);padding:1rem 1rem 2rem}

/* Paper and Presentation are not part of the page: each is a full-window viewer that slides in from the right
   while the page slides out to the left, and slides back out when it is closed. */
.page{transition:transform var(--slide)}
body.viewing{overflow:hidden}
body.viewing .page{transform:translateX(-100%)}
.viewer{position:fixed;inset:0;z-index:10;display:flex;flex-direction:column;background:#fff;
transform:translateX(100%);visibility:hidden;transition:transform var(--slide),visibility 0s .6s}
.viewer.open{transform:none;visibility:visible;transition:transform var(--slide)}
body.instant .page,body.instant .viewer{transition:none}
@media (prefers-reduced-motion:reduce){.page,.viewer,.viewer.open{transition:none}html{scroll-behavior:auto}}
.viewer-bar{flex:none;display:flex;align-items:center;gap:4px;padding:3px 10px;font-size:.85rem;
border-bottom:1px solid var(--rule)}
.back,.tool{display:inline-flex;align-items:center;gap:.35rem;border:0;background:none;font:inherit;
color:var(--muted);cursor:pointer;padding:.2rem .5rem;border-radius:6px;white-space:nowrap}
.back{color:var(--accent-dark);font-weight:600;margin-right:auto}
.back:hover,.tool:hover{background:var(--tab);color:var(--accent-dark);text-decoration:none}
.back svg,.tool svg{width:1em;height:1em;fill:currentColor;flex:none}
.viewer-body{flex:1 1 0;min-height:0}
.paper-stage{overflow:auto;background:#e9ebee;padding:24px}
.paper-stage img{display:block;margin:0 auto;max-width:none;border:1px solid var(--rule);
box-shadow:0 2px 18px rgba(0,0,0,.18)}
.deck-stage iframe{display:block;width:100%;height:100%;border:0}

@media (max-width:900px){
.site-header h1{font-size:1.6rem}.lead{font-size:1.05rem}
.app-shell{grid-template-columns:minmax(0,1fr);gap:14px;padding:.5rem 16px 0}
.side-tabs{display:none}
.paper-stage{padding:12px}
}
"""

SCRIPT = """
(function () {
  var viewers = {
    paper: document.getElementById("viewer-paper"),
    presentation: document.getElementById("viewer-presentation"),
  };
  var deck = document.querySelector(".deck-stage iframe");
  var sheet = document.querySelector(".paper-stage img");
  var open = null;
  var openedHere = false;
  var zoom = 1;

  function each(selector, action) { Array.prototype.forEach.call(document.querySelectorAll(selector), action); }
  function loadDeck() {
    if (deck && !deck.getAttribute("src")) deck.src = deck.dataset.src;
  }
  function post(method, args) {
    if (deck && deck.contentWindow) {
      deck.contentWindow.postMessage(JSON.stringify({ method: method, args: args || [] }), "*");
    }
  }

  // The paper starts fitted to the window; zooming widens the sheet and the stage scrolls.
  function layoutPaper() {
    var stage = sheet.parentNode;
    var pad = parseFloat(getComputedStyle(stage).paddingLeft) * 2;
    var fit = Math.min(stage.clientWidth - pad, (stage.clientHeight - pad) * Number(sheet.dataset.ratio));
    sheet.style.width = Math.round(Math.max(240, fit) * zoom) + "px";
  }
  function setZoom(value) {
    zoom = Math.min(6, Math.max(1, value));
    layoutPaper();
  }

  // Slide a viewer in over the page (name) or slide back to the page (null).
  function show(name, instant) {
    name = viewers[name] ? name : null;
    if (name === open) return;
    if (instant) document.body.classList.add("instant");
    Object.keys(viewers).forEach(function (key) { viewers[key].classList.toggle("open", key === name); });
    document.body.classList.toggle("viewing", !!name);
    each(".page audio", function (audio) { audio.pause(); });
    // the slides fall silent when they are put away (their string would otherwise ring on, out of sight)
    if (open === "presentation" && deck.contentWindow) deck.contentWindow.postMessage("quiet", "*");
    open = name;
    if (name === "paper") setZoom(1);
    if (name === "presentation") {
      loadDeck();
      window.setTimeout(function () { if (open === "presentation") deck.focus(); }, instant ? 0 : 650);
    }
    if (instant) {
      void document.body.offsetWidth;
      document.body.classList.remove("instant");
    }
  }
  function sync(instant) { show(decodeURIComponent(location.hash.slice(1)), instant); }
  function close() {
    if (openedHere) {
      history.back();
    } else {
      history.replaceState(null, "", location.pathname + location.search);
      sync(false);
    }
    openedHere = false;
  }

  document.addEventListener("click", function (event) {
    var target = event.target.closest("[data-open],[data-close],[data-deck],[data-zoom]");
    if (!target) return;
    event.preventDefault();
    if (target.dataset.open) {
      openedHere = true;
      location.hash = target.dataset.open;
    } else if (target.hasAttribute("data-close")) {
      close();
    } else if (target.dataset.deck === "fullscreen") {
      if (deck.requestFullscreen) deck.requestFullscreen();
      deck.focus();
    } else if (target.dataset.zoom === "fit") {
      setZoom(1);
    } else {
      setZoom(zoom * (target.dataset.zoom === "in" ? 1.3 : 1 / 1.3));
    }
  });
  window.addEventListener("hashchange", function () { sync(false); });
  window.addEventListener("resize", function () { if (open === "paper") layoutPaper(); });

  // Keys while a viewer is open and the keyboard is not inside the slides themselves.
  document.addEventListener("keydown", function (event) {
    if (!open || event.metaKey || event.ctrlKey || event.altKey) return;
    var origin = event.target.closest ? event.target : document.body;
    var onControl = origin.closest("button,a");
    var method = null;
    if (event.key === "Escape") {
      close();
    } else if (open === "paper") {
      if (event.key === "+" || event.key === "=") setZoom(zoom * 1.3);
      else if (event.key === "-") setZoom(zoom / 1.3);
      else if (event.key === "0") setZoom(1);
      else return;
    } else {
      if (event.key === "ArrowRight" || event.key === "PageDown" || (event.key === " " && !onControl)) method = "next";
      else if (event.key === "ArrowLeft" || event.key === "PageUp") method = "prev";
      else return;
      post(method);
    }
    event.preventDefault();
  });

  // Keep the current section marked in the contents on the left.
  var sections = [];
  each(".section-nav a[href^='#']", function (link) {
    var element = document.getElementById(link.getAttribute("href").slice(1));
    if (element) sections.push({ link: link, element: element });
  });
  function mark() {
    var active = null;
    sections.forEach(function (entry) {
      if (entry.element.getBoundingClientRect().top <= window.innerHeight * 0.35) active = entry;
    });
    sections.forEach(function (entry) { entry.link.classList.toggle("current", entry === active); });
  }
  window.addEventListener("scroll", mark, { passive: true });
  mark();

  sync(true);
  // Warm the slides up once the page has settled, so that sliding to them is immediate.
  window.addEventListener("load", function () { window.setTimeout(loadDeck, 1500); });
})();
"""


def e(x):
    return html.escape(str(x))


def fmt(x, digits=3):
    if x is None:
        return "–"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x}"
    ax = abs(x)
    if ax != 0 and (ax < 1e-2 or ax >= 1e5):
        return f"{x:.{digits - 1}e}"
    return f"{x:.{digits}g}"


def table(headers, rows, numeric=()):
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{e(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def sound_matching_section(results, base):
    stats = results["manifest"]["statistics"]
    split_lines = "; ".join(
        f"{split}: {s['acoustic_guitar']} acoustic-guitar notes of {s['total']}, "
        + ", ".join(f"{k} −{v}" for k, v in s["removed_by_quality"].items())
        + f", pool {s['pool']}"
        for split, s in stats.items()
    )
    out = [
        chapter(1, "sound-matching", "Sound matching on recorded guitar notes"),
        f"<p>Target notes come from the NSynth dataset's acoustic-guitar subset, excluding notes labelled with the "
        "<code>reverb</code>, <code>distortion</code>, <code>multiphonic</code> or <code>tempo-synced</code> "
        "qualities "
        f"({e(split_lines)}). Each note is trimmed to its first 3 s. All ten string parameters are fitted blind: "
        "density, tension, "
        "radius, Young's modulus, length, pluck amplitude, the two damping coefficients, and the pluck and pickup "
        "positions. "
        "The pitch label is never used in the fit; it is only reported afterwards. The loss is the cumulative "
        "energy loss "
        "(<code>cels-audio</code>, log-frequency weighted, all four cumulative directions) on unit-RMS waveforms "
        "at 16 kHz, so level is not fitted "
        f"and the pluck amplitude acts only through the string's nonlinearity. No body model is used.</p>",
        "<p>Stage A runs 128 quasi-random starts over a whole string family (steel-core or nylon-core homogeneous "
        "equivalents) on a "
        "coarse grid whose interval count is set by the family's highest fundamental; stage B refines the eight "
        "best distinct "
        "candidates in a narrow box around the winner on a grid with as many intervals as that box allows. Both "
        "stages use Adam on "
        "box logits with per-candidate plateau decay and keep each candidate's lowest-loss iterate.</p>",
        '<div class="note small">Identifiability: the waveform determines f₀ = √(T/μ)/(2L), the inharmonicity B = '
        "π²EI/(TL²), the two decays, "
        "the pluck and pickup fractions and, weakly through the pitch glide, the nonlinearity EA/T. Density, "
        "radius, modulus, tension and "
        "length are not individually identifiable; the catalogue lookup below (D'Addario unit weights, Woodhouse "
        "et al. 2012 bending "
        "stiffness per construction class) is what turns a fit into a physical string, scale length and fret.</div>",
    ]
    for entry in results["notes"]:
        note = entry["note"]
        out.append(
            f'<h3 id="{e(note["note_str"])}">{e(note["note_str"])} <span class="tag">MIDI {note["pitch"]} · '
            f"{fmt(note['label_f0_hz'], 4)} Hz · velocity {note['velocity']}</span></h3>"
        )
        for family, rec in entry["families"].items():
            win = ' <span class="tag">best family</span>' if family == entry["winner"] else ""
            assets = rec["assets"]
            out.append(f'<h4>{e(family)} family{win}</h4><div class="grid"><div>')
            if "target_matched_level.wav" in assets:
                out.append(
                    '<p class="small muted">target (level-matched)</p><audio controls preload="none" '
                    f'src="{base}/{e(assets["target_matched_level.wav"])}"></audio>'
                )
            if "fit.wav" in assets:
                out.append(
                    '<p class="small muted">fit</p><audio controls preload="none" '
                    f'src="{base}/{e(assets["fit.wav"])}"></audio>'
                )
            d, f = rec["derived"], rec["fitted"]
            out.append(
                table(
                    ["metric", "value"],
                    [
                        ["CeL (lower is better)", fmt(rec["loss"], 4)],
                        ["log-spectral distance", f"{fmt(rec['log_spectral_distance_db'], 3)} dB"],
                        ["fitted f₁", f"{fmt(d['f1_hz'], 4)} Hz ({rec['f1_cents_vs_label']:+.0f} cents vs label)"],
                        ["inharmonicity B", fmt(d["B"])],
                        ["mass per length μ", f"{fmt(f['mu_kg_per_m'] * 1e3)} g/m"],
                        [
                            "stage A / B evaluations",
                            f"{rec['stages']['A']['evaluations']} / {rec['stages']['B']['evaluations']}",
                        ],
                        [
                            "stage A / B grid",
                            f"{rec['stages']['A']['grid']['intervals']} intervals at "
                            f"{rec['stages']['A']['grid']['integration_rate'] // 1000} kHz / "
                            f"{rec['stages']['B']['grid']['intervals']} at "
                            f"{rec['stages']['B']['grid']['integration_rate'] // 1000} kHz",
                        ],
                    ],
                    numeric=(1,),
                )
            )
            p = rec["physical"]
            if rec.get("at_bounds"):
                out.append(
                    f'<p class="small muted">On a family-box bound: {e(", ".join(rec["at_bounds"]))}. The waveform '
                    "does not pin these down individually; see the caveat above.</p>"
                )
            out.append(
                table(
                    ["parameter", "fitted"],
                    [
                        ["density ρ", f"{fmt(p['material_density'], 4)} kg/m³"],
                        ["tension T", f"{fmt(p['tension'], 4)} N"],
                        ["radius r", f"{fmt(p['radius'] * 1e3)} mm"],
                        ["Young's modulus E", f"{fmt(p['young_modulus'] / 1e9)} GPa"],
                        ["length L", f"{fmt(p['length'] * 100, 4)} cm"],
                        ["pluck amplitude", f"{fmt(p['amplitude'] * 1e3)} mm"],
                        ["σ₀", f"{fmt(p['sigma_0'])} s⁻¹"],
                        ["σ₁", f"{fmt(p['sigma_1'])} m²/s"],
                        ["pluck position", fmt(p["pluck_position"])],
                        ["pickup position", fmt(p["pickup_position"])],
                    ],
                    numeric=(1,),
                )
            )
            out.append("</div><div>")
            if "spectrograms.png" in assets:
                out.append(f'<img src="{base}/{e(assets["spectrograms.png"])}" alt="target and fit spectrograms">')
            if "fit.gif" in assets:
                out.append(
                    '<p class="small muted">optimisation, iteration 0 to the end (current best candidate)</p><img '
                    f'src="{base}/{e(assets["fit.gif"])}" alt="optimisation animation" loading="lazy">'
                )
            out.append("</div></div>")
            if rec["catalogue"]:
                out.append(
                    '<p class="small muted">Nearest real strings (D\'Addario) by (μ, T, B) in log space, over 25.5 '
                    "in, 24.75 in and 650 mm scales and frets 0–12:</p>"
                )
                out.append(
                    table(
                        [
                            "string",
                            "construction",
                            "gauge (in)",
                            "scale",
                            "fret",
                            "predicted T",
                            "predicted B",
                            "distance",
                        ],
                        [
                            [
                                e(m["code"]),
                                e(m["material"] or m["class"]),
                                f"{m['diameter_in']:.3f}",
                                e(m["scale"]),
                                m["fret"],
                                f"{m['tension_n']:.0f} N",
                                fmt(m["B"]),
                                fmt(m["distance"]),
                            ]
                            for m in rec["catalogue"]
                        ],
                        numeric=(2, 4, 5, 6, 7),
                    )
                )
    return "\n".join(out)


def semantic_section(runs, base):
    out = [
        chapter(2, "semantic", SEMANTIC_TITLE),
        "<p>Following Text2FX, the string's parameters are optimised so that the CLAP audio embedding of the "
        "rendered sound moves along "
        "the direction from a contrasting prompt to a target prompt: the loss is one minus the displacement of the "
        "embedding along that direction (a margin objective). The string box is wide: stress 50 MPa–1 GPa, "
        "radius 0.15–0.6 mm, length 0.5–1 m, a material axis from nylon to steel, dampings over three decades, and "
        "free pluck and pickup positions. "
        "Each 2.5 s clip is peak-normalised before CLAP (so loudness is not a lever) and tiled four times to "
        "CLAP's 10 s window, exactly as "
        "the model's own preprocessing does. Every prompt pair is run in both directions from the same 32 starts "
        "(start 0 is the paper's string).</p>",
    ]
    for run in runs:
        s = run["summary"]
        out.append(f'<h3 id="{e(s["pair"])}">{e(s["pair"].replace("_", " vs "))}</h3>')
        grid = s["grid"]
        out.append(
            f'<p class="small muted">{grid["intervals"]} intervals at {grid["integration_rate"] // 1000} kHz '
            "internal rate, 48 kHz output, "
            f"{s['evaluations']} iterations, {s['seconds'] / 60:.0f} min on {e(s.get('gpu') or 'GPU')}; baseline "
            "similarities to the two prompts: "
            f"silence {', '.join(f'{v:.3f}' for v in s['baseline_similarity']['silence'])}, white noise "
            f"{', '.join(f'{v:.3f}' for v in s['baseline_similarity']['noise'])}.</p>"
        )
        for d, direction in enumerate(s["directions"]):
            out.append(f"<h4>towards “{e(direction['target'])}” (away from “{e(direction['contrast'])}”)</h4>")
            gif = run["assets"].get(f"dir{d}.gif")
            out.append('<div class="grid"><div>')
            for it in [x for x in s["selected"] if x["direction"] == d]:
                tag = it["tag"]
                out.append(
                    f'<p class="small muted">start {it["start_index"]}: similarity to target '
                    f"{it['s_plus_start']:.3f} → {it['s_plus_end']:.3f} "
                    f"(gain {it['gain']:+.3f}); f₀ {it['perceptual_start']['f0_hz']:.0f} → "
                    f"{it['perceptual_end']['f0_hz']:.0f} Hz</p>"
                )
                for stage in ("start", "end"):
                    key = f"{tag}_{stage}.wav"
                    if key in run["assets"]:
                        out.append(f'<audio controls preload="none" src="{base}/{e(run["assets"][key])}"></audio>')
                if f"{tag}.png" in run["assets"]:
                    out.append(
                        f'<img src="{base}/{e(run["assets"][f"{tag}.png"])}" alt="start and end spectrograms" '
                        'loading="lazy">'
                    )
            out.append("</div><div>")
            if gif:
                out.append(
                    '<p class="small muted">optimisation of the best start, iteration 0 to the end</p><img '
                    f'src="{base}/{e(gif)}" alt="optimisation animation" loading="lazy">'
                )
            items = [x for x in s["items"] if x["direction"] == d]
            items.sort(key=lambda x: -x["gain"])
            rows = [
                [
                    x["start_index"],
                    f"{x['s_plus_start']:.3f}",
                    f"{x['s_plus_end']:.3f}",
                    f"{x['gain']:+.3f}",
                    f"{x['perceptual_end']['f0_hz']:.0f}",
                    fmt(x["perceptual_end"]["B"]),
                    f"{x['perceptual_end']['t60_mode1_s']:.2f}",
                    f"{x['material_end']['rho']:.0f}",
                    f"{x['material_end']['E'] / 1e9:.1f}",
                    f"{x['material_end']['T']:.0f}",
                ]
                for x in items[:8]
            ]
            out.append(
                table(
                    ["start", "s⁺ start", "s⁺ end", "gain", "f₀ (Hz)", "B", "T60₁ (s)", "ρ", "E (GPa)", "T (N)"],
                    rows,
                    numeric=range(10),
                )
            )
            out.append("</div></div>")
    return "\n".join(out)


def icon(name):
    return f'<svg viewBox="0 0 16 16" aria-hidden="true">{ICONS[name]}</svg>'


def chapter(number, anchor, title):
    """A chapter heading of the page: a small label, the title and a rule."""
    return f'<p class="eyebrow">Chapter {ORDINALS[number - 1]}</p><h2 id="{anchor}">{e(title)}</h2><hr>'


def header_html():
    authors = ", ".join(
        f'<a href="{e(link)}" target="_blank" rel="noopener">{e(name)}</a><sup>{marks}</sup>'
        for name, link, marks in AUTHORS[:-1]
    )
    name, link, marks = AUTHORS[-1]
    authors += f' and <a href="{e(link)}" target="_blank" rel="noopener">{e(name)}</a><sup>{marks}</sup>'
    # Paper and Presentation slide a viewer in; without scripts they are ordinary links to the same files.
    return (
        f'<header class="site-header"><h1>{e(TITLE).replace("-", "&#8209;")}</h1><p class="lead">{authors}</p>'
        f'<p class="lead affil"><sup>1</sup><a href="{C4DM}" target="_blank" rel="noopener">'
        "Centre for Digital Music (C4DM)</a>, Queen Mary University of London<br>"
        f'<sup>2</sup><a href="{HHI}" target="_blank" rel="noopener">Fraunhofer HHI</a>, Berlin</p>'
        f'<p class="event"><a href="{DMRN}" target="_blank" rel="noopener">DMRN+21</a> · {e(EVENT)}</p>'
        '<div class="hero-buttons">'
        f'<a class="pill" href="paper/paper.pdf" data-open="paper">{icon("newspaper")} Paper</a>'
        f'<a class="pill" href="presentation/index.html" data-open="presentation">{icon("easel")} Presentation</a>'
        f'<a class="pill" href="{REPO}" target="_blank" rel="noopener">{icon("code-slash")} Code Repository</a>'
        "</div></header>"
    )


def sidebar_html(results, pairs):
    """The contents on the left: ``(anchor, label, [(anchor, label), ...])`` entries, nested one level."""
    entries = [("abstract", "Abstract", [])]
    if results is not None:
        notes = [
            (entry["note"]["note_str"], f"MIDI {entry['note']['pitch']} · {entry['note']['label_f0_hz']:.0f} Hz")
            for entry in results["notes"]
        ]
        entries.append(("sound-matching", "1 &nbsp;Sound matching", notes))
    if pairs:
        entries.append(("semantic", "2 &nbsp;Text-guided design", pairs))
    entries.append(("cite", "Citation", []))
    items = []
    for anchor, label, children in entries:
        inner = "".join(f'<li><a href="#{e(a)}">{text}</a></li>' for a, text in children)
        items.append(f'<li><a href="#{e(anchor)}">{label}</a>{f"<ol>{inner}</ol>" if inner else ""}</li>')
    return (
        '<nav class="side-tabs" aria-label="Contents"><span class="tab-label">On this page</span>'
        f'<ol class="section-nav">{"".join(items)}</ol></nav>'
    )


def kept_semantic_section(page):
    """The text-guided section of the page being replaced, and its ``(anchor, title)`` pairs.

    That section is written from the CLAP runs' ``summary.json`` files, which live with the runs and not in
    this repository. A rebuild without ``--semantic`` therefore carries the section over as it was last built.
    """
    if not page.exists():
        return None, []
    found = re.search(
        r'<h2 id="semantic">.*?</h2>(?:<hr>)?(.*?)'
        r'(?=(?:<p class="eyebrow">[^<]*</p>)?<h2 id="(?:verification|cite)")',
        page.read_text(),
        re.S,
    )
    if not found:
        return None, []
    body = found.group(1).strip()
    return chapter(2, "semantic", SEMANTIC_TITLE) + "\n" + body, re.findall(r'<h3 id="([^"]+)">(.*?)</h3>', body)


def content_html(results, semantic_html, base):
    parts = [
        '<div class="content">',
        '<h2 id="abstract">Abstract</h2><hr>',
        f'<div class="abstract"><p>{e(ABSTRACT)}</p></div>',
        "<p>The abstract shows that a nonlinear FDTD Kirchhoff–Carrier string can be backpropagated quickly and in "
        "flat memory with the adjoint method and "
        "checkpointing, compiled into a CUDA kernel. "
        "This page shows two things those gradients are for: fitting the string to recorded guitar notes, and "
        "steering it with text through a CLAP embedding. "
        "The optimisations below run on that kernel. "
        "Every optimisation below keeps the string's physical parameters inside a box by a sigmoid "
        "reparameterisation, uses Adam with per-candidate plateau decay, "
        "and runs many candidates as one GPU batch.</p>",
    ]
    if results is not None:
        parts.append(sound_matching_section(results, base + "/sound_matching"))
    if semantic_html:
        parts.append(semantic_html)
    parts.append(
        '<h2 id="cite">Citation</h2><hr>'
        f"<p>If you use this work, please cite:</p><pre><code>{e(BIBTEX)}</code></pre></div>"
    )
    return "\n".join(parts)


def image_size(path):
    """Width and height of a PNG, from its header."""
    with open(path, "rb") as handle:
        header = handle.read(24)
    return struct.unpack(">II", header[16:24])


def paper_viewer(docs_dir):
    """The paper viewer: the page itself filling the window, fitted to it, with zoom and a small way back."""
    paper = Path(docs_dir) / "paper"
    width, height = image_size(paper / "paper.png")
    # The vector page stays sharp at any zoom; the PNG stands in where the SVG was not drawn.
    source = "paper/paper.svg" if (paper / "paper.svg").exists() else "paper/paper.png"
    return (
        '<section class="viewer" id="viewer-paper" aria-label="Paper"><div class="viewer-bar">'
        f'<a class="back" href="#" data-close>{icon("arrow-left")} Go back</a>'
        f'<button class="tool" type="button" data-zoom="out" aria-label="Zoom out">{icon("zoom-out")}</button>'
        f'<button class="tool" type="button" data-zoom="in" aria-label="Zoom in">{icon("zoom-in")}</button>'
        f'<button class="tool" type="button" data-zoom="fit">{icon("aspect-ratio")} Fit</button>'
        f'<a class="tool" href="paper/paper.pdf" download>{icon("file-earmark-pdf")} Download</a></div>'
        f'<div class="viewer-body paper-stage"><img src="{source}" data-ratio="{width / height:.5f}" '
        'alt="The one-page paper: introduction, the Kirchhoff–Carrier string, the four backpropagation methods and '
        'the table of their memory and time"></div></section>'
    )


def presentation_viewer():
    """The presentation viewer: the live slides on their own, audio included, with a small way back."""
    return (
        '<section class="viewer" id="viewer-presentation" aria-label="Presentation"><div class="viewer-bar">'
        f'<a class="back" href="#" data-close>{icon("arrow-left")} Go back</a>'
        f'<button class="tool" type="button" data-deck="fullscreen">{icon("arrows-fullscreen")} Full screen</button>'
        "</div>"
        '<div class="viewer-body deck-stage"><iframe title="Slides of the talk" data-src="presentation/index.html" '
        'allow="fullscreen; autoplay" allowfullscreen></iframe></div></section>'
    )


def sync_paper(docs_dir):
    """Copy the paper's PDF into the site and, when PyMuPDF is installed, redraw the page shown in the viewer."""
    target = Path(docs_dir) / "paper"
    target.mkdir(parents=True, exist_ok=True)
    if not PAPER_PDF.exists():
        return
    shutil.copyfile(PAPER_PDF, target / "paper.pdf")
    try:
        import pymupdf
    except ImportError:
        print(
            "PyMuPDF is not installed: kept the existing drawings of the paper's page (run with pymupdf to redo them)"
        )
        return
    page = pymupdf.open(PAPER_PDF)[0]
    (target / "paper.svg").write_text(page.get_svg_image(text_as_path=True))
    page.get_pixmap(matrix=pymupdf.Matrix(3, 3), alpha=False).save(target / "paper.png")


def build(results_path, semantic_runs, docs_dir, base="supplement"):
    docs_dir = Path(docs_dir)
    results = None
    if results_path is not None:
        with open(results_path) as handle:
            results = json.load(handle)
    if semantic_runs:
        semantic_html = semantic_section(semantic_runs, base + "/semantic")
        pairs = [(run["summary"]["pair"], e(run["summary"]["pair"].replace("_", " vs "))) for run in semantic_runs]
    else:
        semantic_html, pairs = kept_semantic_section(docs_dir / "index.html")
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1">',
        f"<title>{e(TITLE)}</title><style>{CSS}</style></head><body>",
        '<div class="page">',
        header_html(),
        '<main class="app-shell">',
        sidebar_html(results, pairs),
        content_html(results, semantic_html, base),
        "</main>",
        f"<footer>&copy; 2026 {e(TITLE)}</footer></div>",
        paper_viewer(docs_dir),
        presentation_viewer(),
        f"<script>{SCRIPT}</script></body></html>",
    ]
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "index.html").write_text("\n".join(parts))
    (docs_dir / ".nojekyll").touch()
    return docs_dir / "index.html"


def collect_semantic(run_dirs, assets_root):
    """Copy CLAP runs' summaries, audio, images and GIFs to assets_root/<pair>/ and return the run records.

    A run already under ``assets_root`` (the published one) is read in place.
    """
    runs = []
    for run_dir in map(Path, run_dirs):
        summary = json.loads((run_dir / "summary.json").read_text())
        target = Path(assets_root) / summary["pair"]
        target.mkdir(parents=True, exist_ok=True)
        if run_dir.resolve() == target.resolve():
            files = [path for path in target.iterdir() if path.is_file()]
        else:
            files = [
                *(run_dir / "audio").glob("*"),
                *(run_dir / "img").glob("*"),
                *run_dir.glob("dir*.gif"),
                run_dir / "summary.json",
            ]
            for path in files:
                shutil.copy(path, target / path.name)
        assets = {path.name: f"{summary['pair']}/{path.name}" for path in sorted(files) if path.name != "summary.json"}
        runs.append({"summary": summary, "assets": assets})
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument(
        "--sound", type=Path, default=None, help="sound-matching results.json (default: the one under --docs)"
    )
    parser.add_argument(
        "--semantic",
        type=Path,
        nargs="*",
        default=None,
        help="CLAP run directories to copy in (default: the runs already under --docs)",
    )
    args = parser.parse_args(argv)
    sound = args.sound or args.docs / "supplement" / "sound_matching" / "results.json"
    semantic = (
        args.semantic
        if args.semantic is not None
        else sorted(p.parent for p in (args.docs / "supplement" / "semantic").glob("*/summary.json"))
    )
    runs = collect_semantic(semantic, args.docs / "supplement" / "semantic")
    sync_paper(args.docs)
    path = build(sound if sound.exists() else None, runs, args.docs)
    print(f"wrote {path} ({path.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
