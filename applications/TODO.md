# To do

Asked for on 10 December 2026 and not done: both need the cluster's GPU, which could not be reached from the
laptop that night. Nothing in `applications/` has been changed for them yet.

## 1. Sound matching: redo the NSynth fits with less pitch glide

**What was noticed.** The fitted notes glide in pitch far too much at the start. The suspicion was that Young's
modulus or the radius is exaggerated; the idea was to start closer to the parameters we want.

**What the stored fits show** (`docs/supplement/sound_matching/results.json`). The glide at the pluck follows
from the tension rise of the Kirchhoff–Carrier term. For the raised-cosine pluck of half-width `w L` (`w` = 0.08):

    ΔT / T = E · π r² · a² · π² / (8 · w · L² · T)        glide = 600 · log2(1 + ΔT / T) cents

| Note | Winner | E (GPa) | r (mm) | a (mm) | ΔT / T | Glide at the pluck |
| --- | --- | --- | --- | --- | --- | --- |
| 010-040-050 | nylon | 1.1 | 0.594 | 4.96 | 0.05 | 44 cents |
| 010-050-100 | steel | 81.6 | 0.280 | 4.97 | 0.42 | 305 cents |
| 010-059-127 | steel | 171.2 | 0.198 | 4.76 | 0.74 | 479 cents |
| 021-067-025 | steel | 218.4 | 0.320 | 5.00 | 1.58 | 822 cents |
| 010-076-050 | steel | 215.5 | 0.158 | 4.98 | 0.55 | 382 cents |

A real guitar string glides by a few cents, perhaps 10 to 20 when plucked hard. The main cause is the pluck
amplitude, not E or r on their own: it sits at the top of its range (5 mm) in eight of the ten fits. The loss
compares unit-RMS signals, so the amplitude does not change the level and acts only through the nonlinearity.
The narrow pluck makes it worse: for the same amplitude it stretches the string about five times more than a
triangular pluck.

**Suggested change** (`sound_matching/fit.py`, `sound_matching/boxes.py`).

- Bound the glide at the pluck, for example to 15 cents, by limiting the amplitude given the other parameters
  (`a ≤ sqrt(cap · 8 w L² T / (E π r² π²))` with `cap = 2^(cents / 600) − 1`), wherever the box is decoded. The
  amplitude range then needs a lower end well under 0.2 mm (about 0.05 mm), since the limit can fall near 0.2 mm
  for a thick, stiff, short string.
- Report the glide in `fit.json` and `results.json`.
- Optionally draw the starts near real strings (the catalogue in `sound_matching/catalogue.json`) instead of over
  the whole family box. The pitch label must still not enter the fit.
- Rerun the five notes (`sbatch hpc/job.sh hpc/applications.sh sound <note>`), then `sound_matching/evaluate.py`
  and `web/site.py`.

## 2. Text-guided design: a melody of several strings

**What was asked.** Several strings plucked at different times, with all their parameters and their pluck times
optimised together. Start from randomly chosen strings at random times: six strings, ten different
initialisations, and keep the one whose final embedding loss is lowest. Prompt: "Pose this melody as somber, dark
and inharmonic".

**Sketch** (a new script beside `semantic/optimise.py`, reusing `WideStringBox`, `Renderer`, `ClapScorer` and
`fit_batch`).

- One item of the batch is one initialisation: 6 strings × (9 box coordinates + 1 pluck time) = 60 logits. All
  10 × 6 strings are rendered in one call (60 strings, about the size of the existing runs).
- Each string's note is delayed by its pluck time with a differentiable fractional delay (a phase ramp in the
  frequency domain), peak-normalised and summed into one clip of at most 10 s, CLAP's window.
- Objective: `cosine_loss` between the clip's embedding and the prompt's text embedding, plus the existing
  `barrier` on the logits. There is no contrast prompt, so the directional objectives do not apply.
- Output: start and end audio, spectrograms and parameters of every initialisation, and the winner by final loss.
- Then add it to the page's text-guided section (`web/site.py`).
