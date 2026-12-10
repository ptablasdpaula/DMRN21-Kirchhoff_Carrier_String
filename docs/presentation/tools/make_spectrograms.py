"""Draw the small spectrograms of the "Why make it differentiable?" slide from the supplement's recordings.

    uv run --no-project --with numpy --with scipy --with pillow python docs/presentation/tools/make_spectrograms.py

Each picture is 2.5 s by 0-5 kHz, from a pale tint of the deck's navy (quiet) to navy and darker (loud), with
no axes: it is a thumbnail.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

DECK = Path(__file__).resolve().parents[1]
SUPPLEMENT = DECK.parent / "supplement"

# picture name -> recording
SOURCES = {
    # a recorded acoustic guitar note from NSynth (pitch 76, velocity 50): the sound-matching target. Of all the
    # fits, this note's has the lowest loss.
    "spectrogram_guitar": "sound_matching/guitar_acoustic_010-076-050/steel/target_matched_level.wav",
    # the simulated string fitted to that note
    "spectrogram_matched": "sound_matching/guitar_acoustic_010-076-050/steel/fit.wav",
    # the simulated string optimised towards the prompt "a short, muted plucked string that stops quickly"
    "spectrogram_prompt": "semantic/sustain_muted/dir1_rank0_end.wav",
}

SECONDS = 2.5
TOP_HZ = 5000.0
RANGE_DB = 70.0
GAMMA = 0.6  # lifts the quiet partials so they survive at thumbnail size
WINDOW_SECONDS, HOP_SECONDS = 0.064, 0.008
SIZE = (450, 312)  # three times its size on the slide
COLOURS = np.array([(0xEE, 0xEE, 0xFA), (0x2C, 0x2E, 0x9D), (0x14, 0x15, 0x55)], dtype=float)  # quiet to loud


def spectrogram_db(samples, rate):
    """Magnitudes in dB below the loudest bin, one row per frequency up to TOP_HZ, one column per hop."""
    window = int(WINDOW_SECONDS * rate)
    hop = int(HOP_SECONDS * rate)
    bins = 2 * window  # zero-padded: smoother along frequency
    samples = np.pad(samples[: int(SECONDS * rate)], (window // 2, window))
    starts = range(0, int(SECONDS * rate), hop)
    frames = np.stack([samples[start : start + window] for start in starts]) * np.hanning(window)
    magnitude = np.abs(np.fft.rfft(frames, bins, axis=1)).T
    magnitude = magnitude[: int(TOP_HZ / rate * bins) + 1]
    return 20 * np.log10(np.maximum(magnitude / magnitude.max(), 1e-9))


def picture(decibels):
    level = np.clip(1 + decibels / RANGE_DB, 0, 1)[::-1] ** GAMMA  # low frequencies at the bottom
    position = level * (len(COLOURS) - 1)
    lower = np.minimum(position.astype(int), len(COLOURS) - 2)
    blend = (position - lower)[..., None]
    colours = COLOURS[lower] * (1 - blend) + COLOURS[lower + 1] * blend
    return Image.fromarray(colours.round().astype(np.uint8)).resize(SIZE, Image.Resampling.BICUBIC)


def main():
    for name, source in SOURCES.items():
        rate, samples = wavfile.read(SUPPLEMENT / source)
        samples = samples.astype(float)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        target = DECK / "figures" / f"{name}.png"
        picture(spectrogram_db(samples, rate)).save(target, optimize=True)
        print(f"{target.relative_to(DECK)}  <-  {source}  ({rate} Hz)")


if __name__ == "__main__":
    main()
