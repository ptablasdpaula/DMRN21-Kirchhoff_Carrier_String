"""The QR code of the last slide, with the icon of where it leads in its centre.

    uv run --no-project --with segno python docs/presentation/tools/make_qr.py

Writes qr/<key>.svg for every link below. The centre of a code is cleared for the icon; the codes carry
enough error correction (level Q or better) to be read with that part missing.
"""

from pathlib import Path

import segno

OUT = Path(__file__).resolve().parents[1] / "qr"
LINKS = {
    # the project page lives on GitHub Pages and links to the code
    "web": ("https://ptablasdpaula.github.io/DMRN21-Kirchhoff_Carrier_String", "github"),
}
# Bootstrap Icons 1.11.3 (MIT licence): each icon's colour and its path on a 16 x 16 grid.
ICONS = {
    "github": (
        "#181717",
        "M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-"
        "2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1."
        "87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02"
        ".08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 "
        "1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.0"
        "1 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8",
    ),
}
BORDER = 2  # quiet modules around the code; the slide around it is white too
ICON_SHARE = 0.24  # of the code's width


def code(url, icon):
    """The QR code of ``url`` as an SVG string, with ``icon`` in a cleared square at its centre."""
    qr = segno.make(url, error="q", boost_error=True, micro=False)
    matrix = qr.matrix
    count = len(matrix)
    side = round(count * ICON_SHARE) | 1  # odd, like the code's width, so that it sits on whole modules
    low = (count - side) // 2
    high = low + side

    def dark(x, y):
        return matrix[y][x] and not (low <= x < high and low <= y < high)

    runs = []
    for y in range(count):
        x = 0
        while x < count:
            if not dark(x, y):
                x += 1
                continue
            start = x
            while x < count and dark(x, y):
                x += 1
            runs.append(f"M{start + BORDER} {y + BORDER}h{x - start}v1h-{x - start}z")
    colour, path = ICONS[icon]
    pad = 0.7
    scale = (side - 2 * pad) / 16
    corner = low + BORDER + pad
    size = count + 2 * BORDER
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" shape-rendering="crispEdges">'
        f'<rect width="{size}" height="{size}" fill="#ffffff"/><path fill="#0b0b0b" d="{"".join(runs)}"/>'
        f'<g transform="translate({corner} {corner}) scale({scale:.5f})" shape-rendering="geometricPrecision">'
        f'<path fill="{colour}" d="{path}"/></g></svg>'
    ), qr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for key, (url, icon) in LINKS.items():
        svg, qr = code(url, icon)
        (OUT / f"{key}.svg").write_text(svg)
        print(f"{key}: version {qr.version}, error correction {qr.error}, {len(qr.matrix)} modules -> qr/{key}.svg")


if __name__ == "__main__":
    main()
