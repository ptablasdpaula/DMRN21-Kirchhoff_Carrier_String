"""Write the whole deck as one HTML file that can be sent to someone and opened on any computer.

    python3 docs/presentation/tools/make_standalone.py [where/to/write/it.html]

Every style sheet, script, picture and font of the deck is written into the file itself, so it needs no folder
beside it and no network: open it in a browser. Without an argument it is written to ``output/DMRN21-slides.html``
at the top of the repository, which is not part of the site. Run it again after the slides change.
"""

import base64
import mimetypes
import re
import sys
from pathlib import Path

DECK = Path(__file__).resolve().parents[1]
DEFAULT = DECK.parents[1] / "output" / "DMRN21-slides.html"
PICTURES = r"(?:figures|logos|qr)/[\w./-]+\.(?:png|jpe?g|svg)"


def embedded(path):
    """A file as a data URI."""
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def style(path):
    """A style sheet with its fonts written in. Of the three formats of each font only woff2 is kept."""
    text = path.read_text()

    def font(match):
        source = path.parent / match.group(1)
        return f'src:url({embedded(source)}) format("woff2")' if source.exists() else match.group(0)

    return re.sub(r'src:url\(([^)]+\.woff2)\) format\("woff2"\)(?:,url\([^)]+\) format\("[a-z]+"\))*', font, text)


def main():
    target = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT
    page = (DECK / "index.html").read_text()
    page = re.sub(
        r'<link rel="stylesheet" href="([^"]+)">',
        lambda m: f"<style>\n{style(DECK / m.group(1))}\n</style>",
        page,
    )
    # a script ends at the first "</script" in it, so the ones inside the scripts' own strings are broken up
    page = re.sub(
        r'<script src="([^"]+)"></script>',
        lambda m: "<script>\n" + (DECK / m.group(1)).read_text().replace("</script", "<\\/script") + "\n</script>",
        page,
    )
    # the pictures: the ones the page names, and the ones the scripts name (the logos of the first and last slide)
    page = re.sub(
        PICTURES,
        lambda m: embedded(DECK / m.group(0)) if (DECK / m.group(0)).exists() else m.group(0),
        page,
    )
    left = sorted(set(re.findall(r'(?:src|href)="((?!data:|#|https?:)[\w./-]+\.\w+)"', page)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
    if left:
        print("still pointing at files beside it:", ", ".join(left))


if __name__ == "__main__":
    main()
