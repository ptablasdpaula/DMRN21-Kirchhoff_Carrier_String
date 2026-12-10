"""Write slides.pdf, a static backup of the deck with one page per click (no audio).

    uv run --no-project --with websockets python docs/presentation/tools/make_pdf.py

Opens index.html?print-pdf in headless Chrome, waits until reveal.js has laid out its print pages, and prints
them at the slide size through the DevTools protocol.
"""

import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

DECK = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 9378


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen(
            [
                CHROME,
                "--headless=new",
                f"--remote-debugging-port={PORT}",
                "--remote-allow-origins=*",
                f"--user-data-dir={profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                try:
                    targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                    break
                except OSError:
                    time.sleep(0.2)
            page = next(target for target in targets if target["type"] == "page")
            with connect(page["webSocketDebuggerUrl"], max_size=None) as socket:
                count = 0

                def send(method, **params):
                    nonlocal count
                    count += 1
                    socket.send(json.dumps({"id": count, "method": method, "params": params}))
                    while True:
                        message = json.loads(socket.recv(timeout=120))
                        if message.get("id") == count:
                            return message.get("result", {})

                send("Page.enable")
                send("Page.navigate", url=f"file://{DECK}/index.html?print-pdf")
                pages = 0
                for _ in range(100):
                    time.sleep(0.3)
                    result = send("Runtime.evaluate", expression="document.querySelectorAll('.pdf-page').length")
                    found = result.get("result", {}).get("value", 0)
                    if found and found == pages:
                        break
                    pages = found
                if not pages:
                    raise RuntimeError("reveal.js did not build its print pages")
                time.sleep(1.0)
                pdf = send("Page.printToPDF", printBackground=True, preferCSSPageSize=True)
                (DECK / "slides.pdf").write_bytes(base64.b64decode(pdf["data"]))
                print(f"Wrote {DECK / 'slides.pdf'}: {pages} pages")
        finally:
            chrome.terminate()
            chrome.wait(timeout=20)  # let Chrome release its profile folder before it is removed


if __name__ == "__main__":
    main()
