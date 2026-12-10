#!/bin/sh
# Re-export every figures/*.drawio to figures/*.svg. Run after editing a figure in draw.io, then refresh the deck.
#   sh tools/export_figures.sh
cd "$(dirname "$0")/../figures" || exit 1
DRAWIO="${DRAWIO:-/Applications/draw.io.app/Contents/MacOS/draw.io}"
export_svg() {
  "$DRAWIO" --export --format svg --transparent --embed-diagram --theme light --border 6 "$@" 2>/dev/null
}
# A figure that is built up click by click has one layer per click (View > Layers in draw.io). Each layer is
# exported on its own with the bounds of all of them, so the images line up exactly on the slide.
#   layers <file> <suffix of layer 1> <suffix of layer 2> ...   ("" for the layer that keeps the file's name)
layers() {
  f="$1"
  shift
  i=0
  for suffix in "$@"; do
    export_svg --all-layers-bounds --layers "$i" --output "${f%.drawio}${suffix}.svg" "$f"
    i=$((i + 1))
  done
}
for f in *.drawio; do
  case "$f" in
    why_loop.drawio) layers "$f" "" _gradient ;;
    fdtd_cost.drawio) layers "$f" "" _backward _memory ;;
    *) export_svg --output "${f%.drawio}.svg" "$f" ;;
  esac
done
ls -1 *.svg
