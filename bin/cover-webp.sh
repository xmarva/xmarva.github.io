#!/bin/sh
# Makes small WebP copies of every post cover: cover-art-light.png gives cover-art-light-480.webp, -800 and -1200.
# Whole covers appear only as thumbnails and need no -1200.
# _includes/cover_img.liquid offers them to the browser, which takes the smallest one that is sharp enough; a page
# built without them shows the PNG covers. The deploy runs this before the build, and git ignores the copies.
#
#     bin/cover-webp.sh          # needs cwebp (brew install webp, apt install webp)
set -eu
cd "$(dirname "$0")/.."
command -v cwebp > /dev/null || { echo "cwebp is not installed" >&2; exit 1; }
find assets/posts -name 'cover*.png' -print0 | xargs -0 -P 4 -n 8 sh -c '
  for png in "$@"; do
    case "$png" in *cover-art*) widths="480 800 1200" ;; *) widths="480 800" ;; esac
    for width in $widths; do
      webp="${png%.png}-$width.webp"
      [ "$webp" -nt "$png" ] || cwebp -quiet -q 86 -m 4 -sharp_yuv -resize "$width" 0 "$png" -o "$webp" || exit 255
    done
  done' sh
echo "$(find assets/posts -name 'cover*.webp' | wc -l | tr -d ' ') WebP covers"
