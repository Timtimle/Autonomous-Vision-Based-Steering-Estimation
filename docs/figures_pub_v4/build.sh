#!/usr/bin/env bash
# Rebuild every v4 figure. Run from anywhere; needs pdflatex (TeX Live or MiKTeX), poppler, Python 3 with NumPy and OpenCV.
#   build.sh            verification, figures, exports, QA sheets
#   build.sh figures    figures and exports only
#   build.sh NAME       one figure, e.g. build.sh cnn
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
V=docs/figures_pub_v4
FIGS="cnn system sobel recovery split training validation sullychen simulator segmentation"
tex() {  # tex DIR NAME: masters use paths relative to the repository root
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$V/$1" "$V/$1/$2.tex" >"/tmp/$2.log" 2>&1 \
    || { grep -A4 '^!' "/tmp/$2.log"; exit 1; }
  rm -f "$V/$1/$2.aux" "$V/$1/$2.log"
}
fig() {
  tex "$1" "$1"
  pdftocairo -svg "$V/$1/$1.pdf" "$V/$1/$1.svg"
  pdftocairo -png -r 400 -singlefile "$V/$1/$1.pdf" "$V/$1/$1"
  echo "built $1"
}
case "${1:-all}" in
  all|figures) ;;
  *) fig "$1"; exit ;;
esac
[ "${1:-all}" = figures ] || python3 -I -B "$V/verify.py" >/dev/null
for f in $FIGS; do fig "$f"; done
for c in concept_b concept_c; do tex cnn $c; done
[ "${1:-all}" = figures ] && exit
for s in contact_160mm contact_89mm cnn_comparison before_after; do
  tex qa $s
  pdftoppm -r 150 -png -singlefile "$V/qa/$s.pdf" "$V/qa/$s"
done
pdftoppm -r 150 -gray -png -singlefile "$V/qa/contact_160mm.pdf" "$V/qa/contact_160mm_gray"
pdftoppm -r 150 -gray -png -singlefile "$V/qa/cnn_comparison.pdf" "$V/qa/cnn_comparison_gray"
rm -f "$V"/qa/*.pdf
