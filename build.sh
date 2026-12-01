#!/bin/sh
# Build "The Raw Model" to PDF.
#
# The listing check is a gate, not a report. Every listing in the book is
# re-executed here, and the build stops if any of them prints something
# other than what the book says it prints.
#
# Usage: ./build.sh
set +e
cd "$(dirname "$0")"
SRC=source
OUT=output
mkdir -p "$OUT"

# 0. fonts
mkdir -p "$HOME/.fonts"
cp fonts/Outfit-*.ttf fonts/DejaVuSansMono-*.ttf "$HOME/.fonts/" 2>/dev/null || true
fc-cache -f >/dev/null 2>&1 || true

# 0b. the toolchain
python3 build/check_env.py || exit 1

# 1. the corpus the listings read. It is a frozen artefact in the
#    repository, not a build output: it includes a sample of the book's
#    own listings, so regenerating it would move the corpus listing's
#    numbers and fail the gate below for no good reason.
if [ ! -f code/data/plain.txt ] || [ ! -f code/data/law.txt ] \
   || [ ! -f code/data/code.txt ]; then
  echo "ERROR: the corpus is missing. Run: python3 build/make_corpus.py"
  exit 1
fi

# 2. THE GATE: run every listing, compare its output with the recorded one.
echo "--- listing gate ---"
python3 build/check_listings.py
if [ $? -ne 0 ]; then
  echo "ERROR: a listing no longer prints what the book says. The build stops here."
  exit 1
fi

# 2b. THE COVER GATE: the layout sweep cannot see the cover plates,
#     because they are rasterised into the cover as a background image.
#     This check compares the plate's ink with the typography's ink.
echo "--- cover gate ---"
python3 build/check_covers.py
if [ $? -ne 0 ]; then
  echo "ERROR: the cover typography collides with the drawing. The build stops here."
  exit 1
fi

# 3. word count
python3 build/wordcount.py || exit 1

# 4. typeset
cd "$SRC"
xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || true
xelatex -interaction=nonstopmode main.tex >/dev/null
if [ -f main.aux ]; then makeindex -q main.idx 2>/dev/null || true; fi
xelatex -interaction=nonstopmode main.tex >/dev/null
xelatex -interaction=nonstopmode main.tex >/dev/null

# 5. page count convergence into the colophon
WORDS=$(cat .wordcount)
PAGES=""
for attempt in 1 2 3 4 5; do
  TOTAL=$(pdfinfo main.pdf | awk '/^Pages:/{print $2}')
  WANT=$((TOTAL - 2))
  if [ "$PAGES" = "$WANT" ]; then
    break
  fi
  PAGES=$WANT
  python3 ../build/set_extent.py "$PAGES" "$WORDS"
  xelatex -interaction=nonstopmode main.tex >/dev/null
  xelatex -interaction=nonstopmode main.tex >/dev/null
done
TOTAL=$(pdfinfo main.pdf | awk '/^Pages:/{print $2}')
FINAL=$((TOTAL - 2))
if [ "$FINAL" != "$PAGES" ]; then
  echo "ERROR: the page count did not settle (colophon says $PAGES, book has $FINAL)"
  exit 1
fi
cd ..
cp "$SRC/main.pdf" "$OUT/The-Raw-Model.pdf"
echo "PAGES=$PAGES (of $TOTAL including covers)  WORDS=$WORDS"
