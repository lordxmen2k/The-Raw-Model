# Cover style draw — The Raw Model

The house draws a cover style at random from a fixed pool of fourteen. The
seed and the result are recorded here, as they are for every book in the
series.

## The pool

1. retro sci-fi pulp
2. minimalist geometric
3. vaporwave
4. blueprint / technical drawing
5. watercolour
6. art deco
7. cyberpunk neon
8. vintage NASA poster
9. Swiss / International style
10. paper-cut layers
11. holographic gradient
12. woodcut / linocut
13. isometric 3D
14. ink and line art

## The draws

| | Seed | Index | Style | Outcome |
|---|---|---|---|---|
| First draw | `2123145689755565199` | 3 | blueprint / technical drawing | **accepted** |
| Redraw | `2827108244227858046` | 6 | cyberpunk neon | **rejected** |

The house allows one redraw, and both draws are recorded. The redraw was
rejected because cyberpunk neon is already the cover idiom of another title in
this set and has already been rejected once, for *Keeping It Safe in the Age
of AI*. A redraw is only worth taking if it improves on the first draw, and
this one did not.

The same seeds and indices are in `build/cover_draw.json` and in the
header comment of `build/make_cover_art.py`.

## Sanity check

A technical drawing is the right idiom for this book. The book's subject is
a working drawing of a machine --- bytes, tokens, weights, a quantised file,
an endpoint --- and a handbook whose every listing is executed is a document
that ought to look like it was drafted rather than typeset.

## The plates

- `figures/cover_front.pdf` and `figures/cover_front.png` --- the
  front panel, with the full identity block.
- `figures/cover_back.pdf` and `figures/cover_back.png` --- the
  back panel, with the blurb.
- `build/make_cover_art.py` --- the plates, at 300 DPI.
- `source/cover_front.tex` and `source/cover_back.tex` --- the
  typography, set in LaTeX over the plates.

## Layout note

Both plates were composed twice. The first front plate put the drawing title
block underneath the cover typography, and the first back plate ran its tier
ladder into the blurb and hid the overline behind it. Both were recomposed so
that every graphic element sits above the typography and nothing crosses it.
