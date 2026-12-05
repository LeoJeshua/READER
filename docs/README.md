# READER project page

Static project page for *READER: Dynamic LLM Provenance from Query-Varying
Interactions*, in the layout, typefaces and colours of the
[Nerfies](https://nerfies.github.io) page. One `index.html` plus `static/`; no
build step. Apart from the visit statistics, nothing is loaded from another
site until the visitor opens the Atlas.

```bash
python -m http.server 8000
```

Then open <http://localhost:8000>.

## Content

Text, figures and numbers follow the paper (`ICLR27/v7_arxiv`); the
running text quotes its abstract, introduction and experiments section.

Text, figures, tables and the Atlas share one column, 960 px on a wide screen.
The page is meant to be four to five screens long, so the three results sit
behind a row of tabs and show one at a time. The row is an element with
`data-switch`; `static/js/index.js` turns it on, and without scripts the
results follow one another under their titles. Short texts are set side by
side in two columns: the two stages of the method, and the two paragraphs of
each result. On a phone nothing scrolls sideways: figures and tables shrink
with the column, and the tabs share the width of their row.

- The opening diagram (Figure 1 of the paper) is converted from the paper's
  figure file, without the paper's caption:

  ```bash
  pdftocairo -svg diagram/setup.pdf static/images/setup.svg
  ```

- Figures 2 and 3 and the three tables are typeset from the paper's LaTeX
  sources, captions included, and saved as vector graphics:

  ```bash
  python tools/build_floats.py PAPER_DIR static/images
  ```

  The script takes each float from the sources by its label and sets it with
  the paper's fonts, macros and caption style, so every number and caption is
  the paper's. Only the measure differs: 504 pt instead of the paper's 396 pt,
  so that at the width of the column the type has about the size of the
  running text. It needs pdflatex with the times, booktabs and caption
  packages, and pdftocairo. Each graphic carries 4 pt of margin; the style
  sheet lets it hang outside the column at the sides, so rules and captions
  sit on the edges of the running text.

`index.html` refers to the style sheet, the script and the Atlas still with a
`?v=` suffix. Change the suffix whenever one of these files changes: a browser
that still holds the old file would otherwise pair it with the new page.

The Atlas section embeds <https://leojeshua.github.io/READER-Atlas/> with
`?version=20260730&method=reader-qwen35-9b`, so the page keeps showing the
paper's version after a newer Atlas release becomes the default. The Atlas is
requested only after the visitor clicks the button, and is shown at the size
of its frame: it has its own layouts for narrow and wide frames. The still
shown before that (`static/images/atlas-preview.png`) is a screenshot of the
Atlas at 960 by 600 px, the size of the frame on a wide screen.

The Dataset button opens a list of the three datasets on Hugging Face:
`LeoJeshua/READER-Bench`, `LeoJeshua/READER-Bench-Shift` and
`LeoJeshua/Bench-A-derived`. It is a `details` element, so it opens without
scripts as well; `static/js/index.js` adds closing with Escape or a click
elsewhere, and the arrow keys.

The header names the authors, linked to their profiles, with the marks and
affiliations of the paper; a venue line, once there is one to name, goes
above the authors. Links that leave the page open in a new tab.

Visits are counted by 51.la with the same code as the Atlas
(`static/js/51la.js`). `index.html` loads it only on a real host, so a local
preview is not counted.

The icon of the page is `static/images/favicon.svg`, a drawing on a white tile
with rounded corners. `favicon.png` (48 px) and `apple-touch-icon.png` (180 px,
a white square) beside it are renderings for browsers that do not show an SVG
icon.

## Licenses

The page borrows the source code of the
[Nerfies](https://github.com/nerfies/nerfies.github.io) project page and, like
it, is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
It includes [Bulma](https://bulma.io) (MIT), the Google Sans and Noto Sans
typefaces ([SIL Open Font License](https://openfontlicense.org)), five icons of
[Font Awesome Free](https://fontawesome.com/license/free) 5.15.1 (CC BY 4.0)
and the arXiv glyph of [Academicons](https://jpswalsh.github.io/academicons/)
(SIL OFL 1.1). The icon of the page is the book-reader icon of
[Unicons](https://github.com/Iconscout/unicons) 4.0.0 (Apache 2.0), recoloured.
