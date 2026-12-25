# E-books (EPUB)

One EPUB 3 e-book per course plus one for the blog essays, in English and Traditional Chinese (18 files). They are an optional
edition beside the website and the PDF volumes, offered at `/en/download/` and `/zh-tw/download/`.

**They build themselves.** `astro build` runs `build.mjs` first (the `ebooks` integration in `astro.config.mjs`), which writes
`public/ebooks/*.epub` and `src/data/ebooks.json`. Both are ignored by git, so the published e-books always match the published
site and there is nothing to commit. A tutorial that the builder cannot convert (an unknown component, a missing image, broken
TeX) stops the build with the file's name.

```bash
npm run ebook                          # all books
npm run ebook -- en                    # one language
EBOOK_OUTPUT=/tmp/books npm run ebook  # into another folder
```

`astro dev` does not build them; run `npm run ebook` once to see the shelf on the download page.

## What is in a book

- The chapters, order, titles and numbers come from `scripts/book/source.mjs`, shared with the PDF exporter, so both editions
  leave out the Supplementary notes and Paper guides; links to them open the website.
- Links to a chapter or section in the same book stay inside it; other links open the website.
- Equations are MathML written by KaTeX from the same TeX as the site (`math.mjs`), with the TeX in `alttext`. Equations cannot
  break across lines: `widthOf` estimates their width and long ones get smaller type on narrow screens. A few still exceed a phone.
- Exercise hints move to the end of the chapter with links both ways, because many e-readers cannot open `<details>`.
- Labs and playgrounds become a link to the online page. A `MarginNote` is printed in parentheses.
- Figures are at most 1000 px wide: photographs as JPEG, plots as palette PNG, cached in `node_modules/.cache/ebook-figures`.
- `book.css` sets no fonts, colours or backgrounds, so the reader's type settings and night mode work.
- Each book's identifier is fixed, so a reading app can recognise a newer download as the same book.

**A new MDX component** must be handled here (`convert` in `build.mjs`) and in `scripts/book/export.mjs`.

## Covers

`covers/*.jpg` are committed, because the site build has no browser or Chinese font. After renaming or adding a course, run
`.venv/bin/python scripts/ebook/covers.py` and commit the result.

## Validate

Unit tests: `node --experimental-strip-types --test scripts/tests/ebook.test.ts`. For the books, use
[EPUBCheck](https://github.com/w3c/epubcheck/releases) (needs Java); every book must report no errors or warnings:

```bash
ls public/ebooks/*.epub | xargs -P 4 -n1 java -jar /path/to/epubcheck.jar
```
