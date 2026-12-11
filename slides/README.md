# Slides

reveal.js deck for the 4-hour workshop (slide text and speaker notes in Spanish). Everything is local: no
internet needed to present.

## Present
- Open `slides/index.html` in a browser, or run `make slides` and go to <http://localhost:8123> (`make slides SLIDES_PORT=9000` if the port is taken).
- Arrows or space move forward. `F` full screen, `Esc` overview, `B` blank screen.
- `S` opens the speaker view (timing, message and discussion questions). Allow the pop-up window.

## Export to PDF
In Chrome or Chromium, open <http://localhost:8123/?print-pdf>, then Print → Save as PDF with margins
"None" and "Background graphics" enabled.

## Edit
| File | Content |
|---|---|
| `index.html` | the slides, one `<section>` each; notes in `<aside class="notes">` |
| `theme.css` | colors, type and layout |
| `assets/` | photo, QR codes and charts |
| `vendor/reveal/` | reveal.js 5.2.1 (MIT), unmodified |

Regenerate QR codes and charts (from the CSVs in `reports/`):

```bash
uv run --with segno==1.6.6 python scripts/make_slide_assets.py
```

## Keep in sync
- **Result numbers** are typed into `index.html` from the saved notebook outputs. Re-check them if a notebook,
  its seed or its parameters change.
- **Charts** in blocks 1-3 come from `reports/` (full runs), so they differ slightly from the notebooks.
- **Branch:** QR code and Colab links point to `feature/baseline-drift-compliance`. After merging to `main`,
  replace it in `index.html` and in `scripts/make_slide_assets.py`, then regenerate the assets.
- Slides with fabricated data carry the `SINTÉTICO` badge. Compliance slides are not legal advice.
