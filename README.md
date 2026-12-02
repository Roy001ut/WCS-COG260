# WCS Analysis

World Color Survey data, downloaded 2026-11-18 from https://linguistics.berkeley.edu/wcs/data.html

## Layout

- `data/raw/` — every file linked from the data page, same paths as on the site
- `data/extracted/WCS-Data-20110316/` — the newest bundle (zip, 2011-03-16); **use this as the main source**

- `course_material/wcs_data_notebook/` — COG260 demo notebook + `wcs_helper_functions.py` (prof's copy of the core files; same data, CRLF line endings, no `dict.txt`/`lang.txt`)
- `docs/project_spec_v2.md` — current project specification (v1 kept for history)
- Environment: `.venv` (pandas, scipy, statsmodels, jupyter). scikit-learn is installed but its compiled modules are blocked by this machine's Windows Application Control policy, so models are written in numpy/scipy.
- `scripts/` — pandas loaders (`wcs_load.py`) and exploratory analyses; `docs/` — topic brief

## Core files (tab-separated, no header unless noted)

| File | Columns | Rows |
|---|---|---|
| `lang.txt` | lang# · name · country · fieldworkers… | 110 languages |
| `chip.txt` | chip# · row letter (A–J) · column (0–40) · code | 330 chips |
| `term.txt` | lang# · speaker# · chip# · term abbreviation | ~863k naming responses |
| `foci.txt` | lang# · speaker# · term# · term abbr · focal chip(s) | best-example choices |
| `dict.txt` | lang# · term# · term · WCS abbr (has header) | term dictionary |
| `spkr-lsas.txt` | lang# · speaker# · age · sex | speaker info |
| `raw/data/cnum-maps/cnum-vhcm-lab-new.txt` | chip# · V · H · Munsell · CIE L\*a\*b\* (has header) | colour coordinates |

Berlin & Kay (1969) comparison data is in `raw/data/berlin-kay/`. Field instructions: `raw/images/WCS_instructions-20041018/txt/WCS-inst.txt`.
