"""Build notebooks/analysis.ipynb (Plan 2 Task 5).

Environment overrides (for smoke runs): WCS_RUN, WCS_FULLFIT, WCS_OUT, WCS_SAMPLE, WCS_NBOOT.
Execute: jupyter nbconvert --execute --to notebook --inplace notebooks/analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "# Author: \n"


def code(src):
    return nbf.v4.new_code_cell(AUTHOR + src.strip("\n"))


def md(src):
    return nbf.v4.new_markdown_cell(src.strip("\n"))


CELLS = [
    md("""
# WCS: do best examples shape colour categories? Analysis

All numbers come from saved cross-validation results (`outputs/cv/full`) and full fits
(`outputs/cv/fullfit`). Decisions applied here are logged in `docs/2026-12-02-design-decisions.md`.
"""),
    code("""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "scripts") if Path.cwd().name == "notebooks" else "scripts")
import pandas as pd
from IPython.display import Image, display
import wcs_figures as F, wcs_graded as G, wcs_models as M, wcs_stats as S, run_cv
from wcs_load import load_terms

RUN = Path(os.environ.get("WCS_RUN", F.RUN))
FULLFIT = Path(os.environ.get("WCS_FULLFIT", F.FULLFIT))
OUT = Path(os.environ.get("WCS_OUT", F.FIGS.parent))
FIGS, TABLES = OUT / "figures", OUT / "tables"
NBOOT = int(os.environ.get("WCS_NBOOT", 10000))
pd.set_option("display.precision", 4)
"""),
    md("## 1. Data and inclusion"),
    code("""
sps, chips, lab = M.build_speakers()
if "WCS_SAMPLE" in os.environ:
    keep = set(run_cv._sample(os.environ["WCS_SAMPLE"], sps))
    sps = [s for s in sps if (s.lnum, s.spkr) in keep]
print(f"{len(sps)} speakers in {len({s.lnum for s in sps})} languages (>=2 modelled words, >=80% coverage)")
for tag in ("random", "blocked"):
    sm = pd.read_csv(RUN / f"summary_{tag}.csv")
    ok = sm[sm.model == "D-0"]
    print(f"{tag}: {int((ok.n_scored >= 100).sum())} speakers with >=100 scored chips")
"""),
    md("## 2. Main test (D4 rule)"),
    code("""
stats, lc = F.main_stats(RUN, NBOOT)
TABLES.mkdir(parents=True, exist_ok=True)
stats.to_csv(TABLES / "main_stats.csv", index=False)
lc.to_csv(TABLES / "learning_curve.csv", index=False)
display(stats)
display(lc)
print("D4 verdict:", S.d4_verdict(stats, lc))
"""),
    md("## 3. Table 1"),
    code("display(F.table1(RUN, NBOOT, out=TABLES))"),
    md("## 4. Figures"),
    code("""
key = (61, 5) if (FULLFIT / "G-focus" / "61_5.npz").exists() else \
    tuple(map(int, sorted((FULLFIT / "G-focus").glob("*.npz"))[0].stem.split("_")))
F.fig1(key=key, fullfit=FULLFIT, out=FIGS)
F.fig2(stats, lc, out=FIGS)
F.fig3(F.fig3_table(RUN), out=FIGS)
for n in ("fig1_speaker", "fig2_main", "fig3_lambda"):
    display(Image(FIGS / f"{n}.png"))
"""),
    md("""
## 5. Gradedness (D8)

Model curves simulate one answer per speaker per chip from each full-fit distribution.
They cover modelled words only; the observed entropy uses all non-blank answers.
"""),
    code("""
real = G.language_table(sps, load_terms(), lab)
print("dropped languages (<5 speakers):", real.attrs["dropped_languages"])
fit = G.fit_mixed(real)
print(fit.summary())
curves = {}
for m in ("G-focus", "E-kde", "D-0"):
    curves[m] = pd.concat([G.simulate_language(l, m, FULLFIT).rename("entropy").rename_axis("cnum")
                           .reset_index().assign(lnum=l) for l in real.lnum.unique()])
    curves[m].to_csv(TABLES / f"sim_entropy_{m}.csv", index=False)
F.fig4(real, curves, out=FIGS)
display(Image(FIGS / "fig4_gradedness.png"))
"""),
    md("## 6. Robustness"),
    code("""
rob = pd.concat([S.compare(RUN, tag, [("G-cent", "E-kde-mean"), ("D-0", "E-kde-mean")], NBOOT, NBOOT)
                 for tag in ("random", "blocked")], ignore_index=True)
rob.to_csv(TABLES / "robustness_kde_mean.csv", index=False)
display(rob)
print("Blocked CV, main comparisons:")
display(stats[stats.scheme == "blocked"])
print(G.fit_mixed(real, slopes=True).summary())
"""),
]


def build(path=ROOT / "notebooks" / "analysis.ipynb"):
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print(build())
