import json
import tempfile
from pathlib import Path

import pandas as pd

import run_cv
import wcs_figures as F
import wcs_full_fit as FF
import wcs_graded as G
import wcs_models as M
import wcs_store as ST
from common import speakers
from test_evaluate import SMALL
from wcs_load import load_terms


def test_all_figures_smoke():
    sps = [s for s in speakers()[0] if s.lnum == 61][:6]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pd.DataFrame({"lnum": [s.lnum for s in sps], "spkr": [s.spkr for s in sps]}).to_csv(d / "s.csv", index=False)
        (d / "g.json").write_text(json.dumps({k: getattr(SMALL, k).tolist() for k in ("sigma", "h", "lam", "s", "eps")}))
        base = ["--sample", str(d / "s.csv"), "--out", str(d / "run"), "--workers", "1", "--grids", str(d / "g.json")]
        run_cv.main(base + ["--schemes", "random,blocked", "--models", "all"])
        run_cv.main(base + ["--schemes", "random_f20,random_f60", "--models", "D-lang,D-cent"])
        specs = M.make_specs(SMALL)
        for m in ("G-focus", "D-focus", "E-kde", "D-0"):
            for s in sps:
                th, e, P = FF.select_and_fit(s, specs[m], SMALL.eps)
                ST.save_result(d / "ff" / m / f"{s.lnum}_{s.spkr}.npz",
                               {"cnum": s.cnum, "y": s.y, "P": P, "theta": th, "eps": e, "words": s.words})
        figs = d / "figs"
        F.fig1(key=(sps[0].lnum, sps[0].spkr), fullfit=d / "ff", out=figs)
        stats, lc = F.main_stats(d / "run", n=200)
        assert len(stats) == 8 and len(lc) == 2
        F.fig2(stats, lc, out=figs)
        F.fig3(F.fig3_table(d / "run", min_scored=1), out=figs)
        real = G.language_table(sps, load_terms(), speakers()[2])
        curves = {m: G.simulate_language(61, m, d / "ff", reps=5).rename("entropy").rename_axis("cnum")
                  .reset_index().assign(lnum=61) for m in ("G-focus", "E-kde", "D-0")}
        F.fig4(real, curves, out=figs)
        t = F.table1(d / "run", n=200, out=d / "tab")
        assert len(t) == 10
        for name in ("fig1_speaker", "fig2_main", "fig3_lambda", "fig4_gradedness"):
            assert (figs / f"{name}.png").exists(), name
