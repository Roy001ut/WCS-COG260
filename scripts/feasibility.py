"""Feasibility checks for WCS x CLICS topics.

1. Geolocate WCS languages (ISO -> Glottolog lat/lon).
2. WCS: per-language grue rate and its relation to latitude.
3. CLICS: per-variety colour-pair colexification, grue vs latitude.
4. Cross-dataset: does WCS merge structure predict CLICS colexification?
5. Overlap: same languages in both datasets.
"""
import sys
import unicodedata
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from wcs_load import ROOT, load_chips, load_lang, load_terms  # noqa: E402

OUT = ROOT / "outputs"
pd.set_option("display.width", 160)

# ---------- 1. geolocation ----------
glotto = pd.read_csv(ROOT / "data/geo/glottolog_languages.csv")
glotto = glotto[glotto.ISO639P3code.notna()]
iso = pd.read_csv(ROOT / "data/geo/wcs_iso.csv")
wl = (load_lang().merge(iso, on="lnum")
      .merge(glotto[["ISO639P3code", "Name", "Latitude", "Longitude", "Family_ID", "Glottocode"]],
             left_on="iso", right_on="ISO639P3code", how="left"))
print("WCS languages geolocated:", wl.Latitude.notna().sum(), "/ 110")
print(wl[wl.Latitude.isna()][["lnum", "name", "iso"]].to_string(index=False))

# ---------- 2. WCS grue ----------
chips, terms = load_chips(), load_terms()
code2c = chips.set_index("code").cnum
FOCAL = {"white": "A0", "black": "J0", "red": "G1", "yellow": "C9",
         "green": "F17", "blue": "F29", "grey": "F0"}
fc = {k: code2c[v] for k, v in FOCAL.items()}
wide = terms[terms.cnum.isin(fc.values())].pivot_table(
    index=["lnum", "spkr"], columns="cnum", values="term", aggfunc="first")
wide.columns = [k for c in wide.columns for k, v in fc.items() if v == c]


def merge_rate(a, b):
    ok = wide[a].notna() & wide[b].notna()
    return (wide[a] == wide[b])[ok].groupby(level=0).mean()


wcs_pairs = pd.DataFrame({f"{a}/{b}": merge_rate(a, b) for a, b in combinations(FOCAL, 2)})
wl = wl.merge(wcs_pairs["green/blue"].rename("wcs_grue"), left_on="lnum", right_index=True)
wl["abslat"] = wl.Latitude.abs()
r, p = stats.spearmanr(wl.abslat, wl.wcs_grue, nan_policy="omit")
print(f"\nWCS: grue rate vs |latitude|: rho={r:.2f} p={p:.3g} n={wl.abslat.notna().sum()}")
print("WCS grue rate distribution:", wl.wcs_grue.describe().round(2).to_dict())

# ---------- 3. CLICS ----------
CL = ROOT / "data/clics"
langs = pd.read_csv(CL / "languages.csv", dtype={"ID": str})
CONC = ["white", "black", "red", "yellow", "green", "blue", "grey",
        "blood", "unripe", "raw", "dark", "lightcolor"]
forms = pd.read_csv(CL / "forms.csv", usecols=["Language_ID", "Parameter_ID", "Form"],
                    dtype=str)
forms = forms[forms.Parameter_ID.isin(CONC)].dropna(subset=["Form"])
forms["Form"] = forms.Form.map(lambda s: unicodedata.normalize("NFC", s.strip().lower()))
sets = forms.groupby(["Language_ID", "Parameter_ID"]).Form.apply(set).unstack()
print(f"\nCLICS varieties with any colour concept: {len(sets)}")


def colex(a, b):
    ok = sets[a].notna() & sets[b].notna()
    return sets.loc[ok].apply(lambda r: len(r[a] & r[b]) > 0, axis=1)


cl = langs.set_index("ID")
langs_lat = cl[["Latitude", "Family", "Glottocode", "ISO639P3code", "Macroarea"]]
gb = colex("green", "blue").rename("grue").to_frame().join(langs_lat, how="left")
gb.index = gb.index.astype(str)
gb = gb.dropna(subset=["Latitude"])
gb["abslat"] = gb.Latitude.abs()
print(f"CLICS varieties with GREEN & BLUE + coords: {len(gb)}, grue={gb.grue.mean():.3f}")
gb["lat_bin"] = pd.cut(gb.abslat, [0, 10, 20, 30, 40, 50, 90], include_lowest=True)
print(gb.groupby("lat_bin", observed=True).grue.agg(["mean", "size"]).round(3))
m = smf.logit("grue ~ abslat + C(Macroarea)", data=gb.assign(grue=gb.grue.astype(int))).fit(disp=0)
print(f"logit grue ~ |lat| + macroarea: beta={m.params['abslat']:.4f} p={m.pvalues['abslat']:.3g}")
# family-level aggregation (crude phylogenetic control)
fam = gb.groupby("Family").agg(grue=("grue", "mean"), abslat=("abslat", "mean"), n=("grue", "size"))
r, p = stats.spearmanr(fam.abslat, fam.grue)
print(f"family-level: rho={r:.2f} p={p:.3g} (families={len(fam)})")

# ---------- 4. WCS merge structure vs CLICS colexification ----------
rows = []
for a, b in combinations([c for c in FOCAL], 2):
    s = colex(a, b)
    fams = s.to_frame("c").join(cl[["Family"]]).groupby("Family").c.mean()
    rows.append({"pair": f"{a}/{b}", "wcs_merge": wcs_pairs[f"{a}/{b}"].mean(),
                 "clics_rate": s.mean(), "clics_family_rate": fams.mean(), "clics_n": len(s)})
cmp = pd.DataFrame(rows).sort_values("wcs_merge", ascending=False)
print("\n", cmp.round(3).to_string(index=False))
for col in ["clics_rate", "clics_family_rate"]:
    r, p = stats.spearmanr(cmp.wcs_merge, cmp[col])
    print(f"WCS merge vs {col}: rho={r:.2f} p={p:.3g} (21 pairs)")

# colour <-> object/property colexifications in CLICS
print("\nColour-to-nonColour colexification rate (varieties with both concepts):")
for a in ["red", "black", "white", "green", "yellow", "blue"]:
    out = []
    for b in ["blood", "unripe", "raw", "dark", "lightcolor"]:
        s = colex(a, b)
        out.append(f"{b}={s.mean():.3f}(n={len(s)})")
    print(f"  {a:6s}", " ".join(out))

# ---------- 5. language overlap ----------
ov = wl.merge(langs[["ID", "ISO639P3code"]], left_on="iso", right_on="ISO639P3code",
              suffixes=("", "_cl"))
ov["ID"] = ov.ID.astype(str)
ov = ov.merge(gb[["grue"]], left_on="ID", right_index=True, how="left")
print(f"\nWCS languages also in CLICS: {ov.lnum.nunique()}; "
      f"with GREEN&BLUE in CLICS: {ov.dropna(subset=['grue']).lnum.nunique()}")
print(ov.dropna(subset=["grue"])[["name", "wcs_grue", "grue"]].drop_duplicates().to_string(index=False))

wl.to_csv(OUT / "wcs_languages_geo.csv", index=False)
gb.to_csv(OUT / "clics_grue.csv")
cmp.to_csv(OUT / "wcs_vs_clics_pairs.csv", index=False)
