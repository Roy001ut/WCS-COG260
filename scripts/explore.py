"""First-pass exploration of the WCS: coverage, speakers, lexicon size,
loanwords, and which focal colours get merged."""
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from wcs_load import (load_chips, load_dict, load_foci, load_lang,  # noqa: E402
                      load_speakers, load_terms)

pd.set_option("display.width", 160)
lang, chips, terms, dic, spk = (load_lang(), load_chips(), load_terms(),
                                load_dict(), load_speakers())
foci = load_foci()

print("== Coverage")
print(f"languages={terms.lnum.nunique()} speakers={terms.groupby('lnum').spkr.nunique().sum()}"
      f" naming rows={len(terms)} foci rows={len(foci)} unmapped foci={foci.cnum.isna().sum()}")
per_spk = terms.groupby(["lnum", "spkr"]).cnum.nunique()
print("chips named per speaker:", per_spk.describe().round(1).to_dict())
print("missing term labels:", terms.term.isna().sum())

print("\n== Speakers (age/sex)")
print(spk.age.describe().round(1).to_dict(), spk.sex.value_counts(dropna=False).to_dict())

# Per-speaker lexicon: terms used for >=3 chips (drop one-off noise)
cnt = terms.groupby(["lnum", "spkr", "term"]).size().rename("n").reset_index()
sp = (cnt[cnt.n >= 3].groupby(["lnum", "spkr"]).size().rename("n_terms").reset_index()
      .merge(spk, on=["lnum", "spkr"], how="left"))
# naming entropy per speaker (bits) – how evenly the 330 chips are spread over terms
ent = cnt.groupby(["lnum", "spkr"]).n.apply(lambda x: stats.entropy(x, base=2)).rename("H")
sp = sp.merge(ent.reset_index(), on=["lnum", "spkr"])
print("\nterms/speaker:", sp.n_terms.describe().round(2).to_dict())

# Within-language age effect: demean by language, then correlate
d = sp.dropna(subset=["age"]).copy()
for c in ["n_terms", "H", "age"]:
    d[c + "_w"] = d[c] - d.groupby("lnum")[c].transform("mean")
for c in ["n_terms", "H"]:
    r, p = stats.spearmanr(d["age_w"], d[c + "_w"])
    print(f"within-language age vs {c}: rho={r:.3f} p={p:.2g} (n={len(d)})")
d2 = sp.dropna(subset=["sex"])
for c in ["n_terms", "H"]:
    m = d2.groupby("sex")[c].mean()
    print(f"sex mean {c}: {m.round(2).to_dict()}")

print("\n== Candidate loanwords in dict.txt (Spanish/Portuguese/English/French)")
loan = re.compile(r"azul|verde|rosa|morad|cafe|café|marr|gris|naranj|amarill|negro|blanc|"
                  r"roj|lila|celest|blu|pink|green|brown|purpl|grey|gray|orang|yellow|"
                  r"vermelh|roxo|laranj|preto|marrom|bleu|vert|jaune|violet", re.I)
hits = dic[dic.transcription.astype(str).str.contains(loan)].merge(lang[["lnum", "name"]])
print(f"{len(hits)} candidate entries in {hits.lnum.nunique()} languages")
print(hits[["lnum", "name", "transcription", "term"]].head(40).to_string(index=False))

print("\n== Merge rates between English-style focal chips")
FOCAL = {"white": "A0", "black": "J0", "red": "G1", "yellow": "C9", "green": "F17",
         "blue": "F29", "brown": "G7", "purple": "G34", "pink": "E1", "orange": "E5",
         "grey": "F0"}
code2c = chips.set_index("code").cnum
fc = {k: code2c[v] for k, v in FOCAL.items()}
lab = chips.set_index("cnum")[["L", "a", "b"]]
wide = terms[terms.cnum.isin(fc.values())].pivot_table(
    index=["lnum", "spkr"], columns="cnum", values="term", aggfunc="first")
rows = []
names = list(fc)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        x, y = wide[fc[a]], wide[fc[b]]
        ok = x.notna() & y.notna()
        same = (x[ok] == y[ok])
        lang_rate = same.groupby(level=0).mean()
        rows.append({"pair": f"{a}-{b}", "speaker_merge": same.mean(),
                     "lang_majority_merge": (lang_rate > .5).mean(),
                     "dE_lab": float(np.linalg.norm(lab.loc[fc[a]] - lab.loc[fc[b]]))})
mr = pd.DataFrame(rows).sort_values("speaker_merge", ascending=False)
print(mr.round(3).head(20).to_string(index=False))
r, p = stats.spearmanr(mr.dE_lab, mr.speaker_merge)
print(f"merge rate vs CIELAB distance: rho={r:.2f} p={p:.2g} (55 pairs)")
mr.to_csv(__import__("pathlib").Path(__file__).parents[1] / "outputs" / "focal_merge_rates.csv",
          index=False)
sp.to_csv(__import__("pathlib").Path(__file__).parents[1] / "outputs" / "speaker_lexicon.csv",
          index=False)
