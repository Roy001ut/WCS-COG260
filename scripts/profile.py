"""Profile WCS data features and run quick checks of candidate hypotheses."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from wcs_load import load_chips, load_dict, load_foci, load_speakers, load_terms  # noqa

pd.set_option("display.width", 160)
ch, t, s, d, f = load_chips(), load_terms(), load_speakers(), load_dict(), load_foci()
c = ch.set_index("code").cnum
s["sexc"] = s.sex.astype(str).str.strip().str.upper().str[0].where(lambda x: x.isin(["M", "F"]))

print("== Basic shape")
sp_per = t.groupby("lnum").spkr.nunique()
print("speakers/language:", sp_per.describe().round(1).to_dict())
print("dictionary terms/language:", d.groupby("lnum").size().describe().round(1).to_dict())
print("blank responses: %.2f%% of naming rows" % (100 * t.term.isna().mean()))

# modal (language-level) term per chip -> number of 'major' categories
mode = t.dropna().groupby(["lnum", "cnum"]).term.agg(lambda x: x.value_counts().index[0])
major = mode.groupby("lnum").nunique()
print("modal-map categories/language:", major.describe().round(1).to_dict())
print(major.value_counts().sort_index().to_dict())

# speaker agreement: share of speakers using the modal term, per chip
tt = t.dropna().merge(mode.rename("mode").reset_index(), on=["lnum", "cnum"])
tt["agree"] = tt.term == tt["mode"]
agree_chip = tt.groupby("cnum").agree.mean()
print("mean within-language agreement with modal term: %.3f" % tt.agree.mean())

print("\n== Speakers")
print("age known: %d/%d; sex known: %d" % (s.age.notna().sum(), len(s), s.sexc.notna().sum()))
print("age range within language (median IQR):",
      s.groupby("lnum").age.apply(lambda x: x.quantile(.75) - x.quantile(.25)).median())

print("\n== Foci")
fo = f.dropna(subset=["cnum"])
fo1 = fo.groupby(["lnum", "spkr", "resp"]).size()
print("focus responses: %d, chips per response median %.0f" % (len(fo1), fo1.median()))

print("\n== Warm vs cool (Gibson et al. 2017 style)")
chips = ch.set_index("cnum")
chromatic = chips[chips.C > 0]
warm = chromatic[chromatic.a > 15].index  # red/orange/yellow-ish
cool = chromatic[(chromatic.a < 0) | (chromatic.b < -10)].index
print("agreement warm %.3f vs cool %.3f" % (agree_chip[warm].mean(), agree_chip[cool].mean()))
print(stats.mannwhitneyu(agree_chip[warm], agree_chip[cool]))

print("\n== Hypothesis checks")
spk = t.groupby(["lnum", "spkr"]).term.value_counts().rename("n").reset_index()
lex = spk[spk.n >= 3].groupby(["lnum", "spkr"]).size().rename("n_terms").reset_index()
lex = lex.merge(s, on=["lnum", "spkr"])
lex = lex[lex.age >= 10]
m = smf.ols("n_terms ~ I(age/10) + C(sexc) + C(lnum)", data=lex.dropna(subset=["sexc"])).fit()
print("terms/speaker ~ age: b=%.3f p=%.3g ; sex(M) b=%.3f p=%.3g" % (
    m.params["I(age / 10)"], m.pvalues["I(age / 10)"],
    m.params["C(sexc)[T.M]"], m.pvalues["C(sexc)[T.M]"]))

# speaker typicality: agreement of each speaker with own-language modal map
sa = tt.groupby(["lnum", "spkr"]).agree.mean().rename("typ").reset_index().merge(s, on=["lnum", "spkr"])
sa = sa[sa.age >= 10]
m = smf.ols("typ ~ I(age/10) + C(lnum)", data=sa).fit()
print("speaker typicality ~ age: b=%.4f p=%.3g" % (m.params["I(age / 10)"], m.pvalues["I(age / 10)"]))

# age effect specificity: which focal-pair merges change with age?
FOC = {"white": "A0", "black": "J0", "red": "G1", "yellow": "C9", "green": "F17",
       "blue": "F29", "purple": "G34", "brown": "G7", "grey": "F0"}
w = t[t.cnum.isin([c[v] for v in FOC.values()])].pivot_table(
    index=["lnum", "spkr"], columns="cnum", values="term", aggfunc="first")
w.columns = [k for col in w.columns for k, v in FOC.items() if c[v] == col]
w = w.reset_index().merge(s, on=["lnum", "spkr"])
w = w[w.age >= 10]
for a, b in [("green", "blue"), ("blue", "purple"), ("blue", "black"), ("green", "black"),
             ("yellow", "green"), ("brown", "red"), ("grey", "black")]:
    x = w.dropna(subset=[a, b]).assign(m=lambda z: (z[a] == z[b]).astype(int))
    x = x[x.groupby("lnum").m.transform("mean").between(.01, .99)]
    try:
        r = smf.logit("m ~ I(age/10) + C(lnum)", data=x).fit(disp=0)
        print(f"  merge {a}/{b}: OR/decade={np.exp(r.params['I(age / 10)']):.3f} "
              f"p={r.pvalues['I(age / 10)']:.3g} n={len(x)} langs={x.lnum.nunique()}")
    except Exception as e:  # noqa
        print(a, b, "fit failed", e)

# disagreement vs lexicon size: languages with more categories -> lower agreement?
la = tt.groupby("lnum").agree.mean()
r, p = stats.spearmanr(major.loc[la.index], la)
print("language agreement vs #categories: rho=%.2f p=%.3g" % (r, p))
