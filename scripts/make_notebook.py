"""Generate notebooks/proposal_feasibility.ipynb from cell sources below."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Do best examples shape colour categories?
**COG260 project proposal: feasibility appendix** · World Color Survey (WCS)

**Hypothesis (H1, prototype).** A speaker's colour words are anchored on stored best examples.
The probability of using a word falls with perceptual distance from its best example.

**Alternatives.** H2 (exemplar): words are sets of remembered instances.
H3 (boundary): words are learned regions, and best examples are read off afterwards.

**Primary test.** For a naming model of fixed flexibility, do best examples improve held-out
prediction of a speaker's naming beyond what the category extent already tells us?
Full design: `docs/project_spec_v2.md`.

This notebook shows (1) the data pipeline and inclusion rules, (2) facts about the foci that
constrain the design, (3) an example speaker, and (4) a pilot run of the model comparison.
""")

code(r"""
import sys, subprocess
from pathlib import Path
sys.path.insert(0, str(Path('..') / 'scripts'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

from wcs_load import load_chips, load_terms, load_foci, load_dict, load_speakers, ROOT
import wcs_models as M
from wcs_plots import plot_chart, naming_colours, lab_to_rgb

pd.set_option('display.width', 140)
plt.rcParams['figure.dpi'] = 110
""")

md("## 1. Data overview")
code(r"""
chips, terms, foci, dic, spk = load_chips(), load_terms(), load_foci(), load_dict(), load_speakers()
lab = chips.set_index('cnum')[['L', 'a', 'b']].sort_index()
overview = pd.Series({
    'languages': terms.lnum.nunique(),
    'speakers': terms.groupby('lnum').spkr.nunique().sum(),
    'chips': len(chips),
    'naming responses': len(terms),
    'blank naming responses (%)': round(100 * terms.term.isna().mean(), 2),
    'focus rows (chip-level)': len(foci),
    'focus rows not mapped to a chip': int(foci.cnum.isna().sum()),
})
overview.to_frame('value')
""")

md("""
## 2. Inclusion rules and the evaluation set
Modelled words are those with a focus **and** used in the speaker's naming. WCS collected foci only
for basic words (5 or more chips). A speaker is included with 2 or more modelled words covering
80% or more of their non-blank responses.
""")
code(r"""
speakers, chips, labc = M.build_speakers()
print(f'included speakers: {len(speakers)} in {len({s.lnum for s in speakers})} languages')
print('modelled words per speaker:', pd.Series([len(s.words) for s in speakers]).describe().round(1).to_dict())
print('chips evaluated per speaker:', pd.Series([len(s.y) for s in speakers]).describe().round(1).to_dict())
print('words with no other-speaker focus (G-lang/D-lang fall back to no target): '
      f'{100*np.mean(np.concatenate([np.isnan(s.lang_focus[:,0]) for s in speakers])):.1f}%')
""")

md("**Word-unit check.** Do the term abbreviations in the naming and focus files match the dictionary?")
code(r"""
dict_terms = set(zip(dic.lnum, dic.term))
t_ok = terms.dropna(subset=['term'])
naming_units = set(zip(t_ok.lnum, t_ok.term))
focus_units = set(zip(foci.lnum, foci.term))
print(f'naming abbreviations missing from dict.txt: {len(naming_units - dict_terms)} of {len(naming_units)}')
print(f'focus abbreviations missing from dict.txt:  {len(focus_units - dict_terms)} of {len(focus_units)}')
used = t_ok.groupby(['lnum','spkr']).term.apply(set)
fw = foci.drop_duplicates(['lnum','spkr','term'])
never = np.mean([w not in used.get((l,s), set()) for l,s,w in zip(fw.lnum, fw.spkr, fw.term)])
print(f'focus words never used in that speaker\'s naming: {100*never:.1f}% (dropped)')
""")

md("**Where are the excluded chips?** The share of included speakers who named each chip with an unmodelled word (spec limitation 4).")
code(r"""
kept = pd.concat([pd.Series(1, index=s.cnum) for s in speakers])
excl_rate = 1 - kept.groupby(level=0).size() / len(speakers)
fig, ax = plt.subplots(figsize=(10, 2.8))
plot_chart(excl_rate.to_dict(), chips, ax=ax, cmap='magma', colorbar=True,
           title='Share of included speakers whose answer for the chip is not a modelled word')
plt.show()
code_of = chips.set_index('cnum').code
print('most-excluded chips:', {code_of[c]: round(v, 2) for c, v in excl_rate.sort_values(ascending=False).head(6).items()})
""")

md("## 3. Facts about the foci that shape the design")
code(r"""
f1 = foci.dropna(subset=['cnum']).drop_duplicates(['lnum','spkr','term','cnum'])
tw = t_ok.set_index(['lnum','spkr','cnum']).term
inside = np.mean([tw.get((l,s,c)) == w for l,s,w,c in zip(f1.lnum, f1.spkr, f1.term, f1.cnum)])
per_word = f1.groupby(['lnum','spkr','term']).cnum.apply(list)
multi = per_word[per_word.str.len() > 1]
spread = multi.apply(lambda c: max(np.linalg.norm(lab.loc[a]-lab.loc[b]) for a,b in combinations(c,2)))
pd.Series({
    'focus chips the speaker named with that word, per chip (%)': round(100*inside, 1),
    'same, averaged per word (%)': round(100*f1.assign(ok=[tw.get((l,s,c)) == w for l,s,w,c in zip(f1.lnum, f1.spkr, f1.term, f1.cnum)])
                                          .groupby(['lnum','spkr','term']).ok.mean().mean(), 1),
    'words with a multi-chip focus (%)': round(100*len(multi)/len(per_word), 1),
    'multi-chip spread, median dE': round(spread.median(), 1),
    'multi-chip spread > 40 dE (%)': round(100*(spread > 40).mean(), 1),
}).to_frame('value')
""")

md("""
## 4. One speaker: naming map, foci, and a prototype model
Each chip is coloured by the mean colour of the word the speaker used for it. Circles are the speaker's
best-example chips. The right panel shows the most probable word under the own-focus prototype model
(G-focus), fitted to this speaker's chips for illustration only. The pilot below scores models on held-out chips.
""")
code(r"""
sp = next(s for s in speakers if s.lnum == 61 and s.spkr == 5)   # same speaker as the course demo
real = naming_colours(sp.cnum, np.array(sp.words)[sp.y], lab)
sig = M._select(lambda th, Xf, yf, Xe, K: M.gauss_logp(Xe, sp.focus, th, M.log_prior(yf, K)),
                M.SIGMA_GRID, sp.X, sp.y, len(sp.words), 0)[0]
pred = M.gauss_logp(sp.X, sp.focus, sig, M.log_prior(sp.y, len(sp.words))).argmax(1)
pred_col = naming_colours(sp.cnum, np.array(sp.words)[pred], lab)
fc = f1[(f1.lnum == sp.lnum) & (f1.spkr == sp.spkr)].cnum.astype(int)

fig, axes = plt.subplots(1, 2, figsize=(14, 2.8))
plot_chart(real, chips, ax=axes[0], foci=fc, title=f'Language {sp.lnum}, speaker {sp.spkr}: real naming ({len(sp.words)} words)')
plot_chart(pred_col, chips, ax=axes[1], foci=fc, title=f'G-focus prediction (sigma = {sig:.0f} dE): '
           f'{100*(pred == sp.y).mean():.0f}% chips match')
plt.show()
""")

md(r"""
## 5. Models (spec v2, section 3)

| ID | Model | Centres / representation | Uses the speaker's labels for centres? |
|---|---|---|---|
| G-focus | isotropic Gaussian prototype | own focus | no |
| G-lang | isotropic Gaussian prototype | other speakers' mean focus | no |
| G-cent | isotropic Gaussian prototype | centroid of training chips | yes |
| E-kde | exemplar / kernel density | all training chips | yes |
| D-0 | softmax, L2 toward 0 | free | yes |
| D-focus / D-lang / D-cent | softmax, L2 toward s·(own focus / language focus / centroid) | free, pulled toward target | yes |
| R-cons | other speakers' answers on the same chip | reference only | — |

All models share a lapse ε. Hyperparameters and ε are chosen on an inner validation split of the
training chips. Every model is scored on the same held-out chips.
""")

md("""
## 6. Pilot model comparison
Two speakers per language, random (interpolation) and blocked (extrapolation) cross-validation.
`run_pilot.py` runs in parallel; set `RUN_PILOT = False` to reuse saved results.
""")
code(r"""
RUN_PILOT = not (ROOT / 'outputs' / 'pilot_results.csv').exists()
if RUN_PILOT:
    r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'run_pilot.py'), '2', '20'],
                       capture_output=True, text=True, cwd=ROOT)
    print(r.stdout[-2000:], r.stderr[-2000:])
res = pd.read_csv(ROOT / 'outputs' / 'pilot_results.csv')
print(f"{res[['lnum','spkr']].drop_duplicates().shape[0]} speakers, {res.lnum.nunique()} languages")
table = (res.groupby(['scheme','model']).agg(bits=('bits','mean'), eps=('eps_median','median'))
            .unstack('scheme').round(3))
table.sort_values(('bits','random'), ascending=False)
""")

code(r"""
def cluster_boot(d, n=10000, seed=0):
    # Two-stage bootstrap of the language-level mean: resample languages, then speakers.
    rng = np.random.default_rng(seed)
    groups = [g.to_numpy() for _, g in d.groupby(level='lnum')]
    stats = np.empty(n)
    for i in range(n):
        pick = rng.integers(len(groups), size=len(groups))
        stats[i] = np.mean([rng.choice(groups[j], size=len(groups[j])).mean() for j in pick])
    return np.percentile(stats, [2.5, 97.5])

def signflip_p(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d.groupby(level='lnum').mean().to_numpy()
    obs = m.mean()
    null = np.abs((rng.choice([-1, 1], size=(n, len(m))) * m).mean(1))
    return (np.sum(null >= abs(obs)) + 1) / (n + 1)

COMPARISONS = [('D-focus', 'D-cent', 'H1 vs H3 (with circularity caveat)'),
               ('D-lang', 'D-cent', 'H1 vs H3 (clean)'),
               ('G-cent', 'E-kde', 'H2 vs H1/H3, generative'),
               ('D-0', 'E-kde', 'H2 vs H1/H3, discriminative'),
               ('D-focus', 'D-0', 'not discriminating (reference)')]
wide = res.pivot_table(index=['scheme','lnum','spkr'], columns='model', values='bits')
rows = []
for scheme in ['random', 'blocked']:
    w = wide.loc[scheme]
    for a, b, label in COMPARISONS:
        d = (w[a] - w[b]).dropna()
        lang_mean = d.groupby(level='lnum').mean().mean()
        lo, hi = cluster_boot(d, n=2000)
        rows.append({'scheme': scheme, 'comparison': f'{a} - {b}', 'tests': label,
                     'delta bits/chip': lang_mean, 'CI low': lo, 'CI high': hi,
                     'sign-flip p': signflip_p(d, n=5000)})
comp = pd.DataFrame(rows)
comp.round(4)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
for ax, scheme in zip(axes, ['random', 'blocked']):
    c = comp[comp.scheme == scheme].reset_index(drop=True)
    ax.errorbar(c['delta bits/chip'], range(len(c)),
                xerr=[c['delta bits/chip'] - c['CI low'], c['CI high'] - c['delta bits/chip']],
                fmt='o', capsize=3)
    ax.axvline(0, color='grey', lw=0.8)
    ax.set_yticks(range(len(c)), c.comparison)
    ax.set_title(f'{scheme} CV: language-level mean delta (95% cluster-bootstrap CI)', fontsize=9)
    ax.set_xlabel('held-out log-likelihood difference (bits/chip)')
plt.tight_layout(); plt.show()
""")

md("""
## 7. Feasibility summary
**Runtime.** 214 speakers (2 per language, 107 languages), both CV schemes, all 9 models: 7 minutes
on 20 processes. The full 2,243 speakers should take about 75 minutes, which is feasible.

**What the pilot shows (n = 107 languages, not yet Holm-corrected):**
- *H1 vs H3, clean test (D-lang − D-cent):* about 0 under random CV; small positive under blocked CV
  (+0.010 bits/chip, 95% CI [0.001, 0.019]). Other speakers' best examples may help a little when the
  model must extrapolate to unseen hue regions. This is the comparison to confirm at full size.
- *D-focus − D-cent:* CIs include 0 under both schemes.
- *H2 vs H1/H3:* the exemplar model beats the centroid prototype by a wide margin (G-cent − E-kde ≈ −0.15
  to −0.20), but the linear-boundary model beats the exemplar model (D-0 − E-kde > 0, especially under
  blocked CV, +0.10). So the evidence on H2 depends on which kind of model it is compared with,
  which the report has to discuss.
- *Reference:* every target-pulled model is slightly worse than D-0. The best-example targets do not
  beat "no target" at the tested scales.

**Changes before the full run:**
1. The lapse ε sits at the lowest grid value (0.001) for most label-fitted models, so the grid
   should extend down to 1e-4.
2. Extend the target scale grid `S_GRID` to smaller values, so that D-0 is (nearly) nested in the
   target models and they cannot do worse than it by construction.
3. Count chips dropped by the ≥ 3 training-chip rule per model.
4. Set a minimum of 100 evaluated chips per speaker (drops 21 speakers), reported both ways.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "proposal_feasibility.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
