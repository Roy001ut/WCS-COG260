# WCS project: data features, candidate hypotheses, literature

All numbers come from `scripts/explore.py`, `scripts/feasibility.py` and
`scripts/profile.py`. They are first-pass checks and still need verification
before going into the proposal.

## 1. What the data contains

| Feature | Value |
|---|---|
| Languages | 110 (non-industrialized; mostly Americas, Papua New Guinea, Africa) |
| Speakers | 2,616; median 25 per language (range 6–35) |
| Stimulus | 330 Munsell chips: 320 chromatic (8 lightness rows × 40 hues) + 10 achromatic |
| Naming task | 863,280 responses: every speaker named every chip; 2.8% blank |
| Focus task | 18,166 "best example" picks, usually a single chip |
| Dictionary | 3–79 recorded terms per language (median 17) |
| Main categories | Median 7 per language (range 3–17), counted from the most common term per chip |
| Speaker agreement | Only 67% of responses match the language's most common term for that chip, so individual variation is large |
| Speaker info | Age for 2,534 speakers (mean 36; typical within-language spread about 17 years); sex for 2,614 (about 50/50) |
| Colour coordinates | CIELAB and Munsell for each chip (`cnum-vhcm-lab-new.txt`) |
| Loanword candidates | 111 dictionary entries in 29 languages look borrowed from Spanish, Portuguese or English (*azul*, *verde*, *celeste*…) |

**Not in the data:** coordinates, language families and culture variables. I matched
languages to Glottolog through ISO codes (`data/geo/wcs_iso.csv`); 17 matches are
marked low confidence.

**Quirks:** `foci-exp.txt` uses old-Mac line endings. The focus chart records
white and black as `A1–A40` and `J1–J40`; these must be mapped to `A0`/`J0`.
`wcs_load.py` handles both.

## 2. Candidate questions and hypotheses

### H1. Is grue (one word for green and blue) disappearing, and is the cause the eye or contact? (recommended)

*Question:* Within a language, do older speakers use one word for green and blue more
than younger speakers? If so, is that because the lens yellows with age
(ocular), or because younger speakers are exposed to Spanish and similar languages (cultural)?

**Preliminary evidence.** Logistic regressions with a fixed effect per language, using only
languages where speakers vary:

| Pair merged by the same word | Odds ratio per decade of age | p |
|---|---|---|
| green / blue | **1.19** | 1.5e-5 |
| blue / black | **1.22** | 1.8e-4 |
| blue / purple | 1.03 | 0.44 |
| green / black | 1.08 | 0.23 |
| yellow / green | 1.02 | 0.82 |
| grey / black | **0.89** (reversed) | 0.002 |

Languages with a borrowed word for blue have a grue rate of 0.24, vs 0.57 elsewhere
(Mann-Whitney p = 5e-5). Across languages, grue falls slightly with distance from the equator (ρ = −0.19, p = 0.045).

**Two hypotheses that predict different things:**
- *Lens yellowing* (Lindsey & Brown, 2002): older or UV-exposed eyes filter
  short wavelengths, so blue looks greener and darker. This predicts that age
  effects reach all blue-related pairs, appear in every language, and get stronger
  closer to the equator.
- *Contact / cultural change*: younger speakers adopt a separate word for blue,
  often borrowed. This predicts that the age effect is concentrated in languages
  with borrowed blue words, shows up in the actual terms younger speakers use
  (*azul*), and does not depend on latitude.
- Hardy et al. (2005) found that older English speakers with yellowed lenses did
  **not** name blue differently. That makes the cultural account the stronger default,
  and the blue/black result a puzzle worth explaining.

**Methods:** a logistic mixed model (`merge ~ age × loan + |latitude| + (1|language)`);
CIELAB "blue" category centroids by age group; a check of which term younger speakers
use for blue (native vs borrowed).

### H2. Do bigger colour vocabularies cause more disagreement between speakers?

*Question:* Languages with more categories show lower speaker agreement (ρ = −0.42,
p = 4e-6). Is that because new categories are still being adopted, with some
speakers having them and others not? Or is it simply that more categories mean more
boundaries to disagree about?
*Test:* Measure disagreement near category boundaries vs near category centres. Then
check whether the extra disagreement is concentrated in the "newest" categories,
following the usual order in which languages add colour terms (e.g. blue, brown,
purple). Lindsey & Brown (2009) found that several naming systems coexist inside
most WCS languages. Zaslavsky et al. (2018) argue that inconsistent naming can
still be efficient.

### H3. Do men and women differ in colour vocabulary?

*Preliminary:* Men use slightly more terms (+0.19 terms, p = 0.006, with language
fixed effects). Age does not predict how many terms a speaker uses (p = 0.40). This needs a literature check
before it is framed as surprising. The effect is small, and fieldwork conditions could
confound it.

### H4. Do warm colours get more consistent names than cool colours?

Gibson et al. (2017) found that warm colours are communicated more efficiently across
WCS languages. My crude test (agreement with the most common term) showed the reverse
(warm 0.64 vs cool 0.66), so the result depends on the measure. A project could replicate
Gibson's surprisal measure and ask *why* the two measures diverge. This is a solid
replication but a less novel topic.

### H5. Do "best example" colours predict where categories extend?

Regier, Kay & Cook (2005) show that best-example (focal) colours are consistent across
languages. Regier, Kay & Khetarpal (2007) show that category partitions are near-optimal.
The question: does a speaker's own best-example choice predict their own category
boundaries better than the language-wide best example does? The focus and naming data can be linked per speaker.

## 3. References (each checked online)

1. Lindsey, D. T., & Brown, A. M. (2002). Color naming and the phototoxic effects of
   sunlight on the eye. *Psychological Science, 13*(6), 506–512.
2. Hardy, J. L., Frederick, C. M., Kay, P., & Werner, J. S. (2005). Color naming,
   lens aging, and grue: What the optics of the aging eye can teach us about color
   language. *Psychological Science, 16*(4), 321–327.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC2586906
3. Josserand, M., Meeussen, E., Majid, A., & Dediu, D. (2021). Environment and culture
   shape both the colour lexicon and the genetics of colour perception. *Scientific
   Reports, 11*, 19095. https://doi.org/10.1038/s41598-021-98550-3
4. Lindsey, D. T., & Brown, A. M. (2009). World Color Survey color naming reveals
   universal motifs and their within-language diversity. *PNAS, 106*(47), 19785–19790.
   https://doi.org/10.1073/pnas.0910981106
5. Gibson, E., et al. (2017). Color naming across languages reflects color use.
   *PNAS, 114*(40), 10785–10790.
6. Zaslavsky, N., Kemp, C., Regier, T., & Tishby, N. (2018). Efficient compression in
   color naming and its evolution. *PNAS, 115*(31), 7937–7942.
   https://doi.org/10.1073/pnas.1800521115
7. Regier, T., Kay, P., & Khetarpal, N. (2007). Color naming reflects optimal partitions
   of color space. *PNAS, 104*(4), 1436–1441.
8. Regier, T., Kay, P., & Cook, R. S. (2005). Focal colors are universal after all.
   *PNAS, 102*(23), 8386–8391.
9. Twomey, C. R., Roberts, G., Brainard, D. H., & Plotkin, J. B. (2021). What we talk
   about when we talk about colors. *PNAS, 118*(39), e2109237118.
