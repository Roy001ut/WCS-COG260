"""Loaders for the World Color Survey (WCS) data archive.

All functions return tidy pandas DataFrames. Paths default to the
extracted 2011-03-16 bundle plus the Munsell/CIELAB chip table.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WCS_DIR = ROOT / "data" / "extracted" / "WCS-Data-20110316"
LAB_FILE = ROOT / "data" / "raw" / "data" / "cnum-maps" / "cnum-vhcm-lab-new.txt"
CLICS_DIR = ROOT / "data" / "clics"


def _read_tsv(name, names, **kw):
    return pd.read_csv(WCS_DIR / name, sep="\t", header=None, names=names,
                       na_values=["*"], keep_default_na=False, **kw)


def load_lang():
    df = _read_tsv("lang.txt", ["lnum", "name", "location", "fieldworker",
                                "f5", "f6", "file", "f8"], encoding="latin-1")
    return df[["lnum", "name", "location"]]


def load_chips():
    """330 chips with grid position and CIELAB coordinates."""
    chips = _read_tsv("chip.txt", ["cnum", "row", "col", "code"])
    lab = pd.read_csv(LAB_FILE, sep="\t", comment="#", header=None,
                      names=["cnum", "V", "H", "C", "MunH", "MunV", "L", "a", "b"])
    return chips.merge(lab[["cnum", "MunH", "MunV", "C", "L", "a", "b"]], on="cnum")


def load_terms():
    """Naming task: one row per (language, speaker, chip)."""
    return _read_tsv("term.txt", ["lnum", "spkr", "cnum", "term"],
                     dtype={"term": str})


def load_dict():
    d = pd.read_csv(WCS_DIR / "dict.txt", sep="\t", encoding="utf-8")
    d.columns = ["lnum", "tnum", "transcription", "term"]
    return d


def load_speakers():
    s = _read_tsv("spkr-lsas.txt", ["lnum", "spkr", "age", "sex"])
    s["age"] = pd.to_numeric(s["age"], errors="coerce")
    return s


def load_foci():
    """Focus task, one row per (language, speaker, term, single chip).

    foci-exp.txt uses old-Mac CR line endings, so parse it manually.
    """
    raw = (WCS_DIR / "foci-exp.txt").read_bytes().decode("latin-1")
    rows = [ln.split("\t") for ln in raw.split("\r") if ln.strip()]
    f = pd.DataFrame(rows, columns=["lnum", "spkr", "resp", "term", "code"])
    f[["lnum", "spkr", "resp"]] = f[["lnum", "spkr", "resp"]].astype(int)
    # chip codes look like 'A0', 'D12'; normalise and map to cnum
    f["code"] = f["code"].str.strip()
    # The focus-task stimulus shows rows A (white) and J (black) across all
    # 40 columns, but chip.txt only defines A0/J0; collapse them.
    f.loc[f.code.str.match(r"^[AJ]\d+$"), "code"] = f.code.str[0] + "0"
    chips = load_chips()[["code", "cnum"]]
    return f.merge(chips, on="code", how="left")


def lab_distance(chips, c1, c2):
    a = chips.set_index("cnum").loc[[c1, c2], ["L", "a", "b"]].to_numpy()
    return float(np.linalg.norm(a[0] - a[1]))
