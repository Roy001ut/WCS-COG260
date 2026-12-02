import tempfile
from pathlib import Path

import nbformat

import make_analysis_notebook as NB


def test_every_code_cell_has_blank_author_line():
    with tempfile.TemporaryDirectory() as d:
        nb = nbformat.read(NB.build(Path(d) / "a.ipynb"), as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code and all(c.source.startswith("# Author: \n") for c in code)
