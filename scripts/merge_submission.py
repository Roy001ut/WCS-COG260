"""Merge the proposal PDF and the notebook appendix into one file for Quercus.

Usage: python scripts/merge_submission.py <proposal.pdf> [appendix.pdf] [out.pdf]
"""
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
proposal = Path(sys.argv[1])
appendix = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "proposal" / "appendix_notebook.pdf"
out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "proposal" / "COG260_proposal_Han_Jin.pdf"

writer = PdfWriter()
n_prop = len(PdfReader(proposal).pages)
writer.append(str(proposal))
writer.append(str(appendix))
# bookmarks so the reader can jump straight to the appendix
writer.add_outline_item(title="Appendix: feasibility notebook", page_number=n_prop)
writer.add_metadata({"/Title": "Do best examples shape colour categories? (COG260 proposal)",
                     "/Author": "David Han, Roy Jin"})
with open(out, "wb") as f:
    writer.write(f)
print(f"{n_prop} proposal pages + {len(writer.pages) - n_prop} appendix pages -> {out}")
