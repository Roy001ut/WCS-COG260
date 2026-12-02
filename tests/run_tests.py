"""Minimal test runner (pytest is not installed in .venv).

Usage: python tests/run_tests.py [module ...]   e.g. test_models
Runs every function named test_* in tests/test_*.py; exit code 1 on failure.
"""
import importlib
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]


def main(names):
    mods = names or sorted(p.stem for p in HERE.glob("test_*.py"))
    failed = 0
    total = 0
    for name in mods:
        mod = importlib.import_module(name)
        for fname in sorted(n for n in dir(mod) if n.startswith("test_")):
            total += 1
            t0 = time.time()
            try:
                getattr(mod, fname)()
                print(f"PASS {name}.{fname} ({time.time() - t0:.1f}s)")
            except Exception:
                failed += 1
                print(f"FAIL {name}.{fname}")
                traceback.print_exc()
    print(f"\n{total - failed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
