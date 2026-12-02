"""Shared, cached test data."""
from functools import lru_cache

import wcs_models as M


@lru_cache(maxsize=1)
def speakers():
    sps, chips, lab = M.build_speakers()
    return sps, chips, lab


def speaker_where(pred):
    return next(s for s in speakers()[0] if pred(s))
