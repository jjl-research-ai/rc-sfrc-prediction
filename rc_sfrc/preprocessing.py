"""Shared features and the two fixed tensile-strength completion equations."""
import hashlib
from pathlib import Path

import numpy as np

BASE = ['b_mm', 'd_mm', 'a_over_d', 'fc_MPa', 'rho_pct']
FIBER = ['Vf_pct', 'RI', 'AR']
TENSILE = ['fsp_MPa', 'fr_MPa']
FIXED = {'fsp_MPa': 'TR_SPLIT', 'fr_MPa': 'TADEPALLI'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(frame):
    """Preserve measurements and complete only missing tensile strengths."""
    fc = frame.fc_MPa.to_numpy(float)
    ri = frame.AR.to_numpy(float) * frame.Vf_pct.to_numpy(float) / 100.
    base = (fc - 1.02 * ri) / (.84 + .046 * ri)
    with np.errstate(invalid='ignore', divide='ignore'):
        values = {
            'fsp_MPa': (.63 + .288 * ri) * np.sqrt(np.where(base >= 0, base, np.nan)) + .052 * ri,
            'fr_MPa': .625 * np.sqrt(np.where(fc >= 0, fc, np.nan)) * (1 + ri),
        }
    result = frame.copy()
    for name in TENSILE:
        result[name] = frame[name].where(frame[name].notna(), values[name])
        if not np.isfinite(result[name]).all() or (result[name] <= 0).any():
            raise ValueError(f'Invalid {name}; no fallback permitted')
    return result
