"""INDEPENDENT error-metric computation (numpy only).

All metrics are recomputed from raw paired float vectors `a` (full-prefix
recompute) and `b` (incremental / KV path). No pre-computed scalar from the
artifact is ever trusted as the value. See contract.md and results/thresholds_freeze.md.
"""
from __future__ import annotations
import numpy as np

_EPS = 1e-12


def as_2d(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != tuple(shape):
        raise ValueError(f"array shape {a.shape} != declared {tuple(shape)}")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if not np.all(np.isfinite(a)):
        raise ValueError("array contains non-finite values")
    return a


def vector_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """Metrics on flattened 1-D views of two equal-shaped arrays."""
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    d = af - bf
    absd = np.abs(d)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    nd = float(np.linalg.norm(d))
    dot = float(np.dot(af, bf))
    return {
        "max_abs": float(absd.max()) if absd.size else 0.0,
        "mean_abs": float(absd.mean()) if absd.size else 0.0,
        "rel_l2": float(nd / (nb + _EPS)),
        "cosine": float(dot / (na * nb + _EPS)),
        "argmax_agree": bool(int(af.argmax()) == int(bf.argmax())) if af.size else True,
        "first_bad_flat_index": int(np.argmax(absd > 0)) if absd.size else None,
    }


def tensor_metrics(full, incr, shape, max_abs_tol: float) -> dict:
    """Full independent analysis of one [P,D] pair tensor.

    Returns whole-tensor metrics + per-position metrics + first/worst positions.
    `first_bad_position` = smallest p whose per-position max_abs exceeds tol.
    """
    a = as_2d(full, shape)
    b = as_2d(incr, shape)
    if a.shape != b.shape:
        raise ValueError(f"pair shape mismatch {a.shape} vs {b.shape}")
    whole = vector_metrics(a, b)
    P = a.shape[0]
    per_pos = []
    for p in range(P):
        m = vector_metrics(a[p], b[p])
        per_pos.append(m)
    diffs = np.abs(a - b)
    first_bad_pos = None
    for p in range(P):
        if float(diffs[p].max()) > max_abs_tol:
            first_bad_pos = p
            break
    # worst position = argmax of per-position max_abs
    pos_max = np.array([float(diffs[p].max()) if diffs.shape[0] else 0.0 for p in range(P)])
    worst_pos = int(pos_max.argmax()) if P else None
    # smallest flat index exceeding tol
    flat_abs = diffs.reshape(-1)
    bad = np.where(flat_abs > max_abs_tol)[0]
    out = dict(whole)
    out.update({
        "shape": list(a.shape),
        "per_position": per_pos,
        "first_bad_position": first_bad_pos,
        "first_bad_flat_index": int(bad[0]) if bad.size else None,
        "worst_position": worst_pos,
        "worst_position_max_abs": float(pos_max.max()) if P else 0.0,
    })
    return out


def within(metrics: dict, tol: dict) -> (bool, list[str]):
    """Apply numeric thresholds to recomputed metrics. Returns (ok, reasons)."""
    reasons = []
    if metrics["max_abs"] > tol["max_abs"]:
        reasons.append(f"max_abs={metrics['max_abs']:.3e} > {tol['max_abs']:.3e}")
    if metrics["rel_l2"] > tol["rel_l2"]:
        reasons.append(f"rel_l2={metrics['rel_l2']:.3e} > {tol['rel_l2']:.3e}")
    if metrics["cosine"] < tol["cosine_min"]:
        reasons.append(f"cosine={metrics['cosine']:.6f} < {tol['cosine_min']}")
    return (len(reasons) == 0), reasons


def close_reported(recomputed: float, reported: float, rtol: float, atol: float) -> bool:
    return abs(float(recomputed) - float(reported)) <= (atol + rtol * abs(float(recomputed)))
