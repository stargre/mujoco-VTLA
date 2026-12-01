"""Explicit evaluation semantics; no invented published GCR tolerance."""
import numpy as np


def action_metrics(prediction, target, tolerance):
    p, t = np.asarray(prediction, float), np.asarray(target, float)
    tol = np.asarray(tolerance, float)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape != t.shape or len(p) == 0:
        raise ValueError("Nonempty matched Nx3 actions required")
    if tol.shape != (3,) or (tol < 0).any() or not all(np.isfinite(x).all() for x in (p, t, tol)):
        raise ValueError("Finite values and explicit nonnegative tolerances required")
    delta = np.abs(p - t)
    return {"n": len(p), "l1_mm_mm_deg": delta.mean(0).tolist(),
            "gcr_tolerance_pct": float(100 * np.all(delta <= tol, axis=1).mean()),
            "gcr_tolerance_mm_mm_deg": tol.tolist(),
            "gcr_direction_pct": float(100 * np.all(np.sign(p) == np.sign(t), axis=1).mean()),
            "paper_gcr_equivalence": "unverified"}


def episode_metrics(episodes):
    if not episodes:
        raise ValueError("No episodes")
    success = [e for e in episodes if e["success"]]
    return {"n": len(episodes), "success_rate": len(success) / len(episodes),
            "mean_attempts_all": float(np.mean([e["attempts"] for e in episodes])),
            "mean_attempts_success_only": float(np.mean([e["attempts"] for e in success])) if success else None,
            "paper_step_denominator": "unspecified; report both"}
