"""Put a frommhr head (MHR head coefficients read from pictures) onto a fitted SOMA body.

frommhr's package carries MHR's identity on SOMA's mid mesh (same 18056 vertices, same order):
head = mean + sum_j c_j head_j. That head is aligned (similarity: scale, rotation, translation) to
the fitted rest head and blended in with the head's skinning weight, so the neck seam is smooth
and the head keeps the size/placement the body fit gave it.
"""
from pathlib import Path

import torch

from fit_common import DEV

PACKAGE = Path(__file__).resolve().parent.parent / "ext" / "frommhr" / "frommhr.safetensors"
COEF_CLIP = 3.0  # training drew coefficients from N(0,1) clipped at 2.5
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from safetensors import safe_open  # data only: loading runs no code
        with safe_open(str(PACKAGE), framework="pt") as f:
            _MODEL = (f.get_tensor("model.mean").to(DEV), f.get_tensor("model.head").to(DEV))
    return _MODEL


def similarity(a, b):
    """s, R, t minimising |s R a + t - b|^2 (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = torch.linalg.svd(B.T @ A)
    d = torch.ones(3, device=a.device)
    d[2] = torch.sign(torch.det(U @ Vt))
    R = U @ torch.diag(d) @ Vt
    s = (S * d).sum() / (A ** 2).sum()
    return s, R, mb - s * R @ ma


def graft_head(fit, coeffs):
    """Replace the head of `fit`'s cached mid rest shape (call after fit.cache_identity('mid'))."""
    mean, head = _model()
    if mean.shape[0] != fit.V:
        raise RuntimeError(f"frommhr mesh has {mean.shape[0]} vertices, SOMA mid has {fit.V}")
    c = torch.as_tensor(coeffs, dtype=torch.float32, device=DEV).clamp(-COEF_CLIP, COEF_CLIP)
    H = mean + torch.einsum("j,jvc->vc", c, head)
    with torch.no_grad():
        R = fit._base_rest["mid"][0]
        w = fit.head_mask().detach()
        sel = (w > 0.9) & fit.data_mask
        s, Rot, t = similarity(H[sel], R[sel])
        Ha = s * H @ Rot.T + t
        new = R + w[:, None] * (Ha - R)
        moved = (new - R).norm(dim=1)[w > 0.5]
        fit._base_rest["mid"] = new[None].clone()
    return {"scale": float(s), "mean_mm": float(moved.mean() * 1000), "max_mm": float(moved.max() * 1000),
            "clipped": int((torch.as_tensor(coeffs).abs() > COEF_CLIP).sum())}
